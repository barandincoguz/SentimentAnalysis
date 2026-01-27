import os
import sys
import torch
import numpy as np
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset

# --- PATH AYARLARI ---
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

# Dizinler
MODEL_DIR_NAME = "qwen2.5-7b"
MODEL_PATH = PROJECT_ROOT / "models" / "base" / MODEL_DIR_NAME
DATA_PATH = PROJECT_ROOT / "data" / "ready"
OUTPUT_DIR = PROJECT_ROOT / "models" / "finetuned" / "reviewmind-qwen-7b-v2"

# --- OPTİMİZE HİPERMETRELER (M4 Pro 24GB) ---
BATCH_SIZE = 1  # RAM yetmezse 1'e düşür
GRADIENT_ACCUMULATION = 8  # 2 * 4 = 8 efektif batch (Dengeli)
LEARNING_RATE = 1e-4  # Konservatif başlangıç
NUM_EPOCHS = 3  # Early stopping varken fazla okei
MAX_SEQ_LENGTH = 256  # Amazon yorumları için yeterli


def train():
    print(f"🚀 Fine-Tuning Başlıyor...")
    print(f"📁 Model: {MODEL_PATH}")
    print(f"📁 Veri: {DATA_PATH}")

    # 1. Cihaz Kontrolü
    if torch.backends.mps.is_available():
        device = "mps"
        print(f"🖥️  MPS (Apple Silicon GPU) Aktif")
    else:
        device = "cpu"
        print(f"⚠️  MPS bulunamadı, CPU kullanılıyor")

    # 2. Veri Setlerini Yükle
    print("\n📦 Veri setleri yükleniyor...")
    dataset = load_dataset("json", data_files={
        "train": str(DATA_PATH / "train.jsonl"),
        "validation": str(DATA_PATH / "val.jsonl"),
        "test": str(DATA_PATH / "test.jsonl")
    })

    print(f"   Train: {len(dataset['train'])} örnek")
    print(f"   Val: {len(dataset['validation'])} örnek")
    print(f"   Test: {len(dataset['test'])} örnek")

    # 3. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 4. Preprocessing (Dinamik Padding)
    def preprocess_function(examples):
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)

        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_SEQ_LENGTH
        )
        encodings["labels"] = encodings["input_ids"].copy()
        return encodings

    print("\n🔄 Tokenization başlıyor...")
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing"
    )

    # 5. Model Yükleme
    print(f"\n🧠 Model yükleniyor (bfloat16)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        use_cache=False  # Gradient checkpointing için
    )
    model = model.to(device)
    model.gradient_checkpointing_enable()
    print(f"   ✅ Model {device.upper()} cihazına yüklendi")

    # 6. LoRA Konfigürasyonu
    print("\n🔧 LoRA adaptörleri ekleniyor...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 7. Training Arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),

        # Batch & Gradient
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,

        # Öğrenme
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=0.1,  # İlk %10 warmup
        lr_scheduler_type="cosine",

        # Logging
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=10,
        logging_first_step=True,

        # Evaluation & Saving
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Donanım
        fp16=False,
        bf16=True,
        optim="adamw_torch",

        # Raporlama
        report_to="tensorboard"  # TensorBoard logları
    )

    # 8. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    # 9. Eğitim Başlat
    print("\n" + "=" * 60)
    print("🔥 EĞİTİM BAŞLIYOR!")
    print(f"   Efektif Batch Size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"   Toplam Adım: ~{len(tokenized_datasets['train']) // (BATCH_SIZE * GRADIENT_ACCUMULATION) * NUM_EPOCHS}")
    print("=" * 60 + "\n")

    trainer.train()

    # 10. Model Kaydet
    print(f"\n💾 Model kaydediliyor: {OUTPUT_DIR}")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    # 11. Test Evaluation
    print("\n📊 Test seti değerlendiriliyor...")
    test_results = trainer.evaluate(tokenized_datasets["test"], metric_key_prefix="test")

    # Perplexity Hesapla
    test_loss = test_results.get("test_loss", test_results.get("eval_loss", None))
    if test_loss is not None:
        perplexity = np.exp(test_loss)
        print(f"\n{'=' * 60}")
        print(f"📉 FINAL SONUÇLAR")
        print(f"{'=' * 60}")
        print(f"Test Loss:       {test_loss:.4f}")
        print(f"Test Perplexity: {perplexity:.2f}")
        print(f"{'=' * 60}\n")

        # Sonuçları kaydet
        results_file = OUTPUT_DIR / "test_results.txt"
        with open(results_file, "w") as f:
            f.write(f"Test Loss: {test_loss:.4f}\n")
            f.write(f"Test Perplexity: {perplexity:.2f}\n")
            f.write(f"\nFull Results:\n{test_results}\n")
        print(f"✅ Sonuçlar kaydedildi: {results_file}")

    print("\n✨ Fine-tuning tamamlandı!")
    print(f"📁 Model konumu: {OUTPUT_DIR}")
    print(f"📊 Loglar: {OUTPUT_DIR / 'logs'}")
    print(f"\nTensorBoard ile logları görüntülemek için:")
    print(f"   tensorboard --logdir {OUTPUT_DIR / 'logs'}")


if __name__ == "__main__":
    train()