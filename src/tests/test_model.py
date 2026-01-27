import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Ayarlar
BASE_MODEL_PATH = "/models/base/qwen2.5-7b"
FINETUNED_MODEL_PATH = "/models/finetuned/reviewmind-qwen-7b-v2"


def run_test():
    print("🧠 Model ve Adaptör yükleniyor... (Bu biraz sürebilir)")

    # 1. Base Modeli Yükle
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto"  # M4 Pro'da otomatik MPS/CPU dağıtımı yapar
    )

    # 2. Eğittiğin LoRA Adaptörünü Üzerine Giydir
    model = PeftModel.from_pretrained(model, FINETUNED_MODEL_PATH)
    model.eval()
    print("✅ Model hazır!")

    # 3. Test Yorumu
    test_comment = "The camera quality is breathtaking, but the battery life is a total disaster."

    messages = [
        # System prompt'unu değiştirdik: "List of JSON objects" istiyoruz.
        {"role": "system",
         "content": "You are a helpful assistant for aspect-based sentiment analysis. Analyze the following text and extract all aspect-sentiment pairs. Return the result as a JSON list like [{'aspect': '...', 'sentiment': '...'}, ...]."},
        {"role": "user", "content": test_comment}
    ]

    # Prompt Hazırla
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # Üretim (Generation)
    print("\n🔍 Analiz ediliyor...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,  # Daha tutarlı JSON için düşük sıcaklık
            do_sample=False
        )

    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    print("-" * 30)
    print(f"Yorum: {test_comment}")
    print(f"Modelin Yanıtı:\n{response}")
    print("-" * 30)


if __name__ == "__main__":
    run_test()