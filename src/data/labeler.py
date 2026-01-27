import json
import torch
import os
import re
import sys
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# --- PATH YAPILANDIRMASI (PATHLIB İLE SAĞLAMLAŞTIRMA) ---
# Şu anki dosyanın yeri: .../ReviewMind/src/data/labeler.py
CURRENT_FILE = Path(__file__).resolve()

# Proje Kök Dizini: .../ReviewMind/ (3 seviye yukarı çıkıyoruz)
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent

# Python Path'e proje kökünü ekle (Modül import hatalarını önler)
sys.path.append(str(PROJECT_ROOT))

# Şimdi import edebiliriz
from src.data.ingestion import DataIngestion

# Dizin Tanımları
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = DATA_PROCESSED_DIR / "train_labeled.json"
CHECKPOINT_INTERVAL = 50
# --- MODEL AYARLARI ---
# BURAYI GÜNCELLE: İndirdiğin Qwen modelinin tam yolu veya HuggingFace ID'si.
MODEL_DIR_NAME = "qwen2.5-7b"
MODEL_PATH = PROJECT_ROOT / "models" / "base" / MODEL_DIR_NAME
# Kontrol: Eğer klasör yanlışsa uyarsın

if not MODEL_PATH.exists():
    print(f"⚠️ UYARI: Model klasörü bulunamadı: {MODEL_PATH}")
    print("Lütfen klasör adının tam doğru olduğundan emin ol.")

# --- PROMPTLAR ---
PROMPT_AMAZON = """
You are a sentiment analysis expert. Analyze the following review.
Extract specific aspects (e.g., quality, price, delivery, service, usability, performance) and their sentiment (positive, negative, neutral).
Format the output strictly as a JSON list. Do not include the rating in the output.

Review: "{text}"

Output JSON:
"""

PROMPT_SEMEVAL = """
You are a sentiment analysis expert. Analyze the following review and predict a rating score from 1.0 to 5.0.
1.0 is very negative, 5.0 is very positive.
Output ONLY the numeric rating (e.g., 4.2). Do not write any explanation.

Review: "{text}"

Rating:
"""


def setup_model():
    """Modeli MPS (Apple Silicon) desteğiyle yükler."""
    print(f"🚀 Model Yükleniyor: {MODEL_PATH}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="mps",  # M4 Pro GPU
            dtype=torch.bfloat16,  # Bellek optimizasyonu
            trust_remote_code=True,
        )
        print("✅ Model başarıyla belleğe yüklendi.")
        return model, tokenizer
    except Exception as e:
        print(f"❌ KRİTİK HATA: Model yüklenemedi.\nHata Detayı: {e}")
        return None, None


def clean_json_output(output_text):
    """LLM çıktısındaki Markdown backticks temizler."""
    text = output_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("\n", 1)[0]
    return text.strip()


def infer_amazon_aspects(model, tokenizer, text):
    """Amazon verisi için Aspect listesi üretir."""
    prompt = PROMPT_AMAZON.format(text=text)
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer([input_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False

        )

    response = tokenizer.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    try:
        clean_resp = clean_json_output(response)
        aspects = json.loads(clean_resp)
        if isinstance(aspects, list): return aspects
        return []
    except:
        return []


def infer_semeval_rating(model, tokenizer, text):
    """SemEval verisi için Rating (float) üretir."""
    prompt = PROMPT_SEMEVAL.format(text=text)
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer([input_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False
        )

    response = tokenizer.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

    try:
        match = re.search(r"[-+]?\d*\.\d+|\d+", response)
        if match:
            rating = float(match.group())
            return max(1.0, min(5.0, rating))
        return 3.0
    except:
        return 3.0


def save_checkpoint(data, filepath):
    """Verileri path object kullanarak kaydeder."""
    # Klasör yoksa oluştur
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    print(f"📂 Çalışma Dizini: {PROJECT_ROOT}")
    print(f"📂 Veri Kaynağı: {DATA_RAW_DIR}")

    # 1. Verileri Hazırla (Pathlib yolunu stringe çevirerek gönderiyoruz)
    ingestor = DataIngestion(data_dir=str(DATA_RAW_DIR))

    # Dosya isimleri ekran görüntüsündeki gibi
    semeval_l = ingestor.load_semeval_xml("Laptop_Train_v2.xml")
    semeval_r = ingestor.load_semeval_xml("Restaurants_Train_v2.xml")
    amazon = ingestor.load_amazon_csv("train.csv", limit=2000)

    all_data = semeval_l + semeval_r + amazon
    total_count = len(all_data)

    if total_count == 0:
        print("❌ HATA: Hiç veri yüklenemedi. Dosya yollarını kontrol et.")
        return

    print(f"✅ Toplam {total_count} veri işleme hazır.")

    # 2. Modeli Başlat
    model, tokenizer = setup_model()
    if not model: return

    labeled_data = []

    print(f"\n🏷️ Etiketleme Başlıyor... Hedef: {OUTPUT_FILE}")

    pbar = tqdm(total_count)
    for i, item in enumerate(all_data):
        try:
            processed_item = {
                "text": item["text"],
                "source": item["source"],
                "is_gold_aspects": False,
                "is_gold_rating": False
            }

            # --- Amazon (Rating Var, Aspect Yok) ---
            if item["source"] == "amazon":
                processed_item["rating"] = item["rating"]
                processed_item["is_gold_rating"] = True

                processed_item["aspects"] = infer_amazon_aspects(model, tokenizer, item["text"])
                processed_item["is_gold_aspects"] = False

            # --- SemEval (Aspect Var, Rating Yok) ---
            elif item["source"] == "semeval":
                processed_item["aspects"] = item["gold_aspects"]
                processed_item["is_gold_aspects"] = True

                processed_item["rating"] = infer_semeval_rating(model, tokenizer, item["text"])
                processed_item["is_gold_rating"] = False

            labeled_data.append(processed_item)

            # Checkpoint
            if (i + 1) % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(labeled_data, OUTPUT_FILE)

            pbar.update(1)

        except KeyboardInterrupt:
            print("\n⚠️ Durduruldu. Kaydediliyor...")
            save_checkpoint(labeled_data, OUTPUT_FILE)
            return
        except Exception as e:
            print(f"Hata: {e}")
            continue

    pbar.close()
    save_checkpoint(labeled_data, OUTPUT_FILE)
    print(f"\n🎉 TAMAMLANDI! Dosya: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()