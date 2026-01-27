import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# --- AYARLAR ---
BASE_MODEL_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis/models/base/qwen2.5-7b"
ADAPTER_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis/models/finetuned/reviewmind-qwen-7b-v2"
MERGED_MODEL_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis/models/final/reviewmind-qwen-7b-merged"


def merge_models_safe():
    print(f"🔄 GÜVENLİ Birleştirme işlemi başlıyor (CPU Modu)...")

    # 1. Base Modeli CPU'ya Yükle (device_map="cpu" KRİTİK NOKTA)
    print("⏳ Base model yükleniyor (Bu işlem RAM kullanır)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        dtype=torch.float16,  # FP16 tutuyoruz ki RAM şişmesin
        device_map="cpu",  # AUTO YERİNE CPU YAZDIK!
        trust_remote_code=True
    )

    # 2. Tokenizer'ı al
    print("📝 Tokenizer yükleniyor...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    except Exception as e:
        print(f"⚠️ Tokenizer uyarısı (önemsiz): {e}")
        # Hata alırsak default ayarlarla deneriz
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)

    # 3. Adaptörü Modele Tak
    print("🔗 LoRA Adaptörü yükleniyor...")
    # Base model CPU'da olduğu için adaptör de sorunsuz eşleşecek
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH, device_map="cpu")

    # 4. Merge ve Unload
    print("🧬 Ağırlıklar birleştiriliyor...")
    model = model.merge_and_unload()

    # 5. Kaydet
    print(f"💾 Kaydediliyor: {MERGED_MODEL_PATH}")
    if not os.path.exists(MERGED_MODEL_PATH):
        os.makedirs(MERGED_MODEL_PATH)

    model.save_pretrained(MERGED_MODEL_PATH, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)

    print("✅ İŞLEM BAŞARIYLA TAMAMLANDI! (Artık 'model.model' hatası yok)")


if __name__ == "__main__":
    merge_models_safe()