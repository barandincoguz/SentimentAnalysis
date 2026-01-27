import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import os

# --- AYARLAR ---
BASE_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis"
MODEL_PATH = os.path.join(BASE_PATH, "models/final/reviewmind-qwen-7b-merged")

# Test cümlesi (Toshiba örneği - Negatif ve karmaşık)
TEST_TEXT = "Now the machine won't connect and Toshiba says that they did replace the connection card in May but they only warranty the repair for 30 days and now I'm out of warranty even though this has been a constant 5 month occurance since I bought the netbook."


def debug_llm():
    print("🧹 Bellek temizleniyor...")
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print(f"🏗️  Model Yükleniyor: {MODEL_PATH}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        # padding_side='left' inference için daha güvenlidir
        tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            dtype=torch.float16
        )
        print("✅ Model Yüklendi.")
    except Exception as e:
        print(f"❌ HATA: {e}")
        return

    print("\n" + "=" * 60)
    print("🧪 LLM DEBUG MODU BAŞLIYOR")
    print("=" * 60)
    print(f"📄 Girdi: {TEST_TEXT[:100]}...")

    # --- DENEME 1: STANDART CHAT TEMPLATE ---
    print("\n🔹 DENEME 1: Standart Chat Template")
    messages = [
        {"role": "system", "content": "You are an ABSA expert. Extract aspect-sentiment pairs in JSON format."},
        {"role": "user", "content": TEST_TEXT}
    ]

    try:
        prompt1 = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print(f"📝 Prompt (Raw):\n{prompt1}")

        inputs1 = tokenizer(prompt1, return_tensors="pt").to(model.device)

        with torch.no_grad():
            # max_new_tokens'ı artırdım, repetition_penalty ekledim (döngüye girmesin diye)
            out1 = model.generate(
                **inputs1,
                max_new_tokens=512,
                do_sample=False,
                temperature=0.0,
                repetition_penalty=1.1
            )

        res1 = tokenizer.decode(out1[0][len(inputs1["input_ids"][0]):], skip_special_tokens=True)
        print(f"🤖 ÇIKTI 1:\n{res1}")
    except Exception as e:
        print(f"❌ Hata 1: {e}")

    # --- DENEME 2: MANUEL PROMPT (Instruction Formatı) ---
    print("\n🔹 DENEME 2: Manuel Instruction Formatı (Qwen/Alpaca Tarzı)")
    # Qwen genelde bu formatı sever:
    prompt2 = f"""<|im_start|>system
You are an ABSA expert. Extract aspect-sentiment pairs in JSON format.<|im_end|>
<|im_start|>user
{TEST_TEXT}<|im_end|>
<|im_start|>assistant
"""
    print(f"📝 Prompt (Raw):\n{prompt2}")

    inputs2 = tokenizer(prompt2, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out2 = model.generate(
            **inputs2,
            max_new_tokens=512,
            do_sample=False,
            temperature=0.1  # Biraz esneklik verelim
        )
    res2 = tokenizer.decode(out2[0][len(inputs2["input_ids"][0]):], skip_special_tokens=True)
    print(f"🤖 ÇIKTI 2:\n{res2}")

    # --- DENEME 3: FORCE START (Zorlama) ---
    print("\n🔹 DENEME 3: JSON Başlangıcını Zorlama")
    # Modele cevabın başını biz veriyoruz, gerisini o tamamlıyor.
    prompt3 = f"""Review: {TEST_TEXT}

Extract aspects and sentiments as JSON list.
Answer: ```json
["""

    inputs3 = tokenizer(prompt3, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out3 = model.generate(
            **inputs3,
            max_new_tokens=512,
            do_sample=False
        )
    # Burada tüm çıktıyı decode edip bakacağız
    res3 = tokenizer.decode(out3[0], skip_special_tokens=True)
    print(f"🤖 ÇIKTI 3 (Full):\n{res3}")


if __name__ == "__main__":
    debug_llm()