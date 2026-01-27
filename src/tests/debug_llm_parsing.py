import torch
import json
import re
import gc
import os
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- AYARLAR ---
BASE_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis"
MODEL_PATH_LLM = os.path.join(BASE_PATH, "models/final/reviewmind-qwen-7b-merged")

# Az önceki raporda LLM'in aspect bulamadığı (boş döndüğü) örnekler
FAILED_SAMPLES = [
    "The view is spectacular, and the food is great.",
    "All the money went into the interior decoration, none of it went to the chefs.",
    "Seriously, this is the best all you can eat in town- As everyone says, the Spicy Tuna hand rolls are the best- have 4 of these, and you've broken even.",
    "Read the reviews first!: I bought this on a whim, as it was the first Zen garden that I could find."
]


def debug_parsing():
    print("🧹 Bellek temizleniyor...")
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()

    print(f"🏗️  LLM Yükleniyor: {MODEL_PATH_LLM}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH_LLM)
        tokenizer.padding_side = 'left'
        llm = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH_LLM,
            device_map="auto",
            dtype=torch.float16
        )
    except Exception as e:
        print(f"❌ Model Yükleme Hatası: {e}")
        return

    print("\n" + "=" * 60)
    print("🕵️‍♂️ LLM RAW OUTPUT DEBUGGER")
    print("=" * 60)

    for i, text in enumerate(FAILED_SAMPLES):
        print(f"\n📝 Örnek #{i + 1}")
        print(f"Girdi: \"{text[:100]}...\"")

        # PROMPT (Run Pipeline'daki ile BİREBİR AYNI olmalı)
        prompt = f"""<|im_start|>system
You are an ABSA expert. Extract aspect-sentiment pairs in JSON format.<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
"""
        inputs = tokenizer(prompt, return_tensors="pt").to(llm.device)

        with torch.no_grad():
            # max_new_tokens'ı biraz kıstım ki hızlı bitsin
            out = llm.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.0,
                repetition_penalty=1.1
            )

        # Ham çıktıyı al
        raw_output = tokenizer.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)

        print("-" * 20)
        print("🛑 HAM ÇIKTI (RAW OUTPUT):")
        print(f"'{raw_output}'")  # Tırnak içinde yazdırıyorum ki boşlukları görelim
        print("-" * 20)

        # Mevcut Regex Testi
        print("🔍 Mevcut Regex Testi:")
        match = re.search(r'\[.*\]', raw_output, re.DOTALL)
        if match:
            print(f"✅ BULUNDU: {match.group(0)}")
            try:
                parsed = json.loads(match.group(0).replace("'", '"'))  # Basit fix denemesi
                print(f"✅ PARSE EDİLDİ: {parsed}")
            except Exception as e:
                print(f"❌ JSON PARSE HATASI: {e}")
        else:
            print("❌ REGEX EŞLEŞMEDİ (Köşeli parantez bulunamadı)")


if __name__ == "__main__":
    debug_parsing()