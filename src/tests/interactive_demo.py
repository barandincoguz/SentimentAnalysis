import torch
import ast
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# --- AYARLAR ---
BASE_MODEL_PATH = "/models/base/qwen2.5-7b"
FINETUNED_MODEL_PATH = "/models/finetuned/reviewmind-qwen-7b-v2"


def load_model():
    print("🧠 Model yükleniyor... (Biraz sabır)")
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_PATH)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, FINETUNED_MODEL_PATH)
    model.eval()
    print("✅ Model Hazır! Çıkmak için 'q' yazıp enter'a bas.")
    return model, tokenizer


def analyze_review(model, tokenizer, review_text):
    # System prompt: Modele her seferinde JSON Listesi istediğimizi hatırlatıyoruz
    messages = [
        {"role": "system",
         "content": "You are an expert ABSA (Aspect-Based Sentiment Analysis) system. Extract aspect-sentiment pairs from the review. Return ONLY a JSON list format like [{'aspect': 'term', 'sentiment': 'positive/negative/neutral'}]."},
        {"role": "user", "content": review_text}
    ]

    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )

    # Sadece üretilen cevabı al
    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    return response


if __name__ == "__main__":
    model, tokenizer = load_model()

    while True:
        print("\n" + "=" * 40)
        user_input = input("💬 Yorumunu Yaz: ")

        if user_input.lower() == 'q':
            print("👋 Güle güle!")
            break

        print("🤔 Analiz ediliyor...")
        result = analyze_review(model, tokenizer, user_input)

        print("\n📊 SONUÇ:")
        print(result)

        # Opsiyonel: Python objesi olarak parse etmeyi dene
        try:
            parsed_result = ast.literal_eval(result)
            print(f"\n✅ (Valid List detected with {len(parsed_result)} items)")
        except:
            pass