import json
import sys
from pathlib import Path
from tqdm import tqdm

# --- PATH AYARLARI ---
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
READY_DIR = PROJECT_ROOT / "data" / "ready"

# --- SYSTEM PROMPT (SENİN ŞEMANA GÖRE GÜNCELLENDİ) ---
# MDD 4.2 ve Output Schema uyumlu.
# 'aspect' -> 'term' oldu.
# 'rating' -> 'overall_rating' oldu.
SYSTEM_PROMPT = """You are ReviewMind, an advanced aspect-based sentiment analysis AI.
Your task is to analyze the product review provided by the user.

Instructions:
1. Extract aspect terms explicitly mentioned in the text (e.g., 'battery', 'price', 'flavor').
2. Assign a sentiment ('positive', 'negative', 'neutral') to each term based on context.
3. Predict an 'overall_rating' from 1.0 to 5.0 (precision 0.1).

Constraints:
- Output MUST be a valid, parseable JSON object.
- Do NOT use markdown code blocks (e.g., ```json).
- Do NOT output any conversational text, explanations, or notes.
- If no aspects are found, return an empty list for "aspects".

Output Schema:
{
  "aspects": [
    { "term": "string", "sentiment": "string" }
  ],
  "overall_rating": float
}"""


def format_sample(item):
    """
    Ham veriyi Qwen Chat formatına çevirir (Schema Uyumlu).
    """
    review_text = item["text"]

    # Ham verideki 'aspect' anahtarı senin şemanda 'term' olarak geçiyor.
    # Dönüşüm yapıyoruz:
    formatted_aspects = []
    raw_aspects = item.get("aspects", [])

    # Bazen model boş aspect listesi döndürebilir, kontrol et
    if raw_aspects:
        for asp in raw_aspects:
            # Önceki labeler.py çıktısı 'aspect' kullanıyordu, şema 'term' istiyor.
            term_val = asp.get("aspect", asp.get("term", "unknown"))
            formatted_aspects.append({
                "term": term_val,
                "sentiment": asp.get("sentiment", "neutral")
            })

    # Hedef Çıktı (Ground Truth)
    ground_truth = {
        "aspects": formatted_aspects,
        "overall_rating": item.get("rating", 3.0)  # Schema: overall_rating
    }

    # JSON String
    assistant_content = json.dumps(ground_truth, ensure_ascii=False)

    # Chat Mesajları
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Review:\n{review_text}"},
        {"role": "assistant", "content": assistant_content}
    ]

    return {"messages": messages, "source": item["source"]}


def process_file(filename):
    input_path = SPLITS_DIR / filename
    output_path = READY_DIR / filename.replace(".json", ".jsonl")

    if not input_path.exists():
        print(f"⚠️ Dosya bulunamadı: {filename}")
        return

    print(f"🔄 İşleniyor (Schema Uyumlu): {filename} -> .jsonl")

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    with open(output_path, 'w', encoding='utf-8') as f_out:
        for item in tqdm(data):
            formatted = format_sample(item)
            f_out.write(json.dumps(formatted, ensure_ascii=False) + "\n")


def main():
    READY_DIR.mkdir(parents=True, exist_ok=True)

    print("🚀 Veriler Eğitim Formatına (Schema Compatible) Dönüştürülüyor...")
    process_file("train.json")
    process_file("val.json")
    process_file("test.json")

    print("\n✅ HAZIR! Veriler 'data/ready/' klasöründe.")


if __name__ == "__main__":
    main()