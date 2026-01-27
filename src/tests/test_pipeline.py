import torch
import numpy as np
import pandas as pd
import json
import gc
import os
import sys
import random
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Proje kök dizini ayarı
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.inference.ensemble_predictor import EnsembleRatingPredictor
from src.model.model_evaluator import ModelEvaluator
from src.model.config import load_config
from src.utils.llm_parser import robust_parse_llm_output

# --- AYARLAR ---
BASE_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis"
MODEL_PATH_LLM = os.path.join(BASE_PATH, "models/final/reviewmind-qwen-7b-merged")
RATING_MODEL_DIR = os.path.join(BASE_PATH, "models/rating_production")
TEST_DATA_PATH = os.path.join(BASE_PATH, "data/splits/test.json")
BATCH_SIZE = 2  # GPU belleğine göre 4 veya 8 yapabilirsin
SAMPLE_LIMIT = 40  # İlk 100 örnek


def sanitize_llm_output(data):
    cleaned = []
    if isinstance(data, dict): data = data.get("aspects", [data])
    if not isinstance(data, list): return []
    for item in data:
        if isinstance(item, dict) and "aspect" in item and "sentiment" in item:
            cleaned.append(item)
        elif isinstance(item, list) and len(item) >= 2:
            cleaned.append({"aspect": str(item[0]), "sentiment": str(item[1])})
    return cleaned


def run_final_report():
    print("🧹 Cleaning memory...")
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()

    # 1. Sistemi Yükle
    print("🏗️  Loading System (Batch Mode)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH_LLM)
    # Batch generation için left padding şarttır
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH_LLM, device_map="auto", dtype=torch.float16
    )
    predictor = EnsembleRatingPredictor(model_dir=RATING_MODEL_DIR)
    evaluator = ModelEvaluator(load_config())

    # 2. Veriyi Yükle ve Kısıtla
    print(f"📂 Loading Data: {TEST_DATA_PATH}")
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    test_samples = data.get("samples", data.get("data", [])) if isinstance(data, dict) else data

    # İster ilk 100, ister rastgele 100:
    # random.shuffle(test_samples)
    test_samples = test_samples[:SAMPLE_LIMIT]
    print(f"📊 Processing {len(test_samples)} samples in batches of {BATCH_SIZE}...")

    results = []

    # 3. Batch İşleme Döngüsü
    for i in tqdm(range(0, len(test_samples), BATCH_SIZE)):
        batch = test_samples[i: i + BATCH_SIZE]
        batch_texts = [s.get("text", s.get("review", "")) for s in batch]
        batch_true_ratings = [float(s.get("rating", 0)) for s in batch]

        # A. Prompt Hazırlama
        prompts = []
        for text in batch_texts:
            p = f"""<|im_start|>system
You are a strict JSON generator. Extract aspect-sentiment pairs.
Output format: [{{"aspect": "x", "sentiment": "y"}}]
Input: "Great view, bad food."
Output: [{{"aspect": "view", "sentiment": "positive"}}, {{"aspect": "food", "sentiment": "negative"}}]
<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
"""
            prompts.append(p)

        # B. Batch Generation (LLM)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(llm.device)

        with torch.no_grad():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                stop_strings=["]"],
                tokenizer=tokenizer
            )

        # C. Sonuçları Çözümleme
        for j, out_tokens in enumerate(outputs):
            raw_output = tokenizer.decode(out_tokens[len(inputs["input_ids"][j]):], skip_special_tokens=True).strip()
            if not raw_output.endswith("]"): raw_output += "]"

            # Hibrit Parsing
            pred_aspects = []
            parsing_method = "json"
            try:
                json_ready = raw_output.replace("'", '"')
                pred_aspects = sanitize_llm_output(json.loads(json_ready))
            except:
                pred_aspects = robust_parse_llm_output(raw_output)
                parsing_method = "regex_fallback"

            results.append({
                "text": batch_texts[j],
                "true_rating": batch_true_ratings[j],
                "pred_aspects": pred_aspects,
                "parsing_method": parsing_method
            })

    # 4. Toplu Rating Tahmini (Ensemble Batch)
    print("\n🔮 Generating Ensemble Ratings in batch...")
    # predictor.predict_batch list[dict] bekler: [{'text':..., 'aspects':...}, ...]
    prediction_items = [{"text": r["text"], "aspects": r["pred_aspects"]} for r in results]

    # Ensemble predictor'daki batch metodunu kullanıyoruz
    all_pred_ratings = predictor.predict_batch(prediction_items)

    for idx, rating in enumerate(all_pred_ratings):
        results[idx]["pred_rating"] = round(float(rating), 2)

    # 5. Raporlama
    df = pd.DataFrame(results)
    metrics = evaluator.evaluate(df["true_rating"].values, df["pred_rating"].values, split_name="BATCH_TEST_100")
    evaluator.print_metrics(metrics, split_name="FINAL BATCH REPORT")

    # Hata ve Fallback analizi
    regex_usage = len(df[df['parsing_method'] == 'regex_fallback'])
    print(f"🛡️ Fallback Usage: {regex_usage} / {len(df)}")

    df.to_csv(os.path.join(RATING_MODEL_DIR, "batch_test_results.csv"), index=False)
    print("✅ Done.")


if __name__ == "__main__":
    run_final_report()