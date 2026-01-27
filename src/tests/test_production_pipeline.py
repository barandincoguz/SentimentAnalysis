import os
import sys
import json
import random
import pandas as pd
import torch
import gc
import numpy as np  # Numpy eklendi
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Proje kök dizinini ekle
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline.run_pipeline import ReviewMindPipeline

# --- CONFIG ---
BASE_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis"
TEST_DATA_PATH = os.path.join(BASE_PATH, "data/splits/test.json")
SAMPLE_SIZE = 400
OUTPUT_CSV_PATH = os.path.join(BASE_PATH, f"models/rating_production/test_results_{SAMPLE_SIZE}_samples.csv")


def run_test():
    print("🧹 Cleaning memory...")
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()

    # 1. Pipeline'ı Başlat
    print("\n🚀 Initializing Production Pipeline...")
    try:
        pipeline = ReviewMindPipeline()
    except Exception as e:
        print(f"❌ Pipeline yüklenemedi: {e}")
        return

    # 2. Veriyi Yükle ve Rastgele Seç
    print(f"\n📂 Loading Data: {TEST_DATA_PATH}")
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_samples = data.get("samples", data.get("data", [])) if isinstance(data, dict) else data

    if len(all_samples) < SAMPLE_SIZE:
        selected_samples = all_samples
    else:
        print(f"🎲 Selecting random {SAMPLE_SIZE} samples...")
        random.seed(42)
        selected_samples = random.sample(all_samples, SAMPLE_SIZE)

    results = []

    # 3. Test Döngüsü
    print(f"\n🔍 Running Analysis on {len(selected_samples)} samples...")
    for sample in tqdm(selected_samples):
        text = sample.get("text", sample.get("review", ""))
        true_rating = float(sample.get("rating", 0))

        # Pipeline Analizi
        res = pipeline.analyze(text)

        results.append({
            "text": text[:100] + "...",
            "true_rating": true_rating,
            "pred_rating": res["rating"],
            "aspects_found": len(res["aspects"]),
            "parsing_method": res["method"],
            "truncated": res.get("input_truncated", False),
            "raw_aspects": str(res["aspects"])
        })

    # 4. Metrik Hesaplama (DÜZELTİLEN KISIM)
    df = pd.DataFrame(results)

    # Önce hata var mı kontrol et (Boş liste vb.)
    if len(df) == 0:
        print("❌ Hiç sonuç üretilemedi!")
        return

    mae = mean_absolute_error(df["true_rating"], df["pred_rating"])

    # YENİ YÖNTEM: Önce MSE hesapla, sonra karekök al
    mse = mean_squared_error(df["true_rating"], df["pred_rating"])
    rmse = np.sqrt(mse)

    # Fallback İstatistikleri
    regex_count = len(df[df["parsing_method"] == "regex"])
    json_count = len(df[df["parsing_method"] == "json"])

    print("\n" + "=" * 50)
    print(f"🏆 TEST REPORT for {len(selected_samples)} Samples")
    print("=" * 50)
    print(f"📉 MAE (Mean Absolute Error): {mae:.4f}")
    print(f"📉 RMSE: {rmse:.4f}")
    print(f"🛡️  Robustness Stats:")
    print(f"   - Clean JSON Parsed: {json_count}")
    print(f"   - Regex Fallback Used: {regex_count}")
    print("-" * 50)

    # En büyük hataları göster
    df["error"] = abs(df["true_rating"] - df["pred_rating"])
    worst_cases = df.sort_values("error", ascending=False).head(3)

    print("\n🚨 WORST 3 PREDICTIONS:")
    for _, row in worst_cases.iterrows():
        print(f"Text: \"{row['text']}\"")
        print(f"True: {row['true_rating']} | Pred: {row['pred_rating']} | Method: {row['parsing_method']}")
        print(f"Aspects: {row['raw_aspects']}")
        print("-" * 30)

    # Kaydet
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\n✅ Detailed results saved to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    run_test()