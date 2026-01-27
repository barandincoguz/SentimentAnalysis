"""
Refactored ensemble training script with modular architecture.
Production-ready rating prediction for ReviewMind project.
Version: 7.3 (Merged Train+Val for Maximum Performance)
"""
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

from src.model.config import load_config
from src.data.ensemble_data_loader import EnsembleDataLoader
from src.model.ensemble_trainer import EnsembleTrainer
from src.model.model_evaluator import ModelEvaluator

def calculate_dynamic_weights(y_true, xgb_pred, cat_pred, lgb_pred):
    """Calculate weights based on Inverse MAE on Internal Validation Data."""
    print("\n⚖️  Calculating Dynamic Ensemble Weights (Inverse MAE)...")

    mae_xgb = mean_absolute_error(y_true, xgb_pred)
    mae_cat = mean_absolute_error(y_true, cat_pred)
    mae_lgb = mean_absolute_error(y_true, lgb_pred)

    print(f"   XGB MAE: {mae_xgb:.4f}")
    print(f"   CAT MAE: {mae_cat:.4f}")
    print(f"   LGB MAE: {mae_lgb:.4f}")

    inv_xgb = 1 / (mae_xgb + 1e-6)
    inv_cat = 1 / (mae_cat + 1e-6)
    inv_lgb = 1 / (mae_lgb + 1e-6)

    total_inv = inv_xgb + inv_cat + inv_lgb

    weights = {
        'xgb': inv_xgb / total_inv,
        'cat': inv_cat / total_inv,
        'lgb': inv_lgb / total_inv
    }

    print(f"   ✅ Calculated Weights: {weights}")
    return weights

def setup_logging(config):
    import logging
    level = getattr(logging, config.logging.level)
    logging.basicConfig(level=level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    return logging.getLogger(__name__)

def main():
    print("=" * 60)
    print("🚀 REVIEWMIND ENSEMBLE TRAINER v7.3 (BIG DATA MODE)")
    print("=" * 60)

    config = load_config()
    logger = setup_logging(config)

    # --- ADIM 1: VERİ BİRLEŞTİRME (Train + Val) ---
    print("📦 Loading Datasets...")
    data_loader = EnsembleDataLoader(config)

    # 1. Train Setini Yükle
    print("   🔹 Loading Train Split...")
    X_train_part, y_train_part, _ = data_loader.load_train_data(verbose=False)

    # 2. Val Setini Yükle
    print("   🔹 Loading Val Split...")
    try:
        # Config'deki isimlendirmeye göre train_json_path kullanıyoruz
        original_train_path = config.data.train_json_path
        config.data.train_json_path = config.data.val_json_path
    except AttributeError:
        # Alternatif: config yapında isim farklıysa burayı güncelle
        original_train_path = config.data.train_file
        config.data.train_file = config.data.val_file

    val_loader = EnsembleDataLoader(config)
    X_val_part, y_val_part, _ = val_loader.load_train_data(verbose=False)

    # Config'i geri al
    try:
        config.data.train_json_path = original_train_path
    except:
        config.data.train_file = original_train_path

    # 3. BİRLEŞTİRME (HATA BURADAYDI)
    # X bir DataFrame olduğu için pd.concat uygundur
    X = pd.concat([X_train_part, X_val_part], axis=0).reset_index(drop=True)

    # y bir numpy array olduğu için np.concatenate kullanmalıyız
    y = np.concatenate([y_train_part, y_val_part])

    print(f"   ✅ MERGED DATASET SIZE: {len(X)} samples (Train + Val)")

    # --- ADIM 2: İÇ BÖLÜMLEME ---
    print("\n✂️  Creating Internal Validation Split (15%)...")
    # y numpy array olsa bile train_test_split bunu başarıyla işler
    try:
        X_train, X_internal_val, y_train, y_internal_val = train_test_split(
            X, y, test_size=0.15,
            random_state=config.training.random_state,
            stratify=np.round(y).astype(int)
        )
    except:
        X_train, X_internal_val, y_train, y_internal_val = train_test_split(
            X, y, test_size=0.15,
            random_state=config.training.random_state
        )
    print(f"   Training Set: {len(X_train)}")
    print(f"   Internal Val Set: {len(X_internal_val)}")

    # --- ADIM 3: ÖLÇEKLENDİRME (Scaling) ---
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_internal_val_scaled = pd.DataFrame(scaler.transform(X_internal_val), columns=X.columns)

    # --- ADIM 4: EĞİTİM (Training) ---
    trainer = EnsembleTrainer(config)
    training_results = trainer.train_all(X_train_scaled, y_train, X_internal_val_scaled, y_internal_val)

    # --- ADIM 5: AĞIRLIK OPTİMİZASYONU ---
    print("\n" + "="*60)
    print("⚖️ OPTIMIZING WEIGHTS (ON INTERNAL VAL SET)")
    print("="*60)
    p_xgb = training_results['xgb_model'].predict(X_internal_val_scaled)
    p_cat = training_results['cat_model'].predict(X_internal_val_scaled)
    p_lgb = training_results['lgb_model'].predict(X_internal_val_scaled)

    ensemble_weights = calculate_dynamic_weights(y_internal_val, p_xgb, p_cat, p_lgb)

    # --- ADIM 6: FINAL EVALUATION ---
    ensemble_pred = (p_xgb * ensemble_weights['xgb']) + \
                    (p_cat * ensemble_weights['cat']) + \
                    (p_lgb * ensemble_weights['lgb'])
    ensemble_pred = np.clip(ensemble_pred, 1.0, 5.0)

    evaluator = ModelEvaluator(config)
    metrics = evaluator.evaluate(y_internal_val, ensemble_pred, split_name="INTERNAL_VAL")
    evaluator.print_metrics(metrics, split_name="Internal Validation Results")

    # --- ADIM 7: KAYDETME ---
    output_dir = Path(config.model.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_results['xgb_model'].save_model(str(output_dir / "xgb_prod.json"))
    training_results['cat_model'].save_model(str(output_dir / "cat_prod.cbm"))
    training_results['lgb_model'].booster_.save_model(str(output_dir / "lgb_prod.txt"))

    with open(output_dir / "scaler_prod.pkl", 'wb') as f:
        pickle.dump(scaler, f)

    metadata = {
        'config': config.__dict__,
        'metrics': metrics,
        'ensemble_weights': ensemble_weights,
        'features': list(X.columns)
    }

    with open(output_dir / "training_metadata.pkl", 'wb') as f:
        pickle.dump(metadata, f)

    print(f"\n✅ Training Complete. Models saved to: {output_dir}")

if __name__ == "__main__":
    main()