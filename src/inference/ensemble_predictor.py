"""
Inference script for ensemble rating prediction.
HYBRID ENGINE: Blends ML Model predictions with Weighted Sentiment Analysis.
No hardcoded 'if-else' rules. Pure mathematics.
"""

import os
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.model.config import load_config
from src.model.feature_extractors import ProductionFeatureExtractor

class EnsembleRatingPredictor:
    """Production inference for ensemble rating prediction."""

    def __init__(self, model_dir: Optional[str] = None, config_path: Optional[str] = None):
        self.config = load_config(config_path)
        if model_dir is None:
            model_dir = self.config.model.output_dir
        self.model_dir = Path(model_dir)

        # 1. Artifacts Yükle
        self._load_artifacts()

        # 2. Feature Extractor
        self.feature_extractor = ProductionFeatureExtractor(self.config)
        
        # 3. Kritik Konseptleri Hazırla (Hız için set'e çeviriyoruz)
        self.critical_keywords = set()
        if self.config.business_rules.enabled:
            for group in self.config.business_rules.critical_concepts.values():
                self.critical_keywords.update(group)

        print(f"✅ Ensemble predictor loaded from: {self.model_dir}")
        print(f"⚖️  Active Weights: {self.weights}")
        print(f"🔑 Critical Keywords Loaded: {len(self.critical_keywords)}")

    def _load_artifacts(self):
        """Load models, scaler and metadata."""
        # Scaler
        with open(self.model_dir / "scaler_prod.pkl", 'rb') as f:
            self.scaler = pickle.load(f)

        # Metadata & Weights
        try:
            with open(self.model_dir / "training_metadata.pkl", 'rb') as f:
                self.metadata = pickle.load(f)
                self.weights = self.metadata.get('ensemble_weights', {'xgb': 0.33, 'cat': 0.33, 'lgb': 0.34})
        except FileNotFoundError:
            print("⚠️ Metadata not found. Using default weights.")
            self.weights = {'xgb': 0.33, 'cat': 0.35, 'lgb': 0.32}

        # Models
        self.xgb_model = xgb.XGBRegressor()
        self.xgb_model.load_model(str(self.model_dir / "xgb_prod.json"))

        self.cat_model = CatBoostRegressor()
        self.cat_model.load_model(str(self.model_dir / "cat_prod.cbm"))

        self.lgb_model = lgb.Booster(model_file=str(self.model_dir / "lgb_prod.txt"))

    def _calculate_theoretical_score(self, aspects: List[Dict]) -> float:
        """
        Aspect sentimentlerine göre saf matematiksel puan hesaplar.
        Kritik aspectler (pil, ekran vb.) 2 kat ağırlıklı etki eder.
        """
        if not aspects:
            return 3.0  # Nötr başlangıç

        total_score = 0.0
        total_weight = 0.0

        for asp in aspects:
            text = asp.get("aspect", "").lower()
            sentiment = asp.get("sentiment", "neutral")

            # 1. Temel Puan
            if sentiment == "positive":
                base_score = 5.0
            elif sentiment == "negative":
                base_score = 1.0
            else:
                base_score = 3.0

            # 2. Ağırlık Belirleme (Kritik mi?)
            # Config'deki 'critical_concepts' listesine bakar
            is_critical = any(k in text for k in self.critical_keywords)
            weight = 2.0 if is_critical else 1.0

            total_score += base_score * weight
            total_weight += weight

        if total_weight == 0:
            return 3.0

        return total_score / total_weight

    def _blend_predictions(self, model_rating: float, aspects: List[Dict]) -> float:
        """
        Model tahmini ile Teorik Skoru harmanlar.
        """
        # Teorik (Matematiksel) Skor
        theory_rating = self._calculate_theoretical_score(aspects)

        # BLENDING ORANI
        # Model veriye dayalıdır (%70 güven), Teori mantığa dayalıdır (%30 güven).
        # Bu oran modelin saçmalamasını engeller ama modelin ince ayarlarını da ezmez.
        alpha = 0.70  
        
        final_rating = (alpha * model_rating) + ((1 - alpha) * theory_rating)

        # Uç durum koruması (Çok nadir durumlar için)
        return float(np.clip(final_rating, 1.0, 5.0))

    def predict_single(self, item: Dict[str, Any]) -> float:
        """Predict rating for a single review."""
        # 1. Feature Extraction
        features = self.feature_extractor.extract_features(item)

        # 2. Scaling Alignment
        if hasattr(self.scaler, "feature_names_in_"):
            feature_names = self.scaler.feature_names_in_
        else:
            feature_names = list(features.keys())

        X = pd.DataFrame([features])
        for col in feature_names:
            if col not in X.columns: X[col] = 0
        X = X[feature_names]

        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=X.columns)

        # 3. Base Predictions
        p_xgb = self.xgb_model.predict(X_scaled)[0]
        p_cat = self.cat_model.predict(X_scaled)[0]
        p_lgb = self.lgb_model.predict(X_scaled.values)[0]

        # 4. Ensemble (Ham Model Çıktısı)
        model_rating = (p_xgb * self.weights['xgb']) + \
                       (p_cat * self.weights['cat']) + \
                       (p_lgb * self.weights['lgb'])
        
        model_rating = np.clip(model_rating, 1.0, 5.0)

        # 5. Hybrid Blending (Matematiksel Düzeltme)
        final_rating = self._blend_predictions(model_rating, item.get("aspects", []))

        return round(final_rating, 2)

    def predict_batch(self, items: List[Dict[str, Any]]) -> np.ndarray:
        """Batch prediction."""
        features_list = [self.feature_extractor.extract_features(item) for item in items]

        if hasattr(self.scaler, "feature_names_in_"):
            feature_names = self.scaler.feature_names_in_
        else:
            feature_names = list(features_list[0].keys())

        X = pd.DataFrame(features_list)
        for col in feature_names:
            if col not in X.columns: X[col] = 0
        X = X[feature_names]

        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=X.columns)

        p_xgb = self.xgb_model.predict(X_scaled)
        p_cat = self.cat_model.predict(X_scaled)
        p_lgb = self.lgb_model.predict(X_scaled.values)

        model_ratings = (p_xgb * self.weights['xgb']) + \
                        (p_cat * self.weights['cat']) + \
                        (p_lgb * self.weights['lgb'])

        final_ratings = []
        for i, r in enumerate(model_ratings):
            r = np.clip(r, 1.0, 5.0)
            aspects = items[i].get("aspects", [])
            final_ratings.append(self._blend_predictions(r, aspects))

        return np.array(final_ratings)