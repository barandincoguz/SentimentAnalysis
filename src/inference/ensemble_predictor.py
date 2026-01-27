"""
Inference script for ensemble rating prediction.
Updated to use dynamic weights and Business Rules from config.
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

        # 1. Load Artifacts
        self._load_artifacts()

        # 2. Init Feature Extractor
        self.feature_extractor = ProductionFeatureExtractor(self.config)

        print(f"✅ Ensemble predictor loaded from: {self.model_dir}")
        print(f"⚖️  Active Weights: {self.weights}")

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

    def _apply_business_rules(self, rating: float, aspects: List[Dict]) -> float:
        """
        Applies logic to penalize or boost rating based on business rules.
        """
        if not self.config.business_rules.enabled:
            return rating

        rules = self.config.business_rules
        
        # --- KURAL 1: SINGLE ASPECT CALIBRATION (YENİ) ---
        # "Good", "Bad" gibi kısa yorumlarda puanı düzeltir.
        calibration = rules.single_aspect_correction
        if calibration.get("enabled", True):
            # Sadece 1 aspect varsa ve adı "overall" ise
            if len(aspects) == 1:
                asp = aspects[0]
                aspect_name = asp.get("aspect", "").lower()
                sentiment = asp.get("sentiment", "").lower()
                target_name = calibration.get("target_aspect", "overall")

                if aspect_name == target_name:
                    if sentiment == "positive":
                        min_score = calibration.get("min_positive_score", 4.0)
                        # Eğer model 3.25 verdiyse, bunu 4.0'a çek. Ama model 4.5 verdiyse dokunma.
                        if rating < min_score:
                            # print(f"📈 Boost Applied: 'overall' positive detected. {rating} -> {min_score}")
                            rating = min_score
                    
                    elif sentiment == "negative":
                        max_score = calibration.get("max_negative_score", 2.0)
                        # Eğer model 2.5 verdiyse, bunu 2.0'a çek.
                        if rating > max_score:
                            rating = max_score

        # --- KURAL 2: CRITICAL CONCEPT PENALTY (ESKİ) ---
        concept_map = rules.critical_concepts
        penalty_val = rules.penalties.get("critical_negative_penalty", 1.5)
        rating_cap = rules.penalties.get("max_rating_cap", 3.0)

        penalty_applied = False
        
        for item in aspects:
            asp_name = item.get("aspect", "").lower()
            sentiment = item.get("sentiment", "").lower()

            if sentiment == 'negative':
                for group_name, keywords in concept_map.items():
                    if any(keyword in asp_name for keyword in keywords):
                        rating -= penalty_val
                        if rating > rating_cap:
                            rating = rating_cap
                        penalty_applied = True
                        break 
            
            if penalty_applied:
                break

        return rating 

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

        # 4. Ensemble
        rating = (p_xgb * self.weights['xgb']) + \
                 (p_cat * self.weights['cat']) + \
                 (p_lgb * self.weights['lgb'])

        # 5. Clip (Pre-Rules)
        clip_config = self.config.ensemble.clip_predictions
        rating = np.clip(rating, clip_config.min, clip_config.max)

        # 6. Apply Business Rules
        rating = self._apply_business_rules(rating, item.get("aspects", []))

        # 7. Final Clip
        return float(np.clip(rating, 1.0, 5.0))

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

        ratings = (p_xgb * self.weights['xgb']) + \
                  (p_cat * self.weights['cat']) + \
                  (p_lgb * self.weights['lgb'])

        clip_config = self.config.ensemble.clip_predictions
        ratings = np.clip(ratings, clip_config.min, clip_config.max)

        # Apply Business Rules Row by Row (Batch için loop gereklidir)
        final_ratings = []
        for i, r in enumerate(ratings):
            aspects = items[i].get("aspects", [])
            adjusted_r = self._apply_business_rules(r, aspects)
            final_ratings.append(adjusted_r)

        return np.array(final_ratings)