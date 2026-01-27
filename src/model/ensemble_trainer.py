"""
Ensemble model training module.
Handles XGBoost, CatBoost, LightGBM training and stacking.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.utils.class_weight import compute_sample_weight
from typing import Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

from src.model.config import EnsembleModelConfig


class EnsembleTrainer:
    """Train ensemble of gradient boosting models with stacking."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize ensemble trainer.

        Args:
            config: Ensemble model configuration
        """
        self.config = config
        self.xgb_model = None
        self.cat_model = None
        self.lgb_model = None
        self.meta_model = None

        # Ensemble strategy settings
        self.ensemble_method = config.ensemble.method.lower()
        self.blend_weights: Dict[str, float] | None = None
        self.cv_mae_scores: Dict[str, float] = {}

    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Train all base models and meta model.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            sample_weights: Optional sample weights for training

        Returns:
            Dictionary containing trained models and validation predictions
        """
        # Compute sample weights if not provided
        if sample_weights is None and self.config.sample_weights.enabled:
            sample_weights = self._compute_sample_weights(y_train)

        # Train base models
        print("\n" + "="*60)
        print("🚀 TRAINING BASE MODELS")
        print("="*60)

        self.xgb_model, xgb_pred = self._train_xgboost(
            X_train, y_train, X_val, y_val, sample_weights
        )

        self.cat_model, cat_pred = self._train_catboost(
            X_train, y_train, X_val, y_val, sample_weights
        )

        self.lgb_model, lgb_pred = self._train_lightgbm(
            X_train, y_train, X_val, y_val, sample_weights
        )

        # Combine base models according to selected method
        print("\n" + "="*60)
        print("🤝 TRAINING ENSEMBLE COMBINER")
        print("="*60)

        use_meta = self.ensemble_method == "stacking"
        meta_model, oof_preds = self._train_meta_model(
            X_train,
            y_train,
            self.xgb_model,
            self.cat_model,
            self.lgb_model,
            enable_meta=use_meta
        )

        if use_meta:
            self.meta_model = meta_model
            self.cv_mae_scores = self._calculate_cv_mae(oof_preds, y_train)
        else:
            self.meta_model = None
            self.blend_weights, self.cv_mae_scores = self._init_blend_weights(oof_preds, y_train)

        return {
            'xgb_model': self.xgb_model,
            'cat_model': self.cat_model,
            'lgb_model': self.lgb_model,
            'meta_model': self.meta_model,
            'val_predictions': {
                'xgb': xgb_pred,
                'cat': cat_pred,
                'lgb': lgb_pred
            },
            'blend_weights': self.blend_weights,
            'cv_mae': self.cv_mae_scores,
            'ensemble_method': self.ensemble_method
        }

    def _compute_sample_weights(self, y_train: np.ndarray) -> np.ndarray:
        """Compute balanced sample weights."""
        strategy = self.config.sample_weights.strategy
        y_binned = np.round(y_train).astype(int)
        sample_weights = compute_sample_weight(strategy, y_binned)

        print(f"\n⚖️  Sample weights ({strategy}):")
        print(f"   Min: {sample_weights.min():.2f}")
        print(f"   Max: {sample_weights.max():.2f}")
        print(f"   Mean: {sample_weights.mean():.2f}")

        return sample_weights

    def _train_xgboost(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray]
    ) -> Tuple[xgb.XGBRegressor, np.ndarray]:
        """Train XGBoost with hyperparameter search."""
        print("\n🔍 XGBoost Training (Randomized Search)...")

        xgb_config = self.config.models.xgboost

        xgb_model = xgb.XGBRegressor(
            objective=xgb_config.objective,
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs
        )

        random_search = RandomizedSearchCV(
            xgb_model,
            xgb_config.param_grid,
            n_iter=xgb_config.n_iter,
            cv=self.config.training.cv_folds,
            scoring='neg_mean_absolute_error',
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs,
            verbose=0
        )

        # Fit with sample weights if provided
        fit_params = {}
        if sample_weights is not None:
            fit_params['sample_weight'] = sample_weights

        random_search.fit(X_train, y_train, **fit_params)
        best_model = random_search.best_estimator_

        # Evaluate on validation set
        val_pred = best_model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"✅ XGBoost trained")
        print(f"   Best params: {random_search.best_params_}")
        print(f"   Validation MAE: {val_mae:.4f}")

        return best_model, val_pred

    def _train_catboost(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray]
    ) -> Tuple[CatBoostRegressor, np.ndarray]:
        """Train CatBoost model."""
        print("\n🐱 CatBoost Training...")

        cat_config = self.config.models.catboost

        cat_model = CatBoostRegressor(
            iterations=cat_config.iterations,
            learning_rate=cat_config.learning_rate,
            depth=cat_config.depth,
            loss_function=cat_config.loss_function,
            random_state=self.config.training.random_state,
            verbose=False
        )

        # Fit with sample weights if provided
        fit_params = {
            'eval_set': (X_val, y_val),
            'early_stopping_rounds': cat_config.early_stopping_rounds,
            'verbose': False
        }
        if sample_weights is not None:
            fit_params['sample_weight'] = sample_weights

        cat_model.fit(X_train, y_train, **fit_params)

        # Evaluate on validation set
        val_pred = cat_model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"✅ CatBoost trained")
        print(f"   Validation MAE: {val_mae:.4f}")
        print(f"   Best iteration: {cat_model.best_iteration_}")

        return cat_model, val_pred

    def _train_lightgbm(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray]
    ) -> Tuple[lgb.LGBMRegressor, np.ndarray]:
        """Train LightGBM model."""
        print("\n💡 LightGBM Training...")

        lgb_config = self.config.models.lightgbm

        lgb_model = lgb.LGBMRegressor(
            n_estimators=lgb_config.n_estimators,
            learning_rate=lgb_config.learning_rate,
            max_depth=lgb_config.max_depth,
            num_leaves=lgb_config.num_leaves,
            random_state=self.config.training.random_state,
            verbose=-1
        )

        # Fit with sample weights if provided
        fit_params = {
            'eval_set': [(X_val, y_val)],
            'callbacks': [
                lgb.early_stopping(lgb_config.early_stopping_rounds),
                lgb.log_evaluation(0)
            ]
        }
        if sample_weights is not None:
            fit_params['sample_weight'] = sample_weights

        lgb_model.fit(X_train, y_train, **fit_params)

        # Evaluate on validation set
        val_pred = lgb_model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f"✅ LightGBM trained")
        print(f"   Validation MAE: {val_mae:.4f}")
        print(f"   Best iteration: {lgb_model.best_iteration_}")

        return lgb_model, val_pred

    def _train_meta_model(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        xgb_model: xgb.XGBRegressor,
        cat_model: CatBoostRegressor,
        lgb_model: lgb.LGBMRegressor,
        enable_meta: bool = True
    ) -> Tuple[Optional[Any], Dict[str, np.ndarray]]:
        """Generate OOF predictions and optionally train a meta-model."""
        phase = "Stacking Ensemble" if enable_meta else "Generating OOF predictions"
        print(f"\n🤝 {phase}...")

        kf = KFold(
            n_splits=self.config.training.cv_folds,
            shuffle=True,
            random_state=self.config.training.random_state
        )

        X_np = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
        y_np = y_train if isinstance(y_train, np.ndarray) else y_train.to_numpy()
        feature_names = X_train.columns if isinstance(X_train, pd.DataFrame) else None

        xgb_oof = np.zeros(len(y_train))
        cat_oof = np.zeros(len(y_train))
        lgb_oof = np.zeros(len(y_train))

        for fold_idx, (train_ix, val_ix) in enumerate(kf.split(X_np), 1):
            print(f"   Fold {fold_idx}/{self.config.training.cv_folds}...", end=" ")

            X_fold_train, X_fold_val = X_np[train_ix], X_np[val_ix]
            y_fold_train = y_np[train_ix]

            if feature_names is not None:
                X_fold_train = pd.DataFrame(X_fold_train, columns=feature_names)
                X_fold_val = pd.DataFrame(X_fold_val, columns=feature_names)

            xgb_fold = xgb.XGBRegressor(**xgb_model.get_params())
            xgb_fold.fit(X_fold_train, y_fold_train)
            xgb_oof[val_ix] = xgb_fold.predict(X_fold_val)

            cat_fold = CatBoostRegressor(**cat_model.get_params())
            cat_fold.fit(X_fold_train, y_fold_train, verbose=False)
            cat_oof[val_ix] = cat_fold.predict(X_fold_val)

            lgb_fold = lgb.LGBMRegressor(**lgb_model.get_params())
            lgb_fold.fit(X_fold_train, y_fold_train, callbacks=[lgb.log_evaluation(0)])
            lgb_oof[val_ix] = lgb_fold.predict(X_fold_val)

            print("Done")

        oof_preds = {
            'xgb': xgb_oof,
            'cat': cat_oof,
            'lgb': lgb_oof
        }

        if enable_meta:
            X_stack = np.column_stack([xgb_oof, cat_oof, lgb_oof])
            meta_config = self.config.models.meta_model
            if meta_config.type == "Ridge":
                meta_model = Ridge(alpha=meta_config.alpha)
            elif meta_config.type == "Lasso":
                meta_model = Lasso(alpha=meta_config.alpha)
            elif meta_config.type == "ElasticNet":
                meta_model = ElasticNet(alpha=meta_config.alpha)
            else:
                raise ValueError(f"Unknown meta model type: {meta_config.type}")

            meta_model.fit(X_stack, y_train)

            print(f"\n✅ Meta model ({meta_config.type}) trained")
            print(f"   Weights: XGB={meta_model.coef_[0]:.3f}, "
                  f"CAT={meta_model.coef_[1]:.3f}, "
                  f"LGB={meta_model.coef_[2]:.3f}")

            return meta_model, oof_preds

        print("\n✅ OOF predictions ready (meta-model skipped)")
        return None, oof_preds

    def _calculate_cv_mae(self, oof_preds: Dict[str, np.ndarray], y_train: np.ndarray) -> Dict[str, float]:
        """Calculate cross-validated MAE scores for base models."""
        mae_scores = {}
        for name, preds in oof_preds.items():
            mae_scores[name] = mean_absolute_error(y_train, preds)
            print(f"   {name.upper()} CV MAE: {mae_scores[name]:.4f}")
        return mae_scores

    def _init_blend_weights(
        self,
        oof_preds: Dict[str, np.ndarray],
        y_train: np.ndarray
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute inverse-MAE weights for weighted averaging."""
        print("\n⚖️  Initializing performance-weighted blending...")
        mae_scores = self._calculate_cv_mae(oof_preds, y_train)

        inv_scores = {name: 1 / (mae + 1e-6) for name, mae in mae_scores.items()}
        total = sum(inv_scores.values()) or 1.0
        weights = {name: score / total for name, score in inv_scores.items()}

        print(f"   Blend Weights -> XGB: {weights['xgb']:.3f}, CAT: {weights['cat']:.3f}, LGB: {weights['lgb']:.3f}")
        return weights, mae_scores

    def _predict_base_models(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Get base model predictions as a dict."""
        return {
            'xgb': self.xgb_model.predict(X),
            'cat': self.cat_model.predict(X),
            'lgb': self.lgb_model.predict(X)
        }

    def predict(
        self,
        X: pd.DataFrame,
        clip: bool = True
    ) -> np.ndarray:
        """
        Make predictions using the ensemble.

        Args:
            X: Feature dataframe
            clip: Whether to clip predictions to valid rating range

        Returns:
            Array of predictions
        """
        if self.xgb_model is None or self.cat_model is None or self.lgb_model is None:
            raise ValueError("Base models not trained. Call train_all() first.")

        base_preds = self._predict_base_models(X)

        if self.ensemble_method == "stacking":
            if self.meta_model is None:
                raise ValueError("Meta model not trained. Re-run training with stacking method.")
            X_stack = np.column_stack([base_preds['xgb'], base_preds['cat'], base_preds['lgb']])
            ensemble_pred = self.meta_model.predict(X_stack)
        elif self.ensemble_method == "weighted_average":
            if not self.blend_weights:
                raise ValueError("Blend weights not initialized. Re-run training.")
            ensemble_pred = sum(self.blend_weights[name] * preds for name, preds in base_preds.items())
        else:
            raise ValueError(f"Unsupported ensemble method: {self.ensemble_method}")

        if clip:
            clip_config = self.config.ensemble.clip_predictions
            ensemble_pred = np.clip(ensemble_pred, clip_config.min, clip_config.max)

        return ensemble_pred
