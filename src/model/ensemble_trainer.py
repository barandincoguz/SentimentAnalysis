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
import joblib # Paralel işlem hatası alırsak diye
warnings.filterwarnings('ignore')

from src.model.config import EnsembleModelConfig


class EnsembleTrainer:
    """Train ensemble of gradient boosting models with stacking and Hyperparameter Optimization."""

    def __init__(self, config: EnsembleModelConfig):
        self.config = config
        self.xgb_model = None
        self.cat_model = None
        self.lgb_model = None
        self.meta_model = None
        self.ensemble_method = config.ensemble.method.lower()
        self.blend_weights = None
        self.cv_mae_scores = {}

    def train_all(self, X_train, y_train, X_val, y_val, sample_weights=None):
        """Train all models with RandomizedSearchCV."""
        
        if sample_weights is None and self.config.sample_weights.enabled:
            sample_weights = self._compute_sample_weights(y_train)

        print("\n" + "="*60)
        print("🚀 STARTING HYPERPARAMETER OPTIMIZATION LOOP")
        print("="*60)

        # 1. XGBOOST
        self.xgb_model, xgb_pred = self._train_xgboost(X_train, y_train, X_val, y_val, sample_weights)

        # 2. CATBOOST
        self.cat_model, cat_pred = self._train_catboost(X_train, y_train, X_val, y_val, sample_weights)

        # 3. LIGHTGBM
        self.lgb_model, lgb_pred = self._train_lightgbm(X_train, y_train, X_val, y_val, sample_weights)

        # 4. ENSEMBLE
        print("\n" + "="*60)
        print("🤝 TRAINING ENSEMBLE COMBINER")
        print("="*60)

        use_meta = self.ensemble_method == "stacking"
        meta_model, oof_preds = self._train_meta_model(
            X_train, y_train, 
            self.xgb_model, self.cat_model, self.lgb_model, 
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
            'val_predictions': {'xgb': xgb_pred, 'cat': cat_pred, 'lgb': lgb_pred},
            'blend_weights': self.blend_weights,
            'cv_mae': self.cv_mae_scores
        }

    def _compute_sample_weights(self, y_train):
        y_binned = np.round(y_train).astype(int)
        return compute_sample_weight(self.config.sample_weights.strategy, y_binned)

    # --- XGBOOST (Zaten vardı, temizledik) ---
    def _train_xgboost(self, X_train, y_train, X_val, y_val, sample_weights):
        print("\n🔍 Optimizing XGBoost...")
        cfg = self.config.models.xgboost
        
        model = xgb.XGBRegressor(
            objective=cfg.objective,
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs
        )
        
        search = RandomizedSearchCV(
            model, cfg.param_grid, n_iter=cfg.n_iter,
            cv=self.config.training.cv_folds,
            scoring='neg_mean_absolute_error',
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs,
            verbose=1
        )
        
        fit_params = {}
        if sample_weights is not None: fit_params['sample_weight'] = sample_weights
        
        search.fit(X_train, y_train, **fit_params)
        
        print(f"✅ XGB Best: {search.best_params_}")
        best_model = search.best_estimator_
        val_pred = best_model.predict(X_val)
        return best_model, val_pred

    # --- CATBOOST (ARTIK OPTİMİZE EDİLİYOR) ---
    def _train_catboost(self, X_train, y_train, X_val, y_val, sample_weights):
        print("\n🐱 Optimizing CatBoost...")
        cfg = self.config.models.catboost
        
        # Temel model
        model = CatBoostRegressor(
            iterations=cfg.iterations,
            loss_function=cfg.loss_function,
            random_state=self.config.training.random_state,
            verbose=False,
            allow_writing_files=False
        )
        
        # Randomized Search
        search = RandomizedSearchCV(
            model, cfg.param_grid, n_iter=cfg.n_iter,
            cv=self.config.training.cv_folds,
            scoring='neg_mean_absolute_error',
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs, # CatBoost kendi paralelliğini yönetir ama CV için gerekli
            verbose=1
        )
        
        fit_params = {}
        if sample_weights is not None: fit_params['sample_weight'] = sample_weights
        
        # CatBoost fit
        search.fit(X_train, y_train, **fit_params)
        
        print(f"✅ CatBoost Best: {search.best_params_}")
        best_model = search.best_estimator_
        val_pred = best_model.predict(X_val)
        return best_model, val_pred

    # --- LIGHTGBM (ARTIK OPTİMİZE EDİLİYOR) ---
    def _train_lightgbm(self, X_train, y_train, X_val, y_val, sample_weights):
        print("\n💡 Optimizing LightGBM...")
        cfg = self.config.models.lightgbm
        
        model = lgb.LGBMRegressor(
            n_estimators=cfg.n_estimators,
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs,
            verbose=-1
        )
        
        search = RandomizedSearchCV(
            model, cfg.param_grid, n_iter=cfg.n_iter,
            cv=self.config.training.cv_folds,
            scoring='neg_mean_absolute_error',
            random_state=self.config.training.random_state,
            n_jobs=self.config.training.n_jobs,
            verbose=1
        )
        
        fit_params = {
            'callbacks': [lgb.log_evaluation(0)] # Sessiz mod
        }
        if sample_weights is not None: fit_params['sample_weight'] = sample_weights
        
        search.fit(X_train, y_train, **fit_params)
        
        print(f"✅ LightGBM Best: {search.best_params_}")
        best_model = search.best_estimator_
        val_pred = best_model.predict(X_val)
        return best_model, val_pred

    # ... (Meta model ve diğer yardımcı fonksiyonlar aynı kalacak) ...
    # Lütfen dosyanın geri kalanını (train_meta_model, init_blend_weights vb.) koru.
    # Eğer onların da kodunu istersen söyle, atarım ama onlar değişmedi.
    
    def _train_meta_model(self, X_train, y_train, xgb_model, cat_model, lgb_model, enable_meta=True):
        # (Bu kısım senin eski kodundakiyle birebir aynı kalmalı)
        # Sadece Stacking mantığını içeriyor
        print(f"\n🤝 {'Stacking Ensemble' if enable_meta else 'Generating OOF preds'}...")
        kf = KFold(n_splits=self.config.training.cv_folds, shuffle=True, random_state=self.config.training.random_state)
        
        # DataFrame/Numpy dönüşümleri...
        X_np = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
        y_np = y_train if isinstance(y_train, np.ndarray) else y_train.to_numpy()
        feat_names = X_train.columns if isinstance(X_train, pd.DataFrame) else None
        
        xgb_oof, cat_oof, lgb_oof = np.zeros(len(y_train)), np.zeros(len(y_train)), np.zeros(len(y_train))
        
        for fold, (t_ix, v_ix) in enumerate(kf.split(X_np), 1):
            X_tr, X_va = X_np[t_ix], X_np[v_ix]
            y_tr = y_np[t_ix]
            if feat_names is not None:
                X_tr = pd.DataFrame(X_tr, columns=feat_names)
                X_va = pd.DataFrame(X_va, columns=feat_names)
            
            # Modelleri klonla ve eğit
            xgb.XGBRegressor(**xgb_model.get_params()).fit(X_tr, y_tr).predict(X_va) # Basitleştirildi
            # Not: Burada RandomizedSearch'ten çıkan best_params'ı kullanıyoruz.
            # Performans için burada tekrar Search YAPMIYORUZ, bulunan en iyi parametrelerle CV yapıyoruz.
            
            m_xgb = xgb.XGBRegressor(**xgb_model.get_params())
            m_xgb.fit(X_tr, y_tr)
            xgb_oof[v_ix] = m_xgb.predict(X_va)
            
            m_cat = CatBoostRegressor(**cat_model.get_params())
            m_cat.fit(X_tr, y_tr, verbose=False)
            cat_oof[v_ix] = m_cat.predict(X_va)
            
            m_lgb = lgb.LGBMRegressor(**lgb_model.get_params())
            m_lgb.fit(X_tr, y_tr, callbacks=[lgb.log_evaluation(0)])
            lgb_oof[v_ix] = m_lgb.predict(X_va)
            
        oof_preds = {'xgb': xgb_oof, 'cat': cat_oof, 'lgb': lgb_oof}
        
        if enable_meta:
            X_stack = np.column_stack([xgb_oof, cat_oof, lgb_oof])
            meta = Ridge(alpha=self.config.models.meta_model.alpha)
            meta.fit(X_stack, y_train)
            return meta, oof_preds
            
        return None, oof_preds

    def _calculate_cv_mae(self, oof_preds, y_train):
        scores = {}
        for k, v in oof_preds.items():
            scores[k] = mean_absolute_error(y_train, v)
        return scores

    def _init_blend_weights(self, oof_preds, y_train):
        scores = self._calculate_cv_mae(oof_preds, y_train)
        inv = {k: 1/(v+1e-6) for k,v in scores.items()}
        total = sum(inv.values())
        weights = {k: v/total for k,v in inv.items()}
        return weights, scores