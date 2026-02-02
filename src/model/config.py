"""
Configuration management for ensemble rating prediction model.
Provides type-safe configuration loading with validation.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from pathlib import Path


@dataclass
class DataConfig:
    """Data paths configuration."""
    train_json_path: str
    val_json_path: str
    test_json_path: str


@dataclass
class ModelConfig:
    """Model output paths configuration."""
    output_dir: str
    experiment_dir: str


@dataclass
class TrainingConfig:
    """Training parameters configuration."""
    test_size: float
    random_state: int
    cv_folds: int
    n_jobs: int


@dataclass
class SampleWeightsConfig:
    """Sample weighting configuration."""
    enabled: bool
    strategy: str


@dataclass
class ConfidenceWeights:
    """Confidence calculation weights."""
    quality_score: float
    text_word_count: float
    aspect_total: float


@dataclass
class TextConfig:
    """Text feature configuration."""
    word_count_normalize: int


@dataclass
class SentimentLexicon:
    """Sentiment lexicon configuration."""
    strong_positive: List[str]
    strong_negative: List[str]
    uncertainty_markers: List[str]
    negation_words: List[str]
    contrast_words: List[str]
    intensifiers: List[str]
    diminishers: List[str]
    subjective_markers: List[str]
    extreme_words: List[str]


@dataclass
class QualityPenalties:
    """Quality penalty weights."""
    generic: float
    verb: float


@dataclass
class AspectQualityConfig:
    """Aspect quality configuration."""
    generic_aspects: List[str]
    verb_aspects: List[str]
    quality_penalties: QualityPenalties


@dataclass
class FeaturesConfig:
    """Feature engineering configuration."""
    quality_threshold: float
    confidence_weights: ConfidenceWeights
    text: TextConfig
    sentiment_lexicon: SentimentLexicon
    aspect_quality: AspectQualityConfig


@dataclass
class XGBoostConfig:
    objective: str
    param_grid: Dict[str, List[Any]]
    n_iter: int


@dataclass
class CatBoostConfig:
    loss_function: str
    iterations: int
    early_stopping_rounds: int
    n_iter: int  # YENİ
    param_grid: Dict[str, List[Any]] # YENİ
    # learning_rate ve depth'i kaldırdık çünkü artık grid içinde


@dataclass
class LightGBMConfig:
    n_estimators: int
    early_stopping_rounds: int
    n_iter: int # YENİ
    param_grid: Dict[str, List[Any]] # YENİ
    # learning_rate vb. kaldırdık, grid içinde


@dataclass
class MetaModelConfig:
    """Meta model configuration."""
    type: str
    alpha: float


@dataclass
class ModelsConfig:
    """All models configuration."""
    xgboost: XGBoostConfig
    catboost: CatBoostConfig
    lightgbm: LightGBMConfig
    meta_model: MetaModelConfig


@dataclass
class ClipPredictions:
    """Prediction clipping configuration."""
    min: float
    max: float


@dataclass
class EnsembleConfig:
    """Ensemble strategy configuration."""
    method: str
    clip_predictions: ClipPredictions


@dataclass
class EvaluationConfig:
    """Evaluation metrics configuration."""
    primary_metric: str
    additional_metrics: List[str]


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str
    save_predictions: bool
    save_feature_importance: bool
    top_features_count: int


@dataclass
class ExperimentTrackingConfig:
    """Experiment tracking configuration."""
    enabled: bool
    backend: str
    experiment_name: str
    run_name_prefix: str


# --- YENİ EKLENEN SINIF (Business Rules) ---
@dataclass
class BusinessRulesConfig:
    """Business logic configuration."""
    enabled: bool = True
    critical_concepts: dict = field(default_factory=dict)
    penalties: dict = field(default_factory=dict)
    aspect_weights: dict = field(default_factory=dict)
    # YENİ ALAN:
    single_aspect_correction: dict = field(default_factory=lambda: {
        "enabled": True, 
        "target_aspect": "overall", 
        "min_positive_score": 4.2, 
        "max_negative_score": 2.8
    })


@dataclass
class EnsembleModelConfig:
    """Complete ensemble model configuration."""
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    sample_weights: SampleWeightsConfig
    features: FeaturesConfig
    models: ModelsConfig
    ensemble: EnsembleConfig
    evaluation: EvaluationConfig
    logging: LoggingConfig
    experiment_tracking: ExperimentTrackingConfig
    # DÜZELTME: business_rules buraya eklendi
    business_rules: BusinessRulesConfig


class ConfigLoader:
    """Load and validate configuration from YAML file."""

    def __init__(self, config_path: Optional[str] = None, base_dir: Optional[str] = None):
        if config_path is None:
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent
            config_path = project_root / "configs" / "ensemble_config.yaml"

        self.config_path = Path(config_path)
        if not self.config_path.exists():
            # Fallback path check
            alt_path = Path("src/config.yaml")
            if alt_path.exists():
                self.config_path = alt_path
            else:
                raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        if base_dir is None:
            self.base_dir = self.config_path.parent.parent
        else:
            self.base_dir = Path(base_dir)

    def load(self) -> EnsembleModelConfig:
        """Load and parse configuration file."""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        config_dict = self._resolve_paths(config_dict)

        # DÜZELTME: Business Rules Parsing Mantığı Eklendi
        # Eğer YAML'da business_rules yoksa boş default oluştur
        br_config = config_dict.get('business_rules', {})
        business_rules_obj = BusinessRulesConfig(
            enabled=br_config.get('enabled', True),
            critical_concepts=br_config.get('critical_concepts', {}),
            penalties=br_config.get('penalties', {}),
            aspect_weights=br_config.get('aspect_weights', {})
        )

        config = EnsembleModelConfig(
            data=DataConfig(**config_dict['data']),
            model=ModelConfig(**config_dict['model']),
            training=TrainingConfig(**config_dict['training']),
            sample_weights=SampleWeightsConfig(**config_dict['sample_weights']),
            features=self._parse_features(config_dict['features']),
            models=self._parse_models(config_dict['models']),
            ensemble=EnsembleConfig(
                method=config_dict['ensemble']['method'],
                clip_predictions=ClipPredictions(**config_dict['ensemble']['clip_predictions'])
            ),
            evaluation=EvaluationConfig(**config_dict['evaluation']),
            logging=LoggingConfig(**config_dict['logging']),
            experiment_tracking=ExperimentTrackingConfig(**config_dict['experiment_tracking']),
            # DÜZELTME: Yüklenen objeyi buraya veriyoruz
            business_rules=business_rules_obj
        )

        return config

    def _resolve_paths(self, config_dict: Dict) -> Dict:
        """Resolve relative paths to absolute paths."""
        for key in ['train_json_path', 'val_json_path', 'test_json_path']:
            if key in config_dict.get('data', {}):
                path = config_dict['data'][key]
                if not os.path.isabs(path):
                    config_dict['data'][key] = str(self.base_dir / path)

        for key in ['output_dir', 'experiment_dir']:
            if key in config_dict.get('model', {}):
                path = config_dict['model'][key]
                if not os.path.isabs(path):
                    config_dict['model'][key] = str(self.base_dir / path)

        return config_dict

    def _parse_features(self, features_dict: Dict) -> FeaturesConfig:
        return FeaturesConfig(
            quality_threshold=features_dict['quality_threshold'],
            confidence_weights=ConfidenceWeights(**features_dict['confidence_weights']),
            text=TextConfig(**features_dict['text']),
            sentiment_lexicon=SentimentLexicon(**features_dict['sentiment_lexicon']),
            aspect_quality=AspectQualityConfig(
                generic_aspects=features_dict['aspect_quality']['generic_aspects'],
                verb_aspects=features_dict['aspect_quality']['verb_aspects'],
                quality_penalties=QualityPenalties(**features_dict['aspect_quality']['quality_penalties'])
            )
        )

    def _parse_models(self, models_dict: Dict) -> ModelsConfig:
        return ModelsConfig(
            xgboost=XGBoostConfig(**models_dict['xgboost']),
            catboost=CatBoostConfig(**models_dict['catboost']),
            lightgbm=LightGBMConfig(**models_dict['lightgbm']),
            meta_model=MetaModelConfig(**models_dict['meta_model'])
        )


def load_config(config_path: Optional[str] = None) -> EnsembleModelConfig:
    loader = ConfigLoader(config_path)
    return loader.load()
