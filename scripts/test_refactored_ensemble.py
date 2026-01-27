#!/usr/bin/env python3
"""
Quick test script for refactored ensemble model.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

print("="*60)
print("🧪 TESTING REFACTORED ENSEMBLE MODEL")
print("="*60)

# Test 1: Configuration Loading
print("\n[1/5] Testing configuration loading...")
try:
    from src.model.config import load_config
    config = load_config()
    print(f"✅ Config loaded successfully")
    print(f"   Train path: {config.data.train_json_path}")
    print(f"   Output dir: {config.model.output_dir}")
    print(f"   CV folds: {config.training.cv_folds}")
except Exception as e:
    print(f"❌ Config loading failed: {e}")
    sys.exit(1)

# Test 2: Feature Extractors
print("\n[2/5] Testing feature extractors...")
try:
    from src.model.feature_extractors import ProductionFeatureExtractor

    extractor = ProductionFeatureExtractor(config)

    test_item = {
        'text': 'Amazing product! Love it.',
        'aspects': [
            {'aspect': 'quality', 'sentiment': 'positive'}
        ]
    }

    features = extractor.extract_features(test_item)
    print(f"✅ Feature extraction working")
    print(f"   Extracted {len(features)} features")
    print(f"   Sample features: {list(features.keys())[:5]}")
except Exception as e:
    print(f"❌ Feature extraction failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Data Loader
print("\n[3/5] Testing data loader...")
try:
    from src.data.ensemble_data_loader import EnsembleDataLoader

    # Check if train file exists
    if Path(config.data.train_json_path).exists():
        loader = EnsembleDataLoader(config)
        print(f"✅ Data loader initialized")
        print(f"   Will load from: {config.data.train_json_path}")
    else:
        print(f"⚠️  Train file not found (expected for testing)")
        print(f"   Would load from: {config.data.train_json_path}")
except Exception as e:
    print(f"❌ Data loader failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Ensemble Trainer
print("\n[4/5] Testing ensemble trainer...")
try:
    from src.model.ensemble_trainer import EnsembleTrainer

    trainer = EnsembleTrainer(config)
    print(f"✅ Ensemble trainer initialized")
    print(f"   XGBoost param_grid: {len(config.models.xgboost.param_grid)} params")
    print(f"   Meta model type: {config.models.meta_model.type}")
except Exception as e:
    print(f"❌ Ensemble trainer failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Model Evaluator
print("\n[5/5] Testing model evaluator...")
try:
    from src.model.model_evaluator import ModelEvaluator
    import numpy as np

    evaluator = ModelEvaluator(config)

    # Test with dummy data
    y_true = np.array([4.0, 3.5, 2.0, 5.0, 1.5])
    y_pred = np.array([4.2, 3.3, 2.1, 4.8, 1.7])

    metrics = evaluator.evaluate(y_true, y_pred, split_name="test")
    print(f"✅ Model evaluator working")
    print(f"   Computed metrics: {list(metrics.keys())}")
    print(f"   Test MAE: {metrics['mae']:.4f}")
except Exception as e:
    print(f"❌ Model evaluator failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Summary
print("\n" + "="*60)
print("🎉 ALL TESTS PASSED!")
print("="*60)
print("\n✅ Refactored ensemble model is ready to use")
print("\nNext steps:")
print("  1. Train model: python -m src.training.train_ensemble_refactored")
print("  2. Run inference: python src/inference/ensemble_predictor.py")
print("\n" + "="*60)
