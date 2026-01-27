"""
Data loading and preprocessing for ensemble rating prediction.
"""

import json
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from pathlib import Path

from src.model.config import EnsembleModelConfig
from src.model.feature_extractors import ProductionFeatureExtractor


class EnsembleDataLoader:
    """Load and process data for ensemble training."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize data loader.

        Args:
            config: Ensemble model configuration
        """
        self.config = config
        self.feature_extractor = ProductionFeatureExtractor(config)

    def load_and_process(self, json_path: str, verbose: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
        """
        Load and extract features from JSON data.

        Args:
            json_path: Path to JSON file containing reviews
            verbose: Whether to print progress information

        Returns:
            Tuple of (features_df, targets, raw_data)
        """
        if verbose:
            print(f"📂 Loading: {json_path}")

        # Load JSON data
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle different JSON structures
        if isinstance(data, dict):
            data = data.get('samples', data.get('data', data))

        if verbose:
            print(f"📊 Total samples: {len(data)}")

        rows = []
        targets = []
        skipped_count = 0

        if verbose:
            print("⚙️  Feature Engineering...")

        for item in data:
            rating = item.get('rating')
            if rating is None:
                skipped_count += 1
                continue

            try:
                feats = self.feature_extractor.extract_features(item)
                if feats:
                    rows.append(feats)
                    targets.append(float(rating))
            except Exception as e:
                if verbose:
                    print(f"⚠️  Skipped sample due to error: {e}")
                skipped_count += 1
                continue

        df = pd.DataFrame(rows)
        y = np.array(targets)

        if verbose:
            print(f"✅ Processed: {len(df)} samples")
            print(f"⚠️  Skipped: {skipped_count} samples")
            print(f"📊 Features: {len(df.columns)}")

        return df, y, data

    def load_train_data(self, verbose: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
        """Load training data."""
        return self.load_and_process(self.config.data.train_json_path, verbose)

    def load_val_data(self, verbose: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
        """Load validation data."""
        return self.load_and_process(self.config.data.val_json_path, verbose)

    def load_test_data(self, verbose: bool = True) -> Tuple[pd.DataFrame, np.ndarray, List[Dict]]:
        """Load test data."""
        return self.load_and_process(self.config.data.test_json_path, verbose)


def validate_data(X: pd.DataFrame, y: np.ndarray, split_name: str = "data") -> None:
    """
    Validate loaded data for common issues.

    Args:
        X: Feature dataframe
        y: Target array
        split_name: Name of the data split for logging
    """
    print(f"\n🔍 Validating {split_name}...")

    # Check for NaN values
    nan_features = X.columns[X.isna().any()].tolist()
    if nan_features:
        print(f"⚠️  Warning: NaN values found in features: {nan_features}")
        print(f"   Filling NaN with 0...")
        X.fillna(0, inplace=True)

    # Check for infinite values
    inf_features = X.columns[np.isinf(X).any()].tolist()
    if inf_features:
        print(f"⚠️  Warning: Infinite values found in features: {inf_features}")
        print(f"   Replacing inf with 0...")
        X.replace([np.inf, -np.inf], 0, inplace=True)

    # Check target distribution
    print(f"\n📊 Target Distribution:")
    print(f"   Min: {y.min():.2f}")
    print(f"   Max: {y.max():.2f}")
    print(f"   Mean: {y.mean():.2f}")
    print(f"   Std: {y.std():.2f}")

    # Rating distribution
    unique, counts = np.unique(np.round(y).astype(int), return_counts=True)
    print(f"\n⭐ Rating Distribution:")
    for rating, count in zip(unique, counts):
        pct = (count / len(y)) * 100
        print(f"   {rating}★: {count} ({pct:.1f}%)")

    print(f"✅ Validation complete\n")


def get_feature_groups(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Group features by category for analysis.

    Args:
        df: Feature dataframe

    Returns:
        Dictionary mapping category names to feature lists
    """
    feature_groups = {
        'aspect': [],
        'quality': [],
        'text': [],
        'interaction': [],
        'other': []
    }

    for col in df.columns:
        if col.startswith('aspect_'):
            feature_groups['aspect'].append(col)
        elif col.startswith('quality_'):
            feature_groups['quality'].append(col)
        elif col.startswith('text_'):
            feature_groups['text'].append(col)
        elif col in ['sentiment_alignment', 'confidence']:
            feature_groups['interaction'].append(col)
        else:
            feature_groups['other'].append(col)

    return feature_groups


def print_feature_summary(df: pd.DataFrame) -> None:
    """
    Print summary of feature groups.

    Args:
        df: Feature dataframe
    """
    groups = get_feature_groups(df)

    print("\n📊 Feature Summary:")
    print(f"{'Category':<15} {'Count':<10}")
    print("-" * 25)
    for category, features in groups.items():
        print(f"{category.capitalize():<15} {len(features):<10}")
    print(f"{'Total':<15} {len(df.columns):<10}")
    print()
