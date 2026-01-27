"""
Model evaluation and metrics calculation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.model.config import EnsembleModelConfig


class ModelEvaluator:
    """Evaluate ensemble model performance."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize model evaluator.

        Args:
            config: Ensemble model configuration
        """
        self.config = config

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        split_name: str = "test"
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics.

        Args:
            y_true: True target values
            y_pred: Predicted values
            split_name: Name of the data split for logging

        Returns:
            Dictionary of metric name to value
        """
        metrics = {}

        # Primary metric
        metrics['mae'] = mean_absolute_error(y_true, y_pred)

        # Additional metrics
        if 'rmse' in self.config.evaluation.additional_metrics:
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))

        if 'r2' in self.config.evaluation.additional_metrics:
            metrics['r2'] = r2_score(y_true, y_pred)

        # Accuracy metrics
        errors = np.abs(y_true - y_pred)

        if 'accuracy_at_1.0' in self.config.evaluation.additional_metrics:
            metrics['accuracy_at_1.0'] = np.mean(errors <= 1.0)

        if 'accuracy_at_0.5' in self.config.evaluation.additional_metrics:
            metrics['accuracy_at_0.5'] = np.mean(errors <= 0.5)

        return metrics

    def print_metrics(self, metrics: Dict[str, float], split_name: str = "Test") -> None:
        """
        Print evaluation metrics in a formatted way.

        Args:
            metrics: Dictionary of metrics
            split_name: Name of the data split
        """
        print("\n" + "="*60)
        print(f"🏆 {split_name.upper()} SET RESULTS")
        print("="*60)

        for metric_name, value in metrics.items():
            # Format metric name
            display_name = metric_name.upper().replace('_', ' ')

            # Format value
            if 'accuracy' in metric_name:
                display_value = f"{value*100:.2f}%"
            else:
                display_value = f"{value:.4f}"

            print(f"{display_name:<20} {display_value}")

        print("="*60)

    def analyze_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        top_n: int = 10
    ) -> Dict[str, any]:
        """
        Analyze prediction errors.

        Args:
            y_true: True target values
            y_pred: Predicted values
            top_n: Number of worst predictions to return

        Returns:
            Dictionary with error analysis
        """
        errors = y_pred - y_true
        abs_errors = np.abs(errors)

        analysis = {
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'max_error': np.max(abs_errors),
            'min_error': np.min(abs_errors),
            'median_error': np.median(abs_errors),
            'worst_predictions': np.argsort(abs_errors)[-top_n:][::-1]
        }

        # Error by true rating
        error_by_rating = {}
        for rating in range(1, 6):
            mask = np.round(y_true) == rating
            if mask.sum() > 0:
                error_by_rating[f'rating_{rating}'] = {
                    'mae': np.mean(abs_errors[mask]),
                    'count': mask.sum()
                }
        analysis['error_by_rating'] = error_by_rating

        return analysis

    def print_error_analysis(self, analysis: Dict[str, any]) -> None:
        """
        Print error analysis.

        Args:
            analysis: Error analysis dictionary
        """
        print("\n📊 ERROR ANALYSIS")
        print("="*60)
        print(f"Mean Error:        {analysis['mean_error']:>8.4f}")
        print(f"Std Error:         {analysis['std_error']:>8.4f}")
        print(f"Max Error:         {analysis['max_error']:>8.4f}")
        print(f"Min Error:         {analysis['min_error']:>8.4f}")
        print(f"Median Error:      {analysis['median_error']:>8.4f}")

        print("\n📊 MAE by True Rating:")
        for rating_key, stats in analysis['error_by_rating'].items():
            rating = rating_key.split('_')[1]
            print(f"   {rating}★: MAE={stats['mae']:.4f} (n={stats['count']})")
        print()

    def save_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        output_path: str,
        split_name: str = "test"
    ) -> None:
        """
        Save predictions to CSV file.

        Args:
            y_true: True target values
            y_pred: Predicted values
            output_path: Path to save predictions
            split_name: Name of the data split
        """
        if not self.config.logging.save_predictions:
            return

        df = pd.DataFrame({
            'true_rating': y_true,
            'predicted_rating': y_pred,
            'error': y_pred - y_true,
            'abs_error': np.abs(y_pred - y_true)
        })

        output_file = Path(output_path) / f"predictions_{split_name}.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)

        print(f"💾 Predictions saved: {output_file}")

    def plot_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        output_path: Optional[str] = None,
        split_name: str = "test"
    ) -> None:
        """
        Plot prediction scatter plot and error distribution.

        Args:
            y_true: True target values
            y_pred: Predicted values
            output_path: Optional path to save plot
            split_name: Name of the data split
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        axes[0].plot([1, 5], [1, 5], 'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('True Rating')
        axes[0].set_ylabel('Predicted Rating')
        axes[0].set_title(f'{split_name.capitalize()} Set: Predictions vs True')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Error distribution
        errors = y_pred - y_true
        axes[1].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[1].axvline(0, color='r', linestyle='--', lw=2, label='Zero Error')
        axes[1].set_xlabel('Prediction Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'{split_name.capitalize()} Set: Error Distribution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plot_file = Path(output_path) / f"predictions_plot_{split_name}.png"
            plot_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(plot_file, dpi=150, bbox_inches='tight')
            print(f"📊 Plot saved: {plot_file}")
        else:
            plt.show()

        plt.close()


def calculate_feature_importance(
    model,
    feature_names: List[str],
    top_n: Optional[int] = None
) -> pd.DataFrame:
    """
    Calculate and return feature importance.

    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to return (None for all)

    Returns:
        DataFrame with feature importance sorted by importance
    """
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    if top_n:
        importance_df = importance_df.head(top_n)

    return importance_df


def print_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "Top Features"
) -> None:
    """
    Print feature importance table.

    Args:
        importance_df: DataFrame with feature importance
        title: Title for the table
    """
    print(f"\n📊 {title.upper()}")
    print("="*60)
    print(importance_df.to_string(index=False))
    print()


def save_feature_importance(
    importance_df: pd.DataFrame,
    output_path: str,
    model_name: str = "ensemble"
) -> None:
    """
    Save feature importance to CSV.

    Args:
        importance_df: DataFrame with feature importance
        output_path: Directory to save file
        model_name: Name of the model
    """
    output_file = Path(output_path) / f"feature_importance_{model_name}.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(output_file, index=False)
    print(f"💾 Feature importance saved: {output_file}")
