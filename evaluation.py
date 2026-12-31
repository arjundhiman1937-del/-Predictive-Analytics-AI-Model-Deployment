"""
Model Evaluation Module - Comprehensive evaluation metrics and comparison tools.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from ..project_complete.models import evaluate_regression, evaluate_classification


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_prob: Optional[np.ndarray] = None,
                 problem_type: str = 'regression'):
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_prob = y_prob
        self.problem_type = problem_type
        self.metrics = {}
        self.confusion_matrix = None
        
    def calculate_all_metrics(self) -> Dict[str, Any]:
        """Calculate all relevant metrics based on problem type."""
        if self.problem_type == 'regression':
            self.metrics = evaluate_regression(self.y_true, self.y_pred)
        elif self.problem_type == 'classification':
            self.metrics = evaluate_classification(
                self.y_true, self.y_pred, self.y_prob
            )
        elif self.problem_type == 'binary_classification':
            self.metrics = evaluate_classification(
                self.y_true, self.y_pred, self.y_prob
            )
        
        return self.metrics
    
    def generate_classification_report(self) -> Dict[str, any]:
        """Generate detailed classification report."""
        from sklearn.metrics import classification_report, confusion_matrix, 
                                      accuracy_score, precision_recall_fscore_support
        
        accuracy = accuracy_score(self.y_true, self.y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, self.y_pred, average='weighted', zero_division=0
        )
        
        report = {
            'accuracy': float(accuracy),
            'precision_weighted': float(precision),
            'recall_weighted': float(recall),
            'f1_weighted': float(f1),
            'confusion_matrix': confusion_matrix(self.y_true, self.y_pred).tolist(),
        }
        
        # Per-class metrics (if manageable number of classes)
        unique_classes = sorted(np.unique(self.y_true))
        if len(unique_classes) <= 10:
            report['classification_report'] = classification_report(
                self.y_true, self.y_pred, output_dict=True, zero_division=0
            )
        else:
            report['classification_report'] = classification_report(
                self.y_true, self.y_pred, output_dict=False, zero_division=0
            )
        
        return report
    
    def plot_confusion_matrix(self, save_path: Optional[Path] = None) -> None:
        """Plot confusion matrix."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        unique_classes = sorted(np.unique(self.y_true))
        class_labels = [str(c) for c in unique_classes]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d',
            cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Confusion matrix saved to: {save_path}")
        plt.show()
    
    def plot_actual_vs_predicted(self, save_path: Optional[Path] = None) -> None:
        """Plot actual vs predicted values for regression."""
        plt.figure(figsize=(10, 8))
        
        plt.scatter(self.y_true, self.y_pred, alpha=0.6, color='blue', label='Predictions')
        plt.plot([self.y_true.min(), self.y_true.max()], 
                 [self.y_true.min(), self.y_true.max()], 
                 'r--', lw=2, label='Perfect Fit')
        
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted Values')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Actual vs predicted plot saved to: {save_path}")
        plt.show()
    
    def plot_residuals(self, save_path: Optional[Path] = None) -> None:
        """Plot residuals analysis."""
        residuals = self.y_true - self.y_pred
        
        plt.figure(figsize=(12, 5))
        
        # Residuals vs predicted
        plt.subplot(1, 2, 1)
        plt.scatter(self.y_pred, residuals, alpha=0.6, color='green')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted')
        plt.grid(True, alpha=0.3)
        
        # Residuals distribution
        plt.subplot(1, 2, 2)
        sns.histplot(residuals, kde=True, bins=30, color='purple')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Residuals Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Residuals plot saved to: {save_path}")
        plt.show()


class ModelComparisonEngine:
    """Engine for comparing multiple models comprehensively."""
    
    def __init__(self, results_dict: Dict[str, Dict]):
        self.results_dict = results_dict
        self.comparison_df = None
        self.best_model = None
        
    def create_comparison_dataframe(self) -> pd.DataFrame:
        """Create comparison DataFrame from results."""
        rows = []
        
        for model_name, metrics in self.results_dict.items():
            row = {'model': model_name}
            row.update(metrics)
            rows.append(row)
        
        self.comparison_df = pd.DataFrame(rows)
        return self.comparison_df
    
    def rank_models(self, metric: str = 'accuracy', ascending: bool = False) -> pd.DataFrame:
        """Rank models by a specific metric."""
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        if metric not in self.comparison_df.columns:
            raise ValueError(f"Metric '{metric}' not found in results.")
        
        ranked = self.comparison_df.sort_values(by=metric, ascending=ascending)
        return ranked
    
    def select_best_model(self, metric: str = 'accuracy') -> str:
        """Select the best model based on a metric."""
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        best_idx = self.comparison_df[metric].idxmax()
        self.best_model = self.comparison_df.loc[best_idx, 'model']
        return self.best_model
    
    def generate_comparison_report(self) -> str:
        """Generate a comprehensive comparison report."""
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        report_lines = [
            "=" * 60,
            "MODEL COMPARISON REPORT",
            "=" * 60,
            f"\nTotal models compared: {len(self.comparison_df)}",
            "\n" + "=" * 60,
            "Model Ranking by Accuracy (descending):",
            "=" * 60
        ]
        
        ranked = self.rank_models('accuracy', ascending=False)
        for idx, row in ranked.iterrows():
            report_lines.append(
                f"{idx + 1}. {row['model']}: Accuracy = {row['accuracy']:.4f}"
            )
        
        report_lines.extend([
            "\n" + "=" * 60,
            "Summary:",
            "=" * 60,
            f"Best model: {self.select_best_model('accuracy')}",
            "\nDetailed metrics per model:",
        ])
        
        for _, row in self.comparison_df.iterrows():
            report_lines.append(
                f"\n{row['model']}:"
            )
            for metric, value in row.items():
                if metric != 'model':
                    report_lines.append(f"  {metric}: {value:.4f}")
        
        return "\n".join(report_lines)