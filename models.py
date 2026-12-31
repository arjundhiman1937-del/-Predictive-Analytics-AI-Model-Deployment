"""
Model Training Module - Trains multiple ML and DL models.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from pathlib import Path
import joblib

# Scikit-learn models
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks


class ModelTrainer:
    """Base class for model training."""
    
    def __init__(self, model_name: str, model=None, params: Optional[Dict] = None):
        self.model_name = model_name
        self.params = params or {}
        self.model = None
        self.training_history = None
        
    def train(self, X: pd.DataFrame, y: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None) -> Dict:
        """Train the model and return training metrics."""
        raise NotImplementedError
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        return self.model.predict(X)
    
    def save_model(self, path: Optional[Path] = None) -> Path:
        """Save the trained model."""
        save_path = path or Path(f"models/{self.model_name}_best.joblib")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, save_path)
        print(f"  ✓ Model saved to: {save_path}")
        return save_path
    
    def load_model(self, path: Path) -> None:
        """Load a trained model."""
        if path.exists():
            self.model = joblib.load(path)
            print(f"  ✓ Model loaded from: {path}")
        else:
            raise FileNotFoundError(f"Model not found: {path}")


class LinearModelTrainer(ModelTrainer):
    """Train linear models (Linear Regression, Logistic Regression)."""
    
    def __init__(self, model_type: str = 'linear_regression', **kwargs):
        self.model_type = model_type
        super().__init__(f"{model_type}_trainer")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None) -> Dict:
        """Train linear model."""
        if self.model_type == 'linear_regression':
            self.model = LinearRegression(**self.params)
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(**self.params, max_iter=1000)
        else:
            raise ValueError(f"Unsupported linear model type: {self.model_type}")
        
        self.model.fit(X_train, y_train)
        
        metrics = {
            'model_name': self.model_name,
            'train_r2': self.model.score(X_train, y_train) if hasattr(self.model, 'score') else 'N/A',
        }
        
        if X_val is not None and y_val is not None:
            metrics['val_r2'] = self.model.score(X_val, y_val)
        
        self.training_history = metrics
        return metrics


class TreeModelTrainer(ModelTrainer):
    """Train tree-based models."""
    
    def __init__(self, model_type: str = 'random_forest', **kwargs):
        self.model_type = model_type
        super().__init__(f"{model_type}_trainer")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None) -> Dict:
        """Train tree-based model."""
        if self.model_type == 'random_forest_regressor':
            self.model = RandomForestRegressor(**self.params, random_state=42)
        elif self.model_type == 'random_forest_classifier':
            self.model = RandomForestClassifier(**self.params, random_state=42)
        elif self.model_type == 'decision_tree_regressor':
            self.model = DecisionTreeRegressor(**self.params, random_state=42)
        elif self.model_type == 'decision_tree_classifier':
            self.model = DecisionTreeClassifier(**self.params, random_state=42)
        elif self.model_type == 'gradient_boosting_regressor':
            self.model = GradientBoostingRegressor(**self.params, random_state=42)
        elif self.model_type == 'gradient_boosting_classifier':
            self.model = GradientBoostingClassifier(**self.params, random_state=42)
        else:
            raise ValueError(f"Unsupported tree model type: {self.model_type}")
        
        self.model.fit(X_train, y_train)
        
        metrics = {
            'model_name': self.model_name,
            'train_r2': self.model.score(X_train, y_train) if hasattr(self.model, 'score') else 'N/A',
        }
        
        if X_val is not None and y_val is not None:
            metrics['val_r2'] = self.model.score(X_val, y_val)
        
        self.training_history = metrics
        return metrics


class NeuralNetworkTrainer(ModelTrainer):
    """Train neural networks using TensorFlow/Keras."""
    
    def __init__(self, model_type: str = 'mlp', input_dim: int = None, **kwargs):
        self.model_type = model_type
        self.input_dim = input_dim
        super().__init__(f"{model_type}_nn_trainer")
        
    def _build_model(self, input_dim: int, output_dim: int = 1, problem_type: str = 'regression') -> models.Model:
        """Build neural network architecture."""
        model = models.Sequential()
        
        if self.model_type == 'mlp':
            model.add(layers.Dense(64, activation='relu', input_dim=input_dim))
            model.add(layers.Dense(32, activation='relu'))
        elif self.model_type == 'deep':
            model.add(layers.Dense(128, activation='relu', input_dim=input_dim))
            model.add(layers.Dense(64, activation='relu'))
            model.add(layers.Dense(32, activation='relu'))
        elif self.model_type == 'shallow':
            model.add(layers.Dense(32, activation='relu', input_dim=input_dim))
        else:
            model.add(layers.Dense(64, activation='relu', input_dim=input_dim))
        
        # Output layer
        if problem_type == 'regression':
            model.add(layers.Dense(1, activation='linear'))
        elif problem_type == 'binary_classification':
            model.add(layers.Dense(1, activation='sigmoid'))
        elif problem_type == 'multiclass_classification':
            model.add(layers.Dense(output_dim, activation='softmax'))
        
        return model
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              epochs: int = 50, batch_size: int = 32, problem_type: str = 'regression') -> Dict:
        """Train neural network."""
        input_dim = X_train.shape[1]
        output_dim = len(np.unique(y_train)) if problem_type == 'multiclass_classification' else 1
        
        self.model = self._build_model(input_dim, output_dim, problem_type)
        
        # Compile model
        if problem_type == 'binary_classification':
            self.model.compile(optimizer='adam', 
                              loss='binary_crossentropy', 
                              metrics=['accuracy'])
        elif problem_type == 'regression':
            self.model.compile(optimizer='adam', loss='mean_squared_error')
        elif problem_type == 'multiclass_classification':
            self.model.compile(optimizer='adam', 
                              loss='sparse_categorical_crossentropy', 
                              metrics=['accuracy'])
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Extract metrics
        metrics = {
            'model_name': self.model_name,
            'final_loss': float(history.history['loss'][-1]),
        }
        
        if 'accuracy' in history.history:
            metrics['final_accuracy'] = float(history.history['accuracy'][-1])
        if validation_data and 'val_accuracy' in history.history:
            metrics['val_accuracy'] = float(history.history['val_accuracy'][-1])
        if 'val_loss' in history.history:
            metrics['val_loss'] = float(history.history['val_loss'][-1])
        
        self.training_history = history.history
        return metrics


class ModelComparator:
    """Compare multiple models and select the best one."""
    
    def __init__(self, models: List[ModelTrainer], X_train: pd.DataFrame, y_train: pd.Series,
                 X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        self.models = models
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.comparison_results = []
        
    def compare_all(self) -> pd.DataFrame:
        """Train and compare all models."""
        results = []
        
        for model in self.models:
            try:
                metrics = model.train(self.X_train, self.y_train, 
                                    self.X_val, self.y_val)
                metrics['model_type'] = model.model_name
                results.append(metrics)
                print(f"  ✓ Trained {model.model_name}: "
                      f"Train R2={metrics.get('train_r2', 'N/A'):.4f}, "
                      f"Val R2={metrics.get('val_r2', 'N/A'):.4f}")
            except Exception as e:
                print(f"  ✗ Failed to train {model.model_name}: {str(e)[:50]}")
                results.append({
                    'model_name': model.model_name,
                    'model_type': model.model_name,
                    'error': str(e)
                })
        
        self.comparison_results = results
        
        # Create comparison DataFrame
        df_results = pd.DataFrame(results)
        
        # Sort by validation R2 if available, otherwise train R2
        if 'val_r2' in df_results.columns and df_results['val_r2'].notna().any():
            df_results = df_results.sort_values('val_r2', ascending=False)
        elif 'train_r2' in df_results.columns:
            df_results = df_results.sort_values('train_r2', ascending=False)
        
        return df_results
    
    def get_best_model(self) -> ModelTrainer:
        """Get the best performing model."""
        if not self.comparison_results:
            raise ValueError("No models have been trained yet.")
        
        df_results = pd.DataFrame(self.comparison_results)
        
        # Filter out errored models
        valid_models = df_results[~df_results.get('error', pd.Series(dtype=bool))]
        
        if valid_models.empty:
            raise ValueError("All models failed to train.")
        
        # Get best model based on validation score
        if 'val_r2' in valid_models.columns:
            best_idx = valid_models['val_r2'].idxmax()
        else:
            best_idx = valid_models['train_r2'].idxmax()
        
        best_model_name = valid_models.loc[best_idx, 'model_name']
        
        # Return the actual model trainer
        for model in self.models:
            if model.model_name == best_model_name:
                return model
        
        raise ValueError(f"Could not find model: {best_model_name}")


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Evaluate regression model performance."""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2)
    }


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray, 
                           y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Evaluate classification model performance."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
    }
    
    if y_prob is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics['roc_auc'] = None
    
    return metrics


def plot_model_comparison(comparison_df: pd.DataFrame, metric: str = 'val_r2'):
    """Plot model comparison results."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(12, 6))
    
    metric_col = metric if metric in comparison_df.columns else 'train_r2'
    
    plot_df = comparison_df.dropna(subset=[metric_col])
    
    if plot_df.empty:
        print("  No valid data to plot.")
        return
    
    plot_df = plot_df.sort_values(metric_col, ascending=False)
    
    sns.barplot(data=plot_df, x='model_name', y=metric_col)
    plt.title(f'Model Comparison - {metric_col.replace("_", " ").title()}')
    plt.xlabel('Model')
    plt.ylabel(metric_col.replace('_', ' ').title())
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()