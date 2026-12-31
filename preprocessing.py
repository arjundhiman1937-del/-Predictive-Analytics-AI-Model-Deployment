"""
Advanced Preprocessing and Feature Engineering Module
Handles data cleaning, transformation, and sophisticated feature creation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple, Optional, List, Dict, Any


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer for domain-specific feature engineering."""
    
    def __init__(self, feature_config: Optional[Dict] = None):
        self.feature_config = feature_config or {}
        self.scalers = {}
        self.encoders = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'DomainFeatureEngineer':
        """Fit the feature engineer on training data."""
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        if numeric_cols:
            self.scalers['numeric'] = StandardScaler()
            self.scalers['numeric'].fit(X[numeric_cols])
        
        if categorical_cols:
            self.encoders['categorical'] = LabelEncoder()
            all_cat_values = X[categorical_cols].values.flatten()
            self.encoders['categorical'].fit(all_cat_values)
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using engineered features."""
        X = X.copy()
        
        # Handle missing values
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X[col].isnull().any():
                X[col].fillna(X[col].median(), inplace=True)
        
        # Create interaction features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i+1:]:
                    if col1 in X.columns and col2 in X.columns:
                        X[f'{col1}_x_{col2}'] = X[col1] * X[col2]
        
        # Create polynomial features
        if len(numeric_cols) >= 3:
            top_3 = numeric_cols[:3]
            for col in top_3:
                if col in X.columns:
                    X[f'{col}_squared'] = X[col] ** 2
                    X[f'{col}_cubed'] = X[col] ** 3
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """Handle missing values with advanced strategies."""
    
    def __init__(self, strategy: str = 'median', variables: Optional[List] = None):
        self.strategy = strategy
        self.variables = variables
        self.imputers = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'MissingValueHandler':
        if self.variables is None:
            self.variables = [col for col in X.columns if X[col].isnull().any()]
        
        for var in self.variables:
            if var in X.columns:
                if self.strategy == 'median':
                    self.imputers[var] = SimpleImputer(strategy='median')
                elif self.strategy == 'mean':
                    self.imputers[var] = SimpleImputer(strategy='mean')
                elif self.strategy == 'most_frequent':
                    self.imputers[var] = SimpleImputer(strategy='most_frequent')
                else:
                    self.imputers[var] = SimpleImputer(strategy='constant', fill_value=0)
                self.imputers[var].fit(X[[var]])
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for var in self.variables:
            if var in X.columns and var in self.imputers:
                X[var] = self.imputers[var].transform(X[[var]]).flatten()
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)


class CategoricalEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical variables using various methods."""
    
    def __init__(self, encoding_method: str = 'label', variables: Optional[List] = None):
        self.encoding_method = encoding_method
        self.variables = variables
        self.encoders = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'CategoricalEncoder':
        if self.variables is None:
            self.variables = [col for col in X.columns 
                            if X[col].dtype == 'object' or X[col].dtype.name == 'category']
        
        for var in self.variables:
            if var in X.columns:
                le = LabelEncoder()
                X_copy = X[[var]].copy()
                X_copy[var] = X_copy[var].fillna('MISSING')
                le.fit(X_copy[var])
                self.encoders[var] = le
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for var in self.variables:
            if var in X.columns and var in self.encoders:
                X_copy = X[[var]].copy()
                X_copy[var] = X_copy[var].fillna('MISSING')
                known_classes = set(self.encoders[var].classes_)
                X_values = X_copy[var].values
                for i, val in enumerate(X_values):
                    if val not in known_classes:
                        X_values[i] = 'MISSING'
                X[var] = self.encoders[var].transform(X_values)
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(X, y)
        return self.transform(X)


def preprocess_data(df: pd.DataFrame, 
                    target_column: Optional[str] = None,
                    test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Complete preprocessing pipeline.
    
    Args:
        df: Input DataFrame
        target_column: Name of target column (if None, uses last column)
        test_size: proportion of data for testing
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    # Make a copy
    data = df.copy()
    
    # Handle missing values
    missing_handler = MissingValueHandler(strategy='median')
    data = missing_handler.fit_transform(data)
    
    # Encode categorical variables
    encoder = CategoricalEncoder(encoding_method='label')
    data = encoder.fit_transform(data)
    
    # Domain feature engineering
    feature_engineer = DomainFeatureEngineer()
    data = feature_engineer.fit_transform(data)
    
    # Split features and target
    if target_column and target_column in data.columns:
        y = data[target_column]
        X = data.drop(columns=[target_column])
    else:
        y = data.iloc[:, -1]
        X = data.iloc[:, :-1]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    return X_train, X_test, y_train, y_test


def save_preprocessed_data(df: pd.DataFrame, filename: str, data_dir: str = "data"):
    """Save preprocessed data to disk."""
    (Path(data_dir) / "processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(data_dir) / "processed" / filename, index=False)
    print(f"✓ Saved preprocessed data to: {data_dir}/processed/{filename}")