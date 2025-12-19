"""Model training tools for autonomous agents."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from typing import Dict, List, Tuple, Any
import pickle
from pathlib import Path


def detect_problem_type(df: pd.DataFrame, target_column: str) -> str:
    """
    Automatically detect if problem is regression or classification.
    
    Args:
        df: Input dataframe
        target_column: Target column name
        
    Returns:
        'regression' or 'classification'
    """
    target = df[target_column]
    
    # Check if target is numerical and has many unique values
    if pd.api.types.is_numeric_dtype(target):
        n_unique = target.nunique()
        # If less than 20 unique values and all integers, likely classification
        if n_unique < 20 and target.dtype in ['int64', 'int32']:
            return "classification"
        else:
            return "regression"
    else:
        return "classification"


def split_data(df: pd.DataFrame, 
               target_column: str, 
               test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets.
    
    Args:
        df: Input dataframe
        target_column: Target column name
        test_size: Proportion of test set
        random_state: Random seed
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Determine if stratification is needed
    problem_type = detect_problem_type(df, target_column)
    stratify = y if problem_type == "classification" and y.nunique() < 50 else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    
    return X_train, X_test, y_train, y_test


def train_baseline_models(X_train: pd.DataFrame, 
                          y_train: pd.Series, 
                          problem_type: str) -> Dict[str, Any]:
    """
    Train multiple baseline models and return all trained models.
    
    Args:
        X_train: Training features
        y_train: Training target
        problem_type: 'regression' or 'classification'
        
    Returns:
        Dictionary of trained models with their cross-validation scores
    """
    models = {}
    
    if problem_type == "regression":
        models_to_train = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5),
        }
        scoring = 'neg_mean_squared_error'
    else:
        models_to_train = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
        }
        scoring = 'accuracy'
    
    results = {}
    
    for name, model in models_to_train.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring=scoring)
        
        results[name] = {
            "model": model,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
        }
    
    return results


def train_linear_model(X_train: pd.DataFrame, 
                       y_train: pd.Series, 
                       problem_type: str,
                       regularization: str = None) -> Any:
    """
    Train a linear model.
    
    Args:
        X_train: Training features
        y_train: Training target
        problem_type: 'regression' or 'classification'
        regularization: None, 'ridge', or 'lasso'
        
    Returns:
        Trained model
    """
    if problem_type == "regression":
        if regularization == "ridge":
            model = Ridge(alpha=1.0)
        elif regularization == "lasso":
            model = Lasso(alpha=1.0)
        else:
            model = LinearRegression()
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)
    
    model.fit(X_train, y_train)
    return model


def train_tree_model(X_train: pd.DataFrame, 
                     y_train: pd.Series, 
                     problem_type: str,
                     model_type: str = "random_forest") -> Any:
    """
    Train a tree-based model.
    
    Args:
        X_train: Training features
        y_train: Training target
        problem_type: 'regression' or 'classification'
        model_type: 'decision_tree' or 'random_forest'
        
    Returns:
        Trained model
    """
    if problem_type == "regression":
        if model_type == "decision_tree":
            model = DecisionTreeRegressor(max_depth=10, random_state=42)
        else:
            model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    else:
        if model_type == "decision_tree":
            model = DecisionTreeClassifier(max_depth=10, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    
    model.fit(X_train, y_train)
    return model


def train_boosting_model(X_train: pd.DataFrame, 
                        y_train: pd.Series, 
                        problem_type: str) -> Any:
    """
    Train a gradient boosting model.
    
    Args:
        X_train: Training features
        y_train: Training target
        problem_type: 'regression' or 'classification'
        
    Returns:
        Trained model
    """
    if problem_type == "regression":
        model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    else:
        model = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    model.fit(X_train, y_train)
    return model


def make_predictions(model: Any, X_test: pd.DataFrame) -> np.ndarray:
    """
    Make predictions using trained model.
    
    Args:
        model: Trained model
        X_test: Test features
        
    Returns:
        Predictions array
    """
    return model.predict(X_test)


def save_model(model: Any, filepath: Path) -> str:
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        filepath: Path to save model
        
    Returns:
        Path where model was saved
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    return str(filepath)


def get_model_tools():
    """Return list of model training tool functions for agent registration."""
    return [
        detect_problem_type,
        split_data,
        train_baseline_models,
        train_linear_model,
        train_tree_model,
        train_boosting_model,
        make_predictions,
        save_model,
    ]
