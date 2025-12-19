"""Feature engineering tools for autonomous agents."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, f_regression
from typing import Dict, List, Tuple, Any
import pickle


def handle_missing_values(df: pd.DataFrame, strategy: str = "auto") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Handle missing values using appropriate strategies.
    
    Args:
        df: Input dataframe
        strategy: 'auto', 'mean', 'median', 'mode', 'drop', or 'forward_fill'
        
    Returns:
        Tuple of (cleaned dataframe, imputation info)
    """
    df_clean = df.copy()
    imputation_info = {"strategy": strategy, "columns_imputed": {}}
    
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
    
    if strategy == "auto":
        # Numerical: median, Categorical: mode
        if len(num_cols) > 0:
            imputer_num = SimpleImputer(strategy='median')
            df_clean[num_cols] = imputer_num.fit_transform(df_clean[num_cols])
            imputation_info["columns_imputed"]["numerical"] = {
                "columns": num_cols.tolist(),
                "strategy": "median"
            }
        
        if len(cat_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            df_clean[cat_cols] = imputer_cat.fit_transform(df_clean[cat_cols])
            imputation_info["columns_imputed"]["categorical"] = {
                "columns": cat_cols.tolist(),
                "strategy": "most_frequent"
            }
    
    elif strategy == "drop":
        initial_rows = len(df_clean)
        df_clean = df_clean.dropna()
        imputation_info["rows_dropped"] = initial_rows - len(df_clean)
    
    else:
        # Use specified strategy for all columns
        imputer = SimpleImputer(strategy=strategy if strategy != 'forward_fill' else 'constant')
        if strategy == 'forward_fill':
            df_clean = df_clean.fillna(method='ffill')
        else:
            df_clean[df_clean.columns] = imputer.fit_transform(df_clean)
    
    return df_clean, imputation_info


def encode_categorical(df: pd.DataFrame, method: str = "auto", max_categories: int = 10) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Encode categorical features.
    
    Args:
        df: Input dataframe
        method: 'auto', 'onehot', or 'label'
        max_categories: Max unique values for one-hot encoding
        
    Returns:
        Tuple of (encoded dataframe, encoding info)
    """
    df_encoded = df.copy()
    encoding_info = {"method": method, "encodings": {}}
    
    cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
    
    for col in cat_cols:
        n_unique = df_encoded[col].nunique()
        
        if method == "auto":
            # One-hot if few categories, label encoding otherwise
            use_onehot = n_unique <= max_categories
        elif method == "onehot":
            use_onehot = True
        else:
            use_onehot = False
        
        if use_onehot:
            # One-hot encoding
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded = df_encoded.drop(col, axis=1)
            encoding_info["encodings"][col] = {
                "type": "onehot",
                "new_columns": dummies.columns.tolist()
            }
        else:
            # Label encoding
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoding_info["encodings"][col] = {
                "type": "label",
                "classes": le.classes_.tolist()
            }
    
    return df_encoded, encoding_info


def scale_features(df: pd.DataFrame, method: str = "standard", exclude_columns: List[str] = None) -> Tuple[pd.DataFrame, Any]:
    """
    Scale numerical features.
    
    Args:
        df: Input dataframe
        method: 'standard', 'minmax', or 'robust'
        exclude_columns: Columns to exclude from scaling
        
    Returns:
        Tuple of (scaled dataframe, scaler object)
    """
    df_scaled = df.copy()
    exclude_columns = exclude_columns or []
    
    num_cols = df_scaled.select_dtypes(include=[np.number]).columns
    cols_to_scale = [col for col in num_cols if col not in exclude_columns]
    
    if len(cols_to_scale) == 0:
        return df_scaled, None
    
    # Select scaler
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:  # robust
        scaler = RobustScaler()
    
    # Scale features
    df_scaled[cols_to_scale] = scaler.fit_transform(df_scaled[cols_to_scale])
    
    return df_scaled, scaler


def select_features(df: pd.DataFrame, target_column: str, method: str = "variance", k: int = 10) -> Tuple[pd.DataFrame, List[str]]:
    """
    Select most relevant features.
    
    Args:
        df: Input dataframe
        target_column: Target column name
        method: 'variance', 'correlation', or 'kbest'
        k: Number of features to select (for kbest)
        
    Returns:
        Tuple of (dataframe with selected features, list of selected feature names)
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    if method == "variance":
        # Remove low variance features
        selector = VarianceThreshold(threshold=0.01)
        X_selected = selector.fit_transform(X)
        selected_features = X.columns[selector.get_support()].tolist()
    
    elif method == "correlation":
        # Remove highly correlated features
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
        selected_features = [col for col in X.columns if col not in to_drop]
        X_selected = X[selected_features]
    
    else:  # kbest
        # Select k best features
        is_classification = y.dtype == 'object' or y.nunique() < 20
        score_func = f_classif if is_classification else f_regression
        
        k = min(k, X.shape[1])
        selector = SelectKBest(score_func=score_func, k=k)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
    
    # Combine with target
    df_selected = pd.DataFrame(X_selected, columns=selected_features)
    df_selected[target_column] = y.values
    
    return df_selected, selected_features


def create_pipeline(impute_strategy: str = "median", 
                    encoding_method: str = "auto",
                    scaling_method: str = "standard") -> Pipeline:
    """
    Create a reusable preprocessing pipeline.
    
    Args:
        impute_strategy: Strategy for imputation
        encoding_method: Method for encoding
        scaling_method: Method for scaling
        
    Returns:
        sklearn Pipeline object
    """
    # This is a simplified version - in practice, you'd use ColumnTransformer
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy=impute_strategy)),
        ('scaler', StandardScaler() if scaling_method == 'standard' else MinMaxScaler())
    ])
    
    return pipeline


def detect_leakage(df: pd.DataFrame, target_column: str, threshold: float = 0.95) -> Dict[str, Any]:
    """
    Detect potential data leakage by finding features highly correlated with target.
    
    Args:
        df: Input dataframe
        target_column: Target column name
        threshold: Correlation threshold for leakage detection
        
    Returns:
        Dictionary with potential leakage information
    """
    leakage_info = {"potential_leakage": []}
    
    # Only check numerical features
    num_df = df.select_dtypes(include=[np.number])
    
    if target_column not in num_df.columns:
        return {"error": "Target column must be numerical for leakage detection"}
    
    # Calculate correlations with target
    correlations = num_df.corr()[target_column].abs()
    
    # Find highly correlated features (excluding target itself)
    high_corr = correlations[correlations > threshold]
    high_corr = high_corr.drop(target_column, errors='ignore')
    
    for feature, corr in high_corr.items():
        leakage_info["potential_leakage"].append({
            "feature": feature,
            "correlation": round(corr, 3),
            "warning": f"Very high correlation ({corr:.3f}) - potential data leakage"
        })
    
    return leakage_info


def get_feature_tools():
    """Return list of feature engineering tool functions for agent registration."""
    return [
        handle_missing_values,
        encode_categorical,
        scale_features,
        select_features,
        create_pipeline,
        detect_leakage,
    ]
