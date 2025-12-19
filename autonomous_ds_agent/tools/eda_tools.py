"""EDA (Exploratory Data Analysis) tools for autonomous agents."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json

def analyze_dataset_structure(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Analyze basic dataset structure and metadata.
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary with structure information
    """
    structure = {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
        "column_types": df.dtypes.astype(str).to_dict(),
        "numerical_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=['object', 'category']).columns.tolist(),
        "datetime_columns": df.select_dtypes(include=['datetime64']).columns.tolist(),
    }
    return structure


def calculate_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate comprehensive statistics for the dataset.
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary with statistical summaries
    """
    stats = {
        "numerical_stats": df.describe().to_dict(),
        "categorical_stats": {},
    }
    
    # Categorical statistics
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        stats["categorical_stats"][col] = {
            "unique_values": int(df[col].nunique()),
            "most_common": df[col].value_counts().head(5).to_dict(),
        }
    
    return stats


def detect_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detect and analyze missing values in the dataset.
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary with missing value analysis
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    result = {
        "total_missing": int(missing.sum()),
        "columns_with_missing": {},
    }
    
    for col in missing[missing > 0].index:
        result["columns_with_missing"][col] = {
            "count": int(missing[col]),
            "percentage": round(missing_pct[col], 2),
        }
    
    return result


def detect_outliers(df: pd.DataFrame, method: str = "iqr") -> Dict[str, Any]:
    """
    Detect outliers in numerical columns.
    
    Args:
        df: Input dataframe
        method: Detection method ('iqr' or 'zscore')
        
    Returns:
        Dictionary with outlier information
    """
    outliers = {}
    num_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in num_cols:
        if method == "iqr":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        else:  # zscore
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_mask = z_scores > 3
        
        outlier_count = outlier_mask.sum()
        if outlier_count > 0:
            outliers[col] = {
                "count": int(outlier_count),
                "percentage": round((outlier_count / len(df)) * 100, 2),
            }
    
    return outliers


def calculate_correlations(df: pd.DataFrame, method: str = "pearson") -> Dict[str, Any]:
    """
    Calculate correlation matrix for numerical features.
    
    Args:
        df: Input dataframe
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Dictionary with correlation data
    """
    num_df = df.select_dtypes(include=[np.number])
    
    if num_df.shape[1] < 2:
        return {"error": "Not enough numerical columns for correlation analysis"}
    
    corr_matrix = num_df.corr(method=method)
    
    # Find highly correlated pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.7:
                high_corr_pairs.append({
                    "feature1": corr_matrix.columns[i],
                    "feature2": corr_matrix.columns[j],
                    "correlation": round(corr_matrix.iloc[i, j], 3),
                })
    
    return {
        "correlation_matrix": corr_matrix.to_dict(),
        "high_correlations": high_corr_pairs,
    }


def generate_visualizations(df: pd.DataFrame, output_dir: Path, target_column: str = None) -> Dict[str, str]:
    """
    Generate comprehensive visualizations for EDA.
    
    Args:
        df: Input dataframe
        output_dir: Directory to save visualizations
        target_column: Optional target column for analysis
        
    Returns:
        Dictionary mapping visualization names to file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    viz_paths = {}
    
    # 1. Correlation heatmap
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        plt.figure(figsize=(12, 8))
        sns.heatmap(num_df.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        heatmap_path = output_dir / 'correlation_heatmap.png'
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        viz_paths['correlation_heatmap'] = str(heatmap_path)
    
    # 2. Distribution plots for numerical features
    num_cols = num_df.columns.tolist()[:6]  # Limit to first 6
    if num_cols:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        for idx, col in enumerate(num_cols):
            if idx < len(axes):
                df[col].hist(bins=30, ax=axes[idx], edgecolor='black')
                axes[idx].set_title(f'Distribution of {col}')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Frequency')
        plt.tight_layout()
        dist_path = output_dir / 'distributions.png'
        plt.savefig(dist_path, dpi=300, bbox_inches='tight')
        plt.close()
        viz_paths['distributions'] = str(dist_path)
    
    # 3. Box plots for outlier detection
    if num_cols:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        for idx, col in enumerate(num_cols):
            if idx < len(axes):
                df.boxplot(column=col, ax=axes[idx])
                axes[idx].set_title(f'Box Plot: {col}')
        plt.tight_layout()
        box_path = output_dir / 'boxplots.png'
        plt.savefig(box_path, dpi=300, bbox_inches='tight')
        plt.close()
        viz_paths['boxplots'] = str(box_path)
    
    # 4. Missing values visualization
    missing = df.isnull().sum()
    if missing.sum() > 0:
        plt.figure(figsize=(10, 6))
        missing[missing > 0].sort_values(ascending=False).plot(kind='bar')
        plt.title('Missing Values by Column')
        plt.xlabel('Column')
        plt.ylabel('Missing Count')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        missing_path = output_dir / 'missing_values.png'
        plt.savefig(missing_path, dpi=300, bbox_inches='tight')
        plt.close()
        viz_paths['missing_values'] = str(missing_path)
    
    return viz_paths


# Register tools for AutoGen
def get_eda_tools():
    """Return list of EDA tool functions for agent registration."""
    return [
        analyze_dataset_structure,
        calculate_statistics,
        detect_missing_values,
        detect_outliers,
        calculate_correlations,
        generate_visualizations,
    ]
