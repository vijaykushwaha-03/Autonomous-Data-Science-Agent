"""Evaluation tools for autonomous agents."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from pathlib import Path
from typing import Dict, List, Any
import json


def calculate_metrics(y_true: np.ndarray, 
                     y_pred: np.ndarray, 
                     problem_type: str,
                     y_pred_proba: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate appropriate metrics based on problem type.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        problem_type: 'regression' or 'classification'
        y_pred_proba: Predicted probabilities (for classification)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    if problem_type == "regression":
        metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["r2_score"] = float(r2_score(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
    else:
        # Classification metrics
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        
        # Handle binary vs multiclass
        n_classes = len(np.unique(y_true))
        average = 'binary' if n_classes == 2 else 'weighted'
        
        metrics["precision"] = float(precision_score(y_true, y_pred, average=average, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
        metrics["f1_score"] = float(f1_score(y_true, y_pred, average=average, zero_division=0))
        
        # ROC-AUC for binary classification
        if n_classes == 2 and y_pred_proba is not None:
            try:
                # For binary, use probability of positive class
                if len(y_pred_proba.shape) > 1:
                    y_pred_proba = y_pred_proba[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_pred_proba))
            except:
                pass
    
    return metrics


def generate_confusion_matrix(y_true: np.ndarray, 
                              y_pred: np.ndarray, 
                              output_dir: Path) -> str:
    """
    Generate and save confusion matrix visualization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_dir: Directory to save visualization
        
    Returns:
        Path to saved confusion matrix
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    filepath = output_dir / 'confusion_matrix.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    return str(filepath)


def plot_roc_curve(y_true: np.ndarray, 
                   y_pred_proba: np.ndarray, 
                   output_dir: Path) -> str:
    """
    Plot ROC curve for binary classification.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        output_dir: Directory to save visualization
        
    Returns:
        Path to saved ROC curve
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # For binary classification, use probability of positive class
    if len(y_pred_proba.shape) > 1:
        y_pred_proba = y_pred_proba[:, 1]
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    filepath = output_dir / 'roc_curve.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    return str(filepath)


def plot_residuals(y_true: np.ndarray, 
                   y_pred: np.ndarray, 
                   output_dir: Path) -> str:
    """
    Plot residuals for regression models.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        output_dir: Directory to save visualization
        
    Returns:
        Path to saved residual plot
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residual plot
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residual Plot')
    axes[0].grid(alpha=0.3)
    
    # Residual distribution
    axes[1].hist(residuals, bins=30, edgecolor='black')
    axes[1].set_xlabel('Residuals')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    filepath = output_dir / 'residual_plot.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    return str(filepath)


def compare_models(models_results: Dict[str, Dict[str, float]], 
                   problem_type: str,
                   output_dir: Path) -> Dict[str, Any]:
    """
    Compare multiple models and recommend the best one.
    
    Args:
        models_results: Dictionary of model names to their metrics
        problem_type: 'regression' or 'classification'
        output_dir: Directory to save comparison visualization
        
    Returns:
        Dictionary with comparison results and recommendation
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine primary metric
    if problem_type == "regression":
        primary_metric = "r2_score"
        best_is_max = True
    else:
        primary_metric = "accuracy"
        best_is_max = True
    
    # Find best model
    best_model = None
    best_score = float('-inf') if best_is_max else float('inf')
    
    comparison_data = []
    for model_name, results in models_results.items():
        score = results.get(primary_metric, 0)
        comparison_data.append({"model": model_name, "score": score})
        
        if (best_is_max and score > best_score) or (not best_is_max and score < best_score):
            best_score = score
            best_model = model_name
    
    # Create comparison visualization
    df_comparison = pd.DataFrame(comparison_data)
    
    plt.figure(figsize=(10, 6))
    plt.barh(df_comparison['model'], df_comparison['score'])
    plt.xlabel(primary_metric.replace('_', ' ').title())
    plt.title('Model Comparison')
    plt.tight_layout()
    
    filepath = output_dir / 'model_comparison.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        "best_model": best_model,
        "best_score": best_score,
        "primary_metric": primary_metric,
        "comparison_chart": str(filepath),
        "all_results": models_results
    }


def detect_overfitting(train_metrics: Dict[str, float], 
                       test_metrics: Dict[str, float],
                       threshold: float = 0.1) -> Dict[str, Any]:
    """
    Detect overfitting by comparing train and test metrics.
    
    Args:
        train_metrics: Metrics on training set
        test_metrics: Metrics on test set
        threshold: Acceptable performance gap
        
    Returns:
        Dictionary with overfitting analysis
    """
    analysis = {
        "is_overfitting": False,
        "performance_gaps": {},
        "recommendations": []
    }
    
    # Compare common metrics
    for metric in train_metrics:
        if metric in test_metrics:
            train_val = train_metrics[metric]
            test_val = test_metrics[metric]
            gap = abs(train_val - test_val)
            
            analysis["performance_gaps"][metric] = {
                "train": train_val,
                "test": test_val,
                "gap": gap
            }
            
            # Check if gap exceeds threshold
            if gap > threshold:
                analysis["is_overfitting"] = True
    
    if analysis["is_overfitting"]:
        analysis["recommendations"] = [
            "Consider using regularization (L1/L2)",
            "Reduce model complexity",
            "Collect more training data",
            "Use cross-validation",
            "Apply dropout (for neural networks)"
        ]
    
    return analysis


def get_eval_tools():
    """Return list of evaluation tool functions for agent registration."""
    return [
        calculate_metrics,
        generate_confusion_matrix,
        plot_roc_curve,
        plot_residuals,
        compare_models,
        detect_overfitting,
    ]
