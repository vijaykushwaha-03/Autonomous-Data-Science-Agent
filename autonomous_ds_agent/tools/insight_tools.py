"""Insight generation tools for autonomous agents."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import json


def extract_feature_importance(model: Any, feature_names: List[str], top_n: int = 10) -> Dict[str, Any]:
    """
    Extract feature importance from trained model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        top_n: Number of top features to return
        
    Returns:
        Dictionary with feature importance information
    """
    importance_dict = {"top_features": []}
    
    # Check if model has feature_importances_ attribute (tree-based models)
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        for idx in indices:
            importance_dict["top_features"].append({
                "feature": feature_names[idx],
                "importance": float(importances[idx]),
                "rank": int(np.where(indices == idx)[0][0] + 1)
            })
    
    # Check if model has coef_ attribute (linear models)
    elif hasattr(model, 'coef_'):
        coefs = np.abs(model.coef_)
        if len(coefs.shape) > 1:
            coefs = coefs[0]  # For multiclass, take first class
        
        indices = np.argsort(coefs)[::-1][:top_n]
        
        for idx in indices:
            importance_dict["top_features"].append({
                "feature": feature_names[idx],
                "coefficient": float(model.coef_[idx] if len(model.coef_.shape) == 1 else model.coef_[0][idx]),
                "abs_coefficient": float(coefs[idx]),
                "rank": int(np.where(indices == idx)[0][0] + 1)
            })
    else:
        importance_dict["error"] = "Model does not support feature importance extraction"
    
    return importance_dict


def generate_summary(analysis_results: Dict[str, Any]) -> str:
    """
    Generate natural language summary of analysis.
    
    Args:
        analysis_results: Dictionary containing all analysis results
        
    Returns:
        Natural language summary string
    """
    summary_parts = []
    
    # Dataset overview
    if "eda" in analysis_results:
        eda = analysis_results["eda"]
        if "structure" in eda:
            structure = eda["structure"]
            summary_parts.append(
                f"The dataset contains {structure['shape']['rows']} rows and "
                f"{structure['shape']['columns']} columns, with "
                f"{len(structure['numerical_columns'])} numerical and "
                f"{len(structure['categorical_columns'])} categorical features."
            )
    
    # Data quality
    if "missing_values" in analysis_results.get("eda", {}):
        missing = analysis_results["eda"]["missing_values"]
        if missing["total_missing"] > 0:
            summary_parts.append(
                f"Data quality analysis revealed {missing['total_missing']} missing values "
                f"across {len(missing['columns_with_missing'])} columns."
            )
        else:
            summary_parts.append("The dataset has no missing values.")
    
    # Model performance
    if "evaluation" in analysis_results:
        eval_results = analysis_results["evaluation"]
        if "metrics" in eval_results:
            metrics = eval_results["metrics"]
            problem_type = analysis_results.get("problem_type", "unknown")
            
            if problem_type == "regression":
                summary_parts.append(
                    f"The best model achieved an R² score of {metrics.get('r2_score', 0):.3f} "
                    f"with RMSE of {metrics.get('rmse', 0):.3f}."
                )
            else:
                summary_parts.append(
                    f"The best model achieved {metrics.get('accuracy', 0):.1%} accuracy "
                    f"with an F1 score of {metrics.get('f1_score', 0):.3f}."
                )
    
    # Feature importance
    if "feature_importance" in analysis_results:
        top_features = analysis_results["feature_importance"].get("top_features", [])
        if top_features:
            top_3 = [f["feature"] for f in top_features[:3]]
            summary_parts.append(
                f"The most influential features are: {', '.join(top_3)}."
            )
    
    return " ".join(summary_parts)


def create_recommendations(analysis_results: Dict[str, Any]) -> List[str]:
    """
    Create actionable recommendations based on analysis.
    
    Args:
        analysis_results: Dictionary containing all analysis results
        
    Returns:
        List of recommendation strings
    """
    recommendations = []
    
    # Data quality recommendations
    if "eda" in analysis_results:
        missing = analysis_results["eda"].get("missing_values", {})
        if missing.get("total_missing", 0) > 0:
            recommendations.append(
                "Consider investigating the root cause of missing values and implement "
                "a more sophisticated imputation strategy if needed."
            )
        
        outliers = analysis_results["eda"].get("outliers", {})
        if outliers:
            recommendations.append(
                f"Detected outliers in {len(outliers)} features. Consider outlier treatment "
                "or using robust models."
            )
    
    # Model recommendations
    if "evaluation" in analysis_results:
        overfitting = analysis_results["evaluation"].get("overfitting", {})
        if overfitting.get("is_overfitting", False):
            recommendations.append(
                "Model shows signs of overfitting. Consider using regularization, "
                "reducing model complexity, or collecting more data."
            )
    
    # Feature engineering recommendations
    if "feature_engineering" in analysis_results:
        leakage = analysis_results["feature_engineering"].get("leakage", {})
        if leakage.get("potential_leakage", []):
            recommendations.append(
                "Potential data leakage detected. Review highly correlated features "
                "to ensure they won't be available at prediction time."
            )
    
    # General recommendations
    recommendations.append(
        "Consider hyperparameter tuning to further improve model performance."
    )
    recommendations.append(
        "Validate model performance on a holdout set before deployment."
    )
    
    return recommendations


def generate_report(analysis_results: Dict[str, Any], 
                   output_dir: Path,
                   format: str = "markdown") -> str:
    """
    Generate comprehensive final report.
    
    Args:
        analysis_results: Dictionary containing all analysis results
        output_dir: Directory to save report
        format: 'markdown' or 'html'
        
    Returns:
        Path to generated report
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate report content
    report_lines = []
    
    # Header
    report_lines.append("# Autonomous Data Science Analysis Report")
    report_lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append("---\n")
    
    # Executive Summary
    report_lines.append("## Executive Summary\n")
    summary = generate_summary(analysis_results)
    report_lines.append(summary + "\n")
    
    # Dataset Overview
    report_lines.append("\n## Dataset Overview\n")
    if "eda" in analysis_results and "structure" in analysis_results["eda"]:
        structure = analysis_results["eda"]["structure"]
        report_lines.append(f"- **Rows:** {structure['shape']['rows']}")
        report_lines.append(f"- **Columns:** {structure['shape']['columns']}")
        report_lines.append(f"- **Numerical Features:** {len(structure['numerical_columns'])}")
        report_lines.append(f"- **Categorical Features:** {len(structure['categorical_columns'])}")
        report_lines.append(f"- **Memory Usage:** {structure['memory_usage_mb']:.2f} MB\n")
    
    # Data Quality
    report_lines.append("\n## Data Quality Analysis\n")
    if "missing_values" in analysis_results.get("eda", {}):
        missing = analysis_results["eda"]["missing_values"]
        if missing["total_missing"] > 0:
            report_lines.append(f"**Total Missing Values:** {missing['total_missing']}\n")
            report_lines.append("**Columns with Missing Values:**\n")
            for col, info in missing["columns_with_missing"].items():
                report_lines.append(f"- {col}: {info['count']} ({info['percentage']:.1f}%)")
        else:
            report_lines.append("✅ No missing values detected.\n")
    
    # Model Performance
    report_lines.append("\n## Model Performance\n")
    if "evaluation" in analysis_results and "metrics" in analysis_results["evaluation"]:
        metrics = analysis_results["evaluation"]["metrics"]
        report_lines.append("**Metrics:**\n")
        for metric, value in metrics.items():
            report_lines.append(f"- **{metric.upper()}:** {value:.4f}")
    
    # Feature Importance
    report_lines.append("\n## Feature Importance\n")
    if "feature_importance" in analysis_results:
        top_features = analysis_results["feature_importance"].get("top_features", [])
        if top_features:
            report_lines.append("**Top Features:**\n")
            for feat in top_features[:10]:
                if "importance" in feat:
                    report_lines.append(f"{feat['rank']}. {feat['feature']} (importance: {feat['importance']:.4f})")
                elif "abs_coefficient" in feat:
                    report_lines.append(f"{feat['rank']}. {feat['feature']} (coefficient: {feat['coefficient']:.4f})")
    
    # Recommendations
    report_lines.append("\n## Recommendations\n")
    recommendations = create_recommendations(analysis_results)
    for i, rec in enumerate(recommendations, 1):
        report_lines.append(f"{i}. {rec}")
    
    # Visualizations
    report_lines.append("\n## Visualizations\n")
    report_lines.append("See the `visualizations/` directory for detailed charts and plots.\n")
    
    # Footer
    report_lines.append("\n---\n")
    report_lines.append("*This report was automatically generated by the Autonomous Data Science Agent.*")
    
    # Save report
    report_content = "\n".join(report_lines)
    
    if format == "markdown":
        filepath = output_dir / "analysis_report.md"
        with open(filepath, 'w') as f:
            f.write(report_content)
    else:
        # Simple HTML conversion
        html_content = f"<html><body><pre>{report_content}</pre></body></html>"
        filepath = output_dir / "analysis_report.html"
        with open(filepath, 'w') as f:
            f.write(html_content)
    
    return str(filepath)


def get_insight_tools():
    """Return list of insight generation tool functions for agent registration."""
    return [
        extract_feature_importance,
        generate_summary,
        create_recommendations,
        generate_report,
    ]
