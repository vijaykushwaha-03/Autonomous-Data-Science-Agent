"""Evaluation Agent - Evaluates model performance."""

import pandas as pd
import numpy as np
from typing import Dict, Any
from pathlib import Path

from agents.base_agent import BaseAgent
from config import AGENT_PROMPTS, VISUALIZATIONS_DIR
from tools.eval_tools import (
    calculate_metrics,
    generate_confusion_matrix,
    plot_roc_curve,
    plot_residuals,
    detect_overfitting
)
from tools.model_tools import make_predictions


class EvaluationAgent(BaseAgent):
    """Agent responsible for evaluating model performance."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize Evaluation Agent."""
        super().__init__(
            name="Evaluation_Agent",
            system_message=AGENT_PROMPTS['evaluation'],
            llm_config=llm_config
        )
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate model performance comprehensively.
        
        Args:
            context: Must contain 'model', 'X_train', 'X_test', 'y_train', 'y_test', 'problem_type', 'analysis_id'
            
        Returns:
            Dictionary with evaluation results
        """
        model = context['model']
        X_train = context['X_train']
        X_test = context['X_test']
        y_train = context['y_train']
        y_test = context['y_test']
        problem_type = context['problem_type']
        analysis_id = context.get('analysis_id', 'default')
        
        print(f"📊 {self.name}: Starting model evaluation...")
        
        # Create visualization directory
        viz_dir = VISUALIZATIONS_DIR / f"analysis_{analysis_id}"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Make predictions
        print(f"   - Generating predictions...")
        y_pred_train = make_predictions(model, X_train)
        y_pred_test = make_predictions(model, X_test)
        
        # Get probabilities for classification
        y_pred_proba = None
        if problem_type == "classification" and hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)
        
        # Step 2: Calculate metrics
        print(f"   - Calculating metrics...")
        train_metrics = calculate_metrics(y_train, y_pred_train, problem_type)
        test_metrics = calculate_metrics(y_test, y_pred_test, problem_type, y_pred_proba)
        
        # Step 3: Detect overfitting
        print(f"   - Checking for overfitting...")
        overfitting_analysis = detect_overfitting(train_metrics, test_metrics, threshold=0.1)
        
        if overfitting_analysis['is_overfitting']:
            print(f"   ⚠️  Warning: Model shows signs of overfitting")
        
        # Step 4: Generate visualizations
        print(f"   - Generating evaluation visualizations...")
        viz_paths = {}
        
        if problem_type == "classification":
            viz_paths["confusion_matrix"] = generate_confusion_matrix(y_test, y_pred_test, viz_dir)
            
            # ROC curve for binary classification
            if y_pred_proba is not None and len(np.unique(y_test)) == 2:
                viz_paths["roc_curve"] = plot_roc_curve(y_test, y_pred_proba, viz_dir)
        else:
            viz_paths["residuals"] = plot_residuals(y_test, y_pred_test, viz_dir)
        
        print(f"✅ {self.name}: Evaluation completed")
        
        # Print key metrics
        if problem_type == "regression":
            print(f"   - R² Score: {test_metrics.get('r2_score', 0):.4f}")
            print(f"   - RMSE: {test_metrics.get('rmse', 0):.4f}")
        else:
            print(f"   - Accuracy: {test_metrics.get('accuracy', 0):.4f}")
            print(f"   - F1 Score: {test_metrics.get('f1_score', 0):.4f}")
        
        # Prepare results
        results = {
            "agent": self.name,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "overfitting_analysis": overfitting_analysis,
            "visualizations": viz_paths,
            "predictions": {
                "y_test": y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test),
                "y_pred": y_pred_test.tolist() if hasattr(y_pred_test, 'tolist') else list(y_pred_test)
            }
        }
        
        return results
