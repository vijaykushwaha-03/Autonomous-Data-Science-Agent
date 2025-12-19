"""Model Training Agent - Trains and selects ML models."""

import pandas as pd
from typing import Dict, Any

from agents.base_agent import BaseAgent
from config import AGENT_PROMPTS
from tools.model_tools import (
    detect_problem_type,
    split_data,
    train_baseline_models
)


class ModelTrainingAgent(BaseAgent):
    """Agent responsible for training machine learning models."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize Model Training Agent."""
        super().__init__(
            name="Model_Training_Agent",
            system_message=AGENT_PROMPTS['model'],
            llm_config=llm_config
        )
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train multiple baseline models and select the best.
        
        Args:
            context: Must contain 'df' (DataFrame), 'target_column'
            
        Returns:
            Dictionary with trained models and results
        """
        df = context['df']
        target_column = context['target_column']
        
        print(f"🤖 {self.name}: Starting model training...")
        
        # Step 1: Detect problem type
        problem_type = detect_problem_type(df, target_column)
        print(f"   - Problem type detected: {problem_type}")
        
        # Step 2: Split data
        print(f"   - Splitting data into train/test sets...")
        X_train, X_test, y_train, y_test = split_data(df, target_column, test_size=0.2)
        
        # Step 3: Train baseline models
        print(f"   - Training baseline models...")
        models_results = train_baseline_models(X_train, y_train, problem_type)
        
        # Step 4: Select best model
        best_model_name = max(models_results.keys(), key=lambda k: models_results[k]["cv_mean"])
        best_model = models_results[best_model_name]["model"]
        best_score = models_results[best_model_name]["cv_mean"]
        
        print(f"✅ {self.name}: Model training completed")
        print(f"   - Trained {len(models_results)} models")
        print(f"   - Best model: {best_model_name} (CV score: {best_score:.4f})")
        
        # Prepare results
        results = {
            "agent": self.name,
            "problem_type": problem_type,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "models": {
                name: {
                    "cv_mean": res["cv_mean"],
                    "cv_std": res["cv_std"]
                }
                for name, res in models_results.items()
            },
            "best_model_name": best_model_name,
            "best_model": best_model,
            "best_score": best_score,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }
        
        return results
