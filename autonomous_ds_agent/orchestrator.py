"""Orchestrator for autonomous data science agent system."""

import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
import json

from config import LLM_CONFIG, VISUALIZATIONS_DIR, REPORTS_DIR
from state_manager import StateManager
from agents import (
    EDAAgent,
    FeatureEngineeringAgent,
    ModelTrainingAgent,
    EvaluationAgent,
    InsightAgent
)


class AnalysisOrchestrator:
    """Orchestrates multi-agent data science workflow."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """
        Initialize orchestrator.
        
        Args:
            llm_config: LLM configuration dictionary
        """
        self.llm_config = llm_config or LLM_CONFIG
        self.state_manager = StateManager()
        self.analysis_id = None
        self.shared_state = {}
        
        # Initialize agents
        self.eda_agent = EDAAgent(self.llm_config)
        self.feature_agent = FeatureEngineeringAgent(self.llm_config)
        self.model_agent = ModelTrainingAgent(self.llm_config)
        self.evaluation_agent = EvaluationAgent(self.llm_config)
        self.insight_agent = InsightAgent(self.llm_config)
    
    def run_analysis(self, 
                    df: pd.DataFrame, 
                    target_column: str,
                    dataset_name: str = "dataset") -> Dict[str, Any]:
        """
        Run complete autonomous data science analysis using agent-based workflow.
        
        Args:
            df: Input dataframe
            target_column: Target column name
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with complete analysis results
        """
        # Create analysis record
        self.analysis_id = self.state_manager.create_analysis(dataset_name, target_column)
        
        print(f"\n{'='*60}")
        print(f"🤖 Starting Autonomous Data Science Analysis")
        print(f"{'='*60}\n")
        
        try:
            # Phase 1: EDA Agent
            eda_context = {
                "df": df,
                "target_column": target_column,
                "analysis_id": self.analysis_id
            }
            eda_results = self.eda_agent.execute(eda_context)
            self.state_manager.save_eda_results(
                self.analysis_id, 
                eda_results, 
                str(VISUALIZATIONS_DIR / f"analysis_{self.analysis_id}")
            )
            
            # Phase 2: Feature Engineering Agent
            feature_context = {
                "df": df,
                "target_column": target_column
            }
            feature_results = self.feature_agent.execute(feature_context)
            df_processed = feature_results['processed_df']
            
            # Phase 3: Model Training Agent
            model_context = {
                "df": df_processed,
                "target_column": target_column
            }
            model_results = self.model_agent.execute(model_context)
            problem_type = model_results['problem_type']
            
            # Save best model
            self.state_manager.save_model(
                self.analysis_id,
                model_results['best_model_name'],
                model_results['best_model'],
                {"cv_score": model_results['best_score']}
            )
            
            # Phase 4: Evaluation Agent
            eval_context = {
                "model": model_results['best_model'],
                "X_train": model_results['X_train'],
                "X_test": model_results['X_test'],
                "y_train": model_results['y_train'],
                "y_test": model_results['y_test'],
                "problem_type": problem_type,
                "analysis_id": self.analysis_id
            }
            eval_results = self.evaluation_agent.execute(eval_context)
            
            # Phase 5: Insight Agent
            complete_results = {
                "eda": eda_results,
                "feature_engineering": feature_results,
                "problem_type": problem_type,
                "evaluation": eval_results
            }
            
            insight_context = {
                "model": model_results['best_model'],
                "feature_names": model_results['X_train'].columns.tolist(),
                "complete_results": complete_results,
                "analysis_id": self.analysis_id
            }
            insight_results = self.insight_agent.execute(insight_context)
            
            # Save insights
            self.state_manager.save_insights(
                self.analysis_id,
                insight_results['summary'],
                insight_results['recommendations']
            )
            
            # Update status
            self.state_manager.update_analysis_status(
                self.analysis_id, 
                "completed",
                problem_type
            )
            
            print(f"\n{'='*60}")
            print(f"✅ Analysis Completed Successfully!")
            print(f"{'='*60}\n")
            
            # Return consolidated results
            return {
                "analysis_id": self.analysis_id,
                "problem_type": problem_type,
                "eda": eda_results,
                "feature_engineering": feature_results,
                "model_training": model_results,
                "evaluation": eval_results,
                "insights": insight_results
            }
            
        except Exception as e:
            self.state_manager.update_analysis_status(self.analysis_id, "failed")
            print(f"\n❌ Analysis failed: {str(e)}")
            raise e
