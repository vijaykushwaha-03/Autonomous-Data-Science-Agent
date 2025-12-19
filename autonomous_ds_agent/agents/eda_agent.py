"""EDA Agent - Performs exploratory data analysis."""

import pandas as pd
from typing import Dict, Any
from pathlib import Path

from agents.base_agent import BaseAgent
from config import AGENT_PROMPTS, VISUALIZATIONS_DIR
from tools.eda_tools import (
    analyze_dataset_structure,
    calculate_statistics,
    detect_missing_values,
    detect_outliers,
    calculate_correlations,
    generate_visualizations
)


class EDAAgent(BaseAgent):
    """Agent responsible for exploratory data analysis."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize EDA Agent."""
        super().__init__(
            name="EDA_Agent",
            system_message=AGENT_PROMPTS['eda'],
            llm_config=llm_config
        )
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform comprehensive exploratory data analysis.
        
        Args:
            context: Must contain 'df' (DataFrame), 'target_column', 'analysis_id'
            
        Returns:
            Dictionary with EDA results
        """
        df = context['df']
        target_column = context.get('target_column')
        analysis_id = context.get('analysis_id', 'default')
        
        print(f"🔍 {self.name}: Starting exploratory data analysis...")
        
        # Create visualization directory
        viz_dir = VISUALIZATIONS_DIR / f"analysis_{analysis_id}"
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Execute EDA tasks
        results = {
            "agent": self.name,
            "structure": analyze_dataset_structure(df),
            "statistics": calculate_statistics(df),
            "missing_values": detect_missing_values(df),
            "outliers": detect_outliers(df),
            "correlations": calculate_correlations(df),
            "visualizations": generate_visualizations(df, viz_dir, target_column)
        }
        
        # Generate summary
        summary = self._generate_summary(results)
        results['summary'] = summary
        
        print(f"✅ {self.name}: EDA completed")
        print(f"   - Analyzed {results['structure']['shape']['rows']} rows × {results['structure']['shape']['columns']} columns")
        print(f"   - Found {results['missing_values']['total_missing']} missing values")
        print(f"   - Detected outliers in {len(results['outliers'])} features")
        
        return results
    
    def _generate_summary(self, results: Dict[str, Any]) -> str:
        """Generate natural language summary of EDA findings."""
        structure = results['structure']
        missing = results['missing_values']
        outliers = results['outliers']
        
        summary_parts = []
        
        # Dataset overview
        summary_parts.append(
            f"Dataset contains {structure['shape']['rows']} rows and "
            f"{structure['shape']['columns']} columns "
            f"({len(structure['numerical_columns'])} numerical, "
            f"{len(structure['categorical_columns'])} categorical)."
        )
        
        # Data quality
        if missing['total_missing'] > 0:
            summary_parts.append(
                f"Found {missing['total_missing']} missing values across "
                f"{len(missing['columns_with_missing'])} columns."
            )
        else:
            summary_parts.append("No missing values detected.")
        
        # Outliers
        if outliers:
            summary_parts.append(
                f"Detected outliers in {len(outliers)} features: "
                f"{', '.join(list(outliers.keys())[:3])}."
            )
        
        return " ".join(summary_parts)
