"""Insight Agent - Generates business insights and recommendations."""

import pandas as pd
from typing import Dict, Any
from pathlib import Path

from agents.base_agent import BaseAgent
from config import AGENT_PROMPTS, REPORTS_DIR
from tools.insight_tools import (
    extract_feature_importance,
    generate_summary,
    create_recommendations,
    generate_report
)


class InsightAgent(BaseAgent):
    """Agent responsible for generating insights and recommendations."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize Insight Agent."""
        super().__init__(
            name="Insight_Agent",
            system_message=AGENT_PROMPTS['insight'],
            llm_config=llm_config
        )
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate insights and recommendations from analysis results.
        
        Args:
            context: Must contain 'model', 'feature_names', 'complete_results', 'analysis_id'
            
        Returns:
            Dictionary with insights and recommendations
        """
        model = context['model']
        feature_names = context['feature_names']
        complete_results = context['complete_results']
        analysis_id = context.get('analysis_id', 'default')
        
        print(f"💡 {self.name}: Generating insights...")
        
        # Step 1: Extract feature importance
        print(f"   - Extracting feature importance...")
        feature_importance = extract_feature_importance(model, feature_names, top_n=10)
        
        # Step 2: Generate summary
        print(f"   - Creating executive summary...")
        summary = generate_summary(complete_results)
        
        # Step 3: Create recommendations
        print(f"   - Formulating recommendations...")
        recommendations = create_recommendations(complete_results)
        
        # Step 4: Generate comprehensive report
        print(f"   - Generating final report...")
        report_dir = REPORTS_DIR / f"analysis_{analysis_id}"
        report_path = generate_report(complete_results, report_dir)
        
        print(f"✅ {self.name}: Insights generated")
        print(f"   - Identified {len(feature_importance.get('top_features', []))} key features")
        print(f"   - Created {len(recommendations)} recommendations")
        print(f"   - Report saved to: {report_path}")
        
        # Print top 3 features
        top_features = feature_importance.get('top_features', [])
        if top_features:
            print(f"\n   🎯 Top 3 Important Features:")
            for feat in top_features[:3]:
                if 'importance' in feat:
                    print(f"      {feat['rank']}. {feat['feature']} (importance: {feat['importance']:.4f})")
                elif 'abs_coefficient' in feat:
                    print(f"      {feat['rank']}. {feat['feature']} (coefficient: {feat['coefficient']:.4f})")
        
        # Prepare results
        results = {
            "agent": self.name,
            "feature_importance": feature_importance,
            "summary": summary,
            "recommendations": recommendations,
            "report_path": report_path
        }
        
        return results
