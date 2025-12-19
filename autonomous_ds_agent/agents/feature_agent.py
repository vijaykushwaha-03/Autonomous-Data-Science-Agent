"""Feature Engineering Agent - Handles data preprocessing and feature engineering."""

import pandas as pd
from typing import Dict, Any

from agents.base_agent import BaseAgent
from config import AGENT_PROMPTS
from tools.feature_tools import (
    handle_missing_values,
    encode_categorical,
    scale_features,
    detect_leakage
)


class FeatureEngineeringAgent(BaseAgent):
    """Agent responsible for feature engineering and data preprocessing."""
    
    def __init__(self, llm_config: Dict[str, Any] = None):
        """Initialize Feature Engineering Agent."""
        super().__init__(
            name="Feature_Engineering_Agent",
            system_message=AGENT_PROMPTS['feature'],
            llm_config=llm_config
        )
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform feature engineering and preprocessing.
        
        Args:
            context: Must contain 'df' (DataFrame), 'target_column'
            
        Returns:
            Dictionary with processed data and transformation info
        """
        df = context['df'].copy()
        target_column = context['target_column']
        
        print(f"⚙️ {self.name}: Starting feature engineering...")
        
        results = {
            "agent": self.name,
            "original_shape": df.shape
        }
        
        # Step 1: Handle missing values
        print(f"   - Handling missing values...")
        df_clean, imputation_info = handle_missing_values(df, strategy="auto")
        results['imputation'] = imputation_info
        
        # Step 2: Detect potential data leakage
        print(f"   - Checking for data leakage...")
        leakage_info = detect_leakage(df_clean, target_column)
        results['leakage'] = leakage_info
        
        if leakage_info.get('potential_leakage'):
            print(f"   ⚠️  Warning: Potential data leakage detected in {len(leakage_info['potential_leakage'])} features")
        
        # Step 3: Encode categorical features
        print(f"   - Encoding categorical features...")
        df_encoded, encoding_info = encode_categorical(df_clean, method="auto")
        results['encoding'] = encoding_info
        
        # Step 4: Scale numerical features
        print(f"   - Scaling numerical features...")
        df_scaled, scaler = scale_features(df_encoded, method="standard", exclude_columns=[target_column])
        results['scaling'] = {
            "method": "standard",
            "scaler": scaler
        }
        
        # Store processed dataframe
        results['processed_df'] = df_scaled
        results['final_shape'] = df_scaled.shape
        
        print(f"✅ {self.name}: Feature engineering completed")
        print(f"   - Shape: {results['original_shape']} → {results['final_shape']}")
        print(f"   - Encoded {len(encoding_info.get('encodings', {}))} categorical features")
        
        return results
