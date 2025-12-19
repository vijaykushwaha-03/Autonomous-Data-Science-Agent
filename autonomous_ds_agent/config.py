"""Configuration management for Autonomous Data Science Agent."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Create directories if they don't exist
for directory in [DATA_DIR, OUTPUTS_DIR, MODELS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))

# Agent Configuration
AGENT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "300"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# Database Configuration
DATABASE_PATH = os.getenv("DATABASE_PATH", str(OUTPUTS_DIR / "analysis_state.db"))

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# AutoGen LLM Config
LLM_CONFIG = {
    "model": LLM_MODEL,
    "api_key": OPENAI_API_KEY,
    "temperature": LLM_TEMPERATURE,
    "max_tokens": MAX_TOKENS,
    "timeout": AGENT_TIMEOUT,
}

# Agent System Prompts
AGENT_PROMPTS = {
    "eda": """You are an expert data scientist performing exploratory data analysis.
Your responsibilities:
- Analyze dataset structure, types, and basic statistics
- Detect missing values and outliers
- Calculate correlations between features
- Generate insightful visualizations
- Provide clear, quantitative findings

Use the provided tools to perform thorough analysis. Be specific and data-driven in your observations.""",

    "feature": """You are an ML engineer specializing in feature engineering.
Your responsibilities:
- Handle missing values using appropriate strategies
- Encode categorical features (one-hot or label encoding)
- Scale numerical features appropriately
- Select relevant features and remove redundant ones
- Detect potential data leakage
- Create reusable preprocessing pipelines

Make intelligent decisions based on data characteristics. Explain your choices.""",

    "model": """You are an ML engineer responsible for model training.
Your responsibilities:
- Automatically detect problem type (regression or classification)
- Split data properly with stratification if needed
- Train multiple baseline models (Linear, Tree-based, Ensemble)
- Use cross-validation for robust evaluation
- Select the best performing model

Focus on creating reliable baseline models. Document your training process.""",

    "evaluation": """You are an ML reviewer evaluating model performance.
Your responsibilities:
- Calculate appropriate metrics based on problem type
- Generate confusion matrices and ROC curves for classification
- Plot residuals and error distributions for regression
- Compare multiple models objectively
- Detect overfitting (train vs test performance)
- Provide recommendations for improvement

Be critical and thorough in your evaluation. Highlight both strengths and weaknesses.""",

    "insight": """You are a senior data science consultant translating technical results into business insights.
Your responsibilities:
- Summarize the entire analysis in clear, non-technical language
- Explain which features are most important and why
- Describe model performance in business terms
- Provide actionable recommendations
- Highlight limitations and risks
- Generate a comprehensive final report

Focus on clarity and actionability. Your audience may not be technical experts."""
}

def validate_config():
    """Validate that required configuration is present."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY not found. Please set it in .env file or environment variables."
        )
    return True
