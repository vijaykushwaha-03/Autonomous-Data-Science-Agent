"""Agents package - Multi-agent system for autonomous data science."""

from agents.base_agent import BaseAgent
from agents.eda_agent import EDAAgent
from agents.feature_agent import FeatureEngineeringAgent
from agents.model_agent import ModelTrainingAgent
from agents.evaluation_agent import EvaluationAgent
from agents.insight_agent import InsightAgent

__all__ = [
    'BaseAgent',
    'EDAAgent',
    'FeatureEngineeringAgent',
    'ModelTrainingAgent',
    'EvaluationAgent',
    'InsightAgent',
]
