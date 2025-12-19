"""Base agent class for all autonomous data science agents."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import autogen
from config import LLM_CONFIG


class BaseAgent(ABC):
    """Abstract base class for all agents in the system."""
    
    def __init__(self, name: str, system_message: str, llm_config: Dict[str, Any] = None):
        """
        Initialize base agent.
        
        Args:
            name: Agent name
            system_message: System prompt for the agent
            llm_config: LLM configuration
        """
        self.name = name
        self.system_message = system_message
        self.llm_config = llm_config or LLM_CONFIG
        
        # Create AutoGen assistant
        self.agent = autogen.AssistantAgent(
            name=self.name,
            system_message=self.system_message,
            llm_config=self.llm_config,
        )
    
    @abstractmethod
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute agent's primary task.
        
        Args:
            context: Execution context with data and parameters
            
        Returns:
            Results dictionary
        """
        pass
    
    def get_agent(self) -> autogen.AssistantAgent:
        """Get the underlying AutoGen agent."""
        return self.agent
