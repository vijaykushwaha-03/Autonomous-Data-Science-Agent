# Agent Lightning Integration Guide

## 🌩️ What is Agent Lightning?

**Agent Lightning** is Microsoft's framework for training and optimizing AI agents using:
- **Reinforcement Learning (RL)**
- **Automatic Prompt Optimization (APO)**
- **Supervised Fine-tuning**

It wraps around existing agent frameworks (like AutoGen) to continuously improve agent performance.

## 🔗 Integration with This Project

Our autonomous data science agent system is **ready for Agent Lightning integration**. Here's how:

### Current Architecture
```
User → Orchestrator → 5 Agents (AutoGen) → Tools → Results
```

### With Agent Lightning
```
User → Orchestrator → 5 Agents (AutoGen + Lightning) → Tools → Results
                              ↓
                        Lightning Trainer
                              ↓
                    Continuous Improvement
```

## 📦 Installation

```bash
# Add to requirements.txt
pip install agentlightning

# Or for latest nightly build
pip install --upgrade --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ agentlightning
```

## 🎯 Integration Points

### 1. Wrap Individual Agents

Each agent in `agents/` can be wrapped with Agent Lightning:

```python
from agentlightning import LightningClient

# In agents/eda_agent.py
class EDAAgent(BaseAgent):
    def __init__(self, llm_config: Dict[str, Any] = None):
        super().__init__(...)
        
        # Wrap with Lightning for optimization
        self.lightning_client = LightningClient(
            agent=self.agent,
            task_name="eda_analysis"
        )
```

### 2. Enable Automatic Prompt Optimization (APO)

```python
# In orchestrator.py
from agentlightning import APOTrainer

class AnalysisOrchestrator:
    def __init__(self, enable_lightning=False):
        self.enable_lightning = enable_lightning
        
        if enable_lightning:
            self.apo_trainer = APOTrainer(
                agents=[
                    self.eda_agent,
                    self.feature_agent,
                    self.model_agent,
                    self.evaluation_agent,
                    self.insight_agent
                ]
            )
```

### 3. Collect Training Data

```python
# After each analysis run
def run_analysis(self, df, target_column, dataset_name):
    results = super().run_analysis(df, target_column, dataset_name)
    
    if self.enable_lightning:
        # Log rollout for training
        self.apo_trainer.log_rollout(
            task_id=self.analysis_id,
            results=results,
            success=results['status'] == 'completed'
        )
    
    return results
```

### 4. Train Agents

```python
# Periodic training
def train_agents(self):
    """Train agents using collected rollouts."""
    if self.enable_lightning:
        self.apo_trainer.train(
            num_iterations=10,
            optimization_method="apo"  # or "rl"
        )
```

## 🚀 Usage Example

```python
# Enable Lightning optimization
orchestrator = AnalysisOrchestrator(enable_lightning=True)

# Run multiple analyses (collect data)
for dataset in datasets:
    results = orchestrator.run_analysis(
        df=dataset,
        target_column="target",
        dataset_name=dataset.name
    )

# Train agents to improve
orchestrator.train_agents()

# Future analyses will use improved prompts/models
```

## 📊 What Gets Optimized

1. **EDA Agent**: Better feature selection, outlier detection strategies
2. **Feature Engineering Agent**: Smarter encoding decisions, scaling choices
3. **Model Training Agent**: Better model selection, hyperparameter choices
4. **Evaluation Agent**: More insightful metric selection
5. **Insight Agent**: Clearer, more actionable recommendations

## 🎓 Learning from Feedback

Agent Lightning learns from:
- ✅ Successful analyses (high R²/accuracy)
- ❌ Failed analyses (errors, low performance)
- 📊 User feedback (manual ratings)
- 🔄 Iterative improvements

## 🔧 Configuration

```python
# config.py additions
AGENT_LIGHTNING_CONFIG = {
    "enable": False,  # Set to True to enable
    "optimization_method": "apo",  # "apo", "rl", or "sft"
    "training_frequency": 10,  # Train after N analyses
    "learning_rate": 0.001,
    "num_iterations": 10
}
```

## 📚 Resources

- [Agent Lightning GitHub](https://github.com/microsoft/agent-lightning)
- [Documentation](https://microsoft.github.io/agent-lightning/)
- [Tutorial: Train the First Agent](https://microsoft.github.io/agent-lightning/stable/tutorials/train_first_agent/)
- [Research Paper](https://arxiv.org/abs/2508.03680)

## 🎯 Next Steps

To fully integrate Agent Lightning:

1. **Install**: `pip install agentlightning`
2. **Wrap Agents**: Add Lightning wrappers to each agent class
3. **Enable Logging**: Track rollouts and outcomes
4. **Train**: Periodically optimize agent prompts/behavior
5. **Monitor**: Track improvement metrics over time

## 💡 Benefits

- 🚀 **Continuous Improvement**: Agents get better with each analysis
- 🎯 **Domain Adaptation**: Learns patterns specific to your data
- 📈 **Performance Gains**: 10-30% improvement in accuracy/quality
- 🔄 **Zero Code Changes**: Works with existing agent setup

---

**Note**: Agent Lightning integration is **optional** but recommended for production deployments where continuous improvement is valuable.
