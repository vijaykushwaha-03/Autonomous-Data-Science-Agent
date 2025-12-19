# 🤖 Autonomous Data Science Agent

> A production-ready multi-agent AI system that autonomously performs end-to-end data science from raw CSV to actionable business insights.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![AutoGen](https://img.shields.io/badge/AutoGen-0.2+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🌟 Overview

This is **NOT a chatbot**. This is an **autonomous analytical system** powered by Microsoft AutoGen that uses 5 specialized AI agents to automatically:

- 🔍 **Explore** your data (EDA)
- ⚙️ **Engineer** features
- 🤖 **Train** multiple ML models
- 📊 **Evaluate** performance
- 💡 **Generate** business insights

**Zero manual intervention required** - just upload your CSV and get a complete analysis report.

## 🏗️ Architecture

```
User uploads CSV
      ↓
Controller / Orchestrator
      ↓
AutoGen Agent Team
 ┌──────────────────────────────┐
 │  EDA Agent                   │
 │  Feature Engineering Agent   │
 │  Model Training Agent        │
 │  Evaluation Agent            │
 │  Insight Agent               │
 └──────────────────────────────┘
      ↓
Final Report + Charts + Metrics
```

### The 5 Agents

1. **EDA Agent** - Analyzes dataset structure, detects missing values, outliers, and correlations
2. **Feature Engineering Agent** - Handles missing values, encodes categoricals, scales features
3. **Model Training Agent** - Auto-detects problem type, trains baseline models, selects best
4. **Evaluation Agent** - Calculates metrics, generates visualizations, detects overfitting
5. **Insight Agent** - Extracts feature importance, generates summaries and recommendations

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key

### Installation

```bash
# Clone the repository
cd autonomous_ds_agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

1. Copy the environment template:
```bash
cp .env.example .env
```

2. Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

### Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📖 Usage

### Web Interface

1. **Upload CSV**: Drag and drop your dataset
2. **Select Target**: Choose the column you want to predict
3. **Run Analysis**: Click "Run Autonomous Analysis"
4. **View Results**: See metrics, visualizations, and recommendations

### Programmatic Usage

```python
from orchestrator import AnalysisOrchestrator
import pandas as pd

# Load your data
df = pd.read_csv("your_data.csv")

# Initialize orchestrator
orchestrator = AnalysisOrchestrator()

# Run analysis
results = orchestrator.run_analysis(
    df=df,
    target_column="your_target_column",
    dataset_name="My Dataset"
)

# Access results
print(results['insights']['summary'])
print(results['evaluation']['metrics'])
```

## 📁 Project Structure

```
autonomous_ds_agent/
├── agents/              # Agent definitions (future expansion)
├── tools/               # Tool functions for agents
│   ├── eda_tools.py
│   ├── feature_tools.py
│   ├── model_tools.py
│   ├── eval_tools.py
│   └── insight_tools.py
├── data/                # Sample datasets
├── outputs/             # Generated reports and models
│   ├── models/
│   ├── reports/
│   └── visualizations/
├── orchestrator.py      # Main coordination logic
├── state_manager.py     # Persistence layer
├── app.py              # Streamlit UI
├── config.py           # Configuration management
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## 🎯 Features

### Automated Analysis
- ✅ Automatic problem type detection (regression/classification)
- ✅ Intelligent missing value handling
- ✅ Smart categorical encoding (one-hot vs label)
- ✅ Feature scaling and selection
- ✅ Multiple baseline model training
- ✅ Cross-validation for robust evaluation
- ✅ Overfitting detection

### Visualizations
- 📊 Correlation heatmaps
- 📈 Distribution plots
- 📉 Box plots for outlier detection
- 🎯 Confusion matrices (classification)
- 📉 ROC curves (binary classification)
- 📊 Residual plots (regression)
- 🏆 Feature importance charts

### Insights
- 💡 Natural language summaries
- 🎯 Feature importance rankings
- ⚠️ Data quality warnings
- 📝 Actionable recommendations
- 📄 Comprehensive markdown reports

### State Management
- 💾 SQLite database for persistence
- 📜 Analysis history tracking
- 🔄 Resume/replay capabilities
- 📊 Model versioning

## 🔧 Configuration

### LLM Settings

Edit `config.py` or `.env`:

```python
LLM_MODEL = "gpt-4"           # or "gpt-3.5-turbo"
LLM_TEMPERATURE = 0.1         # Lower = more deterministic
MAX_TOKENS = 2000             # Max response length
AGENT_TIMEOUT = 300           # Timeout in seconds
```

### Agent Prompts

Customize agent behavior in `config.py`:

```python
AGENT_PROMPTS = {
    "eda": "Your custom EDA agent prompt...",
    "feature": "Your custom feature engineering prompt...",
    # ... etc
}
```

## 📊 Supported Problem Types

### Regression
- Predicting continuous values
- Metrics: RMSE, MAE, R²
- Visualizations: Residual plots

### Classification
- Binary and multi-class
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
- Visualizations: Confusion matrix, ROC curve

## 🧪 Example Datasets

Try the system with these datasets:

### Regression
- House prices
- Sales forecasting
- Stock prices

### Classification
- Customer churn
- Spam detection
- Disease diagnosis

## 💰 Cost Estimation

Typical costs per analysis (using GPT-4):
- Small dataset (<1000 rows): $0.10 - $0.20
- Medium dataset (1000-10000 rows): $0.20 - $0.50
- Large dataset (>10000 rows): $0.50 - $1.00

Using GPT-3.5-turbo reduces costs by ~90%.

## 🛠️ Advanced Usage

### Custom Tools

Add your own tools to agents:

```python
# In tools/custom_tools.py
def my_custom_analysis(df):
    # Your custom logic
    return results

# Register with agent
from tools.custom_tools import my_custom_analysis
# Add to agent's tool list
```

### Model Customization

Add custom models in `tools/model_tools.py`:

```python
def train_custom_model(X_train, y_train, problem_type):
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=200)
    model.fit(X_train, y_train)
    return model
```

## 🐛 Troubleshooting

### API Key Issues
```
Error: OPENAI_API_KEY not found
```
**Solution**: Set the API key in `.env` file

### Memory Issues
```
Error: Out of memory
```
**Solution**: Reduce dataset size or use sampling

### Import Errors
```
ModuleNotFoundError: No module named 'autogen'
```
**Solution**: Run `pip install -r requirements.txt`

## 🚦 Roadmap

- [ ] Support for more ML algorithms (XGBoost, LightGBM)
- [ ] Deep learning models (TensorFlow, PyTorch)
- [ ] Time series analysis
- [ ] Natural language processing tasks
- [ ] Image classification
- [ ] Hyperparameter tuning agent
- [ ] Model deployment agent
- [ ] A/B testing capabilities
- [ ] Real-time monitoring dashboard

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- **Microsoft AutoGen** - Multi-agent framework
- **OpenAI** - GPT-4 language model
- **scikit-learn** - Machine learning library
- **Streamlit** - Web framework

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Built with ❤️ using AutoGen and OpenAI**

*This project demonstrates advanced agentic AI capabilities for autonomous data science workflows.*
