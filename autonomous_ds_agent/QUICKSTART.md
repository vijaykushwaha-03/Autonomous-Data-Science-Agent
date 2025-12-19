# 🚀 Quick Start Guide - Autonomous Data Science Agent

## ⚡ 3-Minute Setup

### 1. Navigate to Project
```bash
cd /home/vijay/Desktop/Projects/DATA_SCIENCE/autonomous_ds_agent
```

### 2. Run Setup Script
```bash
chmod +x setup.sh
./setup.sh
```

### 3. Configure API Key
```bash
# Edit .env file
nano .env

# Add your OpenAI API key:
OPENAI_API_KEY=sk-your-key-here
```

### 4. Launch Application
```bash
source venv/bin/activate
streamlit run app.py
```

**Done!** App opens at `http://localhost:8501`

---

## 📝 First Analysis (2 minutes)

1. **Upload** `data/sample_housing.csv`
2. **Select** `price` as target column
3. **Click** "Run Autonomous Analysis"
4. **Watch** the 5 agents work automatically
5. **View** results in the Results tab

---

## 🎯 What Each File Does

| File | Purpose |
|------|---------|
| `app.py` | Streamlit web interface |
| `orchestrator.py` | Coordinates all 5 agents |
| `state_manager.py` | Saves results to database |
| `config.py` | Configuration settings |
| `tools/eda_tools.py` | Data analysis functions |
| `tools/feature_tools.py` | Feature engineering |
| `tools/model_tools.py` | Model training |
| `tools/eval_tools.py` | Evaluation metrics |
| `tools/insight_tools.py` | Report generation |

---

## 🔧 Common Commands

```bash
# Activate environment
source venv/bin/activate

# Run application
streamlit run app.py

# Run tests
python test_system.py

# Deactivate environment
deactivate
```

---

## 💡 Tips

- **First time?** Use the sample dataset to test
- **Slow analysis?** Use GPT-3.5-turbo instead of GPT-4
- **Errors?** Check that OPENAI_API_KEY is set in .env
- **Cost concerns?** Each analysis costs $0.10-$0.50 with GPT-4

---

## 📊 Expected Output

After running analysis, you'll get:

✅ **Metrics** - RMSE, R², Accuracy, F1, etc.  
✅ **Visualizations** - Heatmaps, distributions, confusion matrices  
✅ **Feature Importance** - Top influential features  
✅ **Recommendations** - Actionable next steps  
✅ **Report** - Downloadable markdown file  

---

## 🐛 Troubleshooting

**Problem**: `ModuleNotFoundError`  
**Solution**: Run `pip install -r requirements.txt`

**Problem**: `OPENAI_API_KEY not found`  
**Solution**: Edit `.env` and add your API key

**Problem**: Analysis fails  
**Solution**: Check dataset has no special characters in column names

---

## 📚 Learn More

- Full documentation: `README.md`
- Project walkthrough: See artifacts
- Code examples: Check `test_system.py`

---

**Ready to impress?** This project showcases cutting-edge agentic AI! 🚀
