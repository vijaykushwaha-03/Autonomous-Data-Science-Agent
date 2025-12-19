"""Simple test script to verify the autonomous data science agent."""

import pandas as pd
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

def test_tools():
    """Test individual tool functions."""
    print("🧪 Testing Tools...")
    
    # Create sample data
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [2, 4, 6, 8, 10],
        'category': ['A', 'B', 'A', 'B', 'A'],
        'target': [10, 20, 30, 40, 50]
    })
    
    # Test EDA tools
    from tools.eda_tools import analyze_dataset_structure, calculate_statistics
    
    structure = analyze_dataset_structure(df)
    print(f"✅ Dataset structure: {structure['shape']}")
    
    stats = calculate_statistics(df)
    print(f"✅ Statistics calculated")
    
    # Test feature tools
    from tools.feature_tools import handle_missing_values, encode_categorical
    
    df_clean, info = handle_missing_values(df)
    print(f"✅ Missing values handled")
    
    df_encoded, enc_info = encode_categorical(df_clean)
    print(f"✅ Categorical encoding done")
    
    # Test model tools
    from tools.model_tools import detect_problem_type, split_data
    
    problem_type = detect_problem_type(df_encoded, 'target')
    print(f"✅ Problem type detected: {problem_type}")
    
    X_train, X_test, y_train, y_test = split_data(df_encoded, 'target')
    print(f"✅ Data split: train={len(X_train)}, test={len(X_test)}")
    
    print("\n✅ All tool tests passed!")
    return True


def test_state_manager():
    """Test state management."""
    print("\n🧪 Testing State Manager...")
    
    from state_manager import StateManager
    
    sm = StateManager()
    
    # Create analysis
    analysis_id = sm.create_analysis("test_dataset", "target")
    print(f"✅ Created analysis ID: {analysis_id}")
    
    # Update status
    sm.update_analysis_status(analysis_id, "completed", "regression")
    print(f"✅ Updated analysis status")
    
    # Get history
    history = sm.get_analysis_history(limit=5)
    print(f"✅ Retrieved history: {len(history)} analyses")
    
    print("\n✅ State manager tests passed!")
    return True


def test_config():
    """Test configuration."""
    print("\n🧪 Testing Configuration...")
    
    from config import LLM_CONFIG, AGENT_PROMPTS
    
    print(f"✅ LLM Model: {LLM_CONFIG.get('model', 'not set')}")
    print(f"✅ Agent prompts loaded: {len(AGENT_PROMPTS)} agents")
    
    # Check if API key is set (don't print it)
    api_key = LLM_CONFIG.get('api_key', '')
    if api_key and api_key != '':
        print(f"✅ API key configured")
    else:
        print(f"⚠️  API key not set - set OPENAI_API_KEY in .env")
    
    print("\n✅ Configuration tests passed!")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("🤖 Autonomous Data Science Agent - Test Suite")
    print("=" * 60)
    
    try:
        test_config()
        test_tools()
        test_state_manager()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        print("\n🚀 Ready to run: streamlit run app.py")
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
