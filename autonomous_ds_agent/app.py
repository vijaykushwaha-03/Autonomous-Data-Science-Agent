"""Streamlit UI for Autonomous Data Science Agent."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from orchestrator import AnalysisOrchestrator
from state_manager import StateManager
from config import validate_config, VISUALIZATIONS_DIR, REPORTS_DIR

# Page configuration
st.set_page_config(
    page_title="Autonomous Data Science Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .phase-indicator {
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        margin: 0.5rem;
    }
    .phase-complete {
        background-color: #10b981;
        color: white;
    }
    .phase-running {
        background-color: #f59e0b;
        color: white;
    }
    .phase-pending {
        background-color: #e5e7eb;
        color: #6b7280;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Autonomous Data Science Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Multi-agent AI system for end-to-end data science automation</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/clouds/200/artificial-intelligence.png", width=150)
        st.markdown("## About")
        st.info(
            "This system uses **5 specialized AI agents** to automatically perform:\n\n"
            "🔍 Exploratory Data Analysis\n\n"
            "⚙️ Feature Engineering\n\n"
            "🤖 Model Training\n\n"
            "📊 Evaluation\n\n"
            "💡 Insight Generation"
        )
        
        st.markdown("---")
        st.markdown("### Configuration")
        
        # Check API key
        try:
            validate_config()
            st.success("✅ OpenAI API configured")
        except ValueError as e:
            st.error(f"❌ {str(e)}")
            st.info("Please set OPENAI_API_KEY in .env file")
            return
        
        st.markdown("---")
        st.markdown("### Recent Analyses")
        
        # Show history
        state_manager = StateManager()
        history = state_manager.get_analysis_history(limit=5)
        
        if history:
            for item in history:
                status_emoji = "✅" if item["status"] == "completed" else "⏳" if item["status"] == "running" else "❌"
                st.markdown(f"{status_emoji} **{item['dataset_name']}**")
                st.caption(f"ID: {item['id']} | {item['timestamp'][:10]}")
        else:
            st.caption("No previous analyses")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📤 New Analysis", "📊 Results", "📚 Documentation"])
    
    with tab1:
        run_new_analysis()
    
    with tab2:
        view_results()
    
    with tab3:
        show_documentation()


def run_new_analysis():
    """Run new analysis interface."""
    
    st.markdown("### Upload Your Dataset")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="Upload your dataset in CSV format"
        )
    
    if uploaded_file is not None:
        # Load data
        df = pd.read_csv(uploaded_file)
        
        st.success(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
        
        # Show preview
        with st.expander("📋 Data Preview", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
        
        # Configuration
        st.markdown("### Analysis Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            target_column = st.selectbox(
                "Select Target Column",
                options=df.columns.tolist(),
                help="Choose the column you want to predict"
            )
        
        with col2:
            dataset_name = st.text_input(
                "Dataset Name",
                value=uploaded_file.name.replace('.csv', ''),
                help="Give your dataset a memorable name"
            )
        
        # Run analysis button
        st.markdown("---")
        
        if st.button("🚀 Run Autonomous Analysis", use_container_width=True):
            run_analysis_workflow(df, target_column, dataset_name)


def run_analysis_workflow(df: pd.DataFrame, target_column: str, dataset_name: str):
    """Execute the analysis workflow with progress tracking."""
    
    # Progress tracking
    progress_container = st.container()
    
    with progress_container:
        st.markdown("### 🔄 Analysis in Progress")
        
        # Phase indicators
        phases = {
            "EDA": "pending",
            "Feature Engineering": "pending",
            "Model Training": "pending",
            "Evaluation": "pending",
            "Insights": "pending"
        }
        
        phase_placeholder = st.empty()
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_phase(phase_name: str, status: str):
            phases[phase_name] = status
            phase_html = ""
            for name, stat in phases.items():
                phase_html += f'<span class="phase-indicator phase-{stat}">{name}</span>'
            phase_placeholder.markdown(phase_html, unsafe_allow_html=True)
        
        # Initialize orchestrator
        try:
            orchestrator = AnalysisOrchestrator()
            
            # Store original print to capture output
            import io
            from contextlib import redirect_stdout
            
            output_buffer = io.StringIO()
            
            # Run analysis with progress updates
            with redirect_stdout(output_buffer):
                # Phase 1: EDA
                update_phase("EDA", "running")
                status_text.text("🔍 Analyzing dataset structure and statistics...")
                progress_bar.progress(0.1)
                
                # Start analysis
                results = {}
                
                # EDA
                from tools.eda_tools import (
                    analyze_dataset_structure, calculate_statistics,
                    detect_missing_values, detect_outliers,
                    calculate_correlations, generate_visualizations
                )
                
                analysis_id = orchestrator.state_manager.create_analysis(dataset_name, target_column)
                viz_dir = VISUALIZATIONS_DIR / f"analysis_{analysis_id}"
                
                results['eda'] = {
                    "structure": analyze_dataset_structure(df),
                    "statistics": calculate_statistics(df),
                    "missing_values": detect_missing_values(df),
                    "outliers": detect_outliers(df),
                    "correlations": calculate_correlations(df),
                    "visualizations": generate_visualizations(df, viz_dir, target_column)
                }
                
                update_phase("EDA", "complete")
                progress_bar.progress(0.2)
                
                # Phase 2: Feature Engineering
                update_phase("Feature Engineering", "running")
                status_text.text("⚙️ Engineering features and preprocessing data...")
                progress_bar.progress(0.3)
                
                from tools.feature_tools import (
                    handle_missing_values, encode_categorical,
                    scale_features, detect_leakage
                )
                
                df_clean, imputation_info = handle_missing_values(df)
                leakage_info = detect_leakage(df_clean, target_column)
                df_encoded, encoding_info = encode_categorical(df_clean)
                df_scaled, scaler = scale_features(df_encoded, exclude_columns=[target_column])
                
                results['feature_engineering'] = {
                    "imputation": imputation_info,
                    "encoding": encoding_info,
                    "leakage": leakage_info
                }
                
                update_phase("Feature Engineering", "complete")
                progress_bar.progress(0.5)
                
                # Phase 3: Model Training
                update_phase("Model Training", "running")
                status_text.text("🤖 Training multiple baseline models...")
                progress_bar.progress(0.6)
                
                from tools.model_tools import (
                    detect_problem_type, split_data, train_baseline_models
                )
                
                problem_type = detect_problem_type(df_scaled, target_column)
                X_train, X_test, y_train, y_test = split_data(df_scaled, target_column)
                models_results = train_baseline_models(X_train, y_train, problem_type)
                
                best_model_name = max(models_results.keys(), key=lambda k: models_results[k]["cv_mean"])
                best_model = models_results[best_model_name]["model"]
                
                results['model_training'] = {
                    "problem_type": problem_type,
                    "models": {k: {"cv_mean": v["cv_mean"], "cv_std": v["cv_std"]} for k, v in models_results.items()},
                    "best_model": best_model_name
                }
                
                update_phase("Model Training", "complete")
                progress_bar.progress(0.75)
                
                # Phase 4: Evaluation
                update_phase("Evaluation", "running")
                status_text.text("📊 Evaluating model performance...")
                progress_bar.progress(0.85)
                
                from tools.eval_tools import (
                    calculate_metrics, generate_confusion_matrix,
                    plot_roc_curve, plot_residuals
                )
                from tools.model_tools import make_predictions
                
                y_pred = make_predictions(best_model, X_test)
                y_pred_proba = None
                if problem_type == "classification" and hasattr(best_model, "predict_proba"):
                    y_pred_proba = best_model.predict_proba(X_test)
                
                metrics = calculate_metrics(y_test, y_pred, problem_type, y_pred_proba)
                
                viz_paths = {}
                if problem_type == "classification":
                    viz_paths["confusion_matrix"] = generate_confusion_matrix(y_test, y_pred, viz_dir)
                    if y_pred_proba is not None and len(y_test.unique()) == 2:
                        viz_paths["roc_curve"] = plot_roc_curve(y_test, y_pred_proba, viz_dir)
                else:
                    viz_paths["residuals"] = plot_residuals(y_test, y_pred, viz_dir)
                
                results['evaluation'] = {
                    "metrics": metrics,
                    "visualizations": viz_paths
                }
                
                update_phase("Evaluation", "complete")
                progress_bar.progress(0.95)
                
                # Phase 5: Insights
                update_phase("Insights", "running")
                status_text.text("💡 Generating insights and recommendations...")
                
                from tools.insight_tools import (
                    extract_feature_importance, generate_summary,
                    create_recommendations, generate_report
                )
                
                feature_importance = extract_feature_importance(best_model, X_train.columns.tolist())
                
                complete_results = {
                    "eda": results['eda'],
                    "feature_engineering": results['feature_engineering'],
                    "problem_type": problem_type,
                    "evaluation": results['evaluation'],
                    "feature_importance": feature_importance
                }
                
                summary = generate_summary(complete_results)
                recommendations = create_recommendations(complete_results)
                report_path = generate_report(complete_results, REPORTS_DIR / f"analysis_{analysis_id}")
                
                results['insights'] = {
                    "summary": summary,
                    "recommendations": recommendations,
                    "report_path": report_path,
                    "feature_importance": feature_importance
                }
                
                update_phase("Insights", "complete")
                progress_bar.progress(1.0)
                status_text.text("✅ Analysis completed successfully!")
                
                # Store in session state
                st.session_state['latest_results'] = results
                st.session_state['latest_analysis_id'] = analysis_id
                
                st.success("🎉 Analysis completed! Switch to the 'Results' tab to view insights.")
                st.balloons()
                
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            st.exception(e)


def view_results():
    """View analysis results."""
    
    if 'latest_results' not in st.session_state:
        st.info("👈 Run an analysis first to see results here")
        return
    
    results = st.session_state['latest_results']
    analysis_id = st.session_state.get('latest_analysis_id')
    
    # Summary
    st.markdown("### 📝 Executive Summary")
    if 'insights' in results:
        st.info(results['insights']['summary'])
    
    # Metrics
    st.markdown("### 📊 Model Performance")
    
    if 'evaluation' in results:
        metrics = results['evaluation']['metrics']
        
        cols = st.columns(len(metrics))
        for idx, (metric, value) in enumerate(metrics.items()):
            with cols[idx]:
                st.metric(metric.upper().replace('_', ' '), f"{value:.4f}")
    
    # Feature Importance
    st.markdown("### 🎯 Feature Importance")
    
    if 'insights' in results and 'feature_importance' in results['insights']:
        top_features = results['insights']['feature_importance'].get('top_features', [])
        
        if top_features:
            # Create bar chart
            features_df = pd.DataFrame(top_features)
            
            if 'importance' in features_df.columns:
                fig = px.bar(
                    features_df.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title='Top 10 Most Important Features',
                    color='importance',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
    
    # Visualizations
    st.markdown("### 📈 Visualizations")
    
    viz_dir = VISUALIZATIONS_DIR / f"analysis_{analysis_id}"
    
    if viz_dir.exists():
        viz_files = list(viz_dir.glob("*.png"))
        
        if viz_files:
            cols = st.columns(2)
            for idx, viz_file in enumerate(viz_files):
                with cols[idx % 2]:
                    st.image(str(viz_file), caption=viz_file.stem.replace('_', ' ').title())
    
    # Recommendations
    st.markdown("### 💡 Recommendations")
    
    if 'insights' in results and 'recommendations' in results['insights']:
        for i, rec in enumerate(results['insights']['recommendations'], 1):
            st.markdown(f"{i}. {rec}")
    
    # Download report
    st.markdown("### 📥 Download Report")
    
    if 'insights' in results and 'report_path' in results['insights']:
        report_path = Path(results['insights']['report_path'])
        if report_path.exists():
            with open(report_path, 'r') as f:
                report_content = f.read()
            
            st.download_button(
                label="📄 Download Full Report (Markdown)",
                data=report_content,
                file_name=f"analysis_report_{analysis_id}.md",
                mime="text/markdown"
            )


def show_documentation():
    """Show documentation."""
    
    st.markdown("""
    ## 📚 Documentation
    
    ### How It Works
    
    The Autonomous Data Science Agent uses **5 specialized AI agents** that work together:
    
    #### 🔍 1. EDA Agent
    - Analyzes dataset structure and statistics
    - Detects missing values and outliers
    - Calculates correlations
    - Generates visualizations
    
    #### ⚙️ 2. Feature Engineering Agent
    - Handles missing values intelligently
    - Encodes categorical features
    - Scales numerical features
    - Detects potential data leakage
    
    #### 🤖 3. Model Training Agent
    - Automatically detects problem type (regression/classification)
    - Trains multiple baseline models
    - Uses cross-validation for robust evaluation
    - Selects the best performing model
    
    #### 📊 4. Evaluation Agent
    - Calculates appropriate metrics
    - Generates confusion matrices and ROC curves
    - Detects overfitting
    - Compares model performance
    
    #### 💡 5. Insight Agent
    - Extracts feature importance
    - Generates natural language summaries
    - Provides actionable recommendations
    - Creates comprehensive reports
    
    ### Supported Problem Types
    
    - **Regression**: Predicting continuous values (e.g., house prices, sales)
    - **Classification**: Predicting categories (e.g., spam detection, customer churn)
    
    ### Best Practices
    
    1. **Clean Data**: While the system handles missing values, cleaner data = better results
    2. **Feature Selection**: Include relevant features for your target variable
    3. **Target Column**: Ensure your target column is properly labeled
    4. **Sample Size**: Larger datasets generally produce more reliable models
    
    ### Technical Stack
    
    - **AutoGen**: Multi-agent orchestration
    - **OpenAI GPT-4**: Agent reasoning
    - **scikit-learn**: Machine learning
    - **Streamlit**: Web interface
    - **SQLite**: State persistence
    
    ### Support
    
    For issues or questions, please check the README.md file in the project directory.
    """)


if __name__ == "__main__":
    main()
