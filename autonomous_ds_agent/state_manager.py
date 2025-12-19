"""State management for autonomous data science agent."""

import sqlite3
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd


class StateManager:
    """Manages persistent state for analysis runs."""
    
    def __init__(self, db_path: str = None):
        """
        Initialize state manager.
        
        Args:
            db_path: Path to SQLite database
        """
        from config import DATABASE_PATH
        self.db_path = db_path or DATABASE_PATH
        self._init_database()
    
    def _init_database(self):
        """Initialize database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Analyses table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                target_column TEXT,
                problem_type TEXT,
                status TEXT DEFAULT 'running',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # EDA results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS eda_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                findings_json TEXT,
                visualizations_path TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id)
            )
        """)
        
        # Feature pipelines table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feature_pipelines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                pipeline_pickle BLOB,
                transformations_json TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id)
            )
        """)
        
        # Models table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                model_pickle BLOB,
                metrics_json TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id)
            )
        """)
        
        # Insights table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS insights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                report_markdown TEXT,
                recommendations_json TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def create_analysis(self, dataset_name: str, target_column: str = None) -> int:
        """
        Create a new analysis record.
        
        Args:
            dataset_name: Name of the dataset
            target_column: Target column name
            
        Returns:
            Analysis ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        timestamp = datetime.now().isoformat()
        cursor.execute(
            "INSERT INTO analyses (timestamp, dataset_name, target_column) VALUES (?, ?, ?)",
            (timestamp, dataset_name, target_column)
        )
        
        analysis_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return analysis_id
    
    def update_analysis_status(self, analysis_id: int, status: str, problem_type: str = None):
        """Update analysis status."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if problem_type:
            cursor.execute(
                "UPDATE analyses SET status = ?, problem_type = ? WHERE id = ?",
                (status, problem_type, analysis_id)
            )
        else:
            cursor.execute(
                "UPDATE analyses SET status = ? WHERE id = ?",
                (status, analysis_id)
            )
        
        conn.commit()
        conn.close()
    
    def save_eda_results(self, analysis_id: int, findings: Dict[str, Any], viz_path: str = None):
        """Save EDA results."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO eda_results (analysis_id, findings_json, visualizations_path) VALUES (?, ?, ?)",
            (analysis_id, json.dumps(findings), viz_path)
        )
        
        conn.commit()
        conn.close()
    
    def save_feature_pipeline(self, analysis_id: int, pipeline: Any, transformations: Dict[str, Any]):
        """Save feature engineering pipeline."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        pipeline_bytes = pickle.dumps(pipeline)
        cursor.execute(
            "INSERT INTO feature_pipelines (analysis_id, pipeline_pickle, transformations_json) VALUES (?, ?, ?)",
            (analysis_id, pipeline_bytes, json.dumps(transformations))
        )
        
        conn.commit()
        conn.close()
    
    def save_model(self, analysis_id: int, model_name: str, model: Any, metrics: Dict[str, float]):
        """Save trained model."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        model_bytes = pickle.dumps(model)
        cursor.execute(
            "INSERT INTO models (analysis_id, model_name, model_pickle, metrics_json) VALUES (?, ?, ?, ?)",
            (analysis_id, model_name, model_bytes, json.dumps(metrics))
        )
        
        conn.commit()
        conn.close()
    
    def save_insights(self, analysis_id: int, report: str, recommendations: List[str]):
        """Save insights and recommendations."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO insights (analysis_id, report_markdown, recommendations_json) VALUES (?, ?, ?)",
            (analysis_id, report, json.dumps(recommendations))
        )
        
        conn.commit()
        conn.close()
    
    def get_analysis_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent analysis history."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT id, timestamp, dataset_name, target_column, problem_type, status FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,)
        )
        
        rows = cursor.fetchall()
        conn.close()
        
        history = []
        for row in rows:
            history.append({
                "id": row[0],
                "timestamp": row[1],
                "dataset_name": row[2],
                "target_column": row[3],
                "problem_type": row[4],
                "status": row[5]
            })
        
        return history
