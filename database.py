"""
SQLite Persistence Layer for Contact Center Shift & Adherence Reconciler.
Configured for thread-safe operations with Write-Ahead Logging (WAL) mode.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from datetime import datetime
from typing import Optional, Dict, Any, List
import pandas as pd


DB_DIR = "data"
DB_NAME = "reconciler.db"
DEFAULT_DB_PATH = os.path.join(DB_DIR, DB_NAME)


def get_db_path() -> str:
    """Returns the database file path, verifying directory availability."""
    env_path = os.environ.get("RECONCILER_DB_PATH")
    if env_path:
        return env_path
    try:
        os.makedirs(DB_DIR, exist_ok=True)
        # Test if data directory is writable
        test_file = os.path.join(DB_DIR, ".write_test")
        try:
            with open(test_file, "w") as f:
                f.write("ok")
            if os.path.exists(test_file):
                os.remove(test_file)
            return DEFAULT_DB_PATH
        except (OSError, PermissionError):
            pass
    except Exception:
        pass
    
    # Fallback to temp directory when workspace is in a restricted sandbox
    fallback_dir = os.path.join(tempfile.gettempdir(), "antigravity_reconciler")
    os.makedirs(fallback_dir, exist_ok=True)
    return os.path.join(fallback_dir, DB_NAME)


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Creates and returns a thread-safe SQLite connection configured with WAL mode.
    """
    path = db_path or get_db_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initializes tables for macro reports and reconciliation runs."""
    conn = get_db_connection(db_path)
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS macro_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                date TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                department TEXT NOT NULL,
                team_leader TEXT NOT NULL,
                prod_duration_sec REAL DEFAULT 0,
                ext_acw_mins REAL DEFAULT 0,
                unsch_breaks_mins REAL DEFAULT 0,
                system_issues_mins REAL DEFAULT 0,
                other_aux_mins REAL DEFAULT 0,
                scheduled_hours REAL DEFAULT 8.0
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cx1_reconciliation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                source_name TEXT NOT NULL,
                run_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                target_date TEXT,
                planned_hc INTEGER,
                actual_hc INTEGER,
                absent_hc INTEGER,
                total_delivered_hours REAL,
                adherence_pct REAL,
                capacity_delivery_pct REAL,
                deficit_hours REAL
            );
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_macro_date ON macro_records(date);
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_macro_dept ON macro_records(department);
        """)
    conn.close()


def save_macro_records(df: pd.DataFrame, source_name: str, batch_id: Optional[str] = None, db_path: Optional[str] = None) -> str:
    """
    Persists a normalized macro dataset to SQLite in WAL mode.
    """
    if df.empty:
        return ""
    
    init_db(db_path)
    b_id = batch_id or datetime.now().strftime("BATCH_%Y%m%d_%H%M%S")
    conn = get_db_connection(db_path)
    
    records = []
    for _, row in df.iterrows():
        records.append((
            b_id,
            source_name,
            str(row.get("date", "")),
            str(row.get("agent_name", "")),
            str(row.get("department", "Unknown")),
            str(row.get("team_leader", "Unknown")),
            float(row.get("prod_duration_sec", 0.0)),
            float(row.get("ext_acw_mins", 0.0)),
            float(row.get("unsch_breaks_mins", 0.0)),
            float(row.get("system_issues_mins", 0.0)),
            float(row.get("other_aux_mins", 0.0)),
            float(row.get("scheduled_hours", 8.0)),
        ))
        
    with conn:
        conn.executemany("""
            INSERT INTO macro_records (
                batch_id, source_name, date, agent_name, department, team_leader,
                prod_duration_sec, ext_acw_mins, unsch_breaks_mins, system_issues_mins,
                other_aux_mins, scheduled_hours
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, records)
        
    conn.close()
    return b_id


def load_latest_macro_records(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Loads the most recent macro dataset from SQLite.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    with conn:
        latest = conn.execute("SELECT batch_id FROM macro_records ORDER BY id DESC LIMIT 1").fetchone()
        if not latest:
            conn.close()
            return pd.DataFrame()
        latest_batch = latest["batch_id"]
        df = pd.read_sql_query(
            "SELECT date, agent_name, department, team_leader, prod_duration_sec, "
            "ext_acw_mins, unsch_breaks_mins, system_issues_mins, other_aux_mins, scheduled_hours "
            "FROM macro_records WHERE batch_id = ? ORDER BY date DESC, agent_name ASC",
            conn,
            params=(latest_batch,),
        )
    conn.close()
    return df
