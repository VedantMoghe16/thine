"""
Emotion Dynamics Engine for Thine.
Replaces the static GoEmotions graph with a Time-Series Momentum Tracker.
Calculates the first derivative (velocity) of relationships.
"""

import sqlite3
import math
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("thine.emotion_dynamics")
router = APIRouter(prefix="/api/emotions", tags=["Emotion Dynamics"])

# ══════════════════════════════════
#  TIME-SERIES DATABASE SETUP
# ══════════════════════════════════

DB_PATH = "thine_emotions.db"

def init_db():
    """Initialize a structured SQL database optimized for time-series queries."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS emotion_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                emotion_label TEXT NOT NULL,
                source_text TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_person_time ON emotion_events(person_name, timestamp)")

init_db()

# ══════════════════════════════════
#  MATH & KINEMATICS
# ══════════════════════════════════

def calculate_average_coordinates(events: List[Tuple]) -> Tuple[float, float]:
    """Calculate the centroid of a list of (valence, arousal) tuples."""
    if not events:
        return 0.0, 0.0
    avg_v = sum(e[0] for e in events) / len(events)
    avg_a = sum(e[1] for e in events) / len(events)
    return round(avg_v, 3), round(avg_a, 3)

def fetch_time_window(person: str, start_date: datetime, end_date: datetime) -> List[Tuple]:
    """Fetch raw (valence, arousal) events within a specific time window."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            SELECT valence, arousal FROM emotion_events 
            WHERE person_name = ? AND timestamp >= ? AND timestamp <= ?
            """,
            (person, start_date.isoformat(), end_date.isoformat())
        )
        return cursor.fetchall()

# ══════════════════════════════════
#  THE MOMENTUM ENGINE
# ══════════════════════════════════

def compute_relationship_velocity(person: str) -> Dict[str, Any]:
    """
    The core innovation: Computes where a relationship is *heading*, not just where it is.
    Compares the 3-day Current State against the 30-day Moving Average.
    """
    now = datetime.now()
    thirty_days_ago = now - timedelta(days=30)
    three_days_ago = now - timedelta(days=3)

    # 1. Establish the Baseline (30-day moving average)
    baseline_events = fetch_time_window(person, thirty_days_ago, three_days_ago)
    base_v, base_a = calculate_average_coordinates(baseline_events)

    # 2. Establish Current State (Last 72 hours)
    current_events = fetch_time_window(person, three_days_ago, now)
    
    # If no recent interactions, they are decaying back to their baseline
    if not current_events:
        return {
            "name": person,
            "current_x": base_v,
            "current_y": base_a,
            "vector_x": 0.0,
            "vector_y": 0.0,
            "status": "dormant"
        }

    curr_v, curr_a = calculate_average_coordinates(current_events)

    # 3. Calculate the Delta (Velocity / First Derivative)
    # This represents the Momentum Vector.
    vector_x = round(curr_v - base_v, 3)
    vector_y = round(curr_a - base_a, 3)
    
    # Calculate magnitude of the shift
    magnitude = math.sqrt(vector_x**2 + vector_y**2)

    # 4. Anomaly Detection: Is this shift a red flag?
    is_anomaly = False
    anomaly_reason = None
    
    # E.g., If valence drops by more than 0.4 in 3 days, trigger an alert.
    if vector_x < -0.4:
        is_anomaly = True
        anomaly_reason = "Sharp drop in valence (frustration/disappointment increasing rapidly)."
    
    # E.g., If arousal spikes without positive valence (Panic/Anger)
    elif vector_y > 0.5 and curr_v < 0:
        is_anomaly = True
        anomaly_reason = "High negative arousal spike (tension/conflict escalating)."

    return {
        "name": person,
        "baseline_x": base_v,
        "baseline_y": base_a,
        "current_x": curr_v,  # Plot the dot here
        "current_y": curr_a,
        "vector_x": vector_x, # Draw an arrow pointing this way
        "vector_y": vector_y,
        "shift_magnitude": round(magnitude, 3),
        "is_anomaly": is_anomaly,
        "anomaly_reason": anomaly_reason
    }

# ══════════════════════════════════
#  API ROUTES
# ══════════════════════════════════

class AnalyzeLandscapeRequest(BaseModel):
    people: List[str]

@router.post("/landscape/momentum")
async def get_landscape_momentum(req: AnalyzeLandscapeRequest):
    """
    Returns the dynamic momentum for all requested relationships.
    Used by the frontend to draw the Comet/Arrow graphs.
    """
    landscape = []
    anomalies = []

    for person in req.people:
        velocity_data = compute_relationship_velocity(person)
        landscape.append(velocity_data)
        
        if velocity_data.get("is_anomaly"):
            anomalies.append(velocity_data)

    # If anomalies exist, Thine will use GPT-4o to synthesize an insight based on the math.
    insight = None
    if anomalies:
        insight = generate_anomaly_insight(anomalies)

    return {
        "landscape": landscape,
        "anomalies_detected": len(anomalies),
        "thine_insight": insight
    }

def generate_anomaly_insight(anomalies: List[Dict]) -> str:
    """
    Translates the mathematical divergence into an elite co-founder insight.
    (In production, this calls GPT-4o. Mocked here for clarity.)
    """
    names = [a["name"] for a in anomalies]
    return (
        f"I'm looking at your relationship velocity. Your interactions with {', '.join(names)} "
        f"have diverged sharply from their 30-day baseline. The data shows a massive drop in patience. "
        f"Don't write them off as 'having a bad week'—this is a systemic shift. Address it today."
    )