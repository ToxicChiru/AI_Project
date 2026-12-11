"""
Telemetry Logger and Analytics Engine
Tracks session events, records CSV logs, and computes driver safety score metrics.
"""

import os
import csv
import time
from collections import deque
from typing import List, Dict, Any, Optional

class TelemetryLogger:
    def __init__(self, log_dir: str = "logs", max_recent: int = 100):
        self.log_dir = log_dir
        self.max_recent = max_recent
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.session_id = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(self.log_dir, f"drive_session_{self.session_id}.csv")
        self.recent_events = deque(maxlen=self.max_recent)
        
        self.session_start = time.time()
        self.total_frames = 0
        
        # Initialize CSV file with headers
        with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Timestamp", "TimeStr", "Event", "Severity",
                "EAR", "MAR", "Pitch", "Yaw", "Roll", "DurationSec", "Message"
            ])

    def log_event(self, event_data: dict):
        """Appends event to memory buffer and CSV log."""
        self.recent_events.appendleft(event_data)
        
        metrics = event_data.get("metrics", {})
        ear = metrics.get("ear", 0.0)
        mar = metrics.get("mar", 0.0)
        pitch = metrics.get("pitch", 0.0)
        yaw = metrics.get("yaw", 0.0)
        roll = metrics.get("roll", 0.0)
        duration = metrics.get("duration", 0.0)
        
        try:
            with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    round(event_data["timestamp"], 3),
                    event_data["time_str"],
                    event_data["event"],
                    event_data["severity"],
                    ear, mar, pitch, yaw, roll,
                    round(duration, 2),
                    event_data["message"]
                ])
        except Exception:
            pass

    def get_recent_events(self, limit: int = 25) -> List[dict]:
        return list(self.recent_events)[:limit]

    def compute_safety_rating(self, drowsy_count: int, distraction_count: int, yawn_count: int) -> str:
        """Calculates safety grade (A+, A, B, C, D, F) based on incidents per hour."""
        duration_hours = max((time.time() - self.session_start) / 3600.0, 0.01)
        score = 100.0 - (drowsy_count * 25.0 + distraction_count * 15.0 + yawn_count * 5.0) / duration_hours
        score = max(0.0, min(100.0, score))
        
        if score >= 95:
            return "A+ (Excellent)"
        elif score >= 85:
            return "A (Good)"
        elif score >= 70:
            return "B (Fair)"
        elif score >= 55:
            return "C (Caution)"
        elif score >= 40:
            return "D (At Risk)"
        else:
            return "F (Danger)"

    def get_session_stats(self, driver_state) -> dict:
        elapsed_sec = int(time.time() - self.session_start)
        hours = elapsed_sec // 3600
        mins = (elapsed_sec % 3600) // 60
        secs = elapsed_sec % 60
        duration_str = f"{hours:02d}:{mins:02d}:{secs:02d}"
        
        return {
            "session_id": self.session_id,
            "session_duration": duration_str,
            "total_blinks": driver_state.total_blinks,
            "blink_rate_bpm": driver_state.blink_rate_bpm,
            "total_yawns": driver_state.total_yawns,
            "total_drowsy_incidents": driver_state.total_drowsy_incidents,
            "total_distraction_incidents": driver_state.total_distraction_incidents,
            "safety_rating": self.compute_safety_rating(
                driver_state.total_drowsy_incidents,
                driver_state.total_distraction_incidents,
                driver_state.total_yawns
            ),
            "csv_log_file": os.path.basename(self.csv_path)
        }
