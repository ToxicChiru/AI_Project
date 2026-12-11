"""
Personalized Adaptive Calibrator
Directly addresses the Research Gap identified in literature (Slide 4 & 5):
'Existing systems rely on fixed thresholds failing across face structures...'
Establishes personalized baseline EAR, MAR, and neutral head pose for each driver.
"""

import time
import json
import os
import numpy as np
from typing import Optional, Dict, Any

class AdaptiveCalibrator:
    def __init__(self, calibration_duration_sec: float = 5.0,
                 ear_factor: float = 0.72, mar_factor: float = 1.60):
        self.duration_sec = calibration_duration_sec
        self.ear_factor = ear_factor
        self.mar_factor = mar_factor
        
        self.is_calibrating = False
        self.is_calibrated = False
        self.start_time: Optional[float] = None
        
        # Sample buffers
        self.ear_samples = []
        self.mar_samples = []
        self.pitch_samples = []
        self.yaw_samples = []
        self.roll_samples = []
        
        # Calibrated baselines
        self.baseline_ear = 0.30
        self.baseline_mar = 0.20
        self.offset_pitch = 0.0
        self.offset_yaw = 0.0
        self.offset_roll = 0.0
        
        # Recommended dynamic thresholds
        self.calibrated_ear_threshold = 0.24
        self.calibrated_mar_threshold = 0.55
        
    def start(self):
        """Starts a dynamic calibration routine."""
        self.is_calibrating = True
        self.is_calibrated = False
        self.start_time = time.time()
        self.ear_samples.clear()
        self.mar_samples.clear()
        self.pitch_samples.clear()
        self.yaw_samples.clear()
        self.roll_samples.clear()
        
    def add_sample(self, ear: float, mar: float, pitch: float, yaw: float, roll: float) -> bool:
        """
        Adds a sample during calibration. Returns True if calibration completed on this sample.
        """
        if not self.is_calibrating or self.start_time is None:
            return False
            
        elapsed = time.time() - self.start_time
        if ear > 0.05:  # Filter out anomalies
            self.ear_samples.append(ear)
        if mar > 0.05:
            self.mar_samples.append(mar)
        self.pitch_samples.append(pitch)
        self.yaw_samples.append(yaw)
        self.roll_samples.append(roll)
        
        if elapsed >= self.duration_sec:
            self.finalize()
            return True
        return False
        
    def get_progress(self) -> float:
        """Returns calibration progress between 0.0 and 1.0."""
        if not self.is_calibrating or self.start_time is None:
            return 1.0 if self.is_calibrated else 0.0
        elapsed = time.time() - self.start_time
        return min(1.0, elapsed / max(self.duration_sec, 0.1))
        
    def finalize(self):
        """Computes statistical baselines and updates thresholds."""
        self.is_calibrating = False
        if len(self.ear_samples) < 10:
            # Not enough samples, keep defaults
            self.is_calibrated = True
            return
            
        # Compute means and standard deviations
        mean_ear = float(np.mean(self.ear_samples))
        mean_mar = float(np.mean(self.mar_samples))
        
        self.baseline_ear = mean_ear
        self.baseline_mar = mean_mar
        
        self.offset_pitch = float(np.median(self.pitch_samples))
        self.offset_yaw = float(np.median(self.yaw_samples))
        self.offset_roll = float(np.median(self.roll_samples))
        
        # Adaptive Thresholds bounded by safe physiologically verified bounds
        dyn_ear = mean_ear * self.ear_factor
        self.calibrated_ear_threshold = float(np.clip(dyn_ear, 0.18, 0.34))
        
        dyn_mar = max(0.45, mean_mar * self.mar_factor)
        self.calibrated_mar_threshold = float(np.clip(dyn_mar, 0.45, 0.75))
        
        self.is_calibrated = True

    def get_relative_head_pose(self, pitch: float, yaw: float, roll: float):
        """Returns head pose relative to calibrated neutral posture."""
        return (
            pitch - self.offset_pitch,
            yaw - self.offset_yaw,
            roll - self.offset_roll
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_calibrated": self.is_calibrated,
            "is_calibrating": self.is_calibrating,
            "progress": self.get_progress(),
            "baseline_ear": round(self.baseline_ear, 3),
            "baseline_mar": round(self.baseline_mar, 3),
            "offset_pitch": round(self.offset_pitch, 2),
            "offset_yaw": round(self.offset_yaw, 2),
            "offset_roll": round(self.offset_roll, 2),
            "calibrated_ear_threshold": round(self.calibrated_ear_threshold, 3),
            "calibrated_mar_threshold": round(self.calibrated_mar_threshold, 3),
        }
