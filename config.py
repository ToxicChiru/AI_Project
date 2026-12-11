"""
Global Configuration for Real-Time Driver Drowsiness and Distraction Detection System
"""

import os
from dataclasses import dataclass, field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
AUDIO_DIR = os.path.join(BASE_DIR, "web", "static", "audio")

@dataclass
class AppConfig:
    # Camera / Input settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    
    # Detection Thresholds (Default baseline, dynamically updated by calibrator)
    ear_threshold: float = 0.25         # Eye Aspect Ratio threshold (below = closed)
    mar_threshold: float = 0.48         # Mouth Aspect Ratio threshold (above = yawning)
    
    # Temporal Durations (in seconds)
    drowsy_duration_sec: float = 1.5    # Prolonged eye closure duration triggering alert
    yawn_duration_sec: float = 0.8      # Prolonged mouth opening duration counting as yawn
    distraction_duration_sec: float = 1.8  # Head turned away duration triggering alert
    
    # Head Pose Distraction Angles (in degrees)
    yaw_distraction_deg: float = 16.0   # Turning left/right off-road
    pitch_distraction_down: float = 15.0 # Looking down at phone/lap
    pitch_distraction_up: float = 20.0   # Looking up
    
    # Dynamic Calibration Settings
    calibration_duration_sec: float = 5.0
    auto_calibrate_on_startup: bool = False
    ear_adaptive_factor: float = 0.72   # threshold = mean_open_ear * 0.72
    mar_adaptive_factor: float = 1.60   # threshold = mean_closed_mar * 1.60
    
    # Low-Light Enhancement Settings
    enable_clahe: bool = False
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    gamma_correction: float = 1.3
    
    # Alert Settings
    audio_alerts_enabled: bool = True
    alert_cooldown_sec: float = 1.0
    
    # Visual HUD Theme Colors (BGR for OpenCV)
    COLOR_BG: tuple = (15, 18, 24)
    COLOR_CYAN: tuple = (255, 240, 0)      # #00F0FF in BGR
    COLOR_AMBER: tuple = (0, 170, 255)     # #FFAA00 in BGR
    COLOR_RED: tuple = (50, 50, 255)       # #FF3232 in BGR
    COLOR_GREEN: tuple = (80, 230, 80)     # #50E650 in BGR
    COLOR_TEXT: tuple = (240, 240, 240)
    
    def to_dict(self):
        return {
            "ear_threshold": self.ear_threshold,
            "mar_threshold": self.mar_threshold,
            "drowsy_duration_sec": self.drowsy_duration_sec,
            "yawn_duration_sec": self.yawn_duration_sec,
            "distraction_duration_sec": self.distraction_duration_sec,
            "yaw_distraction_deg": self.yaw_distraction_deg,
            "pitch_distraction_down": self.pitch_distraction_down,
            "pitch_distraction_up": self.pitch_distraction_up,
            "calibration_duration_sec": self.calibration_duration_sec,
            "enable_clahe": self.enable_clahe,
            "audio_alerts_enabled": self.audio_alerts_enabled
        }
    
    def update_from_dict(self, d: dict):
        for k, v in d.items():
            if hasattr(self, k):
                val_type = type(getattr(self, k))
                try:
                    setattr(self, k, val_type(v))
                except (ValueError, TypeError):
                    pass

config = AppConfig()
