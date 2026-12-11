"""
Automotive OEM Driver Monitoring System (DMS) HUD Visualizer
Renders high-definition telematics overlays, 3D head pose projection vectors,
subtle biometric landmarks, and multi-tier state alert indicators.
"""

import cv2
import numpy as np
import math
from typing import Optional, Tuple
from src.detector import DetectionResult
from src.temporal_analyzer import DriverState

class HUDVisualizer:
    # Modern Luxury Automotive Color Palette (BGR for OpenCV)
    COLOR_TEAL = (230, 220, 0)       # Electric Cyan / Teal
    COLOR_AMBER = (0, 180, 255)      # Warning Amber
    COLOR_RED = (55, 55, 255)        # Alert Crimson Red
    COLOR_GREEN = (90, 235, 70)      # Attentive Emerald Green
    COLOR_DARK = (15, 18, 24)        # Deep Charcoal
    COLOR_WHITE = (245, 248, 250)
    COLOR_MUTED = (120, 130, 145)
    COLOR_SURFACE = (25, 30, 40)

    def __init__(self, show_mesh: bool = True, show_pose_axis: bool = True):
        self.show_mesh = show_mesh
        self.show_pose_axis = show_pose_axis
        self.flash_state = False
        self.frame_counter = 0

    def draw_corner_bracket(self, img: np.ndarray, bbox: Tuple[int, int, int, int], color: Tuple[int, int, int], corner_len: int = 18, thickness: int = 2):
        """Draws minimalist precision targeting brackets around the driver's face."""
        x, y, w, h = bbox
        # Top-Left
        cv2.line(img, (x, y), (x + corner_len, y), color, thickness)
        cv2.line(img, (x, y), (x, y + corner_len), color, thickness)
        # Top-Right
        cv2.line(img, (x + w, y), (x + w - corner_len, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + corner_len), color, thickness)
        # Bottom-Left
        cv2.line(img, (x, y + h), (x + corner_len, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - corner_len), color, thickness)
        # Bottom-Right
        cv2.line(img, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)

    def draw_telemetry_bar(self, img: np.ndarray, x: int, y: int, w: int, h: int, val: float, max_val: float, thresh: float, label: str):
        """Draws a calibrated metric gauge bar with threshold marker."""
        # Gauge background
        cv2.rectangle(img, (x, y), (x + w, y + h), (35, 40, 52), -1)
        
        # Fill proportion
        norm_val = min(1.0, max(0.0, val / max(max_val, 1e-4)))
        fill_w = int(w * norm_val)
        
        is_ear = "EAR" in label
        is_alert = (val < thresh) if is_ear else (val > thresh)
        fill_color = self.COLOR_RED if is_alert else self.COLOR_TEAL
        
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), fill_color, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (75, 85, 105), 1)
        
        # Threshold marker line
        norm_thresh = min(1.0, max(0.0, thresh / max(max_val, 1e-4)))
        tx = x + int(w * norm_thresh)
        cv2.line(img, (tx, y - 2), (tx, y + h + 2), self.COLOR_AMBER, 2)
        
        # Label text
        text = f"{label}: {val:.2f} [Ref: {thresh:.2f}]"
        cv2.putText(img, text, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, self.COLOR_WHITE, 1, cv2.LINE_AA)

    def render_hud(self,
                   frame: np.ndarray,
                   det: DetectionResult,
                   state: DriverState,
                   ear_thresh: float,
                   mar_thresh: float,
                   is_calibrating: bool = False,
                   calib_progress: float = 0.0,
                   low_light_active: bool = False) -> np.ndarray:
        
        out = frame.copy()
        h, w = out.shape[:2]
        self.frame_counter += 1
        if self.frame_counter % 8 == 0:
            self.flash_state = not self.flash_state

        # Theme color derived from operational safety level
        if is_calibrating:
            theme_color = self.COLOR_AMBER
        elif state.alert_level == "CRITICAL":
            theme_color = self.COLOR_RED if self.flash_state else (0, 0, 180)
        elif state.alert_level == "WARNING":
            theme_color = self.COLOR_AMBER
        elif state.alert_level == "CAUTION":
            theme_color = (0, 210, 255)
        else:
            theme_color = self.COLOR_GREEN

        # -------------------------------------------------------------
        # 1. Driver Face Tracking & Gaze Vector
        # -------------------------------------------------------------
        if det.face_detected and det.bbox is not None:
            # Precision corner brackets
            self.draw_corner_bracket(out, det.bbox, theme_color, corner_len=16, thickness=2)
            
            # Subtle eye contours
            if self.show_mesh and det.left_eye_pts is not None and det.right_eye_pts is not None:
                cv2.polylines(out, [det.left_eye_pts], isClosed=True, color=self.COLOR_TEAL, thickness=1, lineType=cv2.LINE_AA)
                cv2.polylines(out, [det.right_eye_pts], isClosed=True, color=self.COLOR_TEAL, thickness=1, lineType=cv2.LINE_AA)
                
                # Iris tracking dots
                if det.iris_left_px is not None:
                    cv2.circle(out, det.iris_left_px, 3, self.COLOR_GREEN, -1)
                if det.iris_right_px is not None:
                    cv2.circle(out, det.iris_right_px, 3, self.COLOR_GREEN, -1)

            # 3D Head Pose Gaze Ray
            if self.show_pose_axis and det.nose_2d is not None and det.nose_proj_3d is not None:
                cv2.arrowedLine(
                    out, det.nose_2d, det.nose_proj_3d,
                    color=self.COLOR_TEAL, thickness=2, tipLength=0.22, line_type=cv2.LINE_AA
                )
                cv2.circle(out, det.nose_2d, 3, self.COLOR_AMBER, -1)

        # -------------------------------------------------------------
        # 2. Sleek Semi-Transparent HUD Banners (Top & Bottom)
        # -------------------------------------------------------------
        header_h = 44
        footer_h = 58
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_h), self.COLOR_DARK, -1)
        cv2.rectangle(overlay, (0, h - footer_h), (w, h), self.COLOR_DARK, -1)
        cv2.addWeighted(overlay, 0.70, out, 0.30, 0, out)

        # -------------------------------------------------------------
        # 3. Top Header Status & Active Mode
        # -------------------------------------------------------------
        if is_calibrating:
            cal_pct = int(calib_progress * 100)
            status_text = f"BIOMETRIC CALIBRATION: {cal_pct}% (KEEP HEAD NEUTRAL)"
            head_color = self.COLOR_AMBER
        elif state.alert_level == "CRITICAL":
            status_text = f"CRITICAL: {state.alert_message}"
            head_color = self.COLOR_RED
        elif state.alert_level == "WARNING":
            status_text = f"WARNING: {state.alert_message}"
            head_color = self.COLOR_AMBER
        elif state.alert_level == "CAUTION":
            status_text = f"ADVISORY: {state.alert_message}"
            head_color = (0, 210, 255)
        else:
            status_text = "MONITORING ACTIVE: DRIVER FOCUSED"
            head_color = self.COLOR_GREEN

        cv2.putText(out, status_text, (16, 28), cv2.FONT_HERSHEY_DUPLEX, 0.58, head_color, 1, cv2.LINE_AA)
        
        # Right pill: Mode & FPS
        mode_str = "NIGHT-CLAHE" if low_light_active else "STANDARD"
        info_str = f"[{mode_str}] {state.fps:.1f} FPS"
        cv2.putText(out, info_str, (w - 180, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, self.COLOR_WHITE, 1, cv2.LINE_AA)

        # -------------------------------------------------------------
        # 4. Bottom Telemetry Strip
        # -------------------------------------------------------------
        bar_w = 130
        bar_h = 8
        self.draw_telemetry_bar(out, 15, h - footer_h + 18, bar_w, bar_h, state.ear, 0.45, ear_thresh, "OCULAR (EAR)")
        self.draw_telemetry_bar(out, 160, h - footer_h + 18, bar_w, bar_h, state.mar, 0.90, mar_thresh, "RESPIRATION (MAR)")
        
        # Orientation text
        pose_str = f"POSE: Y:{state.yaw:+.0f} | P:{state.pitch:+.0f}"
        cv2.putText(out, pose_str, (305, h - footer_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.40, self.COLOR_WHITE, 1, cv2.LINE_AA)
        
        # Incident Counters
        counts_str = f"Blinks: {state.total_blinks} ({state.blink_rate_bpm:.0f}/m) | Yawns: {state.total_yawns} | Drowsy: {state.total_drowsy_incidents}"
        cv2.putText(out, counts_str, (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, self.COLOR_MUTED, 1, cv2.LINE_AA)

        # Attention index badge
        score_color = self.COLOR_GREEN if state.attention_score >= 70 else (self.COLOR_AMBER if state.attention_score >= 45 else self.COLOR_RED)
        score_str = f"ATTENTION: {state.attention_score:.0f}%"
        cv2.putText(out, score_str, (w - 165, h - 10), cv2.FONT_HERSHEY_DUPLEX, 0.48, score_color, 1, cv2.LINE_AA)

        # Emergency flashing frame on critical alert
        if state.alert_level == "CRITICAL" and self.flash_state:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), self.COLOR_RED, 6)

        return out
