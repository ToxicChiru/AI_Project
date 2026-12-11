"""
Central Processing Pipeline Controller
Coordinates detection, calibration, low-light enhancement, temporal analysis,
alerts, and HUD visualization in a unified thread-safe pipeline.
"""

import time
import threading
import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional

from config import config, MODEL_PATH
from src.detector import DriverFaceDetector, DetectionResult
from src.temporal_analyzer import TemporalAnalyzer, DriverState
from src.adaptive_calibrator import AdaptiveCalibrator
from src.low_light_enhancer import LowLightEnhancer
from src.alert_manager import AlertManager
from src.telemetry_logger import TelemetryLogger
from src.visualizer import HUDVisualizer
from src.video_stream import VideoStream
from src.neural_classifier import DeepNeuralFatigueClassifier

class DriverSafetyPipeline:
    def __init__(self, source_type: str = "webcam", camera_index: int = 0):
        self.config = config
        self.lock = threading.Lock()
        
        # Initialize modules
        self.detector = DriverFaceDetector(MODEL_PATH)
        self.temporal_analyzer = TemporalAnalyzer(
            drowsy_duration_sec=self.config.drowsy_duration_sec,
            yawn_duration_sec=self.config.yawn_duration_sec,
            distraction_duration_sec=self.config.distraction_duration_sec,
            yaw_thresh_deg=self.config.yaw_distraction_deg,
            pitch_down_thresh_deg=self.config.pitch_distraction_down,
            pitch_up_thresh_deg=self.config.pitch_distraction_up
        )
        self.calibrator = AdaptiveCalibrator(
            calibration_duration_sec=self.config.calibration_duration_sec,
            ear_factor=self.config.ear_adaptive_factor,
            mar_factor=self.config.mar_adaptive_factor
        )
        self.low_light_enhancer = LowLightEnhancer(
            clip_limit=self.config.clahe_clip_limit,
            grid_size=self.config.clahe_grid_size,
            gamma=self.config.gamma_correction
        )
        self.alert_manager = AlertManager(
            audio_enabled=self.config.audio_alerts_enabled,
            cooldown_sec=self.config.alert_cooldown_sec
        )
        self.telemetry_logger = TelemetryLogger()
        self.visualizer = HUDVisualizer(show_mesh=True, show_pose_axis=True)
        self.neural_classifier = DeepNeuralFatigueClassifier()
        
        # Connect event logger
        self.temporal_analyzer.set_event_callback(self.telemetry_logger.log_event)
        
        # Initialize Video Stream
        self.stream = VideoStream(source_type=source_type, camera_index=camera_index)
        
        # Latest cached results for web API / HUD
        self.latest_state = DriverState()
        self.latest_detection = DetectionResult()
        self.latest_processed_frame: Optional[np.ndarray] = None
        self.low_light_active = False

    def start_calibration(self):
        """Initiates dynamic baseline calibration."""
        with self.lock:
            self.calibrator.start()

    def update_settings(self, settings_dict: dict):
        """Updates runtime configuration settings dynamically."""
        with self.lock:
            self.config.update_from_dict(settings_dict)
            self.temporal_analyzer.drowsy_duration_sec = self.config.drowsy_duration_sec
            self.temporal_analyzer.yawn_duration_sec = self.config.yawn_duration_sec
            self.temporal_analyzer.distraction_duration_sec = self.config.distraction_duration_sec
            self.temporal_analyzer.yaw_thresh_deg = self.config.yaw_distraction_deg
            self.temporal_analyzer.pitch_down_thresh_deg = self.config.pitch_distraction_down
            self.temporal_analyzer.pitch_up_thresh_deg = self.config.pitch_distraction_up
            self.alert_manager.set_enabled(self.config.audio_alerts_enabled)
            self.low_light_enhancer.set_gamma(self.config.gamma_correction)

    def switch_source(self, source_type: str, camera_index: int = 0, video_path: Optional[str] = None):
        """Dynamically switches between webcam, simulation, or file."""
        self.stream.switch_source(source_type, camera_index, video_path)

    def process_next_frame(self) -> Tuple[bool, Optional[np.ndarray], DriverState]:
        """
        Executes one full cycle of the pipeline.
        Returns: (success, annotated_frame, driver_state)
        """
        ret, frame = self.stream.read()
        if not ret or frame is None:
            return False, None, self.latest_state

        with self.lock:
            # 1. Low-light enhancement (if enabled or auto-detected)
            is_dark = self.low_light_enhancer.is_low_light(frame)
            enhance_needed = self.config.enable_clahe or is_dark
            self.low_light_active = enhance_needed
            
            processed_input = self.low_light_enhancer.enhance(frame, force=enhance_needed)

            # 2. Facial Landmark & Biometrics Detection
            det = self.detector.process_frame(processed_input)
            self.latest_detection = det

            # 3. Dynamic Calibration update (if currently calibrating)
            is_calibrating = self.calibrator.is_calibrating
            if is_calibrating and det.face_detected:
                completed = self.calibrator.add_sample(
                    det.ear_avg, det.mar, det.pitch, det.yaw, det.roll
                )
                if completed:
                    # Update config with personalized adaptive thresholds
                    self.config.ear_threshold = self.calibrator.calibrated_ear_threshold
                    self.config.mar_threshold = self.calibrator.calibrated_mar_threshold

            # 4. Normalize Head Pose relative to calibrated neutral posture
            rel_pitch, rel_yaw, rel_roll = self.calibrator.get_relative_head_pose(
                det.pitch, det.yaw, det.roll
            )

            # 5. Active Thresholds (use calibrated thresholds if available)
            ear_thresh = self.config.ear_threshold
            mar_thresh = self.config.mar_threshold

            # 6. Deep Neural Network Fatigue Inference
            delta_ear = det.ear_avg - self.calibrator.baseline_ear
            delta_mar = det.mar - self.calibrator.baseline_mar
            blink_l = det.blendshapes.get("eyeBlinkLeft", 0.0)
            blink_r = det.blendshapes.get("eyeBlinkRight", 0.0)
            jaw_open = det.blendshapes.get("jawOpen", 0.0)
            
            cur_closed_sec = self.temporal_analyzer.eye_closed_sec if hasattr(self.temporal_analyzer, 'eye_closed_sec') else 0.0
            cur_mouth_sec = self.temporal_analyzer.mouth_open_sec if hasattr(self.temporal_analyzer, 'mouth_open_sec') else 0.0
            cur_distract_sec = self.temporal_analyzer.distracted_sec if hasattr(self.temporal_analyzer, 'distracted_sec') else 0.0
            
            neural_pred, neural_conf, neural_probs = self.neural_classifier.predict(
                ear_l=det.ear_left,
                ear_r=det.ear_right,
                ear_avg=det.ear_avg,
                delta_ear=delta_ear,
                mar=det.mar,
                delta_mar=delta_mar,
                pitch=rel_pitch,
                yaw=rel_yaw,
                roll=rel_roll,
                eye_closed_sec=cur_closed_sec,
                mouth_open_sec=cur_mouth_sec,
                distracted_sec=cur_distract_sec,
                blendshape_blink_l=blink_l,
                blendshape_blink_r=blink_r,
                blendshape_jaw_open=jaw_open,
                blink_bpm=self.temporal_analyzer.blink_rate_bpm if hasattr(self.temporal_analyzer, 'blink_rate_bpm') else 16.0
            )

            # 7. Temporal Analysis & Neural Ensemble Fusion
            state = self.temporal_analyzer.update(
                ear=det.ear_avg,
                mar=det.mar,
                pitch=rel_pitch,
                yaw=rel_yaw,
                roll=rel_roll,
                ear_threshold=ear_thresh,
                mar_threshold=mar_thresh,
                face_detected=det.face_detected,
                neural_pred=neural_pred,
                neural_confidence=neural_conf,
                neural_probabilities=neural_probs
            )
            self.latest_state = state

            # 7. Multi-stage Acoustic Alert Trigger
            if state.alert_level in ("CRITICAL", "WARNING", "CAUTION"):
                self.alert_manager.trigger(state.alert_level)

            # 8. HUD Visualization Overlay
            annotated_frame = self.visualizer.render_hud(
                frame=processed_input,
                det=det,
                state=state,
                ear_thresh=ear_thresh,
                mar_thresh=mar_thresh,
                is_calibrating=is_calibrating,
                calib_progress=self.calibrator.get_progress(),
                low_light_active=self.low_light_active
            )
            self.latest_processed_frame = annotated_frame

        return True, annotated_frame, state

    def get_telemetry_payload(self) -> Dict[str, Any]:
        """Provides full real-time telemetry dictionary for web dashboard / APIs."""
        with self.lock:
            state = self.latest_state
            calib = self.calibrator.to_dict()
            stats = self.telemetry_logger.get_session_stats(state)
            events = self.telemetry_logger.get_recent_events(limit=15)
            
            return {
                "timestamp": time.time(),
                "time_str": time.strftime("%H:%M:%S"),
                "status": state.status,
                "alert_level": state.alert_level,
                "alert_message": state.alert_message,
                "ear": state.ear,
                "ear_threshold": round(self.config.ear_threshold, 3),
                "mar": state.mar,
                "mar_threshold": round(self.config.mar_threshold, 3),
                "pitch": state.pitch,
                "yaw": state.yaw,
                "roll": state.roll,
                "fatigue_score": state.fatigue_score,
                "attention_score": state.attention_score,
                "eye_closed_sec": state.eye_closed_sec,
                "mouth_open_sec": state.mouth_open_sec,
                "distracted_sec": state.distracted_sec,
                "total_blinks": state.total_blinks,
                "blink_rate_bpm": state.blink_rate_bpm,
                "total_yawns": state.total_yawns,
                "total_drowsy_incidents": state.total_drowsy_incidents,
                "total_distraction_incidents": state.total_distraction_incidents,
                "fps": state.fps,
                "neural_pred": state.neural_pred,
                "neural_confidence": state.neural_confidence,
                "neural_probabilities": state.neural_probabilities,
                "low_light_active": self.low_light_active,
                "source_type": self.stream.source_type,
                "calibration": calib,
                "session_stats": stats,
                "recent_events": events,
                "settings": self.config.to_dict()
            }

    def close(self):
        self.stream.release()
        self.detector.close()
