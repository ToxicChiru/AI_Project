"""
Temporal Analysis Engine
Evaluates eye closure duration (Microsleep vs Blink), yawn duration/frequency,
head pose distraction duration, and composite driver fatigue index.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class DriverState:
    status: str = "NORMAL"          # NORMAL, YAWNING, DISTRACTED, DROWSY, NO_FACE
    alert_level: str = "SAFE"       # SAFE, CAUTION, WARNING, CRITICAL
    alert_message: str = "Driver Attentive"
    
    # Biometric Metrics
    ear: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    
    # Temporal Durations (seconds)
    eye_closed_sec: float = 0.0
    mouth_open_sec: float = 0.0
    distracted_sec: float = 0.0
    
    # Cumulative Counts & Statistics
    total_blinks: int = 0
    blink_rate_bpm: float = 0.0
    total_yawns: int = 0
    total_drowsy_incidents: int = 0
    total_distraction_incidents: int = 0
    
    # Composite Fatigue Index (0: fully alert, 100: severe fatigue)
    fatigue_score: float = 0.0
    attention_score: float = 100.0   # 100 - fatigue_score
    
    # Deep Neural Classifier Outputs
    neural_pred: str = "NORMAL"
    neural_confidence: float = 1.0
    neural_probabilities: Dict[str, float] = field(default_factory=dict)
    
    fps: float = 0.0


class TemporalAnalyzer:
    def __init__(self,
                 drowsy_duration_sec: float = 1.5,
                 yawn_duration_sec: float = 1.2,
                 distraction_duration_sec: float = 2.0,
                 yaw_thresh_deg: float = 28.0,
                 pitch_down_thresh_deg: float = 20.0,
                 pitch_up_thresh_deg: float = 25.0):
        
        self.drowsy_duration_sec = drowsy_duration_sec
        self.yawn_duration_sec = yawn_duration_sec
        self.distraction_duration_sec = distraction_duration_sec
        self.yaw_thresh_deg = yaw_thresh_deg
        self.pitch_down_thresh_deg = pitch_down_thresh_deg
        self.pitch_up_thresh_deg = pitch_up_thresh_deg
        
        # State Timers
        self.eye_closed_start: Optional[float] = None
        self.mouth_open_start: Optional[float] = None
        self.distraction_start: Optional[float] = None
        self.last_frame_time: Optional[float] = None
        self.fps_deque = deque(maxlen=30)
        
        # Blink tracking
        self.blink_timestamps = deque(maxlen=100)
        self.total_blinks = 0
        self.eye_was_closed = False
        
        # Yawn tracking
        self.yawn_timestamps = deque(maxlen=30)
        self.total_yawns = 0
        self.mouth_was_open = False
        
        # Incident counters
        self.total_drowsy_incidents = 0
        self.total_distraction_incidents = 0
        self.in_drowsy_incident = False
        self.in_distraction_incident = False
        
        # Recent event log callback
        self.event_callback = None
        
    def set_event_callback(self, cb):
        self.event_callback = cb
        
    def log_event(self, event_type: str, severity: str, message: str, metrics: dict):
        if self.event_callback:
            self.event_callback({
                "timestamp": time.time(),
                "time_str": time.strftime("%H:%M:%S"),
                "event": event_type,
                "severity": severity,
                "message": message,
                "metrics": metrics
            })

    def update(self,
               ear: float,
               mar: float,
               pitch: float,
               yaw: float,
               roll: float,
               ear_threshold: float,
               mar_threshold: float,
               face_detected: bool = True,
               neural_pred: str = "NORMAL",
               neural_confidence: float = 1.0,
               neural_probabilities: Optional[Dict[str, float]] = None) -> DriverState:
        
        current_time = time.time()
        
        # Compute instantaneous FPS
        if self.last_frame_time is not None:
            dt = current_time - self.last_frame_time
            if dt > 0.001:
                self.fps_deque.append(1.0 / dt)
        self.last_frame_time = current_time
        fps = float(sum(self.fps_deque) / max(len(self.fps_deque), 1))

        if not face_detected:
            # Face not found in camera frame
            self.eye_closed_start = None
            self.mouth_open_start = None
            return DriverState(
                status="NO_FACE",
                alert_level="WARNING",
                alert_message="Driver Face Not Detected!",
                ear=0.0, mar=0.0, pitch=0.0, yaw=0.0, roll=0.0,
                fps=round(fps, 1)
            )

        # -------------------------------------------------------------
        # 1. Temporal Eye Closure & Blink Analysis
        # -------------------------------------------------------------
        eye_is_closed = (ear < ear_threshold)
        eye_closed_sec = 0.0
        
        if eye_is_closed:
            if self.eye_closed_start is None:
                self.eye_closed_start = current_time
            eye_closed_sec = current_time - self.eye_closed_start
            self.eye_was_closed = True
        else:
            if self.eye_was_closed and self.eye_closed_start is not None:
                closure_duration = current_time - self.eye_closed_start
                # Natural physiological blink duration typically 0.08s - 0.45s
                if 0.08 <= closure_duration <= 0.55:
                    self.total_blinks += 1
                    self.blink_timestamps.append(current_time)
            self.eye_closed_start = None
            self.eye_was_closed = False
            self.in_drowsy_incident = False

        # Calculate Blinks-Per-Minute (rolling last 60 seconds)
        one_min_ago = current_time - 60.0
        while self.blink_timestamps and self.blink_timestamps[0] < one_min_ago:
            self.blink_timestamps.popleft()
        blink_rate_bpm = float(len(self.blink_timestamps))

        # Check for prolonged eye closure (Microsleep / Drowsiness)
        is_drowsy = (eye_closed_sec >= self.drowsy_duration_sec)
        if is_drowsy and not self.in_drowsy_incident:
            self.in_drowsy_incident = True
            self.total_drowsy_incidents += 1
            self.log_event(
                "DROWSINESS", "CRITICAL",
                f"Eyes closed for {eye_closed_sec:.1f}s (EAR: {ear:.2f})",
                {"ear": ear, "mar": mar, "duration": eye_closed_sec}
            )

        # -------------------------------------------------------------
        # 2. Temporal Mouth & Yawn Analysis
        # -------------------------------------------------------------
        mouth_is_open = (mar > mar_threshold)
        mouth_open_sec = 0.0
        
        if mouth_is_open:
            if self.mouth_open_start is None:
                self.mouth_open_start = current_time
            mouth_open_sec = current_time - self.mouth_open_start
            self.mouth_was_open = True
        else:
            if self.mouth_was_open and self.mouth_open_start is not None:
                open_duration = current_time - self.mouth_open_start
                if open_duration >= self.yawn_duration_sec:
                    self.total_yawns += 1
                    self.yawn_timestamps.append(current_time)
                    self.log_event(
                        "YAWN", "CAUTION",
                        f"Yawn detected: {open_duration:.1f}s (MAR: {mar:.2f})",
                        {"ear": ear, "mar": mar, "duration": open_duration}
                    )
            self.mouth_open_start = None
            self.mouth_was_open = False

        is_currently_yawning = (mouth_open_sec >= self.yawn_duration_sec)

        # -------------------------------------------------------------
        # 3. Head Pose & Distraction Analysis
        # -------------------------------------------------------------
        head_is_turned = (
            abs(yaw) > self.yaw_thresh_deg or
            pitch < -self.pitch_down_thresh_deg or  # Looking down at phone
            pitch > self.pitch_up_thresh_deg
        )
        distracted_sec = 0.0
        
        if head_is_turned:
            if self.distraction_start is None:
                self.distraction_start = current_time
            distracted_sec = current_time - self.distraction_start
        else:
            self.distraction_start = None
            self.in_distraction_incident = False

        is_distracted = (distracted_sec >= self.distraction_duration_sec)
        if is_distracted and not self.in_distraction_incident:
            self.in_distraction_incident = True
            self.total_distraction_incidents += 1
            reason = "Looking Away" if abs(yaw) > self.yaw_thresh_deg else "Looking Down / Mobile Phone"
            self.log_event(
                "DISTRACTION", "WARNING",
                f"{reason} for {distracted_sec:.1f}s (Yaw: {yaw:.1f}°, Pitch: {pitch:.1f}°)",
                {"yaw": yaw, "pitch": pitch, "duration": distracted_sec}
            )

        # -------------------------------------------------------------
        # 4. Composite Fatigue & Attention Score Computation (0-100)
        # -------------------------------------------------------------
        # Yawns in the last 3 minutes
        three_min_ago = current_time - 180.0
        recent_yawns = sum(1 for t in self.yawn_timestamps if t >= three_min_ago)
        
        # Fatigue penalties
        fatigue_penalty = 0.0
        # Eye closure penalty
        if eye_closed_sec > 0:
            fatigue_penalty += min(60.0, (eye_closed_sec / self.drowsy_duration_sec) * 50.0)
        # Yawning penalty
        fatigue_penalty += min(35.0, recent_yawns * 15.0)
        if is_currently_yawning:
            fatigue_penalty += 20.0
        # Distraction penalty
        if distracted_sec > 0:
            fatigue_penalty += min(40.0, (distracted_sec / self.distraction_duration_sec) * 30.0)
            
        fatigue_score = min(100.0, max(0.0, fatigue_penalty))
        attention_score = max(0.0, 100.0 - fatigue_score)

        # -------------------------------------------------------------
        # 5. Determine Current Operational Status & Alert Level
        # -------------------------------------------------------------
        # Neural Ensemble Fusion: Boost detection if deep model predicts severe state with high confidence
        if neural_pred == "DROWSY" and neural_confidence > 0.82 and not is_drowsy and eye_closed_sec > 0.6:
            is_drowsy = True
            fatigue_penalty += 30.0

        if is_drowsy:
            status = "DROWSY"
            alert_level = "CRITICAL"
            alert_message = "CRITICAL: WAKE UP! MICROSLEEP DETECTED!"
        elif is_distracted or (neural_pred == "DISTRACTED" and neural_confidence > 0.85 and distracted_sec > 0.8):
            status = "DISTRACTED"
            alert_level = "WARNING"
            alert_message = "WARNING: KEEP EYES ON ROAD!"
        elif is_currently_yawning or (neural_pred == "YAWNING" and neural_confidence > 0.85 and mouth_open_sec > 0.5):
            status = "YAWNING"
            alert_level = "CAUTION"
            alert_message = "CAUTION: Yawning Detected (Fatigue Sign)"
        elif recent_yawns >= 3 or fatigue_score >= 50.0 or (neural_pred == "FATIGUED" and neural_confidence > 0.75):
            status = "FATIGUED"
            alert_level = "CAUTION"
            alert_message = "CAUTION: Driver Fatigue Level Elevated"
        else:
            status = "NORMAL"
            alert_level = "SAFE"
            alert_message = "Driver Attentive"

        return DriverState(
            status=status,
            alert_level=alert_level,
            alert_message=alert_message,
            ear=round(ear, 3),
            mar=round(mar, 3),
            pitch=round(pitch, 1),
            yaw=round(yaw, 1),
            roll=round(roll, 1),
            eye_closed_sec=round(eye_closed_sec, 2),
            mouth_open_sec=round(mouth_open_sec, 2),
            distracted_sec=round(distracted_sec, 2),
            total_blinks=self.total_blinks,
            blink_rate_bpm=round(blink_rate_bpm, 1),
            total_yawns=self.total_yawns,
            total_drowsy_incidents=self.total_drowsy_incidents,
            total_distraction_incidents=self.total_distraction_incidents,
            fatigue_score=round(fatigue_score, 1),
            attention_score=round(attention_score, 1),
            neural_pred=neural_pred,
            neural_confidence=round(neural_confidence, 3),
            neural_probabilities=neural_probabilities or {},
            fps=round(fps, 1)
        )
