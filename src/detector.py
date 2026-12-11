"""
Facial Landmark and Biometric Feature Detector
Computes:
- Eye Aspect Ratio (EAR) for left, right, and combined eyes
- Mouth Aspect Ratio (MAR) for yawn detection
- 3D Head Pose (Pitch, Yaw, Roll) via solvePnP for distraction tracking
- 3D Pose Projection vectors for HUD visualizer
- MediaPipe Blendshape coefficients (eyeBlinkLeft, eyeBlinkRight, jawOpen)
"""

import os
import math
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any

@dataclass
class DetectionResult:
    face_detected: bool = False
    ear_left: float = 0.0
    ear_right: float = 0.0
    ear_avg: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0      # Up (+), Down (-) in degrees
    yaw: float = 0.0        # Left (+), Right (-) in degrees
    roll: float = 0.0       # Tilt in degrees
    nose_2d: Optional[Tuple[int, int]] = None
    nose_proj_3d: Optional[Tuple[int, int]] = None
    landmarks_px: Optional[np.ndarray] = None  # (478, 2) pixel coords
    left_eye_pts: Optional[np.ndarray] = None
    right_eye_pts: Optional[np.ndarray] = None
    mouth_pts: Optional[np.ndarray] = None
    iris_left_px: Optional[Tuple[int, int]] = None
    iris_right_px: Optional[Tuple[int, int]] = None
    blendshapes: Dict[str, float] = field(default_factory=dict)
    bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h


class DriverFaceDetector:
    # 6-point landmark indices for EAR calculation (Soukupova & Cech formulation)
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]   # P1, P2, P3, P4, P5, P6
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380] # P1, P2, P3, P4, P5, P6
    
    # Landmark indices for MAR calculation (inner and outer lips)
    # P1: 61 (left corner), P4: 291 (right corner)
    # Vertical pairs: (81, 178), (13, 14), (311, 402)
    MOUTH_INDICES = [61, 291, 13, 14, 81, 178, 311, 402]
    
    # 3D Canonical Face Model Points for solvePnP
    # X: Right (+), Left (-)
    # Y: Down (+), Up (-)
    # Z: Forward (+ out of face), Backward (-)
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),             # Nose tip (Landmark 1)
        (0.0, 330.0, -65.0),         # Chin (Landmark 152) - Y down
        (-225.0, -170.0, -135.0),    # Left eye outer corner (Landmark 33) - Y up
        (225.0, -170.0, -135.0),     # Right eye outer corner (Landmark 263) - Y up
        (-150.0, 150.0, -125.0),     # Left mouth corner (Landmark 61) - Y down
        (150.0, 150.0, -125.0)       # Right mouth corner (Landmark 291) - Y down
    ], dtype=np.float64)
    
    HEAD_POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
    
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MediaPipe face landmarker model not found at {model_path}")
            
        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            running_mode=vision.RunningMode.IMAGE
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        # Temporal smoothing state (Exponential Moving Average filters)
        self.smooth_ear: Optional[float] = None
        self.smooth_mar: Optional[float] = None
        self.smooth_pitch: Optional[float] = None
        self.smooth_yaw: Optional[float] = None
        self.smooth_roll: Optional[float] = None

    @staticmethod
    def _euclidean_distance(pt1, pt2) -> float:
        return float(np.linalg.norm(np.array(pt1) - np.array(pt2)))

    def calculate_ear(self, eye_pts: np.ndarray) -> float:
        """
        Calculates Eye Aspect Ratio (EAR):
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        """
        p1, p2, p3, p4, p5, p6 = eye_pts
        v1 = self._euclidean_distance(p2, p6)
        v2 = self._euclidean_distance(p3, p5)
        h = self._euclidean_distance(p1, p4)
        if h < 1e-6:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    def calculate_mar(self, landmarks_px: np.ndarray) -> float:
        """
        Calculates Mouth Aspect Ratio (MAR):
        Vertical inner lip distances normalized by horizontal mouth corner width.
        MAR = (||p13 - p14|| + ||p81 - p178|| + ||p311 - p402||) / (2 * ||p61 - p291||)
        """
        p61 = landmarks_px[61]
        p291 = landmarks_px[291]
        p13 = landmarks_px[13]
        p14 = landmarks_px[14]
        p81 = landmarks_px[81]
        p178 = landmarks_px[178]
        p311 = landmarks_px[311]
        p402 = landmarks_px[402]
        
        v1 = self._euclidean_distance(p13, p14)
        v2 = self._euclidean_distance(p81, p178)
        v3 = self._euclidean_distance(p311, p402)
        h = self._euclidean_distance(p61, p291)
        
        if h < 1e-6:
            return 0.0
        return (v1 + v2 + v3) / (2.0 * h)

    def estimate_head_pose(self, landmarks_px: np.ndarray, img_w: int, img_h: int):
        """
        Estimates Pitch, Yaw, Roll using cv2.solvePnP with canonical 3D facial model.
        Returns: (pitch, yaw, roll, nose_2d, nose_end_point_2d)
        """
        image_points = np.array([
            landmarks_px[idx] for idx in self.HEAD_POSE_LANDMARK_IDS
        ], dtype=np.float64)

        # Approximate camera intrinsic matrix
        focal_length = float(img_w)
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0, None, None

        # Project a 3D point (500 units directly in front of the nose) onto the image plane
        axis_3d = np.array([[0.0, 0.0, 500.0]], dtype=np.float64)
        proj_2d, _ = cv2.projectPoints(axis_3d, rvec, tvec, camera_matrix, dist_coeffs)
        nose_2d = (int(image_points[0][0]), int(image_points[0][1]))
        nose_proj_3d = (int(proj_2d[0][0][0]), int(proj_2d[0][0][1]))

        # Calculate Euler angles from rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        # Normalize angles to [-90, 90] centered around forward view
        def _norm_angle(a):
            while a > 90.0:
                a -= 180.0
            while a < -90.0:
                a += 180.0
            return a

        pitch = _norm_angle(angles[0])
        yaw = _norm_angle(angles[1])
        roll = _norm_angle(angles[2])

        return pitch, yaw, roll, nose_2d, nose_proj_3d

    def process_frame(self, frame_bgr: np.ndarray) -> DetectionResult:
        """
        Runs detection on an input BGR frame and returns a DetectionResult.
        """
        h, w = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        result = self.landmarker.detect(mp_image)
        
        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return DetectionResult(face_detected=False)

        raw_landmarks = result.face_landmarks[0]
        # Convert normalized coordinates (0..1) to pixel coordinates
        landmarks_px = np.array([
            (int(lm.x * w), int(lm.y * h)) for lm in raw_landmarks
        ], dtype=np.int32)

        # Extract left and right eye points for EAR
        left_eye_pts = np.array([landmarks_px[i] for i in self.LEFT_EYE_INDICES])
        right_eye_pts = np.array([landmarks_px[i] for i in self.RIGHT_EYE_INDICES])
        mouth_pts = np.array([landmarks_px[i] for i in self.MOUTH_INDICES])

        ear_l = self.calculate_ear(left_eye_pts)
        ear_r = self.calculate_ear(right_eye_pts)
        ear_raw = (ear_l + ear_r) / 2.0
        mar_raw = self.calculate_mar(landmarks_px)

        # Head pose
        pitch_raw, yaw_raw, roll_raw, nose_2d, nose_proj_3d = self.estimate_head_pose(landmarks_px, w, h)

        # Adaptive Exponential Smoothing for stabilized jitter-free telemetry
        if self.smooth_ear is None:
            self.smooth_ear = ear_raw
            self.smooth_mar = mar_raw
            self.smooth_pitch = pitch_raw
            self.smooth_yaw = yaw_raw
            self.smooth_roll = roll_raw
        else:
            # Dynamic alpha: faster tracking on rapid state shifts (e.g. blinks)
            ear_diff = abs(ear_raw - self.smooth_ear)
            alpha_ear = 0.65 if ear_diff > 0.04 else 0.30
            self.smooth_ear = alpha_ear * ear_raw + (1.0 - alpha_ear) * self.smooth_ear

            mar_diff = abs(mar_raw - self.smooth_mar)
            alpha_mar = 0.60 if mar_diff > 0.05 else 0.25
            self.smooth_mar = alpha_mar * mar_raw + (1.0 - alpha_mar) * self.smooth_mar

            alpha_pose = 0.35
            self.smooth_pitch = alpha_pose * pitch_raw + (1.0 - alpha_pose) * self.smooth_pitch
            self.smooth_yaw = alpha_pose * yaw_raw + (1.0 - alpha_pose) * self.smooth_yaw
            self.smooth_roll = alpha_pose * roll_raw + (1.0 - alpha_pose) * self.smooth_roll

        ear_avg = self.smooth_ear
        mar = self.smooth_mar
        pitch = self.smooth_pitch
        yaw = self.smooth_yaw
        roll = self.smooth_roll

        # Extract blendshapes if available
        blendshapes_dict = {}
        if result.face_blendshapes and len(result.face_blendshapes) > 0:
            for category in result.face_blendshapes[0]:
                blendshapes_dict[category.category_name] = category.score

        # Bounding box of face
        min_x = max(0, int(np.min(landmarks_px[:, 0])))
        min_y = max(0, int(np.min(landmarks_px[:, 1])))
        max_x = min(w, int(np.max(landmarks_px[:, 0])))
        max_y = min(h, int(np.max(landmarks_px[:, 1])))
        bbox = (min_x, min_y, max_x - min_x, max_y - min_y)

        # Iris centers (refined landmarks 468 and 473 if available)
        iris_l = None
        iris_r = None
        if len(landmarks_px) > 473:
            iris_l = (int(landmarks_px[468][0]), int(landmarks_px[468][1]))
            iris_r = (int(landmarks_px[473][0]), int(landmarks_px[473][1]))

        return DetectionResult(
            face_detected=True,
            ear_left=ear_l,
            ear_right=ear_r,
            ear_avg=ear_avg,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            nose_2d=nose_2d,
            nose_proj_3d=nose_proj_3d,
            landmarks_px=landmarks_px,
            left_eye_pts=left_eye_pts,
            right_eye_pts=right_eye_pts,
            mouth_pts=mouth_pts,
            iris_left_px=iris_l,
            iris_right_px=iris_r,
            blendshapes=blendshapes_dict,
            bbox=bbox
        )

    def close(self):
        if hasattr(self, 'landmarker'):
            self.landmarker.close()
