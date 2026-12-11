"""
Synthetic Driver Stream Generator
Generates simulated driver face frames covering all operational scenarios:
1. Normal Attentive Driving (Eyes open, periodic natural blinks, looking forward)
2. Yawning / Fatigue Episode (Mouth opens wide, sustained MAR > 0.60 for > 2s)
3. Microsleep / Drowsiness Episode (Eyes closed > 2.0s, low EAR < 0.15)
4. Distracted Driving Episode (Head turns sideways or looks down at smartphone)
"""

import time
import math
import cv2
import numpy as np

class SyntheticDriverGenerator:
    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.start_time = time.time()
        
    def get_frame(self) -> np.ndarray:
        current_time = time.time()
        elapsed = (current_time - self.start_time) % 28.0  # 28s cycle
        
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = (220, 220, 225)
        
        # Vehicle dashboard background
        cv2.ellipse(img, (self.width // 2, self.height + 60), (320, 160), 0, 0, 360, (50, 50, 60), -1)
        cv2.circle(img, (self.width // 2, self.height - 20), 120, (30, 30, 35), 18)

        face_cx = self.width // 2
        face_cy = 230
        face_w = 125
        face_h = 165
        
        eye_open_ratio = 1.0
        mouth_open_height = 6
        nose_offset_x = 0
        nose_offset_y = 0
        feature_shift_x = 0
        scenario_tag = "Normal Attentive"

        if elapsed < 5.0:
            # 0-5s: Normal driving with a quick natural blink at ~2.5s
            if 2.2 <= elapsed <= 2.45:
                eye_open_ratio = 0.05
            else:
                eye_open_ratio = 1.0
            scenario_tag = "Attentive Driving (Normal Blinks)"

        elif 5.0 <= elapsed < 11.0:
            # 5-11s: Yawning episode (sustained open mouth for ~3s)
            yawn_t = elapsed - 5.0
            if yawn_t < 0.8:
                mouth_open_height = int(6 + 50 * (yawn_t / 0.8))
            elif yawn_t < 4.2:
                mouth_open_height = 54  # Sustained wide open yawn
                eye_open_ratio = 0.4
            else:
                mouth_open_height = int(54 * (1.0 - (yawn_t - 4.2) / 1.8))
            scenario_tag = "SIMULATION: Yawning / Fatigue Episode"

        elif 11.0 <= elapsed < 18.0:
            # 11-18s: Prolonged eye closure (Microsleep)
            drowsy_t = elapsed - 11.0
            if drowsy_t < 0.6:
                eye_open_ratio = max(0.0, 1.0 - drowsy_t / 0.6)
            elif drowsy_t < 5.0:
                eye_open_ratio = 0.0  # Eyes shut solid
                nose_offset_y = 15     # Head nodding forward
            else:
                eye_open_ratio = min(1.0, (drowsy_t - 5.0) / 2.0)
            scenario_tag = "SIMULATION: Prolonged Microsleep / Drowsy"

        elif 18.0 <= elapsed < 23.0:
            # 18-23s: Distracted (Head turned right to window)
            # Perspective shift: nose shifts right relative to eyes
            feature_shift_x = 42
            nose_offset_x = 35
            scenario_tag = "SIMULATION: Distracted (Head Turned Right)"

        else:
            # 23-28s: Distracted (Looking down at smartphone)
            # Perspective shift: nose shifts down towards chin, eyes look down
            nose_offset_y = 40
            eye_open_ratio = 0.5
            scenario_tag = "SIMULATION: Distracted (Looking Down at Phone)"

        cur_cx = face_cx
        cur_cy = face_cy

        # 1. Face Oval
        cv2.ellipse(img, (cur_cx + int(feature_shift_x * 0.4), cur_cy), (face_w, face_h), 0, 0, 360, (185, 215, 240), -1)
        cv2.ellipse(img, (cur_cx + int(feature_shift_x * 0.4), cur_cy), (face_w, face_h), 0, 0, 360, (140, 170, 195), 2)

        # 2. Eyebrows
        cv2.line(img, (cur_cx - 65 + feature_shift_x, cur_cy - 48), (cur_cx - 20 + feature_shift_x, cur_cy - 52), (60, 45, 40), 4)
        cv2.line(img, (cur_cx + 20 + feature_shift_x, cur_cy - 52), (cur_cx + 65 + feature_shift_x, cur_cy - 48), (60, 45, 40), 4)

        # 3. Eyes
        eye_y = cur_cy - 25
        left_eye_x = cur_cx - 45 + feature_shift_x
        right_eye_x = cur_cx + 45 + feature_shift_x
        eye_rx = 22
        eye_ry = max(1, int(13 * eye_open_ratio))

        cv2.ellipse(img, (left_eye_x, eye_y), (eye_rx, eye_ry), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (right_eye_x, eye_y), (eye_rx, eye_ry), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (left_eye_x, eye_y), (eye_rx, eye_ry), 0, 0, 360, (120, 150, 175), 1)
        cv2.ellipse(img, (right_eye_x, eye_y), (eye_rx, eye_ry), 0, 0, 360, (120, 150, 175), 1)

        if eye_open_ratio > 0.18:
            iris_r = min(7, eye_ry)
            cv2.circle(img, (left_eye_x, eye_y), iris_r, (85, 55, 40), -1)
            cv2.circle(img, (right_eye_x, eye_y), iris_r, (85, 55, 40), -1)
            cv2.circle(img, (left_eye_x, eye_y), max(1, iris_r // 2), (20, 15, 10), -1)
            cv2.circle(img, (right_eye_x, eye_y), max(1, iris_r // 2), (20, 15, 10), -1)
        else:
            cv2.line(img, (left_eye_x - eye_rx, eye_y), (left_eye_x + eye_rx, eye_y), (120, 140, 170), 2)
            cv2.line(img, (right_eye_x - eye_rx, eye_y), (right_eye_x + eye_rx, eye_y), (120, 140, 170), 2)

        # 4. Nose
        nose_x = cur_cx + feature_shift_x + nose_offset_x
        nose_y = cur_cy + 10 + nose_offset_y
        cv2.line(img, (nose_x, nose_y - 25), (nose_x, nose_y + 15), (140, 170, 195), 3)
        cv2.ellipse(img, (nose_x, nose_y + 15), (14, 5), 0, 0, 360, (130, 160, 185), -1)

        # 5. Mouth
        mouth_x = cur_cx + feature_shift_x + int(nose_offset_x * 0.4)
        mouth_y = cur_cy + 68 + int(nose_offset_y * 0.5)
        mouth_rx = 36
        mouth_ry = max(4, mouth_open_height)
        
        if mouth_ry > 12:
            # Dark open oral cavity
            cv2.ellipse(img, (mouth_x, mouth_y), (mouth_rx, mouth_ry), 0, 0, 360, (20, 15, 55), -1)
            # Upper & lower teeth
            cv2.rectangle(img, (mouth_x - 18, mouth_y - mouth_ry + 2), (mouth_x + 18, mouth_y - mouth_ry + 10), (245, 245, 250), -1)
            cv2.rectangle(img, (mouth_x - 14, mouth_y + mouth_ry - 8), (mouth_x + 14, mouth_y + mouth_ry - 2), (240, 240, 245), -1)
            # Upper lip contour
            cv2.ellipse(img, (mouth_x, mouth_y - mouth_ry), (mouth_rx + 4, 8), 0, 0, 360, (110, 90, 190), -1)
            # Lower lip contour
            cv2.ellipse(img, (mouth_x, mouth_y + mouth_ry), (mouth_rx + 4, 10), 0, 0, 360, (110, 90, 190), -1)
        else:
            cv2.ellipse(img, (mouth_x, mouth_y), (mouth_rx, 6), 0, 0, 360, (110, 90, 190), -1)

        cv2.rectangle(img, (0, 0), (self.width, 30), (25, 25, 30), -1)
        cv2.putText(img, f"[DEMO SIMULATION]: {scenario_tag} ({elapsed:.1f}s / 28s)",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 255), 1, cv2.LINE_AA)

        return img
