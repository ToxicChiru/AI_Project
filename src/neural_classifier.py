"""
Deep Neural Fatigue Classifier Inference Engine
Loads the trained Multi-Layer Perceptron (MLP) Deep Neural Network model.
Computes real-time state classification probabilities and confidence metrics.
"""

import os
import joblib
import numpy as np
from typing import Dict, Any, Tuple, Optional

CLASSES = ["NORMAL", "DROWSY", "YAWNING", "DISTRACTED", "FATIGUED"]

class DeepNeuralFatigueClassifier:
    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "driver_fatigue_deep_model.joblib")
            
        self.model_path = model_path
        self.model = None
        self._load_model()
        
    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
            except Exception as e:
                print(f"[!] Warning: Could not load deep model from {self.model_path}: {e}")
                self.model = None
        else:
            print(f"[!] Deep model file not found at {self.model_path}")
            self.model = None

    def predict(self,
                ear_l: float,
                ear_r: float,
                ear_avg: float,
                delta_ear: float,
                mar: float,
                delta_mar: float,
                pitch: float,
                yaw: float,
                roll: float,
                eye_closed_sec: float,
                mouth_open_sec: float,
                distracted_sec: float,
                blendshape_blink_l: float = 0.0,
                blendshape_blink_r: float = 0.0,
                blendshape_jaw_open: float = 0.0,
                blink_bpm: float = 16.0) -> Tuple[str, float, Dict[str, float]]:
        """
        Executes deep neural network inference on 16-dimensional feature vector.
        Returns: (predicted_class, confidence, probabilities_dict)
        """
        if self.model is None:
            # Fallback if model not available
            return "NORMAL", 1.0, {c: (1.0 if c == "NORMAL" else 0.0) for c in CLASSES}

        features = np.array([[
            ear_l, ear_r, ear_avg, delta_ear, mar, delta_mar,
            pitch, yaw, roll, eye_closed_sec, mouth_open_sec, distracted_sec,
            blendshape_blink_l, blendshape_blink_r, blendshape_jaw_open, blink_bpm
        ]], dtype=np.float32)

        try:
            probs = self.model.predict_proba(features)[0]
            pred_idx = int(np.argmax(probs))
            pred_class = CLASSES[pred_idx]
            confidence = float(probs[pred_idx])
            
            prob_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
            return pred_class, confidence, prob_dict
        except Exception as e:
            return "NORMAL", 1.0, {c: (1.0 if c == "NORMAL" else 0.0) for c in CLASSES}
