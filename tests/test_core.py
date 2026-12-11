"""
Automated Unit Tests for Core Detection & Analysis Algorithms
"""

import unittest
import numpy as np
import time

from src.low_light_enhancer import LowLightEnhancer
from src.adaptive_calibrator import AdaptiveCalibrator
from src.temporal_analyzer import TemporalAnalyzer
from src.synthetic_generator import SyntheticDriverGenerator
from src.detector import DriverFaceDetector
from src.neural_classifier import DeepNeuralFatigueClassifier

class TestCoreModules(unittest.TestCase):

    def test_low_light_enhancer(self):
        enhancer = LowLightEnhancer(gamma=1.5)
        # Test dark frame
        dark_img = np.full((100, 100, 3), 30, dtype=np.uint8)
        self.assertTrue(enhancer.is_low_light(dark_img))
        enhanced = enhancer.enhance(dark_img)
        self.assertEqual(enhanced.shape, dark_img.shape)
        # Enhanced should have higher mean luminance than dark frame
        self.assertGreater(enhancer.estimate_brightness(enhanced), enhancer.estimate_brightness(dark_img))

    def test_adaptive_calibrator(self):
        calib = AdaptiveCalibrator(calibration_duration_sec=0.2)
        calib.start()
        self.assertTrue(calib.is_calibrating)
        
        # Feed sample stream
        for _ in range(15):
            calib.add_sample(ear=0.32, mar=0.18, pitch=2.0, yaw=1.0, roll=0.0)
            time.sleep(0.02)
            
        calib.finalize()
        self.assertTrue(calib.is_calibrated)
        self.assertFalse(calib.is_calibrating)
        self.assertAlmostEqual(calib.baseline_ear, 0.32, delta=0.02)
        self.assertAlmostEqual(calib.baseline_mar, 0.18, delta=0.02)
        # Check calibrated threshold is within reasonable bounds
        self.assertGreaterEqual(calib.calibrated_ear_threshold, 0.18)
        self.assertLessEqual(calib.calibrated_ear_threshold, 0.34)

    def test_temporal_analyzer_states(self):
        analyzer = TemporalAnalyzer(
            drowsy_duration_sec=0.2,
            yawn_duration_sec=0.2,
            distraction_duration_sec=0.2
        )
        
        # 1. Normal state
        s1 = analyzer.update(ear=0.32, mar=0.15, pitch=0.0, yaw=0.0, roll=0.0,
                             ear_threshold=0.25, mar_threshold=0.55)
        self.assertEqual(s1.status, "NORMAL")
        self.assertEqual(s1.alert_level, "SAFE")
        
        # 2. Prolonged Eye Closure -> Drowsy
        for _ in range(15):
            s2 = analyzer.update(ear=0.12, mar=0.15, pitch=0.0, yaw=0.0, roll=0.0,
                                 ear_threshold=0.25, mar_threshold=0.55)
            time.sleep(0.02)
        self.assertEqual(s2.status, "DROWSY")
        self.assertEqual(s2.alert_level, "CRITICAL")
        self.assertGreaterEqual(s2.total_drowsy_incidents, 1)
        
        # 3. Yawning State
        for _ in range(15):
            s3 = analyzer.update(ear=0.30, mar=0.75, pitch=0.0, yaw=0.0, roll=0.0,
                                 ear_threshold=0.25, mar_threshold=0.55)
            time.sleep(0.02)
        self.assertEqual(s3.status, "YAWNING")
        self.assertEqual(s3.alert_level, "CAUTION")

        # 4. Distraction State (head turned sideways)
        for _ in range(15):
            s4 = analyzer.update(ear=0.30, mar=0.15, pitch=0.0, yaw=35.0, roll=0.0,
                                 ear_threshold=0.25, mar_threshold=0.55)
            time.sleep(0.02)
        self.assertEqual(s4.status, "DISTRACTED")
        self.assertEqual(s4.alert_level, "WARNING")

    def test_synthetic_generator(self):
        gen = SyntheticDriverGenerator(width=320, height=240)
        frame = gen.get_frame()
        self.assertEqual(frame.shape, (240, 320, 3))
        self.assertEqual(frame.dtype, np.uint8)

    def test_deep_neural_classifier(self):
        clf = DeepNeuralFatigueClassifier()
        self.assertIsNotNone(clf.model, "Deep Neural Network model should be loaded successfully")
        
        # Test normal alert driving features
        pred, conf, probs = clf.predict(
            ear_l=0.32, ear_r=0.32, ear_avg=0.32, delta_ear=0.0,
            mar=0.18, delta_mar=0.0, pitch=0.0, yaw=0.0, roll=0.0,
            eye_closed_sec=0.0, mouth_open_sec=0.0, distracted_sec=0.0,
            blendshape_blink_l=0.0, blendshape_blink_r=0.0, blendshape_jaw_open=0.0,
            blink_bpm=16.0
        )
        self.assertEqual(pred, "NORMAL")
        self.assertGreater(conf, 0.85)
        self.assertEqual(len(probs), 5)
        self.assertIn("NORMAL", probs)
        self.assertIn("DROWSY", probs)
        
        # Test severe drowsiness (eyes closed 2.0s, low EAR)
        pred_drowsy, conf_drowsy, _ = clf.predict(
            ear_l=0.12, ear_r=0.12, ear_avg=0.12, delta_ear=0.0,
            mar=0.18, delta_mar=0.0, pitch=0.0, yaw=0.0, roll=0.0,
            eye_closed_sec=2.2, mouth_open_sec=0.0, distracted_sec=0.0,
            blendshape_blink_l=0.95, blendshape_blink_r=0.95, blendshape_jaw_open=0.0,
            blink_bpm=5.0
        )
        self.assertIn(pred_drowsy, ["DROWSY", "FATIGUED"])
        self.assertGreater(conf_drowsy, 0.85)

if __name__ == "__main__":
    unittest.main()
