"""
Low-Light Video Enhancer for Driver Cabin Monitoring
Implements Adaptive CLAHE (Contrast Limited Adaptive Histogram Equalization)
and dynamic Gamma Correction for dark/night-time driving conditions.
"""

import cv2
import numpy as np

class LowLightEnhancer:
    def __init__(self, clip_limit=2.5, grid_size=8, gamma=1.3, auto_threshold=65.0):
        self.clip_limit = clip_limit
        self.grid_size = grid_size
        self.gamma = gamma
        self.auto_threshold = auto_threshold
        self.clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.grid_size, self.grid_size))
        
        # Precompute gamma lookup table for zero-latency execution
        self._gamma_lut = self._build_gamma_lut(self.gamma)
    
    def _build_gamma_lut(self, gamma):
        inv_gamma = 1.0 / max(gamma, 0.1)
        lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return lut
    
    def set_gamma(self, gamma):
        self.gamma = gamma
        self._gamma_lut = self._build_gamma_lut(gamma)
        
    def estimate_brightness(self, frame_bgr: np.ndarray) -> float:
        """Computes average luminance across the frame (0-255)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))
        
    def is_low_light(self, frame_bgr: np.ndarray) -> bool:
        return self.estimate_brightness(frame_bgr) < self.auto_threshold
        
    def enhance(self, frame_bgr: np.ndarray, force: bool = False) -> np.ndarray:
        """
        Enhances the frame for low-light conditions.
        Converts BGR to LAB, applies CLAHE to L channel, then applies Gamma LUT.
        """
        if not force and not self.is_low_light(frame_bgr):
            return frame_bgr
            
        # Convert to LAB color space
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L (luminance) channel
        cl = self.clahe.apply(l)
        
        # Merge back
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        # Apply Gamma Correction via LUT
        if self.gamma != 1.0:
            enhanced = cv2.LUT(enhanced, self._gamma_lut)
            
        return enhanced
