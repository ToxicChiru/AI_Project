"""
Unified Video Stream Manager
Supports live physical webcams, pre-recorded video files, and synthetic test simulations.
Features dynamic source switching and non-blocking background frame capture.
"""

import time
import threading
import cv2
import numpy as np
from typing import Optional, Tuple
from src.synthetic_generator import SyntheticDriverGenerator

class VideoStream:
    def __init__(self, source_type: str = "webcam", camera_index: int = 0, video_path: Optional[str] = None):
        self.source_type = source_type  # "webcam", "simulation", "file"
        self.camera_index = camera_index
        self.video_path = video_path
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.sim_generator = SyntheticDriverGenerator()
        
        self.running = False
        self.latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        
        self._open_source()
        self.start()

    def _open_source(self):
        if self.source_type == "webcam":
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                # Fallback to default backend
                self.cap = cv2.VideoCapture(self.camera_index)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            else:
                print(f"Warning: Unable to open webcam {self.camera_index}. Falling back to simulation.")
                self.source_type = "simulation"
        elif self.source_type == "file" and self.video_path:
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                print(f"Warning: Unable to open video file {self.video_path}. Falling back to simulation.")
                self.source_type = "simulation"

    def switch_source(self, source_type: str, camera_index: int = 0, video_path: Optional[str] = None):
        """Dynamically switches video feed source without crashing or restarting."""
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.source_type = source_type
            self.camera_index = camera_index
            self.video_path = video_path
            self._open_source()

    def start(self):
        if not self.running:
            self.running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

    def _capture_loop(self):
        while self.running:
            frame = None
            if self.source_type == "simulation":
                frame = self.sim_generator.get_frame()
                time.sleep(0.033)  # ~30 FPS
            elif self.cap is not None and self.cap.isOpened():
                ret, raw_frame = self.cap.read()
                if ret and raw_frame is not None:
                    frame = raw_frame
                else:
                    # If end of video file, loop back to start
                    if self.source_type == "file":
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.01)
            else:
                # Fallback frame if camera disconnected
                frame = self.sim_generator.get_frame()
                time.sleep(0.033)
                
            if frame is not None:
                with self._lock:
                    self.latest_frame = frame

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def release(self):
        self.running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
