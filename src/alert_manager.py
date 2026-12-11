"""
Multi-Stage Alert Manager
Coordinates acoustic alarms and visual alerts across desktop and web layers.
"""

import time
import threading
import os
import sys

# Platform sound import
_has_winsound = False
if sys.platform.startswith("win"):
    try:
        import winsound
        _has_winsound = True
    except ImportError:
        pass

class AlertManager:
    def __init__(self, audio_enabled: bool = True, cooldown_sec: float = 1.2):
        self.audio_enabled = audio_enabled
        self.cooldown_sec = cooldown_sec
        self.last_alert_time = 0.0
        self.is_playing = False
        self._lock = threading.Lock()
        
    def set_enabled(self, enabled: bool):
        self.audio_enabled = enabled
        
    def trigger(self, alert_level: str):
        """
        Triggers acoustic alarm based on alert level ('CRITICAL', 'WARNING', 'CAUTION').
        Runs in background thread to prevent blocking video stream.
        """
        if not self.audio_enabled or alert_level not in ("CRITICAL", "WARNING", "CAUTION"):
            return
            
        current_time = time.time()
        if (current_time - self.last_alert_time) < self.cooldown_sec:
            return  # Within cooldown window
            
        self.last_alert_time = current_time
        
        thread = threading.Thread(target=self._play_sound, args=(alert_level,), daemon=True)
        thread.start()
        
    def _play_sound(self, alert_level: str):
        with self._lock:
            if not _has_winsound:
                return
            try:
                if alert_level == "CRITICAL":
                    # Urgent pulsed double beep
                    winsound.Beep(1200, 250)
                    time.sleep(0.08)
                    winsound.Beep(1400, 350)
                elif alert_level == "WARNING":
                    # Distraction alert
                    winsound.Beep(750, 300)
                elif alert_level == "CAUTION":
                    # Yawn gentle reminder
                    winsound.Beep(520, 200)
            except Exception:
                pass
