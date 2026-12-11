"""
Desktop Application Launcher with High-Definition OpenCV HUD Window
Features on-screen telemetry gauges, 3D head pose projection, acoustic alarms,
and live keyboard shortcuts.
"""

import os
import sys
import time
import cv2

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import config
from src.pipeline import DriverSafetyPipeline

def run_desktop():
    print("=" * 70)
    print("  SENTINEL DRIVE™ — IN-CABIN DRIVER MONITORING SYSTEM (DESKTOP)")
    print("  Autonomous Biometric Vigilance & Off-Road Distraction Telematics")
    print("=" * 70)
    print("\n[KEYBOARD CONTROLS]:")
    print("  [C] - Start 5-Second Dynamic Auto-Calibration")
    print("  [N] - Toggle Low-Light CLAHE / Night Vision")
    print("  [S] - Toggle Audio Alarms (Mute/Unmute)")
    print("  [D] - Toggle AI Simulation Feed vs Live Webcam")
    print("  [M] - Toggle Facial Landmark Mesh Overlay")
    print("  [Q] or [ESC] - Quit Application\n")

    pipeline = DriverSafetyPipeline(source_type="webcam", camera_index=config.camera_index)
    window_name = "Real-Time Driver Safety HUD"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)

    is_sim = False
    last_print = 0

    try:
        while True:
            success, frame, state = pipeline.process_next_frame()
            if not success or frame is None:
                time.sleep(0.01)
                continue

            cv2.imshow(window_name, frame)
            
            # Print console telemetry status periodically
            now = time.time()
            if now - last_print > 3.0:
                last_print = now
                print(f"[STATUS: {state.status:<10}] EAR: {state.ear:.3f} | MAR: {state.mar:.3f} | "
                      f"Pose(Y,P): ({state.yaw:+.0f}°, {state.pitch:+.0f}°) | Attention: {state.attention_score:.0f}% | "
                      f"FPS: {state.fps:.1f}")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
                print("\n[!] Exiting application...")
                break
            elif key in (ord('c'), ord('C')):
                print("[*] Triggering 5-second dynamic calibration...")
                pipeline.start_calibration()
            elif key in (ord('n'), ord('N')):
                config.enable_clahe = not config.enable_clahe
                pipeline.update_settings({"enable_clahe": config.enable_clahe})
                status = "ENABLED" if config.enable_clahe else "DISABLED"
                print(f"[*] Night Vision (CLAHE): {status}")
            elif key in (ord('s'), ord('S')):
                config.audio_alerts_enabled = not config.audio_alerts_enabled
                pipeline.update_settings({"audio_alerts_enabled": config.audio_alerts_enabled})
                status = "UNMUTED" if config.audio_alerts_enabled else "MUTED"
                print(f"[*] Audio Alarms: {status}")
            elif key in (ord('d'), ord('D')):
                is_sim = not is_sim
                new_src = "simulation" if is_sim else "webcam"
                pipeline.switch_source(new_src)
                print(f"[*] Video Source Switched to: {new_src.upper()}")
            elif key in (ord('m'), ord('M')):
                pipeline.visualizer.show_mesh = not pipeline.visualizer.show_mesh
                status = "SHOWN" if pipeline.visualizer.show_mesh else "HIDDEN"
                print(f"[*] Landmark Mesh: {status}")

    finally:
        pipeline.close()
        cv2.destroyAllWindows()
        print("[✓] Pipeline released and windows closed cleanly.")

if __name__ == "__main__":
    run_desktop()
