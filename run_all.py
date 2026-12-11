"""
Unified All-In-One Application Launcher
Starts the entire system simultaneously with a single command:
1. Starts the Flask Web Streaming Server & REST API
2. Opens the Web Cockpit Dashboard in the default web browser
3. Launches the Desktop OpenCV HUD Camera Window with live hotkeys
All interfaces are synchronized on a single shared real-time pipeline.
"""

import os
import sys
import time
import threading
import webbrowser
import cv2

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import config
from web.app import app, pipeline

def start_flask_server():
    """Runs Flask web server in a daemon thread."""
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
    except Exception as e:
        print(f"[!] Flask server stopped: {e}")

def open_browser_delayed(delay_sec=1.5):
    """Opens browser after server has started."""
    time.sleep(delay_sec)
    url = "http://localhost:5000"
    print(f"\n[✓] Web Dashboard Ready: Opening {url} in your browser...\n")
    webbrowser.open(url)

def run_all():
    print("=" * 72)
    print("   SENTINEL DRIVE™ — IN-CABIN DRIVER MONITORING SYSTEM (DMS)")
    print("   ALL-IN-ONE UNIFIED LAUNCHER (WEB DASHBOARD + DESKTOP HUD)")
    print("   Autonomous Biometric Vigilance & Off-Road Distraction Telematics")
    print("=" * 72)
    print("\n[*] Starting Flask Web Server on http://localhost:5000...")
    
    # 1. Start Web Server in background thread
    server_thread = threading.Thread(target=start_flask_server, daemon=True)
    server_thread.start()

    # 2. Launch default web browser
    browser_thread = threading.Thread(target=open_browser_delayed, daemon=True)
    browser_thread.start()

    # 3. Create high-DPI desktop OpenCV HUD window
    window_name = "Real-Time Driver Safety HUD"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)

    print("[*] Launching Desktop Camera HUD window...")
    print("\n[KEYBOARD SHORTCUTS IN CAMERA WINDOW]:")
    print("  [C] - Start 5-Second Dynamic Auto-Calibration")
    print("  [N] - Toggle Low-Light CLAHE / Night Vision")
    print("  [S] - Toggle Audio Alarms (Mute/Unmute)")
    print("  [D] - Toggle AI Simulation Feed vs Live Webcam")
    print("  [M] - Toggle Landmark Mesh Overlay")
    print("  [Q] or [ESC] - Quit Everything Cleanly\n")

    is_sim = False
    last_print = 0

    try:
        while True:
            # Process next frame from the shared pipeline
            success, frame, state = pipeline.process_next_frame()
            if not success or frame is None:
                time.sleep(0.01)
                continue

            cv2.imshow(window_name, frame)

            # Periodic console telemetry
            now = time.time()
            if now - last_print > 3.0:
                last_print = now
                print(f"[STATUS: {state.status:<10}] EAR: {state.ear:.3f} | MAR: {state.mar:.3f} | "
                      f"Pose(Y,P): ({state.yaw:+.0f}°, {state.pitch:+.0f}°) | Attention: {state.attention_score:.0f}% | "
                      f"FPS: {state.fps:.1f}")

            # Check window close or hotkey
            key = cv2.waitKey(1) & 0xFF
            
            # Check if user closed the window using the X button
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("\n[!] Camera window closed.")
                break

            if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
                print("\n[!] Exit requested by user.")
                break
            elif key in (ord('c'), ord('C')):
                print("[*] Starting 5-second dynamic calibration...")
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

    except KeyboardInterrupt:
        print("\n[!] Keyboard interrupt received.")
    finally:
        pipeline.close()
        cv2.destroyAllWindows()
        print("[✓] All services closed cleanly. Goodbye!")

if __name__ == "__main__":
    run_all()
