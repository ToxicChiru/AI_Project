"""
Web Application Launcher for Real-Time Driver Drowsiness and Distraction Detection
Starts the Flask server and opens the futuristic automotive cockpit dashboard in the browser.
"""

import os
import sys
import webbrowser
import threading
import time

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from web.app import app

def open_browser():
    time.sleep(1.2)
    url = "http://127.0.0.1:5000"
    print(f"\n[HUD DASHBOARD READY]: Opening {url} in your default browser...\n")
    webbrowser.open(url)

if __name__ == "__main__":
    port = 5000
    print("=" * 70)
    print("  SENTINEL DRIVE™ — IN-CABIN DRIVER MONITORING SYSTEM (WEB)")
    print("  Autonomous Biometric Vigilance & Off-Road Distraction Telematics")
    print("=" * 70)
    print(f"[*] Initializing processing pipeline and neural models...")
    print(f"[*] Starting Web Dashboard on http://127.0.0.1:{port}")
    
    # Launch browser in a background thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run server
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
