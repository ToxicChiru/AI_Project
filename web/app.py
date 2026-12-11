"""
Flask Web Server and Real-Time Streaming Server
Serves the dynamic cockpit HUD dashboard, MJPEG live video stream, and REST APIs.
"""

import os
import sys
import time
import json
import cv2
from flask import Flask, render_template, Response, jsonify, request, send_file
from flask_cors import CORS

# Add root project directory to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import config
from src.pipeline import DriverSafetyPipeline

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "web", "templates"),
    static_folder=os.path.join(BASE_DIR, "web", "static")
)
CORS(app)

# Initialize pipeline (defaults to webcam with automatic fallback to simulation)
pipeline = DriverSafetyPipeline(source_type="webcam", camera_index=config.camera_index)

def generate_frames():
    """Generator for MJPEG multipart video streaming."""
    while True:
        ret, frame, state = pipeline.process_next_frame()
        if not ret or frame is None:
            time.sleep(0.02)
            continue
            
        # Encode to JPEG
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        success, buffer = cv2.imencode('.jpg', frame, encode_param)
        if not success:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Target ~30 FPS streaming
        time.sleep(0.015)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/telemetry")
def get_telemetry():
    return jsonify(pipeline.get_telemetry_payload())

@app.route("/api/calibrate", methods=["POST"])
def start_calibration():
    pipeline.start_calibration()
    return jsonify({"status": "Calibration initiated", "duration": config.calibration_duration_sec})

@app.route("/api/settings", methods=["GET", "POST"])
def manage_settings():
    if request.method == "POST":
        data = request.get_json() or {}
        pipeline.update_settings(data)
        return jsonify({"status": "Settings updated", "current": config.to_dict()})
    return jsonify(config.to_dict())

@app.route("/api/switch_source", methods=["POST"])
def switch_source():
    data = request.get_json() or {}
    source_type = data.get("source_type", "webcam")
    camera_index = int(data.get("camera_index", 0))
    pipeline.switch_source(source_type, camera_index=camera_index)
    return jsonify({"status": "Source switched", "source_type": source_type})

@app.route("/api/export_csv")
def export_csv():
    csv_file = pipeline.telemetry_logger.csv_path
    if os.path.exists(csv_file):
        return send_file(csv_file, as_attachment=True, download_name=os.path.basename(csv_file))
    return jsonify({"error": "No log file found"}), 404

if __name__ == "__main__":
    host = "0.0.0.0"
    port = 5000
    print(f"Starting Driver Drowsiness & Distraction Detection Dashboard on http://localhost:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
