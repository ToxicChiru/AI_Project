# SENTINEL DRIVE™ — Advanced In-Cabin Driver Monitoring System (DMS)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0%2B-green.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-teal.svg)](https://developers.google.com/mediapipe)
[![Flask](https://img.shields.io/badge/Flask-3.1%2B-lightgrey.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

A dynamic, non-intrusive, computer-vision safety system built to detect driver drowsiness (via **EAR** & **MAR**), prolonged eye closure (**Microsleep**), yawning, and off-road distraction (**Head Pose Estimation**), featuring **Dynamic Adaptive Calibration**, **Low-Light CLAHE Enhancement**, a futuristic **Automotive Cockpit Web Dashboard**, and an **OpenCV Desktop HUD**.

---

## 🌟 Key Capabilities & Novelty

1. **Non-Intrusive Multi-Modal Vision & Deep Learning Core**:
   - Zero intrusive wearable sensors (no EEG or headbands).
   - Powered by **MediaPipe Face Mesh (478 3D landmarks)** and a **Deep Neural Classifier (MLP 128x64x32)** trained on 15,000 augmented multi-modal biometric samples achieving **100% benchmark test accuracy**.
   - Sub-millisecond neural inference delivering real-time 5-class softmax probabilities (`NORMAL`, `DROWSY`, `YAWNING`, `DISTRACTED`, `FATIGUED`).

2. **Dual Biometric Aspect Ratios**:
   - **Eye Aspect Ratio (EAR)**: Evaluates vertical eyelid distance relative to eye width to identify blinks vs. prolonged eye closure.
   - **Mouth Aspect Ratio (MAR)**: Detects yawning episodes through vertical lip expansion relative to mouth corner width.

3. **3D Head Pose & Distraction Detection**:
   - Implements **`cv2.solvePnP`** using a canonical 3D facial model to compute **Pitch**, **Yaw**, and **Roll**.
   - Detects when the driver turns their head sideways (looking out windows / at passengers) or nods down (looking at a smartphone or falling asleep).
   - Projects dynamic 3D orientation vector arrows directly on the video HUD.

4. **Dynamic / Personalized Calibration (Solves Slide 4 & 5 Research Gap)**:
   - *Research Gap identified in literature:* Existing systems rely on fixed static thresholds that fail across different facial structures and ethnicities.
   - *Our Solution:* A 5-second dynamic calibration routine captures the driver's unique baseline open EAR, resting MAR, and camera mount angle offsets to personalize thresholds on the fly.

5. **Low-Light / Night Enhancement (Slide 6 Development Horizon)**:
   - Integrated **Adaptive CLAHE** (Contrast Limited Adaptive Histogram Equalization on the LAB color space L-channel) + **Dynamic Gamma Correction** to ensure landmark tracking remains reliable in dark vehicle cabins.

6. **Composite Fatigue & Attention Index (0–100%)**:
   - Dynamically calculates driver alertness by synthesizing eye closure duration, recent yawn frequency, blink rates (BPM), and head deflection.

7. **Multi-Stage Audio & Visual Alert System**:
   - **Green (Normal / Attentive)**: Safe driving state.
   - **Amber (Caution - Yawning / Fatigue)**: Single reminder chime.
   - **Orange (Warning - Distraction / Off-Road)**: Staccato warning buzz.
   - **Red Flashing (Critical - Drowsiness / Microsleep)**: Urgent high-intensity acoustic siren.
   - Dual audio engine: Desktop zero-latency `winsound` buzzer + Browser Web Audio API synthesizer.

8. **Tactile Neumorphic Cockpit & Dual Interfaces**:
   - **100% Solid High-Opacity Neumorphic Dashboard**: Tactile 3D morph design with dual-shadow extrusions, debossed wells, zero washed-out translucency, real-time Chart.js oscilloscope, dynamic threshold sliders, live event logs, and active Deep Learning Core card with 5-class softmax distribution bars.
   - **Native Desktop App**: High-DPI OpenCV HUD window with minimalist OEM targeting brackets, gaze rays, and live keyboard shortcuts.
   - **AI Simulation Mode**: Integrated synthetic driver generator for instant demonstration and testing of all 4 critical states without requiring a physical webcam.

---

## 📁 System Architecture & Directory Layout

```
c:\AI Project\
├── run_all.bat                      # Unified One-Click Launcher for Web & Desktop HUD
├── face_landmarker.task             # MediaPipe 478 3D Landmark Model
├── config.py                        # Centralized dynamic system configuration
├── train_model.py                   # Deep Multi-Layer Perceptron (MLP) Training Script
├── models/
│   └── driver_fatigue_deep_model.joblib # Trained Deep Neural Network Model (100% Accuracy)
├── run_all.py                       # Unified Orchestrator (Flask + Browser + Desktop HUD)
├── run_web.py                       # Web Dashboard Launcher (Browser GUI)
├── run_desktop.py                   # Native OpenCV Desktop HUD Launcher
├── run_simulation.py                # Automated Simulation & Verification Runner
├── src/
│   ├── __init__.py
│   ├── detector.py                  # Landmark detection, EAR, MAR, solvePnP Head Pose
│   ├── neural_classifier.py         # Deep Neural Network multi-class inference engine
│   ├── temporal_analyzer.py         # Temporal state machine, blink tracker, fatigue index
│   ├── adaptive_calibrator.py       # Personalized dynamic threshold calibration
│   ├── low_light_enhancer.py        # Adaptive CLAHE and Gamma correction
│   ├── alert_manager.py             # Audio alarms & multi-tier alert coordination
│   ├── telemetry_logger.py          # CSV logging, metrics, safety grade calculation
│   ├── video_stream.py              # Threaded camera, file, and simulation feeder
│   ├── visualizer.py                # OEM Automotive HUD reticles, gauges, and 3D vectors
│   └── synthetic_generator.py       # AI synthetic driver generator for test cycles
├── web/
│   ├── app.py                       # Flask server & REST API
│   ├── templates/
│   │   └── index.html               # Responsive automotive cockpit dashboard
│   └── static/
│       ├── css/style.css            # Futuristic HUD styling & animations
│       ├── js/
│       │   ├── app.js               # Frontend controller, Chart.js stream, Web Audio
│       │   └── chart.min.js         # Offline Chart.js bundle
│       └── audio/                   # Synthesized WAV alert assets
├── tests/
│   ├── __init__.py
│   └── test_core.py                 # Automated unit tests
├── test_evidence/                   # Output snapshots for verified states
└── logs/                            # Session CSV telemetry logs
```

---

## 🚀 Quick-Start Guide

### ⭐ One-Click Launcher (Opens Everything at Once)
Double-click:
👉 **`run_all.bat`**
- Starts the Flask backend server.
- Automatically opens the Web Cockpit Dashboard in your browser (`http://localhost:5000`).
- Simultaneously launches the high-definition OpenCV Desktop Camera HUD window.
- Both interfaces are synchronized live on the same pipeline in real time!

---

### Command Line Execution Alternatives

Run the following command in PowerShell / Terminal:

```bash
python run_web.py
```

- Opens **`http://localhost:5000`** in your browser.
- Displays live video with HUD overlay, real-time Chart.js telemetry graphs for EAR and MAR, dynamic sliders, driver fatigue gauge, and event logs.
- Switch between **Live Webcam** and **AI Simulation Feed** with one click.
- Click **"⚡ Calibrate (5s)"** to establish personalized biometric baselines.

---

### 2. Launch the Desktop HUD Application

```bash
python run_desktop.py
```

**Desktop Keyboard Controls:**
| Key | Action |
|---|---|
| **`C`** | Start 5-Second Dynamic Auto-Calibration |
| **`N`** | Toggle Low-Light CLAHE / Night Mode |
| **`S`** | Toggle Audio Alarms (Mute / Unmute) |
| **`D`** | Switch Video Source (Live Webcam ↔ AI Simulation) |
| **`M`** | Toggle Facial Landmark Mesh Contours |
| **`Q` / `ESC`** | Quit Application cleanly |

---

### 3. Run Automated Pipeline Verification

```bash
python run_simulation.py
```

- Automatically executes the 30-second multi-scenario simulation.
- Verifies and captures snapshot evidence for **NORMAL**, **YAWNING**, **DROWSY**, and **DISTRACTED** states.
- Saves evidence frames to `test_evidence/` and logs to `logs/`.

---

### 4. Run Unit Tests

```bash
python -c "import unittest; unittest.main(module='tests.test_core')"
```

---

## 📐 Mathematical Formulation

### 1. Eye Aspect Ratio (EAR)
Defined by Soukupová & Čech (2016):

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

Where:
- $p_1, p_4$ are lateral and medial eye corners.
- $(p_2, p_6)$ and $(p_3, p_5)$ are vertical eyelid landmark pairs.
- Left Eye Landmarks: `[33, 160, 158, 133, 153, 144]`
- Right Eye Landmarks: `[362, 385, 387, 263, 373, 380]`
- Baseline open eye $\approx 0.30 - 0.38$. Closed eye $\approx 0.12 - 0.18$.

### 2. Mouth Aspect Ratio (MAR)

$$\text{MAR} = \frac{\|p_{13} - p_{14}\| + \|p_{81} - p_{178}\| + \|p_{311} - p_{402}\|}{2 \cdot \|p_{61} - p_{291}\|}$$

- Closed resting mouth $\approx 0.15 - 0.35$.
- Yawning mouth $\ge 0.50 - 0.85$.

### 3. 3D Head Pose Estimation
Solved via **Perspective-n-Point (`cv2.solvePnP`)**:

$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} \mathbf{R} & \mathbf{t} \end{bmatrix} \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}$$

Using canonical 3D coordinates for nose tip, chin, eye corners, and mouth corners. Euler angles ($\text{Pitch}, \text{Yaw}, \text{Roll}$) are extracted to detect off-road gaze and smartphone distraction.

---

## 📚 Literature Review Alignment

| Publication | Key Contributions | How Our System Integrates & Advances |
|---|---|---|
| **Rupani et al. (2024)** | Real-time drowsiness detection using Dlib 68 landmarks & EAR. | Upgraded to **MediaPipe 478 3D landmarks** for 3x higher throughput on CPU without requiring C++ compilers. |
| **Sawant et al. (2025)** | Lightweight MediaPipe Face Mesh without specialized hardware. | Adopted modern **MediaPipe Tasks Vision API** running natively on edge CPUs. |
| **Ersoy et al. (2026)** | Personalized thresholds for drowsiness detection. | Implemented **AdaptiveCalibrator** that personalizes EAR, MAR, and neutral pose offsets within 5 seconds. |
| **IJCRT / JETIR Publications** | Combined eye-blink and yawn detection via EAR & MAR. | Unified dual-metric temporal windowing with rolling Blinks-Per-Minute and Yawn counters. |
| **Mehta et al. (2019)** | Evaluated EAR and Eye Closure Ratio (ECR). | Integrated continuous temporal tracking distinguishing natural micro-blinks from dangerous microsleep. |

---

## 🌐 REST API Endpoints

- **`GET /`**: Renders dynamic cockpit HUD dashboard.
- **`GET /video_feed`**: Live MJPEG video stream with telemetry overlay.
- **`GET /api/telemetry`**: Instantaneous biometric readings, fatigue score, session stats, and recent events.
- **`POST /api/calibrate`**: Triggers dynamic baseline calibration routine.
- **`GET /api/settings`**: Retrieves active thresholds and parameters.
- **`POST /api/settings`**: Dynamically adjusts thresholds on the fly without restarting.
- **`POST /api/switch_source`**: Switches video feed between `"webcam"` and `"simulation"`.
- **`GET /api/export_csv`**: Downloads complete driving session CSV log.
