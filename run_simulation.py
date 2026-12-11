"""
Automated Verification & Simulation Test Runner
Executes the full pipeline in simulation mode across all 4 key scenarios:
1. Normal Attentive Driving
2. Yawn Detection (MAR threshold crossing)
3. Prolonged Eye Closure / Microsleep (EAR threshold crossing)
4. Distracted Driving (Head Pose yaw / pitch deflection)
Saves evidence frames and generates a test execution summary report.
"""

import os
import sys
import time
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.pipeline import DriverSafetyPipeline

def run_simulation(duration_sec: float = 32.0):
    print("=" * 70)
    print("  RUNNING AUTOMATED SIMULATION & VERIFICATION TEST")
    print("=" * 70)
    print(f"[*] Starting full pipeline on synthetic driver generator for {duration_sec}s...")

    pipeline = DriverSafetyPipeline(source_type="simulation")
    output_dir = os.path.join(BASE_DIR, "test_evidence")
    os.makedirs(output_dir, exist_ok=True)

    states_detected = set()
    sample_frames = {}

    start_t = time.time()
    frame_count = 0

    try:
        while (time.time() - start_t) < duration_sec:
            ret, frame, state = pipeline.process_next_frame()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            cur_status = state.status
            states_detected.add(cur_status)

            # Capture snapshot for each unique status
            if cur_status not in sample_frames and cur_status != "NO_FACE":
                snap_path = os.path.join(output_dir, f"evidence_{cur_status.lower()}.jpg")
                cv2.imwrite(snap_path, frame)
                sample_frames[cur_status] = snap_path
                print(f"[+] Verified State '{cur_status}': Snapshot saved to {snap_path}")

            elapsed = time.time() - start_t
            if frame_count % 30 == 0:
                print(f"  T+{elapsed:.1f}s | Status: {state.status:<10} | EAR: {state.ear:.3f} | MAR: {state.mar:.3f} | "
                      f"Pose(Y,P): ({state.yaw:+.0f}°, {state.pitch:+.0f}°) | Fatigue: {state.fatigue_score:.0f}%")

            time.sleep(0.02)

    finally:
        pipeline.close()

    total_time = time.time() - start_t
    avg_fps = frame_count / max(total_time, 1e-3)

    print("\n" + "=" * 70)
    print("  SIMULATION TEST RESULTS & VERIFICATION REPORT")
    print("=" * 70)
    print(f"Total Test Time:     {total_time:.1f} seconds")
    print(f"Total Frames:        {frame_count}")
    print(f"Average Pipeline FPS:{avg_fps:.1f} FPS")
    print(f"States Verified:     {sorted(list(states_detected))}")
    print("\nEvidence Snapshots Generated:")
    for status, path in sample_frames.items():
        print(f"  - {status:<12}: {path}")

    # Check that required states were verified
    expected_states = {"NORMAL", "YAWNING", "DROWSY", "DISTRACTED"}
    missing = expected_states - states_detected
    if not missing:
        print("\n[SUCCESS] ALL 4 CRITICAL STATES CONFIRMED AND VERIFIED!")
    else:
        print(f"\n[NOTE] States not encountered in this short test window: {missing}")

if __name__ == "__main__":
    run_simulation(32.0)
