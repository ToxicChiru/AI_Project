/**
 * SENTINEL DRIVE™ — Telematics & Cockpit Controller
 * Handles real-time biometric telemetry, Chart.js oscilloscope streaming,
 * dynamic radial gauges, guided calibration, and Web Audio synthesis.
 */

let streamChart = null;
let soundEnabled = true;
let audioContext = null;
let lastSirenTime = 0;
let initialConfigLoaded = false;
let activePreset = "standard";

document.addEventListener("DOMContentLoaded", () => {
  initOscilloscope();
  initSoundControls();
  startTelemetryWorker();
  setInterval(refreshClock, 1000);
});

// Cabin Clock
function refreshClock() {
  const now = new Date();
  const timeStr = now.toTimeString().split(" ")[0];
  const el = document.getElementById("cabin-clock");
  if (el) el.innerText = timeStr;
}

// Sound Controller & Web Audio Synthesizer
function initSoundControls() {
  const btn = document.getElementById("btn-sound-toggle");
  btn.addEventListener("click", () => {
    soundEnabled = !soundEnabled;
    const icon = document.getElementById("sound-icon");
    icon.innerText = soundEnabled ? "🔊" : "🔇";
    btn.classList.toggle("muted", !soundEnabled);
  });
}

function playAcousticAlert(level) {
  if (!soundEnabled) return;
  const now = Date.now();
  if (now - lastSirenTime < 1300) return; // Anti-jitter cooldown
  lastSirenTime = now;

  try {
    if (!audioContext) {
      audioContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioContext.state === "suspended") {
      audioContext.resume();
    }

    const osc = audioContext.createOscillator();
    const gain = audioContext.createGain();
    osc.connect(gain);
    gain.connect(audioContext.destination);

    if (level === "CRITICAL") {
      // Rapid urgent frequency sweep
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(1050, audioContext.currentTime);
      osc.frequency.linearRampToValueAtTime(1450, audioContext.currentTime + 0.18);
      osc.frequency.linearRampToValueAtTime(950, audioContext.currentTime + 0.35);
      gain.gain.setValueAtTime(0.25, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.38);
      osc.start();
      osc.stop(audioContext.currentTime + 0.38);
    } else if (level === "WARNING") {
      // Double attention buzz
      osc.type = "square";
      osc.frequency.setValueAtTime(740, audioContext.currentTime);
      gain.gain.setValueAtTime(0.18, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.22);
      osc.start();
      osc.stop(audioContext.currentTime + 0.22);
    } else if (level === "CAUTION") {
      // Soft chime
      osc.type = "sine";
      osc.frequency.setValueAtTime(540, audioContext.currentTime);
      gain.gain.setValueAtTime(0.12, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.20);
      osc.start();
      osc.stop(audioContext.currentTime + 0.20);
    }
  } catch (err) {
    console.debug("Web Audio notice:", err);
  }
}

// Chart.js Oscilloscope Stream
function initOscilloscope() {
  const ctx = document.getElementById("telemetryStreamChart").getContext("2d");
  const maxSamples = 35;
  const labels = Array(maxSamples).fill("");
  const zeroStream = Array(maxSamples).fill(0.0);

  streamChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "EAR",
          data: [...zeroStream],
          borderColor: "#00f2fe",
          backgroundColor: "rgba(0, 242, 254, 0.08)",
          borderWidth: 2,
          tension: 0.35,
          pointRadius: 0,
          fill: true
        },
        {
          label: "EAR Threshold",
          data: Array(maxSamples).fill(0.25),
          borderColor: "rgba(255, 59, 86, 0.8)",
          borderWidth: 1.5,
          borderDash: [5, 4],
          pointRadius: 0,
          fill: false
        },
        {
          label: "MAR",
          data: [...zeroStream],
          borderColor: "#ffb300",
          backgroundColor: "rgba(255, 179, 0, 0.08)",
          borderWidth: 2,
          tension: 0.35,
          pointRadius: 0,
          fill: true
        },
        {
          label: "MAR Threshold",
          data: Array(maxSamples).fill(0.48),
          borderColor: "rgba(255, 140, 0, 0.8)",
          borderWidth: 1.5,
          borderDash: [5, 4],
          pointRadius: 0,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: { display: false },
        y: {
          min: 0.0,
          max: 0.85,
          grid: { color: "rgba(255, 255, 255, 0.05)" },
          ticks: { color: "#64748b", font: { family: "SF Mono, monospace", size: 10 } }
        }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });
}

function updateOscilloscope(ear, earThresh, mar, marThresh) {
  if (!streamChart) return;
  const d = streamChart.data;

  d.datasets[0].data.shift();
  d.datasets[0].data.push(ear);

  d.datasets[1].data.shift();
  d.datasets[1].data.push(earThresh);

  d.datasets[2].data.shift();
  d.datasets[2].data.push(mar);

  d.datasets[3].data.shift();
  d.datasets[3].data.push(marThresh);

  streamChart.update();
}

// Telemetry Polling Loop
async function startTelemetryWorker() {
  while (true) {
    try {
      const res = await fetch("/api/telemetry");
      if (res.ok) {
        const payload = await res.json();
        updateCockpitState(payload);
      }
    } catch (e) {
      console.debug("Telemetry fetch wait:", e);
    }
    await new Promise(resolve => setTimeout(resolve, 150)); // ~7 Hz polling
  }
}

// Main Cockpit UI Synchronizer
function updateCockpitState(data) {
  // 1. Header Display
  const fpsEl = document.getElementById("fps-display");
  if (fpsEl) fpsEl.innerText = data.fps ? data.fps.toFixed(1) : "--";

  // 2. Master System Status Pill
  const statusPill = document.getElementById("master-status-pill");
  const statusMsg = document.getElementById("master-status-msg");
  const videoHudTag = document.getElementById("video-hud-tag");
  const videoHudLabel = document.getElementById("video-hud-label");

  statusPill.className = "system-status-pill";
  if (data.alert_level === "CRITICAL") {
    statusPill.classList.add("status-critical");
    statusMsg.innerText = `CRITICAL: ${data.alert_message.toUpperCase()}`;
    if (videoHudTag) {
      videoHudTag.style.borderColor = "var(--accent-crimson)";
      videoHudTag.style.color = "var(--accent-crimson)";
      videoHudLabel.innerText = "CRITICAL: WAKE UP!";
    }
    playAcousticAlert("CRITICAL");
  } else if (data.alert_level === "WARNING") {
    statusPill.classList.add("status-warning");
    statusMsg.innerText = `WARNING: ${data.alert_message.toUpperCase()}`;
    if (videoHudTag) {
      videoHudTag.style.borderColor = "#ff7b00";
      videoHudTag.style.color = "#ffaa44";
      videoHudLabel.innerText = "WARNING: KEEP EYES ON ROAD";
    }
    playAcousticAlert("WARNING");
  } else if (data.alert_level === "CAUTION") {
    statusPill.classList.add("status-caution");
    statusMsg.innerText = `ADVISORY: ${data.alert_message.toUpperCase()}`;
    if (videoHudTag) {
      videoHudTag.style.borderColor = "var(--accent-amber)";
      videoHudTag.style.color = "var(--accent-amber)";
      videoHudLabel.innerText = "ADVISORY: YAWNING / TIRED";
    }
    playAcousticAlert("CAUTION");
  } else {
    statusPill.classList.add("status-safe");
    statusMsg.innerText = "DRIVER FOCUSED • ALL SYSTEMS NOMINAL";
    if (videoHudTag) {
      videoHudTag.style.borderColor = "var(--accent-emerald)";
      videoHudTag.style.color = "var(--accent-emerald)";
      videoHudLabel.innerText = "MONITORING ACTIVE: FOCUSED";
    }
  }

  // 3. Attention Gauge (SVG Ring & Fatigue details)
  const score = Math.round(data.attention_score);
  const ring = document.getElementById("ring-attention");
  const scoreText = document.getElementById("score-attention");
  const fatigueBadge = document.getElementById("fatigue-badge");

  if (scoreText) scoreText.innerText = score;
  if (ring) {
    const circumference = 264;
    const offset = circumference * (1 - Math.max(0, Math.min(100, score)) / 100);
    ring.style.strokeDashoffset = offset;

    if (score >= 80) {
      ring.style.stroke = "var(--accent-emerald)";
      fatigueBadge.innerText = "OPTIMAL";
      fatigueBadge.style.color = "var(--accent-emerald)";
      fatigueBadge.style.borderColor = "var(--accent-emerald)";
    } else if (score >= 50) {
      ring.style.stroke = "var(--accent-amber)";
      fatigueBadge.innerText = "ELEVATED";
      fatigueBadge.style.color = "var(--accent-amber)";
      fatigueBadge.style.borderColor = "var(--accent-amber)";
    } else {
      ring.style.stroke = "var(--accent-crimson)";
      fatigueBadge.innerText = "CRITICAL";
      fatigueBadge.style.color = "var(--accent-crimson)";
      fatigueBadge.style.borderColor = "var(--accent-crimson)";
    }
  }

  document.getElementById("val-fatigue-pct").innerText = Math.round(data.fatigue_score) + "%";
  document.getElementById("val-microsleep-risk").innerText = data.eye_closed_sec > 0.8 ? "HIGH" : (data.eye_closed_sec > 0.3 ? "MODERATE" : "LOW");
  
  const stats = data.session_stats || {};
  document.getElementById("val-safety-grade").innerText = stats.safety_rating ? stats.safety_rating.split(" ")[0] : "A+";

  // 4. Ocular Vigilance (EAR)
  document.getElementById("ear-readout").innerText = data.ear.toFixed(3);
  document.getElementById("ear-thresh-readout").innerText = `/ ${data.ear_threshold.toFixed(3)} ref`;
  const earFillPct = Math.min(100, Math.max(0, (data.ear / 0.45) * 100));
  document.getElementById("bar-ear-fill").style.width = earFillPct + "%";
  
  // Align threshold pin
  const earThreshPct = Math.min(100, Math.max(0, (data.ear_threshold / 0.45) * 100));
  document.getElementById("pin-ear").style.left = earThreshPct + "%";

  const earPill = document.getElementById("ear-state-pill");
  if (data.ear < data.ear_threshold) {
    earPill.innerText = "EYES CLOSED";
    earPill.style.color = "var(--accent-crimson)";
    earPill.style.borderColor = "var(--accent-crimson)";
  } else {
    earPill.innerText = "EYES OPEN";
    earPill.style.color = "var(--accent-cyan)";
    earPill.style.borderColor = "var(--accent-cyan)";
  }

  document.getElementById("stat-total-blinks").innerText = data.total_blinks;
  document.getElementById("stat-blink-bpm").innerText = Math.round(data.blink_rate_bpm);
  document.getElementById("stat-closure-sec").innerText = data.eye_closed_sec.toFixed(1) + "s";

  // 5. Oral Respiration (MAR)
  document.getElementById("mar-readout").innerText = data.mar.toFixed(3);
  document.getElementById("mar-thresh-readout").innerText = `/ ${data.mar_threshold.toFixed(3)} ref`;
  const marFillPct = Math.min(100, Math.max(0, (data.mar / 0.90) * 100));
  document.getElementById("bar-mar-fill").style.width = marFillPct + "%";

  const marThreshPct = Math.min(100, Math.max(0, (data.mar_threshold / 0.90) * 100));
  document.getElementById("pin-mar").style.left = marThreshPct + "%";

  const marPill = document.getElementById("mar-state-pill");
  if (data.mar > data.mar_threshold) {
    marPill.innerText = "YAWN ACTIVE";
    marPill.style.color = "var(--accent-amber)";
    marPill.style.borderColor = "var(--accent-amber)";
  } else {
    marPill.innerText = "NORMAL";
    marPill.style.color = "var(--accent-emerald)";
    marPill.style.borderColor = "var(--accent-emerald)";
  }

  document.getElementById("stat-total-yawns").innerText = data.total_yawns;
  document.getElementById("stat-yawn-sec").innerText = data.mouth_open_sec.toFixed(1) + "s";
  document.getElementById("stat-yawn-episode").innerText = data.total_yawns > 2 ? "FREQUENT" : (data.total_yawns > 0 ? "RECORDED" : "NONE");

  // 6. Gaze & Head Orientation (Pose)
  document.getElementById("pose-yaw-display").innerText = `${data.yaw > 0 ? "+" : ""}${Math.round(data.yaw)}°`;
  document.getElementById("pose-pitch-display").innerText = `${data.pitch > 0 ? "+" : ""}${Math.round(data.pitch)}°`;
  document.getElementById("pose-roll-display").innerText = `${data.roll > 0 ? "+" : ""}${Math.round(data.roll)}°`;

  const posePill = document.getElementById("pose-state-pill");
  if (Math.abs(data.yaw) > data.settings?.yaw_distraction_deg) {
    posePill.innerText = data.yaw > 0 ? "OFF-ROAD LEFT" : "OFF-ROAD RIGHT";
    posePill.style.color = "var(--accent-amber)";
    posePill.style.borderColor = "var(--accent-amber)";
  } else if (data.pitch < -data.settings?.pitch_distraction_down) {
    posePill.innerText = "LOOKING DOWN (PHONE)";
    posePill.style.color = "var(--accent-crimson)";
    posePill.style.borderColor = "var(--accent-crimson)";
  } else {
    posePill.innerText = "ROAD FOCUSED";
    posePill.style.color = "var(--accent-emerald)";
    posePill.style.borderColor = "var(--accent-emerald)";
  }

  document.getElementById("stat-offroad-sec").innerText = data.distracted_sec.toFixed(1) + "s";
  document.getElementById("stat-total-distractions").innerText = data.total_distraction_incidents;

  // 6.5 Deep Neural Classifier Telemetry
  if (data.neural_confidence !== undefined) {
    const confVal = (data.neural_confidence * 100).toFixed(1) + "%";
    const confEl = document.getElementById("lbl-neural-conf");
    if (confEl) confEl.innerText = confVal;
  }

  const predEl = document.getElementById("lbl-neural-pred");
  if (predEl && data.neural_pred) {
    predEl.innerText = data.neural_pred;
    if (data.neural_pred === "NORMAL") {
      predEl.style.color = "var(--accent-emerald)";
    } else if (data.neural_pred === "DROWSY" || data.neural_pred === "FATIGUED") {
      predEl.style.color = "var(--accent-crimson)";
    } else if (data.neural_pred === "YAWNING") {
      predEl.style.color = "var(--accent-amber)";
    } else if (data.neural_pred === "DISTRACTED") {
      predEl.style.color = "var(--accent-orange)";
    }
  }

  if (data.neural_probabilities) {
    const probs = data.neural_probabilities;
    const classes = [
      { key: "NORMAL", barId: "prob-bar-normal", pctId: "prob-pct-normal" },
      { key: "DROWSY", barId: "prob-bar-drowsy", pctId: "prob-pct-drowsy" },
      { key: "YAWNING", barId: "prob-bar-yawning", pctId: "prob-pct-yawning" },
      { key: "DISTRACTED", barId: "prob-bar-distracted", pctId: "prob-pct-distracted" },
      { key: "FATIGUED", barId: "prob-bar-fatigued", pctId: "prob-pct-fatigued" }
    ];

    for (const item of classes) {
      const p = probs[item.key] !== undefined ? probs[item.key] : 0.0;
      const pct = Math.round(p * 100);
      const bEl = document.getElementById(item.barId);
      const tEl = document.getElementById(item.pctId);
      if (bEl) bEl.style.width = pct + "%";
      if (tEl) tEl.innerText = pct + "%";
    }
  }

  // 7. Dynamic Calibration Modal
  const calib = data.calibration || {};
  const modal = document.getElementById("calib-modal");
  if (calib.is_calibrating) {
    modal.style.display = "flex";
    const pct = Math.round(calib.progress * 100);
    document.getElementById("calib-progress-bar").style.width = pct + "%";
    document.getElementById("calib-pct-text").innerText = pct + "%";
    const remain = Math.max(0, 5.0 - calib.progress * 5.0);
    document.getElementById("calib-time-left").innerText = remain.toFixed(1) + "s";
  } else {
    modal.style.display = "none";
  }

  if (calib.is_calibrated) {
    document.getElementById("lbl-base-ear").innerText = calib.baseline_ear.toFixed(3);
    document.getElementById("lbl-base-mar").innerText = calib.baseline_mar.toFixed(3);
    document.getElementById("lbl-base-pitch").innerText = `${calib.offset_pitch > 0 ? "+" : ""}${calib.offset_pitch.toFixed(1)}°`;
    document.getElementById("lbl-base-yaw").innerText = `${calib.offset_yaw > 0 ? "+" : ""}${calib.offset_yaw.toFixed(1)}°`;
  }

  // 8. Session Timer
  document.getElementById("stat-session-time").innerText = stats.session_duration || "00:00:00";

  // 9. Update Oscilloscope
  updateOscilloscope(data.ear, data.ear_threshold, data.mar, data.mar_threshold);

  // 10. Initial Slider Sync (runs once on page boot)
  if (!initialConfigLoaded && data.settings) {
    initialConfigLoaded = true;
    document.getElementById("sl-ear").value = data.settings.ear_threshold;
    document.getElementById("disp-slider-ear").innerText = data.settings.ear_threshold.toFixed(2);
    document.getElementById("sl-mar").value = data.settings.mar_threshold;
    document.getElementById("disp-slider-mar").innerText = data.settings.mar_threshold.toFixed(2);
    document.getElementById("sl-drowsy").value = data.settings.drowsy_duration_sec;
    document.getElementById("disp-slider-drowsy").innerText = data.settings.drowsy_duration_sec.toFixed(1) + "s";
    document.getElementById("sl-distract").value = data.settings.distraction_duration_sec;
    document.getElementById("disp-slider-distract").innerText = data.settings.distraction_duration_sec.toFixed(1) + "s";
    document.getElementById("sl-yaw").value = data.settings.yaw_distraction_deg;
    document.getElementById("disp-slider-yaw").innerText = Math.round(data.settings.yaw_distraction_deg) + "°";
    document.getElementById("chk-night-clahe").checked = data.settings.enable_clahe;
    document.getElementById("chk-audio-alert").checked = data.settings.audio_alerts_enabled;
  }

  // 11. Event Log Table
  renderTelemetryTable(data.recent_events || []);
}

function renderTelemetryTable(events) {
  const tbody = document.getElementById("telemetry-table-rows");
  if (!events || events.length === 0) {
    tbody.innerHTML = '<tr><td colspan="4" class="no-records-cell">Sensors active. No safety events recorded in current window.</td></tr>';
    return;
  }

  let html = "";
  for (const ev of events) {
    const sev = ev.severity || "CAUTION";
    html += `
      <tr>
        <td style="font-family: monospace; color: var(--text-muted);">${ev.time_str}</td>
        <td><strong>${ev.event}</strong></td>
        <td><span class="sev-badge ${sev}">${sev}</span></td>
        <td>${ev.message}</td>
      </tr>
    `;
  }
  tbody.innerHTML = html;
}

// User Actions
async function requestCalibration() {
  try {
    await fetch("/api/calibrate", { method: "POST" });
  } catch (err) {
    console.error("Calibration request error:", err);
  }
}

async function setVideoSource(source) {
  document.getElementById("btn-feed-webcam").classList.toggle("active", source === "webcam");
  document.getElementById("btn-feed-sim").classList.toggle("active", source === "simulation");
  document.getElementById("source-badge").innerText = source === "webcam" ? "LIVE WEBCAM" : "AI SIMULATION";

  try {
    await fetch("/api/switch_source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_type: source, camera_index: 0 })
    });
  } catch (err) {
    console.error("Failed to switch video source:", err);
  }
}

function applyPreset(name) {
  activePreset = name;
  document.getElementById("btn-preset-standard").classList.toggle("active", name === "standard");
  document.getElementById("btn-preset-fleet").classList.toggle("active", name === "fleet");
  document.getElementById("btn-preset-cruise").classList.toggle("active", name === "cruise");

  let p = {};
  if (name === "standard") {
    p = { ear_threshold: 0.25, mar_threshold: 0.48, drowsy_duration_sec: 1.5, distraction_duration_sec: 1.8, yaw_distraction_deg: 16 };
  } else if (name === "fleet") {
    // Stricter commercial trucking thresholds
    p = { ear_threshold: 0.27, mar_threshold: 0.45, drowsy_duration_sec: 1.2, distraction_duration_sec: 1.5, yaw_distraction_deg: 14 };
  } else if (name === "cruise") {
    // Relaxed highway cruise
    p = { ear_threshold: 0.23, mar_threshold: 0.52, drowsy_duration_sec: 1.8, distraction_duration_sec: 2.2, yaw_distraction_deg: 20 };
  }

  // Update UI sliders
  document.getElementById("sl-ear").value = p.ear_threshold;
  document.getElementById("disp-slider-ear").innerText = p.ear_threshold.toFixed(2);
  document.getElementById("sl-mar").value = p.mar_threshold;
  document.getElementById("disp-slider-mar").innerText = p.mar_threshold.toFixed(2);
  document.getElementById("sl-drowsy").value = p.drowsy_duration_sec;
  document.getElementById("disp-slider-drowsy").innerText = p.drowsy_duration_sec.toFixed(1) + "s";
  document.getElementById("sl-distract").value = p.distraction_duration_sec;
  document.getElementById("disp-slider-distract").innerText = p.distraction_duration_sec.toFixed(1) + "s";
  document.getElementById("sl-yaw").value = p.yaw_distraction_deg;
  document.getElementById("disp-slider-yaw").innerText = Math.round(p.yaw_distraction_deg) + "°";

  syncSettings();
}

let syncDebounceTimer = null;
function syncSettings() {
  const ear = parseFloat(document.getElementById("sl-ear").value);
  const mar = parseFloat(document.getElementById("sl-mar").value);
  const drowsy = parseFloat(document.getElementById("sl-drowsy").value);
  const distract = parseFloat(document.getElementById("sl-distract").value);
  const yaw = parseFloat(document.getElementById("sl-yaw").value);
  const clahe = document.getElementById("chk-night-clahe").checked;
  const audio = document.getElementById("chk-audio-alert").checked;

  document.getElementById("disp-slider-ear").innerText = ear.toFixed(2);
  document.getElementById("disp-slider-mar").innerText = mar.toFixed(2);
  document.getElementById("disp-slider-drowsy").innerText = drowsy.toFixed(1) + "s";
  document.getElementById("disp-slider-distract").innerText = distract.toFixed(1) + "s";
  document.getElementById("disp-slider-yaw").innerText = Math.round(yaw) + "°";

  clearTimeout(syncDebounceTimer);
  syncDebounceTimer = setTimeout(async () => {
    try {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ear_threshold: ear,
          mar_threshold: mar,
          drowsy_duration_sec: drowsy,
          distraction_duration_sec: distract,
          yaw_distraction_deg: yaw,
          enable_clahe: clahe,
          audio_alerts_enabled: audio
        })
      });
    } catch (err) {
      console.error("Settings sync error:", err);
    }
  }, 200);
}

function onStreamError() {
  console.debug("Video stream retry in 2s...");
  setTimeout(() => {
    const img = document.getElementById("stream-img");
    if (img) img.src = "/video_feed?t=" + Date.now();
  }, 2000);
}
