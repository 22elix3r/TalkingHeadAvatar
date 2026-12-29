/**
 * Browser call controller binding DOM controls, WebAudio AudioWorklet playout,
 * single-client binary WebSocket transport, JPEG decoding, and honest diagnostics.
 *
 * No external assets, no microphone capture, no fabricated latency figures.
 */

import { PlayoutController, SAMPLE_RATE_HZ } from "/static/playout_core.js";

const STAGE_WIDTH = 1280;
const STAGE_HEIGHT = 720;

const el = {
  canvas: document.getElementById("avatar-canvas"),
  stageOverlay: document.getElementById("stage-overlay"),
  overlayTitle: document.getElementById("overlay-title"),
  overlayBody: document.getElementById("overlay-body"),
  overlayStartBtn: document.getElementById("overlay-start-btn"),
  livePill: document.getElementById("live-pill"),
  liveDot: document.getElementById("live-dot"),
  liveText: document.getElementById("live-text"),
  srStatus: document.getElementById("sr-status"),
  errorBanner: document.getElementById("error-banner"),
  errorMessage: document.getElementById("error-message"),
  errorRetryBtn: document.getElementById("error-retry-btn"),
  errorDismissBtn: document.getElementById("error-dismiss-btn"),
  callToggleBtn: document.getElementById("call-toggle-btn"),
  speechForm: document.getElementById("speech-form"),
  speechInput: document.getElementById("speech-input"),
  speakBtn: document.getElementById("speak-btn"),
  stopBtn: document.getElementById("stop-btn"),
  diagToggleBtn: document.getElementById("diag-toggle-btn"),
  diagDrawer: document.getElementById("diagnostics-drawer"),
  diagGrid: document.getElementById("diagnostics-grid"),
};

const ctx = el.canvas.getContext("2d", { alpha: false, desynchronized: true });
const controller = new PlayoutController();

const appState = {
  phase: "idle", // idle | connecting | starting | live | error | ending
  callAttemptId: 0,
  ws: null,
  audioCtx: null,
  workletNode: null,
  rafId: null,
  diagIntervalId: null,
  serverMetrics: null,
  closingByUser: false,
  diagnosticsOpen: false,
  sampleRateWarned: false,
};

function fmtMs(val, digits = 1) {
  return typeof val === "number" && Number.isFinite(val) ? `${val.toFixed(digits)} ms` : "—";
}

function fmtNum(val, digits = 0) {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "—";
}

function fmtInt(val) {
  return typeof val === "number" && Number.isFinite(val) ? String(Math.round(val)) : "—";
}

function announceStatus(message) {
  el.srStatus.textContent = message;
}

function showError(message, { recoverable = true } = {}) {
  el.errorMessage.textContent = message;
  el.errorBanner.hidden = false;
  el.errorRetryBtn.hidden = !recoverable;
  announceStatus(`Error: ${message}`);
}

function clearError() {
  el.errorBanner.hidden = true;
  el.errorMessage.textContent = "";
}

function clearCanvas() {
  ctx.fillStyle = "#0b0d11";
  ctx.fillRect(0, 0, el.canvas.width, el.canvas.height);
}

function updateControlsAndBadges() {
  const phase = appState.phase;
  const now = performance.now();
  const diag = controller.getDiagnostics(now);
  const isActiveCall = phase === "connecting" || phase === "starting" || phase === "live";
  const isLive = phase === "live";

  el.callToggleBtn.textContent = isActiveCall ? "End call" : "Start call";
  el.callToggleBtn.dataset.mode = isActiveCall ? "end" : "start";
  el.callToggleBtn.disabled = phase === "ending";
  el.callToggleBtn.setAttribute("aria-pressed", String(isActiveCall));
  el.errorRetryBtn.disabled = phase === "ending";

  el.speechInput.disabled = !isLive;
  el.speakBtn.disabled = !isLive || el.speechInput.value.trim().length === 0;
  el.stopBtn.disabled = !isLive;

  // Stage pre-call / starting overlay
  if (phase === "idle" || phase === "error") {
    el.stageOverlay.hidden = false;
    el.overlayTitle.textContent = phase === "error" ? "Call interrupted" : "Ready for local call";
    el.overlayBody.textContent =
      "Press Start call to initialize local audio playout and connect to the loopback session.";
    el.overlayStartBtn.hidden = false;
    el.overlayStartBtn.disabled = false;
  } else if (phase === "connecting" || phase === "starting") {
    el.stageOverlay.hidden = false;
    el.overlayTitle.textContent =
      phase === "connecting" ? "Connecting to local server…" : "Starting local avatar session…";
    el.overlayBody.textContent =
      "Loading providers on demand. You can press End call at any time to cancel.";
    el.overlayStartBtn.hidden = true;
  } else {
    el.stageOverlay.hidden = true;
  }

  // Truthful live indicator: never show live green dot on stale, idle, or errored video.
  let pillState = "idle";
  let pillLabel = "Idle";
  if (phase === "connecting") {
    pillState = "warn";
    pillLabel = "Connecting";
  } else if (phase === "starting") {
    pillState = "warn";
    pillLabel = "Starting";
  } else if (phase === "ending") {
    pillState = "idle";
    pillLabel = "Ending";
  } else if (phase === "error") {
    pillState = "error";
    pillLabel = "Error";
  } else if (phase === "live") {
    if (diag.terminalDecodeFailure) {
      pillState = "error";
      pillLabel = "Decode error";
    } else if (diag.awaitingServerEpoch) {
      pillState = "warn";
      pillLabel = "Switching";
    } else if (diag.videoStale) {
      pillState = "warn";
      pillLabel = "Stale video";
    } else if (diag.presentedFrames === 0) {
      pillState = "warn";
      pillLabel = "Priming";
    } else if (diag.lastPresentedListening === false) {
      pillState = "live";
      pillLabel = "Live · Speaking";
    } else {
      pillState = "live";
      pillLabel = "Live · Listening";
    }
  }

  el.livePill.dataset.state = pillState;
  el.liveText.textContent = pillLabel;
}

function renderDiagnostics() {
  if (!appState.diagnosticsOpen) {
    return;
  }
  const now = performance.now();
  const c = controller.getDiagnostics(now);
  const s = appState.serverMetrics;

  const rows = [
    ["Epoch", c.activeEpoch === null ? "—" : String(c.activeEpoch)],
    ["Presented PTS", c.lastPresentedPts === null ? "—" : `${c.lastPresentedPts} (${(c.lastPresentedPts / SAMPLE_RATE_HZ).toFixed(2)} s)`],
    ["Audio played", c.audioPlayedSample === null ? "—" : `${c.audioPlayedSample} smp`],
    ["Audio sample rate", c.audioSampleRateHz === null ? "—" : `${c.audioSampleRateHz} Hz`],
    ["Output latency", fmtMs(c.audioOutputLatencyMs)],
    ["Audio queue", `${fmtMs(c.audioQueuedMs)} (${fmtInt(c.audioQueuedSamples)} smp)`],
    ["Audio underruns", fmtInt(c.audioUnderruns)],
    ["Video queue", `${fmtInt(c.videoQueuedFrames)} frames`],
    ["Server in-flight", s ? `${s.in_flight_ticks} / ${s.max_unacked_ticks}` : "—"],
    ["A/V skew (last / p95)", `${fmtMs(c.avSkewLastMs)} / ${fmtMs(c.avSkewAbsP95Ms)}`],
    ["Decode (last / p95)", `${fmtMs(c.decodeLastMs)} / ${fmtMs(c.decodeP95Ms)}`],
    ["Present rate", c.renderFps === null ? "—" : `${fmtNum(c.renderFps, 1)} fps`],
    ["Clock drift", c.clockDriftPpm === null ? "—" : `${fmtNum(c.clockDriftPpm, 1)} ppm`],
    ["Frames rx / dec / shown", `${c.receivedTicks} / ${c.decodedFrames} / ${c.presentedFrames}`],
    ["Distinct frames", `${c.distinctFrameCount} (adj dup ${c.identicalAdjacentFrames})`],
    ["Drops (late / dup / ovf)", `${c.videoFramesDroppedLate} / ${c.videoFramesDroppedDuplicate} / ${c.videoQueueOverflowDrops}`],
    ["Fenced / decode errs", `${c.stalePacketsDropped} (aborted ${c.abortedInFlightDecodes}) / ${c.decodeErrors} (unacked ${c.failedUnackedDecodes})`],
    ["First paired speech", fmtMs(c.lastFirstPairedMs)],
    ["Interrupt local flush", fmtMs(c.lastLocalCutoffMs)],
    ["Epoch RTT / handover", `${fmtMs(c.lastServerEpochRttMs)} / ${fmtMs(c.lastHandoverGapMs)}`],
    ["Server send p95 / JPEG", s ? `${fmtMs(s.send_interval_p95_ms)} / ${s.mean_jpeg_bytes ? `${Math.round(s.mean_jpeg_bytes / 1024)} KB` : "—"}` : "—"],
  ];

  el.diagGrid.replaceChildren();
  for (const [label, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    el.diagGrid.append(dt, dd);
  }
}

function sendJson(payload) {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(JSON.stringify(payload));
  }
}

async function initAudioFromGesture() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is unavailable in this browser.");
  }
  const audioCtx = new AudioCtx({
    sampleRate: SAMPLE_RATE_HZ,
    latencyHint: "interactive",
  });
  await audioCtx.resume();
  if (audioCtx.state !== "running") {
    await audioCtx.close();
    throw new Error("Browser blocked audio playback. Click Start call again to allow audio.");
  }
  if (!audioCtx.audioWorklet) {
    await audioCtx.close();
    throw new Error("AudioWorklet is required for 48 kHz playout but is unavailable.");
  }

  await audioCtx.audioWorklet.addModule("/static/worklet_processor.js");
  const node = new AudioWorkletNode(audioCtx, "v3-playout-processor", {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [2],
  });
  node.connect(audioCtx.destination);

  node.port.onmessage = (event) => {
    const msg = event.data;
    const now = performance.now();
    if (!msg || typeof msg !== "object") {
      return;
    }
    if (msg.type === "status") {
      const outputLatency =
        typeof audioCtx.outputLatency === "number" && Number.isFinite(audioCtx.outputLatency)
          ? audioCtx.outputLatency
          : null;
      controller.onWorkletStatus(msg, now, outputLatency);
      if (
        !appState.sampleRateWarned &&
        msg.outputSampleRate &&
        msg.outputSampleRate !== SAMPLE_RATE_HZ
      ) {
        appState.sampleRateWarned = true;
        announceStatus(
          `Audio output running at ${msg.outputSampleRate} Hz (resampled from 48000 Hz).`
        );
      }
    } else if (msg.type === "flushed") {
      const evt = controller.onWorkletFlushed(msg, now);
      if (evt) {
        sendJson(evt);
      }
    } else if (msg.type === "first_speech") {
      controller.onWorkletFirstSpeech(msg, now);
    }
  };

  appState.audioCtx = audioCtx;
  appState.workletNode = node;
}

function handleTerminalPlayoutFailure(errRes) {
  if (appState.phase !== "live") {
    return;
  }
  const message =
    (errRes.error && errRes.error.message) ||
    "Video decoding failed for all unacknowledged frames. Press Retry to reconnect.";
  if (errRes.clientEvent) {
    sendJson(errRes.clientEvent);
  }
  showError(message, { recoverable: true });
  teardownCall({ nextPhase: "error", notifyServer: true });
}

function handleBinaryTick(arrayBuffer) {
  let result;
  try {
    result = controller.onBinaryPacket(arrayBuffer);
  } catch (err) {
    const errRes = controller.onDecodeError({
      message: err && typeof err.message === "string" ? err.message : "Malformed media packet",
    });
    if (errRes.terminal && errRes.newlyTerminal) {
      handleTerminalPlayoutFailure(errRes);
    } else {
      showError(`Malformed media packet: ${err.message}`, { recoverable: true });
    }
    return;
  }

  if (result.action !== "accept") {
    return;
  }

  const { packet, decodeGeneration, workletChunkMessage } = result;
  if (appState.workletNode) {
    appState.workletNode.port.postMessage(workletChunkMessage, [workletChunkMessage.pcmBuffer]);
  }

  const decodeStart = performance.now();
  const handleDecodeFailure = (err) => {
    const errRes = controller.onDecodeError({
      generation: decodeGeneration,
      epoch: packet.epoch,
      pts: packet.pts,
      message: err && typeof err.message === "string" ? err.message : "JPEG decode failed",
    });
    if (errRes.terminal && errRes.newlyTerminal) {
      handleTerminalPlayoutFailure(errRes);
    }
  };
  try {
    const blob = new Blob([packet.jpegBytes], { type: "image/jpeg" });
    createImageBitmap(blob).then(
      (bitmap) => {
        const decodeMs = Math.max(0, performance.now() - decodeStart);
        controller.onFrameDecoded({
          generation: decodeGeneration,
          epoch: packet.epoch,
          pts: packet.pts,
          listening: packet.listening,
          validSamples: packet.validSamples,
          bitmap,
          decodeMs,
        });
      },
      handleDecodeFailure,
    );
  } catch (err) {
    handleDecodeFailure(err);
  }
}

function startRenderLoop() {
  if (appState.rafId !== null) {
    return;
  }
  const step = () => {
    appState.rafId = window.requestAnimationFrame(step);
    const now = performance.now();
    const render = controller.selectFrameForRender(now);
    if (render) {
      try {
        ctx.drawImage(render.frame.bitmap, 0, 0, el.canvas.width, el.canvas.height);
      } finally {
        controller.disposeBitmap(render.frame.bitmap);
      }
      if (render.ackMessage) {
        sendJson(render.ackMessage);
      }
      for (const evt of render.clientEvents) {
        sendJson(evt);
      }
    }
    updateControlsAndBadges();
  };
  appState.rafId = window.requestAnimationFrame(step);
}

function stopRenderLoop() {
  if (appState.rafId !== null) {
    window.cancelAnimationFrame(appState.rafId);
    appState.rafId = null;
  }
}

async function inspectConnectionFailureReason() {
  try {
    const resp = await fetch("/api/status", { cache: "no-store" });
    if (resp.ok) {
      const data = await resp.json();
      if (data && data.busy) {
        return "Another browser tab is already connected to this local call. Close the other tab and retry.";
      }
    }
  } catch {
    return "Cannot reach the local v3.live_browser server. Verify it is running on loopback.";
  }
  return "WebSocket connection closed unexpectedly.";
}

async function teardownCall({ nextPhase = "idle", notifyServer = true } = {}) {
  appState.callAttemptId += 1;
  appState.phase = "ending";
  appState.closingByUser = notifyServer;
  updateControlsAndBadges();

  stopRenderLoop();
  if (appState.diagIntervalId !== null) {
    window.clearInterval(appState.diagIntervalId);
    appState.diagIntervalId = null;
  }

  if (appState.workletNode) {
    try {
      appState.workletNode.port.postMessage({
        type: "flush",
        seq: 0,
        fencedUpToEpoch: (controller.activeEpoch ?? 0) + 1,
      });
      appState.workletNode.disconnect();
    } catch {
      // ignore teardown errors
    }
    appState.workletNode = null;
  }

  if (appState.ws) {
    const ws = appState.ws;
    appState.ws = null;
    try {
      if (notifyServer && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "end" }));
      }
      ws.close(1000, "call ended");
    } catch {
      // ignore close errors
    }
  }

  controller.resetAll();

  if (appState.audioCtx) {
    try {
      await appState.audioCtx.close();
    } catch {
      // ignore close errors
    }
    appState.audioCtx = null;
  }

  appState.serverMetrics = null;
  appState.sampleRateWarned = false;
  clearCanvas();
  appState.phase = nextPhase;
  appState.closingByUser = false;
  updateControlsAndBadges();
  renderDiagnostics();
}

async function startCall() {
  if (appState.phase !== "idle" && appState.phase !== "error") {
    return;
  }
  const attemptId = ++appState.callAttemptId;
  clearError();
  appState.phase = "connecting";
  updateControlsAndBadges();
  announceStatus("Initializing local audio and connecting.");

  try {
    await initAudioFromGesture();
  } catch (err) {
    if (appState.callAttemptId !== attemptId) {
      return;
    }
    appState.phase = "error";
    showError(err.message || "Audio initialization failed.", { recoverable: true });
    updateControlsAndBadges();
    return;
  }

  if (appState.callAttemptId !== attemptId) {
    if (appState.audioCtx) {
      try {
        await appState.audioCtx.close();
      } catch {
        // ignore
      }
      appState.audioCtx = null;
      appState.workletNode = null;
    }
    return;
  }

  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${wsProto}//${window.location.host}/ws`);
  ws.binaryType = "arraybuffer";
  appState.ws = ws;

  ws.onopen = () => {
    if (appState.ws !== ws) {
      return;
    }
    appState.phase = "starting";
    updateControlsAndBadges();
    sendJson({ type: "start" });
  };

  ws.onmessage = (event) => {
    if (appState.ws !== ws) {
      return;
    }
    if (event.data instanceof ArrayBuffer) {
      handleBinaryTick(event.data);
      return;
    }
    if (typeof event.data !== "string") {
      return;
    }
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }

    const now = performance.now();
    if (msg.type === "status" && msg.state === "starting") {
      appState.phase = "starting";
      updateControlsAndBadges();
    } else if (msg.type === "started") {
      const { setEpochMessage } = controller.onSessionStarted({
        sessionId: msg.session_id,
        epoch: msg.epoch ?? 0,
        maxUnackedTicks: msg.max_unacked_ticks ?? 6,
      });
      if (appState.workletNode) {
        appState.workletNode.port.postMessage(setEpochMessage);
      }
      appState.phase = "live";
      startRenderLoop();
      if (appState.diagIntervalId === null) {
        appState.diagIntervalId = window.setInterval(renderDiagnostics, 250);
      }
      updateControlsAndBadges();
      announceStatus("Call connected.");
      el.speechInput.focus();
    } else if (msg.type === "epoch") {
      const res = controller.onServerEpoch({
        epoch: msg.epoch,
        reason: msg.reason,
        clientSeq: msg.client_seq ?? 0,
        nowMonoMs: now,
      });
      if (res.accepted && res.setEpochMessage && appState.workletNode) {
        appState.workletNode.port.postMessage(res.setEpochMessage);
      }
      updateControlsAndBadges();
    } else if (msg.type === "telemetry") {
      appState.serverMetrics = msg.metrics || null;
      renderDiagnostics();
    } else if (msg.type === "ended") {
      if (appState.phase !== "ending") {
        teardownCall({ nextPhase: "idle", notifyServer: false });
      }
    } else if (msg.type === "error") {
      const errMsg = msg.message || "Local session reported an error.";
      showError(errMsg, { recoverable: msg.recoverable !== false });
      if (msg.stage === "start" || msg.code === "provider_unavailable" || msg.code === "provider_error") {
        teardownCall({ nextPhase: "error", notifyServer: false });
      }
    }
  };

  ws.onerror = () => {
    // Detailed reason is inspected in onclose to avoid duplicate error flashes.
  };

  ws.onclose = async () => {
    if (appState.ws !== ws) {
      return;
    }
    const wasUserClose = appState.closingByUser;
    const prevPhase = appState.phase;
    if (!wasUserClose && prevPhase !== "error") {
      const reason = await inspectConnectionFailureReason();
      await teardownCall({ nextPhase: "error", notifyServer: false });
      showError(reason, { recoverable: true });
    } else if (prevPhase !== "idle" && prevPhase !== "error") {
      await teardownCall({ nextPhase: "idle", notifyServer: false });
    }
  };
}

function triggerImmediateStop() {
  if (appState.phase !== "live") {
    return;
  }
  const now = performance.now();
  const { clientSeq, flushMessage } = controller.beginLocalTransition({
    reason: "interrupt",
    nowMonoMs: now,
  });
  if (appState.workletNode) {
    appState.workletNode.port.postMessage(flushMessage);
  }
  sendJson({ type: "interrupt", client_seq: clientSeq });
  updateControlsAndBadges();
  announceStatus("Stopped speaking.");
}

function triggerSpeak(text) {
  if (appState.phase !== "live") {
    return;
  }
  const trimmed = text.trim();
  if (!trimmed) {
    return;
  }
  clearError();
  const now = performance.now();
  const { clientSeq, flushMessage } = controller.beginLocalTransition({
    reason: "speak",
    nowMonoMs: now,
  });
  if (appState.workletNode) {
    appState.workletNode.port.postMessage(flushMessage);
  }
  sendJson({ type: "speak", text: trimmed, client_seq: clientSeq });
  el.speechInput.value = "";
  updateControlsAndBadges();
  announceStatus("Speaking line.");
}

// Event bindings
el.overlayStartBtn.addEventListener("click", () => {
  startCall();
});

el.callToggleBtn.addEventListener("click", () => {
  if (appState.phase === "idle" || appState.phase === "error") {
    startCall();
  } else {
    teardownCall({ nextPhase: "idle", notifyServer: true });
    announceStatus("Call ended.");
  }
});

el.speechInput.addEventListener("input", () => {
  updateControlsAndBadges();
});

el.speechForm.addEventListener("submit", (event) => {
  event.preventDefault();
  triggerSpeak(el.speechInput.value);
});

el.stopBtn.addEventListener("click", () => {
  triggerImmediateStop();
});

el.errorRetryBtn.addEventListener("click", () => {
  clearError();
  startCall();
});

el.errorDismissBtn.addEventListener("click", () => {
  clearError();
});

el.diagToggleBtn.addEventListener("click", () => {
  appState.diagnosticsOpen = !appState.diagnosticsOpen;
  el.diagDrawer.hidden = !appState.diagnosticsOpen;
  el.diagToggleBtn.setAttribute("aria-expanded", String(appState.diagnosticsOpen));
  renderDiagnostics();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && appState.phase === "live") {
    event.preventDefault();
    triggerImmediateStop();
  }
});

window.addEventListener("beforeunload", () => {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    try {
      appState.ws.close(1000, "page unload");
    } catch {
      // ignore
    }
  }
});

el.canvas.width = STAGE_WIDTH;
el.canvas.height = STAGE_HEIGHT;
clearCanvas();
updateControlsAndBadges();
