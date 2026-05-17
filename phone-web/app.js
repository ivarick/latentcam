const video = document.getElementById("camera");
const hud = document.getElementById("hud");
const ctx = hud.getContext("2d");
const sampler = document.getElementById("sampler");
const samplerCtx = sampler.getContext("2d", { alpha: false });
const stage = document.querySelector(".stage");
const cameraButton = document.getElementById("cameraButton");
const statusEl = document.getElementById("status");
const coherenceEl = document.getElementById("coherence");
const deviceEl = document.getElementById("device");
const inferEl = document.getElementById("infer");
const speedBar = document.getElementById("speedBar");
const anchorSizeInput = document.getElementById("anchorSize");
const anchorSizeValue = document.getElementById("anchorSizeValue");
const scenePopup = document.getElementById("scenePopup");
const popupTitle = document.getElementById("popupTitle");
const popupDescription = document.getElementById("popupDescription");
const popupTransition = document.getElementById("popupTransition");
const popupClose = document.getElementById("popupClose");
const popupPreview = document.getElementById("popupPreview");

let anchors = makeFallbackAnchors(64);
const trail = [];
const pulses = [];
const lockBursts = [];
const anomalyBursts = [];
const dwellRegions = [];
const DWELL_MAX_REGIONS = 14;
const DWELL_NEW_REGION_DISTANCE = 0.92;
const DWELL_REGION_MERGE_DISTANCE = 0.78;
const pointers = new Map();
let stream = null;
let socket = null;
let connected = false;
let gpuActive = false;
let pendingFrame = false;
let targetPoint = null;
let displayPoint = null;
let yaw = -0.52;
let pitch = 0.24;
let zoom = 1;
let lastSentAt = 0;
let frameIntervalMs = 58;
let gesture = null;
let anchorSize = Number(localStorage.getItem("latentcam_anchor_size") || 1.42);
let memoryField = [];
let selectedPoint = null;
let pointerStart = null;
let popupTypingToken = 0;
let inspectTimeout = null;
let lastHudTime = performance.now();
let lastPointReceivedAt = 0;
let lastDwellCompactAt = 0;
let socketStartedAt = 0;
let socketOpenedAt = 0;
let pendingFrameSentAt = 0;
let pingTimer = null;
let reconnectTimer = null;
let reconnectDelayMs = 900;
let cameraStarting = false;
const sessionId = makeSessionId();
const viewFit = {
  center: { x: 0, y: 0, z: 0 },
  gain: { x: 1.25, y: 1.25, z: 1.25 }
};

cameraButton?.addEventListener("click", startCamera);
["loadedmetadata", "loadeddata", "canplay", "playing"].forEach((eventName) => {
  video.addEventListener(eventName, () => {
    updatePipelineState();
    ensureGpuConnection();
  });
});
popupClose?.addEventListener("click", hideScenePopup);
if (anchorSizeInput && anchorSizeValue) {
  anchorSizeInput.value = String(anchorSize);
  anchorSizeValue.textContent = anchorSize.toFixed(1);
  anchorSizeInput.addEventListener("input", () => {
    anchorSize = Number(anchorSizeInput.value) || 1;
    anchorSizeValue.textContent = anchorSize.toFixed(1);
    localStorage.setItem("latentcam_anchor_size", String(anchorSize));
  });
}

function makeSessionId() {
  const suffix =
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID().slice(0, 8)
      : String(Math.floor(Math.random() * 1_000_000));
  return `phone_${Date.now()}_${suffix}`;
}

function defaultWsUrl() {
  if (location.protocol === "https:") return `wss://${location.host}/ws/live`;
  return `ws://${location.hostname || "127.0.0.1"}:8000/ws/live`;
}

function seeded(seed) {
  const value = Math.sin(seed * 12.9898) * 43758.5453;
  return value - Math.floor(value);
}

function makeFallbackAnchors(count) {
  const palette = ["#9deaff", "#fff4a8", "#ff9fae", "#b8ffca", "#c8b7ff", "#ffcf9c"];
  const points = [];
  for (let index = 0; index < count; index += 1) {
    const a = seeded(index + 2) * Math.PI * 2;
    const h = seeded(index + 11) * 2 - 1;
    const r = 2.4 + seeded(index + 23) * 2.4;
    points.push({
      id: `p${index}`,
      x: Math.cos(a) * r,
      y: h * 2.5,
      z: Math.sin(a) * r,
      color: palette[index % palette.length]
    });
  }
  return points;
}

async function startCamera() {
  if (cameraStarting) return;
  if (isCameraLive()) {
    ensureGpuConnection();
    updatePipelineState();
    return;
  }

  cameraStarting = true;
  updatePipelineState("camera");
  try {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 }
      },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    await waitForCameraReady();
    ensureGpuConnection();
    updatePipelineState();
  } catch (error) {
    setStatus(`Camera failed: ${error.message}`);
  } finally {
    cameraStarting = false;
    updatePipelineState();
  }
}

async function connectGpu() {
  if (!isCameraLive()) return;
  if (socket?.readyState === WebSocket.OPEN || socket?.readyState === WebSocket.CONNECTING) return;
  clearReconnect();
  connected = false;
  gpuActive = false;
  pendingFrame = false;
  stopPing();
  if (deviceEl) deviceEl.textContent = "opening";
  updatePipelineState("link");

  socketStartedAt = performance.now();
  socket = new WebSocket(defaultWsUrl());
  socket.addEventListener("open", () => {
    connected = true;
    gpuActive = false;
    socketOpenedAt = performance.now();
    reconnectDelayMs = 900;
    frameIntervalMs = 58;
    socket.send(JSON.stringify({ type: "hello", session_id: sessionId }));
    startPing();
    if (deviceEl) deviceEl.textContent = "link";
    updatePipelineState("link");
  });
  socket.addEventListener("close", () => {
    connected = false;
    gpuActive = false;
    pendingFrame = false;
    stopPing();
    if (deviceEl) deviceEl.textContent = "offline";
    updatePipelineState();
    scheduleReconnect();
  });
  socket.addEventListener("error", () => {
    connected = false;
    gpuActive = false;
    pendingFrame = false;
    stopPing();
    if (deviceEl) deviceEl.textContent = "error";
    updatePipelineState("error");
    scheduleReconnect();
  });
  socket.addEventListener("message", (event) => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      return;
    }

    if (message.type === "hello") {
      return;
    }

    if (message.type === "pong") {
      return;
    }

    if (message.type === "anchor_cloud" && Array.isArray(message.points)) {
      anchors = message.points.map((point, index) => ({
        id: point.id || `a${index}`,
        x: Number(point.x) || 0,
        y: Number(point.y) || 0,
        z: Number(point.z) || 0,
        color: point.color || "#9deaff"
      }));
      return;
    }

    if (message.type === "embedding_point" || message.type === "latent_point") {
      pendingFrame = false;
      pendingFrameSentAt = 0;
      lastPointReceivedAt = performance.now();
      gpuActive = message.device === "cuda" || message.device === "cpu" || gpuActive;
      frameIntervalMs = Math.max(42, Math.min(110, Number(message.latency_ms || message.inference_ms || 58) + 8));
      const nextPoint = normalizePoint(message);
      if (targetPoint) {
        pulses.push({ from: { ...targetPoint }, to: { ...nextPoint }, born: performance.now() });
        while (pulses.length > 8) pulses.shift();
      }
      if (nextPoint.locked && (!targetPoint?.locked || pointKey(nextPoint) !== pointKey(targetPoint))) {
        lockBursts.push({ point: { ...nextPoint }, born: performance.now() });
        while (lockBursts.length > 6) lockBursts.shift();
      }
      if (nextPoint.anomaly && (!targetPoint || !targetPoint.anomaly || pointKey(nextPoint) !== pointKey(targetPoint))) {
        anomalyBursts.push({ point: { ...nextPoint }, novelty: nextPoint.novelty, born: performance.now() });
        while (anomalyBursts.length > 5) anomalyBursts.shift();
      }
      targetPoint = nextPoint;
      memoryField = nextPoint.memory_field;
      updateDwellRegions(targetPoint);
      trail.push({ ...targetPoint });
      while (trail.length > 420) trail.shift();
      updateHud(message);
      updatePipelineState();
      return;
    }

    if (message.type === "scene_description") {
      handleSceneDescription(message);
      return;
    }

    if (message.type === "error") {
      pendingFrame = false;
      setStatus(message.message || "Backend error.");
    }
  });
}

function ensureGpuConnection() {
  if (!isCameraLive()) return;
  if (socket?.readyState === WebSocket.OPEN || socket?.readyState === WebSocket.CONNECTING) return;
  connectGpu();
}

function clearReconnect() {
  if (!reconnectTimer) return;
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
}

function scheduleReconnect() {
  if (reconnectTimer || document.hidden || !isCameraLive()) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connectGpu();
  }, reconnectDelayMs);
  reconnectDelayMs = Math.min(6000, Math.round(reconnectDelayMs * 1.5));
}

function reconcilePipeline() {
  if (!isCameraLive()) {
    pendingFrame = false;
    pendingFrameSentAt = 0;
    updatePipelineState();
    return;
  }

  const now = performance.now();
  if (socket?.readyState === WebSocket.CONNECTING && socketStartedAt && now - socketStartedAt > 8000) {
    socket.close();
  }
  if (socket?.readyState === WebSocket.OPEN && !gpuActive && socketOpenedAt && now - socketOpenedAt > 12000) {
    socket.close();
  }
  if (pendingFrame && pendingFrameSentAt && now - pendingFrameSentAt > 6000) {
    pendingFrame = false;
    pendingFrameSentAt = 0;
    socket?.close();
  }

  ensureGpuConnection();
  updatePipelineState();
}

function isCameraLive() {
  return Boolean(stream && stream.active && video.videoWidth > 0 && video.videoHeight > 0 && video.readyState >= 2);
}

function waitForCameraReady(timeoutMs = 2500) {
  if (isCameraLive()) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      events.forEach((eventName) => video.removeEventListener(eventName, finish));
      resolve();
    };
    const events = ["loadedmetadata", "loadeddata", "canplay", "playing", "timeupdate"];
    const timeout = setTimeout(finish, timeoutMs);
    events.forEach((eventName) => video.addEventListener(eventName, finish, { once: true }));
  });
}

function updatePipelineState(forcedState) {
  const state =
    forcedState ||
    (gpuActive ? "cuda" : connected ? "link" : cameraStarting ? "camera" : isCameraLive() ? "link" : "camera");
  if (cameraButton) {
    cameraButton.textContent = state;
    cameraButton.dataset.state = state;
    cameraButton.hidden = state === "link" || state === "cuda";
  }
  if (statusEl) {
    const label =
      state === "cuda"
        ? "Camera and CUDA backend live."
        : state === "link"
          ? "Camera live. Connecting backend..."
          : state === "error"
            ? "Backend link error. Retrying..."
            : "Tap camera to start.";
    statusEl.textContent = label;
  }
}

function normalizePoint(message) {
  return {
    session_id: message.session_id || sessionId,
    frame_id: Number(message.frame_id) || 0,
    x: Number(message.x) || 0,
    y: Number(message.y) || 0,
    z: Number(message.z) || 0,
    top_labels: normalizeLabels(message.top_labels),
    nearest_cluster: message.nearest_cluster || message.label || "latent",
    coherence: Number(message.coherence ?? message.score) || 0,
    semantic_speed: Number(message.semantic_speed) || 0,
    locked: Boolean(message.locked),
    anomaly: Boolean(message.anomaly),
    novelty: Number(message.novelty) || 0,
    landmark_id: Number(message.landmark_id) || 0,
    match_similarity: Number(message.match_similarity) || 0,
    landmark_hits: Number(message.landmark_hits) || 0,
    memory_field: Array.isArray(message.memory_field)
      ? message.memory_field.map((item) => ({
          x: Number(item.x) || 0,
          y: Number(item.y) || 0,
          z: Number(item.z) || 0,
          landmark_id: Number(item.landmark_id) || 0,
          similarity: Number(item.similarity) || 0,
          hits: Number(item.hits) || 0
        }))
      : [],
    timestamp: Number(message.timestamp_ms ?? message.timestamp) || performance.now()
  };
}

function normalizeLabels(labels) {
  if (!Array.isArray(labels)) return [];
  return labels
    .filter((item) => Array.isArray(item) && item.length >= 2)
    .map((item) => [String(item[0]), Number(item[1]) || 0])
    .slice(0, 5);
}

function pointKey(point) {
  if (point.landmark_id) return `l:${point.landmark_id}`;
  return `${Math.round(point.x * 2)}:${Math.round(point.y * 2)}:${Math.round(point.z * 2)}`;
}

function formatLabel(label) {
  return String(label || "latent").replaceAll("_", " ");
}

function pointTags(point, limit = 3) {
  if (Array.isArray(point.top_labels) && point.top_labels.length > 0) {
    return point.top_labels.slice(0, limit).map(([label]) => formatLabel(label));
  }
  return [formatLabel(point.nearest_cluster || "latent")];
}

function localSceneDescription(point) {
  const age = point.timestamp ? `${(Number(point.timestamp) / 1000).toFixed(1)}s` : "selected moment";
  return {
    title: "Reading scene memory",
    description: "Inspecting the selected moment with the local vision model.",
    transition: age
  };
}

function previousTrailPoint(point) {
  const index = trail.findIndex((item) => item.session_id === point.session_id && item.frame_id === point.frame_id);
  if (index > 0) return trail[index - 1];
  return null;
}

function showScenePopup(content, options = {}) {
  if (!scenePopup || !popupTitle || !popupDescription || !popupTransition) return;
  popupTypingToken += 1;
  const token = popupTypingToken;
  const popupState = options.state || content.status || "idle";
  scenePopup.dataset.state = popupState;
  scenePopup.dataset.source = options.source || content.source || "";
  scenePopup.classList.toggle("typing", Boolean(options.typewriter));
  setPopupPreview(content.preview_image || content.previewImage || "");
  popupTitle.textContent = content.title || "Latent point selected";
  popupDescription.textContent = options.typewriter ? "" : content.description || "";
  popupTransition.textContent = options.typewriter ? "" : content.transition || "";
  scenePopup.hidden = false;
  scenePopup.classList.remove("pulse-in");
  void scenePopup.offsetWidth;
  scenePopup.classList.add("pulse-in");
  if (options.typewriter) {
    typePopupText(content.description || "", content.transition || "", token);
  }
}

function hideScenePopup() {
  if (scenePopup) scenePopup.hidden = true;
  setPopupPreview("");
  clearInspectTimeout();
  selectedPoint = null;
}

function handleSceneDescription(message) {
  if (!selectedPoint) return;
  if (message.session_id !== selectedPoint.session_id || Number(message.frame_id) !== selectedPoint.frame_id) return;
  if (message.status !== "final" && message.status !== "partial") return;
  const transition = message.transition || "";
  if (message.status === "partial") {
    showScenePopup({
      title: message.title || "Reading visual memory",
      description: "Preview locked. Reading the selected frame.",
      transition: "",
      preview_image: message.preview_image,
      source: message.source,
      status: message.status
    }, { state: "reading", source: message.source });
    return;
  }
  clearInspectTimeout();
  showScenePopup({
    title: message.title,
    description: message.description,
    transition: transition && !/^shift:/i.test(transition) ? `Shift: ${transition}` : transition,
    preview_image: message.preview_image,
    source: message.source,
    status: message.status
  }, { typewriter: true, state: message.source === "visual_cache" ? "cached" : "final", source: message.source });
}

function setPopupPreview(src) {
  if (!popupPreview) {
    scenePopup?.classList.remove("has-preview");
    return;
  }
  if (!src) {
    scenePopup?.classList.remove("has-preview");
    popupPreview.hidden = true;
    popupPreview.removeAttribute("src");
    return;
  }
  scenePopup?.classList.add("has-preview");
  popupPreview.src = src;
  popupPreview.hidden = false;
}

async function typePopupText(description, transition, token) {
  await typeInto(popupDescription, description, token, 6);
  if (transition) {
    await new Promise((resolve) => setTimeout(resolve, 45));
    await typeInto(popupTransition, transition, token, 4);
  }
  if (token === popupTypingToken) scenePopup?.classList.remove("typing");
}

function typeInto(element, text, token, intervalMs) {
  if (!element) return Promise.resolve();
  return new Promise((resolve) => {
    let index = 0;
    const tick = () => {
      if (token !== popupTypingToken) {
        resolve();
        return;
      }
      element.textContent = text.slice(0, index);
      index += 1;
      if (index <= text.length) {
        setTimeout(tick, intervalMs);
      } else {
        resolve();
      }
    };
    tick();
  });
}

function inspectPoint(point) {
  const requestedSession = point.session_id || sessionId;
  const requestedFrame = point.frame_id;
  selectedPoint = { ...point, session_id: requestedSession, frame_id: requestedFrame };
  showScenePopup(localSceneDescription(point), { state: "reading", source: "local" });
  if (socket?.readyState !== WebSocket.OPEN || !point.frame_id) return;
  clearInspectTimeout();
  inspectTimeout = setTimeout(() => {
    if (!selectedPoint || selectedPoint.session_id !== requestedSession || selectedPoint.frame_id !== requestedFrame) return;
    showScenePopup({
      title: "Still reading",
      description: "The preview is ready. The visual model is taking longer than usual.",
      transition: "",
      preview_image: popupPreview?.src || ""
    }, { state: "reading", source: "timeout" });
  }, 11000);
  socket.send(
    JSON.stringify({
      type: "inspect_point",
      session_id: requestedSession,
      frame_id: requestedFrame
    })
  );
}

function clearInspectTimeout() {
  if (!inspectTimeout) return;
  clearTimeout(inspectTimeout);
  inspectTimeout = null;
}

function visibleTrailPoints() {
  return trail.filter((point) => {
    if ((point.session_id || sessionId) !== sessionId) return false;
    return point.locked || Number(point.semantic_speed || 0) < 0.04;
  });
}

function findTrailPointAt(x, y) {
  const radius = Math.max(24, Math.min(innerWidth, innerHeight) * 0.052);
  let best = null;
  let bestDistance = Infinity;
  visibleTrailPoints().forEach((point) => {
    if (!point.frame_id) return;
    const p = project(expandLivePoint(point));
    const distance = Math.hypot(p.x - x, p.y - y);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = point;
    }
  });
  return best && bestDistance <= radius ? best : null;
}

function handleCanvasTap(x, y) {
  const point = findTrailPointAt(x, y);
  if (!point) {
    hideScenePopup();
    return;
  }
  inspectPoint(point);
}

function captureFrameBlob() {
  if (!video.videoWidth || !video.videoHeight) return Promise.resolve(null);
  const size = 256;
  if (sampler.width !== size || sampler.height !== size) {
    sampler.width = size;
    sampler.height = size;
  }
  const sourceSize = Math.min(video.videoWidth, video.videoHeight);
  const sx = (video.videoWidth - sourceSize) / 2;
  const sy = (video.videoHeight - sourceSize) / 2;
  samplerCtx.imageSmoothingEnabled = true;
  samplerCtx.imageSmoothingQuality = "high";
  samplerCtx.drawImage(video, sx, sy, sourceSize, sourceSize, 0, 0, size, size);

  return new Promise((resolve) => {
    sampler.toBlob(
      (blob) => {
        resolve(blob || null);
      },
      "image/jpeg",
      0.56
    );
  });
}

function startPing() {
  stopPing();
  pingTimer = setInterval(() => {
    if (socket?.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify({ type: "ping", session_id: sessionId, t: Date.now() }));
  }, 5000);
}

function stopPing() {
  if (!pingTimer) return;
  clearInterval(pingTimer);
  pingTimer = null;
}

async function framePump() {
  requestAnimationFrame(framePump);
  const now = performance.now();
  if (!isCameraLive()) {
    pendingFrame = false;
    return;
  }
  if (!connected || pendingFrame || now - lastSentAt < frameIntervalMs || socket?.readyState !== WebSocket.OPEN) return;

  lastSentAt = now;
  pendingFrame = true;
  pendingFrameSentAt = now;
  const frame = await captureFrameBlob();
  if (!frame) {
    pendingFrame = false;
    pendingFrameSentAt = 0;
    return;
  }
  try {
    socket.send(await frame.arrayBuffer());
  } catch (error) {
    pendingFrame = false;
    pendingFrameSentAt = 0;
    setStatus(`Frame send failed: ${error.message}`);
  }
}

function updateHud(point) {
  if (coherenceEl) {
    coherenceEl.textContent = point.anomaly ? "novel" : point.locked ? Number(point.match_similarity || 0).toFixed(2) : "new";
  }
  if (deviceEl) {
    if (point.device) {
      deviceEl.textContent = point.device;
    } else if (gpuActive) {
      deviceEl.textContent = "gpu";
    } else if (connected) {
      deviceEl.textContent = "link";
    } else {
      deviceEl.textContent = "offline";
    }
  }
  if (inferEl) inferEl.textContent = point.inference_ms ? `${Math.round(point.inference_ms)}ms` : "--";
  if (speedBar) speedBar.style.width = `${Math.min(100, Math.max(0, Number(point.semantic_speed || 0)) * 100)}%`;
}

function setStatus(message) {
  if (!statusEl) return;
  statusEl.textContent = message;
}

function resizeHud() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  hud.width = Math.floor(innerWidth * ratio);
  hud.height = Math.floor(innerHeight * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
}

function project(point) {
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosX = Math.cos(pitch);
  const sinX = Math.sin(pitch);
  const x1 = point.x * cosY - point.z * sinY;
  const z1 = point.x * sinY + point.z * cosY;
  const y1 = point.y * cosX - z1 * sinX;
  const z2 = point.y * sinX + z1 * cosX;
  const scale = (Math.min(innerWidth, innerHeight) / 8.2) * zoom;
  return {
    x: innerWidth / 2 + x1 * scale,
    y: innerHeight * 0.43 - y1 * scale,
    depth: z2
  };
}

function expandLivePoint(point) {
  return {
    ...point,
    x: (point.x - viewFit.center.x) * viewFit.gain.x,
    y: (point.y - viewFit.center.y) * viewFit.gain.y,
    z: (point.z - viewFit.center.z) * viewFit.gain.z
  };
}

function updateViewFit() {
  const samples = trail.length > 0 ? trail.slice(-90) : targetPoint ? [targetPoint] : [];
  if (samples.length < 2) return;

  const bounds = {
    minX: Infinity,
    minY: Infinity,
    minZ: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
    maxZ: -Infinity
  };
  samples.forEach((point) => {
    bounds.minX = Math.min(bounds.minX, point.x);
    bounds.minY = Math.min(bounds.minY, point.y);
    bounds.minZ = Math.min(bounds.minZ, point.z);
    bounds.maxX = Math.max(bounds.maxX, point.x);
    bounds.maxY = Math.max(bounds.maxY, point.y);
    bounds.maxZ = Math.max(bounds.maxZ, point.z);
  });

  const targetCenter = {
    x: (bounds.minX + bounds.maxX) / 2,
    y: (bounds.minY + bounds.maxY) / 2,
    z: (bounds.minZ + bounds.maxZ) / 2
  };
  const targetGain = {
    x: fitGain(bounds.maxX - bounds.minX),
    y: fitGain(bounds.maxY - bounds.minY),
    z: fitGain(bounds.maxZ - bounds.minZ)
  };
  const alpha = 0.055;
  viewFit.center.x += (targetCenter.x - viewFit.center.x) * alpha;
  viewFit.center.y += (targetCenter.y - viewFit.center.y) * alpha;
  viewFit.center.z += (targetCenter.z - viewFit.center.z) * alpha;
  viewFit.gain.x += (targetGain.x - viewFit.gain.x) * alpha;
  viewFit.gain.y += (targetGain.y - viewFit.gain.y) * alpha;
  viewFit.gain.z += (targetGain.z - viewFit.gain.z) * alpha;
}

function fitGain(span) {
  return Math.max(1.05, Math.min(3.15, 6.4 / Math.max(span, 2.05)));
}

function dwellDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function dwellMergeThreshold(a, b, base = DWELL_REGION_MERGE_DISTANCE) {
  const sameLandmark = a.landmark_id && b.landmark_id && a.landmark_id === b.landmark_id;
  const hitBoost = Math.min(0.12, Math.sqrt((a.hits || 1) + (b.hits || 1)) * 0.018);
  const spreadBoost = Math.min(0.08, ((a.spread || 0) + (b.spread || 0)) * 0.12);
  const ageGap = Math.abs((a.lastSeen || 0) - (b.lastSeen || 0));
  const agePenalty = ageGap > 9000 ? 0.12 : 0;
  return Math.max(0.52, base + hitBoost + spreadBoost + (sameLandmark ? 0.08 : 0) - agePenalty);
}

function absorbDwellPoint(region, point, now) {
  const observationWeight = point.locked ? 2.1 : 1;
  const weight = Math.max(1, region.weight || region.hits || 1);
  const alpha = Math.min(point.locked ? 0.1 : 0.07, observationWeight / (weight + observationWeight));
  const distance = dwellDistance(region, point);

  region.x += (point.x - region.x) * alpha;
  region.y += (point.y - region.y) * alpha;
  region.z += (point.z - region.z) * alpha;
  region.spread = Math.min(1.25, (region.spread || 0.08) * 0.94 + distance * 0.06);
  region.weight = Math.min(42, weight + observationWeight);
  region.energy = Math.min(3.4, region.energy + (point.locked ? 0.22 : 0.1));
  region.peak = Math.max(region.peak, region.energy);
  region.hits += 1;
  region.lastSeen = now;
  if (!region.landmark_id && point.landmark_id) region.landmark_id = point.landmark_id;
}

function mergeDwellRegionPair(target, source) {
  const centerDistance = dwellDistance(target, source);
  const targetWeight = Math.max(1, target.weight || target.hits || 1);
  const sourceWeight = Math.max(1, source.weight || source.hits || 1);
  const totalWeight = targetWeight + sourceWeight;

  target.x = (target.x * targetWeight + source.x * sourceWeight) / totalWeight;
  target.y = (target.y * targetWeight + source.y * sourceWeight) / totalWeight;
  target.z = (target.z * targetWeight + source.z * sourceWeight) / totalWeight;
  target.weight = Math.min(52, totalWeight);
  target.energy = Math.min(4.2, target.energy + source.energy * 0.72);
  target.peak = Math.max(target.peak, source.peak, target.energy);
  target.hits += source.hits;
  target.spread = Math.min(
    1.35,
    Math.max(target.spread || 0, source.spread || 0, centerDistance * 0.38)
  );
  target.born = Math.min(target.born, source.born);
  target.lastSeen = Math.max(target.lastSeen, source.lastSeen);
  if (!target.landmark_id && source.landmark_id) target.landmark_id = source.landmark_id;
}

function compactDwellRegions(force = false) {
  const now = performance.now();
  if (!force && dwellRegions.length <= DWELL_MAX_REGIONS && now - lastDwellCompactAt < 700) return;
  lastDwellCompactAt = now;

  for (let pass = 0; pass < 2; pass += 1) {
    let bestPair = null;
    let bestScore = 0.86;
    for (let a = 0; a < dwellRegions.length; a += 1) {
      for (let b = a + 1; b < dwellRegions.length; b += 1) {
        const left = dwellRegions[a];
        const right = dwellRegions[b];
        const threshold = dwellMergeThreshold(left, right);
        const score = dwellDistance(left, right) / threshold;
        if (score < bestScore) {
          bestScore = score;
          bestPair = [a, b];
        }
      }
    }
    if (!bestPair) break;

    const [a, b] = bestPair;
    const primary =
      dwellRegions[a].peak + dwellRegions[a].energy >= dwellRegions[b].peak + dwellRegions[b].energy ? a : b;
    const secondary = primary === a ? b : a;
    mergeDwellRegionPair(dwellRegions[primary], dwellRegions[secondary]);
    dwellRegions.splice(secondary, 1);
  }

  if (dwellRegions.length > DWELL_MAX_REGIONS) {
    dwellRegions.sort((a, b) => a.peak + a.energy + a.hits * 0.05 - (b.peak + b.energy + b.hits * 0.05));
    dwellRegions.splice(0, dwellRegions.length - DWELL_MAX_REGIONS);
  }
}

function updateDwellRegions(point) {
  const now = performance.now();
  const isStable = point.locked || Number(point.semantic_speed || 0) < 0.035;
  const isTransition = !point.locked && Number(point.semantic_speed || 0) > 0.075;
  if (!isStable && !point.locked) return;
  let best = null;
  let bestDistance = Infinity;
  dwellRegions.forEach((region) => {
    const distance = dwellDistance(region, point);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = region;
    }
  });

  if (best && bestDistance < dwellMergeThreshold(best, point, DWELL_NEW_REGION_DISTANCE)) {
    absorbDwellPoint(best, point, now);
    if (dwellRegions.length > DWELL_MAX_REGIONS + 2) compactDwellRegions(true);
    return;
  }

  if (isTransition) return;

  dwellRegions.push({
    x: point.x,
    y: point.y,
    z: point.z,
    landmark_id: point.landmark_id || 0,
    energy: 0.42,
    peak: 0.42,
    hits: 1,
    weight: point.locked ? 2.1 : 1,
    spread: 0.08,
    born: now,
    lastSeen: now
  });
  compactDwellRegions(dwellRegions.length > DWELL_MAX_REGIONS);
}

function drawPoint(point, radius, color, alpha) {
  const p = project(point);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function drawLivePoint(point, radius, color, alpha) {
  drawPoint(expandLivePoint(point), radius, color, alpha);
}

function drawAnchorFrame() {
  const now = performance.now() * 0.001;
  const radius = 3.8;
  const rings = [
    { axis: "xy", color: "rgba(157, 234, 255, 0.26)", phase: now * 0.22 },
    { axis: "xz", color: "rgba(255, 240, 168, 0.2)", phase: now * -0.18 },
    { axis: "yz", color: "rgba(126, 255, 217, 0.18)", phase: now * 0.14 }
  ];

  ctx.lineWidth = 1;
  rings.forEach((ring) => {
    ctx.strokeStyle = ring.color;
    ctx.beginPath();
    for (let index = 0; index <= 96; index += 1) {
      const angle = (index / 96) * Math.PI * 2 + ring.phase;
      const point = { x: 0, y: 0, z: 0 };
      if (ring.axis === "xy") {
        point.x = Math.cos(angle) * radius;
        point.y = Math.sin(angle) * radius;
      } else if (ring.axis === "xz") {
        point.x = Math.cos(angle) * radius;
        point.z = Math.sin(angle) * radius;
      } else {
        point.y = Math.cos(angle) * radius;
        point.z = Math.sin(angle) * radius;
      }
      const p = project(point);
      if (index === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    }
    ctx.stroke();
  });

  ctx.globalAlpha = 0.2;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.52)";
  ctx.lineWidth = 0.8;
  [
    [{ x: -radius, y: 0, z: 0 }, { x: radius, y: 0, z: 0 }],
    [{ x: 0, y: -radius, z: 0 }, { x: 0, y: radius, z: 0 }],
    [{ x: 0, y: 0, z: -radius }, { x: 0, y: 0, z: radius }]
  ].forEach(([a, b]) => drawSegment(a, b));
  ctx.globalAlpha = 1;
}

function drawHud() {
  requestAnimationFrame(drawHud);
  const now = performance.now();
  const deltaSeconds = Math.min(0.05, Math.max(0.001, (now - lastHudTime) / 1000));
  lastHudTime = now;
  ctx.clearRect(0, 0, innerWidth, innerHeight);
  ctx.fillStyle = "rgba(0, 0, 0, 0.045)";
  ctx.fillRect(0, 0, innerWidth, innerHeight);

  if (targetPoint) {
    const expanded = expandLivePoint(targetPoint);
    if (!displayPoint) {
      displayPoint = { ...expanded };
    } else {
      const baseResponse = targetPoint.locked ? 24 : 16;
      const ageBoost = Math.min(1.5, Math.max(0, now - lastPointReceivedAt - 180) / 360);
      const ease = 1 - Math.exp(-(baseResponse + ageBoost * 10) * deltaSeconds);
      displayPoint.x += (expanded.x - displayPoint.x) * ease;
      displayPoint.y += (expanded.y - displayPoint.y) * ease;
      displayPoint.z += (expanded.z - displayPoint.z) * ease;
      displayPoint.semantic_speed = targetPoint.semantic_speed;
      displayPoint.locked = targetPoint.locked;
      displayPoint.anomaly = targetPoint.anomaly;
      displayPoint.novelty = targetPoint.novelty;
      displayPoint.landmark_id = targetPoint.landmark_id;
      displayPoint.match_similarity = targetPoint.match_similarity;
      displayPoint.landmark_hits = targetPoint.landmark_hits;
      if (Math.hypot(displayPoint.x - expanded.x, displayPoint.y - expanded.y, displayPoint.z - expanded.z) < 0.035) {
        displayPoint = { ...expanded };
      }
    }
  }

  updateViewFit();
  drawDepthGrid();
  drawSemanticSimilarityField();
  drawDwellRegions();
  drawAnomalyBursts();
  drawLockBursts();
  drawAnchorFrame();
  drawAxes();

  if (trail.length > 1) {
    ctx.shadowColor = "rgba(157, 234, 255, 0.36)";
    ctx.shadowBlur = 7;
    const stableTrail = trail.slice(-320).filter((point) => point.locked || Number(point.semantic_speed || 0) < 0.04);
    const pathTrail = stableTrail.filter((_, index, points) => {
      return index === 0 || index === points.length - 1 || index % 2 === 0;
    });
    if (pathTrail.length > 1) {
      ctx.strokeStyle = "rgba(216, 246, 255, 0.34)";
      ctx.lineWidth = 1.05;
      ctx.beginPath();
      pathTrail.forEach((point, index) => {
        const p = project(expandLivePoint(point));
        if (index === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.stroke();
    }
    ctx.shadowBlur = 0;

    const visibleTrail = stableTrail.slice(-220).filter((_, index, points) => {
      return index > points.length - 34 || index % 2 === 0;
    });
    visibleTrail.forEach((point, index, points) => {
      const isSelected = selectedPoint && point.session_id === selectedPoint.session_id && point.frame_id === selectedPoint.frame_id;
      const isCurrent = targetPoint && point.session_id === targetPoint.session_id && point.frame_id === targetPoint.frame_id;
      if (isSelected || isCurrent) return;
      drawLivePoint(point, 1.25 + anchorSize * 0.2, "#d8f6ff", 0.08 + (index / Math.max(1, points.length)) * 0.24);
    });
  }

  drawTransitionPulses();
  drawSelectedPoint();

  if (displayPoint) {
    const jitteredPoint = withDotJitter(displayPoint);
    const p = project(jitteredPoint);
    const pulse = 1 + Math.sin(performance.now() * 0.013) * 0.18;
    const glow = 24 + displayPoint.semantic_speed * 20;
    const liveColor = displayPoint.anomaly ? "#ffb199" : displayPoint.locked ? "#ffffff" : "#fff0a8";

    ctx.save();
    ctx.globalAlpha = 0.2;
    ctx.strokeStyle = "rgba(157, 234, 255, 0.62)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y + 52);
    ctx.lineTo(p.x, p.y - 52);
    ctx.moveTo(p.x - 52, p.y);
    ctx.lineTo(p.x + 52, p.y);
    ctx.stroke();

    ctx.shadowColor = displayPoint.anomaly ? "rgba(255, 128, 94, 0.9)" : "rgba(157, 234, 255, 0.95)";
    ctx.shadowBlur = 22;
    ctx.globalAlpha = 0.34;
    ctx.strokeStyle = displayPoint.anomaly ? "rgba(255, 128, 94, 0.95)" : "rgba(157, 234, 255, 0.95)";
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    ctx.arc(p.x, p.y, glow * pulse, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = 0.24;
    ctx.fillStyle = displayPoint.anomaly ? "rgba(255, 128, 94, 0.42)" : "rgba(157, 234, 255, 0.42)";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 18 + displayPoint.semantic_speed * 10, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 14;
    ctx.globalAlpha = 1;
    ctx.fillStyle = liveColor;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 9.5 + pulse * 1.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#061018";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  ctx.globalAlpha = 1;
}

function drawSelectedPoint() {
  if (!selectedPoint) return;
  const p = project(expandLivePoint(selectedPoint));
  const now = performance.now();
  const pulse = 1 + Math.sin(now * 0.009) * 0.14;
  const sweep = (now * 0.0028) % (Math.PI * 2);

  ctx.save();
  ctx.globalAlpha = 0.34;
  ctx.strokeStyle = "rgba(255, 240, 168, 0.78)";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([6, 10]);
  ctx.beginPath();
  ctx.moveTo(innerWidth / 2, innerHeight * 0.43);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.shadowColor = "rgba(255, 240, 168, 0.95)";
  ctx.shadowBlur = 20;
  ctx.globalAlpha = 0.9;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.98)";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 25 * pulse, 0, Math.PI * 2);
  ctx.stroke();

  ctx.globalAlpha = 0.32;
  ctx.fillStyle = "rgba(255, 240, 168, 0.5)";
  ctx.beginPath();
  ctx.arc(p.x, p.y, 44 * pulse, 0, Math.PI * 2);
  ctx.fill();

  ctx.globalAlpha = 0.95;
  ctx.strokeStyle = "rgba(255, 240, 168, 0.98)";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 34, sweep, sweep + Math.PI * 0.62);
  ctx.stroke();

  ctx.shadowBlur = 12;
  ctx.globalAlpha = 0.95;
  ctx.fillStyle = "#fff4a8";
  ctx.beginPath();
  ctx.arc(p.x, p.y, 7.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawDwellRegions() {
  const now = performance.now();
  for (let index = dwellRegions.length - 1; index >= 0; index -= 1) {
    const region = dwellRegions[index];
    const age = now - region.lastSeen;
    region.energy *= age > 900 ? 0.9986 : 0.9994;
    region.peak *= 0.99993;
    if ((region.energy < 0.035 && region.peak < 0.16 && age > 60000) || age > 180000) {
      dwellRegions.splice(index, 1);
      continue;
    }
    if (region.hits < 3 && region.peak < 1.1) continue;

    const p = project(expandLivePoint(region));
    const activeStrength = Math.min(1, region.energy / 1.4);
    const memoryStrength = Math.min(1, region.peak / 2.7);
    const strength = Math.max(activeStrength, memoryStrength * 0.68);
    const radius = 18 + Math.min(62, Math.sqrt(region.hits) * 5 + memoryStrength * 32);
    const gradient = ctx.createRadialGradient(p.x, p.y, 2, p.x, p.y, radius);
    gradient.addColorStop(0, `rgba(157, 234, 255, ${0.08 + 0.18 * strength})`);
    gradient.addColorStop(0.36, `rgba(255, 240, 168, ${0.04 + 0.1 * memoryStrength})`);
    gradient.addColorStop(0.72, `rgba(157, 234, 255, ${0.025 + 0.06 * memoryStrength})`);
    gradient.addColorStop(1, "rgba(157, 234, 255, 0)");

    ctx.globalAlpha = 1;
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = 0.08 + strength * 0.24;
    ctx.strokeStyle = "rgba(216, 246, 255, 0.86)";
    ctx.lineWidth = 0.85 + memoryStrength * 1.1;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius * 0.42, 0, Math.PI * 2);
    ctx.stroke();

    if (region.hits > 4) {
      ctx.globalAlpha = 0.22 + memoryStrength * 0.34;
      ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.8 + Math.min(5, Math.sqrt(region.hits) * 0.62), 0, Math.PI * 2);
      ctx.fill();
    }

    if (region.hits > 9) {
      const spin = now * 0.0012 + region.born * 0.0003;
      ctx.globalAlpha = 0.1 + memoryStrength * 0.22;
      ctx.strokeStyle = "rgba(255, 240, 168, 0.95)";
      ctx.lineWidth = 1;
      for (let tick = 0; tick < 3; tick += 1) {
        const angle = spin + tick * ((Math.PI * 2) / 3);
        const inner = radius * 0.31;
        const outer = radius * 0.42;
        ctx.beginPath();
        ctx.moveTo(p.x + Math.cos(angle) * inner, p.y + Math.sin(angle) * inner);
        ctx.lineTo(p.x + Math.cos(angle) * outer, p.y + Math.sin(angle) * outer);
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;
}

function drawSemanticSimilarityField() {
  if (!memoryField.length) return;
  memoryField.forEach((memory) => {
    const similarity = Math.max(0, Math.min(1, (memory.similarity - 0.88) / 0.12));
    if (similarity <= 0) return;
    const p = project(expandLivePoint(memory));
    const radius = 12 + similarity * 42 + Math.min(10, Math.sqrt(memory.hits) * 2);
    const gradient = ctx.createRadialGradient(p.x, p.y, 2, p.x, p.y, radius);
    gradient.addColorStop(0, `rgba(126, 255, 217, ${0.08 + similarity * 0.12})`);
    gradient.addColorStop(0.34, `rgba(157, 234, 255, ${0.035 + similarity * 0.08})`);
    gradient.addColorStop(1, "rgba(126, 255, 217, 0)");

    ctx.globalAlpha = 1;
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = 0.06 + similarity * 0.18;
    ctx.strokeStyle = "rgba(126, 255, 217, 0.9)";
    ctx.lineWidth = 0.8 + similarity * 1.1;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius * 0.34, 0, Math.PI * 2);
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
}

function drawMemoryConstellation() {
  const regions = dwellRegions
    .filter((region) => region.hits > 2 || region.peak > 1.3)
    .slice()
    .sort((a, b) => a.born - b.born)
    .slice(-10);
  if (regions.length < 2) return;

  ctx.globalAlpha = 0.34;
  ctx.strokeStyle = "rgba(157, 234, 255, 0.34)";
  ctx.lineWidth = 1.1;
  ctx.setLineDash([2, 10]);
  ctx.beginPath();
  regions.forEach((region, index) => {
    const p = project(expandLivePoint(region));
    if (index === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  regions.forEach((region, index) => {
    const p = project(expandLivePoint(region));
    const strength = Math.min(1, region.peak / 3.2);
    ctx.globalAlpha = 0.18 + strength * 0.34;
    ctx.strokeStyle = index === regions.length - 1 ? "rgba(255, 240, 168, 0.9)" : "rgba(157, 234, 255, 0.78)";
    ctx.lineWidth = 0.9 + strength;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 7 + strength * 8, 0, Math.PI * 2);
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
}

function drawAnomalyBursts() {
  const now = performance.now();
  for (let index = anomalyBursts.length - 1; index >= 0; index -= 1) {
    const burst = anomalyBursts[index];
    const age = now - burst.born;
    if (age > 1100) {
      anomalyBursts.splice(index, 1);
      continue;
    }
    const t = age / 1100;
    const p = project(expandLivePoint(burst.point));
    const strength = Math.max(0.35, Math.min(1, burst.novelty * 7));
    const radius = 18 + t * 72;

    ctx.globalAlpha = (1 - t) * (0.32 + strength * 0.34);
    ctx.strokeStyle = "rgba(255, 128, 94, 0.95)";
    ctx.lineWidth = 1.4 + strength * 1.2;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = (1 - t) * 0.24;
    ctx.fillStyle = "rgba(255, 128, 94, 0.45)";
    ctx.beginPath();
    ctx.arc(p.x, p.y, 8 + t * 20, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawLockBursts() {
  const now = performance.now();
  for (let index = lockBursts.length - 1; index >= 0; index -= 1) {
    const burst = lockBursts[index];
    const age = now - burst.born;
    if (age > 920) {
      lockBursts.splice(index, 1);
      continue;
    }
    const t = age / 920;
    const p = project(expandLivePoint(burst.point));
    const outer = 52 - t * 26;
    const inner = 10 + t * 18;
    ctx.globalAlpha = (1 - t) * 0.78;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(p.x, p.y, outer, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = (1 - t) * 0.5;
    ctx.strokeStyle = "rgba(157, 234, 255, 0.95)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(p.x, p.y, inner, 0, Math.PI * 2);
    ctx.stroke();

    ctx.globalAlpha = (1 - t) * 0.42;
    ctx.strokeStyle = "rgba(255, 240, 168, 0.92)";
    ctx.beginPath();
    ctx.moveTo(p.x - 28 + t * 12, p.y);
    ctx.lineTo(p.x + 28 - t * 12, p.y);
    ctx.moveTo(p.x, p.y - 28 + t * 12);
    ctx.lineTo(p.x, p.y + 28 - t * 12);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawTransitionPulses() {
  const now = performance.now();
  for (let index = pulses.length - 1; index >= 0; index -= 1) {
    const pulse = pulses[index];
    const age = now - pulse.born;
    if (age > 760) {
      pulses.splice(index, 1);
      continue;
    }
    const t = age / 760;
    const from = project(expandLivePoint(pulse.from));
    const to = project(expandLivePoint(pulse.to));
    ctx.globalAlpha = (1 - t) * 0.5;
    ctx.strokeStyle = "rgba(255, 240, 168, 0.85)";
    ctx.lineWidth = 1.1 + (1 - t) * 1.3;
    ctx.setLineDash([5 + t * 10, 8]);
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.globalAlpha = (1 - t) * 0.28;
    ctx.strokeStyle = "rgba(157, 234, 255, 0.9)";
    ctx.beginPath();
    ctx.arc(to.x, to.y, 10 + t * 28, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function withDotJitter(point) {
  const t = performance.now() * 0.001;
  const amount = point.locked ? 0.06 : 0.085;
  return {
    ...point,
    x: point.x + Math.sin(t * 5.1) * amount + Math.sin(t * 8.7 + 1.4) * amount * 0.35,
    y: point.y + Math.cos(t * 4.3 + 0.8) * amount * 0.72,
    z: point.z + Math.sin(t * 3.9 + 2.1) * amount * 0.55
  };
}

function drawDepthGrid() {
  const size = 5.8;
  const step = 1.45;
  ctx.lineWidth = 0.7;
  ctx.strokeStyle = "rgba(157, 234, 255, 0.13)";
  ctx.globalAlpha = 1;

  for (let v = -size; v <= size + 0.01; v += step) {
    drawSegment({ x: -size, y: -size, z: v }, { x: size, y: -size, z: v });
    drawSegment({ x: v, y: -size, z: -size }, { x: v, y: -size, z: size });
  }

  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  [
    [{ x: -size, y: -size, z: -size }, { x: size, y: -size, z: -size }],
    [{ x: size, y: -size, z: -size }, { x: size, y: -size, z: size }],
    [{ x: size, y: -size, z: size }, { x: -size, y: -size, z: size }],
    [{ x: -size, y: -size, z: size }, { x: -size, y: -size, z: -size }]
  ].forEach(([a, b]) => drawSegment(a, b));
}

function drawSegment(a, b) {
  const pa = project(a);
  const pb = project(b);
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  ctx.lineTo(pb.x, pb.y);
  ctx.stroke();
}

function drawAxes() {
  const origin = project({ x: 0, y: 0, z: 0 });
  const axes = [
    { label: "X", color: "rgba(255, 116, 116, 0.9)", point: { x: 6.4, y: 0, z: 0 } },
    { label: "Y", color: "rgba(125, 255, 173, 0.9)", point: { x: 0, y: 6.4, z: 0 } },
    { label: "Z", color: "rgba(115, 197, 255, 0.9)", point: { x: 0, y: 0, z: 6.4 } }
  ];

  axes
    .map((axis) => ({ ...axis, projected: project(axis.point) }))
    .sort((a, b) => a.projected.depth - b.projected.depth)
    .forEach((axis) => {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = axis.color;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(origin.x, origin.y);
      ctx.lineTo(axis.projected.x, axis.projected.y);
      ctx.stroke();

      ctx.fillStyle = axis.color;
      ctx.font = "700 12px Inter, system-ui, sans-serif";
      ctx.fillText(axis.label, axis.projected.x + 6, axis.projected.y - 6);
    });

  drawPoint({ x: 0, y: 0, z: 0 }, 3, "#ffffff", 0.72);
}

function beginGesture() {
  const values = [...pointers.values()];
  if (values.length === 1) {
    gesture = { type: "drag", x: values[0].x, y: values[0].y, yaw, pitch };
  } else if (values.length >= 2) {
    const distance = pointerDistance(values[0], values[1]);
    gesture = { type: "pinch", distance, zoom };
  }
}

function updateGesture() {
  const values = [...pointers.values()];
  if (!gesture || values.length === 0) return;
  if (values.length === 1 && gesture.type === "drag") {
    const dx = values[0].x - gesture.x;
    const dy = values[0].y - gesture.y;
    yaw = gesture.yaw + dx * 0.008;
    pitch = Math.max(-1.15, Math.min(1.15, gesture.pitch + dy * 0.006));
  } else if (values.length >= 2) {
    if (gesture.type !== "pinch") beginGesture();
    const distance = pointerDistance(values[0], values[1]);
    zoom = Math.max(0.62, Math.min(2.6, gesture.zoom * (distance / Math.max(gesture.distance, 1))));
  }
}

function pointerDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

stage.addEventListener("pointerdown", (event) => {
  if (event.target.closest("button, input, .scene-popup")) return;
  pointerStart = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  stage.setPointerCapture?.(event.pointerId);
  beginGesture();
});

stage.addEventListener("pointermove", (event) => {
  if (!pointers.has(event.pointerId)) return;
  if (pointerStart?.id === event.pointerId && Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 9) {
    pointerStart.moved = true;
  }
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  updateGesture();
});

["pointerup", "pointercancel", "pointerleave"].forEach((type) => {
  stage.addEventListener(type, (event) => {
    if (type === "pointerup" && pointerStart?.id === event.pointerId && !pointerStart.moved && pointers.size === 1) {
      handleCanvasTap(event.clientX, event.clientY);
    }
    if (pointerStart?.id === event.pointerId) pointerStart = null;
    pointers.delete(event.pointerId);
    beginGesture();
  });
});

window.addEventListener("resize", resizeHud);
window.addEventListener("online", () => {
  if (isCameraLive()) ensureGpuConnection();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && isCameraLive()) ensureGpuConnection();
});
resizeHud();
drawHud();
updatePipelineState();
setInterval(() => {
  reconcilePipeline();
}, 1500);
framePump();
