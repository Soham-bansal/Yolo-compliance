// ----- CONFIG -----
const CLASS_NAMES = [
  "exposed_hair",
  "exposed_ear",
  "head_net",
  "beard_net",
  "exposed_beard"
];

const MODEL_PATH = "./models/best.onnx";
const VIDEO_INTERVAL_MS = 300; // ~3 fps

// ----- GLOBAL STATE -----
let session = null;
let modelInputName = null;
let confThreshold = 0.25;

let mode = null; // 'image' | 'video'
let imageElement = null;
let videoElement = null; // hidden <video>
let mainCanvas = null;

let fileObjectUrl = null;
let videoProcessing = false;
let videoTimerId = null;
let videoFramesProcessed = 0;
let videoFramesCompliant = 0;
let videoFramesNonCompliant = 0;
let currentDetections = [];

let modelLoadProgress=0;
let modelLoadTimer=null;

// ----- Compliance logic (same as Python) -----
function decideCompliance(detectedClassesSet) {
  const s = detectedClassesSet;

  if (s.has("exposed_hair")) {
    return { status: "NON-COMPLIANT", reason: "exposed_hair detected" };
  }
  if (s.has("exposed_beard")) {
    return { status: "NON-COMPLIANT", reason: "exposed_beard detected" };
  }
  if (s.has("head_net") && s.has("beard_net")) {
    return { status: "COMPLIANT", reason: "head_net and beard_net detected" };
  }
  if (s.has("exposed_ear")) {
    if (s.has("head_net")) {
      return {
        status: "COMPLIANT",
        reason: "exposed_ear present but head_net detected"
      };
    } else {
      return {
        status: "NON-COMPLIANT",
        reason: "exposed_ear with exposed_hair"
      };
    }
  }
  if (s.has("head_net")) {
    return { status: "COMPLIANT", reason: "head_net detected" };
  }
  return {
    status: "NON-COMPLIANT",
    reason: "required PPE not detected"
  };
}

// ----- Helpers: UI -----
function showToast(message, timeoutMs = 2000) {
  const toast = document.getElementById("uploadToast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), timeoutMs);
}

function setFileLoading(isLoading, message = "Loading file...") {
  const loadingEl = document.getElementById("fileLoading");
  const fileInput = document.getElementById("fileInput");
  const runBtn = document.getElementById("runCheckBtn");
  const stopBtn = document.getElementById("stopBtn");

  if (isLoading) {
    loadingEl.textContent = message;
    loadingEl.classList.remove("hidden");
    fileInput.disabled = true;
    runBtn.disabled = true;
    stopBtn.disabled = true;
  } else {
    loadingEl.classList.add("hidden");
    if (mode === "video") {
      // keep file input disabled for video until reset (your requirement)
      fileInput.disabled = true;
    } else {
      fileInput.disabled = false;
    }
  }
}

function clearFrameGallery() {
  const gallery = document.getElementById("frameGallery");
  if (gallery) gallery.innerHTML = "";
}

function openFrameModal(src) {
  const modal = document.getElementById("frameModal");
  const img = document.getElementById("frameModalImg");
  if (!modal || !img) return;

  img.src = src;
  modal.classList.remove("hidden");
}

function setupFrameModal() {
  const modal = document.getElementById("frameModal");
  if (!modal) return;

  // click anywhere to close
  modal.addEventListener("click", () => {
    modal.classList.add("hidden");
  });
}


// sourceCanvas is the big mainCanvas (with boxes already drawn)
function addFrameThumbnailFromCanvas(sourceCanvas) {
  const gallery = document.getElementById("frameGallery");
  if (!gallery || !sourceCanvas) return;

  // 1) Create a full-resolution PNG from the source canvas
  const fullCanvas = document.createElement("canvas");
  fullCanvas.width = sourceCanvas.width;
  fullCanvas.height = sourceCanvas.height;

  const fctx = fullCanvas.getContext("2d");
  fctx.drawImage(sourceCanvas, 0, 0);

  // FULL-RES PNG
  const fullSrc = fullCanvas.toDataURL("image/png");

  // 2) Create an <img> for the gallery
  const img = document.createElement("img");
  img.src = fullSrc;                  // full-res data
  img.className = "frame-thumb";

  // 3) Clicking opens modal with the same full-res image
  img.addEventListener("click", () => openFrameModal(fullSrc));

  gallery.appendChild(img);
}


function setStatusBorder(status) {
  const box = document.getElementById("statusBox");
  if (status === "COMPLIANT") {
    box.style.borderColor = "#16a34a";
  } else if (status === "NON-COMPLIANT") {
    box.style.borderColor = "#dc2626";
  } else {
    box.style.borderColor = "#1f2937";
  }
}

function updateDetectionsTable(detections) {
  const tbody = document.getElementById("detTableBody");
  tbody.innerHTML = "";

  detections.forEach((det, idx) => {
    const row = document.createElement("tr");

    const idxTd = document.createElement("td");
    idxTd.textContent = String(idx + 1);

    const clsTd = document.createElement("td");
    clsTd.textContent = det.class_name;

    const confTd = document.createElement("td");
    confTd.textContent = det.conf.toFixed(2);

    const boxTd = document.createElement("td");
    const [x1, y1, x2, y2] = det.xyxy.map((v) => v.toFixed(1));
    boxTd.textContent = `[${x1}, ${y1}, ${x2}, ${y2}]`;

    row.appendChild(idxTd);
    row.appendChild(clsTd);
    row.appendChild(confTd);
    row.appendChild(boxTd);

    tbody.appendChild(row);
  });
}

function resetStatusBox() {
  document.getElementById("statusModeText").textContent = "No file uploaded.";
  document.getElementById("statusMainText").textContent = "";
  document.getElementById("reasonText").textContent = "";
  document.getElementById("classesText").textContent = "-";
  document.getElementById("countText").textContent = "0";
  document.getElementById("framesProcessedText").textContent = "0";
  document.getElementById("framesCompliantText").textContent = "0";
  document.getElementById("framesNonCompliantText").textContent = "0";
  document.getElementById("progressText").textContent = "0%";
  setStatusBorder(null);
  updateDetectionsTable([]);
}

function setProgress(percent) {
  const p = Math.max(0, Math.min(100, percent || 0));
  document.getElementById("progressText").textContent = `${p.toFixed(1)}%`;
}

function clearCanvas() {
  const ctx = mainCanvas.getContext("2d");
  mainCanvas.width = 640;
  mainCanvas.height = 360;
  ctx.fillStyle = "#020617";
  ctx.fillRect(0, 0, mainCanvas.width, mainCanvas.height);
}

function drawSourceToCanvas(source) {
  const ctx = mainCanvas.getContext("2d");
  const iw = source.videoWidth || source.width;
  const ih = source.videoHeight || source.height;
  mainCanvas.width = iw;
  mainCanvas.height = ih;
  ctx.drawImage(source, 0, 0, iw, ih);
}

// ----- ONNX Runtime initialization -----
function startModelLoader() {
  const overlay = document.getElementById("loaderOverlay");
  const bar = document.getElementById("loaderProgressBar");
  const label = document.getElementById("loaderProgressLabel");

  modelLoadProgress = 0;
  bar.style.width = "0%";
  label.textContent = "0%";
  overlay.style.display = "flex";

  // Fake smooth progress up to ~90%
  if (modelLoadTimer) clearInterval(modelLoadTimer);
  modelLoadTimer = setInterval(() => {
    if (modelLoadProgress < 90) {
      modelLoadProgress += Math.random() * 5; // 0–5%
      if (modelLoadProgress > 90) modelLoadProgress = 90;
      bar.style.width = modelLoadProgress.toFixed(0) + "%";
      label.textContent = modelLoadProgress.toFixed(0) + "%";
    }
  }, 200);
}

function finishModelLoader(success) {
  const overlay = document.getElementById("loaderOverlay");
  const bar = document.getElementById("loaderProgressBar");
  const label = document.getElementById("loaderProgressLabel");

  if (modelLoadTimer) {
    clearInterval(modelLoadTimer);
    modelLoadTimer = null;
  }

  if (success) {
    modelLoadProgress = 100;
    bar.style.width = "100%";
    label.textContent = "100%";

    // small delay so user sees 100%
    setTimeout(() => {
      overlay.style.opacity = "0";
      // fade out
      setTimeout(() => {
        overlay.style.display = "none";
      }, 300);
    }, 300);
  } else {
    // keep overlay but change text on error
    label.textContent = "Error loading model";
  }
}

async function initModel() {
  // start full-screen loader
  startModelLoader();

  try {
    // your existing logic
    session = await ort.InferenceSession.create(MODEL_PATH);
    modelInputName = session.inputNames[0];

    console.log("Model loaded:", MODEL_PATH, "input:", modelInputName);

    // enable your buttons / inputs here if you disabled them initially
    const runBtn = document.getElementById("runCheckBtn");
    if (runBtn) runBtn.disabled = false;

    const fileInput = document.getElementById("fileInput")
    if (fileInput) fileInput.disabled = false;

    // hide loader overlay (go to 100%, fade out)
    finishModelLoader(true);
  } catch (err) {
    console.error("Error loading model:", err);
    alert("Failed to load model. Please refresh the page.");
    finishModelLoader(false);
  }
}


// ----- Setup -----
function setup() {
  mainCanvas = document.getElementById("mainCanvas");
  videoElement = document.getElementById("hiddenVideo");

  clearCanvas();
  resetStatusBox();

  const fileInput = document.getElementById("fileInput");
  const runBtn = document.getElementById("runCheckBtn");
  const stopBtn = document.getElementById("stopBtn");
  const resetBtn = document.getElementById("resetBtn");
  const slider = document.getElementById("confSlider");
  const confLabel = document.getElementById("confValue");

  fileInput.addEventListener("change", handleFileChange);
  runBtn.addEventListener("click", handleRunClick);
  stopBtn.addEventListener("click", handleStopClick);
  resetBtn.addEventListener("click", handleResetClick);

  confLabel.textContent = slider.value;
  confThreshold = parseFloat(slider.value);
  slider.addEventListener("input", () => {
    confLabel.textContent = slider.value;
    confThreshold = parseFloat(slider.value);
  });

  setupFrameModal();

  initModel().catch((err) => {
    console.error("Error loading model:", err);
    alert("Failed to load model. Check console.");
  });
}

// ----- File handling (image or video) -----
function handleFileChange(event) {
  const file = event.target.files[0];
  if (!file) return;

  // Reset video processing / counters
  stopVideoProcessing();
  videoFramesProcessed = 0;
  videoFramesCompliant = 0;
  videoFramesNonCompliant = 0;
  setProgress(0);
  updateDetectionsTable([]);
  clearFrameGallery();
  const runBtn = document.getElementById("runCheckBtn");
  const stopBtn = document.getElementById("stopBtn");
  runBtn.disabled = true;
  stopBtn.disabled = true;

  if (file.type.startsWith("image/")) {
    mode = "image";
    document.getElementById("statusModeText").textContent = "Mode: Image";
    loadImageFile(file);
  } else if (file.type.startsWith("video/")) {
    mode = "video";
    document.getElementById("statusModeText").textContent = "Mode: Video";
    loadVideoFile(file);
  } else {
    alert("Please select an image or video file.");
    mode = null;
  }
}

// ----- Image loading -----
function loadImageFile(file) {
  const fileInput = document.getElementById("fileInput");
  fileInput.disabled = false; // you only asked to lock for videos

  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      imageElement = img;
      drawSourceToCanvas(img);
      document.getElementById("runCheckBtn").disabled = false;
      document.getElementById("stopBtn").disabled = true;

      updateImageStatus(
        "Image loaded. Click 'Run Check'.",
        "",
        [],
        [],
        null
      );
      setProgress(0);
      showToast("Image uploaded successfully");
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

// ----- Video loading -----
function loadVideoFile(file) {
  console.log("[video] Selected file:", file.name, file.type, file.size, "bytes");

  const fileInput = document.getElementById("fileInput");
  fileInput.disabled = true; // disable until reset

  setFileLoading(true, "Loading video into browser...");

  if (fileObjectUrl) {
    URL.revokeObjectURL(fileObjectUrl);
  }
  fileObjectUrl = URL.createObjectURL(file);
  videoElement.src = fileObjectUrl;
  videoElement.load();

  videoElement.onloadedmetadata = () => {
    console.log(
      "[video] onloadedmetadata:",
      videoElement.videoWidth,
      videoElement.videoHeight,
      "duration:",
      videoElement.duration
    );
  };

  videoElement.onloadeddata = () => {
    console.log(
      "[video] onloadeddata:",
      videoElement.videoWidth,
      videoElement.videoHeight
    );

    const vw = videoElement.videoWidth;
    const vh = videoElement.videoHeight;

    if (!vw || !vh) {
      setFileLoading(false);
      updateVideoStatus("Failed to load video (no dimensions).", "", 0, 0, 0, null, 0, []);
      return;
    }

    // draw first frame to main canvas
    drawSourceToCanvas(videoElement);

    // enable Run
    setFileLoading(false);
    document.getElementById("runCheckBtn").disabled = false;
    document.getElementById("stopBtn").disabled = true;

    updateVideoStatus(
      "Video loaded. Click 'Run Check'.",
      "",
      0,
      0,
      0,
      null,
      0,
      []
    );
    showToast("Video uploaded successfully");
  };

  videoElement.onerror = () => {
    console.error("[video] Error loading video:", videoElement.error);
    setFileLoading(false);
    updateVideoStatus(
      "Error loading video. Try an .mp4 (H.264) file.",
      "",
      0,
      0,
      0,
      null,
      0,
      []
    );
  };
}

// ----- Preprocess: image/video -> NCHW float32 tensor -----
function preprocess(source, modelInputSize = 640) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  const iw = source.videoWidth || source.width;
  const ih = source.videoHeight || source.height;

  const scale = Math.min(modelInputSize / iw, modelInputSize / ih);
  const nw = Math.round(iw * scale);
  const nh = Math.round(ih * scale);

  canvas.width = modelInputSize;
  canvas.height = modelInputSize;

  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, modelInputSize, modelInputSize);

  const dx = Math.floor((modelInputSize - nw) / 2);
  const dy = Math.floor((modelInputSize - nh) / 2);

  ctx.drawImage(source, 0, 0, iw, ih, dx, dy, nw, nh);

  const imageData = ctx.getImageData(0, 0, modelInputSize, modelInputSize);
  const { data } = imageData;

  const floatData = new Float32Array(3 * modelInputSize * modelInputSize);
  for (let i = 0; i < modelInputSize * modelInputSize; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;

    floatData[i] = r;
    floatData[i + modelInputSize * modelInputSize] = g;
    floatData[i + 2 * modelInputSize * modelInputSize] = b;
  }

  const tensor = new ort.Tensor(
    "float32",
    floatData,
    [1, 3, modelInputSize, modelInputSize]
  );

  return {
    tensor,
    modelSize: modelInputSize,
    scale,
    dx,
    dy,
    origWidth: iw,
    origHeight: ih
  };
}

// ----- Parse ONNX output [1, N, 6] -----
function parseDetections(outputTensor, prep) {
  const data = outputTensor.data;
  const dims = outputTensor.dims; // [1, N, 6]
  const numDetections = dims[1];
  const stride = 6;

  const detections = [];

  for (let i = 0; i < numDetections; i++) {
    const offset = i * stride;
    const x1 = data[offset + 0];
    const y1 = data[offset + 1];
    const x2 = data[offset + 2];
    const y2 = data[offset + 3];
    const score = data[offset + 4];
    const clsIdFloat = data[offset + 5];

    if (score < confThreshold) continue;

    const clsId = Math.round(clsIdFloat);
    const className = CLASS_NAMES[clsId] || `class_${clsId}`;

    const { scale, dx, dy, origWidth, origHeight } = prep;

    let boxX1 = (x1 - dx) / scale;
    let boxY1 = (y1 - dy) / scale;
    let boxX2 = (x2 - dx) / scale;
    let boxY2 = (y2 - dy) / scale;

    boxX1 = Math.max(0, Math.min(origWidth - 1, boxX1));
    boxY1 = Math.max(0, Math.min(origHeight - 1, boxY1));
    boxX2 = Math.max(0, Math.min(origWidth - 1, boxX2));
    boxY2 = Math.max(0, Math.min(origHeight - 1, boxY2));

    detections.push({
      xyxy: [boxX1, boxY1, boxX2, boxY2],
      conf: score,
      class_id: clsId,
      class_name: className
    });
  }

  return detections;
}

// ----- Draw detections on main canvas -----
function drawDetections(source, detections, status, reason) {
  const ctx = mainCanvas.getContext("2d");
  const iw = source.videoWidth || source.width;
  const ih = source.videoHeight || source.height;

  mainCanvas.width = iw;
  mainCanvas.height = ih;

  ctx.drawImage(source, 0, 0, iw, ih);

  const bannerHeight = 50;
  const color = status === "COMPLIANT" ? "#16a34a" : "#dc2626";

  ctx.fillStyle = color;
  ctx.fillRect(0, 0, mainCanvas.width, bannerHeight);

  ctx.fillStyle = "white";
  ctx.font = "bold 20px system-ui";
  const text = status ? `${status} - ${reason}` : reason || "";
  ctx.fillText(text, 10, 32);

  ctx.lineWidth = 2;
  ctx.font = "14px system-ui";

  detections.forEach((det) => {
    const [x1, y1, x2, y2] = det.xyxy;
    const w = x2 - x1;
    const h = y2 - y1;

    ctx.strokeStyle = "#22c55e";
    ctx.strokeRect(x1, y1, w, h);

    const label = `${det.class_name} ${det.conf.toFixed(2)}`;
    ctx.fillStyle = "#22c55e";
    const textWidth = ctx.measureText(label).width;
    const textHeight = 16;
    const lx = x1;
    const ly = Math.max(0, y1 - textHeight - 4);

    ctx.fillRect(lx, ly, textWidth + 8, textHeight + 4);

    ctx.fillStyle = "black";
    ctx.fillText(label, lx + 4, ly + textHeight);
  });
}

// ----- Status updaters -----
function updateImageStatus(statusText, reason, classes, detections, status) {
  document.getElementById("statusModeText").textContent = "Mode: Image";
  document.getElementById("statusMainText").textContent = statusText || "";
  document.getElementById("reasonText").textContent = reason || "";
  document.getElementById("classesText").textContent =
    classes.length ? classes.join(", ") : "-";
  document.getElementById("countText").textContent =
    detections.length.toString();

  const framesProcessedEl = document.getElementById("framesProcessedText");
  const framesCompliantEl = document.getElementById("framesCompliantText");
  const framesNonCompliantEl = document.getElementById(
    "framesNonCompliantText"
  );

  // If we have a final status (COMPLIANT / NON-COMPLIANT),
  // treat this image as 1 processed "frame"
  const processed =
    status === "COMPLIANT" || status === "NON-COMPLIANT";

  if (processed) {
    framesProcessedEl.textContent = "1";
    framesCompliantEl.textContent = status === "COMPLIANT" ? "1" : "0";
    framesNonCompliantEl.textContent = status === "NON-COMPLIANT" ? "1" : "0";
  } else {
    // Just loaded, not yet run
    framesProcessedEl.textContent = "0";
    framesCompliantEl.textContent = "0";
    framesNonCompliantEl.textContent = "0";
  }

  // progress is set by caller (0% on load, 100% after inference)
  updateDetectionsTable(detections);
  setStatusBorder(status);
}


function updateVideoStatus(
  frameStatusText,
  reason,
  framesProcessed,
  compliant,
  nonCompliant,
  status,
  progressPercent,
  detections
) {
  document.getElementById("statusModeText").textContent = "Mode: Video";
  document.getElementById("statusMainText").textContent =
    frameStatusText || "";
  document.getElementById("reasonText").textContent = reason || "";
  document.getElementById("classesText").textContent = "-";
  document.getElementById("countText").textContent =
    detections.length.toString();
  document.getElementById("framesProcessedText").textContent =
    framesProcessed.toString();
  document.getElementById("framesCompliantText").textContent =
    compliant.toString();
  document.getElementById("framesNonCompliantText").textContent =
    nonCompliant.toString();
  setProgress(progressPercent || 0);
  updateDetectionsTable(detections);
  setStatusBorder(status);
}

// ----- Run / Stop / Reset handlers -----
async function handleRunClick() {
  if (!session || !mode) return;

  const runBtn = document.getElementById("runCheckBtn");
  const stopBtn = document.getElementById("stopBtn");

  if (mode === "image") {
    if (!imageElement) return;
    runBtn.disabled = true;
    stopBtn.disabled = true;

    try {
      const prep = preprocess(imageElement, 640);
      const feeds = {};
      feeds[modelInputName] = prep.tensor;

      const results = await session.run(feeds);
      const outputName = session.outputNames[0];
      const outputTensor = results[outputName];

      const detections = parseDetections(outputTensor, prep);
      currentDetections = detections;

      const classesSet = new Set(detections.map((d) => d.class_name));
      const { status, reason } = decideCompliance(classesSet);

      drawDetections(imageElement, detections, status, reason);
      updateImageStatus(
        `Status: ${status}`,
        reason,
        Array.from(classesSet),
        detections,
        status
      );
      setProgress(100);
    } catch (err) {
      console.error("Error during image inference:", err);
      alert("Error during inference. Check console.");
    } finally {
      runBtn.disabled = false;
    }
  } else if (mode === "video") {
    startVideoProcessing();
  }
}

function handleStopClick() {
  stopVideoProcessing();
}

function handleResetClick() {
  stopVideoProcessing();

  const fileInput = document.getElementById("fileInput");
  const runBtn = document.getElementById("runCheckBtn");
  const stopBtn = document.getElementById("stopBtn");

  fileInput.value = "";
  fileInput.disabled = false;
  runBtn.disabled = true;
  stopBtn.disabled = true;

  mode = null;
  imageElement = null;

  if (fileObjectUrl) {
    URL.revokeObjectURL(fileObjectUrl);
    fileObjectUrl = null;
  }

  videoElement.src = "";
  videoFramesProcessed = 0;
  videoFramesCompliant = 0;
  videoFramesNonCompliant = 0;
  currentDetections = [];
  setProgress(0);
  clearCanvas();
  clearFrameGallery();
  resetStatusBox();
}

// ----- Video processing -----
function startVideoProcessing() {
  if (!session || !videoElement || !videoElement.src) return;
  if (videoProcessing) return;

  videoFramesProcessed = 0;
  videoFramesCompliant = 0;
  videoFramesNonCompliant = 0;
  setProgress(0);

  videoProcessing = true;
  document.getElementById("runCheckBtn").disabled = true;
  document.getElementById("stopBtn").disabled = false;

  videoElement.currentTime = 0;
  videoElement
    .play()
    .then(() => {
      videoTimerId = setInterval(processVideoFrame, VIDEO_INTERVAL_MS);
    })
    .catch((err) => {
      console.error("Error playing video:", err);
      updateVideoStatus(
        "Error starting video playback.",
        String(err),
        0,
        0,
        0,
        null,
        0,
        []
      );
      stopVideoProcessing();
    });
}

function stopVideoProcessing() {
  if (!videoProcessing) return;
  videoProcessing = false;

  if (videoTimerId) {
    clearInterval(videoTimerId);
    videoTimerId = null;
  }

  if (videoElement && !videoElement.paused) {
    videoElement.pause();
  }

  document.getElementById("runCheckBtn").disabled = false;
  document.getElementById("stopBtn").disabled = true;
}

async function processVideoFrame() {
  if (!videoProcessing || !videoElement) return;

  // If video finished, show final status and stop
  if (videoElement.ended) {
    updateVideoStatus(
      "Video finished.",
      "",
      videoFramesProcessed,
      videoFramesCompliant,
      videoFramesNonCompliant,
      null,
      100,
      currentDetections
    );
    stopVideoProcessing();
    return;
  }

  // Make sure there is a decodable frame
  // HAVE_CURRENT_DATA (2) or higher is needed
  if (videoElement.readyState < 2) {
    return; // skip this tick, wait for more data
  }

  try {
    // 🔹 1. SNAPSHOT CURRENT VIDEO FRAME TO AN OFFSCREEN CANVAS
    const fw = videoElement.videoWidth;
    const fh = videoElement.videoHeight;
    if (!fw || !fh) return;

    const frameCanvas = document.createElement("canvas");
    frameCanvas.width = fw;
    frameCanvas.height = fh;
    const fctx = frameCanvas.getContext("2d");
    fctx.drawImage(videoElement, 0, 0, fw, fh);

    // 🔹 2. RUN YOLO ON THIS SNAPSHOT (NOT DIRECTLY ON <video>)
    const prep = preprocess(frameCanvas, 640);
    const feeds = {};
    feeds[modelInputName] = prep.tensor;

    const results = await session.run(feeds);
    const outputName = session.outputNames[0];
    const outputTensor = results[outputName];

    const detections = parseDetections(outputTensor, prep);
    currentDetections = detections;

    const classesSet = new Set(detections.map((d) => d.class_name));
    const { status, reason } = decideCompliance(classesSet);

    // 🔹 3. UPDATE COUNTERS
    videoFramesProcessed++;
    if (status === "COMPLIANT") videoFramesCompliant++;
    else videoFramesNonCompliant++;

    // 🔹 4. DRAW BOXES ON THE SAME SNAPSHOT (PERFECTLY SYNCED)
    drawDetections(frameCanvas, detections, status, reason);

    // Add a thumbnail of this annotated frame to the gallery
    addFrameThumbnailFromCanvas(mainCanvas);

    // 🔹 5. UPDATE PROGRESS USING currentTime / duration
    let progress = 0;
    if (videoElement.duration > 0) {
      progress = (videoElement.currentTime / videoElement.duration) * 100;
    }

    updateVideoStatus(
      `Current frame: ${status}`,
      reason,
      videoFramesProcessed,
      videoFramesCompliant,
      videoFramesNonCompliant,
      status,
      progress,
      detections
    );
  } catch (err) {
    console.error("Error during video frame inference:", err);
    updateVideoStatus(
      "Error during video processing.",
      String(err),
      videoFramesProcessed,
      videoFramesCompliant,
      videoFramesNonCompliant,
      null,
      0,
      currentDetections
    );
    stopVideoProcessing();
  }
}

// ----- Init -----
document.addEventListener("DOMContentLoaded", setup);
