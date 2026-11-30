(() => {
  "use strict";

  const FALLBACK_CLASSES = ["metal", "organic", "paper", "plastic"];
  const DISPLAY_NAMES = { metal: "Metal", organic: "Organic", paper: "Paper", plastic: "Plastic" };
  const CLASS_COLORS = { metal: "#64748b", organic: "#16a34a", paper: "#d97706", plastic: "#0891b2" };
  const MODEL_URL = "/model/model.json";
  const THRESHOLD_KEY = "ecosort.threshold";
  const SESSION_HISTORY_KEY = "ecosort.session.history";
  const SESSION_ID_KEY = "ecosort.session.id";
  const MAX_HISTORY = 100;

  const state = {
    model: null,
    modelInfo: null,
    backend: null,
    inputSize: 160,
    classes: FALLBACK_CLASSES.slice(),
    displayNames: { ...DISPLAY_NAMES },
    threshold: 0.6,
    thresholdStored: false,
    stream: null,
    videoReady: false,
    busy: false,
    lastEntry: null,
    history: [],
    sessionId: "",
    datasetLoaded: false,
    datasetLoading: false,
    feedbackStatsLoaded: false,
  };

  const $ = (id) => document.getElementById(id);
  const refs = {};

  /* ------------------------------- utilities ------------------------------- */

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function percent(value, digits = 1) {
    return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—";
  }

  function formatInt(value) {
    return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString() : "—";
  }

  function formatBytes(bytes) {
    if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "—";
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${bytes} B`;
  }

  function classColor(label) {
    return CLASS_COLORS[label] || "#059669";
  }

  function classDisplay(label) {
    return state.displayNames[label] || DISPLAY_NAMES[label] || label;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function showToast(message, isError = false) {
    const toast = refs.toast;
    toast.textContent = message;
    toast.classList.toggle("is-error", isError);
    toast.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      toast.hidden = true;
    }, 3600);
  }

  function setModelStatus(status, text) {
    refs.modelPill.dataset.status = status;
    refs.modelPillText.textContent = text;
  }

  function sessionId() {
    try {
      let id = sessionStorage.getItem(SESSION_ID_KEY);
      if (!id) {
        id = window.crypto && crypto.randomUUID
          ? crypto.randomUUID()
          : `s_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
        sessionStorage.setItem(SESSION_ID_KEY, id);
      }
      return id;
    } catch {
      return `s_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
    }
  }

  function loadHistory() {
    try {
      const raw = sessionStorage.getItem(SESSION_HISTORY_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter((entry) => entry && typeof entry.label === "string" && Number.isFinite(entry.confidence));
    } catch {
      return [];
    }
  }

  function persistHistory() {
    try {
      sessionStorage.setItem(SESSION_HISTORY_KEY, JSON.stringify(state.history.slice(0, MAX_HISTORY)));
    } catch (error) {
      console.warn("Could not persist session history", error);
    }
  }

  function loadThreshold() {
    try {
      const raw = localStorage.getItem(THRESHOLD_KEY);
      if (raw !== null) {
        const value = parseFloat(raw);
        if (Number.isFinite(value) && value >= 0.3 && value <= 0.95) {
          state.threshold = value;
          state.thresholdStored = true;
        }
      }
    } catch {
      /* localStorage can be unavailable; keep the default */
    }
  }

  function syncThresholdUI() {
    if (!refs.thresholdRange) return;
    refs.thresholdRange.value = String(Math.round(state.threshold * 100));
    refs.thresholdValue.textContent = `${Math.round(state.threshold * 100)}%`;
  }

  /* --------------------------------- startup -------------------------------- */

  async function init() {
    refs.toast = $("toast");
    refs.modelPill = $("modelPill");
    refs.modelPillText = $("modelPillText");
    refs.navLinks = Array.from(document.querySelectorAll("[data-nav]"));
    refs.pages = Array.from(document.querySelectorAll("[data-page]"));
    refs.thresholdRange = $("thresholdRange");
    refs.thresholdValue = $("thresholdValue");
    refs.video = $("video");
    refs.videoShell = $("videoShell");
    refs.videoPlaceholder = $("videoPlaceholder");
    refs.cameraState = $("cameraState");
    refs.cameraError = $("cameraError");
    refs.startCameraBtn = $("startCameraBtn");
    refs.stopCameraBtn = $("stopCameraBtn");
    refs.captureBtn = $("captureBtn");
    refs.inferenceOverlay = $("inferenceOverlay");
    refs.resultEmpty = $("resultEmpty");
    refs.resultBody = $("resultBody");
    refs.resultStatus = $("resultStatus");
    refs.capturedImage = $("capturedImage");
    refs.verdictBox = $("verdictBox");
    refs.predictedClass = $("predictedClass");
    refs.confidenceValue = $("confidenceValue");
    refs.verdictNote = $("verdictNote");
    refs.probabilityList = $("probabilityList");
    refs.feedbackActions = $("feedbackActions");
    refs.feedbackCorrection = $("feedbackCorrection");
    refs.feedbackYes = $("feedbackYes");
    refs.feedbackNo = $("feedbackNo");
    refs.trueLabelSelect = $("trueLabelSelect");
    refs.feedbackSubmit = $("feedbackSubmit");
    refs.feedbackStatus = $("feedbackStatus");
    refs.resetResultBtn = $("resetResultBtn");
    refs.historyBody = $("historyBody");
    refs.historyTable = $("historyTable");
    refs.historyEmpty = $("historyEmpty");
    refs.categoryChart = $("categoryChart");
    refs.confidenceChart = $("confidenceChart");
    refs.categoryChartTotal = $("categoryChartTotal");
    refs.statTotal = $("statTotal");
    refs.statTotalFoot = $("statTotalFoot");
    refs.statConfidence = $("statConfidence");
    refs.statFeedback = $("statFeedback");
    refs.statFeedbackFoot = $("statFeedbackFoot");
    refs.statFeedbackAccuracy = $("statFeedbackAccuracy");
    refs.serverFeedbackStats = $("serverFeedbackStats");
    refs.heroAccuracy = $("heroAccuracy");
    refs.heroF1 = $("heroF1");
    refs.heroInput = $("heroInput");
    refs.heroBackend = $("heroBackend");
    refs.heroDataset = $("heroDataset");
    refs.datasetError = $("datasetError");
    refs.confusionImage = $("confusionImage");
    refs.historyImage = $("historyImage");
    refs.samplesImage = $("samplesImage");
    refs.qualityList = $("qualityList");
    refs.exportList = $("exportList");
    refs.sourceList = $("sourceList");
    refs.esp32Notice = $("esp32Notice");

    state.history = loadHistory();
    state.sessionId = sessionId();
    loadThreshold();
    syncThresholdUI();
    bindNavigation();
    bindCamera();
    bindFeedback();
    bindThreshold();
    bindSession();
    renderDashboard();
    renderDatasetPlaceholders();

    window.addEventListener("hashchange", route);
    route();

    const infoTask = fetchModelInfo().catch((error) => {
      console.warn("Model info unavailable", error);
      markHeroUnavailable();
      return null;
    });
    const modelTask = loadModel();

    await Promise.allSettled([infoTask, modelTask]);
    updateCameraButtons();
    if (location.hash === "#dataset") loadDatasetPage();
    if (location.hash === "#testing") loadServerFeedbackStats();
  }

  function bindNavigation() {
    refs.navLinks.forEach((link) => {
      link.addEventListener("click", () => {
        // hashchange performs the actual routing
      });
    });
    $("reloadDatasetBtn").addEventListener("click", () => loadDatasetPage(true));
  }

  function route() {
    const hash = (location.hash || "#home").replace("#", "");
    const target = ["home", "detect", "testing", "dataset"].includes(hash) ? hash : "home";
    refs.pages.forEach((page) => page.classList.toggle("active", page.dataset.page === target));
    refs.navLinks.forEach((link) => link.classList.toggle("active", link.dataset.nav === target));
    if (target !== "detect") stopCamera(true);
    if (target === "testing") loadServerFeedbackStats();
    if (target === "dataset") loadDatasetPage();
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  /* --------------------------------- model ---------------------------------- */

  async function loadModel() {
    setModelStatus("loading", "Loading model");
    if (typeof tf === "undefined") {
      setModelStatus("error", "TF.js unavailable");
      showToast("TensorFlow.js failed to load. Check frontend/vendor/tf.min.js.", true);
      return;
    }
    try {
      await tf.ready();
      state.backend = tf.getBackend();
      state.model = await tf.loadGraphModel(MODEL_URL);
      try {
        tf.tidy(() => {
          const zero = tf.zeros([1, state.inputSize, state.inputSize, 3], "float32");
          const output = runModel(zero);
          output.dataSync();
        });
      } catch (warmupError) {
        console.warn("Model warm-up failed", warmupError);
      }
      setModelStatus("ready", `Model ready · ${state.backend.toUpperCase()}`);
      if (refs.heroBackend) refs.heroBackend.textContent = `${state.backend.toUpperCase()} inference`;
    } catch (error) {
      console.error("Model load failed", error);
      state.model = null;
      setModelStatus("error", "Model unavailable");
      showToast("The TF.js model could not be loaded. Run training/export_models.py, then restart the server.", true);
    }
    updateCameraButtons();
  }

  function runModel(inputTensor) {
    const model = state.model;
    try {
      let output = model.predict(inputTensor);
      if (Array.isArray(output)) output = output[0];
      return output;
    } catch (predictError) {
      const inputName = model.inputs && model.inputs[0] ? model.inputs[0].name : "input";
      let output = model.execute({ [inputName]: inputTensor });
      if (Array.isArray(output)) output = output[0];
      return output;
    }
  }

  async function fetchModelInfo(force = false) {
    if (state.modelInfo && !force) return state.modelInfo;
    const response = await fetch("/api/model-info", { cache: "no-store" });
    if (!response.ok) throw new Error(`Model info request failed (${response.status})`);
    const info = await response.json();
    state.modelInfo = info;
    if (Array.isArray(info.classes) && info.classes.length === 4) state.classes = info.classes.slice();
    if (info.display_names) state.displayNames = { ...DISPLAY_NAMES, ...info.display_names };
    if (Number.isFinite(info.input_size)) state.inputSize = info.input_size;
    if (!state.thresholdStored && Number.isFinite(info.confidence_threshold)) {
      state.threshold = info.confidence_threshold;
      syncThresholdUI();
    }
    renderHomeStats();
    return info;
  }

  function renderHomeStats() {
    const info = state.modelInfo;
    if (!info) return;
    const metrics = info.test_metrics || {};
    refs.heroAccuracy.textContent = percent(metrics.accuracy);
    refs.heroAccuracy.classList.remove("loading-text");
    refs.heroF1.textContent = percent(metrics.macro_f1);
    refs.heroF1.classList.remove("loading-text");
    refs.heroInput.textContent = `${state.inputSize} × ${state.inputSize} RGB`;
    const totals = info.dataset && info.dataset.totals;
    if (totals && totals.images) refs.heroDataset.textContent = `${formatInt(totals.images)} images`;
  }

  function markHeroUnavailable() {
    refs.heroAccuracy.textContent = "Backend offline";
    refs.heroAccuracy.classList.remove("loading-text");
    refs.heroF1.textContent = "—";
    refs.heroF1.classList.remove("loading-text");
    refs.heroBackend.textContent = "Metadata unavailable";
  }

  /* --------------------------------- camera --------------------------------- */

  function bindCamera() {
    refs.startCameraBtn.addEventListener("click", startCamera);
    refs.stopCameraBtn.addEventListener("click", () => stopCamera(false));
    refs.captureBtn.addEventListener("click", captureAndPredict);
    refs.resetResultBtn.addEventListener("click", resetResult);
    refs.video.addEventListener("loadedmetadata", () => {
      state.videoReady = refs.video.videoWidth > 0;
      updateCameraButtons();
    });
  }

  function updateCameraButtons() {
    const live = Boolean(state.stream) && state.videoReady;
    refs.startCameraBtn.disabled = Boolean(state.stream) || state.busy;
    refs.stopCameraBtn.disabled = !state.stream;
    refs.captureBtn.disabled = !live || !state.model || state.busy;
  }

  function setCameraError(message) {
    if (!message) {
      refs.cameraError.hidden = true;
      refs.cameraError.textContent = "";
      return;
    }
    refs.cameraError.textContent = message;
    refs.cameraError.hidden = false;
  }

  async function startCamera() {
    setCameraError("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraError("This browser does not expose the camera API. Use a recent Chrome, Edge, Firefox or Safari over localhost or HTTPS.");
      return;
    }
    refs.startCameraBtn.disabled = true;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      state.stream = stream;
      refs.video.srcObject = stream;
      await refs.video.play();
      state.videoReady = refs.video.videoWidth > 0;
      if (!state.videoReady) {
        await new Promise((resolve) => {
          const timer = setTimeout(resolve, 1500);
          refs.video.addEventListener("loadedmetadata", () => {
            clearTimeout(timer);
            resolve();
          }, { once: true });
        });
        state.videoReady = refs.video.videoWidth > 0;
      }
      refs.videoShell.dataset.state = "live";
      refs.cameraState.dataset.state = "live";
      refs.cameraState.textContent = "Camera live";
      setCameraError("");
    } catch (error) {
      console.error("Camera error", error);
      state.stream = null;
      refs.videoShell.dataset.state = "off";
      refs.cameraState.dataset.state = "error";
      refs.cameraState.textContent = "Camera error";
      const messages = {
        NotAllowedError: "Camera permission was denied. Allow camera access for this site in your browser settings, then reload the page.",
        PermissionDeniedError: "Camera permission was denied. Allow camera access for this site and reload.",
        NotFoundError: "No camera was found. Connect a webcam or use a device with a camera.",
        DevicesNotFoundError: "No camera was found on this device.",
        NotReadableError: "The camera is already in use by another application. Close it and try again.",
        TrackStartError: "The camera could not be started. Close other apps using it and retry.",
        OverconstrainedError: "The requested camera settings are not supported. Try another camera.",
        SecurityError: "Camera access is blocked because the page is not a secure context. Use http://localhost or HTTPS.",
      };
      setCameraError(messages[error.name] || `Camera could not start (${error.name || "unknown error"}). Check browser permissions and that the page is opened via localhost.`);
    } finally {
      updateCameraButtons();
    }
  }

  function stopCamera(silent) {
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
    if (refs.video) refs.video.srcObject = null;
    state.videoReady = false;
    if (refs.videoShell) refs.videoShell.dataset.state = "off";
    if (refs.cameraState) {
      refs.cameraState.dataset.state = "off";
      refs.cameraState.textContent = "Camera off";
    }
    if (!silent) setCameraError("");
    updateCameraButtons();
  }

  function captureFrame() {
    const video = refs.video;
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) throw new Error("Camera frame is not ready yet.");
    const side = Math.min(width, height);
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 480;
    const context = canvas.getContext("2d");
    context.drawImage(
      video,
      (width - side) / 2,
      (height - side) / 2,
      side,
      side,
      0,
      0,
      480,
      480
    );
    return canvas;
  }

  function makeThumbnail(canvas) {
    const thumb = document.createElement("canvas");
    thumb.width = 128;
    thumb.height = 128;
    const context = thumb.getContext("2d");
    context.drawImage(canvas, 0, 0, 128, 128);
    try {
      return thumb.toDataURL("image/jpeg", 0.7);
    } catch {
      return "";
    }
  }

  async function captureAndPredict() {
    if (!state.model) {
      showToast("The model is not ready yet.", true);
      return;
    }
    if (state.busy) return;
    let canvas;
    try {
      canvas = captureFrame();
    } catch (error) {
      showToast(error.message, true);
      return;
    }

    state.busy = true;
    refs.inferenceOverlay.hidden = false;
    refs.resultStatus.dataset.status = "running";
    refs.resultStatus.textContent = "Analysing";
    updateCameraButtons();

    try {
      const probabilities = await predictCanvas(canvas);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
      const entry = buildEntry(probabilities, dataUrl, makeThumbnail(canvas));
      state.lastEntry = entry;
      state.history.unshift(entry);
      state.history = state.history.slice(0, MAX_HISTORY);
      persistHistory();
      renderResult(entry, dataUrl);
      renderDashboard();
      showResultBody();
    } catch (error) {
      console.error("Inference failed", error);
      refs.resultStatus.dataset.status = "idle";
      refs.resultStatus.textContent = "Error";
      showToast(`Prediction failed: ${error.message}`, true);
    } finally {
      state.busy = false;
      refs.inferenceOverlay.hidden = true;
      updateCameraButtons();
    }
  }

  async function predictCanvas(canvas) {
    if (!state.model) throw new Error("Model is not loaded.");
    const values = tf.tidy(() => {
      const raw = tf.browser.fromPixels(canvas, 3).toFloat();
      const resized = tf.image.resizeBilinear(raw, [state.inputSize, state.inputSize], false);
      const batched = resized.expandDims(0);
      const output = runModel(batched);
      if (output.shape[output.shape.length - 1] !== state.classes.length) {
        throw new Error(`Unexpected model output shape ${output.shape}`);
      }
      return Array.from(output.dataSync());
    });
    if (!values.length || values.some((value) => !Number.isFinite(value))) {
      throw new Error("Model returned invalid values.");
    }
    const clipped = values.map((value) => Math.max(0, value));
    const total = clipped.reduce((sum, value) => sum + value, 0);
    if (total <= 0) throw new Error("Model returned zero probabilities.");
    return clipped.map((value) => value / total);
  }

  function buildEntry(probabilities, dataUrl, thumb) {
    let bestIndex = 0;
    probabilities.forEach((value, index) => {
      if (value > probabilities[bestIndex]) bestIndex = index;
    });
    const label = state.classes[bestIndex];
    const confidence = probabilities[bestIndex];
    const probabilityMap = {};
    state.classes.forEach((name, index) => {
      probabilityMap[name] = Number(probabilities[index].toFixed(6));
    });
    return {
      id: window.crypto && crypto.randomUUID ? crypto.randomUUID() : `p_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
      time: new Date().toISOString(),
      label,
      confidence,
      uncertain: confidence < state.threshold,
      threshold: state.threshold,
      probabilities: probabilityMap,
      thumb,
      source: "browser",
      feedback: null,
      trueLabel: null,
    };
  }

  function showResultBody() {
    refs.resultEmpty.hidden = true;
    refs.resultBody.hidden = false;
  }

  function resetResult() {
    state.lastEntry = null;
    refs.resultBody.hidden = true;
    refs.resultEmpty.hidden = false;
    refs.resultStatus.dataset.status = "idle";
    refs.resultStatus.textContent = "Waiting";
    refs.feedbackStatus.hidden = true;
    refs.feedbackStatus.textContent = "";
  }

  function renderResult(entry, dataUrl) {
    refs.capturedImage.src = dataUrl;
    refs.capturedImage.alt = `Captured frame predicted as ${classDisplay(entry.label)}`;
    refs.verdictBox.style.setProperty("--cat", classColor(entry.label));
    refs.predictedClass.textContent = classDisplay(entry.label);
    refs.confidenceValue.textContent = percent(entry.confidence, 0);

    const uncertain = entry.confidence < state.threshold;
    refs.resultStatus.dataset.status = uncertain ? "uncertain" : "confident";
    refs.resultStatus.textContent = uncertain ? "Uncertain" : "Confident";
    refs.verdictNote.textContent = uncertain
      ? "Uncertain prediction. Please try another image."
      : `Above your ${Math.round(state.threshold * 100)}% confidence threshold.`;
    refs.verdictNote.classList.toggle("is-warning", uncertain);

    refs.probabilityList.replaceChildren();
    state.classes.forEach((label, index) => {
      const value = entry.probabilities[label];
      const row = el("div", `prob-row${label === entry.label ? " top" : ""}`);
      row.style.setProperty("--cat", classColor(label));
      row.append(el("span", "prob-label", classDisplay(label)));
      const track = el("span", "prob-track");
      const fill = el("span", "prob-fill");
      fill.style.width = `${clamp(value * 100, 0, 100).toFixed(1)}%`;
      track.append(fill);
      row.append(track);
      row.append(el("span", "prob-value", percent(value, 1)));
      refs.probabilityList.append(row);
    });

    refs.feedbackActions.hidden = false;
    refs.feedbackCorrection.hidden = true;
    refs.feedbackStatus.hidden = true;
    refs.feedbackStatus.textContent = "";
    refs.feedbackStatus.classList.remove("is-error");
    refs.feedbackYes.disabled = false;
    refs.feedbackNo.disabled = false;
    refs.trueLabelSelect.replaceChildren();
    state.classes.forEach((label) => {
      if (label === entry.label) return;
      const option = el("option", "", classDisplay(label));
      option.value = label;
      refs.trueLabelSelect.append(option);
    });
  }

  /* -------------------------------- feedback -------------------------------- */

  function bindFeedback() {
    refs.feedbackYes.addEventListener("click", () => submitFeedback(true));
    refs.feedbackNo.addEventListener("click", () => {
      refs.feedbackCorrection.hidden = false;
      refs.feedbackCorrection.scrollIntoView({ behavior: "smooth", block: "nearest" });
      refs.trueLabelSelect.focus();
    });
    refs.feedbackSubmit.addEventListener("click", () => {
      const trueLabel = refs.trueLabelSelect.value;
      if (!trueLabel) {
        showToast("Select the correct category first.", true);
        return;
      }
      submitFeedback(false, trueLabel);
    });
    refs.resetResultBtn.addEventListener("click", resetResult);
  }

  async function submitFeedback(correct, trueLabel = null) {
    const entry = state.lastEntry;
    if (!entry || entry.feedback) return;
    if (!correct && !trueLabel) return;
    entry.feedback = correct ? "correct" : "incorrect";
    entry.trueLabel = correct ? entry.label : trueLabel;
    persistHistory();

    refs.feedbackActions.hidden = true;
    refs.feedbackCorrection.hidden = true;
    refs.feedbackStatus.hidden = false;
    refs.feedbackStatus.classList.remove("is-error");
    refs.feedbackStatus.textContent = "Saving feedback…";

    const payload = {
      session_id: state.sessionId,
      predicted_label: entry.label,
      confidence: Number(entry.confidence.toFixed(6)),
      correct: Boolean(correct),
      true_label: correct ? null : trueLabel,
      threshold: entry.threshold,
      client_time: entry.time,
    };

    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`Server rejected feedback (${response.status}): ${detail.slice(0, 120)}`);
      }
      refs.feedbackStatus.textContent = "Feedback saved. Thank you — it is stored separately from the dataset.";
      showToast("Feedback saved");
      loadServerFeedbackStats(true);
    } catch (error) {
      console.warn("Feedback not stored on server", error);
      refs.feedbackStatus.classList.add("is-error");
      refs.feedbackStatus.textContent = "Feedback kept in this browser session, but the server was not reachable.";
      showToast("Feedback saved locally only.", true);
    }
    renderDashboard();
  }

  /* -------------------------------- threshold ------------------------------- */

  function bindThreshold() {
    refs.thresholdRange.addEventListener("input", () => {
      const value = clamp(parseInt(refs.thresholdRange.value, 10) / 100, 0.3, 0.95);
      state.threshold = value;
      state.thresholdStored = true;
      syncThresholdUI();
      try {
        localStorage.setItem(THRESHOLD_KEY, String(value));
      } catch {
        /* ignore storage failures */
      }
      if (state.lastEntry && !refs.resultBody.hidden) refreshThresholdOnResult();
    });
  }

  function refreshThresholdOnResult() {
    const entry = state.lastEntry;
    if (!entry) return;
    const uncertain = entry.confidence < state.threshold;
    refs.resultStatus.dataset.status = uncertain ? "uncertain" : "confident";
    refs.resultStatus.textContent = uncertain ? "Uncertain" : "Confident";
    refs.verdictNote.textContent = uncertain
      ? "Uncertain prediction. Please try another image."
      : `Above your ${Math.round(state.threshold * 100)}% confidence threshold.`;
    refs.verdictNote.classList.toggle("is-warning", uncertain);
  }

  /* -------------------------------- dashboard ------------------------------- */

  function bindSession() {
    $("resetSessionBtn").addEventListener("click", () => {
      if (!state.history.length) return;
      if (!window.confirm("Clear the prediction history for this browser session? Feedback already saved on the server is not deleted.")) return;
      state.history = [];
      state.lastEntry = null;
      persistHistory();
      try {
        sessionStorage.removeItem(SESSION_ID_KEY);
      } catch {
        /* ignore */
      }
      state.sessionId = sessionId();
      resetResult();
      renderDashboard();
      showToast("Session cleared");
    });
  }

  function renderDashboard() {
    const history = state.history;
    refs.statTotal.textContent = String(history.length);
    if (history.length) {
      const last = new Date(history[0].time);
      refs.statTotalFoot.textContent = `Last capture ${last.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
    } else {
      refs.statTotalFoot.textContent = "No captures yet";
    }

    const averageConfidence = history.length
      ? history.reduce((sum, entry) => sum + entry.confidence, 0) / history.length
      : null;
    refs.statConfidence.textContent = averageConfidence === null ? "—" : percent(averageConfidence, 1);

    const withFeedback = history.filter((entry) => entry.feedback);
    const correctCount = withFeedback.filter((entry) => entry.feedback === "correct").length;
    refs.statFeedback.textContent = String(withFeedback.length);
    refs.statFeedbackFoot.textContent = withFeedback.length ? `${correctCount} confirmed correct` : "Yes / No responses";
    refs.statFeedbackAccuracy.textContent = withFeedback.length
      ? percent(correctCount / withFeedback.length, 1)
      : "—";

    renderCategoryChart(history);
    renderConfidenceChart(history);
    renderHistoryTable(history);
  }

  function renderCategoryChart(history) {
    const counts = Object.fromEntries(state.classes.map((label) => [label, 0]));
    history.forEach((entry) => {
      if (counts[entry.label] !== undefined) counts[entry.label] += 1;
    });
    const total = history.length;
    refs.categoryChartTotal.textContent = `${total} total`;
    refs.categoryChart.replaceChildren();
    state.classes.forEach((label) => {
      const count = counts[label];
      const row = el("div", "chart-row");
      row.style.setProperty("--cat", classColor(label));
      row.append(el("span", "chart-label", classDisplay(label)));
      const track = el("div", "chart-track");
      const fill = el("div", "chart-fill");
      fill.style.width = `${total ? (count / total) * 100 : 0}%`;
      track.append(fill);
      row.append(track);
      row.append(el("span", "chart-count", String(count)));
      refs.categoryChart.append(row);
    });
  }

  function renderConfidenceChart(history) {
    const bins = new Array(10).fill(0);
    history.forEach((entry) => {
      const index = clamp(Math.floor(entry.confidence * 10), 0, 9);
      bins[index] += 1;
    });
    const max = Math.max(...bins, 1);
    refs.confidenceChart.replaceChildren();
    bins.forEach((count, index) => {
      const row = el("div", "chart-row");
      row.append(el("span", "chart-label", `${index * 10}–${index * 10 + 10}%`));
      const track = el("div", "chart-track");
      const fill = el("div", "chart-fill");
      fill.style.width = `${(count / max) * 100}%`;
      track.append(fill);
      row.append(track);
      row.append(el("span", "chart-count", String(count)));
      refs.confidenceChart.append(row);
    });
  }

  function renderHistoryTable(history) {
    refs.historyBody.replaceChildren();
    const rows = history.slice(0, 40);
    refs.historyTable.hidden = rows.length === 0;
    refs.historyEmpty.hidden = rows.length !== 0;

    rows.forEach((entry) => {
      const tr = document.createElement("tr");

      const timeCell = el("td", "muted small", new Date(entry.time).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }));
      tr.append(timeCell);

      const thumbCell = document.createElement("td");
      if (entry.thumb) {
        const img = document.createElement("img");
        img.src = entry.thumb;
        img.alt = "Captured frame";
        img.className = "history-thumb";
        thumbCell.append(img);
      } else {
        thumbCell.append(el("span", "muted small", "—"));
      }
      tr.append(thumbCell);

      const labelCell = document.createElement("td");
      const chip = el("span", "cat-chip", classDisplay(entry.label));
      chip.style.setProperty("--cat", classColor(entry.label));
      labelCell.append(chip);
      tr.append(labelCell);

      tr.append(el("td", "", percent(entry.confidence, 1)));

      const statusCell = document.createElement("td");
      const uncertain = entry.confidence < (Number.isFinite(entry.threshold) ? entry.threshold : state.threshold);
      statusCell.append(el("span", `pill ${uncertain ? "warn" : "ok"}`, uncertain ? "Uncertain" : "Confident"));
      tr.append(statusCell);

      const feedbackCell = document.createElement("td");
      if (entry.feedback === "correct") {
        feedbackCell.append(el("span", "pill ok", "Correct"));
      } else if (entry.feedback === "incorrect") {
        feedbackCell.append(el("span", "pill bad", `Incorrect · ${classDisplay(entry.trueLabel)}`));
      } else {
        feedbackCell.append(el("span", "muted small", "—"));
      }
      tr.append(feedbackCell);

      refs.historyBody.append(tr);
    });
  }

  async function loadServerFeedbackStats(force = false) {
    if (state.feedbackStatsLoaded && !force) return;
    try {
      const response = await fetch("/api/feedback/stats", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const stats = await response.json();
      state.feedbackStatsLoaded = true;
      const accuracy = Number.isFinite(stats.feedback_accuracy) ? ` · ${percent(stats.feedback_accuracy, 1)} correct` : "";
      refs.serverFeedbackStats.textContent = stats.total
        ? `Server has ${formatInt(stats.total)} stored feedback records (${formatInt(stats.correct)} correct, ${formatInt(stats.incorrect)} incorrect${accuracy}).`
        : "No feedback has been stored on the server yet.";
    } catch (error) {
      refs.serverFeedbackStats.textContent = "Stored-feedback statistics are unavailable (backend not reachable).";
    }
  }

  /* --------------------------------- dataset -------------------------------- */

  function renderDatasetPlaceholders() {
    refs.qualityList.replaceChildren(el("li", "", "Loading report…"));
    refs.exportList.replaceChildren(el("li", "", "Loading export report…"));
    refs.sourceList.replaceChildren(el("li", "", "Loading sources…"));
  }

  async function loadDatasetPage(force = false) {
    if (state.datasetLoading) return;
    if (state.datasetLoaded && !force) return;
    state.datasetLoading = true;
    refs.datasetError.hidden = true;

    try {
      const info = await fetchModelInfo(force);
      let summary = null;
      try {
        const response = await fetch("/api/dataset-summary", { cache: "no-store" });
        if (response.ok) summary = await response.json();
      } catch {
        summary = null;
      }
      renderDataset(info, summary, force);
      state.datasetLoaded = true;
    } catch (error) {
      console.error("Dataset page failed", error);
      refs.datasetError.textContent = `Could not load model metadata: ${error.message}. Make sure the FastAPI backend is running and training/evaluate.py has completed.`;
      refs.datasetError.hidden = false;
    } finally {
      state.datasetLoading = false;
    }
  }

  function renderDataset(info, summary, force) {
    const totals = (info.dataset && info.dataset.totals) || (summary && summary.totals) || {};
    $("dsTotal").textContent = formatInt(totals.images);
    $("dsTrain").textContent = formatInt(totals.train);
    $("dsVal").textContent = formatInt(totals.val);
    $("dsTest").textContent = formatInt(totals.test);
    $("dsClassTotal").textContent = totals.images ? `${formatInt(totals.images)} valid images` : "";

    const perClass = (info.dataset && info.dataset.per_class) || (summary && summary.per_class) || {};
    const classBody = $("classTable").querySelector("tbody");
    classBody.replaceChildren();
    const distribution = $("classDistribution");
    distribution.replaceChildren();
    state.classes.forEach((label) => {
      const row = perClass[label] || {};
      const total = row.total || 0;
      const tr = document.createElement("tr");
      const labelCell = document.createElement("td");
      const chip = el("span", "cat-chip", classDisplay(label));
      chip.style.setProperty("--cat", classColor(label));
      labelCell.append(chip);
      tr.append(labelCell, el("td", "", formatInt(total)), el("td", "", formatInt(row.train)), el("td", "", formatInt(row.val)), el("td", "", formatInt(row.test)));
      tr.append(el("td", "", totals.images ? percent(total / totals.images, 1) : "—"));
      classBody.append(tr);

      const chartRow = el("div", "chart-row");
      chartRow.style.setProperty("--cat", classColor(label));
      chartRow.append(el("span", "chart-label", classDisplay(label)));
      const track = el("div", "chart-track");
      const fill = el("div", "chart-fill");
      fill.style.width = `${totals.images ? (total / totals.images) * 100 : 0}%`;
      track.append(fill);
      chartRow.append(track);
      chartRow.append(el("span", "chart-count", formatInt(total)));
      distribution.append(chartRow);
    });

    const metrics = info.test_metrics || {};
    $("metricAccuracy").textContent = percent(metrics.accuracy, 2);
    $("metricMacroF1").textContent = percent(metrics.macro_f1, 2);
    $("metricWeightedF1").textContent = percent(metrics.weighted_f1, 2);
    $("metricTop2").textContent = percent(metrics.top2_accuracy, 2);
    $("metricTestCount").textContent = Number.isFinite(metrics.test_images) ? `${formatInt(metrics.test_images)} held-out images` : "";

    const classMetrics = info.per_class || {};
    const perClassBody = $("perClassTable").querySelector("tbody");
    perClassBody.replaceChildren();
    state.classes.forEach((label) => {
      const row = classMetrics[label] || {};
      const tr = document.createElement("tr");
      const labelCell = document.createElement("td");
      const chip = el("span", "cat-chip", classDisplay(label));
      chip.style.setProperty("--cat", classColor(label));
      labelCell.append(chip);
      tr.append(labelCell, el("td", "", percent(row.precision, 2)), el("td", "", percent(row.recall, 2)), el("td", "", percent(row.f1, 2)), el("td", "", formatInt(row.support)));
      perClassBody.append(tr);
    });

    const perSource = info.per_source || {};
    const sourceEntries = Object.entries(perSource);
    $("perSourceText").textContent = sourceEntries.length
      ? `Test accuracy by source — ${sourceEntries.map(([name, payload]) => `${name.replace(/_/g, " ")}: ${percent(payload.accuracy, 2)} (n=${formatInt(payload.images)})`).join("; ")}.`
      : "";

    const artifacts = info.artifacts || {};
    const bust = force ? `?v=${Date.now()}` : "";
    setFigure(refs.confusionImage, artifacts.confusion_matrix, bust);
    setFigure(refs.historyImage, artifacts.training_history, bust);
    setFigure(refs.samplesImage, artifacts.sample_predictions, bust);

    renderQuality(summary);
    renderExport(info.export, info);
    renderSources(summary || { sources: info.dataset && info.dataset.sources });
  }

  function setFigure(image, path, bust) {
    if (!path) {
      image.removeAttribute("src");
      image.hidden = true;
      return;
    }
    image.hidden = false;
    image.onerror = () => {
      image.hidden = true;
    };
    image.src = `${path}${bust}`;
  }

  function renderQuality(summary) {
    refs.qualityList.replaceChildren();
    if (!summary) {
      refs.qualityList.append(el("li", "", "Dataset quality report is unavailable."));
      return;
    }
    const totals = summary.totals || {};
    const duplicates = summary.duplicates || {};
    const quality = summary.quality || {};
    const items = [
      ["Valid images used", formatInt(totals.images)],
      ["Excluded images", formatInt(totals.excluded)],
      ["Exact duplicate groups", formatInt(duplicates.exact_duplicate_groups)],
      ["Near-duplicate pairs (dHash ≤ 4)", formatInt(duplicates.near_duplicate_pairs)],
      ["Images in duplicate groups", formatInt(duplicates.images_in_duplicate_groups)],
      ["Low-resolution images (kept)", formatInt(quality.low_resolution_images)],
      ["Label / annotation mismatches", formatInt(quality.label_mismatch_count)],
      ["Groups spanning splits (leakage)", formatInt((summary.split_leakage || {}).groups_spanning_splits)],
    ];
    items.forEach(([label, value]) => {
      const li = document.createElement("li");
      const strong = el("strong", "", `${label}: `);
      li.append(strong, document.createTextNode(value));
      refs.qualityList.append(li);
    });
    if (Array.isArray(summary.excluded) && summary.excluded.length) {
      const li = document.createElement("li");
      li.append(el("strong", "", "Excluded files: "), document.createTextNode(summary.excluded.slice(0, 5).map((item) => item.path).join(", ")));
      refs.qualityList.append(li);
    }
  }

  function renderExport(exportInfo, info) {
    refs.exportList.replaceChildren();
    const esp32Notice = refs.esp32Notice;
    if (!exportInfo) {
      refs.exportList.append(el("li", "", "Export report is unavailable. Run training/export_models.py."));
      esp32Notice.hidden = true;
      return;
    }
    const web = exportInfo.web_model || {};
    const esp32 = exportInfo.esp32_model || {};
    const items = [
      ["Browser model", `${formatBytes(web.size_bytes)} (TF.js graph, ${web.load_type || "graph"})`],
      ["ESP32 model", `${formatBytes(esp32.size_bytes)} (INT8 TFLite)`],
      ["INT8 test accuracy", percent(esp32.test_accuracy, 2)],
      ["INT8 agreement with float model", percent(esp32.prediction_agreement_with_float, 2)],
      ["INT8 input", `${(esp32.input && esp32.input.shape || []).join(" × ")} · scale ${esp32.input ? esp32.input.scale.toFixed(6) : "—"}`],
      ["Target board", esp32.target_board || "—"],
      ["Model file hash", (esp32.sha256 || "").slice(0, 16) ? `${esp32.sha256.slice(0, 16)}…` : "—"],
    ];
    items.forEach(([label, value]) => {
      const li = document.createElement("li");
      li.append(el("strong", "", `${label}: `), document.createTextNode(value));
      refs.exportList.append(li);
    });
    const scope = esp32.verification_scope || "";
    esp32Notice.textContent = scope || "ESP32 deployment was not executed on hardware.";
    esp32Notice.hidden = !scope;
    if (!web.size_bytes && info.model_size_bytes) {
      refs.exportList.append(el("li", "", `Keras model size: ${formatBytes(info.model_size_bytes)}`));
    }
  }

  function renderSources(summary) {
    refs.sourceList.replaceChildren();
    const sources = summary.sources || {};
    const entries = Object.entries(sources);
    if (!entries.length) {
      refs.sourceList.append(el("li", "", "Source information is unavailable."));
      return;
    }
    entries.forEach(([name, payload]) => {
      const li = document.createElement("li");
      const strong = el("strong", "", `${name.replace(/_/g, " ")}: `);
      li.append(strong, document.createTextNode(`${formatInt(payload.images)} images — ${payload.description || payload.path || ""}`));
      refs.sourceList.append(li);
    });
    const citation = document.createElement("li");
    citation.append(
      el("strong", "", "Citation: "),
      document.createTextNode("RealWaste dataset by Single et al., MDPI Information 14(12):633 (CC BY-NC-SA 4.0). Edge Impulse public project 683243 supplied the four-class testing split.")
    );
    refs.sourceList.append(citation);
  }

  /* ------------------------------ debug helpers ----------------------------- */

  async function predictFromImageUrl(url) {
    if (!state.model) throw new Error("Model not loaded");
    const image = new Image();
    image.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("Image failed to load"));
      image.src = url;
    });
    const side = Math.min(image.naturalWidth, image.naturalHeight);
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 480;
    canvas.getContext("2d").drawImage(
      image,
      (image.naturalWidth - side) / 2,
      (image.naturalHeight - side) / 2,
      side,
      side,
      0,
      0,
      480,
      480
    );
    const probabilities = await predictCanvas(canvas);
    const best = probabilities.indexOf(Math.max(...probabilities));
    return {
      predicted_label: state.classes[best],
      confidence: probabilities[best],
      probabilities: Object.fromEntries(state.classes.map((label, index) => [label, probabilities[index]])),
      backend: state.backend,
      input_size: state.inputSize,
    };
  }

  window.WasteApp = {
    state,
    predictFromImageUrl,
    captureAndPredict,
    loadDatasetPage,
    predictCanvas,
  };

  document.addEventListener("DOMContentLoaded", init);
})();