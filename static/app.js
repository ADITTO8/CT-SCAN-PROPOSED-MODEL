// Kidney CT Classifier — runs the proposed ResNet50 in the browser (ONNX Runtime Web).
// The ONNX model outputs class probabilities and per-class Grad-CAM maps
// (for ResNet50's GAP + linear head, Grad-CAM weights = fc weights).

const MODEL_URL = "static/model.onnx";
const SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const MODEL_CLASSES = ["Normal", "Cyst", "Tumor", "Stone"]; // training index order
const DISPLAY = ["Normal", "Cyst", "Stone", "Tumor"];       // UI order

const MODEL_INFO = {
  Accuracy: 0.9947027663331371, Macro_Precision: 0.9967320753958685, Macro_Recall: 0.990145060396894,
  Macro_F1: 0.9933817979448241, Balanced_Accuracy: 0.990145060396894, MCC: 0.9921500755032912,
  Cohen_Kappa: 0.9921209126364773, Macro_ROC_AUC: 0.9999022505300575,
};

const $ = (id) => document.getElementById(id);
const fileInput = $("fileInput");
const dropzone = $("dropzone");
const predictBtn = $("predictBtn");
let currentFile = null;
let currentImg = null;
let sessionPromise = null;

/* ---------- Tabs ---------- */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
    $("view-" + btn.dataset.view).classList.remove("hidden");
  });
});

/* ---------- Model loading (with progress) ---------- */
function setStatus(text) { $("modelStatus").textContent = text; }

async function loadModel() {
  setStatus("Loading model…");
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`Could not download model (${res.status})`);
  const total = +res.headers.get("Content-Length") || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    setStatus(total ? `Loading model… ${Math.round((got / total) * 100)}%`
                    : `Loading model… ${(got / 1e6).toFixed(0)} MB`);
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
  const session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  setStatus("Model ready");
  $("modelStatus").classList.add("ready");
  return session;
}
function getSession() {
  if (!sessionPromise) {
    sessionPromise = loadModel().catch((e) => {
      sessionPromise = null;
      setStatus("Model failed to load");
      throw e;
    });
  }
  return sessionPromise;
}
getSession().catch(() => {});

/* ---------- Probability rows ---------- */
function renderProbs(probs) {
  const top = probs ? Object.entries(probs).sort((a, b) => b[1] - a[1])[0][0] : null;
  $("probs").innerHTML = DISPLAY.map((c) => `
    <div class="prob-row ${c === top ? "top" : ""}">
      <span class="label">${c}</span>
      <div class="bar"><div class="fill"></div></div>
      <span class="pct">${probs ? (probs[c] * 100).toFixed(2) + "%" : "—"}</span>
    </div>`).join("");
  if (probs) {
    requestAnimationFrame(() => document.querySelectorAll(".prob-row .fill").forEach((el, i) => {
      el.style.width = Math.max(probs[DISPLAY[i]] * 100, 0.6) + "%";
    }));
  }
}
renderProbs(null);

/* ---------- File handling ---------- */
function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) return showError("Please choose an image file (PNG or JPG).");
  hideError();
  resetResult();
  const img = $("inputImg");
  img.onload = () => {
    currentImg = img;
    $("fileDims").textContent = `(${img.naturalWidth} × ${img.naturalHeight})`;
    predictBtn.disabled = false;
  };
  img.onerror = () => showError("This image format cannot be opened. Please use PNG or JPG.");
  currentFile = file;
  currentImg = null;
  predictBtn.disabled = true;
  img.src = URL.createObjectURL(file);
  img.classList.remove("hidden");
  $("inputFrame").querySelector(".placeholder").classList.add("hidden");
  $("fileName").textContent = file.name;
  $("fileDims").textContent = "";
  $("fileChip").classList.remove("hidden");
}

function clearFile() {
  currentFile = null;
  currentImg = null;
  fileInput.value = "";
  $("inputImg").classList.add("hidden");
  $("inputImg").removeAttribute("src");
  $("inputFrame").querySelector(".placeholder").classList.remove("hidden");
  $("fileChip").classList.add("hidden");
  predictBtn.disabled = true;
  hideError();
  resetResult();
}

fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
$("clearBtn").addEventListener("click", (e) => { e.preventDefault(); clearFile(); });
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

/* ---------- Image helpers ---------- */
function pixels(img, w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data; // RGBA
}

/* ---------- CT image check (rejects photos, charts, screenshots…) ---------- */
function checkCT(img) {
  const N = 256, d = pixels(img, N, N);
  const gray = new Float32Array(N * N);
  let chromaSum = 0, colored = 0;
  for (let i = 0; i < N * N; i++) {
    const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
    const ch = (Math.abs(r - g) + Math.abs(g - b) + Math.abs(r - b)) / 3;
    chromaSum += ch;
    if (ch > 20) colored++;
    gray[i] = (r + g + b) / 3;
  }
  if (chromaSum / (N * N) > 6 || colored / (N * N) > 0.03)
    return "This looks like a colour image. Please upload a grayscale kidney CT slice.";

  let bDark = 0, bN = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    if (y < 16 || y >= N - 16 || x < 16 || x >= N - 16) { bN++; if (gray[y * N + x] < 50) bDark++; }
  }
  // Python counts corner pixels twice (top/bottom rows + left/right cols); close enough.
  if (bDark / bN < 0.55) return "This does not look like a CT slice (no dark background around the body).";

  let tc = 0, tcN = 0, ta = 0, da = 0, s = 0, s2 = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const v = gray[y * N + x];
    if (v > 60) { ta++; s += v; s2 += v * v; }
    if (v < 30) da++;
    if (y >= 64 && y < 192 && x >= 64 && x < 192) { tcN++; if (v > 60) tc++; }
  }
  const P = N * N;
  if (tc / tcN < 0.12 || ta / P < 0.06) return "No body region found. Please upload a kidney CT slice.";
  if (da / P < 0.30 || da / P > 0.92)
    return "Intensity pattern does not match a CT slice (expected a body on a black background).";
  const mean = s / ta, std = Math.sqrt(Math.max(s2 / ta - mean * mean, 0));
  if (std < 12) return "This image looks like a graphic, not a CT scan.";
  return null;
}

/* ---------- Inference ---------- */
function toTensor(rgba) {
  const t = new Float32Array(3 * SIZE * SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    for (let c = 0; c < 3; c++) t[c * SIZE * SIZE + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  }
  return new ort.Tensor("float32", t, [1, 3, SIZE, SIZE]);
}

function jet(v) {
  const f = (x) => Math.min(Math.max(1.5 - Math.abs(x), 0), 1) * 255;
  return [f(4 * v - 3), f(4 * v - 2), f(4 * v - 1)];
}

function gradcamImage(rgba, cams, cls, h, w) {
  // ReLU on the class map, bilinear upsample (align_corners=False), normalise, jet overlay.
  const m = cams.subarray(cls * h * w, (cls + 1) * h * w).map((v) => Math.max(v, 0));
  const up = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y++) {
    const sy = Math.min(Math.max((y + 0.5) * h / SIZE - 0.5, 0), h - 1);
    const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, h - 1), fy = sy - y0;
    for (let x = 0; x < SIZE; x++) {
      const sx = Math.min(Math.max((x + 0.5) * w / SIZE - 0.5, 0), w - 1);
      const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, w - 1), fx = sx - x0;
      up[y * SIZE + x] =
        m[y0 * w + x0] * (1 - fy) * (1 - fx) + m[y0 * w + x1] * (1 - fy) * fx +
        m[y1 * w + x0] * fy * (1 - fx) + m[y1 * w + x1] * fy * fx;
    }
  }
  let lo = Infinity, hi = -Infinity;
  for (const v of up) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const c = document.createElement("canvas");
  c.width = c.height = SIZE;
  const ctx = c.getContext("2d");
  const out = ctx.createImageData(SIZE, SIZE);
  const a = 0.45;
  for (let i = 0; i < SIZE * SIZE; i++) {
    const [r, g, b] = jet((up[i] - lo) / (hi - lo + 1e-8));
    out.data[i * 4] = rgba[i * 4] * (1 - a) + r * a;
    out.data[i * 4 + 1] = rgba[i * 4 + 1] * (1 - a) + g * a;
    out.data[i * 4 + 2] = rgba[i * 4 + 2] * (1 - a) + b * a;
    out.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return c.toDataURL("image/png");
}

async function predict(img) {
  const session = await getSession();
  const rgba = pixels(img, SIZE, SIZE);
  const out = await session.run({ input: toTensor(rgba) });
  const probs = out.probs.data;
  const [, , h, w] = out.cams.dims;
  let idx = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[idx]) idx = i;
  return {
    predicted_class: MODEL_CLASSES[idx],
    confidence: probs[idx],
    probabilities: Object.fromEntries(MODEL_CLASSES.map((c, i) => [c, probs[i]])),
    gradcam: gradcamImage(rgba, out.cams.data, idx, h, w),
  };
}

/* ---------- Result display ---------- */
const DEFAULT_INTERP =
  "The highlighted region (red/yellow) shows the image area that most influenced the model's decision.";

function resetResult() {
  $("resultBox").classList.add("empty");
  $("predClass").textContent = "—";
  $("predConf").textContent = "—";
  renderProbs(null);
  $("camImg").classList.add("hidden");
  $("camFrame").querySelector(".placeholder").classList.remove("hidden");
  $("interpText").textContent = DEFAULT_INTERP;
}

function showResult(data) {
  $("resultBox").classList.remove("empty");
  $("predClass").textContent = data.predicted_class;
  $("predConf").textContent = (data.confidence * 100).toFixed(2) + "%";
  renderProbs(data.probabilities);
  $("camImg").src = data.gradcam;
  $("camImg").classList.remove("hidden");
  $("camFrame").querySelector(".placeholder").classList.add("hidden");
  $("interpText").textContent = interpretation(data.predicted_class);
}

function interpretation(cls) {
  const target = {
    Normal: "normal kidney tissue that the model used to rule out a lesion",
    Cyst: "the area the model associates with a cystic lesion in the kidney",
    Stone: "the area the model associates with a kidney stone (calculus)",
    Tumor: "the area the model associates with a kidney tumor",
  }[cls];
  return `The highlighted region (red/yellow) indicates the image area most influential in the model's decision, which should correspond to ${target}. If the heatmap falls outside the kidneys, treat the result with caution.`;
}

function showError(msg) { $("errorMsg").textContent = msg; $("errorMsg").classList.remove("hidden"); }
function hideError() { $("errorMsg").classList.add("hidden"); }

/* ---------- Predict button ---------- */
predictBtn.addEventListener("click", async () => {
  if (!currentImg) return;
  hideError();
  resetResult();
  const reason = checkCT(currentImg);
  if (reason) return showError("Not a CT image: " + reason);

  predictBtn.disabled = true;
  predictBtn.classList.add("loading");
  predictBtn.querySelector("span").textContent = "Predicting…";
  try {
    showResult(await predict(currentImg));
  } catch (err) {
    console.error(err);
    showError(err.message || "Prediction failed.");
  } finally {
    predictBtn.disabled = false;
    predictBtn.classList.remove("loading");
    predictBtn.querySelector("span").textContent = "Predict";
  }
});

/* ---------- About page metrics ---------- */
(function renderMetrics() {
  const labels = {
    Accuracy: "Accuracy", Macro_Precision: "Macro precision", Macro_Recall: "Macro recall",
    Macro_F1: "Macro F1", Balanced_Accuracy: "Balanced accuracy", MCC: "MCC",
    Cohen_Kappa: "Cohen's kappa", Macro_ROC_AUC: "Macro ROC-AUC",
  };
  $("testAcc").textContent = `Test accuracy: ${(MODEL_INFO.Accuracy * 100).toFixed(2)}%`;
  $("metrics").innerHTML = Object.entries(labels).map(([k, l]) => {
    const v = MODEL_INFO[k];
    return `<div class="metric"><span>${l}</span><b>${
      ["MCC", "Cohen_Kappa"].includes(k) ? v.toFixed(4) : (v * 100).toFixed(2) + "%"}</b></div>`;
  }).join("");
})();
