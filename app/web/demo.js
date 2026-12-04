// Live sign recognition: MediaPipe Holistic landmarks -> ONNX model (preprocessing is inside the graph).
// The model expects raw landmarks [frames, 543, 3] in this order: face 468, left hand 21, pose 33,
// right hand 21; NaN where a part was not detected. Exactly what the training data contains.
"use strict";

const N = 543;
const OFFSET = { face: 0, left_hand: 468, pose: 489, right_hand: 522 };
const IDLE_END = 6;        // frames without hands that end a sign in auto mode
const MIN_HAND_FRAMES = 4; // shorter "signs" are ignored (a hand passing by)
const MAX_FRAMES = 150;    // about 5 seconds at 30 fps
const RECORD_MS = 2000;

const $ = (id) => document.getElementById(id);
const state = { session: null, signs: [], holistic: null, frames: [], handFrames: 0, idle: 0,
                active: false, recordUntil: 0, running: false, history: [], sentence: null };

function frameFromResults(r) {
  const f = new Float32Array(N * 3).fill(NaN);
  const put = (pts, off) => {
    if (!pts) return;
    for (let i = 0; i < pts.length; i++) {
      f[(off + i) * 3] = pts[i].x; f[(off + i) * 3 + 1] = pts[i].y; f[(off + i) * 3 + 2] = pts[i].z;
    }
  };
  put(r.faceLandmarks && r.faceLandmarks.slice(0, 468), OFFSET.face);
  put(r.leftHandLandmarks, OFFSET.left_hand);
  put(r.poseLandmarks, OFFSET.pose);
  put(r.rightHandLandmarks, OFFSET.right_hand);
  return f;
}

// frames: array of Float32Array(543 * 3) -> [{sign, probability}] (top 5)
async function predict(frames) {
  const t = frames.length;
  const data = new Float32Array(t * N * 3);
  frames.forEach((f, i) => data.set(f, i * N * 3));
  const t0 = performance.now();
  const out = await state.session.run({ landmarks: new ort.Tensor("float32", data, [t, N, 3]) });
  const ms = performance.now() - t0;
  const probs = out.probabilities.data;
  const top = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]).slice(0, 5);
  $("latency").textContent = `${ms.toFixed(0)} ms`;
  return top.map((i) => ({ sign: state.signs[i], probability: probs[i] }));
}

function show(preds, frames) {
  $("preds").innerHTML = preds.map((p) => `
    <li><span class="name">${p.sign}</span><span class="pct">${(100 * p.probability).toFixed(1)}%</span>
    <span class="bar"><i style="width:${(100 * p.probability).toFixed(1)}%"></i></span></li>`).join("");
  if (state.sentence) { state.sentence.push({ sign: preds[0].sign, alts: preds.map((p) => p.sign) }); renderSentence(); }
  state.history.unshift(preds[0].sign);
  state.history = state.history.slice(0, 8);
  $("history").textContent = `Signs so far: ${state.history.join(" · ")} (last sign: ${frames} frames)`;
}

// Camera status chip + frame colour: off / ready / listening (sentence open) / recording (a sign in progress)
function updateStatus() {
  const rec = state.active || Boolean(state.recordUntil);
  const live = state.running && Boolean(state.sentence) && !rec;
  $("stage").classList.toggle("rec", state.running && rec);
  $("stage").classList.toggle("live", live);
  const tag = $("cam-status");
  tag.className = "tag " + (state.running && rec ? "rec" : live ? "on" : "empty");
  tag.textContent = !state.running ? "Camera off" : rec ? "Recording sign" : live ? "Listening" : "Camera ready";
  $("badge-text").textContent = rec ? "Recording" : "Listening";
}

// recent sentences, kept in this browser only
const RECENT_KEY = "signa-recent";
function loadRecent() { try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch (e) { return []; } }
function saveRecent(list) { try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch (e) { /* storage blocked */ } }
function renderRecent() {
  const list = loadRecent();
  const box = $("recent");
  box.innerHTML = "";
  if (!list.length) { box.innerHTML = '<li class="empty">No sentences yet.</li>'; return; }
  list.forEach((r) => {
    const li = document.createElement("li");
    const a = document.createElement("span"); a.textContent = r.sentence;
    const b = document.createElement("span");
    b.textContent = new Date(r.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    li.append(a, b);
    box.append(li);
  });
}

// ---- sentence mode: collect one word per sign, then ask the local Ollama model (via the API) to rewrite
function renderSentence() {
  updateStatus();
  const s = state.sentence;
  $("s-start").disabled = Boolean(s);
  $("s-finish").disabled = !s || s.length === 0;
  $("s-clear").disabled = !s;
  $("s-status").textContent = s ? "(listening: sign the next word)" : "";
  if (!s) return;
  const box = $("s-words");
  box.innerHTML = "";
  if (s.length === 0) { box.innerHTML = '<span class="empty">Sign the first word.</span>'; return; }
  s.forEach((w, i) => {
    const el = document.createElement("span");
    el.className = "word";
    const sel = document.createElement("select");
    w.alts.forEach((a) => sel.add(new Option(a, a, false, a === w.sign)));
    sel.addEventListener("change", () => { w.sign = sel.value; });
    const x = document.createElement("button");
    x.textContent = "×"; x.title = "Remove this word";
    x.addEventListener("click", () => { s.splice(i, 1); renderSentence(); });
    el.append(sel, x);
    box.append(el);
  });
}

// Read a sentence aloud: ElevenLabs through the server (the key stays there); browser voice as fallback.
async function speak(text) {
  try {
    const r = await fetch("/speak", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ text }) });
    if (!r.ok) throw new Error((await r.json()).error.message);
    const audio = new Audio(URL.createObjectURL(await r.blob()));
    await audio.play();
  } catch (e) {
    console.warn("ElevenLabs unavailable, using the browser voice:", e.message);
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
}

async function finishSentence() {
  const words = state.sentence.map((w) => w.sign);
  $("s-finish").disabled = true;
  $("s-result").textContent = "Rewriting with Ollama…";
  $("s-recognized").textContent = words.join(" ");
  try {
    const r = await fetch("/sentence", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ words }) });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error ? body.error.message : r.statusText);
    $("s-result").textContent = body.sentence;
    $("s-speak").disabled = $("s-copy").disabled = $("s-retry").disabled = false;
    saveRecent([{ sentence: body.sentence, words, at: Date.now() }, ...loadRecent()].slice(0, 6));
    renderRecent();
    if ($("s-auto").checked) speak(body.sentence);
    state.sentence = null;
    renderSentence();
    $("s-words").innerHTML = '<span class="empty">Press Start sentence, then sign word by word.</span>';
    $("s-status").textContent = `(${words.join(" ")} · ${body.model})`;
  } catch (e) {
    $("s-result").innerHTML = `<span class="warn">${e.message}</span>`;
    $("s-finish").disabled = false;
  }
}

async function finish() {
  const frames = state.frames;
  const enough = state.handFrames >= MIN_HAND_FRAMES;
  state.frames = []; state.handFrames = 0; state.idle = 0; state.active = false; state.recordUntil = 0;
  $("mode").textContent = "auto: a sign ends when your hands drop";
  $("record").disabled = false;
  if (!enough) return;
  show(await predict(frames), frames.length);
}

// One frame (Float32Array of 543 * 3) on the overlay: faint face, both hands, shoulders to wrists.
function drawFrame(f, w, h) {
  const c = $("overlay");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.clearRect(0, 0, w, h);
  const part = (from, to, color, size) => {
    g.fillStyle = color;
    for (let i = from; i < to; i++) {
      const x = f[i * 3], y = f[i * 3 + 1];
      if (Number.isNaN(x)) continue;
      g.beginPath(); g.arc(x * w, y * h, size, 0, 2 * Math.PI); g.fill();
    }
  };
  part(OFFSET.face, OFFSET.left_hand, "rgba(255,255,255,0.35)", 1.2);
  part(OFFSET.pose + 11, OFFSET.pose + 17, "#b6f09c", 5);
  part(OFFSET.left_hand, OFFSET.pose, "#ffb347", 4);
  part(OFFSET.right_hand, N, "#5ec8ff", 4);
}

function draw(r) {
  const v = $("video");
  drawFrame(frameFromResults(r), v.videoWidth, v.videoHeight);
}

// Replay a loaded landmark file on the canvas (30 fps), so you can see what the model was given.
async function replay(frames) {
  if (state.running) return;  // the camera owns the canvas
  if ($("placeholder")) $("placeholder").style.display = "none";
  const stage = $("overlay").parentElement;
  for (const f of frames) {
    drawFrame(f, stage.clientWidth, stage.clientHeight);
    await new Promise((r) => setTimeout(r, 33));
  }
}

async function onResults(r) {
  draw(r);
  const hands = Boolean(r.leftHandLandmarks || r.rightHandLandmarks);
  $("hands").textContent = hands ? "yes" : "no";
  $("hand-dot").classList.toggle("on", hands);
  const frame = frameFromResults(r);
  if (state.recordUntil) {                       // manual mode: record a fixed window
    state.frames.push(frame); state.handFrames += hands ? 1 : 0;
    if (performance.now() >= state.recordUntil) await finish();
  } else if (hands) {                            // auto mode: a sign runs while hands are visible
    state.active = true; state.idle = 0; state.frames.push(frame); state.handFrames++;
  } else if (state.active) {
    state.idle++; state.frames.push(frame);
    if (state.idle >= IDLE_END) { state.frames.splice(-IDLE_END); await finish(); }
  }
  if (state.frames.length >= MAX_FRAMES) await finish();
  $("frames").textContent = state.frames.length;
  updateStatus();
}

async function loop() {
  if (!state.running) return;
  const v = $("video");
  if (v.readyState >= 2) await state.holistic.send({ image: v });
  requestAnimationFrame(loop);
}

async function startCamera() {
  $("start").disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    $("video").srcObject = stream;
    await $("video").play();
  } catch (e) {
    $("placeholder").innerHTML = `<span class="warn">Camera unavailable (${e.name}). You can still load a landmark JSON file.</span>`;
    $("start").disabled = false;
    return;
  }
  $("placeholder").remove();
  state.holistic = new Holistic({
    locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/${f}`,
  });
  // the competition data came from MediaPipe Holistic: same model, 468 face points (no iris refinement)
  state.holistic.setOptions({ modelComplexity: 1, smoothLandmarks: true, refineFaceLandmarks: false,
                              minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  state.holistic.onResults(onResults);
  state.running = true;
  updateStatus();
  $("record").disabled = false;
  loop();
}

// JSON in the API's format: {"frames": [{"face": [[x,y,z]...], "left_hand": ..., "pose": ..., "right_hand": ...}]}
function framesFromJson(obj) {
  return obj.frames.map((fr) => {
    const f = new Float32Array(N * 3).fill(NaN);
    for (const [part, off] of Object.entries(OFFSET)) {
      (fr[part] || []).forEach((p, i) => { f[(off + i) * 3] = p[0]; f[(off + i) * 3 + 1] = p[1]; f[(off + i) * 3 + 2] = p[2] ?? 0; });
    }
    return f;
  });
}

async function init() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const meta = await (await fetch("meta.json")).json();
  state.signs = meta.signs;
  $("acc").textContent = `${(100 * meta.valid_top1).toFixed(0)}%`;
  $("acc5").textContent = `${(100 * meta.valid_top5).toFixed(0)}%`;
  state.session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
  $("latency").textContent = "ready";
  const render = (q) => {
    $("signs").innerHTML = state.signs.filter((s) => s.includes(q.toLowerCase())).sort()
      .map((s) => `<span>${s}</span>`).join("");
  };
  render("");
  $("search").addEventListener("input", (e) => render(e.target.value));
  $("start").addEventListener("click", startCamera);
  $("s-start").addEventListener("click", () => { state.sentence = []; $("s-result").textContent = ""; renderSentence(); });
  $("s-clear").addEventListener("click", () => { state.sentence = null; $("s-result").textContent = ""; $("s-words").innerHTML = '<span class="empty">Press Start sentence, then sign word by word.</span>'; renderSentence(); });
  $("s-finish").addEventListener("click", finishSentence);
  $("s-speak").addEventListener("click", () => speak($("s-result").textContent));
  $("s-copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("s-result").textContent); $("s-copy").textContent = "Copied"; }
    catch (e) { $("s-copy").textContent = "Copy failed"; }
    setTimeout(() => { $("s-copy").textContent = "Copy"; }, 1500);
  });
  $("s-retry").addEventListener("click", () => {
    $("s-result").textContent = ""; $("s-recognized").textContent = "nothing yet";
    $("s-speak").disabled = $("s-copy").disabled = $("s-retry").disabled = true;
    state.sentence = []; renderSentence();
  });
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("signa-theme", root.dataset.theme); } catch (e) { /* storage blocked */ }
  });
  renderRecent();
  updateStatus();
  $("record").addEventListener("click", () => {
    state.frames = []; state.handFrames = 0; state.recordUntil = performance.now() + RECORD_MS;
    $("mode").textContent = "recording 2 s"; $("record").disabled = true;
  });
  $("file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const frames = framesFromJson(JSON.parse(await file.text()));
    replay(frames);
    show(await predict(frames), frames.length);
  });
  window.islr = { predict, framesFromJson, replay, show };  // for automated checks
}

init().catch((e) => { $("latency").textContent = "failed to load"; console.error(e); });
