/* Explainable AI for Wireless Decision-Making
   - Static frontend only (no packages, no network)
   - Deterministic simulation (seeded RNG)
   - Analog-like waveforms + Digital ASK/PSK/FSK
   - Interpretable controller + explanations (contrib/counterfactual/sensitivity)
*/

// -----------------------------
// Utilities: deterministic RNG
// -----------------------------
function xmur3(str) {
  let h = 1779033703 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  return function () {
    h = Math.imul(h ^ (h >>> 16), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    h ^= h >>> 16;
    return h >>> 0;
  };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRng(seedStr) {
  const seed = xmur3(seedStr)();
  return mulberry32(seed);
}

function randn(rng) {
  // Box-Muller
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function clamp(x, a, b) {
  return Math.max(a, Math.min(b, x));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function fmt(x, digits = 3) {
  if (!Number.isFinite(x)) return "—";
  return x.toFixed(digits);
}

// -----------------------------
// Safe expression parser f(t)
// -----------------------------
function compileExpression(expr) {
  const raw = String(expr || "").trim();
  if (!raw) throw new Error("Empty expression");

  // Allow only a small safe grammar: digits, operators, whitespace, t, parentheses, commas, dots, letters
  // Disallow anything that can escape into JS (e.g. ; {} [] = < > ? : quotes)
  const forbidden = /[;{}\[\]=<>?:'"\\`]|(?:\bnew\b)|(?:\bfunction\b)|(?:\breturn\b)|(?:\bthis\b)|(?:\bwindow\b)|(?:\bdocument\b)/i;
  if (forbidden.test(raw)) throw new Error("Forbidden token in expression");

  // Token allowlist: letters used in allowed function names/constants
  const allowedChars = /^[0-9+\-*/^().,\sA-Za-z_]*$/;
  if (!allowedChars.test(raw)) throw new Error("Expression contains unsupported characters");

  // Map ^ to ** (power)
  let js = raw.replace(/\^/g, "**");

  // Replace constants
  js = js.replace(/\bpi\b/gi, "Math.PI").replace(/\be\b/g, "Math.E");

  // Replace allowed functions (word boundary to avoid partial)
  const fns = [
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "exp",
    "log",
    "sqrt",
    "abs",
    "min",
    "max",
  ];
  for (const fn of fns) {
    const re = new RegExp(`\\b${fn}\\b`, "g");
    js = js.replace(re, `Math.${fn}`);
  }

  // Only variable allowed is t (plus Math.*)
  // Disallow other bare identifiers
  const identifiers = js.match(/\b[A-Za-z_]\w*\b/g) || [];
  for (const id of identifiers) {
    if (id === "t") continue;
    if (id === "Math") continue;
    // Math.PI, Math.sin etc appear as identifiers "Math", "PI", "sin" after replacement; allow PI/E and known fns
    if (id === "PI" || id === "E") continue;
    if (fns.includes(id)) continue;
    // Anything else is not allowed
    if (!id.startsWith("Math")) throw new Error(`Unsupported identifier: ${id}`);
  }

  // Build a function in a closed scope
  // eslint-disable-next-line no-new-func
  const fn = new Function("t", `"use strict"; return (${js});`);
  return function (t) {
    const y = fn(t);
    if (!Number.isFinite(y)) return 0;
    return y;
  };
}

// -----------------------------
// Signals
// -----------------------------
function genAnalogSignal({ waveform, exprFn, N, fs, baseFreqHz }) {
  const x = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const t = i / fs;
    let y = 0;
    if (waveform === "sine") y = Math.sin(2 * Math.PI * baseFreqHz * t);
    else if (waveform === "square") y = Math.sign(Math.sin(2 * Math.PI * baseFreqHz * t)) || 1;
    else if (waveform === "triangle") {
      // triangle via sawtooth fold
      const p = (baseFreqHz * t) % 1;
      y = 4 * Math.abs(p - 0.5) - 1;
    } else if (waveform === "poly") {
      y = t * t + 0.5 * t;
    } else if (waveform === "expr") {
      y = exprFn ? exprFn(t) : 0;
    } else y = 0;
    x[i] = y;
  }
  // normalize roughly
  let maxAbs = 1e-9;
  for (let i = 0; i < N; i++) maxAbs = Math.max(maxAbs, Math.abs(x[i]));
  for (let i = 0; i < N; i++) x[i] /= maxAbs;
  return x;
}

function genBits(rng, bitCount) {
  const bits = new Uint8Array(bitCount);
  for (let i = 0; i < bitCount; i++) bits[i] = rng() < 0.5 ? 0 : 1;
  return bits;
}

function applyChannel(tx, { rng, noiseVar, interference, fading, impulsiveNoise, fs }) {
  const N = tx.length;
  const rx = new Float32Array(N);
  const noise = new Float32Array(N);

  // Simple fading: slowly varying multiplicative gain
  const fade = new Float32Array(N);
  let g = 1.0;
  for (let i = 0; i < N; i++) {
    // small random walk
    g += fading * 0.0035 * randn(rng);
    g = clamp(g, 0.2, 2.0);
    fade[i] = g;
  }

  // Interference: a tone plus small random phase drift
  const intFreq = 0.13 * fs; // relative (kept below Nyquist)
  let phase = rng() * 2 * Math.PI;
  const phaseDrift = 0.002 + 0.01 * fading;

  for (let i = 0; i < N; i++) {
    const gauss = Math.sqrt(noiseVar) * randn(rng);
    let imp = 0;
    if (impulsiveNoise && rng() < 0.01) {
      imp = (3 + 8 * rng()) * Math.sqrt(noiseVar) * (rng() < 0.5 ? -1 : 1);
    }
    const n = gauss + imp;
    noise[i] = n;

    phase += phaseDrift * randn(rng);
    const interf = interference * Math.sin(2 * Math.PI * intFreq * (i / fs) + phase);

    rx[i] = fade[i] * tx[i] + interf + n;
  }
  return { rx, noise, fade };
}

// -----------------------------
// Digital modulation (simple coherent detection)
// -----------------------------
function buildDigitalWaveform({
  bits,
  scheme,
  powerAmp,
  fs,
  symbolRate,
  carrierHz,
}) {
  const spb = Math.max(4, Math.floor(fs / symbolRate)); // samples per bit
  const N = bits.length * spb;
  const tx = new Float32Array(N);

  const fc = carrierHz;
  const f0 = fc * 0.85;
  const f1 = fc * 1.15;

  for (let b = 0; b < bits.length; b++) {
    const bit = bits[b];
    for (let k = 0; k < spb; k++) {
      const i = b * spb + k;
      const t = i / fs;
      let s = 0;
      if (scheme === "ASK") {
        const A = bit ? 1.0 : 0.25; // nonzero for 0 to keep it visible (and more realistic than perfect off)
        s = A * Math.sin(2 * Math.PI * fc * t);
      } else if (scheme === "PSK") {
        const ph = bit ? 0 : Math.PI;
        s = Math.sin(2 * Math.PI * fc * t + ph);
      } else if (scheme === "FSK") {
        const f = bit ? f1 : f0;
        s = Math.sin(2 * Math.PI * f * t);
      }
      tx[i] = powerAmp * s;
    }
  }
  return { tx, spb, N };
}

function correlate(rx, fs, fHz, startIdx, len, phase) {
  // coherent correlation with sine reference; phase optional
  let sum = 0;
  for (let k = 0; k < len; k++) {
    const i = startIdx + k;
    const t = i / fs;
    sum += rx[i] * Math.sin(2 * Math.PI * fHz * t + (phase || 0));
  }
  return sum / len;
}

function demodulateBits({ rx, scheme, fs, spb, carrierHz }) {
  const bitCount = Math.floor(rx.length / spb);
  const out = new Uint8Array(bitCount);
  const fc = carrierHz;
  const f0 = fc * 0.85;
  const f1 = fc * 1.15;

  for (let b = 0; b < bitCount; b++) {
    const start = b * spb;
    if (scheme === "ASK") {
      const c = correlate(rx, fs, fc, start, spb, 0);
      // threshold from expected amplitudes (0.25 vs 1.0)
      out[b] = c > 0.33 ? 1 : 0;
    } else if (scheme === "PSK") {
      // compare correlation with 0 vs pi
      const c0 = correlate(rx, fs, fc, start, spb, 0);
      const c1 = correlate(rx, fs, fc, start, spb, Math.PI);
      out[b] = c0 >= c1 ? 1 : 0; // maps phase 0 -> bit 1, pi -> bit 0 (consistent with modulator above)
    } else if (scheme === "FSK") {
      const c0 = Math.abs(correlate(rx, fs, f0, start, spb, 0));
      const c1 = Math.abs(correlate(rx, fs, f1, start, spb, 0));
      out[b] = c1 > c0 ? 1 : 0;
    }
  }
  return out;
}

function ber(aBits, bBits) {
  const n = Math.min(aBits.length, bBits.length);
  let e = 0;
  for (let i = 0; i < n; i++) if (aBits[i] !== bBits[i]) e++;
  return n ? e / n : 0;
}

// -----------------------------
// Tiny DFT (magnitude)
// -----------------------------
function dftMag(x, bins) {
  const N = x.length;
  const out = new Float32Array(bins);
  for (let k = 0; k < bins; k++) {
    let re = 0;
    let im = 0;
    const w = (2 * Math.PI * k) / N;
    for (let n = 0; n < N; n++) {
      const ang = w * n;
      re += x[n] * Math.cos(ang);
      im -= x[n] * Math.sin(ang);
    }
    out[k] = Math.sqrt(re * re + im * im) / N;
  }
  return out;
}

// -----------------------------
// Interpretable controller
// -----------------------------
const POWER_LEVELS = {
  low: { amp: 0.7, label: "Low" },
  medium: { amp: 1.0, label: "Medium" },
  high: { amp: 1.35, label: "High" },
};

function featuresFromState(state) {
  // All allowed, human-readable features only
  const snrDb = state.snrDb;
  const noiseVar = state.noiseVar;
  const interference = state.interference;
  const stability = 1 - state.fading; // simple proxy: higher fading => less stable
  return {
    snrDb,
    noiseVar,
    interference,
    stability,
  };
}

// Linear scores (interpretable). Higher score = better (lower expected BER)
// These weights are intentionally simple and reflect first-principles intuitions:
// - ASK hates interference + noise (amplitude sensitive)
// - PSK benefits from SNR and stability (phase coherent)
// - FSK is robust to amplitude issues and interference tone but pays a bandwidth/complexity penalty (small bias)
const MODEL = {
  modulation: {
    ASK: { bias: -0.2, w: { snrDb: 0.08, noiseVar: -0.9, interference: -1.25, stability: 0.15 } },
    PSK: { bias: 0.05, w: { snrDb: 0.11, noiseVar: -0.55, interference: -0.6, stability: 0.55 } },
    FSK: { bias: -0.05, w: { snrDb: 0.07, noiseVar: -0.45, interference: -0.35, stability: 0.25 } },
  },
  power: {
    low: { bias: 0.0, w: { snrDb: 0.08, noiseVar: -0.55, interference: -0.4, stability: 0.15 } },
    medium: { bias: 0.15, w: { snrDb: 0.05, noiseVar: -0.35, interference: -0.25, stability: 0.10 } },
    high: { bias: 0.1, w: { snrDb: -0.02, noiseVar: -0.1, interference: -0.05, stability: 0.05 } },
  },
};

function scoreChoice(weights, feats) {
  let s = weights.bias;
  const contrib = {};
  for (const k of Object.keys(feats)) {
    const c = (weights.w[k] || 0) * feats[k];
    contrib[k] = c;
    s += c;
  }
  return { score: s, contrib };
}

function pickBest(choices, feats) {
  let bestKey = null;
  let best = null;
  const scored = {};
  for (const key of Object.keys(choices)) {
    const r = scoreChoice(choices[key], feats);
    scored[key] = r;
    if (!best || r.score > best.score) {
      best = r;
      bestKey = key;
    }
  }
  return { key: bestKey, scored, best };
}

function explainContrib(bestKey, scoredMap) {
  const b = scoredMap[bestKey];
  const items = [];
  for (const k of Object.keys(b.contrib)) {
    items.push({ feature: k, value: b.contrib[k] });
  }
  items.sort((a, b2) => Math.abs(b2.value) - Math.abs(a.value));
  return { items, totalScore: b.score };
}

function counterfactualsModulation(bestKey, scoredMap, feats) {
  // For each competing class, compute minimal single-feature change to flip (holding others fixed):
  // want score(comp) >= score(best). Each score is linear: bias + Σ w_i x_i.
  // With feature j, delta = (margin)/(w_comp_j - w_best_j).
  const out = [];
  const bestW = MODEL.modulation[bestKey];
  const bestScore = scoredMap[bestKey].score;
  for (const compKey of Object.keys(MODEL.modulation)) {
    if (compKey === bestKey) continue;
    const compW = MODEL.modulation[compKey];
    const compScore = scoredMap[compKey].score;
    const margin = bestScore - compScore; // need to overcome this
    let bestMove = null;
    for (const featName of Object.keys(feats)) {
      const denom = (compW.w[featName] || 0) - (bestW.w[featName] || 0);
      if (Math.abs(denom) < 1e-9) continue;
      const delta = margin / denom; // add to feature to flip (approx)
      // We prefer minimal absolute change
      if (!Number.isFinite(delta)) continue;
      const absd = Math.abs(delta);
      if (!bestMove || absd < bestMove.absDelta) {
        bestMove = { featName, delta, absDelta: absd };
      }
    }
    if (bestMove) {
      out.push({
        to: compKey,
        feat: bestMove.featName,
        delta: bestMove.delta,
        current: feats[bestMove.featName],
      });
    }
  }
  out.sort((a, b) => Math.abs(a.delta) - Math.abs(b.delta));
  return out.slice(0, 3);
}

function stabilityProbe(pickFn, feats, eps = { snrDb: 0.5, noiseVar: 0.01, interference: 0.03, stability: 0.03 }) {
  const base = pickFn(feats).key;
  const featsKeys = Object.keys(feats);
  let flips = 0;
  let total = 0;
  const flipByFeature = {};
  for (const k of featsKeys) flipByFeature[k] = 0;

  for (const k of featsKeys) {
    const e = eps[k] || 0;
    for (const dir of [-1, 1]) {
      const f2 = { ...feats };
      f2[k] = f2[k] + dir * e;
      const d = pickFn(f2).key;
      total++;
      if (d !== base) {
        flips++;
        flipByFeature[k]++;
      }
    }
  }
  const rate = total ? flips / total : 0;
  return { base, flipRate: rate, flipByFeature };
}

// -----------------------------
// Rendering helpers (canvas)
// -----------------------------
function clearCanvas(ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(0,0,0,0)";
  ctx.fillRect(0, 0, w, h);
}

function drawAxes(ctx, w, h, pad = 34) {
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.10)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, 10);
  ctx.lineTo(pad, h - pad);
  ctx.lineTo(w - 10, h - pad);
  ctx.stroke();
  ctx.restore();
  return { pad };
}

function drawSeries(ctx, w, h, data, color, pad = 34, yRange = 1.2) {
  const N = data.length;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < N; i++) {
    const x = pad + (i / (N - 1)) * (w - pad - 12);
    const y = (h - pad) - ((data[i] / yRange + 0.5) * (h - pad - 18));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawBars(ctx, w, h, items, selectedKey) {
  // items: [{label, value}]
  const pad = 34;
  clearCanvas(ctx, w, h);
  drawAxes(ctx, w, h, pad);
  const maxV = Math.max(1e-9, ...items.map((it) => it.value));
  const barW = (w - pad - 20) / items.length;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const x0 = pad + i * barW + 10;
    const barH = (h - pad - 24) * (it.value / maxV);
    const y0 = h - pad - barH;
    const isSel = it.label === selectedKey;
    ctx.fillStyle = isSel ? "rgba(110,231,255,0.85)" : "rgba(167,139,250,0.75)";
    ctx.fillRect(x0, y0, barW - 16, barH);

    ctx.fillStyle = "rgba(255,255,255,0.82)";
    ctx.font = "12px ui-sans-serif, system-ui, Segoe UI, Arial";
    ctx.textAlign = "center";
    ctx.fillText(it.label, x0 + (barW - 16) / 2, h - pad + 18);
    ctx.fillStyle = "rgba(255,255,255,0.65)";
    ctx.fillText(fmt(it.value, 3), x0 + (barW - 16) / 2, y0 - 6);
  }
}

// -----------------------------
// UI wiring
// -----------------------------
const el = (id) => document.getElementById(id);

const UI = {
  modeSelect: el("modeSelect"),
  waveformSelect: el("waveformSelect"),
  exprInput: el("exprInput"),
  exprRow: el("exprRow"),
  analogGroup: el("analogGroup"),
  digitalGroup: el("digitalGroup"),
  candidateAsk: el("candidateAsk"),
  candidatePsk: el("candidatePsk"),
  candidateFsk: el("candidateFsk"),
  bitCount: el("bitCount"),
  symbolRate: el("symbolRate"),
  carrierHz: el("carrierHz"),
  snrDb: el("snrDb"),
  noiseVar: el("noiseVar"),
  interference: el("interference"),
  fading: el("fading"),
  impulsiveNoise: el("impulsiveNoise"),
  snrDbVal: el("snrDbVal"),
  noiseVarVal: el("noiseVarVal"),
  interferenceVal: el("interferenceVal"),
  fadingVal: el("fadingVal"),
  mlToggle: el("mlToggle"),
  manualMod: el("manualMod"),
  manualPower: el("manualPower"),
  resetBtn: el("resetBtn"),

  timeCanvas: el("timeCanvas"),
  freqCanvas: el("freqCanvas"),
  berCanvas: el("berCanvas"),

  selMod: el("selMod"),
  selPower: el("selPower"),
  curBer: el("curBer"),
  stability: el("stability"),

  contribBars: el("contribBars"),
  counterfactuals: el("counterfactuals"),
  sensitivity: el("sensitivity"),
};

const CTX = {
  time: UI.timeCanvas.getContext("2d"),
  freq: UI.freqCanvas.getContext("2d"),
  ber: UI.berCanvas.getContext("2d"),
};

const DEFAULTS = {
  mode: "digital",
  waveform: "sine",
  expr: "sin(2*pi*3*t) + 0.2*sin(2*pi*9*t)",
  candidates: { ASK: true, PSK: true, FSK: true },
  bitCount: 512,
  symbolRate: 100,
  carrierHz: 400,
  snrDb: 10,
  noiseVar: 0.08,
  interference: 0.15,
  fading: 0.25,
  impulsiveNoise: false,
  mlOn: true,
  manualMod: "PSK",
  manualPower: "medium",
};

function readState() {
  return {
    mode: UI.modeSelect.value,
    waveform: UI.waveformSelect.value,
    expr: UI.exprInput.value,
    candidates: {
      ASK: UI.candidateAsk.checked,
      PSK: UI.candidatePsk.checked,
      FSK: UI.candidateFsk.checked,
    },
    bitCount: clamp(parseInt(UI.bitCount.value, 10) || 512, 64, 4096),
    symbolRate: clamp(parseFloat(UI.symbolRate.value) || 100, 10, 500),
    carrierHz: clamp(parseFloat(UI.carrierHz.value) || 400, 50, 2000),
    snrDb: parseFloat(UI.snrDb.value),
    noiseVar: parseFloat(UI.noiseVar.value),
    interference: parseFloat(UI.interference.value),
    fading: parseFloat(UI.fading.value),
    impulsiveNoise: UI.impulsiveNoise.checked,
    mlOn: UI.mlToggle.checked,
    manualMod: UI.manualMod.value,
    manualPower: UI.manualPower.value,
  };
}

function writeDefaults() {
  UI.modeSelect.value = DEFAULTS.mode;
  UI.waveformSelect.value = DEFAULTS.waveform;
  UI.exprInput.value = DEFAULTS.expr;
  UI.candidateAsk.checked = DEFAULTS.candidates.ASK;
  UI.candidatePsk.checked = DEFAULTS.candidates.PSK;
  UI.candidateFsk.checked = DEFAULTS.candidates.FSK;
  UI.bitCount.value = String(DEFAULTS.bitCount);
  UI.symbolRate.value = String(DEFAULTS.symbolRate);
  UI.carrierHz.value = String(DEFAULTS.carrierHz);
  UI.snrDb.value = String(DEFAULTS.snrDb);
  UI.noiseVar.value = String(DEFAULTS.noiseVar);
  UI.interference.value = String(DEFAULTS.interference);
  UI.fading.value = String(DEFAULTS.fading);
  UI.impulsiveNoise.checked = DEFAULTS.impulsiveNoise;
  UI.mlToggle.checked = DEFAULTS.mlOn;
  UI.manualMod.value = DEFAULTS.manualMod;
  UI.manualPower.value = DEFAULTS.manualPower;
}

function updateVisibility(state) {
  UI.analogGroup.style.display = state.mode === "analog" ? "block" : "none";
  UI.digitalGroup.style.display = state.mode === "digital" ? "block" : "none";
  UI.exprRow.style.display = state.waveform === "expr" ? "flex" : "none";
  UI.manualMod.disabled = state.mlOn;
  UI.manualPower.disabled = state.mlOn;
}

function updateReadouts(state) {
  UI.snrDbVal.textContent = `${fmt(state.snrDb, 1)} dB`;
  UI.noiseVarVal.textContent = fmt(state.noiseVar, 3);
  UI.interferenceVal.textContent = fmt(state.interference, 2);
  UI.fadingVal.textContent = fmt(state.fading, 2);
}

// -----------------------------
// Core simulation + explanation
// -----------------------------
function pickDecision(state) {
  const feats = featuresFromState(state);

  const enabled = Object.entries(state.candidates)
    .filter(([, v]) => v)
    .map(([k]) => k);
  const pickModAll = pickBest(MODEL.modulation, feats);
  let modKey = pickModAll.key;
  if (enabled.length > 0 && !enabled.includes(modKey)) {
    // restrict to enabled
    const restricted = {};
    for (const k of enabled) restricted[k] = MODEL.modulation[k];
    modKey = pickBest(restricted, feats).key;
  }

  const powerPick = pickBest(MODEL.power, feats).key;

  if (!state.mlOn) {
    modKey = state.manualMod;
    return {
      feats,
      modulation: modKey,
      power: state.manualPower,
      pickModAll,
      pickPowerAll: pickBest(MODEL.power, feats),
    };
  }

  return {
    feats,
    modulation: modKey,
    power: powerPick,
    pickModAll,
    pickPowerAll: pickBest(MODEL.power, feats),
  };
}

function simulateOnce(state, decision) {
  const seedStr = JSON.stringify({
    mode: state.mode,
    waveform: state.waveform,
    expr: state.expr,
    candidates: state.candidates,
    bitCount: state.bitCount,
    symbolRate: state.symbolRate,
    carrierHz: state.carrierHz,
    snrDb: state.snrDb,
    noiseVar: state.noiseVar,
    interference: state.interference,
    fading: state.fading,
    impulsiveNoise: state.impulsiveNoise,
    modulation: decision.modulation,
    power: decision.power,
  });
  const rng = makeRng(seedStr);

  const fs = 8000; // fixed sample rate for plots + detection
  const Nplot = 1024;
  const powerAmp = POWER_LEVELS[decision.power]?.amp ?? 1.0;

  let tx, rx, noise;
  let berByMod = { ASK: null, PSK: null, FSK: null };
  let curBER = null;

  if (state.mode === "analog") {
    let exprFn = null;
    if (state.waveform === "expr") {
      exprFn = compileExpression(state.expr);
    }
    tx = genAnalogSignal({ waveform: state.waveform, exprFn, N: Nplot, fs, baseFreqHz: 3 });
    // tie SNR to noiseVar by scaling signal amplitude (conceptual)
    const snrLin = Math.pow(10, state.snrDb / 10);
    const scaledTx = new Float32Array(tx.length);
    const scale = Math.sqrt(snrLin) * powerAmp * 0.4;
    for (let i = 0; i < tx.length; i++) scaledTx[i] = tx[i] * scale;
    const ch = applyChannel(scaledTx, {
      rng,
      noiseVar: state.noiseVar,
      interference: state.interference,
      fading: state.fading,
      impulsiveNoise: state.impulsiveNoise,
      fs,
    });
    rx = ch.rx;
    noise = ch.noise;
    curBER = null;
  } else {
    const bits = genBits(rng, state.bitCount);
    const schemes = ["ASK", "PSK", "FSK"];

    // compute BER for each candidate using the same channel realization style but different Tx
    // (seed is per overall state, so each scheme’s channel stays deterministic, but independent)
    for (const sch of schemes) {
      if (!state.candidates[sch]) continue;
      const rngSch = makeRng(seedStr + `::${sch}`);
      const { tx: txSch, spb } = buildDigitalWaveform({
        bits,
        scheme: sch,
        powerAmp,
        fs,
        symbolRate: state.symbolRate,
        carrierHz: state.carrierHz,
      });

      // incorporate SNR by adjusting additional noise scale relative to signal RMS
      let rms = 0;
      for (let i = 0; i < txSch.length; i++) rms += txSch[i] * txSch[i];
      rms = Math.sqrt(rms / txSch.length);
      const snrLin = Math.pow(10, state.snrDb / 10);
      const targetNoiseStd = rms / Math.sqrt(Math.max(1e-9, snrLin));
      const effectiveNoiseVar = state.noiseVar + targetNoiseStd * targetNoiseStd;

      const ch = applyChannel(txSch, {
        rng: rngSch,
        noiseVar: effectiveNoiseVar,
        interference: state.interference,
        fading: state.fading,
        impulsiveNoise: state.impulsiveNoise,
        fs,
      });
      const rxSch = ch.rx;
      const det = demodulateBits({
        rx: rxSch,
        scheme: sch,
        fs,
        spb,
        carrierHz: state.carrierHz,
      });
      const b = ber(bits, det);
      berByMod[sch] = b;

      if (sch === decision.modulation) {
        tx = txSch.subarray(0, Nplot);
        rx = rxSch.subarray(0, Nplot);
        noise = ch.noise.subarray(0, Nplot);
        curBER = b;
      }
    }
  }

  return { fs, tx, rx, noise, berByMod, curBER };
}

function renderTimeFreq(sim) {
  const wT = UI.timeCanvas.width;
  const hT = UI.timeCanvas.height;
  clearCanvas(CTX.time, wT, hT);
  drawAxes(CTX.time, wT, hT);
  if (sim.tx) drawSeries(CTX.time, wT, hT, sim.tx, "rgba(110,231,255,0.9)");
  if (sim.rx) drawSeries(CTX.time, wT, hT, sim.rx, "rgba(167,139,250,0.85)");
  if (sim.noise) drawSeries(CTX.time, wT, hT, sim.noise, "rgba(251,191,36,0.55)");

  const wF = UI.freqCanvas.width;
  const hF = UI.freqCanvas.height;
  clearCanvas(CTX.freq, wF, hF);
  drawAxes(CTX.freq, wF, hF);
  if (!sim.rx) return;
  const bins = 96;
  const mag = dftMag(sim.rx, bins);
  const maxM = Math.max(...mag);
  const pad = 34;
  CTX.freq.save();
  CTX.freq.strokeStyle = "rgba(110,231,255,0.85)";
  CTX.freq.lineWidth = 1.6;
  CTX.freq.beginPath();
  for (let k = 0; k < bins; k++) {
    const x = pad + (k / (bins - 1)) * (wF - pad - 12);
    const y = (hF - pad) - (mag[k] / Math.max(1e-9, maxM)) * (hF - pad - 18);
    if (k === 0) CTX.freq.moveTo(x, y);
    else CTX.freq.lineTo(x, y);
  }
  CTX.freq.stroke();
  CTX.freq.restore();
}

function renderBerBars(berByMod, selected) {
  const items = [];
  for (const k of ["ASK", "PSK", "FSK"]) {
    const v = berByMod[k];
    if (v === null) continue;
    items.push({ label: k, value: v });
  }
  if (items.length === 0) {
    clearCanvas(CTX.ber, UI.berCanvas.width, UI.berCanvas.height);
    return;
  }
  drawBars(CTX.ber, UI.berCanvas.width, UI.berCanvas.height, items, selected);
}

function renderContribBars(items) {
  UI.contribBars.innerHTML = "";
  const maxAbs = Math.max(1e-9, ...items.map((it) => Math.abs(it.value)));
  const labelMap = {
    snrDb: "SNR (dB)",
    noiseVar: "Noise var",
    interference: "Interference",
    stability: "Stability",
  };

  for (const it of items) {
    const row = document.createElement("div");
    row.className = "bar";
    const name = document.createElement("div");
    name.className = "name";
    name.textContent = labelMap[it.feature] || it.feature;

    const track = document.createElement("div");
    track.className = "track";
    const mid = document.createElement("div");
    mid.className = "mid";
    const fill = document.createElement("div");
    fill.className = "fill " + (it.value >= 0 ? "pos" : "neg");
    const frac = Math.abs(it.value) / maxAbs;
    const pct = 50 * frac; // half-track on each side
    if (it.value >= 0) {
      fill.style.width = `${pct}%`;
    } else {
      fill.style.width = `${pct}%`;
    }
    track.appendChild(fill);
    track.appendChild(mid);

    const val = document.createElement("div");
    val.className = "val";
    val.textContent = (it.value >= 0 ? "+" : "") + fmt(it.value, 3);

    row.appendChild(name);
    row.appendChild(track);
    row.appendChild(val);
    UI.contribBars.appendChild(row);
  }
}

function renderCounterfactuals(cfList, feats) {
  if (!cfList.length) {
    UI.counterfactuals.innerHTML = `<div class="item">No counterfactuals available (insufficient feature separation).</div>`;
    return;
  }
  const nice = {
    snrDb: { name: "SNR", unit: " dB" },
    noiseVar: { name: "noise variance", unit: "" },
    interference: { name: "interference", unit: "" },
    stability: { name: "stability", unit: "" },
  };

  const rows = cfList.map((cf) => {
    const meta = nice[cf.feat] || { name: cf.feat, unit: "" };
    const target = cf.current + cf.delta;
    let phrase = "";
    if (cf.delta < 0) phrase = `Decrease ${meta.name} by ${fmt(Math.abs(cf.delta), 3)}${meta.unit}`;
    else phrase = `Increase ${meta.name} by ${fmt(cf.delta, 3)}${meta.unit}`;
    phrase += ` (to about ${fmt(target, 3)}${meta.unit})`;
    return `<div class="item"><strong>To prefer ${cf.to}:</strong> ${phrase}.</div>`;
  });
  UI.counterfactuals.innerHTML = rows.join("");
}

function renderSensitivity(stabMod, stabPower) {
  const toText = (rate) => {
    if (rate <= 0.15) return { label: "Stable", color: "rgba(52,211,153,0.9)" };
    if (rate <= 0.4) return { label: "Moderately sensitive", color: "rgba(251,191,36,0.9)" };
    return { label: "Unstable", color: "rgba(251,113,133,0.9)" };
  };
  const m = toText(stabMod.flipRate);
  const p = toText(stabPower.flipRate);

  UI.sensitivity.innerHTML = `
    <div class="item"><strong>Modulation:</strong> flip-rate ${fmt(stabMod.flipRate, 2)} → <span style="color:${m.color}">${m.label}</span></div>
    <div class="item"><strong>Power:</strong> flip-rate ${fmt(stabPower.flipRate, 2)} → <span style="color:${p.color}">${p.label}</span></div>
  `;

  // headline stability metric
  const combined = 1 - 0.5 * (stabMod.flipRate + stabPower.flipRate);
  UI.stability.textContent = `${fmt(clamp(combined, 0, 1), 2)} / 1.00`;
}

function update() {
  const state = readState();
  updateVisibility(state);
  updateReadouts(state);

  // Ensure at least one candidate in digital mode
  if (state.mode === "digital") {
    const enabled = Object.values(state.candidates).some(Boolean);
    if (!enabled) {
      UI.candidatePsk.checked = true;
      state.candidates.PSK = true;
    }
  }

  let decision;
  try {
    decision = pickDecision(state);
  } catch (e) {
    console.error(e);
    return;
  }

  let sim;
  try {
    sim = simulateOnce(state, decision);
  } catch (e) {
    console.error(e);
    sim = { fs: 8000, tx: null, rx: null, noise: null, berByMod: { ASK: null, PSK: null, FSK: null }, curBER: null };
  }

  // UI: decision
  UI.selMod.textContent = decision.modulation;
  UI.selPower.textContent = POWER_LEVELS[decision.power]?.label || decision.power;
  UI.curBer.textContent = state.mode === "digital" ? fmt(sim.curBER, 4) : "— (analog)";

  // Visuals
  renderTimeFreq(sim);
  renderBerBars(sim.berByMod, decision.modulation);

  // Explanations: modulation contributions + counterfactuals
  const pickModAll = decision.pickModAll;
  const contrib = explainContrib(pickModAll.key, pickModAll.scored);
  renderContribBars(contrib.items);
  const cf = counterfactualsModulation(pickModAll.key, pickModAll.scored, decision.feats);
  renderCounterfactuals(cf, decision.feats);

  // Sensitivity (mod + power)
  const stabMod = stabilityProbe((f) => pickBest(MODEL.modulation, f), decision.feats);
  const stabPower = stabilityProbe((f) => pickBest(MODEL.power, f), decision.feats);
  renderSensitivity(stabMod, stabPower);
}

function bind() {
  const inputs = document.querySelectorAll("input, select");
  for (const inp of inputs) {
    inp.addEventListener("input", () => update());
    inp.addEventListener("change", () => update());
  }
  UI.resetBtn.addEventListener("click", () => {
    writeDefaults();
    update();
  });
}

// Boot
writeDefaults();
bind();
update();

