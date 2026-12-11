// Leitor de arte: acha a carta na imagem (borda), endireita, recorta a arte e procura no índice.
// Roda separado da tela para não travar a câmera.
const CV_URL = "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@5.0.0-release.1/dist/opencv.js";
const TF_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
// modelo próprio (treinado só com cartas): roda com o ONNX Runtime
const ORT_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
let cv = null, proc, model, RawImage, Q, ids, dim, scale, ART, allow = null;
let ort = null, sess = null, S = 256; // S: tamanho do recorte da arte que entra no modelo

async function loadCv() {
  try {
    importScripts(CV_URL);
    let c = self.cv;
    if (c && typeof c.then === "function") c = await c;
    if (c && !c.Mat) await new Promise(r => { c.onRuntimeInitialized = r; });
    cv = c;
  } catch (e) { cv = null; }
}

// ordena 4 pontos: topo-esq, topo-dir, baixo-dir, baixo-esq
function order(p) {
  const s = p.map(q => q.x + q.y), d = p.map(q => q.y - q.x);
  return [p[s.indexOf(Math.min(...s))], p[d.indexOf(Math.min(...d))], p[s.indexOf(Math.max(...s))], p[d.indexOf(Math.max(...d))]];
}
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// procura o maior quadrilátero com proporção de carta
function findCard(src) {
  const W = src.cols, H = src.rows, k = 480 / Math.max(W, H);
  const small = new cv.Mat(), gray = new cv.Mat(), edges = new cv.Mat(), cnts = new cv.MatVector(), hier = new cv.Mat();
  let best = null;
  try {
    cv.resize(src, small, new cv.Size(Math.round(W * k), Math.round(H * k)), 0, 0, cv.INTER_AREA);
    cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    cv.Canny(gray, edges, 40, 120);
    const ker = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
    cv.dilate(edges, edges, ker); ker.delete();
    cv.findContours(edges, cnts, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    const area0 = small.cols * small.rows;
    for (let i = 0; i < cnts.size(); i++) {
      const c = cnts.get(i);
      const a = cv.contourArea(c);
      if (a < area0 * 0.04) { c.delete(); continue; }
      const ap = new cv.Mat();
      cv.approxPolyDP(c, ap, 0.03 * cv.arcLength(c, true), true);
      if (ap.rows === 4 && cv.isContourConvex(ap)) {
        const pts = []; for (let j = 0; j < 4; j++) pts.push({ x: ap.data32S[j * 2] / k, y: ap.data32S[j * 2 + 1] / k });
        const o = order(pts);
        const w = (dist(o[0], o[1]) + dist(o[3], o[2])) / 2, h = (dist(o[0], o[3]) + dist(o[1], o[2])) / 2;
        const r = Math.min(w, h) / Math.max(w, h);
        if (r > 0.6 && r < 0.84 && (!best || a > best.a)) best = { a, o, land: w > h };
      }
      ap.delete(); c.delete();
    }
  } finally { small.delete(); gray.delete(); edges.delete(); cnts.delete(); hier.delete(); }
  return best;
}

// devolve a arte (256x256 RGBA) e, se achou, os cantos da carta
function artCrop(m) {
  const src = cv.matFromImageData(new ImageData(new Uint8ClampedArray(m.data), m.w, m.h));
  const out = new cv.Mat(); let quad = null;
  try {
    const card = findCard(src);
    if (card) {
      let o = card.o;
      // carta deitada: não dá para saber o lado do topo, então alterna entre os dois giros
      if (card.land) { self.flip = !self.flip; o = self.flip ? [o[1], o[2], o[3], o[0]] : [o[3], o[0], o[1], o[2]]; }
      const CW = 488, CH = 680, A = ART;
      const from = cv.matFromArray(4, 1, cv.CV_32FC2, o.flatMap(p => [p.x, p.y]));
      // leva direto a região da arte para 256x256
      const ax = A[0] * CW, ay = A[1] * CH, aw = A[2] * CW, ah = A[3] * CH, s = S;
      const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, CW, 0, CW, CH, 0, CH].map((v, i) => i % 2 === 0 ? (v - ax) * s / aw : (v - ay) * s / ah));
      const M = cv.getPerspectiveTransform(from, to);
      cv.warpPerspective(src, out, M, new cv.Size(s, s), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
      from.delete(); to.delete(); M.delete();
      quad = card.o.map(p => [p.x / m.w, p.y / m.h]);
    } else {
      const g = m.guide; // sem borda: usa a moldura da tela
      const rect = new cv.Rect(Math.round((g[0] + g[2] * ART[0]) * m.w), Math.round((g[1] + g[3] * ART[1]) * m.h), Math.round(g[2] * ART[2] * m.w), Math.round(g[3] * ART[3] * m.h));
      rect.x = Math.max(0, rect.x); rect.y = Math.max(0, rect.y); rect.width = Math.min(m.w - rect.x, rect.width); rect.height = Math.min(m.h - rect.y, rect.height);
      const roi = src.roi(rect); cv.resize(roi, out, new cv.Size(S, S), 0, 0, cv.INTER_AREA); roi.delete();
    }
    return { px: new Uint8ClampedArray(out.data), quad };
  } finally { src.delete(); out.delete(); }
}

// recorte simples sem OpenCV (reserva)
function guideCrop(m) {
  const g = m.guide, c = new OffscreenCanvas(S, S), x = c.getContext("2d");
  const bm = new OffscreenCanvas(m.w, m.h); bm.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(m.data), m.w, m.h), 0, 0);
  x.drawImage(bm, (g[0] + g[2] * ART[0]) * m.w, (g[1] + g[3] * ART[1]) * m.h, g[2] * ART[2] * m.w, g[3] * ART[3] * m.h, 0, 0, S, S);
  return { px: x.getImageData(0, 0, S, S).data, quad: null };
}

async function embed(px) {
  if (sess) {
    // modelo próprio: recebe a arte em RGB (0 a 255) e já devolve o vetor normalizado
    const n = S * S, rgb = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { rgb[i * 3] = px[i * 4]; rgb[i * 3 + 1] = px[i * 4 + 1]; rgb[i * 3 + 2] = px[i * 4 + 2]; }
    const out = await sess.run({ img: new ort.Tensor("float32", rgb, [1, S, S, 3]) });
    return out.vetor.data;
  }
  const img = new RawImage(px, 256, 256, 4).rgb();
  const { last_hidden_state: hs } = await model(await proc(img));
  const T = hs.dims[1], D = hs.dims[2], hd = hs.data, v = new Float32Array(D);
  for (let t = 1; t < T; t++) for (let k = 0; k < D; k++) v[k] += hd[t * D + k];
  let n = 0; for (let k = 0; k < D; k++) n += v[k] * v[k]; n = Math.sqrt(n) || 1;
  for (let k = 0; k < D; k++) v[k] /= n;
  return v;
}
function search(v) {
  const best = new Map(), rows = ids.length;
  for (let r = 0; r < rows; r++) {
    const n = ids[r]; if (allow && !allow.has(n)) continue;
    let s = 0; const o = r * dim; for (let d = 0; d < dim; d++) s += v[d] * Q[o + d];
    const b = best.get(n); if (b === undefined || s > b) best.set(n, s);
  }
  let n1 = -1, s1 = -1e9, s2 = -1e9;
  for (const [n, s] of best) { if (s > s1) { s2 = s1; s1 = s; n1 = n; } else if (s > s2) s2 = s; }
  return { n: n1, s1: s1 / scale, s2: s2 / scale };
}

self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.t === "init") {
      Q = new Int8Array(m.vec); ids = new Uint16Array(m.ids); dim = m.dim; scale = m.scale; ART = m.arte;
      const cvP = loadCv();
      if (m.onnx) {
        S = m.entrada || 224;
        ort = await import(ORT_DIR + "ort.wasm.min.mjs");
        ort.env.wasm.wasmPaths = ORT_DIR;
        sess = await ort.InferenceSession.create(new Uint8Array(m.onnx), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      } else {
        const T = await import(TF_URL); T.env.allowLocalModels = false; RawImage = T.RawImage;
        proc = await T.AutoProcessor.from_pretrained(m.model);
        model = await T.AutoModel.from_pretrained(m.model, { dtype: m.dtype, device: "wasm", progress_callback: p => { if (p.status === "progress") self.postMessage({ t: "prog", f: p.file, l: p.loaded, n: p.total }); } });
      }
      await cvP;
      self.postMessage({ t: "ready", cv: !!cv });
    }
    if (m.t === "allow") allow = m.ids ? new Set(m.ids) : null;
    if (m.t === "emb") {
      const t0 = performance.now();
      const c = cv ? artCrop(m) : guideCrop(m);
      const t1 = performance.now();
      const v = await embed(c.px);
      const t2 = performance.now();
      const r = search(v);
      self.postMessage({ t: "res", ...r, quad: c.quad, ms0: Math.round(t1 - t0), ms: Math.round(t2 - t1), ms2: Math.round(performance.now() - t2), px: m.debug ? c.px : undefined });
    }
  } catch (err) { self.postMessage({ t: "err", e: String(err && err.message || err) }); }
};
