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

// ordena 4 pontos em volta do centro, começando pelo de cima à esquerda (sentido horário)
function order(p) {
  const cx = (p[0].x + p[1].x + p[2].x + p[3].x) / 4, cy = (p[0].y + p[1].y + p[2].y + p[3].y) / 4;
  const q = [...p].sort((a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx));
  let i = 0; for (let j = 1; j < 4; j++) if (q[j].x + q[j].y < q[i].x + q[i].y) i = j;
  return [q[i], q[(i + 1) % 4], q[(i + 2) % 4], q[(i + 3) % 4]];
}
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const area4 = o => Math.abs(o.reduce((s, p, i) => { const q = o[(i + 1) % 4]; return s + p.x * q.y - q.x * p.y; }, 0)) / 2;

// confere se 4 pontos parecem uma carta: convexo, dentro da imagem, proporção 63x88, cantos perto de 90 graus
function okQuad(o, W, H, area0) {
  const m = 0.01 * Math.max(W, H);
  for (const p of o) if (p.x < -m || p.y < -m || p.x > W + m || p.y > H + m) return false;
  let sg = 0;
  for (let i = 0; i < 4; i++) {
    const a = o[(i + 3) % 4], b = o[i], c = o[(i + 1) % 4];
    const ux = a.x - b.x, uy = a.y - b.y, vx = c.x - b.x, vy = c.y - b.y;
    const cr = ux * vy - uy * vx; if (sg && Math.sign(cr) !== sg) return false; sg = Math.sign(cr);
    if (Math.abs(ux * vx + uy * vy) / (Math.hypot(ux, uy) * Math.hypot(vx, vy) || 1) > 0.35) return false;
  }
  const a = area4(o); if (a < area0 * 0.04 || a > area0 * 0.98) return false;
  const w = (dist(o[0], o[1]) + dist(o[3], o[2])) / 2, h = (dist(o[0], o[3]) + dist(o[1], o[2])) / 2, r = Math.min(w, h) / Math.max(w, h);
  return r > 0.6 && r < 0.84;
}
// quanto do contorno do quadrilátero cai em cima de bordas da imagem (0 a 1)
function support(o, E) {
  const W = E.cols, H = E.rows, d = E.data; let tot = 0, ok = 0;
  for (let i = 0; i < 4; i++) {
    const a = o[i], b = o[(i + 1) % 4], n = Math.floor(dist(a, b) / 2) + 1;
    for (let t = 0; t <= n; t++) { const x = Math.round(a.x + (b.x - a.x) * t / n), y = Math.round(a.y + (b.y - a.y) * t / n); tot++; if (x >= 0 && y >= 0 && x < W && y < H && d[y * W + x]) ok++; }
  }
  return ok / tot;
}
function cross(l1, l2) {
  const [x1, y1, x2, y2] = l1, [x3, y3, x4, y4] = l2, d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
  if (Math.abs(d) < 1e-6) return null;
  const a = x1 * y2 - y1 * x2, b = x3 * y4 - y3 * x4;
  return { x: (a * (x3 - x4) - (x1 - x2) * b) / d, y: (a * (y3 - y4) - (y1 - y2) * b) / d };
}

// procura cartas na imagem e devolve até K candidatas, da mais provável para a menos
// junta dois jeitos: contornos fechados e retas compridas (aguenta dedo na frente de um canto)
function findCards(src, K) {
  const W = src.cols, H = src.rows, k = 480 / Math.max(W, H);
  const small = new cv.Mat(), gray = new cv.Mat(), e = new cv.Mat(), e2 = new cv.Mat(), hsv = new cv.Mat(), ch = new cv.MatVector(), E = new cv.Mat(), ed = new cv.Mat(), cnts = new cv.MatVector(), hier = new cv.Mat(), L = new cv.Mat();
  const cands = [];
  try {
    cv.resize(src, small, new cv.Size(Math.round(W * k), Math.round(H * k)), 0, 0, cv.INTER_AREA);
    const Ws = small.cols, Hs = small.rows, area0 = Ws * Hs;
    cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    const sorted = Uint8Array.from(gray.data).sort(), med = sorted[sorted.length >> 1];
    cv.Canny(gray, e, Math.max(10, 0.5 * med), Math.min(255, 1.2 * med));
    // bordas de cor (saturação): separa a moldura colorida do fundo
    const rgb = new cv.Mat(); cv.cvtColor(small, rgb, cv.COLOR_RGBA2RGB); cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV); rgb.delete();
    cv.split(hsv, ch); const sat = ch.get(1); cv.GaussianBlur(sat, sat, new cv.Size(5, 5), 0); cv.Canny(sat, e2, 30, 90); sat.delete();
    cv.max(e, e2, e);
    const k5 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5)), k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
    cv.dilate(e, E, k5); cv.dilate(e, ed, k3); k5.delete(); k3.delete();
    // 1) contornos
    cv.findContours(ed, cnts, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < cnts.size(); i++) {
      const c = cnts.get(i);
      if (cv.contourArea(c) >= area0 * 0.03) {
        const hull = new cv.Mat(), ap = new cv.Mat();
        cv.convexHull(c, hull, false, true);
        cv.approxPolyDP(hull, ap, 0.03 * cv.arcLength(hull, true), true);
        if (ap.rows === 4) { const p = []; for (let j = 0; j < 4; j++) p.push({ x: ap.data32S[j * 2], y: ap.data32S[j * 2 + 1] }); cands.push(order(p)); }
        const rr = cv.minAreaRect(hull); cands.push(order(cv.RotatedRect.points(rr).map(p => ({ x: p.x, y: p.y }))));
        hull.delete(); ap.delete();
      }
      c.delete();
    }
    // 2) retas: pares quase paralelos, cruzados com outro par quase perpendicular
    cv.HoughLinesP(e, L, 1, Math.PI / 180, 40, 0.12 * Math.min(Ws, Hs), 8);
    let ls = []; const LD = L.data32S; for (let i = 0; i + 3 < LD.length; i += 4) ls.push([LD[i], LD[i + 1], LD[i + 2], LD[i + 3]]); // o OpenCV.js devolve 1 linha com N colunas
    ls = ls.map(l => ({ l, n: Math.hypot(l[2] - l[0], l[3] - l[1]), a: ((Math.atan2(l[3] - l[1], l[2] - l[0]) * 180 / Math.PI) + 180) % 180 })).sort((a, b) => b.n - a.n).slice(0, 30);
    const par = [], md = 0.1 * Math.min(Ws, Hs);
    const dAng = (a, b) => { const d = Math.abs(a - b); return Math.min(d, 180 - d); };
    for (let i = 0; i < ls.length; i++) for (let j = i + 1; j < ls.length; j++) {
      if (dAng(ls[i].a, ls[j].a) > 12) continue;
      const [ax, ay, bx, by] = ls[i].l, [cx, cy, dx, dy] = ls[j].l, px = (cx + dx) / 2, py = (cy + dy) / 2;
      if (Math.abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / ls[i].n < md) continue;
      par.push([i, j, ls[i].a]);
    }
    for (let x = 0; x < par.length; x++) for (let y = x + 1; y < par.length; y++) {
      if (dAng(par[x][2], par[y][2]) < 70) continue;
      const [i, j] = par[x], [p, q] = par[y];
      const pts = [cross(ls[i].l, ls[p].l), cross(ls[i].l, ls[q].l), cross(ls[j].l, ls[q].l), cross(ls[j].l, ls[p].l)];
      if (pts.every(Boolean)) cands.push(order(pts));
    }
    // nota: borda bem marcada + tamanho; tira repetidas
    const sc = [];
    for (const o of cands) { if (!okQuad(o, Ws, Hs, area0)) continue; const s = support(o, E); if (s >= 0.6) sc.push({ s: s + 0.35 * Math.sqrt(area4(o) / area0), o }); }
    sc.sort((a, b) => b.s - a.s);
    const top = [], tol = 0.04 * Math.max(Ws, Hs);
    for (const c of sc) {
      if (top.every(t => t.o.some((p, i) => Math.max(Math.abs(p.x - c.o[i].x), Math.abs(p.y - c.o[i].y)) > tol))) top.push(c);
      if (top.length >= K) break;
    }
    return top.map(c => {
      const o = c.o.map(p => ({ x: p.x / k, y: p.y / k }));
      const w = (dist(o[0], o[1]) + dist(o[3], o[2])) / 2, h = (dist(o[0], o[3]) + dist(o[1], o[2])) / 2;
      return { o, land: w > h, s: c.s };
    });
  } finally { [small, gray, e, e2, hsv, ch, E, ed, cnts, hier, L].forEach(m => m.delete()); }
}

// endireita a carta e leva a região da arte para S x S
function warpArt(src, o) {
  const CW = 488, CH = 680, A = ART, out = new cv.Mat();
  const from = cv.matFromArray(4, 1, cv.CV_32FC2, o.flatMap(p => [p.x, p.y]));
  const ax = A[0] * CW, ay = A[1] * CH, aw = A[2] * CW, ah = A[3] * CH;
  const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, CW, 0, CW, CH, 0, CH].map((v, i) => i % 2 === 0 ? (v - ax) * S / aw : (v - ay) * S / ah));
  const M = cv.getPerspectiveTransform(from, to);
  cv.warpPerspective(src, out, M, new cv.Size(S, S), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
  from.delete(); to.delete(); M.delete();
  const px = new Uint8ClampedArray(out.data); out.delete(); return px;
}
function guideArt(src, m) {
  const g = m.guide, out = new cv.Mat();
  const rect = new cv.Rect(Math.round((g[0] + g[2] * ART[0]) * m.w), Math.round((g[1] + g[3] * ART[1]) * m.h), Math.round(g[2] * ART[2] * m.w), Math.round(g[3] * ART[3] * m.h));
  rect.x = Math.max(0, rect.x); rect.y = Math.max(0, rect.y); rect.width = Math.min(m.w - rect.x, rect.width); rect.height = Math.min(m.h - rect.y, rect.height);
  const roi = src.roi(rect); cv.resize(roi, out, new cv.Size(S, S), 0, 0, cv.INTER_AREA); roi.delete();
  const px = new Uint8ClampedArray(out.data); out.delete(); return px;
}
// lista de recortes a testar, do mais provável para o menos: cada carta achada (deitada: os dois lados) e por fim a moldura da tela
function artCrops(m, K) {
  const src = cv.matFromImageData(new ImageData(new Uint8ClampedArray(m.data), m.w, m.h));
  try {
    const out = [];
    for (const c of findCards(src, K)) {
      const quad = c.o.map(p => [p.x / m.w, p.y / m.h]);
      if (c.land) {
        // carta deitada: não dá para saber de que lado fica o topo, então testa os dois
        // (com o modelo antigo só dá tempo de um: alterna a cada leitura)
        const o = c.o, l1 = [o[3], o[0], o[1], o[2]], l2 = [o[1], o[2], o[3], o[0]];
        const ord = !sess && (self.flip = !self.flip) ? [l2, l1] : [l1, l2];
        for (const q of ord) out.push({ px: warpArt(src, q), quad });
      }
      else { out.push({ px: warpArt(src, c.o), quad }); if (sess) out.push({ px: warpArt(src, [c.o[2], c.o[3], c.o[0], c.o[1]]), quad }); } // de cabeça para baixo
    }
    out.push({ px: guideArt(src, m), quad: null });
    return out;
  } finally { src.delete(); }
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
  // as 5 mais parecidas, para o botão "Não é essa" oferecer alternativas
  const top = [];
  for (const [n, s] of best) { if (top.length < 5 || s > top[top.length - 1][1]) { top.push([n, s]); top.sort((x, y) => y[1] - x[1]); if (top.length > 5) top.pop(); } }
  return { n: n1, s1: s1 / scale, s2: s2 / scale, top: top.map(x => x[0]) };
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
      // modelo próprio é rápido: testa várias candidatas e fica com a mais parecida com alguma carta
      // modelo antigo é lento: só a primeira candidata (ou a moldura)
      const crops = cv ? artCrops(m, sess ? 3 : 1) : [guideCrop(m)];
      const lista = sess ? crops.slice(0, m.max || 5) : [crops[0]];
      const t1 = performance.now();
      let best = null, tm = 0, tb = 0;
      for (const c of lista) {
        const a = performance.now(); const v = await embed(c.px); const b = performance.now();
        const r = search(v); tm += b - a; tb += performance.now() - b;
        if (!best || r.s1 > best.r.s1) best = { r, c };
        if (m.cedo && r.s1 - r.s2 >= m.cedo) break; // já está claro: não precisa testar as outras
      }
      self.postMessage({ t: "res", ...best.r, quad: best.c.quad, tentativas: lista.length, recortes: crops.length, ms0: Math.round(t1 - t0), ms: Math.round(tm), ms2: Math.round(tb), px: m.debug ? best.c.px : undefined });
    }
  } catch (err) { self.postMessage({ t: "err", e: String(err && err.message || err) }); }
};
