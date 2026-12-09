// Gera o índice de "impressões digitais" das artes de todas as cartas (para reconhecer pela imagem).
// Roda no GitHub Actions: baixa a lista de artes únicas do Scryfall, baixa cada imagem e calcula o vetor com o MobileCLIP.
import fs from "node:fs";
import zlib from "node:zlib";
import sharp from "sharp";
import { AutoProcessor, AutoModel, RawImage } from "@huggingface/transformers";

const MODEL = "Xenova/dinov2-small", DTYPE = "q8";
// região da arte dentro da carta (x, y, largura, altura), achatada para quadrado 256x256
const ART = [0.08, 0.11, 0.84, 0.45];
const cfg = JSON.parse(fs.readFileSync(new URL("./config.json", import.meta.url)));
const OUT = process.argv[2] || "dados/arte";
const H = { "User-Agent": "LeitorMTG/0.1 (indice de artes)", Accept: "application/json;q=0.9,*/*;q=0.8" };
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function get(url, tries = 5) {
  for (let i = 0; ; i++) {
    try { const r = await fetch(url, { headers: H }); if (r.ok) return Buffer.from(await r.arrayBuffer()); if (r.status !== 429 && r.status < 500) throw new Error(r.status + " " + url); }
    catch (e) { if (i >= tries) throw e; }
    await sleep(1000 * (i + 1));
  }
}

// 1. lista de artes únicas
const bulk = JSON.parse(await get("https://api.scryfall.com/bulk-data"));
const ua = bulk.data.find(b => b.type === "unique_artwork");
const link = ua.jsonl_download_uri || ua.download_uri;
console.log("bulk:", link);
let raw = await get(link);
if (raw[0] === 0x1f && raw[1] === 0x8b) raw = zlib.gunzipSync(raw);
let txt = raw.toString("utf8").trim();
const cards = txt.startsWith("[") ? JSON.parse(txt) : txt.split("\n").map(l => JSON.parse(l));
const SKIP_LAYOUT = new Set(["token", "double_faced_token", "emblem", "art_series", "vanguard", "scheme", "planar", "reversible_card"]);
let rows = [];
for (const c of cards) {
  if (c.digital || SKIP_LAYOUT.has(c.layout) || c.set_type === "memorabilia" || c.set_type === "token") continue;
  if (!(c.games || []).includes("paper")) continue;
  const name = c.name.split(" // ")[0];
  if (c.image_uris && c.image_uris.normal) rows.push({ name, url: c.image_uris.normal });
  else if (c.card_faces) for (const f of c.card_faces) if (f.image_uris && f.image_uris.normal) rows.push({ name, url: f.image_uris.normal });
}
console.log("cartas no bulk:", cards.length, "imagens a indexar:", rows.length);
if (cfg.limite) { rows = rows.sort(() => Math.random() - .5).slice(0, cfg.limite); console.log("limite de teste:", rows.length); }

// 2. modelo
const processor = await AutoProcessor.from_pretrained(MODEL);
const model = await AutoModel.from_pretrained(MODEL, { dtype: DTYPE });
async function embed(buf) {
  const m = await sharp(buf).metadata();
  const { data, info } = await sharp(buf).removeAlpha().extract({ left: Math.round(m.width * ART[0]), top: Math.round(m.height * ART[1]), width: Math.round(m.width * ART[2]), height: Math.round(m.height * ART[3]) })
    .resize(256, 256, { fit: "fill" }).raw().toBuffer({ resolveWithObject: true });
  const img = new RawImage(new Uint8ClampedArray(data), info.width, info.height, 3);
  const { last_hidden_state: h } = await model(await processor(img));
  const [, T, D] = h.dims, d = h.data, v = new Float32Array(D);
  for (let t = 1; t < T; t++) for (let k = 0; k < D; k++) v[k] += d[t * D + k];
  let n = 0; for (let k = 0; k < D; k++) n += v[k] * v[k]; n = Math.sqrt(n) || 1;
  for (let k = 0; k < D; k++) v[k] /= n;
  return v;
}

// 3. baixar e calcular (downloads em paralelo, cálculo em sequência)
const N = rows.length; let DIM = 0, E = null;
const imgs = new Array(N); let next = 0, done = 0, fail = 0;
let cur = 0;
async function dl() { while (next < N) { while (next - cur > 300) await sleep(50); const i = next++; try { imgs[i] = await get(rows[i].url); } catch (e) { imgs[i] = null; } } }
const dls = Promise.all(Array.from({ length: 6 }, dl));
const t0 = Date.now(); let tEmb = 0;
const keep = [];
for (let i = 0; i < N; i++) {
  cur = i;
  while (imgs[i] === undefined) await sleep(20);
  const b = imgs[i]; imgs[i] = 0;
  if (!b) { fail++; continue; }
  const t = Date.now(); let v;
  try { v = await embed(b); } catch (e) { fail++; continue; }
  tEmb += Date.now() - t;
  if (!E) { DIM = v.length; E = new Float32Array(N * DIM); }
  E.set(v, keep.length * DIM); keep.push(i);
  if (++done % 1000 === 0) console.log(done, "de", N, Math.round((Date.now() - t0) / 1000) + "s");
}
await dls;
console.log("feitas:", done, "falhas:", fail, "tempo médio do modelo:", Math.round(tEmb / Math.max(1, done)), "ms");

// 4. salvar: vetores em int8 com escala única, e o nome de cada linha
let mx = 0; for (let i = 0; i < keep.length * DIM; i++) mx = Math.max(mx, Math.abs(E[i]));
const scale = 127 / mx;
const Q = new Int8Array(keep.length * DIM);
for (let i = 0; i < Q.length; i++) Q[i] = Math.max(-127, Math.min(127, Math.round(E[i] * scale)));
const names = [...new Set(keep.map(i => rows[i].name))].sort();
const nid = new Map(names.map((n, i) => [n, i]));
const ids = new Uint16Array(keep.map(i => nid.get(rows[i].name)));
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(OUT + "/vetores.bin", Buffer.from(Q.buffer));
fs.writeFileSync(OUT + "/ids.bin", Buffer.from(ids.buffer));
const meta = { modelo: MODEL, dtype: DTYPE, arte: ART, vetor: "media", dim: DIM, escala: scale, linhas: keep.length, nomes: names, gerado: new Date().toISOString(), teste: !!cfg.limite };
fs.writeFileSync(OUT + "/meta.json", JSON.stringify(meta));

// 5. avaliação: imita a foto da câmera (fundo, giro, desfoque, luz, JPEG) e confere se acha a carta certa
const A = Math.min(cfg.avaliar || 0, keep.length), res = [];
function search(q) {
  const qi = new Float32Array(DIM); for (let d = 0; d < DIM; d++) qi[d] = q[d];
  let b1 = -9, n1 = -1, b2 = -9;
  const best = new Map();
  for (let r = 0; r < keep.length; r++) { let s = 0; const o = r * DIM; for (let d = 0; d < DIM; d++) s += qi[d] * Q[o + d]; s /= scale; const n = ids[r]; if (!best.has(n) || best.get(n) < s) best.set(n, s); }
  for (const [n, s] of best) { if (s > b1) { b2 = b1; b1 = s; n1 = n; } else if (s > b2) b2 = s; }
  return { n: n1, s1: b1, s2: b2 };
}
const rnd = (a, b) => a + Math.random() * (b - a);
for (let k = 0; k < A; k++) {
  const r = keep[Math.floor(Math.random() * keep.length)];
  const buf = await get(rows[r].url);
  const forte = k % 2 === 0;
  const fill = forte ? rnd(.7, 1) : rnd(.9, 1); // quanto da moldura a carta ocupa
  const W = 400, Hh = Math.round(W * 88 / 63);
  const cw = Math.round(W * fill), ch = Math.round(cw * 88 / 63);
  const card = await sharp(buf).resize(cw, ch).rotate(forte ? rnd(-5, 5) : rnd(-2, 2), { background: { r: rnd(0, 255) | 0, g: rnd(0, 255) | 0, b: rnd(0, 255) | 0 } }).toBuffer();
  const meta2 = await sharp(card).metadata();
  const bg = { r: rnd(20, 200) | 0, g: rnd(20, 200) | 0, b: rnd(20, 200) | 0 };
  const left = Math.max(0, Math.round((W - meta2.width) / 2 + rnd(-.05, .05) * W * (forte ? 1 : .4))), top = Math.max(0, Math.round((Hh - meta2.height) / 2 + rnd(-.05, .05) * Hh * (forte ? 1 : .4)));
  let scene = await sharp({ create: { width: W + meta2.width, height: Hh + meta2.height, channels: 3, background: bg } }).composite([{ input: card, left, top }]).png().toBuffer();
  scene = await sharp(scene).extract({ left: 0, top: 0, width: W, height: Hh })
    .modulate({ brightness: rnd(.6, 1.3) }).blur(rnd(.3, 1.8)).jpeg({ quality: 55 }).toBuffer();
  const t = Date.now(); const q = await embed(scene); const te = Date.now() - t;
  const s = search(q);
  res.push({ forte, ok: names[s.n] === rows[r].name, s1: +s.s1.toFixed(3), m: +(s.s1 - s.s2).toFixed(3), fill: +fill.toFixed(2), ms: te });
}
const ok = res.filter(x => x.ok).length;
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(p * (s.length - 1))] : null; };
const resumo = { linhas: keep.length, testes: A, acertos: ok, acerto_leve: res.filter(x => !x.forte && x.ok).length + "/" + res.filter(x => !x.forte).length, acerto_forte: res.filter(x => x.forte && x.ok).length + "/" + res.filter(x => x.forte).length, ms_medio: Math.round(res.reduce((a, x) => a + x.ms, 0) / Math.max(1, res.length)),
  s1_certo: [.1, .5, .9].map(p => pct(res.filter(x => x.ok).map(x => x.s1), p)), s1_errado: [.1, .5, .9].map(p => pct(res.filter(x => !x.ok).map(x => x.s1), p)),
  margem_certo: [.1, .5, .9].map(p => pct(res.filter(x => x.ok).map(x => x.m), p)), margem_errado: [.1, .5, .9].map(p => pct(res.filter(x => !x.ok).map(x => x.m), p)),
  limiares: [.02, .03, .04, .05, .08].map(m => ({ margem: m, aceitos: res.filter(x => x.m >= m).length, errados_aceitos: res.filter(x => x.m >= m && !x.ok).length })) };
console.log(JSON.stringify(resumo, null, 1));
fs.writeFileSync(OUT + "/avaliacao.json", JSON.stringify({ resumo, res }));
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, "```\n" + JSON.stringify(resumo, null, 1) + "\n```\n");
