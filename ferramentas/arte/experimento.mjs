// Compara modelos e recortes para reconhecer a carta pela imagem, com fotos simuladas de câmera.
import fs from "node:fs";
import zlib from "node:zlib";
import sharp from "sharp";
import { AutoProcessor, AutoModel, CLIPVisionModelWithProjection, RawImage } from "@huggingface/transformers";
const NIDX = +(process.env.NIDX || 1500), NTEST = +(process.env.NTEST || 120);
const H = { "User-Agent": "LeitorMTG/0.1 (teste de arte)", Accept: "*/*" };
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function get(url) { for (let i = 0; ; i++) { try { const r = await fetch(url, { headers: H }); if (r.ok) return Buffer.from(await r.arrayBuffer()); } catch (e) { } if (i > 4) throw new Error(url); await sleep(800 * (i + 1)); } }
const bulk = JSON.parse(await get("https://api.scryfall.com/bulk-data"));
const ua = bulk.data.find(b => b.type === "unique_artwork");
let raw = await get(ua.jsonl_download_uri || ua.download_uri); if (raw[0] === 0x1f) raw = zlib.gunzipSync(raw);
const t = raw.toString().trim(); const cards = t.startsWith("[") ? JSON.parse(t) : t.split("\n").map(l => JSON.parse(l));
let rows = cards.filter(c => !c.digital && c.image_uris && c.image_uris.normal && (c.games || []).includes("paper") && !["token", "emblem", "art_series"].includes(c.layout)).map(c => ({ name: c.name, url: c.image_uris.normal }));
rows = rows.sort(() => Math.random() - .5).slice(0, NIDX);
const imgs = []; let nx = 0; await Promise.all(Array.from({ length: 8 }, async () => { while (nx < rows.length) { const i = nx++; imgs[i] = await get(rows[i].url).catch(() => null); } }));
console.log("imagens:", imgs.filter(Boolean).length);
const rnd = (a, b) => a + Math.random() * (b - a);
const LV = { limpa: { fill: [1, 1], rot: 0, blur: [.3, .3], br: [1, 1], off: 0, q: 90 }, leve: { fill: [.9, 1], rot: 2, blur: [.3, 1], br: [.8, 1.15], off: .02, q: 70 }, forte: { fill: [.7, 1], rot: 5, blur: [.3, 1.8], br: [.6, 1.3], off: .05, q: 55 } };
async function scene(buf, L) {
  const W = 400, Hh = Math.round(W * 88 / 63), fill = rnd(...L.fill);
  const cw = Math.round(W * fill), ch = Math.round(cw * 88 / 63);
  const bgc = { r: rnd(20, 200) | 0, g: rnd(20, 200) | 0, b: rnd(20, 200) | 0 };
  let card = await sharp(buf).resize(cw, ch, { fit: "fill" }).rotate(rnd(-L.rot, L.rot), { background: bgc }).toBuffer();
  const m = await sharp(card).metadata();
  if (m.width > W || m.height > Hh) { card = await sharp(card).resize(W, Hh, { fit: "inside" }).toBuffer(); }
  const m2 = await sharp(card).metadata();
  const left = Math.max(0, Math.min(W - m2.width, Math.round((W - m2.width) / 2 + rnd(-L.off, L.off) * W))), top = Math.max(0, Math.min(Hh - m2.height, Math.round((Hh - m2.height) / 2 + rnd(-L.off, L.off) * Hh)));
  const s = await sharp({ create: { width: W, height: Hh, channels: 3, background: bgc } }).composite([{ input: card, left, top }]).png().toBuffer();
  return sharp(s).modulate({ brightness: rnd(...L.br) }).blur(rnd(...L.blur)).jpeg({ quality: L.q }).toBuffer();
}
// recorte: carta inteira ou só a arte; sempre achatado para quadrado
const ART = [0.08, 0.11, 0.84, 0.45];
async function prep(buf, reg) {
  let s = sharp(buf).removeAlpha();
  if (reg === "arte") { const m = await sharp(buf).metadata(); s = sharp(buf).removeAlpha().extract({ left: Math.round(m.width * ART[0]), top: Math.round(m.height * ART[1]), width: Math.round(m.width * ART[2]), height: Math.round(m.height * ART[3]) }); }
  const { data, info } = await s.resize(256, 256, { fit: "fill" }).raw().toBuffer({ resolveWithObject: true });
  return new RawImage(new Uint8ClampedArray(data), info.width, info.height, 3);
}
const MODELS = [
  { id: "Xenova/mobileclip_s0", kind: "clip" },
  { id: "Xenova/dinov2-small", kind: "dino" },
];
const out = [];
for (const M of MODELS) {
  const proc = await AutoProcessor.from_pretrained(M.id);
  const model = M.kind === "clip" ? await CLIPVisionModelWithProjection.from_pretrained(M.id, { dtype: "q8" }) : await AutoModel.from_pretrained(M.id, { dtype: "q8" });
  async function emb(img) {
    const o = await model(await proc(img));
    let v;
    if (M.kind === "clip") v = Array.from(o.image_embeds.data);
    else { const h = o.last_hidden_state; const [_, T, D] = h.dims; const d = h.data; v = new Array(D * 2).fill(0); for (let k = 0; k < D; k++) v[k] = d[k]; for (let tk = 1; tk < T; tk++) for (let k = 0; k < D; k++) v[D + k] += d[tk * D + k] / (T - 1); }
    return v;
  }
  const norm = v => { let n = Math.hypot(...v) || 1; return v.map(x => x / n); };
  const variants = M.kind === "clip" ? [["v", v => v]] : [["cls", v => v.slice(0, v.length / 2)], ["media", v => v.slice(v.length / 2)], ["cls+media", v => v]];
  for (const reg of ["carta", "arte"]) {
    const t0 = Date.now(); const idx = [];
    for (let i = 0; i < rows.length; i++) if (imgs[i]) idx.push({ i, v: await emb(await prep(imgs[i], reg)) });
    const ms = Math.round((Date.now() - t0) / idx.length);
    for (const [lv, L] of Object.entries(LV)) {
      const tests = [];
      for (let k = 0; k < NTEST; k++) { const r = idx[Math.floor(Math.random() * idx.length)]; tests.push({ i: r.i, v: await emb(await prep(await scene(imgs[r.i], L), reg)) }); }
      for (const [vn, f] of variants) {
        const I = idx.map(x => ({ i: x.i, v: norm(f(x.v)) }));
        let ok = 0, ms2 = [];
        for (const q of tests) { const qv = norm(f(q.v)); let b1 = -9, i1 = -1, b2 = -9; for (const x of I) { let s = 0; for (let d = 0; d < qv.length; d++) s += qv[d] * x.v[d]; if (s > b1) { b2 = b1; b1 = s; i1 = x.i } else if (s > b2) b2 = s; } const good = rows[i1].name === rows[q.i].name; if (good) ok++; ms2.push([good, b1 - b2]); }
        const okm = ms2.filter(x => x[0]).map(x => x[1]).sort((a, b) => a - b), bad = ms2.filter(x => !x[0]).map(x => x[1]).sort((a, b) => a - b);
        const r = { modelo: M.id.split("/")[1], recorte: reg, vetor: vn, nivel: lv, acerto: Math.round(100 * ok / tests.length) + "%", margem_certo_mediana: +(okm[okm.length >> 1] || 0).toFixed(3), margem_erro_p90: +(bad[Math.floor(bad.length * .9)] || 0).toFixed(3), ms_por_imagem: ms };
        console.log(JSON.stringify(r)); out.push(r);
      }
    }
  }
}
const md = "| modelo | recorte | vetor | nível | acerto | margem certo | margem erro p90 | ms |\n|---|---|---|---|---|---|---|---|\n" + out.map(r => `| ${r.modelo} | ${r.recorte} | ${r.vetor} | ${r.nivel} | ${r.acerto} | ${r.margem_certo_mediana} | ${r.margem_erro_p90} | ${r.ms_por_imagem} |`).join("\n");
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + "\n");
console.log(md);
