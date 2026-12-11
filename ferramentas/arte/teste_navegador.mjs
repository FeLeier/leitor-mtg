// Testa o reconhecimento pela arte dentro de um navegador de verdade (o mesmo código do app).
import { chromium } from "playwright";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
const root = process.cwd();
const srv = http.createServer((q, r) => { let f = path.join(root, decodeURIComponent(q.url.split("?")[0])); if (f.endsWith("/")) f += "index.html"; fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); r.end(); return; } r.writeHead(200, { "Content-Type": f.endsWith(".html") ? "text/html" : f.endsWith(".js") ? "text/javascript" : f.endsWith(".json") ? "application/json" : "application/octet-stream" }); r.end(b); }); }).listen(8765);
const H = { "User-Agent": "LeitorMTG/0.1 (teste)", Accept: "application/json" };
const imgs = [];
for (let k = 0; k < 40; k++) {
  const r = await fetch("https://api.scryfall.com/cards/random?q=" + encodeURIComponent("game:paper -is:token lang:en"), { headers: H }); const j = await r.json();
  const u = (j.image_uris || (j.card_faces && j.card_faces[0].image_uris) || {}).normal; if (!u) continue;
  const b = Buffer.from(await (await fetch(u, { headers: { "User-Agent": H["User-Agent"], Accept: "image/*" } })).arrayBuffer());
  imgs.push({ n: j.name.split(" // ")[0], b64: "data:image/jpeg;base64," + b.toString("base64") }); await new Promise(r => setTimeout(r, 120));
}
const b = await chromium.launch(); const p = await b.newPage();
p.on("console", m => console.log("console:", m.text())); p.on("pageerror", e => console.log("pageerror:", e.message));
await p.goto("http://localhost:8765/");
const t0 = Date.now();
await p.evaluate(() => { document.getElementById("start").remove(); return LEITOR.artStart(); });
await p.waitForFunction(() => LEITOR.ART.st !== "loading", null, { timeout: 600000 });
console.log("estado:", await p.evaluate(() => LEITOR.ART.st), "preparo:", Math.round((Date.now() - t0) / 1000) + "s", "info:", await p.evaluate(() => document.getElementById("artinfo").textContent), "opencv:", await p.evaluate(() => LEITOR.ART.cv));
const out = await p.evaluate(async imgs => {
  const ART = LEITOR.ART; const res = []; const rnd = (a, b) => a + Math.random() * (b - a);
  for (const it of imgs) {
    const im = new Image(); im.src = it.b64; await im.decode();
    // cena de câmera: fundo, carta menor ou maior que a moldura, fora do centro, girada, desfocada
    const W = 576, Hh = 1024, c = new OffscreenCanvas(W, Hh), g = c.getContext("2d");
    const gr = g.createLinearGradient(0, 0, W, Hh); gr.addColorStop(0, `hsl(${rnd(0, 360)},30%,${rnd(20, 60)}%)`); gr.addColorStop(1, `hsl(${rnd(0, 360)},30%,${rnd(20, 60)}%)`); g.fillStyle = gr; g.fillRect(0, 0, W, Hh);
    const cw = W * rnd(.35, .75), ch = cw * 88 / 63;
    g.save(); g.translate(W / 2 + rnd(-.12, .12) * W, Hh * .42 + rnd(-.1, .1) * Hh); g.rotate(rnd(-10, 10) * Math.PI / 180);
    g.filter = `blur(${rnd(0, 1.5)}px) brightness(${rnd(.65, 1.2)})`; g.drawImage(im, -cw / 2, -ch / 2, cw, ch); g.restore();
    const d = g.getImageData(0, 0, W, Hh);
    const r = await new Promise(ok => { ART.w.onmessage = e => ok(e.data); ART.w.postMessage({ t: "emb", data: d.data.buffer, w: W, h: Hh, guide: [.14, .2, .72, .56], cedo: ART.meta.margem || 0 }, [d.data.buffer]); });
    if (r.t !== "res") { res.push({ carta: it.n, erro: r.e }); continue; }
    const nome = ART.meta.nomes[r.n], marg = r.s1 - r.s2;
    res.push({ carta: it.n, achou: nome, certo: nome === it.n, aceito: marg >= (ART.meta.margem || 0.04), borda: !!r.quad, margem: +marg.toFixed(3), ms_borda: r.ms0, ms_modelo: r.ms, ms_busca: r.ms2 });
  }
  return res;
}, imgs);
const ok = out.filter(r => r.certo).length, acc = out.filter(r => r.aceito), accOk = acc.filter(r => r.certo).length, borda = out.filter(r => r.borda).length;
const resumo = `cenas: ${out.length} | borda achada: ${borda} | top1 certo: ${ok} | aceitos (margem mínima do pacote): ${acc.length}, certos entre aceitos: ${accOk} | tempo médio total: ${Math.round(out.reduce((a, r) => a + (r.ms_borda || 0) + (r.ms_modelo || 0) + (r.ms_busca || 0), 0) / out.length)} ms`;
console.log(resumo);
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, resumo + "\n\n");
console.table(out);
const md = "| carta | achou | certo | borda | margem | ms |\n|---|---|---|---|---|---|\n" + out.map(r => `| ${r.carta} | ${r.achou} | ${r.certo} | ${r.borda} | ${r.margem} | ${(r.ms_borda||0)+(r.ms_modelo||0)+(r.ms_busca||0)} |`).join("\n");
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + "\n");
await b.close(); srv.close();
