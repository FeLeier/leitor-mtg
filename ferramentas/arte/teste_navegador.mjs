// Testa o reconhecimento pela arte dentro de um navegador de verdade (o mesmo código do app).
import { chromium } from "playwright";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
const root = process.cwd();
const srv = http.createServer((q, r) => { let f = path.join(root, decodeURIComponent(q.url.split("?")[0])); if (f.endsWith("/")) f += "index.html"; fs.readFile(f, (e, b) => { if (e) { r.writeHead(404); r.end(); return; } r.writeHead(200, { "Content-Type": f.endsWith(".html") ? "text/html" : f.endsWith(".js") ? "text/javascript" : f.endsWith(".json") ? "application/json" : "application/octet-stream" }); r.end(b); }); }).listen(8765);
const H = { "User-Agent": "LeitorMTG/0.1 (teste)", Accept: "application/json" };
const names = ["Sol Ring", "Lingering Souls", "Lightning Bolt", "Counterspell", "Llanowar Elves", "Swords to Plowshares", "Arcane Signet", "Cultivate"];
const imgs = [];
for (const n of names) { const r = await fetch("https://api.scryfall.com/cards/named?exact=" + encodeURIComponent(n), { headers: H }); const j = await r.json(); const u = j.image_uris.normal; const b = Buffer.from(await (await fetch(u, { headers: { "User-Agent": H["User-Agent"], Accept: "image/*" } })).arrayBuffer()); console.log(n, b.length, b.slice(0, 4).toString("hex")); imgs.push({ n, b64: "data:image/jpeg;base64," + b.toString("base64") }); await new Promise(r => setTimeout(r, 150)); }
const b = await chromium.launch(); const p = await b.newPage();
p.on("console", m => console.log("console:", m.text())); p.on("pageerror", e => console.log("pageerror:", e.message));
await p.goto("http://localhost:8765/");
const t0 = Date.now();
await p.evaluate(() => LEITOR.artStart());
await p.waitForFunction(() => LEITOR.ART.st !== "loading", null, { timeout: 600000 });
console.log("estado:", await p.evaluate(() => LEITOR.ART.st), "preparo:", Math.round((Date.now() - t0) / 1000) + "s", "info:", await p.evaluate(() => document.getElementById("artinfo").textContent));
const out = await p.evaluate(async imgs => {
  const ART = LEITOR.ART; const res = [];
  for (const it of imgs) {
    const im = new Image(); im.src = it.b64; await im.decode();
    const A = ART.meta.arte, W = 256;
    const c = new OffscreenCanvas(W, W), g = c.getContext("2d");
    g.filter = "blur(1px) brightness(0.85)";
    g.drawImage(im, im.width * A[0], im.height * A[1], im.width * A[2], im.height * A[3], 0, 0, W, W);
    const d = g.getImageData(0, 0, W, W);
    const r = await new Promise(ok => { ART.w.onmessage = e => ok(e.data); ART.w.postMessage({ t: "emb", data: d.data, w: W, h: W }, [d.data.buffer]); });
    res.push({ carta: it.n, achou: ART.meta.nomes[r.n], s1: +r.s1.toFixed(3), margem: +(r.s1 - r.s2).toFixed(3), ms_modelo: r.ms, ms_busca: r.ms2 });
  }
  return res;
}, imgs);
console.table(out);
const md = "| carta | achou | s1 | margem | ms modelo | ms busca |\n|---|---|---|---|---|---|\n" + out.map(r => `| ${r.carta} | ${r.achou} | ${r.s1} | ${r.margem} | ${r.ms_modelo} | ${r.ms_busca} |`).join("\n");
if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + "\n");
await b.close(); srv.close();
