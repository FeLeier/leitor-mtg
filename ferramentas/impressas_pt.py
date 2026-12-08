"""Baixa o arquivo "All Cards" do Scryfall e guarda o texto impresso em português das cartas que não estão no Arena."""
import json, sys, urllib.request, time, gzip, io
UA = {"User-Agent": "LeitorMTG/0.1", "Accept": "application/json"}
arena = set(json.load(open(sys.argv[1], encoding="utf-8")))
lista = json.load(urllib.request.urlopen(urllib.request.Request("https://api.scryfall.com/bulk-data", headers=UA)))
meta = next(b for b in lista["data"] if b["type"] == "all_cards")
print("metadados:", json.dumps(meta)[:800])
if "download_uri" not in meta and meta.get("uri"):
    time.sleep(0.2)
    meta = json.load(urllib.request.urlopen(urllib.request.Request(meta["uri"], headers=UA)))
    print("metadados (detalhe):", json.dumps(meta)[:800])
link = meta.get("download_uri") or next(v for k, v in meta.items() if isinstance(v, str) and v.startswith("https://") and ".json" in v)
time.sleep(0.2)
out = {}
with urllib.request.urlopen(urllib.request.Request(link, headers={**UA, "Accept-Encoding": "gzip"})) as resp:
    r = gzip.GzipFile(fileobj=resp) if (link.endswith(".gz") or resp.headers.get("Content-Encoding") == "gzip") else resp
    for raw in r:
        line = raw.decode("utf-8").strip().rstrip(",")
        if not line.startswith("{") or '"lang":"pt"' not in line.replace(" ", ""):
            continue
        c = json.loads(line)
        if c.get("lang") != "pt":
            continue
        name = c["name"].split(" // ")[0]
        if name in arena:
            continue
        faces = c.get("card_faces") or [c]
        f0 = faces[0]
        if not (f0.get("printed_name") or c.get("printed_name")):
            continue
        prev = out.get(name)
        if prev and prev["date"] >= c.get("released_at", ""):
            continue
        out[name] = {"date": c.get("released_at", ""), "pt": {"set": c["set"], "faces": [
            {"name": f.get("printed_name") or c.get("printed_name"), "type": f.get("printed_type_line") or c.get("printed_type_line"),
             "text": f.get("printed_text") or (c.get("printed_text") if len(faces) == 1 else "")} for f in faces]}}
for v in out.values():
    v.pop("date")
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(len(out), "cartas com impressão em português fora do Arena")
