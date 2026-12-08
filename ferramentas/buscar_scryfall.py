"""Busca no Scryfall o texto em inglês (Oracle) e a impressão em português, se existir, das cartas listadas."""
import json, time, urllib.request, urllib.parse, sys

UA = {"User-Agent": "LeitorMTG/0.1", "Accept": "application/json"}

def get(url, data=None):
    req = urllib.request.Request(url, data=data, headers={**UA, **({"Content-Type": "application/json"} if data else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    finally:
        time.sleep(0.12)

def face_fields(c, prefix):
    if "card_faces" in c:
        return [{k: f.get(prefix + k if prefix else k, f.get(k)) for k in ("name", "type_line", "text" if prefix else "oracle_text")} for f in c["card_faces"]]
    return [{k: c.get(prefix + k if prefix else k, c.get(k)) for k in ("name", "type_line", "text" if prefix else "oracle_text")}]

names = [n.strip() for n in open(sys.argv[1], encoding="utf-8") if n.strip()]
out = {}
for i in range(0, len(names), 70):
    res = get("https://api.scryfall.com/cards/collection", json.dumps({"identifiers": [{"name": n} for n in names[i:i+70]]}).encode())
    for c in res["data"]:
        faces = c.get("card_faces") or [c]
        out[c["name"].split(" // ")[0]] = {"mana": c.get("mana_cost") or faces[0].get("mana_cost"), "faces": [{"name": f["name"], "type": f.get("type_line"), "text": f.get("oracle_text", "")} for f in faces]}
    for nf in res.get("not_found", []):
        print("nao encontrada:", nf)
for n, d in out.items():
    q = urllib.parse.quote(f'!"{n}" lang:pt')
    r = get(f"https://api.scryfall.com/cards/search?q={q}&unique=prints&order=released")
    if r and r.get("data"):
        c = r["data"][0]
        faces = c.get("card_faces") or [c]
        d["pt"] = {"set": c["set"], "faces": [{"name": f.get("printed_name"), "type": f.get("printed_type_line"), "text": f.get("printed_text")} for f in faces]}
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "cartas;", sum("pt" in d for d in out.values()), "com impressão em PT")
