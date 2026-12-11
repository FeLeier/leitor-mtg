"""Gera o histórico de preços (até 90 dias) a partir do MTGJSON.

Lê AllIdentifiers (uuid -> id do Scryfall e nome) e AllPrices (preços diários),
em fluxo para não estourar a memória, e escreve em <saida>/:
  h/<2 primeiras letras do id do Scryfall>.json  {"dias":[...], "c":{id:[preço ou null,...]}}
  movers.json   maiores altas e quedas dos últimos 7 dias
  meta.json     data de geração e quantos ids
Preço usado: TCGplayer, papel, varejo, normal (se não houver, foil). Em US$.
"""
import json, lzma, os, sys, urllib.request, datetime
import ijson

BASE = "https://mtgjson.com/api/v5/"
saida = sys.argv[1] if len(sys.argv) > 1 else "saida_precos"
os.makedirs(os.path.join(saida, "h"), exist_ok=True)

def baixa(nome):
    if not os.path.exists(nome):
        print("baixando", nome, flush=True)
        urllib.request.urlretrieve(BASE + nome, nome)
    return lzma.open(nome, "rb")

ids = {}
with baixa("AllIdentifiers.json.xz") as f:
    for uuid, c in ijson.kvitems(f, "data"):
        sid = (c.get("identifiers") or {}).get("scryfallId")
        ruim = c.get("layout") in ("token", "double_faced_token", "emblem", "art_series") or c.get("isOversized") or c.get("isFunny") or c.get("isOnlineOnly")
        if sid and not ruim and (c.get("availability") is None or "paper" in c.get("availability")):
            ids[uuid] = (sid, c.get("name", "").split(" // ")[0], c.get("setCode", ""))
print("ids", len(ids), flush=True)

series = {}
datas = set()
with baixa("AllPrices.json.xz") as f:
    for uuid, p in ijson.kvitems(f, "data"):
        if uuid not in ids:
            continue
        tcg = ((p.get("paper") or {}).get("tcgplayer") or {}).get("retail") or {}
        s = tcg.get("normal") or tcg.get("foil")
        if not s:
            continue
        sid = ids[uuid][0]
        if sid in series:  # mesma impressão do Scryfall: fica com a série normal
            continue
        s = {d: float(v) for d, v in s.items()}
        series[sid] = (s, ids[uuid][1], ids[uuid][2])
        datas.update(s)
print("series", len(series), flush=True)

dias = sorted(datas)[-90:]
shards = {}
for sid, (s, nome, setc) in series.items():
    linha = [round(s[d], 2) if d in s else None for d in dias]
    if any(v is not None for v in linha):
        shards.setdefault(sid[:2], {})[sid] = linha
for k, v in shards.items():
    with open(os.path.join(saida, "h", k + ".json"), "w") as o:
        json.dump({"dias": dias, "c": v}, o, separators=(",", ":"))

def mediana(s, ate, n=3):
    # mediana dos últimos n dias com preço até a data: um dia de preço errado não vira "alta"
    ds = sorted(d for d in s if d <= ate)[-n:]
    if not ds:
        return None
    v = sorted(s[d] for d in ds)
    return v[len(v) // 2]

fim = dias[-1]
ini = (datetime.date.fromisoformat(fim) - datetime.timedelta(days=7)).isoformat()
mov = {}
for sid, (s, nome, setc) in series.items():
    if fim not in s:
        continue
    a, b = mediana(s, ini), mediana(s, fim)
    if not a or not b or min(a, b) < 2:  # ignora cartas baratas, onde % engana
        continue
    pct = (b - a) / a * 100
    if abs(pct) < 10 or abs(pct) > 400:  # acima disso costuma ser erro de dado
        continue
    atual = mov.get(nome)
    if atual is None or abs(pct) > abs(atual["p"]):
        mov[nome] = {"n": nome, "id": sid, "set": setc, "de": round(a, 2), "para": round(b, 2), "p": round(pct, 1)}
lst = sorted(mov.values(), key=lambda x: x["p"])
json.dump({"ate": fim, "desde": ini, "sobe": [x for x in lst[::-1] if x["p"] > 0][:30], "desce": [x for x in lst if x["p"] < 0][:30]},
          open(os.path.join(saida, "movers.json"), "w"), separators=(",", ":"), ensure_ascii=False)
json.dump({"gerado": datetime.datetime.now(datetime.timezone.utc).isoformat(), "ate": fim, "dias": len(dias), "ids": sum(len(v) for v in shards.values())},
          open(os.path.join(saida, "meta.json"), "w"))
print("ok", fim, len(dias), "dias", flush=True)
