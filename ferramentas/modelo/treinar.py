# Treina o modelo próprio do Leitor MTG para reconhecer a carta pela arte.
#
# Roda numa máquina com placa de vídeo (Kaggle, Colab ou um PC com NVIDIA):
#   pip install timm kornia onnx onnxruntime
#   python treinar.py --saida saida
#
# O que faz, em ordem:
#   1. baixa do Scryfall a lista de artes únicas e a imagem de cada carta;
#   2. recorta a região da arte (a mesma que o app recorta) com uma folga em volta;
#   3. treina um modelo pequeno (MobileNetV3) a reconhecer cada arte mesmo em foto ruim:
#      torta, desfocada, com reflexo, escura, com ruído, comprimida;
#   4. exporta para ONNX (roda no navegador) e gera o índice no formato do app;
#   5. mede o acerto em fotos simuladas e grava tudo em saida/ e saida.zip.
#
# Imagens de cartas: Scryfall. Magic: The Gathering é marca da Wizards of the Coast.
# Uso de fã, gratuito, não oficial.
import argparse, io, json, math, os, random, shutil, sys, time, zipfile, gzip
from concurrent.futures import ThreadPoolExecutor
import urllib.request

import numpy as np
from PIL import Image

ART = [0.08, 0.11, 0.84, 0.45]   # região da arte dentro da carta (x, y, largura, altura); igual ao app
FOLGA = 0.10                     # quanto a mais guardamos em volta da arte, de cada lado
GUARDA = 272                     # tamanho da imagem guardada (arte + folga)
ENTRADA = 224                    # tamanho que entra no modelo
UA = {"User-Agent": "LeitorMTG/0.2 (treino do modelo de artes)", "Accept": "application/json;q=0.9,*/*;q=0.8"}
SKIP_LAYOUT = {"token", "double_faced_token", "emblem", "art_series", "vanguard", "scheme", "planar", "reversible_card"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def baixar(url, tentativas=6):
    for i in range(tentativas):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            if i == tentativas - 1:
                raise
            time.sleep(1.5 * (i + 1))


# ---------------------------------------------------------------- 1 e 2: dados
def lista_artes():
    bulk = json.loads(baixar("https://api.scryfall.com/bulk-data"))
    ua = next(b for b in bulk["data"] if b["type"] == "unique_artwork")
    raw = baixar(ua.get("jsonl_download_uri") or ua["download_uri"])
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    txt = raw.decode("utf8").strip()
    cards = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.split("\n") if l]
    rows = []
    for c in cards:
        if c.get("digital") or c.get("layout") in SKIP_LAYOUT or c.get("set_type") in ("memorabilia", "token"):
            continue
        if "paper" not in (c.get("games") or []):
            continue
        name = c["name"].split(" // ")[0]
        if c.get("image_uris", {}).get("normal"):
            rows.append({"name": name, "url": c["image_uris"]["normal"], "id": c["id"]})
        else:
            for k, f in enumerate(c.get("card_faces") or []):
                if f.get("image_uris", {}).get("normal"):
                    rows.append({"name": name, "url": f["image_uris"]["normal"], "id": c["id"] + "_" + str(k)})
    log("cartas no bulk:", len(cards), "imagens:", len(rows))
    return rows


def recorte_com_folga(img):
    """Recorta a arte com FOLGA em volta e devolve GUARDA x GUARDA."""
    W, H = img.size
    x, y, w, h = ART[0] * W, ART[1] * H, ART[2] * W, ART[3] * H
    fx, fy = w * FOLGA, h * FOLGA
    box = (x - fx, y - fy, x + w + fx, y + h + fy)
    # a folga pode passar da borda da imagem: completa repetindo a borda
    pad = int(max(0, -box[0], -box[1], box[2] - W, box[3] - H)) + 2
    if pad > 2:
        arr = np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        img = Image.fromarray(arr)
        box = (box[0] + pad, box[1] + pad, box[2] + pad, box[3] + pad)
    return img.crop(tuple(round(v) for v in box)).resize((GUARDA, GUARDA), Image.BILINEAR)


def preparar_dados(pasta, limite, paralelo, saida):
    os.makedirs(pasta, exist_ok=True); os.makedirs(saida, exist_ok=True)
    # a lista final fica junto da saída: se o treino cair e recomeçar, as cartas mantêm a mesma ordem
    final_f = os.path.join(saida, "lista_final.json")
    fixa = os.path.exists(final_f)
    if fixa:
        rows = json.load(open(final_f))
        log("usando a lista salva:", len(rows))
    else:
        rows = lista_artes()
        if limite:
            random.Random(1).shuffle(rows)
            rows = rows[:limite]
    falta = [r for r in rows if not os.path.exists(os.path.join(pasta, r["id"] + ".jpg"))]
    log("imagens já baixadas:", len(rows) - len(falta), "faltam:", len(falta))

    def um(r):
        try:
            img = Image.open(io.BytesIO(baixar(r["url"]))).convert("RGB")
            recorte_com_folga(img).save(os.path.join(pasta, r["id"] + ".jpg"), quality=92)
            return True
        except Exception as e:
            return False

    t0, ok, n = time.time(), 0, 0
    with ThreadPoolExecutor(paralelo) as ex:
        for res in ex.map(um, falta):
            n += 1; ok += res
            if n % 2000 == 0:
                log(f"baixadas {n}/{len(falta)} ({n / (time.time() - t0):.1f}/s)")
    if not fixa:
        rows = [r for r in rows if os.path.exists(os.path.join(pasta, r["id"] + ".jpg"))]
        json.dump(rows, open(final_f, "w"))
    log("imagens prontas:", len(rows))
    return rows


# ---------------------------------------------------------------- 3: modelo e treino
def montar(args):
    import torch, torch.nn as nn, torch.nn.functional as F, timm
    import kornia.augmentation as K

    class Rede(nn.Module):
        def __init__(self, backbone, dim, pretrained=True):
            super().__init__()
            self.b = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
            with torch.no_grad():
                n = self.b.eval()(torch.zeros(1, 3, ENTRADA, ENTRADA)).shape[1]
            self.p = nn.Linear(n, dim)

        def forward(self, x):  # x já normalizado, NCHW
            return F.normalize(self.p(self.b(x)), dim=1)

    class ArcFace(nn.Module):
        def __init__(self, dim, n, s=30.0, m=0.3):
            super().__init__()
            self.W = nn.Parameter(torch.randn(n, dim) * 0.01)
            self.s, self.m = s, m

        def forward(self, e, y, m=None):
            m = self.m if m is None else m
            cos = F.linear(e, F.normalize(self.W, dim=1)).float().clamp(-1 + 1e-6, 1 - 1e-6)
            alvo = torch.cos(torch.acos(cos.gather(1, y[:, None])) + m)
            cos = cos.scatter(1, y[:, None], alvo)
            return F.cross_entropy(cos * self.s, y)

    class Estragar(nn.Module):
        """Imita a foto da câmera depois do recorte do app. forte=True é o caso difícil."""
        def __init__(self, forte):
            super().__init__()
            k = 1.0 if forte else 0.5
            self.geo = nn.Sequential(
                K.RandomPerspective(0.15 * k + 0.03, p=0.9),
                K.RandomAffine(degrees=4 * k, translate=(0.05 * k, 0.05 * k), scale=(1 - 0.08 * k, 1 + 0.1 * k), padding_mode="reflection", p=0.9),
            )
            self.cor = nn.Sequential(
                K.ColorJitter(0.45 * k, 0.4 * k, 0.4 * k, 0.04 * k, p=0.9),
                K.RandomGaussianBlur((7, 7), (0.1, 0.4 + 1.8 * k), p=0.6),
                K.RandomMotionBlur(5, 35.0, 0.5, p=0.3 * k),
            )
            self.k = k
            self.jpeg = K.RandomJPEG(jpeg_quality=(35.0, 90.0), p=0.5)

        def reflexo(self, x):
            B, _, H, W = x.shape
            dev = x.device
            yy, xx = torch.meshgrid(torch.linspace(0, 1, H, device=dev), torch.linspace(0, 1, W, device=dev), indexing="ij")
            cx, cy = torch.rand(B, 1, 1, device=dev), torch.rand(B, 1, 1, device=dev)
            ang = torch.rand(B, 1, 1, device=dev) * math.pi
            sa = 0.05 + torch.rand(B, 1, 1, device=dev) * 0.4
            sb = sa * (0.15 + torch.rand(B, 1, 1, device=dev) * 0.85)  # reflexo comprido ou redondo
            dx, dy = xx - cx, yy - cy
            u = dx * torch.cos(ang) + dy * torch.sin(ang)
            v = -dx * torch.sin(ang) + dy * torch.cos(ang)
            g = torch.exp(-(u ** 2 / (2 * sa ** 2) + v ** 2 / (2 * sb ** 2)))
            a = torch.rand(B, 1, 1, device=dev) * 0.85 * self.k * (torch.rand(B, 1, 1, device=dev) < 0.5)
            g = (g * a)[:, None]
            return x * (1 - g) + g

        def forward(self, x):  # x em 0..1, GUARDA x GUARDA
            x = self.geo(x)
            c = round(GUARDA / (1 + 2 * FOLGA))
            o = (GUARDA - c) // 2
            x = x[:, :, o:o + c, o:o + c]
            x = F.interpolate(x, size=(ENTRADA, ENTRADA), mode="bilinear", align_corners=False, antialias=True)
            x = self.reflexo(x)
            x = self.cor(x).clamp(0, 1)
            # capa plástica: imagem um pouco lavada
            capa = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.3 * self.k) * torch.rand(x.shape[0], 1, 1, 1, device=x.device) * 0.18
            x = x * (1 - capa) + capa
            # pouca luz: ruído
            ruido = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.4) * torch.rand(x.shape[0], 1, 1, 1, device=x.device) * 0.05 * self.k
            x = (x + torch.randn_like(x) * ruido).clamp(0, 1)
            return self.jpeg(x).clamp(0, 1)

    return Rede, ArcFace, Estragar


def treinar(args, rows):
    import torch, torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    Rede, ArcFace, Estragar = montar(args)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("aparelho:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
    norm = lambda x: (x - MEAN) / STD

    class DS(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i):
            return torch.from_numpy(abrir(args, rows[i])).permute(2, 0, 1), i

    dl = DataLoader(DS(), batch_size=args.lote, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    rede = Rede(args.backbone, args.dim, pretrained=not args.sem_pesos).to(dev).to(memory_format=torch.channels_last)
    arc = ArcFace(args.dim, len(rows)).to(dev)
    leve, forte = Estragar(False).to(dev), Estragar(True).to(dev)
    opt = torch.optim.AdamW([{"params": rede.parameters(), "lr": args.lr}, {"params": arc.parameters(), "lr": args.lr * 10}], weight_decay=1e-4)
    passos = args.epocas * len(dl)
    aquec = max(1, min(500, passos // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / aquec) * 0.5 * (1 + math.cos(math.pi * min(1, s / passos))))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    os.makedirs(args.saida, exist_ok=True)
    ck = os.path.join(args.saida, "checkpoint.pt")
    ep0 = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        rede.load_state_dict(st["rede"]); arc.load_state_dict(st["arc"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); ep0 = st["ep"] + 1
        log("continuando da época", ep0)
    for ep in range(ep0, args.epocas):
        rede.train(); t0 = time.time(); tot = 0.0
        m = args.margem * min(1, (ep + 1) / 3)  # margem cresce nas primeiras épocas
        for i, (x, y) in enumerate(dl):
            x = x.to(dev, non_blocking=True).float() / 255; y = y.to(dev)
            with torch.no_grad():
                h = x.shape[0] // 2
                x = torch.cat([leve(x[:h]), forte(x[h:])])
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                e = rede(norm(x).contiguous(memory_format=torch.channels_last))
            loss = arc(e.float(), y, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            if args.passos_max and i + 1 >= args.passos_max:
                break
        log(f"época {ep + 1}/{args.epocas} perda {tot / (i + 1):.3f} tempo {time.time() - t0:.0f}s")
        torch.save({"rede": rede.state_dict(), "arc": arc.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "ep": ep}, ck)
        if (ep + 1) % args.validar == 0 or ep + 1 == args.epocas:
            r = avaliar_torch(rede, rows, args, norm, leve, forte, dev, n_q=1000, n_idx=8000)
            log("validação rápida:", json.dumps(r))
    return rede


def abrir(args, r):
    try:
        return np.asarray(Image.open(os.path.join(args.dados, r["id"] + ".jpg")).convert("RGB")).copy()
    except Exception:
        return np.full((GUARDA, GUARDA, 3), 128, np.uint8)  # imagem que falhou no download


def carregar_lote(rows, idx, args):
    import torch
    return torch.stack([torch.from_numpy(abrir(args, rows[i])).permute(2, 0, 1) for i in idx])


def limpo(x):
    """Recorte do índice: só a arte, sem estragar."""
    import torch.nn.functional as F
    c = round(GUARDA / (1 + 2 * FOLGA)); o = (GUARDA - c) // 2
    return F.interpolate(x[:, :, o:o + c, o:o + c], size=(ENTRADA, ENTRADA), mode="bilinear", align_corners=False, antialias=True)


def avaliar_torch(rede, rows, args, norm, leve, forte, dev, n_q, n_idx):
    """Validação rápida durante o treino: índice parcial, consultas estragadas."""
    import torch
    rede.eval(); rnd = random.Random(7)
    idx = rnd.sample(range(len(rows)), min(n_idx, len(rows))); q = idx[:min(n_q, len(idx))]
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        E = torch.cat([rede(norm(limpo(carregar_lote(rows, idx[i:i + 256], args).to(dev).float() / 255))) for i in range(0, len(idx), 256)]).float()
        out = {}
        for nome, est in (("leve", leve), ("forte", forte)):
            ok = 0
            for i in range(0, len(q), 256):
                x = carregar_lote(rows, q[i:i + 256], args).to(dev).float() / 255
                e = rede(norm(est(x))).float()
                top = (e @ E.T).argmax(1).cpu().tolist()
                ok += sum(rows[idx[t]]["name"] == rows[q[i + j]]["name"] for j, t in enumerate(top))
            out[nome] = round(ok / len(q), 4)
    rede.train()
    return out


# ---------------------------------------------------------------- 4: exportar e índice
def exportar(rede, args):
    import torch, torch.nn as nn

    class ParaApp(nn.Module):
        """Entrada como o app tem: [N, 224, 224, 3], valores 0 a 255. Saída: vetor normalizado."""
        def __init__(self, r):
            super().__init__(); self.r = r
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

        def forward(self, img):
            x = img.permute(0, 3, 1, 2)
            return self.r((x - self.mean) / self.std)

    m = ParaApp(rede.float().cpu().eval()).eval()
    f32 = os.path.join(args.saida, "modelo.onnx")
    torch.onnx.export(m, torch.zeros(1, ENTRADA, ENTRADA, 3), f32, input_names=["img"], output_names=["vetor"],
                      dynamic_axes={"img": {0: "n"}, "vetor": {0: "n"}}, opset_version=17, dynamo=False)
    log("modelo exportado:", round(os.path.getsize(f32) / 1e6, 1), "MB")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        q8 = os.path.join(args.saida, "modelo_q8.onnx")
        quantize_dynamic(f32, q8, weight_type=QuantType.QUInt8)
        log("modelo q8:", round(os.path.getsize(q8) / 1e6, 1), "MB")
    except Exception as e:
        log("q8 falhou:", e)


def gerar_indice(rows, args, arquivo):
    import onnxruntime as ort
    import torch
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    s = ort.InferenceSession(arquivo, providers=prov)
    E = np.zeros((len(rows), args.dim), np.float32)
    for i in range(0, len(rows), 256):
        x = limpo(carregar_lote(rows, range(i, min(i + 256, len(rows))), args).float())
        E[i:i + x.shape[0]] = s.run(None, {"img": x.permute(0, 2, 3, 1).contiguous().numpy()})[0]
    return E, s


def salvar_indice(E, rows, args, pasta, onnx_nome):
    os.makedirs(pasta, exist_ok=True)
    scale = 127 / float(np.abs(E).max())
    Q = np.clip(np.round(E * scale), -127, 127).astype(np.int8)
    nomes = sorted({r["name"] for r in rows})
    nid = {n: i for i, n in enumerate(nomes)}
    ids = np.array([nid[r["name"]] for r in rows], np.uint16)
    Q.tofile(os.path.join(pasta, "vetores.bin")); ids.tofile(os.path.join(pasta, "ids.bin"))
    meta = {"modelo": "proprio", "onnx": onnx_nome, "entrada": ENTRADA, "backbone": args.backbone, "arte": ART, "vetor": "proprio",
            "dim": int(E.shape[1]), "escala": scale, "linhas": len(rows), "nomes": nomes, "gerado": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(os.path.join(pasta, "meta.json"), "w"), ensure_ascii=False)
    return Q, ids, nomes, scale


# ---------------------------------------------------------------- 5: avaliação final (igual ao avaliacao.json do app)
def avaliacao_final(sess, Q, ids, scale, rows, args):
    import torch
    _, _, Estragar = montar(args)
    leve, forte = Estragar(False), Estragar(True)
    rnd = random.Random(11); res = []
    amostra = rnd.sample(range(len(rows)), min(args.avaliar, len(rows)))
    Qf = Q.astype(np.float32)
    for k in range(0, len(amostra), 64):
        lote = amostra[k:k + 64]
        x = carregar_lote(rows, lote, args).float() / 255
        h = len(lote) // 2
        with torch.no_grad():
            x = torch.cat([leve(x[:h]), forte(x[h:])]) * 255
        t = time.time()
        e = sess.run(None, {"img": x.permute(0, 2, 3, 1).contiguous().numpy()})[0]
        ms = (time.time() - t) * 1000 / len(lote)
        S = e @ Qf.T / scale
        for j, i in enumerate(lote):
            best = {}
            for r in np.argsort(-S[j])[:50]:
                n = int(ids[r]); best[n] = max(best.get(n, -9), float(S[j, r]))
            top = sorted(best.items(), key=lambda t: -t[1])
            s1 = top[0][1]; s2 = top[1][1] if len(top) > 1 else -1
            nome = rows[i]["name"]
            res.append({"forte": j >= h, "ok": bool(top[0][0] == int(ids[i])), "s1": round(s1, 3), "m": round(s1 - s2, 3), "ms": round(ms, 1)})
    pct = lambda a, p: sorted(a)[int(p * (len(a) - 1))] if a else None
    ok = [x for x in res if x["ok"]]; err = [x for x in res if not x["ok"]]
    resumo = {"linhas": len(rows), "testes": len(res), "acertos": len(ok),
              "acerto_leve": f"{sum(x['ok'] for x in res if not x['forte'])}/{sum(not x['forte'] for x in res)}",
              "acerto_forte": f"{sum(x['ok'] for x in res if x['forte'])}/{sum(x['forte'] for x in res)}",
              "ms_medio_por_imagem_no_servidor": round(sum(x["ms"] for x in res) / max(1, len(res)), 1),
              "margem_certo": [pct([x["m"] for x in ok], p) for p in (.1, .5, .9)],
              "margem_errado": [pct([x["m"] for x in err], p) for p in (.1, .5, .9)],
              "limiares": [{"margem": m, "aceitos": sum(x["m"] >= m for x in res), "errados_aceitos": sum(x["m"] >= m and not x["ok"] for x in res)} for m in (.02, .04, .06, .08, .1, .15)]}
    return resumo, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="saida")
    ap.add_argument("--dados", default="artes")
    ap.add_argument("--limite", type=int, default=0, help="só N artes (teste)")
    ap.add_argument("--paralelo", type=int, default=8, help="downloads ao mesmo tempo")
    ap.add_argument("--backbone", default="mobilenetv3_large_100")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--epocas", type=int, default=25)
    ap.add_argument("--lote", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margem", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--validar", type=int, default=5, help="validação rápida a cada N épocas")
    ap.add_argument("--avaliar", type=int, default=2000)
    ap.add_argument("--passos_max", type=int, default=0, help="só para testar o script")
    ap.add_argument("--sem_pesos", action="store_true", help="não baixa pesos pré-treinados (só teste)")
    ap.add_argument("--rows_json", default="", help="usar esta lista em vez do Scryfall (teste)")
    args = ap.parse_args()

    if args.rows_json:
        rows = json.load(open(args.rows_json))
    else:
        rows = preparar_dados(args.dados, args.limite, args.paralelo, args.saida)
    rede = treinar(args, rows)
    exportar(rede, args)
    final = {}
    for arq in ("modelo.onnx", "modelo_q8.onnx"):
        f = os.path.join(args.saida, arq)
        if not os.path.exists(f):
            continue
        E, sess = gerar_indice(rows, args, f)
        pasta = os.path.join(args.saida, "arte_" + arq.replace(".onnx", ""))
        Q, ids, nomes, scale = salvar_indice(E, rows, args, pasta, arq)
        shutil.copy(f, os.path.join(pasta, arq))
        resumo, res = avaliacao_final(sess, Q, ids, scale, rows, args)
        json.dump({"resumo": resumo, "res": res}, open(os.path.join(pasta, "avaliacao.json"), "w"))
        log(arq, json.dumps(resumo, ensure_ascii=False))
        final[arq] = resumo
    json.dump(final, open(os.path.join(args.saida, "resumo.json"), "w"), ensure_ascii=False, indent=1)
    zip_f = os.path.join(os.path.dirname(os.path.abspath(args.saida)), "saida_leitor_mtg.zip")
    with zipfile.ZipFile(zip_f, "w", zipfile.ZIP_DEFLATED) as z:
        for raiz, _, arqs in os.walk(args.saida):
            for a in arqs:
                if os.path.abspath(raiz) == os.path.abspath(args.saida) and (a in ("checkpoint.pt", "lista_final.json") or a.endswith(".onnx")):
                    continue  # o modelo já vai dentro da pasta arte_*
                z.write(os.path.join(raiz, a), os.path.relpath(os.path.join(raiz, a), args.saida))
    log("pronto:", zip_f)


if __name__ == "__main__":
    main()
