"""
Ajuste con LoRA de SAM 3 para edificaciones en la ortofoto de Cali, y la prueba de si valió la pena.

    ORTO_LOCAL=<mosaico.tif> python -m estudio.lora entrenar     # adaptador en modelos/sam3-cali-edificaciones/
    ORTO_LOCAL=<mosaico.tif> python -m estudio.lora evaluar      # resultados/lora.json

Qué se ajusta y por qué así: la GPU de la prueba tiene 8 GB, que no alcanzan para el recorrido completo de SAM 3
(pérdida DETR con emparejamiento húngaro, como en geoai-latam/SAM3_LoRA, pensado para 16 GB y Linux). Aquí se
ajusta la cabeza de segmentación semántica que SAM 3 ya trae (un mapa de «dónde está lo que pediste» a 288 px)
con LoRA de rango 16 en las últimas 8 capas del codificador de imagen y en el codificador DETR, más la propia
cabeza. La pérdida es BCE + Dice contra las huellas de Overture.

La medida es la misma del estudio (IoU de píxel contra Overture) en las seis teselas de evaluación, que no se
usan para entrenar: las ventanas de entrenamiento están a más de 100 m de cada una.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import box

from estudio.preparar import CONFIG, DATOS, RAIZ, _overture, marco, A_9377

LADO, RES, PX = 200.0, 0.2, 1000
SALIDA = RAIZ / "modelos" / "sam3-cali-edificaciones"
PROMPT = CONFIG["clases"]["edificacion"]["prompt"]
SEMILLA = 7
OBJETIVO_LORA = (r".*vision_encoder\.backbone\.layers\.(2[4-9]|3[01])\..*\.(q_proj|k_proj|v_proj|o_proj)"
                 r"|.*detr_encoder\..*\.(q_proj|k_proj|v_proj|o_proj)")


def _ventanas_entrenamiento(src) -> list[tuple[float, float]]:
    """Esquinas noroeste de ventanas de 200 m cada 50 m dentro del mosaico, lejos de las teselas de evaluación."""
    b = src.bounds
    veto = [box(*marco(t)).buffer(100) for t in CONFIG["teselas"]]
    salida = []
    y = b.top
    while y - LADO >= b.bottom - 1e-6:
        x = b.left
        while x + LADO <= b.right + 1e-6:
            if not any(box(x, y - LADO, x + LADO, y).intersects(v) for v in veto):
                salida.append((x, y))
            x += 50
        y -= 50
    return salida


def _leer(src, w, n) -> np.ndarray:
    a = src.read((1, 2, 3), window=from_bounds(w, n - LADO, w + LADO, n, src.transform), out_shape=(3, PX, PX), resampling=Resampling.average)
    return np.moveaxis(a, 0, -1)


def _huellas(bounds) -> list:
    from pyproj import Transformer
    a84 = Transformer.from_crs(9377, 4326, always_xy=True)
    xs, ys = a84.transform([bounds.left, bounds.right], [bounds.bottom, bounds.top])
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'")
    from shapely import transform as tr_coords
    gs = _overture(con, "buildings", "building", (xs[0], ys[0], xs[1], ys[1]))
    return [tr_coords(g, lambda xy: np.column_stack(A_9377.transform(xy[:, 0], xy[:, 1]))) for g in gs]


def _mascara(huellas, w, n) -> np.ndarray:
    caja = box(w, n - LADO, w + LADO, n)
    gs = [g for g in huellas if g.intersects(caja)]
    if not gs:
        return np.zeros((PX, PX), bool)
    return rasterize([(g, 1) for g in gs], out_shape=(PX, PX), transform=from_origin(w, n, RES, RES), dtype="uint8").astype(bool)


def _modelo(con_lora: bool, cargar: Path | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Sam3Model, Sam3Processor
    m = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).cuda()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    if cargar is not None:
        m = PeftModel.from_pretrained(m, str(cargar)).cuda()
    elif con_lora:
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=OBJETIVO_LORA, modules_to_save=["semantic_projection"])
        m = get_peft_model(m, cfg)
    return m, proc


def _entrada(proc, img):
    e = proc(images=Image.fromarray(img), text=PROMPT, return_tensors="pt").to("cuda")
    return {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in e.items()}


def _perdida(logits, objetivo):
    obj = F.interpolate(objetivo[None, None].float(), size=logits.shape[-2:], mode="area")[0, 0]
    p = torch.sigmoid(logits.float())
    bce = F.binary_cross_entropy_with_logits(logits.float(), obj)
    dice = 1 - (2 * (p * obj).sum() + 1) / (p.sum() + obj.sum() + 1)
    return bce + dice


def entrenar(epocas: int = 6, lr: float = 2e-4):
    random.seed(SEMILLA); torch.manual_seed(SEMILLA)
    local = os.environ["ORTO_LOCAL"]
    with rasterio.open(local) as src:
        ventanas = _ventanas_entrenamiento(src)
        huellas = _huellas(src.bounds)
        datos = [(_leer(src, w, n), _mascara(huellas, w, n)) for w, n in ventanas]
    datos = [d for d in datos if d[1].mean() > 0.02]   # fuera ventanas casi sin edificios (cerro, potreros)
    print(f"{len(datos)} ventanas de entrenamiento, {len(huellas)} huellas de Overture en el mosaico", flush=True)
    m, proc = _modelo(True)
    m.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    pasos = epocas * len(datos)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=pasos, pct_start=0.1)
    m.train()
    t0, k = time.time(), 0
    for ep in range(epocas):
        random.shuffle(datos)
        acum = []
        for img, msk in datos:
            r = random.randrange(4)
            img, msk = np.rot90(img, r).copy(), np.rot90(msk, r).copy()
            if random.random() < 0.5:
                img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
            sal = m(**_entrada(proc, img))
            loss = _perdida(sal.semantic_seg[0, 0], torch.from_numpy(msk).cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            acum.append(loss.item()); k += 1
        print(f"época {ep + 1}/{epocas}: pérdida {np.mean(acum):.3f} ({(time.time() - t0) / 60:.1f} min, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(SALIDA))
    (SALIDA / "entrenamiento.json").write_text(json.dumps({"ventanas": len(datos), "epocas": epocas, "lr": lr, "minutos": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0), "memoria_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "objetivo_lora": OBJETIVO_LORA}, indent=1), encoding="utf-8")


@torch.inference_mode()
def _iou_semantico(m, proc, img, ref):
    logit = m(**_entrada(proc, img)).semantic_seg[0, 0].float()
    pred = (F.interpolate(logit[None, None], size=ref.shape, mode="bilinear")[0, 0].sigmoid() > 0.5).cpu().numpy()
    inter, union = (pred & ref).sum(), (pred | ref).sum()
    return float(inter / union) if union else float("nan"), pred


def evaluar():
    base, proc = _modelo(False)
    base.eval()
    filas = {}
    refs = {}
    for t in CONFIG["teselas"]:
        with rasterio.open(DATOS / "teselas" / f"{t['id']}.tif") as src:
            img = np.moveaxis(src.read(), 0, -1)
        ref = np.load(DATOS / "referencia" / f"{t['id']}_mascaras.npz")["edificacion"]
        refs[t["id"]] = (img, ref)
        filas[t["id"]] = {"sin_ajuste": _iou_semantico(base, proc, img, ref)[0]}
    del base; torch.cuda.empty_cache()
    m, proc = _modelo(False, cargar=SALIDA)
    m.eval()
    previas = {}
    for tid, (img, ref) in refs.items():
        filas[tid]["lora"], pred = _iou_semantico(m, proc, img, ref)
        previas[tid] = pred
    est = json.loads((RAIZ / "resultados" / "metricas.json").read_text(encoding="utf-8"))
    for tid in filas:
        filas[tid]["instancias_building"] = est["por_tesela"][tid]["edificacion"]["texto"]["iou"]
    prom = {k: float(np.mean([f[k] for f in filas.values()])) for k in ("sin_ajuste", "lora", "instancias_building")}
    out = {"medida": "IoU de píxel contra las huellas de Overture, edificaciones, seis teselas de evaluación",
           "promedio": prom, "por_tesela": filas, "criterio": "el LoRA sirve si supera al mejor SAM 3 sin ajuste en el promedio y no empeora ninguna tesela en más de 0,05",
           "entrenamiento": json.loads((SALIDA / "entrenamiento.json").read_text(encoding="utf-8"))}
    mejor_sin = max(prom["sin_ajuste"], prom["instancias_building"])
    peor = min(f["lora"] - max(f["sin_ajuste"], f["instancias_building"]) for f in filas.values())
    out["veredicto"] = {"supera_promedio": prom["lora"] > mejor_sin, "peor_tesela": peor, "cumple": bool(prom["lora"] > mejor_sin and peor > -0.05)}
    (RAIZ / "resultados" / "lora.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(RAIZ / "resultados" / "lora_mascaras.npz", **previas)
    print(json.dumps({"promedio": prom, "veredicto": out["veredicto"]}, indent=1))


if __name__ == "__main__":
    {"entrenar": entrenar, "evaluar": evaluar}[sys.argv[1]](*[float(x) if "." in x else int(x) for x in sys.argv[2:]])
