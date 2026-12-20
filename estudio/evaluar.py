"""
Corre SAM 3 sobre las teselas y lo mide contra la referencia de Overture.

    python -m estudio.evaluar                 # resultados/metricas.json + resultados/<tesela>.geojson

Dos modos por clase:
  - texto:  solo el prompt en inglés ("building").
  - ejemplo: el prompt más UNA caja de ejemplo (el objeto de referencia más grande de la tesela). Es lo que
    haría una persona que marca un techo con el ratón; ese objeto se saca de la evaluación para no premiar
    al modelo por encontrar lo que le mostraron.

Medidas: IoU y F1 de píxel contra la máscara de referencia, y exhaustividad y precisión por objeto (un objeto
de referencia está encontrado si alguna máscara lo cubre con IoU ≥ 0,5).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.features import rasterize, shapes
from shapely.geometry import box, shape, mapping
from transformers import Sam3Model, Sam3Processor

from estudio.preparar import CONFIG, DATOS, RAIZ

UMBRAL = 0.4          # confianza mínima de una instancia
MIN_PX = 40           # 1,6 m² a 20 cm: menos que eso es ruido


def _cargar():
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16 if disp == "cuda" else torch.float32).to(disp).eval()
    return modelo, Sam3Processor.from_pretrained("facebook/sam3"), disp


@torch.inference_mode()
def segmentar(modelo, proc, disp, img: Image.Image, prompt: str, caja=None) -> tuple[list[np.ndarray], list[float]]:
    kw = {"input_boxes": [[caja]], "input_boxes_labels": [[1]]} if caja is not None else {}
    ent = proc(images=img, text=prompt, return_tensors="pt", **kw).to(disp)
    ent = {k: (v.to(modelo.dtype) if torch.is_floating_point(v) else v) for k, v in ent.items()}
    sal = modelo(**ent)
    r = proc.post_process_instance_segmentation(sal, threshold=UMBRAL, mask_threshold=0.5, target_sizes=[img.size[::-1]])[0]
    m = [x.cpu().numpy().astype(bool) for x in r["masks"]]
    s = [float(x) for x in r["scores"]]
    keep = [i for i, x in enumerate(m) if x.sum() >= MIN_PX]
    return [m[i] for i in keep], [s[i] for i in keep]


def _sin_nan(x):
    """JSON no tiene NaN: una medida sin nada que medir va como null."""
    if isinstance(x, dict):
        return {k: _sin_nan(v) for k, v in x.items()}
    if isinstance(x, float) and x != x:
        return None
    return x


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def medir(pred: list[np.ndarray], ref_objs: list[np.ndarray], ref_union: np.ndarray, ignorar: np.ndarray | None):
    union = np.zeros_like(ref_union)
    for m in pred:
        union |= m
    valido = ~ignorar if ignorar is not None else np.ones_like(ref_union)
    p, r = union & valido, ref_union & valido
    tp, fp, fn = (p & r).sum(), (p & ~r).sum(), (~p & r).sum()
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) else float("nan")
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else float("nan")
    encontrados = sum(1 for o in ref_objs if any(_iou(o, m) >= 0.5 for m in pred))
    correctos = sum(1 for m in pred if any(_iou(o, m) >= 0.5 for o in ref_objs))
    return {"iou": iou, "f1": f1, "objetos_ref": len(ref_objs), "objetos_pred": len(pred),
            "exhaustividad_obj": encontrados / len(ref_objs) if ref_objs else None,
            "precision_obj": correctos / len(pred) if pred else None}


def a_poligonos(masks, scores, transform, clase, modo):
    feats = []
    for m, s in zip(masks, scores):
        for geom, v in shapes(m.astype("uint8"), mask=m, transform=transform):
            g = shape(geom).simplify(0.2)
            if g.area >= 1.0:
                feats.append({"type": "Feature", "geometry": mapping(g), "properties": {"clase": clase, "modo": modo, "confianza": round(s, 3)}})
    return feats


def c_medir(clase: str) -> bool:
    return CONFIG["clases"][clase].get("medir", True)


def main():
    modelo, proc, disp = _cargar()
    salida = RAIZ / "resultados"
    salida.mkdir(exist_ok=True)
    metricas, tiempos = {}, []
    for t in CONFIG["teselas"]:
        with rasterio.open(DATOS / "teselas" / f"{t['id']}.tif") as src:
            img = Image.fromarray(np.moveaxis(src.read(), 0, -1))
            tr = src.transform
        ref = json.loads((DATOS / "referencia" / f"{t['id']}.geojson").read_text(encoding="utf-8"))
        feats = []
        metricas[t["id"]] = {}
        for clase, c in CONFIG["clases"].items():
            geoms = [shape(f["geometry"]) for f in ref["features"] if f["properties"]["clase"] == clase]
            objs = [rasterize([(g, 1)], out_shape=img.size[::-1], transform=tr, dtype="uint8").astype(bool) for g in geoms]
            objs = [o for o in objs if o.sum() >= MIN_PX]
            union = np.any(objs, axis=0) if objs else np.zeros(img.size[::-1], bool)
            metricas[t["id"]][clase] = {}
            # texto: un modo por prompt (el primero es el principal)
            for j, prompt in enumerate([c["prompt"]] + c.get("otros_prompts", [])):
                modo = "texto" if j == 0 else f"texto:{prompt}"
                t0 = time.perf_counter()
                m, s = segmentar(modelo, proc, disp, img, prompt)
                tiempos.append(time.perf_counter() - t0)
                metricas[t["id"]][clase][modo] = medir(m, objs, union, None)
                feats += a_poligonos(m, s, tr, clase, modo)
            # texto + un ejemplo
            if objs:
                k = int(np.argmax([o.sum() for o in objs]))
                ys, xs = np.nonzero(objs[k])
                caja = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                m, s = segmentar(modelo, proc, disp, img, c["prompt"], caja)
                ign = objs[k]
                metricas[t["id"]][clase]["ejemplo"] = medir(m, objs[:k] + objs[k + 1:], union & ~ign, ign)
                feats += a_poligonos(m, s, tr, clase, "ejemplo")
            print(t["id"], clase, {k: round(v["iou"], 3) for k, v in metricas[t["id"]][clase].items() if v["iou"] == v["iou"]})
        (salida / f"{t['id']}.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:9377"}}, "features": feats}), encoding="utf-8")
    resumen = {}
    for clase in CONFIG["clases"]:
        modos = ["texto"] + [f"texto:{p}" for p in CONFIG["clases"][clase].get("otros_prompts", [])] + ["ejemplo"]
        for modo in modos:
            v = [metricas[t][clase][modo] for t in metricas if modo in metricas[t][clase] and metricas[t][clase][modo]["objetos_ref"]]
            if v and c_medir(clase):
                resumen.setdefault(clase, {})[modo] = {k: float(np.nanmean([x[k] for x in v if x[k] is not None])) for k in ("iou", "f1", "exhaustividad_obj", "precision_obj")} | {"teselas": len(v)}
    out = {"modelo": "facebook/sam3", "dispositivo": torch.cuda.get_device_name(0) if disp == "cuda" else "cpu",
           "segundos_por_pasada": round(float(np.median(tiempos)), 2), "umbral": UMBRAL, "resumen": resumen, "por_tesela": metricas}
    (salida / "metricas.json").write_text(json.dumps(_sin_nan(out), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
