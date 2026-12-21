"""
Lleva las teselas, la referencia y lo que encontró SAM 3 al visor (web/datos/), en lon/lat.

    python -m estudio.exportar_web
"""
import json
import shutil

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely import transform as transformar_coords

from estudio.preparar import CONFIG, DATOS, RAIZ, marco

A84 = Transformer.from_crs(9377, 4326, always_xy=True)


def a84(geom):
    return transformar_coords(geom, lambda xy: np.column_stack(A84.transform(xy[:, 0], xy[:, 1])))


def redondear(g, n=7):
    if isinstance(g, dict):
        return {k: (redondear(v, n) if k == "coordinates" else v) for k, v in g.items()}
    if isinstance(g, (list, tuple)):
        return [redondear(x, n) for x in g]
    return round(g, n)


def main():
    web = RAIZ / "web" / "datos"
    web.mkdir(parents=True, exist_ok=True)
    met = json.loads((RAIZ / "resultados" / "metricas.json").read_text(encoding="utf-8"))
    indice = []
    for t in CONFIG["teselas"]:
        w, s, e, n = marco(t)
        with rasterio.open(DATOS / "teselas" / f"{t['id']}.tif") as src:
            Image.fromarray(np.moveaxis(src.read(), 0, -1)).save(web / f"{t['id']}.jpg", quality=80, optimize=True)
        esquinas = [list(A84.transform(x, y)) for x, y in ((w, n), (e, n), (e, s), (w, s))]
        capas = {"referencia": [], "sam3": []}
        for f in json.loads((DATOS / "referencia" / f"{t['id']}.geojson").read_text(encoding="utf-8"))["features"]:
            capas["referencia"].append({"type": "Feature", "properties": f["properties"], "geometry": redondear(mapping(a84(shape(f["geometry"]))))})
        for f in json.loads((RAIZ / "resultados" / f"{t['id']}.geojson").read_text(encoding="utf-8"))["features"]:
            capas["sam3"].append({"type": "Feature", "properties": f["properties"], "geometry": redondear(mapping(a84(shape(f["geometry"]))))})
        for k, v in capas.items():
            (web / f"{t['id']}_{k}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": v}, separators=(",", ":")), encoding="utf-8")
        cuenta = {}
        for f in capas["sam3"]:
            p = f["properties"]
            cuenta.setdefault(p["modo"], {}).setdefault(p["clase"], 0)
            cuenta[p["modo"]][p["clase"]] += 1
        ref = {}
        for f in capas["referencia"]:
            ref[f["properties"]["clase"]] = ref.get(f["properties"]["clase"], 0) + 1
        indice.append({"id": t["id"], "que_hay": t["que_hay"], "esquinas": esquinas, "sam3": cuenta, "referencia": ref,
                       "metricas": met["por_tesela"][t["id"]]})
    lora = RAIZ / "resultados" / "lora.json"
    meta_lora = json.loads(lora.read_text(encoding="utf-8")) if lora.exists() else None
    meta = {"lora": meta_lora and {"promedio": meta_lora["promedio"], "casas": meta_lora["por_tesela"]["casas-en-hilera"], "minutos": meta_lora["entrenamiento"]["minutos"]},
            "teselas": indice, "resumen": met["resumen"], "segundos_por_pasada": met["segundos_por_pasada"],
            "dispositivo": met["dispositivo"], "clases": {k: {"prompt": v["prompt"], "otros_prompts": v.get("otros_prompts", []), "medir": v.get("medir", True)} for k, v in CONFIG["clases"].items()}}
    (web / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("listo:", len(indice), "teselas")


if __name__ == "__main__":
    main()
