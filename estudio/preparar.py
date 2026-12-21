"""
Prepara el estudio: baja cada tesela de la ortofoto del IGAC y arma su referencia desde Overture Maps.

    python -m estudio.preparar            # escribe datos/teselas/<id>.tif y datos/referencia/<id>.geojson + máscaras

Las teselas se piden al servicio de imágenes del IGAC por bloques de 50 m. El servicio es lento con zonas que nadie
ha pedido antes; si ya tienes un mosaico de la misma ortofoto, ORTO_LOCAL=<ruta.tif> lo recorta de ahí.

La referencia es la mejor que hay abierta, no la verdad: las huellas de Overture vienen de OSM, de Microsoft y
de Google, trazadas sobre otras imágenes y en otras fechas. El estudio compara modelos contra la misma
referencia, así que sus errores afectan a todos por igual; el README lo dice.
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import rasterio
import requests
import yaml
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely import wkb
from shapely.geometry import box, mapping
from shapely.ops import transform as transformar

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((RAIZ / "estudio" / "teselas.yaml").read_text(encoding="utf-8"))
DATOS = RAIZ / "datos"
A_9377 = Transformer.from_crs(4326, 9377, always_xy=True)


def marco(t: dict) -> tuple[float, float, float, float]:
    w, n = t["esquina"]
    return (w, n - CONFIG["lado_m"], w + CONFIG["lado_m"], n)


def _pedir(w, s, e, n, px, intentos=7):
    """El servicio del IGAC se satura: responde 503 o un cuadro negro con código 200. Se reintenta con espera creciente."""
    from PIL import Image
    for i in range(intentos):
        try:
            r = requests.get(CONFIG["servicio"] + "/exportImage", timeout=(10, 60), params={
                "bbox": f"{w},{s},{e},{n}", "bboxSR": 9377, "imageSR": 9377, "size": f"{px},{px}",
                "format": "png", "bandIds": "0,1,2", "f": "image"})
            r.raise_for_status()
            a = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))
            if a.max() == 0:
                raise OSError("cuadro vacío")
            return a
        except (requests.RequestException, OSError) as err:
            print(f"  reintento {i + 1}: {str(err)[:80]}", flush=True)
            if i == intentos - 1:
                raise
            time.sleep(min(5 * 2 ** i, 60))
    raise RuntimeError("inalcanzable")


def bajar_tesela(t: dict) -> Path:
    w, s, e, n = marco(t)
    px = int(round(CONFIG["lado_m"] / CONFIG["resolucion_m"]))
    destino = DATOS / "teselas" / f"{t['id']}.tif"
    if destino.exists():
        return destino
    local = os.environ.get("ORTO_LOCAL")
    if local:  # un mosaico de la misma ortofoto ya bajado (EPSG:9377): se recorta y se lleva a la resolución del estudio
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        with rasterio.open(local) as src:
            rgb = np.moveaxis(src.read((1, 2, 3), window=from_bounds(w, s, e, n, src.transform), out_shape=(3, px, px),
                                       resampling=Resampling.average, boundless=False), 0, -1)
        return _escribir(destino, rgb, w, n, px)
    # en bloques de 250 px (50 m): el servicio se satura con pedidos grandes
    k = 4
    m, paso = px // k, (e - w) / k
    rgb = np.zeros((px, px, 3), np.uint8)
    for fila in range(k):
        for col in range(k):
            x0, y1 = w + col * paso, n - fila * paso
            rgb[fila * m:(fila + 1) * m, col * m:(col + 1) * m] = _pedir(x0, y1 - paso, x0 + paso, y1, m)
    print(f"{t['id']}: tesela bajada", flush=True)
    return _escribir(destino, rgb, w, n, px)


def _escribir(destino, rgb, w, n, px):
    destino.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destino, "w", driver="GTiff", width=px, height=px, count=3, dtype="uint8", crs="EPSG:9377",
                       transform=from_origin(w, n, CONFIG["resolucion_m"], CONFIG["resolucion_m"]), compress="deflate") as d:
        d.write(np.moveaxis(rgb, -1, 0))
    return destino


def _overture(con, tema: str, tipo: str, bbox84, clases=None):
    w, s, e, n = bbox84
    filtro = f" AND class IN ({', '.join(repr(c) for c in clases)})" if clases else ""
    q = f"""SELECT ST_AsWKB(geometry) FROM read_parquet('s3://overturemaps-us-west-2/release/{CONFIG["overture"]}/theme={tema}/type={tipo}/*', hive_partitioning=1)
            WHERE bbox.xmin < {e} AND bbox.xmax > {w} AND bbox.ymin < {n} AND bbox.ymax > {s}{filtro}"""
    return [wkb.loads(bytes(g[0])) for g in con.execute(q).fetchall()]


def referencia(t: dict, con) -> dict:
    w, s, e, n = marco(t)
    a84 = Transformer.from_crs(9377, 4326, always_xy=True)
    xs, ys = a84.transform([w, e, w, e], [s, s, n, n])
    bbox84 = (min(xs), min(ys), max(xs), max(ys))
    caja = box(w, s, e, n)
    salida = {}
    for clase, c in CONFIG["clases"].items():
        if c["referencia"] == "overture-buildings":
            geoms = _overture(con, "buildings", "building", bbox84)
        elif c["referencia"] == "overture-land_use":
            geoms = _overture(con, "base", "land_use", bbox84, c["clases_overture"])
        else:
            geoms = _overture(con, "base", "water", bbox84, c["clases_overture"])
        geoms = [transformar(A_9377.transform, g).intersection(caja) for g in geoms]
        salida[clase] = [g for g in geoms if not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon")]
    return salida


def mascara(geoms, t: dict) -> np.ndarray:
    w, s, e, n = marco(t)
    px = int(round(CONFIG["lado_m"] / CONFIG["resolucion_m"]))
    if not geoms:
        return np.zeros((px, px), bool)
    return rasterize([(g, 1) for g in geoms], out_shape=(px, px), transform=from_origin(w, n, CONFIG["resolucion_m"], CONFIG["resolucion_m"]),
                     dtype="uint8").astype(bool)


def main():
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'")
    resumen = {}
    for t in CONFIG["teselas"]:
        bajar_tesela(t)
        ref = referencia(t, con)
        d = DATOS / "referencia"
        d.mkdir(parents=True, exist_ok=True)
        fc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:9377"}},
              "features": [{"type": "Feature", "geometry": mapping(g), "properties": {"clase": c}} for c, gs in ref.items() for g in gs]}
        (d / f"{t['id']}.geojson").write_text(json.dumps(fc), encoding="utf-8")
        np.savez_compressed(d / f"{t['id']}_mascaras.npz", **{c: mascara(gs, t) for c, gs in ref.items()})
        resumen[t["id"]] = {c: len(gs) for c, gs in ref.items()}
        print(t["id"], resumen[t["id"]])
    (DATOS / "referencia" / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
