"""Prueba rápida: ¿mejora 'building' en casas pegadas si se le da más resolución o se cambia el prompt?"""
import os, sys, json
import numpy as np, rasterio
from PIL import Image
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from shapely.geometry import shape
from estudio.evaluar import _cargar, segmentar, medir, MIN_PX
from estudio.preparar import CONFIG, DATOS, marco

modelo, proc, disp = _cargar()
local = os.environ["ORTO_LOCAL"]
for tid in sys.argv[1:]:
    t = next(x for x in CONFIG["teselas"] if x["id"] == tid)
    w, s, e, n = marco(t)
    ref = [shape(f["geometry"]) for f in json.load(open(DATOS / "referencia" / f"{tid}.geojson"))["features"] if f["properties"]["clase"] == "edificacion"]
    with rasterio.open(DATOS / "teselas" / f"{tid}.tif") as src:
        img20 = Image.fromarray(np.moveaxis(src.read(), 0, -1)); tr20 = src.transform
    def evalua(img, tr, prompt):
        objs = [rasterize([(g, 1)], out_shape=img.size[::-1], transform=tr, dtype="uint8").astype(bool) for g in ref]
        objs = [o for o in objs if o.sum() >= MIN_PX * (4 if tr.a < 0.15 else 1)]
        un = np.any(objs, axis=0)
        m, _ = segmentar(modelo, proc, disp, img, prompt)
        return medir(m, objs, un, None), len(m)
    for prompt in ["building", "house", "roof"]:
        r, k = evalua(img20, tr20, prompt)
        print(tid, "20cm", prompt, k, {a: round(b, 3) for a, b in r.items() if isinstance(b, float)})
    # cuatro cuartos a 10 cm
    with rasterio.open(local) as src:
        acum = []
        for i in range(2):
            for j in range(2):
                x0, y1 = w + j * 100, n - i * 100
                win = from_bounds(x0, y1 - 100, x0 + 100, y1, src.transform)
                a = src.read((1, 2, 3), window=win, out_shape=(3, 1000, 1000))
                tr = src.window_transform(win)
                tr = rasterio.Affine(0.1, 0, x0, 0, -0.1, y1)
                r, k = evalua(Image.fromarray(np.moveaxis(a, 0, -1)), tr, "building")
                acum.append((r, k))
        print(tid, "10cm x4 building", sum(k for _, k in acum), {key: round(float(np.mean([r[key] for r, _ in acum if r[key] is not None])), 3) for key in ("iou", "f1", "exhaustividad_obj", "precision_obj")})
