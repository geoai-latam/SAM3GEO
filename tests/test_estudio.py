"""Pruebas sin red ni GPU: el marco de las teselas y las medidas."""
import numpy as np
import pytest

pytest.importorskip("rasterio")
from estudio.preparar import CONFIG, marco  # noqa: E402


def test_teselas_de_200_m_dentro_de_cali():
    for t in CONFIG["teselas"]:
        w, s, e, n = marco(t)
        assert e - w == 200 and n - s == 200
        assert 4599346 < w < 4615637 and 1922010 < s < 1946162   # extensión del servicio ortoCali


def test_medir():
    pytest.importorskip("torch")
    from estudio.evaluar import medir
    a = np.zeros((10, 10), bool); a[:5, :5] = True
    b = np.zeros((10, 10), bool); b[:5, :4] = True
    r = medir([b], [a], a, None)
    assert r["iou"] == pytest.approx(0.8) and r["exhaustividad_obj"] == 1.0 and r["precision_obj"] == 1.0
    assert medir([], [a], a, None)["exhaustividad_obj"] == 0
