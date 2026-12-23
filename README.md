# SAM3GEO

**SAM 3 sobre imágenes aéreas y satelitales de América Latina, en español: un tutorial y un estudio medido sobre la ortofoto de Cali.**

[Abrir el visor](https://geoai-latam.github.io/SAM3GEO/) · [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/geoai-latam/SAM3GEO/blob/main/sam3_ortofoto_cali.ipynb) · código MIT · datos derivados en [LICENSE-DATA.md](LICENSE-DATA.md)

![SAM 3 con la palabra «roof» sobre casas pegadas del sur de Cali, con las huellas de Overture punteadas](docs/casas-pegadas.png)

El visor deja mover la **confianza mínima** y ver al instante qué máscaras quedan, junto con la curva de IoU contra
Overture para cada umbral, calculada en el navegador. También muestra las máscaras de la más segura a la menos segura.

## El estudio: ¿qué encuentra SAM 3 en la ortofoto de Cali sin entrenarlo?

SAM 3 (Meta, noviembre de 2025) segmenta objetos a partir de una palabra. Le pedimos *building*, *swimming pool* y
*sports field* en seis teselas de 200 × 200 m de la [ortofoto de 10 cm del IGAC](https://mapas2.igac.gov.co/image2/rest/services/orto/ortoCali/ImageServer)
de Santiago de Cali, y comparamos con las huellas y canchas abiertas de [Overture Maps](https://overturemaps.org)
(release 2026-12-16.0). Las teselas están en un mismo sector del sur de la ciudad, escogidas para que no se
parezcan: casas en hilera, un colegio con estadio, canchas de tenis, un conjunto con piscina, bloques de
apartamentos y un barrio mixto.

| Clase y forma de pedir | IoU | F1 | Objetos de Overture encontrados | Teselas |
|---|---:|---:|---:|---:|
| Canchas, «sports field» | **0,77** | 0,87 | 72 % | 3 |
| Edificaciones, «building» | 0,42 | 0,58 | 16 % | 6 |
| Edificaciones, «roof» | 0,41 | 0,57 | 18 % | 6 |
| Edificaciones, «building» + una caja de ejemplo | 0,45 | 0,61 | 19 % | 6 |

Lo que dicen:

- **Piscinas: lo que el mapa no tiene, lo encuentra.** Con solo «swimming pool» hizo 13 marcas en las seis teselas y,
  revisadas una por una ([docs/piscinas.jpg](docs/piscinas.jpg)), todas caen sobre piscinas. Overture tiene 2. Por eso
  las piscinas no se puntúan: la referencia es la que falla.
- **Canchas: casi enteras** (IoU 0,77), las de polvo de ladrillo y las sintéticas.
- **Casas pegadas: el límite.** En las manzanas de techo de barro, «building» se queda con las casas de techo claro
  (IoU 0,17). Una sola caja de ejemplo sobre una casa lo sube a 0,61, pero el mismo truco empeora
  otras teselas y el promedio apenas se mueve. Ni una palabra ni un ejemplo sirven en todas partes: ese es el hueco
  que tiene que llenar el ajuste con LoRA ([SAM3_LoRA](https://github.com/geoai-latam/SAM3_LoRA)).
- **La referencia también se equivoca.** Overture no tiene todos los edificios del barrio mixto, y en las casas
  pegadas traza cada lote donde SAM 3 a veces marca la manzana. La precisión por objeto es un piso, no la cifra exacta.
- **1,0 s por tesela y por palabra** en una RTX 4060 Laptop GPU de 8 GB, en media precisión.

### Y con LoRA

¿Vale la pena ajustarlo? Con `estudio/lora.py` se ajusta SAM 3 con LoRA sobre 142 ventanas del mismo sector,
lejos de las seis de evaluación, con Overture como etiqueta (16.9 min y 5.1 GB en la RTX 4060 Laptop GPU).
El criterio de éxito, fijado antes de entrenar: **superar al mejor SAM 3 sin ajuste en el promedio sin empeorar ninguna
tesela en más de 0,05.** IoU de edificaciones:

| | IoU promedio | Casas pegadas |
|---|---:|---:|
| Instancias con «building» (lo de arriba) | 0,42 | 0,17 |
| Cabeza semántica de SAM 3, sin ajuste | 0,52 | 0,72 |
| Cabeza semántica + LoRA | **0,55** | 0,73 |

Cumple: mejora las seis teselas. Pero la sorpresa es otra: **la mayor ganancia es gratis.** SAM 3 trae una cabeza de
segmentación semántica que casi nadie lee, y en las casas pegadas pasa de 0,17 a 0,72
sin entrenar nada. El LoRA suma unos 3 puntos encima. Si lo que se necesita es un mapa de cobertura y no
objetos sueltos, conviene empezar por ahí. El adaptador (5,8 MB) está en Hugging Face,
[sforero77/sam3-cali-edificaciones](https://huggingface.co/sforero77/sam3-cali-edificaciones), con su ficha; las teselas de evaluación son vecinas de las de entrenamiento, así que no prueba que generalice a
otra ciudad.

### Correrlo

El [notebook](sam3_ortofoto_cali.ipynb) hace una tesela de punta a punta en Colab y deja los polígonos en GeoJSON
en EPSG:9377. El sistema va en el miembro `crs`, que el estándar actual de GeoJSON (RFC 7946) ya no reconoce: QGIS y
GDAL lo leen, pero ArcGIS Pro supone WGS84 al abrir un GeoJSON. Para ArcGIS, pásalo antes a GeoPackage con
`ogr2ogr -f GPKG salida.gpkg tesela.geojson`, que conserva el EPSG:9377. SAM 3 tiene acceso controlado en Hugging Face: pide acceso en
[facebook/sam3](https://huggingface.co/facebook/sam3) y guarda tu token como `HF_TOKEN`.

```bash
pip install "transformers>=5.0" torch rasterio duckdb shapely pyproj pyyaml requests pillow
python -m estudio.preparar       # teselas del IGAC y referencia de Overture en datos/
python -m estudio.evaluar        # SAM 3 en cada tesela: resultados/metricas.json y polígonos por tesela
python -m estudio.exportar_web   # capas del visor en web/datos/
ORTO_LOCAL=<mosaico.tif> python -m estudio.lora entrenar   # y evaluar: el LoRA y su comparación
```

Las teselas, las clases y los prompts están en [`estudio/teselas.yaml`](estudio/teselas.yaml): para otra ciudad,
cambia el servicio de imágenes y las esquinas. El servicio del IGAC es lento con zonas que nadie ha pedido antes
(el script reintenta); si ya tienes un mosaico de la misma ortofoto, `ORTO_LOCAL=<ruta.tif>` lo recorta de ahí.

## El tutorial

[`sam3-geoai-latam-tutorial.ipynb`](sam3-geoai-latam-tutorial.ipynb) es la introducción: qué es SAM 3, cómo se
instala y cómo se le pide algo a una imagen satelital.

## 📊 Lo que aprenderás

| Sección | Descripción |
|---------|-------------|
| Ejemplo 1 | Segmentación con text prompts básicos |
| Ejemplo 2 | Comparación de múltiples prompts |
| Ejemplo 3 | Efecto del threshold en resultados |
| Ejemplo 4 | Detectar diferentes objetos geoespaciales |
| Ejemplo 5 | Exportar máscaras como imagen |
| Ejemplo 6 | Análisis de distribución de scores |
| Bonus | Usando samgeo3 para GeoTIFFs |


## 🔧 Personalización

### Cambiar el threshold

```python
result = segment_with_text(image, "house", threshold=0.3)
```

### Probar diferentes prompts

```python
prompts = ["building", "house", "roof", "informal settlement"]
for prompt in prompts:
    result = segment_with_text(image, prompt)
```

### Exportar máscaras

```python
export_masks(result, "output.png", mode='binary')      # Máscara binaria
export_masks(result, "output.png", mode='instances')   # Por instancia
```

## 📚 Recursos Adicionales

- [SAM 3 Paper](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/)
- [SAM 3 GitHub](https://github.com/facebookresearch/sam3)
- [segment-geospatial](https://samgeo.gishub.org/) - Integración con GIS
- [HuggingFace SAM 3](https://huggingface.co/facebook/sam3)

## 🤝 Contribuir

¿Encontraste un error? ¿Tienes una sugerencia?

1. Abre un [Issue](../../issues)
2. Envía un Pull Request
3. Comparte con la comunidad

## 📜 Licencia

El código y los notebooks, [MIT](LICENSE). Las capas que publica el estudio (teselas, polígonos, cifras), según [LICENSE-DATA.md](LICENSE-DATA.md). SAM 3 tiene su propia licencia, la [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE) de Meta: el modelo no viene en este repositorio.

## 👤 Autor

**Sebastian Forero** - [GeoAI LATAM](https://geoailatam.terrnova.com)

- LinkedIn: [@sebastianforero](https://www.linkedin.com/in/sebastian-forero-552581145/)
- GitHub: [@geoai-latam](https://github.com/geoai-latam)

---

<p align="center">
  <strong>GeoAI LATAM</strong><br>
  <em>Del dato a la acción, del presente al futuro</em> 🌎
</p>

---

## ⭐ Si te fue útil

Dale una estrella ⭐ al repositorio y comparte con otros profesionales GIS interesados en IA.

```
¿Te sirvió este tutorial? → ⭐ Star
¿Tienes dudas? → 💬 Issues  
¿Quieres contribuir? → 🔀 Pull Request
```


---

Un proyecto de [GeoAI LATAM](https://geoailatam.terrnova.com).
