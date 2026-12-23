---
license: other
license_name: sam-license
license_link: https://huggingface.co/facebook/sam3/blob/main/LICENSE
base_model: facebook/sam3
library_name: peft
language: [es]
tags: [sam3, lora, remote-sensing, orthophoto, buildings, colombia]
---

# SAM 3 · edificaciones en la ortofoto de Cali (LoRA)

Adaptador LoRA de [facebook/sam3](https://huggingface.co/facebook/sam3) para la cabeza de segmentación semántica con
el prompt «building», ajustado sobre la ortofoto de 10 cm del IGAC de Santiago de Cali (llevada a 20 cm) con las
huellas de Overture Maps como etiqueta. Lo hizo [GeoAI LATAM](https://geoailatam.terrnova.com); el estudio completo y
el código están en [geoai-latam/SAM3GEO](https://github.com/geoai-latam/SAM3GEO).

## Cuánto ayuda

IoU de píxel contra Overture en seis teselas de 200 m que no se usaron para entrenar:

| | IoU promedio |
|---|---:|
| SAM 3 sin ajuste, unión de instancias («building») | 0,42 |
| SAM 3 sin ajuste, cabeza semántica | 0,52 |
| **SAM 3 + este LoRA, cabeza semántica** | **0,55** |

Mejora las seis teselas (la que menos, 0,01). La mayor parte de la ganancia sobre el uso
habitual (instancias) viene de leer la cabeza semántica; el LoRA suma unos 3 puntos.

## Cómo se entrenó

- 142 ventanas de 200 m (cada 50 m) del mismo sector, a más de 100 m de las teselas de evaluación; giros y espejos.
- LoRA rango 16 (alfa 32) en q/k/v/o de las últimas 8 capas del codificador de imagen y del codificador DETR, más la
  proyección semántica completa. 6 épocas, AdamW, lr 0.0002, BCE + Dice. 16.9 min en una RTX 4060 Laptop GPU (5.1 GB).

## Límites

- Un solo sector del sur de Cali: las teselas de evaluación son vecinas de las de entrenamiento. No se ha probado en
  otra ciudad ni en otra ortofoto.
- La etiqueta es Overture, que no tiene todos los edificios: el modelo aprende también sus huecos.
- Solo ajusta la cabeza semántica (un mapa de dónde hay edificaciones), no las instancias.

## Uso

```python
from transformers import Sam3Model, Sam3Processor
from peft import PeftModel
m = Sam3Model.from_pretrained("facebook/sam3")
m = PeftModel.from_pretrained(m, "sforero77/sam3-cali-edificaciones")
proc = Sam3Processor.from_pretrained("facebook/sam3")
sal = m(**proc(images=imagen, text="building", return_tensors="pt"))
mapa = sal.semantic_seg.sigmoid()   # 288 × 288, se reescala a la tesela
```

Licencia: la de SAM 3 (SAM License de Meta), que rige también a sus derivados.
