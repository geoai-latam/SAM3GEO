# 🛰️ SAM 3 para Imágenes Satelitales

**Tutorial completo de Segment Anything Model 3 aplicado a teledetección**

![GeoAI LATAM](https://img.shields.io/badge/GeoAI-LATAM-green)
![Python](https://img.shields.io/badge/Python-3.12+-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 ¿Qué es esto?

Este repositorio contiene un **tutorial completo en español** sobre cómo usar **SAM 3 (Segment Anything Model 3)** de Meta AI para segmentar objetos en imágenes satelitales.

SAM 3 es el modelo de segmentación más avanzado de Meta, capaz de:
- 🎯 Segmentar usando **lenguaje natural** ("building", "road", "tree")
- 🔍 Detectar **+4 millones de conceptos** diferentes
- 📹 Tracking de objetos en **video**
- ⚡ Inferencia rápida sin reentrenamiento

## 🎯 ¿Para quién es?

- Profesionales GIS que quieren explorar deep learning
- Data scientists interesados en aplicaciones geoespaciales
- Estudiantes de teledetección y sensores remotos
- Cualquier persona curiosa sobre GeoAI

## 📂 Contenido

```
├── sam3_geoai_complete_tutorial.ipynb   # Tutorial principal
├── README.md                             # Este archivo
└── examples/                             # Ejemplos adicionales
```

## 🚀 Inicio Rápido

### 1. Requisitos

- Python 3.12+
- PyTorch 2.7+
- CUDA 12.6+
- GPU con 16GB VRAM (recomendado)

### 2. Instalación

```bash
# Crear ambiente
conda create -n sam3 python=3.12
conda activate sam3

# Instalar PyTorch
pip install torch==2.7.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# Clonar SAM3
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e ".[notebooks]"
```

### 3. Acceso al Modelo

⚠️ **Importante**: Necesitas solicitar acceso en [HuggingFace](https://huggingface.co/facebook/sam3)

```bash
huggingface-cli login --token TU_TOKEN
```

### 4. Ejecutar el Tutorial

```bash
jupyter notebook sam3_geoai_complete_tutorial.ipynb
```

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

Este tutorial está bajo licencia MIT. Siéntete libre de usar, modificar y compartir.

## 👤 Autor

**Sebastian Forero** - [GeoAI LATAM](https://geo-ai-latam.vercel.app)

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
