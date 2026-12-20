# Licencia de los datos

El código es MIT (`LICENSE`). Lo que el estudio publica en `web/datos/`, `resultados/` y `docs/` hereda la licencia de sus insumos:

- **Recortes de la ortofoto** (`web/datos/*.jpg`, `docs/*.jpg`, `docs/*.png`): CC BY 4.0, con atribución al IGAC
  como productor de la imagen («Ortofoto de Santiago de Cali, © IGAC»).
- **Polígonos y cifras de SAM 3** (`resultados/`, `web/datos/*_sam3.geojson`, `meta.json`): CC BY 4.0, «SAM3GEO,
  GeoAI LATAM; ortofoto © IGAC».
- **Referencia de Overture** (`web/datos/*_referencia.geojson`): Open Database License (ODbL) 1.0, «© Overture Maps
  Foundation, OpenStreetMap contributors, Microsoft, Google». Lo que derives de ella se comparte igual.

SAM 3 es de Meta y tiene su propia licencia (SAM License); el modelo no viene en este repositorio: se baja de Hugging
Face con tu cuenta. Las teselas completas (`datos/`) no van en git: el script las arma desde el servicio del IGAC.
