# Dataset local / externo

Los datos de entrenamiento **no se almacenan en este repositorio**. Mantén las imágenes en disco local o en Google Drive y monta/sincroniza esa carpeta desde Colab.

Configura la raíz con `NRN_DATA_ROOT`. Estructura sugerida:

```text
<NRN_DATA_ROOT>/
├── raw/<sample_id>/original.png
├── predictions_v6/<sample_id>.png
├── targets/<sample_id>.png
└── manifests/dataset_manifest.csv
```

El CSV requiere: `sample_id,original,prediction_v6,target,source_id,split`. Las rutas son relativas a la raíz de datos; `split` admite `train`, `val` y `test`.

Reglas:
- Las tres imágenes deben tener exactamente las mismas dimensiones.
- La referencia debe estar alineada con el original; no se corrige un desalineamiento automáticamente.
- Asigna splits por `source_id` (manga/capítulo/fuente) antes de extraer crops.
- Registra procedencia/licencia de las referencias.
- No subas imágenes, archivos comprimidos, predicciones, checkpoints ni pesos ONNX a Git.
- En Colab, monta Drive y define `NRN_DATA_ROOT=/content/drive/MyDrive/.../dataset`.
