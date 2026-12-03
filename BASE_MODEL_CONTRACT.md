# Manga Light Colorizer V6 — contrato de integración

## Fuentes
- Modelo/ficha: https://huggingface.co/sharky172/manga-light-colorizer
- Generador ONNX indicado por el usuario: https://github.com/sharky172/manga-light-colorizer/releases/download/v1/v6_generator.onnx
- La ficha publica un script de inferencia `inference.py`.

## Flujo documentado
- Arquitectura: FastViT-SA36 Encoder + DualSemanticSAM Guide + UNet V6 Decoder.
- Resolución de entrenamiento: 512×512.
- Inferencia predeterminada: 768×768, configurable; salida redimensionada al tamaño original.
- Pipeline de alto nivel: imagen grayscale → resize cuadrado → guía SAM 2.1 con entrada de ceros → generator ONNX → resize original.
- La ficha referencia dos archivos: `models/v6_generator.onnx` y `models/v6_sam_encoder.onnx`.
- Licencia de pesos: CC BY-NC-SA 4.0. Licencia declarada del código de inferencia: GPL-3.0.

## Descarga
- Generator: `https://github.com/sharky172/manga-light-colorizer/releases/download/v1/v6_generator.onnx`
- SAM encoder: `https://huggingface.co/sharky172/manga-light-colorizer/resolve/main/models/v6_sam_encoder.onnx`

Ejecutar `python scripts/download_base_models.py`. Los pesos se guardan localmente, ignorados por Git.

## Pendiente de verificar contra inference.py y los ONNX
No asumir hasta inspeccionar código y artefactos: nombres exactos de tensores, shapes, dtype, orden de canales, normalización/rango, interpolación/padding, tensor guía SAM y postprocesamiento. La ficha confirma el flujo general, pero no constituye por sí sola el contrato tensorial completo.

```bash
python -m pip install -e ".[base]"
python scripts/download_base_models.py
python scripts/inspect_onnx.py models/manga-light-colorizer/v6_generator.onnx models/manga-light-colorizer/v6_sam_encoder.onnx
```
