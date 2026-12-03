# Plan de trabajo — SUMI Neural Refinement Network (NRN)

> Estado: **iniciado** · Versión: 1.0 · Fecha: 2026-12-02  
> Repositorio: [NRN-Shared-Encoder-Decoder](https://github.com/SteinDevlop/NRN-Shared-Encoder-Decoder)  
> Objetivo: entrenar un modelo potenciador independiente que refine la colorización de Manga Light Colorizer V6 sin modificar sus pesos ni acoplarse internamente a su arquitectura.

## 1. Objetivo y alcance

Construir una red de refinamiento neuronal (NRN) que reciba:
1. La página manga original en escala de grises.
2. La colorización producida por Manga Light Colorizer V6.
3. Un mapa de bordes derivado de la imagen original (Sobel).

La NRN aprenderá una corrección residual sobre la salida de V6 para mejorar coherencia cromática, sombras, detalles y acabado, preservando la estructura del dibujo. V6 permanece congelado y se ejecuta como un componente externo.

**Fuera de alcance inicial**
- Fine-tuning, modificación o inyección de LoRA en V6.
- Entrenar un colorizador desde cero.
- Prometer recuperación de detalles que no existan en ninguna entrada.
- Desplegar el modelo sin demostrar mejora sobre V6 en un conjunto de prueba independiente.

## 2. Principios de diseño

- **Modelo base inmutable:** V6 se usa solo para inferencia; no se actualizan sus parámetros.
- **Residual-first:** la NRN empieza como un refinador residual pequeño. La identidad debe ser el comportamiento por defecto.
- **Encoder-decoder compartido:** un único encoder-decoder multiescala; no cuatro redes independientes.
- **Complejidad incremental:** empezar con una única cabeza residual. Incorporar cabezas especializadas (color, detalle, estructura y sombreado) solo si los experimentos lo justifican.
- **Protección estructural:** usar bordes como señal y pérdidas de estructura; no imponer una máscara dura que genere halos.
- **Fallback:** si la NRN falla o se desactiva, SUMI devuelve la salida original de V6.
- **Reproducibilidad:** registrar versiones, configuración, semillas, procedencia y métricas.
- **CPU como destino:** entrenamiento en Colab/GPU cuando esté disponible; inferencia local en Windows/CPU con presupuesto de memoria limitado.

## 3. Arquitectura objetivo

```text
Original manga ───────────────┐
                              ├─ Preprocesamiento (normalización + Sobel)
V6 congelado ── Predicción ───┘
                                      │
                                      ▼
                          NRN Shared Encoder-Decoder
                          ├─ Encoder multiescala
                          ├─ Bottleneck
                          ├─ Decoder + skip connections
                          └─ Residual head (+ confidence gate)
                                      │
                                      ▼
                         Residual Composer / strength
                                      │
                                      ▼
                           Imagen refinada (RGB)
```

### Contrato de entrada/salida propuesto

| Elemento | Definición inicial | Estado |
|---|---|---|
| Original | 1 canal, escala de grises, normalizado | Por verificar con V6 |
| Predicción V6 | 3 canales RGB, misma geometría que original | Por verificar con V6 |
| Bordes | 1 canal, Sobel normalizado | Por implementar |
| Entrada NRN | 5 canales concatenados | Propuesta |
| Salida NRN | Residual de 3 canales (preferiblemente en espacio Lab tras validar conversión) | Decisión experimental |
| Control | `strength ∈ [0,1]` | Contrato de integración |
| Fallback | Retorno exacto de la predicción V6 | Obligatorio |

La primera versión debe usar un único residual RGB o Lab, elegido tras evaluar estabilidad numérica y coste de conversión. No se debe asumir que Lab es mejor sin medirlo.

### Arquitectura inicial experimental

- U-Net ligera con bloques residuales.
- Anchos iniciales orientativos: 32, 64, 128 y 256 canales.
- Bottleneck de 256 canales.
- Entrada de 5 canales.
- Inicialización de la cabeza residual cercana a cero.
- Composición: `refined = clamp(base + strength * gate * residual)`.
- El gate se acota a [0,1]. Con `strength=0`, la salida debe ser exactamente V6.
- Resolución de entrenamiento inicial propuesta: crops de 256–512 px; decidir tras medir VRAM y memoria.
- La arquitectura final se ajusta con benchmarks, no por intuición.

## 4. Dataset y almacenamiento externo

**El dataset no se sube a GitHub.** Las imágenes originales, predicciones de V6, referencias coloreadas, crops y checkpoints se guardan localmente o en almacenamiento externo (por ejemplo Google Drive para Colab). Git solo contiene código, configuraciones, documentación y manifiestos CSV/JSON sin imágenes.

La raíz se configura mediante `NRN_DATA_ROOT`; no se codifica una ruta personal. Estructura local sugerida:

```text
data/                         # ignorado por Git
├── raw/
├── predictions_v6/
├── triplets/
└── manifests/
    └── dataset_manifest.csv
```

Cada muestra válida debe contener una tripleta espacialmente alineada:


Cada muestra válida debe contener una tripleta espacialmente alineada:

```text
sample_id/
├── original.png       # Manga original
├── prediction_v6.png  # Salida reproducible de V6 sobre original
└── target.png         # Referencia de color alineada con original
```

### Reglas de calidad

1. Verificar dimensiones, orientación y alineación entre las tres imágenes.
2. Excluir muestras con desplazamientos, recortes incompatibles, páginas duplicadas o referencias de baja calidad.
3. Generar `prediction_v6.png` con una versión y configuración registradas del modelo base.
4. Separar train/validation/test **por manga, capítulo, página fuente o procedencia**, antes de extraer crops, para evitar fuga de datos.
5. Aplicar transformaciones geométricas de forma sincronizada a los tres elementos.
6. No aplicar cambios de color independientes al target como aumento de datos.
7. Mantener un manifiesto con origen, licencia/procedencia, dimensiones, split y validaciones.

Split inicial solo como hipótesis: 80/10/10. El tamaño real del dataset y la calidad de las referencias determinarán si es viable entrenar.

## 5. Plan por fases

### F0 — Auditoría del modelo base y contrato (P0, bloqueante)

**Objetivo:** reproducir el pipeline oficial V6. La ficha pública documenta FastViT-SA36 + DualSemanticSAM Guide + UNet V6 Decoder; escala a una resolución cuadrada configurable (768 por defecto, 512 recomendado por coincidir con entrenamiento), usa la guía SAM con entrada de ceros, ejecuta el generador ONNX y redimensiona el resultado a la geometría original. También documenta un encoder SAM ONNX separado. Esto es el flujo de alto nivel, no sustituye verificar nombres/shapes/dtypes/normalización en el script y en los artefactos reales.

- [ ] NRN-001 Auditar el script oficial de inferencia y documentar su pre/postprocesamiento exacto.
- [ ] NRN-002 Inspeccionar entradas/salidas ONNX (nombre, shape, dtype y opset) de generador y encoder SAM.
- [ ] NRN-003 Confirmar los dos artefactos requeridos, sus versiones, URLs y SHA-256.
- [ ] NRN-004 Implementar descarga/caché local de pesos fuera de Git.
- [ ] NRN-005 Implementar adaptador `BaseColorizer` que replique el pipeline oficial sin aproximarlo.
- [ ] NRN-006 Generar baseline visual y registrar latencia/RAM.

**Entregables:** `BASE_MODEL_CONTRACT.md`, wrapper, preprocessing y `baseline_results.json`.

**Criterio de salida:** inferencia reproducible, contrato documentado y V6 tratado como solo-lectura.

### F1 — Dataset engineering (P0)

- [ ] NRN-007 Definir estructura, manifiesto y política de procedencia/licencias.
- [ ] NRN-008 Implementar lector de tripletas.
- [ ] NRN-009 Validar dimensiones, alineación, canales y archivos corruptos.
- [ ] NRN-010 Automatizar predicciones V6 sobre originales.
- [ ] NRN-011 Construir tripletas y manifiesto reproducible.
- [ ] NRN-012 Crear splits por fuente sin leakage.
- [ ] NRN-013 Implementar aumentos geométricos sincronizados.
- [ ] NRN-014 Revisar visualmente muestras y generar informe.

**Entregables:** `dataset.py`, `generate_predictions.py`, `validate_dataset.py`, `dataset_manifest.csv`, `DATASET_REPORT.md`.

**Criterio de salida:** tripletas alineadas, trazables y sin contaminación entre splits.

### F2 — NRN Shared Encoder-Decoder (P0)

- [ ] NRN-015 Implementar bloques convolucionales/residuales ligeros.
- [ ] NRN-016 Implementar encoder multiescala.
- [ ] NRN-017 Implementar decoder con skip connections.
- [ ] NRN-018 Implementar cabeza residual única con inicialización cercana a cero.
- [ ] NRN-019 Implementar confidence gate y compositor configurable.
- [ ] NRN-020 Añadir pruebas de shapes, rangos, forward y backward.
- [ ] NRN-021 Verificar inferencia CPU y tamaños de entrada admitidos.
- [ ] NRN-022 Registrar número de parámetros y coste aproximado.

**Entregables:** módulos de modelo, compositor y pruebas automatizadas.

**Criterio de salida:** forward/backward estable, salida con shape correcto y comportamiento identidad al inicio/strength cero.

> Las cabezas especializadas Color/Detail/Structure/Shading quedan como evolución posterior. Primero se debe probar que una cabeza residual compartida aporta mejora real.

### F3 — Entrenamiento (P0)

- [ ] NRN-023 Implementar pérdida Charbonnier/L1 en el espacio de salida elegido.
- [ ] NRN-024 Implementar pérdida de bordes/estructura.
- [ ] NRN-025 Implementar pérdida multiescala.
- [ ] NRN-026 Evaluar pérdida perceptual opcional con peso moderado.
- [ ] NRN-027 Añadir regularización del residual para evitar cambios innecesarios.
- [ ] NRN-028 Implementar loop de entrenamiento y validación.
- [ ] NRN-029 Guardar checkpoints, optimizador, scheduler y RNG para reanudar.
- [ ] NRN-030 Añadir early stopping y selección por métrica de validación.
- [ ] NRN-031 Preparar notebook de entrenamiento en Colab.

**Configuración inicial experimental:** AdamW, LR 1e-4, weight decay 1e-4, batch size ajustable, scheduler cosine, mixed precision en GPU y máximo orientativo de 100 épocas. Ajustar a la memoria real; no tratar estos valores como óptimos.

**Criterio de salida:** entrenamiento reproducible, V6 congelado, checkpoints reanudables y sin sobreajuste severo.

### F4 — Evaluación y decisión de utilidad (P0)

- [ ] NRN-032 Calcular PSNR y SSIM.
- [ ] NRN-033 Calcular LPIPS cuando sea pertinente.
- [ ] NRN-034 Calcular ΔE2000 para fidelidad cromática.
- [ ] NRN-035 Medir preservación de bordes/estructura.
- [ ] NRN-036 Comparar V6 frente a V6+NRN en el test reservado.
- [ ] NRN-037 Evaluar strengths 0, 0.25, 0.5, 0.75 y 1.
- [ ] NRN-038 Realizar comparación visual ciega y registrar fallos.
- [ ] NRN-039 Medir latencia y RAM.

**Criterio de salida:** mejora repetible frente a V6 sin degradaciones visuales importantes. Si no mejora, detener expansión de arquitectura y revisar dataset/objetivo/pérdidas.

### F5 — Exportación ONNX (P1)

- [ ] NRN-040 Preparar modelo y wrapper de inferencia.
- [ ] NRN-041 Exportar `sumi_nrn_v1.onnx`.
- [ ] NRN-042 Ejecutar inferencia con ONNX Runtime CPU.
- [ ] NRN-043 Comparar PyTorch vs ONNX con tolerancias documentadas.
- [ ] NRN-044 Validar shapes y resoluciones admitidas.

**Criterio de salida:** ONNX reproducible, equivalente dentro de tolerancia y con pre/postprocesamiento documentado.

### F6 — Optimización CPU (P1)

- [ ] NRN-045 Medir latencia/RAM por resolución.
- [ ] NRN-046 Implementar inferencia por tiles con solapamiento si es necesario.
- [ ] NRN-047 Validar uniones y artefactos de borde entre tiles.
- [ ] NRN-048 Evaluar cuantización INT8 solo como experimento.
- [ ] NRN-049 Optimizar buffers y ejecución secuencial V6 → NRN.

**Criterio de salida:** cumple presupuesto local acordado sin pérdida de calidad inaceptable.

### F7 — Integración SUMI (P1)

- [ ] NRN-050 Definir interfaz `NeuralRefiner`.
- [ ] NRN-051 Integrar pipeline secuencial V6 → NRN.
- [ ] NRN-052 Exponer `enhancement_strength`.
- [ ] NRN-053 Añadir feature toggle para activar/desactivar NRN.
- [ ] NRN-054 Implementar fallback seguro a V6.
- [ ] NRN-055 Añadir pruebas de regresión del flujo de colorización.
- [ ] NRN-056 Verificar instalación/actualización independiente del modelo.

API objetivo:

```python
result = pipeline.colorize(
    image,
    use_enhancer=True,
    enhancement_strength=0.5,
)
```

**Criterio de salida:** NRN es opcional, independiente y no rompe el flujo existente.

### F8 — Documentación y release (P1)

- [ ] NRN-057 Documentar arquitectura y decisiones.
- [ ] NRN-058 Documentar preparación del dataset y procedencia.
- [ ] NRN-059 Documentar entrenamiento reproducible.
- [ ] NRN-060 Documentar inferencia y export ONNX.
- [ ] NRN-061 Publicar model card, limitaciones y benchmarks.
- [ ] NRN-062 Etiquetar release solo después de superar los criterios de calidad.

**Criterio de salida:** artefactos, configuración, licencias, métricas y pasos de reproducción documentados.

## 6. Hitos y calendario orientativo

| Hito | Fases | Estimación | Condición |
|---|---|---:|---|
| M1 — Contrato V6 | F0 | 2–3 días | V6 ejecutable y reproducible |
| M2 — Dataset listo | F1 | 3–5 días | Tripletas validadas |
| M3 — Modelo mínimo | F2 | 4–5 días | NRN residual probada |
| M4 — Modelo entrenado | F3 | 5–7 días | Checkpoint reproducible |
| M5 — Decisión de calidad | F4 | 3–4 días | Mejora demostrada |
| M6 — Artefacto portable | F5–F6 | 5–7 días | ONNX y CPU validados |
| M7 — Integración | F7 | 3–4 días | Fallback y toggle funcionales |
| M8 — Release | F8 | 2 días | Documentación completa |

Estimación total inicial: **27–37 días laborables** (aprox. 6–8 semanas), sin contar esperas por adquisición/curación de datos ni entrenamiento prolongado. Se revisará al terminar F0 y F1.

## 7. Organización del trabajo

Flujo: **Backlog → Ready → In Progress → Review → Testing → Done**.

Reglas:
- No comenzar una fase si sus dependencias bloqueantes no están resueltas.
- Cada tarea debe tener pruebas y criterio de aceptación verificable.
- Registrar experimentos con configuración, semilla, commit, checkpoint y métricas.
- No sobrescribir checkpoints considerados mejores.
- Mantener V6 y NRN como componentes separados.
- Usar decisiones *ask-on-risk*: detenerse y solicitar confirmación ante cambios de contrato, licencias, seguridad, compatibilidad o decisiones irreversibles.

## 8. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Dataset pequeño o referencias inconsistentes | Auditoría visual, splits por fuente, baseline y regularización |
| NRN sobreprocesa o cambia colores correctos | Residual cercano a cero, gate, strength y penalización del residual |
| Pérdida de líneas/contornos | Edge loss, evaluación de estructura y revisión visual |
| Leakage entre train/test | Split por manga/fuente antes de generar crops |
| ONNX difiere de PyTorch | Pruebas de equivalencia y tolerancias |
| CPU/RAM insuficiente | Encoder ligero, ejecución secuencial, tiles y cuantización solo si no degrada |
| Licencias/procedencia no claras | No incorporar datos/modelos sin registrar permisos y origen |

## 9. Definition of Done

- [ ] V6 permanece intacto y congelado.
- [ ] Dataset alineado, trazable y separado sin leakage.
- [ ] Entrenamiento reproducible y checkpoint seleccionado por validación.
- [ ] Evaluación cuantitativa y visual frente a V6.
- [ ] Mejora repetible demostrada en test.
- [ ] Exportación ONNX equivalente.
- [ ] Inferencia CPU y presupuesto de memoria medidos.
- [ ] Integración opcional con strength y fallback.
- [ ] Documentación, procedencia y limitaciones publicadas.

## 10. Estado real de inicio (2026-12-02)

El modelo base ya tiene un artefacto de descarga identificado: `v6_generator.onnx` en el release indicado por el usuario. La ficha del modelo también referencia `models/v6_sam_encoder.onnx`. Los pesos se descargan localmente; no se versionan. F0 sigue abierta hasta verificar el script oficial completo y contrastar los metadatos de ambos ONNX con una ejecución real.

### Siguiente acción bloqueante

Incorporar o facilitar:
- Acceso al script oficial `inference.py` del proyecto Manga Light Colorizer para reproducir el preprocesamiento exacto.
- `v6_generator.onnx` y `v6_sam_encoder.onnx`, descargados en el entorno local.
- 3–5 imágenes de prueba locales y salidas V6 esperadas para pruebas de regresión.
- Procedencia/licencia del dataset y confirmación de que sus referencias están alineadas.

Los datos y los pesos permanecen fuera de GitHub. El repositorio solo almacena scripts y manifiestos.
