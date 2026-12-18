# Inmuno-XAI

**Dos relojes de edad biológica explicables, a partir de la sangre.** Proyecto de título.

*Sistema de Inteligencia Artificial Explicable para la Caracterización Computacional de Patrones de Inmunosenescencia en Dataset Públicos*

## Autores

- **Constanza Olivos Fernández** ([@Coniiii](https://github.com/Coniiii))
- **Nicolás Pozo Villagrán** ([@NicolasPozo](https://github.com/NicolasPozo))

Ingeniería Civil en Computación, mención Informática. Escuela de Informática y Computación, Facultad de Ingeniería, Universidad Tecnológica Metropolitana (UTEM).
Profesor guía: Dr. Oscar Magna Veloso.

Un reloj estima la edad desde el **sistema inmune** y el otro desde la **metilación del ADN**. Los dos se entrenan y se validan por separado y **nunca se fusionan**: no existe un dataset público con ambos tipos de datos para las mismas personas. Cada predicción se explica con **SHAP**: cuántos años suma o resta cada variable.

| Reloj | Datos | Modelo | Error en el test (MAE) | R² test |
|---|---|---|---|---|
| **Inmunológico** | Stanford 10K Immunomes: 16 poblaciones celulares (CyTOF) + 29 citoquinas + sexo, 473 pacientes | TabPFN v2 | **6,52 años** | 0,828 |
| **Epigenético** | GEO GSE40279 (Hannum) + GSE87571: 500 sondas CpG + sexo, 1.385 perfiles | TabPFN v2 | **2,85 años** | 0,961 |

Del reloj inmunológico también se reporta la validación cruzada agrupada 5×5 (6,34 años) y la prueba con estudios no vistos (13,5 años), que muestra cuánto se degrada con datos de otro laboratorio. En el epigenético, el ElasticNet (3,13 años) queda como modelo de referencia.

## Estructura del repositorio

```
├── Modelo 1/   Reloj epigenético: extracción de GEO, análisis exploratorio, selección de sondas,
│               comparación de algoritmos (5 clásicos y RealMLP) y TabPFN v2 final
├── Modelo 2/   Reloj inmunológico: preparación del 10K, 12 etapas de experimentos,
│               comparación de 7 modelos, TabPFN final y explicabilidad
├── XAI/        Integración: explicabilidad (SHAP y LIME), página web y servidor
├── DATOS.md    De dónde salen los datos, cómo descargarlos y dónde ponerlos
└── README.md
```

Cada carpeta tiene su propio `README.md` con los pasos para ejecutarla. La historia completa de cada modelo está en:

- `Modelo 2/DOCUMENTACION_MODELO_FINAL.md` (reloj inmunológico)
- `XAI/DOCUMENTACION_MODELO_EPIGENETICO.md` (reloj epigenético)
- `XAI/explicabilidad/README.md` (SHAP y LIME)
- `XAI/web/README.md` (página web)

## Qué incluye y qué no

**Built with PriorLabs-TabPFN.** Los datos y los modelos de terceros que trae el repositorio tienen sus propias condiciones: lee [CONDICIONES_DE_USO.md](CONDICIONES_DE_USO.md) antes de usarlos o volver a compartirlos.

**Incluye:**

- Todo el código, la documentación, las métricas agregadas y los gráficos.
- **Los datos precargados de la página** (`XAI/dashboard/datos/`) de los dos relojes, con los valores SHAP ya calculados para los pacientes de test: 119 del inmunológico y 347 del epigenético.
- **Los dos modelos TabPFN ya entrenados**, para que la página pueda calcular pacientes nuevos sin reentrenar:
  - `XAI/modelos/final_tabpfn/modelo_tabpfn.joblib` (inmunológico, 47 MB). Guarda dentro a los 354 pacientes de entrenamiento, que vienen de ImmPort.
  - `XAI/modelos/epigenetico_tabpfn/` (epigenético, 72 MB, con su contexto de entrenamiento).

  Los dos llevan los pesos de TabPFN v2, bajo la Prior Labs License (copia en `XAI/modelos/LICENSE_PriorLabs_TabPFN.txt`).
- El ElasticNet epigenético (modelo de referencia).

Los datos del reloj inmunológico vienen de ImmPort y se publican con sus condiciones: no intentar identificar a las personas, citar a ImmPort y a los estudios de origen, y no usarlos para decisiones clínicas. Los de GEO no tienen restricciones de uso.

**No incluye**, a propósito:

- **Los datasets completos.** Son de terceros, pesan varios GB y se descargan desde su fuente original. Ver [DATOS.md](DATOS.md).
- **Los resultados intermedios por paciente** del reloj inmunológico (predicciones, LIME y comparaciones en `Modelo 2/resultados/`) ni las copias de los modelos en `Modelo 1/modelos/` y `Modelo 2/modelos/`, que son los mismos archivos de `XAI/modelos/`.

## Puesta en marcha rápida

Requiere Python 3.12 o superior.

**1. Página web (reloj epigenético completo)**

```bash
pip install -r XAI/web/requirements.txt
python -X utf8 XAI/web/servidor.py
```

Abre `http://localhost:8000`. En el reloj epigenético se ven las métricas, las explicaciones globales y los 347 pacientes de test, con su cascada SHAP y el simulador. Para agregar pacientes nuevos hace falta el modelo TabPFN: ver el punto 2. En el reloj inmunológico se ven las métricas y las explicaciones globales. Las tarjetas por paciente y la carga de pacientes nuevos necesitan los datos del 10K y el modelo entrenado: ver el punto 3.

**2. Reentrenar el reloj epigenético**

Descarga GSE40279 y GSE87571 (ver [DATOS.md](DATOS.md)) y sigue `Modelo 1/README.md`. Para que la página acepte pacientes nuevos, después de `Modelo 1/src/08_guardar_tabpfn.py` corre `python -X utf8 XAI/dashboard/exportar_epigenetico_tabpfn.py`: copia el modelo a `XAI/modelos/epigenetico_tabpfn/` y regenera los datos de la página. Con GPU, cada paciente nuevo tarda ~1,5 minutos.

**3. Reentrenar el reloj inmunológico y completar la página**

1. Descarga el Stanford 10K (ver [DATOS.md](DATOS.md)).
2. Sigue `Modelo 2/README.md`.
3. Copia el modelo y los datos a `XAI`, como se explica en `XAI/README.md`.

## Tecnologías

Python · scikit-learn · TabPFN v2 · LightGBM · XGBoost · shap · lime · D3.js (página web) · servidor HTTP de la librería estándar de Python.

## Limitaciones

- El reloj inmunológico pierde precisión con datos de laboratorios que no vio: 13,5 años de error en estudios no vistos, por la «firma del estudio» en las citoquinas.
- SHAP explica cómo razona el modelo, no la biología. Un aporte grande no implica causalidad.
- Es un prototipo de investigación, no una herramienta clínica.
