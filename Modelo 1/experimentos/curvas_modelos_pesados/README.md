# Experimento: curvas de pacientes y de sondas con los modelos pesados

Las curvas del pipeline se hicieron con los modelos clásicos (ElasticNet, SVR, LightGBM y XGBoost):
- `src/06_curva_aprendizaje.py`: ¿hacen falta más pacientes?
- `src/04_curva_sondas.py`: ¿hacen falta más sondas?

El modelo final pasó a ser TabPFN v2, así que aquí se repiten con TabPFN v2 y RealMLP. Así se sabe si las respuestas cambian con un modelo más flexible y si 500 sondas también es una buena elección para TabPFN.

**Mismo protocolo que el pipeline, sin fuga:**
- Mismos 5 folds. El ranking de sondas se calcula solo con los pacientes de entrenamiento de cada fold, o de cada subconjunto en la curva de aprendizaje.
- **Curva de aprendizaje:** las mismas 7 fracciones del train, con los mismos subconjuntos anidados y 500 sondas.
- **Curva de sondas:** k = 10, 20, 50, 100, 200, 300, 500 y 1.000. Son 8 de los 15 valores del pipeline, porque cada ajuste de TabPFN tarda más de un minuto. Solo validación cruzada; el test no se usa.
- **Hiperparámetros fijos en todos los puntos:** los valores por defecto de TabPFN v2 y de RealMLP.
- Con k = 1.000, TabPFN trabaja fuera de su rango de pre-entrenamiento (500 variables). Se usa `ignore_pretraining_limits`.

El diagnóstico usa los mismos cálculos de `src/06_curva_aprendizaje.py`: ley de potencia, ganancia al duplicar los datos y brecha validación–entrenamiento. La elección de k usa la misma regla de un error estándar.

Se entrena en GPU (CUDA) si está disponible. En una GTX 1660, RealMLP tarda unos 8 s por ajuste y TabPFN v2 alrededor de 100 s.

```bash
python -X utf8 experimentos/curvas_modelos_pesados/curvas_modelos_pesados.py            # completo (~2-3 h en GPU)
python -X utf8 experimentos/curvas_modelos_pesados/curvas_modelos_pesados.py --prueba   # prueba corta (solo RealMLP, 1 fold)
```

## Archivos (`resultados/`)

| Archivo | Contenido |
|---|---|
| `curva_aprendizaje_pesados.csv` | MAE de validación y de entrenamiento por fracción (mismas columnas que el pipeline) |
| `diagnostico_datos_todos.csv` | Diagnóstico de los 6 modelos (4 clásicos + 2 pesados) |
| `curva_sondas_pesados.csv` | MAE en CV por número de sondas |
| `resumen_sondas_todos.csv` | k mínimo, k por regla de 1 EE y error con k = 500 de los 6 modelos |
| `20_curvas_modelos_pesados.png` | Las dos curvas con todos los modelos |
| `puntos/` | Caché de cada punto (permite retomar) |

## Resultados (GPU GTX 1660; RealMLP 18 min, TabPFN v2 1 h 53 min)

**¿Hacen falta más pacientes?** (500 sondas, 5 folds)

| Modelo | MAE val (830 pacientes) | MAE train | Brecha | Ganancia estimada al duplicar los datos |
|---|---|---|---|---|
| **TabPFN v2** | **2,75** | 1,69 | 1,06 | 0,16 años |
| ElasticNet | 2,97 | 2,01 | 0,96 | 0,18 |
| RealMLP | 3,10 | 2,23 | 0,86 | 0,04 (curva irregular, poco fiable) |
| SVR / LightGBM / XGBoost | 3,06–3,25 | 0,38–0,76 | 2,5–2,7 | 0,13–0,15 |

- TabPFN v2 tiene el menor error en todos los tamaños. Con solo 124 pacientes (3,30) queda cerca de LightGBM y XGBoost entrenados con 830 (3,23–3,25).
- Su curva baja de forma regular y todavía no se aplana: entre 581 y 830 pacientes gana unos 0,03 años por cada 100 pacientes. Más datos ayudarían, pero poco: unos 0,16 años al duplicarlos, lo mismo que ElasticNet.
- Su brecha entre validación y entrenamiento (1,06) es parecida a la de ElasticNet. Los modelos de árboles y SVR tienen una brecha de 2,5 o más. TabPFN v2 sobreajusta menos que ellos, aunque su brecha no es nula.

**¿Hacen falta más sondas?** (validación cruzada de 5 folds)

| Modelo | MAE con k = 500 | Mejor k | MAE con el mejor k | k por regla de 1 EE |
|---|---|---|---|---|
| **TabPFN v2** | **2,749** | 1.000 | 2,734 | **500** |
| RealMLP | 2,892 | 1.000 | 2,808 | 1.000 |
| ElasticNet | 2,970 | 1.000 | 2,951 | 500 |

- Para TabPFN v2, pasar de 500 a 1.000 sondas baja el error solo 0,015 años, mucho menos que su error estándar (0,07). La regla de 1 EE elige 500, la misma elección que con ElasticNet.
- Entre 300 y 500 sondas sí hay una mejora clara (2,88 → 2,75).
- Su error con k = 500 (2,749) coincide con el de `experimentos/modelos_pesados` (2,75) y con el de la curva de aprendizaje al 100 % (2,749).
- **RealMLP no es consistente.** El mismo punto (830 pacientes, 500 sondas) da 3,10 en la curva de aprendizaje y 2,89 en la de sondas, con los 5 folds peores en la primera; en `modelos_pesados` dio 2,97. La causa no está identificada (cambia el orden de los pacientes y se usó una sola semilla). Sus diferencias de menos de ~0,2 años no se deben interpretar.
- La ganancia al duplicar los datos es una extrapolación de la ley de potencia. El MAE mínimo de TabPFN v2 (1,42) queda muy lejos de los datos y no es fiable.
