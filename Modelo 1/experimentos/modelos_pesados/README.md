# Experimento: modelos más pesados para el reloj epigenético

Pregunta: ¿un modelo más flexible que ElasticNet estima mejor la edad con las mismas 500 sondas?

`modelos_pesados.py` compara el modelo final (ElasticNet) con:

- **TabPFN v2:** transformer pre-entrenado para tablas, el mismo del reloj inmunológico.
- **TabM:** ensamble eficiente de redes neuronales (pytabkit).
- **RealMLP:** red neuronal con preprocesamiento propio (pytabkit).
- **ElasticNet + TabPFN:** promedio 50/50 y promedio con el peso elegido en la validación cruzada (0,25 ElasticNet + 0,75 TabPFN).

**Mismas condiciones para todos:**
- Misma partición, imputación y 5 folds que el pipeline (`src/datos.py`).
- En la validación cruzada, las 500 sondas se eligen en cada fold solo con su train.
- ElasticNet usa sus hiperparámetros finales. Los modelos pesados usan sus valores por defecto.
- El test se usa una sola vez.
- Comparación con ElasticNet: bootstrap pareado de la diferencia de MAE en el test (10.000 remuestreos dentro de cada cohorte).

No modifica el pipeline. Tarda unos 50 minutos en CPU (TabPFN, ~4 min por fold).

```bash
python -X utf8 experimentos/modelos_pesados/modelos_pesados.py
```

## Resultados

**MAE (años)**

| Modelo | CV (1.038 de train) | Test combinado (347) | Test Hannum (164) | Test GSE87571 (183) |
|---|---|---|---|---|
| ElasticNet (final actual) | 2,89 ± 0,10 | 3,13 | 3,91 | 2,44 |
| **TabPFN v2** | 2,75 ± 0,16 | **2,85** | 3,62 | 2,15 |
| TabM | 2,81 ± 0,15 | **2,84** | 3,56 | 2,21 |
| RealMLP | 2,97 ± 0,20 | 3,00 | 3,69 | 2,38 |
| ElasticNet + TabPFN (50/50) | 2,74 ± 0,12 | 2,92 | 3,74 | 2,19 |
| ElasticNet + TabPFN (peso CV) | **2,72** ± 0,14 | 2,86 | 3,66 | 2,15 |

*± es la desviación estándar entre los 5 folds.*

**Diferencia con ElasticNet en el test** (negativo = mejor que ElasticNet)

| Modelo | Diferencia | IC 95 % | ¿Significativa? |
|---|---|---|---|
| TabPFN v2 | −0,29 | −0,47 a −0,10 | Sí |
| TabM | −0,29 | −0,48 a −0,10 | Sí |
| RealMLP | −0,14 | −0,36 a +0,09 | No |
| ElasticNet + TabPFN (50/50) | −0,21 | −0,31 a −0,11 | Sí |
| ElasticNet + TabPFN (peso CV) | −0,27 | −0,41 a −0,13 | Sí |

## Conclusión

- **TabPFN v2 y TabM mejoran a ElasticNet en unos 0,29 años (≈ 9 %), y la mejora es significativa.** Aparece en la validación cruzada, en el test combinado y en las dos cohortes por separado (Hannum 3,91 → 3,62 con TabPFN; GSE87571 2,44 → 2,15).
- **Concuerda con la curva de aprendizaje.** ElasticNet tenía una brecha pequeña entre train y validación (0,96 años), señal de que su límite era el sesgo del modelo lineal. Un modelo más flexible capta algo más de la señal.
- **No contradice la comparación anterior.** Antes, SVR, Random Forest, LightGBM y XGBoost fueron peores que ElasticNet. TabPFN y TabM son de otro tipo: el primero viene pre-entrenado y el segundo es un ensamble de redes regularizado, y ninguno sobreajusta igual con 1.038 pacientes.
- **Costo:**
  - TabPFN tarda unos 5 minutos por entrenamiento y predicción en CPU, frente a menos de 1 segundo de ElasticNet.
  - Su explicación deja de ser exacta: SHAP se estima con KernelExplainer, como en el reloj inmunológico.

## Decisión

**Se adoptó TabPFN v2 como modelo final del reloj epigenético.** Se prefirió a TabM, que empata en el test,
porque tiene menor error en la validación cruzada (2,75 frente a 2,81), no necesita ajuste y es el mismo
algoritmo del reloj inmunológico. Se prefirió al ensamble ElasticNet + TabPFN, cuya mejora en la validación
cruzada (2,72) está dentro de la variación entre folds, por ser un solo modelo, más simple.
Está en `src/05_entrenamiento.py` y se guarda con `src/08_guardar_tabpfn.py`.

## Archivos (`resultados/`)

| Archivo | Contenido |
|---|---|
| `metricas_cv.csv` | Validación cruzada fuera de pliegue: MAE, RMSE, R², r, acierto ±5 años y tiempos |
| `metricas_test.csv` | Test combinado y por cohorte |
| `comparacion_vs_elasticnet.csv` | Diferencia de MAE frente a ElasticNet con IC 95 % y probabilidad de mejora |
| `predicciones_cv.csv`, `predicciones_test.csv` | Predicción de cada paciente con cada modelo |
| `predicciones_por_modelo/*.npz` | Caché por modelo (permite retomar la corrida si se corta) |
| `18_modelos_pesados.png` | MAE en el test combinado y por cohorte |
