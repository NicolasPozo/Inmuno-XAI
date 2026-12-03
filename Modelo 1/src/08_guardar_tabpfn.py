"""
PASO 8 - Entrena TabPFN v2 (el modelo final del reloj epigenético) y lo guarda.

Reproduce el TabPFN v2 de 05_entrenamiento.py (misma partición, mismas 500 sondas,
valores por defecto y semilla) y además calcula sus predicciones fuera de pliegue.
Se eligió frente a ElasticNet en experimentos/modelos_pesados/ (test: 2,85 frente a
3,13 años; diferencia −0,29, IC 95 % −0,47 a −0,10).

Salida  : modelos/
          - tabpfn_reloj_epigenetico.joblib  (modelo + todo lo necesario para predecir)
          - particion_pacientes_tabpfn.csv   (ID de cada paciente, train/test y predicción)

Contenido del .joblib (diccionario):
  modelo               TabPFNRegressor v2 ajustado con los 1.038 pacientes de train
  columnas             Orden exacto de las 501 variables de entrada (500 sondas + 'Sexo_M')
  medianas_imputacion  Mediana de cada sonda en el train fusionado (para rellenar NaN)
  metricas_test, metricas_cv, segundos_por_paciente, datasets, n_train, n_test,
  random_state, version_tabpfn, version_sklearn

Ojo: TabPFN no aprende pesos propios; guarda los pacientes de train y los usa como
contexto en cada predicción. Por eso el archivo contiene los valores beta de los 1.038
pacientes de train (datos públicos de GEO) y cada predicción tarda segundos en CPU.

Uso con pacientes nuevos (igual que el ElasticNet de 07_guardar_elasticnet.py):
    import joblib, numpy as np
    paquete = joblib.load("modelos/tabpfn_reloj_epigenetico.joblib")
    X = (betas.reindex(columns=paquete['columnas'][:-1])
              .fillna(paquete['medianas_imputacion'])
              .assign(Sexo_M=(np.asarray(sexo) == 'M').astype(float)))
    edad_predicha = paquete['modelo'].predict(X[paquete['columnas']].values.astype(np.float32))

Tiempo: ~30 min en CPU (5 folds + modelo final, ~5 min cada uno).
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats

from config import CARPETA_MODELOS, crear_carpeta
from datos import (
    N_SONDAS_TOP,
    RANDOM_STATE,
    matriz_reales,
    preparar_particion,
    rankear_sondas,
    splits_sin_fuga,
)

carpeta_salida = crear_carpeta(CARPETA_MODELOS)
ARCHIVO_MODELO = os.path.join(carpeta_salida, "tabpfn_reloj_epigenetico.joblib")
ARCHIVO_PARTICION = os.path.join(carpeta_salida, "particion_pacientes_tabpfn.csv")


def tabpfn_v2():
    """TabPFN v2 con sus valores por defecto (igual que en 05_entrenamiento.py)."""
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    modelo = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=0)
    modelo.ignore_pretraining_limits = True  # 501 variables: una más que el límite de pre-entrenamiento (500)
    return modelo


def metricas(y, pred):
    e = pred - y
    return {'N': len(y), 'MAE': round(float(np.mean(np.abs(e))), 3), 'RMSE': round(float(np.sqrt(np.mean(e ** 2))), 3),
            'R2': round(float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), 4),
            'r': round(float(stats.pearsonr(y, pred)[0]), 4), 'acierto_5a_%': round(float(100 * np.mean(np.abs(e) <= 5)), 1)}


# ==============================================================================
# 1. PARTICIÓN, SONDAS Y MATRICES (idéntico a 05_entrenamiento.py)
# ==============================================================================
print("1. Cargando pacientes reales y separando train / test...")
p = preparar_particion()
print(f"   -> Train: {len(p.idx_train)} | Test: {len(p.idx_test)}")

print(f"\n2. Seleccionando las {N_SONDAS_TOP} sondas más correlacionadas con la edad (solo train)...")
top_features = rankear_sondas(p, p.idx_train)[:N_SONDAS_TOP]
columnas = p.sondas[top_features].tolist() + ['Sexo_M']
X_todos = matriz_reales(p, top_features).astype(np.float32)
X_train, X_test = X_todos[p.idx_train], X_todos[p.idx_test]
y_train, y_test = p.edades[p.idx_train].astype(float), p.edades[p.idx_test].astype(float)
cv_splits = splits_sin_fuga(p)

# ==============================================================================
# 2. MODELO FINAL Y TEST
# ==============================================================================
print("\n3. Ajustando TabPFN v2 con los 1.038 pacientes de train y prediciendo el test...")
t_inicio = time.perf_counter()
modelo = tabpfn_v2().fit(X_train, y_train)
pred_test = np.ravel(modelo.predict(X_test))
segundos_por_paciente = (time.perf_counter() - t_inicio) / len(y_test)
lote_test = p.lote[p.idx_test]
metricas_test = {'Combinado': metricas(y_test, pred_test)}
for i, nombre_ds in enumerate(p.nombres_lote):
    m = lote_test == i
    metricas_test[nombre_ds] = metricas(y_test[m], pred_test[m])
for nombre_test, m in metricas_test.items():
    print(f"   -> {nombre_test:<9} N = {m['N']:>3} | MAE = {m['MAE']:.2f} años | R² = {m['R2']:.3f}")
print(f"   -> {segundos_por_paciente:.2f} s por paciente de test (ajuste + predicción en CPU)")

# ==============================================================================
# 3. PREDICCIONES FUERA DE PLIEGUE PARA TRAIN (ranking de sondas por fold, sin fuga)
# ==============================================================================
print(f"\n4. Predicciones fuera de pliegue para train ({len(cv_splits)} folds)...")
pred_oof = np.empty(len(p.idx_train))
for k, (pos_tr, pos_val) in enumerate(cv_splits):
    t = time.perf_counter()
    sondas_fold = rankear_sondas(p, p.idx_train[pos_tr])[:N_SONDAS_TOP]
    X_fold = matriz_reales(p, sondas_fold)[p.idx_train].astype(np.float32)
    pred_oof[pos_val] = np.ravel(tabpfn_v2().fit(X_fold[pos_tr], y_train[pos_tr]).predict(X_fold[pos_val]))
    print(f"   -> Fold {k + 1}: MAE = {np.mean(np.abs(pred_oof[pos_val] - y_train[pos_val])):.2f} años "
          f"({time.perf_counter() - t:.0f} s)")
metricas_cv = metricas(y_train, pred_oof)
print(f"   -> MAE fuera de pliegue (train): {metricas_cv['MAE']:.2f} años")

# ==============================================================================
# 4. GUARDADO
# ==============================================================================
import tabpfn  # noqa: E402  (solo para registrar la versión)
medianas = np.median(p.matriz[np.ix_(p.idx_train, top_features)], axis=0)
paquete = {
    'modelo': modelo,
    'columnas': columnas,
    'medianas_imputacion': pd.Series(medianas, index=columnas[:-1]),
    'metricas_test': metricas_test,
    'metricas_cv': metricas_cv,
    'segundos_por_paciente': round(segundos_por_paciente, 3),
    'datasets': p.nombres_lote,
    'n_train': len(p.idx_train),
    'n_test': len(p.idx_test),
    'random_state': RANDOM_STATE,
    'version_tabpfn': tabpfn.__version__,
    'version_sklearn': sklearn.__version__,
}
joblib.dump(paquete, ARCHIVO_MODELO, compress=3)

idx_todos = np.concatenate([p.idx_train, p.idx_test])
pd.DataFrame({
    'ID_Paciente': p.ids[idx_todos],
    'Dataset': np.array(p.nombres_lote)[p.lote[idx_todos]],
    'Edad': p.edades[idx_todos],
    'Sexo': p.sexos[idx_todos],
    'Conjunto': ['train'] * len(p.idx_train) + ['test'] * len(p.idx_test),
    'Fold': p.fold_paciente[idx_todos],
    'Prediccion_TabPFN': np.round(np.concatenate([pred_oof, pred_test]), 3),
    'Tipo_Prediccion': ['fuera_de_pliegue'] * len(p.idx_train) + ['modelo_final'] * len(p.idx_test),
}).to_csv(ARCHIVO_PARTICION, index=False)

# Verificación: el modelo cargado desde disco predice lo mismo (con 20 pacientes, para no tardar)
recargado = joblib.load(ARCHIVO_MODELO)
muestra = np.arange(20)
assert np.allclose(np.ravel(recargado['modelo'].predict(X_test[muestra])), pred_test[muestra], atol=0.05), \
    "El modelo guardado no reproduce las predicciones"

print(f"\nModelo guardado en   : {ARCHIVO_MODELO} ({os.path.getsize(ARCHIVO_MODELO) / 1e6:.1f} MB)")
print(f"Partición guardada en: {ARCHIVO_PARTICION}")
