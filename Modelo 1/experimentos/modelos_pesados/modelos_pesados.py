"""
EXPERIMENTO: ¿mejora el reloj epigenético con modelos de ML más pesados?

Compara el modelo final (ElasticNet) con modelos más flexibles, en las mismas condiciones:
  - TabPFN v2 : transformer pre-entrenado para tablas (el modelo final del reloj inmunológico)
  - TabM      : ensamble eficiente de redes neuronales para tablas (pytabkit)
  - RealMLP   : red neuronal con preprocesamiento y valores por defecto afinados (pytabkit)
  - ElasticNet + TabPFN : promedio 50/50 y promedio con el peso elegido en la validación cruzada

Mismas reglas sin fuga que el pipeline (src/datos.py):
  - Misma partición train/test (Hannum + GSE87571), misma imputación y mismos 5 folds.
  - Validación cruzada: en cada fold, las 500 sondas se eligen solo con los pacientes de
    entrenamiento de ese fold. Las predicciones fuera de pliegue sirven además para elegir
    el peso del ensamble (solo con train).
  - Test: las 500 sondas del modelo final (elegidas con todo el train), entrenando con los
    1.038 pacientes de train. El test se usa una sola vez, para evaluar.
  - ElasticNet usa los hiperparámetros del modelo final (alpha = 0,1; l1_ratio = 0,3).
    Los modelos pesados usan sus valores por defecto (no se afinan con el test).
  - Comparación con ElasticNet en el test: bootstrap pareado (10.000 remuestreos dentro de
    cada cohorte) de la diferencia de MAE, con IC 95 %.

No modifica nada del pipeline: solo lee las cachés de Datasets/.
Las predicciones de cada modelo se guardan a medida que terminan, así que si se corta se
puede volver a ejecutar y continúa desde donde quedó.

Uso:
  python -X utf8 experimentos/modelos_pesados/modelos_pesados.py            (completo, ~1 h en CPU)
  python -X utf8 experimentos/modelos_pesados/modelos_pesados.py --rapido   (prueba: 1 fold, 300 pacientes)
Salida: experimentos/modelos_pesados/resultados/  (o resultados_rapido/)
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from config import configurar_estilo_graficos, crear_carpeta  # noqa: E402
from datos import (  # noqa: E402
    N_SONDAS_TOP,
    RANDOM_STATE,
    matriz_reales,
    preparar_particion,
    rankear_sondas,
    splits_sin_fuga,
)

warnings.filterwarnings("ignore")
RAPIDO = "--rapido" in sys.argv
N_RAPIDO = 300            # pacientes de entrenamiento en la prueba rápida
N_BOOTSTRAP = 10000
CARPETA = Path(__file__).resolve().parent
SALIDA = crear_carpeta(CARPETA / ("resultados_rapido" if RAPIDO else "resultados"))
CACHE = crear_carpeta(SALIDA / "predicciones_por_modelo")

# ==============================================================================
# MODELOS
# ==============================================================================
def elasticnet():
    return Pipeline([("scaler", StandardScaler()),
                     ("model", ElasticNet(alpha=0.1, l1_ratio=0.3, max_iter=2000, random_state=RANDOM_STATE))])


def tabpfn():
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    modelo = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=0)
    modelo.ignore_pretraining_limits = True  # 501 variables: una más que el límite de pre-entrenamiento (500)
    return modelo


def tabm():
    from pytabkit import TabM_D_Regressor
    return TabM_D_Regressor(device="cpu", random_state=0, verbosity=0)


def realmlp():
    from pytabkit import RealMLP_TD_Regressor
    return RealMLP_TD_Regressor(device="cpu", random_state=0, verbosity=0)


MODELOS = {"ElasticNet": elasticnet, "TabPFN v2": tabpfn, "TabM": tabm, "RealMLP": realmlp}
ENSAMBLES = ["ElasticNet + TabPFN (50/50)", "ElasticNet + TabPFN (peso CV)"]

# ==============================================================================
# DATOS
# ==============================================================================
print("1. Cargando pacientes reales y separando train / test...")
p = preparar_particion()
y_train, y_test = p.edades[p.idx_train].astype(float), p.edades[p.idx_test].astype(float)
lote_test = p.lote[p.idx_test]
cv_splits = splits_sin_fuga(p)
if RAPIDO:
    rng = np.random.default_rng(RANDOM_STATE)
    cv_splits = [(np.sort(rng.choice(cv_splits[0][0], N_RAPIDO, replace=False)), cv_splits[0][1])]
    filas_train_test = np.sort(rng.choice(len(p.idx_train), N_RAPIDO, replace=False))
else:
    filas_train_test = np.arange(len(p.idx_train))
print(f"   -> Train: {len(p.idx_train)} | Test: {len(p.idx_test)} | Folds: {len(cv_splits)}"
      + (" | PRUEBA RÁPIDA" if RAPIDO else ""))

print(f"\n2. Eligiendo las {N_SONDAS_TOP} sondas en cada fold y con todo el train (solo train)...")
t0 = time.perf_counter()
X_folds = []
for pos_tr, _ in cv_splits:
    sondas = rankear_sondas(p, p.idx_train[pos_tr])[:N_SONDAS_TOP]
    X_folds.append(matriz_reales(p, sondas)[p.idx_train].astype(np.float32))
sondas_final = rankear_sondas(p, p.idx_train)[:N_SONDAS_TOP]
X_final = matriz_reales(p, sondas_final).astype(np.float32)
X_tr_final, X_te_final = X_final[p.idx_train][filas_train_test], X_final[p.idx_test]
y_tr_final = y_train[filas_train_test]
print(f"   -> Listo ({time.perf_counter() - t0:.0f} s)")

# ==============================================================================
# ENTRENAMIENTO (con caché por modelo)
# ==============================================================================
def entrenar(nombre):
    archivo = CACHE / f"{nombre.replace(' ', '_')}.npz"
    if archivo.exists():
        g = np.load(archivo)
        print(f"   -> {nombre}: ya calculado (se lee de {archivo.name})")
        return g["oof"], g["test"], g["tiempos_cv"], float(g["tiempo_test"])
    print(f"   -> {nombre}...")
    oof = np.full(len(y_train), np.nan)
    tiempos_cv = []
    for k, (pos_tr, pos_val) in enumerate(cv_splits):
        t = time.perf_counter()
        modelo = MODELOS[nombre]()
        modelo.fit(X_folds[k][pos_tr], y_train[pos_tr])
        oof[pos_val] = np.ravel(modelo.predict(X_folds[k][pos_val]))
        tiempos_cv.append(time.perf_counter() - t)
        print(f"      * Fold {k + 1}: MAE {np.mean(np.abs(oof[pos_val] - y_train[pos_val])):.2f} años ({tiempos_cv[-1]:.0f} s)")
    t = time.perf_counter()
    modelo = MODELOS[nombre]()
    modelo.fit(X_tr_final, y_tr_final)
    pred_test = np.ravel(modelo.predict(X_te_final))
    tiempo_test = time.perf_counter() - t
    print(f"      * Test: MAE {np.mean(np.abs(pred_test - y_test)):.2f} años (entrenamiento final {tiempo_test:.0f} s)")
    np.savez(archivo, oof=oof, test=pred_test, tiempos_cv=np.array(tiempos_cv), tiempo_test=tiempo_test)
    return oof, pred_test, np.array(tiempos_cv), tiempo_test


print("\n3. Entrenando y evaluando cada modelo...")
oof, pred, tiempos = {}, {}, {}
for nombre in MODELOS:
    oof[nombre], pred[nombre], t_cv, t_test = entrenar(nombre)
    tiempos[nombre] = {"tiempo_cv_por_fold_s": float(np.mean(t_cv)), "tiempo_entrenamiento_final_s": t_test}

# Ensambles: no se entrenan; combinan las predicciones. El peso se elige con la CV (solo train).
con_oof = ~np.isnan(oof["ElasticNet"])
pesos = np.round(np.arange(0, 1.0001, 0.05), 2)
mae_peso = [np.mean(np.abs(w * oof["ElasticNet"][con_oof] + (1 - w) * oof["TabPFN v2"][con_oof] - y_train[con_oof]))
            for w in pesos]
w_cv = float(pesos[int(np.argmin(mae_peso))])
print(f"   -> Peso de ElasticNet elegido en la CV para el ensamble: {w_cv:.2f}")
for nombre, w in ((ENSAMBLES[0], 0.5), (ENSAMBLES[1], w_cv)):
    oof[nombre] = w * oof["ElasticNet"] + (1 - w) * oof["TabPFN v2"]
    pred[nombre] = w * pred["ElasticNet"] + (1 - w) * pred["TabPFN v2"]
    tiempos[nombre] = {k: tiempos["ElasticNet"][k] + tiempos["TabPFN v2"][k] for k in tiempos["ElasticNet"]}
nombres = list(MODELOS) + ENSAMBLES

# ==============================================================================
# MÉTRICAS
# ==============================================================================
def metricas(y, yp):
    e = yp - y
    return {"N": len(y), "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "r": stats.pearsonr(y, yp)[0],
            "acierto_5a_%": 100 * np.mean(np.abs(e) <= 5)}


filas_cv, filas_test = [], []
for n in nombres:
    mae_folds = [np.mean(np.abs(oof[n][v] - y_train[v])) for _, v in cv_splits]
    filas_cv.append({"modelo": n, **metricas(y_train[con_oof], oof[n][con_oof]),
                     "MAE_sd_folds": np.std(mae_folds), **tiempos[n]})
    filas_test.append({"modelo": n, "test": "Combinado", **metricas(y_test, pred[n])})
    for i, ds in enumerate(p.nombres_lote):
        m = lote_test == i
        filas_test.append({"modelo": n, "test": ds, **metricas(y_test[m], pred[n][m])})
df_cv = pd.DataFrame(filas_cv).round(3)
df_test = pd.DataFrame(filas_test).round(3)

# Bootstrap pareado frente a ElasticNet (test), remuestreando dentro de cada cohorte
rng = np.random.default_rng(RANDOM_STATE)
grupos = [np.where(lote_test == i)[0] for i in range(len(p.nombres_lote))]
indices = np.stack([np.concatenate([rng.choice(g, len(g), replace=True) for g in grupos]) for _ in range(N_BOOTSTRAP)])
err_en = np.abs(pred["ElasticNet"] - y_test)
filas_comp = []
for n in nombres[1:]:
    dif = np.abs(pred[n] - y_test) - err_en          # negativo = mejor que ElasticNet
    boot = dif[indices].mean(axis=1)
    filas_comp.append({"modelo": n, "dif_MAE_vs_ElasticNet": dif.mean(),
                       "IC95_bajo": np.percentile(boot, 2.5), "IC95_alto": np.percentile(boot, 97.5),
                       "prob_mejor_que_ElasticNet_%": 100 * np.mean(boot < 0),
                       "significativo": bool(np.percentile(boot, 97.5) < 0 or np.percentile(boot, 2.5) > 0)})
df_comp = pd.DataFrame(filas_comp).round(3)

df_cv.to_csv(SALIDA / "metricas_cv.csv", index=False)
df_test.to_csv(SALIDA / "metricas_test.csv", index=False)
df_comp.to_csv(SALIDA / "comparacion_vs_elasticnet.csv", index=False)
pd.DataFrame({"ID_Paciente": p.ids[p.idx_train], "Edad": y_train, **{n: oof[n] for n in nombres}}).round(3) \
    .to_csv(SALIDA / "predicciones_cv.csv", index=False)
pd.DataFrame({"ID_Paciente": p.ids[p.idx_test], "Dataset": np.array(p.nombres_lote)[lote_test], "Edad": y_test,
              **{n: pred[n] for n in nombres}}).round(3).to_csv(SALIDA / "predicciones_test.csv", index=False)

pd.set_option("display.width", 200)
print("\n" + "=" * 100)
print("VALIDACIÓN CRUZADA (fuera de pliegue, train)")
print("=" * 100)
print(df_cv.to_string(index=False))
print("\nTEST")
print(df_test.pivot(index="modelo", columns="test", values="MAE").loc[nombres, ["Combinado", *p.nombres_lote]].to_string())
print("\nCOMPARACIÓN CON ELASTICNET EN EL TEST (negativo = mejor que ElasticNet)")
print(df_comp.to_string(index=False))

# ==============================================================================
# GRÁFICO
# ==============================================================================
configurar_estilo_graficos()
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
tests = [("Combinado", "Test combinado"), *[(ds, f"Test {ds}") for ds in p.nombres_lote]]
orden = df_test[df_test.test == "Combinado"].sort_values("MAE")["modelo"].tolist()
for ax, (clave, titulo) in zip(axes, tests):
    sub = df_test[df_test.test == clave].set_index("modelo").loc[orden]
    colores = ["#4c72b0" if n == "ElasticNet" else "#c44e52" if n.startswith("ElasticNet +") else "#8c8c8c" for n in orden]
    ax.barh(orden, sub["MAE"], color=colores, edgecolor="k")
    for i, v in enumerate(sub["MAE"]):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=10)
    ax.axvline(sub.loc["ElasticNet", "MAE"], color="#4c72b0", ls="--", lw=1)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("MAE (años)")
    ax.invert_yaxis()
plt.suptitle("Reloj epigenético: ElasticNet frente a modelos más pesados (mismas 500 sondas y partición)",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(SALIDA / "18_modelos_pesados.png", bbox_inches="tight", dpi=300)
print(f"\nResultados guardados en: {SALIDA}")
