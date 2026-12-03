"""
EXPERIMENTO: curvas de pacientes y de sondas con los modelos pesados (reloj epigenético).

Las curvas del pipeline (src/04_curva_sondas.py y src/06_curva_aprendizaje.py) se hicieron
con los modelos clásicos (ElasticNet, SVR, LightGBM, XGBoost). Como el modelo final pasó a
ser TabPFN v2, aquí se repiten con TabPFN v2 y RealMLP para responder:

  1. ¿Hacen falta más pacientes?  Curva de aprendizaje: fracciones crecientes del train.
  2. ¿Hacen falta más sondas?     MAE en validación cruzada según el número de sondas k.

Mismo protocolo que el pipeline, sin fuga:
  - Mismos 5 folds. En cada fold (y en cada fracción de la curva de aprendizaje) el ranking
    de sondas se calcula solo con los pacientes de entrenamiento usados.
  - Curva de aprendizaje: las mismas fracciones (0,15 a 1,0), con los mismos subconjuntos
    anidados (misma semilla por fold) y 500 sondas.
  - Curva de sondas: k = 10, 20, 50, 100, 200, 300, 500 y 1.000 (un subconjunto de los 15
    valores del pipeline, porque cada ajuste de TabPFN tarda minutos). Solo validación
    cruzada: el test no se usa.
  - Hiperparámetros fijos para todos los puntos de la curva:
      TabPFN v2 : valores por defecto (modelo final).
      RealMLP   : valores por defecto.

Cada punto se guarda al terminar: si se corta, al volver a ejecutar continúa.
Al final combina estos resultados con los de los modelos clásicos en una figura.

Uso:   python -X utf8 experimentos/curvas_modelos_pesados/curvas_modelos_pesados.py
Tiempo: unas horas en una GPU GTX 1660 (se usa CUDA si está disponible; en CPU, más de 10 h).
Salida: experimentos/curvas_modelos_pesados/resultados/
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
from config import (  # noqa: E402
    CARPETA_RESULTADOS_APRENDIZAJE,
    CARPETA_RESULTADOS_SONDAS,
    configurar_estilo_graficos,
    crear_carpeta,
)
from datos import (  # noqa: E402
    N_FOLDS,
    N_SONDAS_TOP,
    RANDOM_STATE,
    matriz_reales,
    preparar_particion,
    rankear_sondas,
    splits_sin_fuga,
)

warnings.filterwarnings("ignore")
import torch  # noqa: E402
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
FRACCIONES = [0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]   # iguales a src/06_curva_aprendizaje.py
K_VALORES = [10, 20, 50, 100, 200, 300, 500, 1000]
CARPETA = Path(__file__).resolve().parent
PRUEBA = "--prueba" in sys.argv   # prueba corta: 1 fold, 1 fracción, k = 10, solo RealMLP
if PRUEBA:
    FRACCIONES, K_VALORES = [0.15, 0.7, 1.0], [10, 500]
SALIDA = crear_carpeta(CARPETA / ("resultados_prueba" if PRUEBA else "resultados"))
CACHE = crear_carpeta(SALIDA / "puntos")


# ==============================================================================
# MODELOS
# ==============================================================================
def tabpfn():
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    modelo = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DISPOSITIVO, random_state=0)
    modelo.ignore_pretraining_limits = True  # más de 500 variables (k = 1.000)
    return modelo


def realmlp():
    from pytabkit import RealMLP_TD_Regressor
    return RealMLP_TD_Regressor(device=DISPOSITIVO, random_state=0, verbosity=0)


# Orden: el más rápido primero, para tener resultados pronto
MODELOS = {"RealMLP": realmlp, "TabPFN v2": tabpfn}
if PRUEBA:
    MODELOS = {"RealMLP": realmlp}
FOLDS = range(1) if PRUEBA else range(N_FOLDS)
print(f"Dispositivo: {DISPOSITIVO}" + (f" ({torch.cuda.get_device_name(0)})" if DISPOSITIVO == "cuda" else ""))


def ajustar(nombre, X_tr, y_tr, X_ev):
    """Entrena y devuelve las predicciones para cada matriz de X_ev."""
    modelo = MODELOS[nombre]().fit(X_tr, y_tr)
    return [np.ravel(modelo.predict(X)) for X in X_ev]


def punto(clave, funcion):
    """Calcula un punto de la curva o lo lee de disco si ya existe."""
    archivo = CACHE / f"{clave}.json"
    if archivo.exists():
        return json.loads(archivo.read_text(encoding="utf-8"))
    t = time.perf_counter()
    fila = funcion()
    fila["segundos"] = round(time.perf_counter() - t, 1)
    archivo.write_text(json.dumps(fila), encoding="utf-8")
    return fila


def slug(texto):
    return texto.replace(" ", "_").replace("(", "").replace(")", "")


# ==============================================================================
# DATOS
# ==============================================================================
print("1. Cargando pacientes reales y separando train / test...")
p = preparar_particion()
fold_reales = p.fold_reales_train
cv_splits = splits_sin_fuga(p)
y_train = p.edades[p.idx_train].astype(float)
print(f"   -> Train: {len(p.idx_train)} pacientes")

print("\n2. Ranking de sondas de cada fold (solo con su train)...")
rankings_fold = [rankear_sondas(p, p.idx_train[fold_reales != f]) for f in range(N_FOLDS)]
_sondas_subconjunto = {}


def sondas_subconjunto(f, frac, idx_sub):
    """Las 500 sondas de un subconjunto de la curva de aprendizaje (se calculan una vez para todos los modelos)."""
    if (f, frac) not in _sondas_subconjunto:
        _sondas_subconjunto[(f, frac)] = rankear_sondas(p, idx_sub)[:N_SONDAS_TOP]
    return _sondas_subconjunto[(f, frac)]

# ==============================================================================
# 3. CURVA DE APRENDIZAJE
# ==============================================================================
print("\n3. Curva de aprendizaje (fracciones crecientes de pacientes, 500 sondas)...")
filas_ca = []
for nombre in MODELOS:
    for f in FOLDS:
        idx_val = p.idx_train[fold_reales == f]
        orden = np.random.RandomState(RANDOM_STATE + f).permutation(p.idx_train[fold_reales != f])
        for frac in FRACCIONES:
            idx_sub = orden[:int(round(frac * len(orden)))]

            def calcular():
                columnas = sondas_subconjunto(f, frac, idx_sub)
                X = matriz_reales(p, columnas).astype(np.float32)
                y_sub, y_val = p.edades[idx_sub].astype(float), p.edades[idx_val].astype(float)
                pred_val, pred_tr = ajustar(nombre, X[idx_sub], y_sub, [X[idx_val], X[idx_sub]])
                return {"Fold": f, "Fraccion": frac, "N_pacientes": len(idx_sub), "Modelo": nombre,
                        "MAE_Val": float(np.mean(np.abs(pred_val - y_val))),
                        "MAE_Train": float(np.mean(np.abs(pred_tr - y_sub)))}

            fila = punto(f"aprendizaje_{slug(nombre)}_f{f + 1}_{frac}", calcular)
            filas_ca.append(fila)
            print(f"   -> {nombre:<16} fold {f + 1} | {fila['N_pacientes']:>4} pacientes | "
                  f"MAE val {fila['MAE_Val']:.2f} | train {fila['MAE_Train']:.2f} ({fila['segundos']:.0f} s)", flush=True)

df_ca = (pd.DataFrame(filas_ca).groupby(["Modelo", "Fraccion"], sort=False)
         .agg(N_pacientes=("N_pacientes", "mean"), MAE_Val=("MAE_Val", "mean"),
              MAE_Val_SE=("MAE_Val", lambda x: x.std(ddof=1) / np.sqrt(len(x))), MAE_Train=("MAE_Train", "mean"))
         .reset_index())
df_ca.to_csv(SALIDA / "curva_aprendizaje_pesados.csv", index=False)


def ley_potencia(n, a, b, c):
    return a * np.power(n, -b) + c


def ajustar_ley_potencia(n, mae):
    try:
        params, _ = curve_fit(ley_potencia, n, mae, p0=(mae[0] * np.sqrt(n[0]), 0.5, mae.min() * 0.8),
                              bounds=([0, 0.01, 0], [np.inf, 3.0, mae.min()]), maxfev=20000)
        return params
    except (RuntimeError, ValueError):
        return None


# Diagnóstico para todos los modelos (clásicos del pipeline + pesados), con el mismo cálculo
df_clasicos_ca = pd.read_csv(Path(CARPETA_RESULTADOS_APRENDIZAJE) / "curva_aprendizaje.csv")
df_todos_ca = pd.concat([df_clasicos_ca, df_ca], ignore_index=True)
diagnostico, ajustes = [], {}
for nombre, d in df_todos_ca.groupby("Modelo", sort=False):
    n, mae = d["N_pacientes"].values, d["MAE_Val"].values
    params = ajustar_ley_potencia(n, mae)
    ajustes[nombre] = params
    i07 = FRACCIONES.index(0.7)
    diagnostico.append({
        "Modelo": nombre, "N_pacientes_max": int(n[-1]),
        "MAE_Val_actual": round(mae[-1], 2), "MAE_Train_actual": round(d["MAE_Train"].values[-1], 2),
        "Brecha_Val_Train": round(mae[-1] - d["MAE_Train"].values[-1], 2),
        "Ganancia_por_100_pacientes": round((mae[i07] - mae[-1]) / (n[-1] - n[i07]) * 100, 2),
        "Ganancia_estimada_x2_datos": round(ley_potencia(n[-1], *params) - ley_potencia(2 * n[-1], *params), 2)
        if params is not None else np.nan,
        "MAE_minimo_estimado": round(params[2], 2) if params is not None else np.nan})
df_diag = pd.DataFrame(diagnostico)
df_diag.to_csv(SALIDA / "diagnostico_datos_todos.csv", index=False)
print("\n" + df_diag.to_string(index=False))

# ==============================================================================
# 4. CURVA DE SONDAS
# ==============================================================================
print("\n4. Curva de sondas (MAE en validación cruzada según k)...")
filas_k = []
for nombre in MODELOS:
    for k in K_VALORES:
        errores = []
        for f in FOLDS:
            pos_tr, pos_val = cv_splits[f]

            def calcular():
                X = matriz_reales(p, rankings_fold[f][:k])[p.idx_train].astype(np.float32)
                (pred,) = ajustar(nombre, X[pos_tr], y_train[pos_tr], [X[pos_val]])
                return {"Modelo": nombre, "k": k, "Fold": f, "MAE": float(np.mean(np.abs(pred - y_train[pos_val])))}

            fila = punto(f"sondas_{slug(nombre)}_k{k}_f{f + 1}", calcular)
            errores.append(fila["MAE"])
        filas_k.append({"k": k, "Modelo": nombre, "MAE_CV": np.mean(errores),
                        "MAE_CV_SE": np.std(errores, ddof=1) / np.sqrt(len(errores)) if len(errores) > 1 else 0.0})
        print(f"   -> {nombre:<16} k = {k:>4} | MAE CV {np.mean(errores):.2f} años", flush=True)
df_k = pd.DataFrame(filas_k)
df_k.to_csv(SALIDA / "curva_sondas_pesados.csv", index=False)

# Elección de k con la misma regla del pipeline (mínimo y regla de 1 error estándar)
df_clasicos_k = pd.read_csv(Path(CARPETA_RESULTADOS_SONDAS) / "curva_sondas.csv")
df_todos_k = pd.concat([df_clasicos_k[["k", "Modelo", "MAE_CV", "MAE_CV_SE"]], df_k], ignore_index=True)
resumen = []
for nombre, d in df_todos_k.groupby("Modelo", sort=False):
    fmin = d.loc[d["MAE_CV"].idxmin()]
    f1se = d[d["MAE_CV"] <= fmin["MAE_CV"] + fmin["MAE_CV_SE"]].sort_values("k").iloc[0]
    f500 = d[d["k"] == 500].iloc[0]
    resumen.append({"Modelo": nombre, "k_min_CV": int(fmin["k"]), "MAE_CV_min": round(fmin["MAE_CV"], 3),
                    "k_regla_1SE": int(f1se["k"]), "MAE_CV_k500": round(f500["MAE_CV"], 3),
                    "dif_k500_vs_min": round(f500["MAE_CV"] - fmin["MAE_CV"], 3)})
df_res_k = pd.DataFrame(resumen).sort_values("MAE_CV_min")
df_res_k.to_csv(SALIDA / "resumen_sondas_todos.csv", index=False)
print("\n" + df_res_k.to_string(index=False))

# ==============================================================================
# 5. FIGURA: TODOS LOS MODELOS EN LAS DOS CURVAS
# ==============================================================================
configurar_estilo_graficos()
COLORES = {"ElasticNet": "#4c72b0", "SVR (RBF)": "#dd8452", "LightGBM": "#55a868", "XGBoost": "#8172b3",
           "TabPFN v2": "#c44e52", "RealMLP": "#da8bc3"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
for nombre, d in df_todos_ca.groupby("Modelo", sort=False):
    pesado = nombre in MODELOS
    ax1.plot(d["N_pacientes"], d["MAE_Val"], "-o", color=COLORES.get(nombre, "gray"), lw=2.4 if pesado else 1.4,
             ms=5, alpha=1 if pesado else 0.6, label=nombre)
ax1.set_xlabel("Pacientes de entrenamiento")
ax1.set_ylabel("MAE de validación (años)")
ax1.set_title("¿Hacen falta más pacientes? (500 sondas, 5 folds)", fontweight="bold")
ax1.legend(fontsize=9)
for nombre, d in df_todos_k.groupby("Modelo", sort=False):
    pesado = nombre in MODELOS
    ax2.plot(d["k"], d["MAE_CV"], "-o", color=COLORES.get(nombre, "gray"), lw=2.4 if pesado else 1.4,
             ms=5, alpha=1 if pesado else 0.6, label=nombre)
ax2.axvline(500, color="gray", ls="--", lw=1.2)
ax2.set_xscale("log")
ax2.set_xticks(K_VALORES)
ax2.set_xticklabels([str(k) for k in K_VALORES])
ax2.set_xlabel("Número de sondas (escala logarítmica)")
ax2.set_ylabel("MAE en validación cruzada (años)")
ax2.set_title("¿Hacen falta más sondas? (5 folds)", fontweight="bold")
fig.suptitle("Reloj epigenético: curvas de pacientes y de sondas con modelos clásicos y pesados",
             fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(SALIDA / "20_curvas_modelos_pesados.png", dpi=300, bbox_inches="tight")
print(f"\nResultados en: {SALIDA}")
