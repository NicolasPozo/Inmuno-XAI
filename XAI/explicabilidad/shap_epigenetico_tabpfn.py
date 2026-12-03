# ==============================================================================
# SHAP DEL NUEVO RELOJ EPIGENÉTICO (TabPFN v2, 500 sondas CpG + sexo)
#
#   python -X utf8 explicabilidad/shap_epigenetico_tabpfn.py      (unas 2 horas en CPU)
#
# El reloj epigenético pasó de ElasticNet a TabPFN v2 (Modelo 1/src/08_guardar_tabpfn.py).
# Su explicación deja de ser exacta y se estima con un método agnóstico al modelo.
#
# Por qué permutaciones y no KernelSHAP:
#   Con 501 variables, KernelSHAP con 1.024 combinaciones resultó muy ruidoso: al
#   repetirlo con otra semilla, las 10 sondas principales de un paciente coincidían
#   solo en 3 (resultados guardados en *_kernel.csv). Esto ocurre porque las
#   combinaciones de una sola variable concentran solo ~15 % del peso de Shapley y
#   el resto queda en unas pocas combinaciones al azar.
#   Aquí se usa el muestreo por permutaciones antitéticas (como shap.PermutationExplainer):
#     - se elige un orden al azar de las 501 variables;
#     - ida: desde la referencia se cambia una variable a la vez al valor del paciente;
#     - vuelta: desde el paciente se devuelve una variable a la vez a la referencia;
#     - el aporte de cada variable es el promedio de lo que mueve la predicción en
#       la ida y en la vuelta.
#   Cuesta lo mismo (~1.000 filas por paciente) y, si el modelo es casi aditivo,
#   cada aporte queda casi exacto. La suma base + aportes = edad predicha es exacta.
#
#   - Referencia: un paciente con las 501 variables en la mediana del train.
#   - Costo (6 núcleos, sin GPU, modelo en modo fit_with_cache): ~10 s fijos por
#     llamada + 0,19 s por fila, unos 3,3 minutos por paciente. Los 347 pacientes de
#     test tomarían unas 19 horas; se explica una muestra de 29 (3 por cohorte y
#     grupo de edad).
#   - Estabilidad: los 2 primeros pacientes se repiten con otro orden al azar.
#
# El script guarda el avance: si se corta, al repetirlo sigue.
#
# Escribe (datos públicos de GEO):
#   resultados/explicabilidad/shap_epigenetico_tabpfn_muestra.csv
#   resultados/explicabilidad/shap_epigenetico_tabpfn_precision.csv
# ==============================================================================

import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone

warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count())

XAI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITULO = os.path.dirname(XAI)
M1 = os.path.join(TITULO, "Modelo 1")
RESULTADOS = os.path.join(XAI, "resultados", "explicabilidad")
sys.path.insert(0, os.path.join(M1, "src"))
os.chdir(M1)  # datos.py usa rutas relativas a Modelo 1
from datos import N_SONDAS_TOP, matriz_reales, preparar_particion, rankear_sondas  # noqa: E402

POR_ESTRATO = 3
BORDES, GRUPOS = [0, 30, 45, 60, 75, 200], ["<30", "30-44", "45-59", "60-74", "75+"]
SALIDA = os.path.join(RESULTADOS, "shap_epigenetico_tabpfn_muestra.csv")
PRECISION = os.path.join(RESULTADOS, "shap_epigenetico_tabpfn_precision.csv")
T0 = time.time()
log = lambda m: print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def shap_permutacion(predecir, x, referencia, semilla):
    """Valores de Shapley por una permutación antitética (ida y vuelta). Devuelve (base, aportes)."""
    m = len(x)
    orden = np.random.default_rng(semilla).permutation(m)
    ida = np.repeat(referencia[None, :], m + 1, axis=0)
    vuelta = np.repeat(x[None, :], m + 1, axis=0)
    for k, j in enumerate(orden, start=1):
        ida[k:, j] = x[j]
        vuelta[k:, j] = referencia[j]
    f = predecir(np.vstack([ida, vuelta[1:-1]]))           # ida tiene r ... x; vuelta sin repetir x ni r
    f_ida = f[:m + 1]
    f_vuelta = np.concatenate([[f_ida[-1]], f[m + 1:], [f_ida[0]]])
    aportes = np.zeros(m)
    aportes[orden] = 0.5 * (np.diff(f_ida) + (f_vuelta[:-1] - f_vuelta[1:]))
    return float(f_ida[0]), aportes


# ------------------------------------------------------------------------------
# 1. Datos y modelo (misma partición y sondas que 08_guardar_tabpfn.py)
# ------------------------------------------------------------------------------
paquete = joblib.load(os.path.join(M1, "modelos", "tabpfn_reloj_epigenetico.joblib"))
p = preparar_particion()
top = rankear_sondas(p, p.idx_train)[:N_SONDAS_TOP]
columnas = p.sondas[top].tolist() + ["Sexo_M"]
assert columnas == list(paquete["columnas"]), "Las sondas no coinciden con las del modelo guardado"
X = matriz_reales(p, top).astype(np.float32)
X_train, X_test = X[p.idx_train], X[p.idx_test]
y_train = p.edades[p.idx_train].astype(np.float32)
ids_test = np.asarray(p.ids)[p.idx_test]
edad_test = p.edades[p.idx_test].astype(float)
cohorte_test = np.asarray(p.nombres_lote)[p.lote[p.idx_test]]
referencia = np.median(X_train, axis=0).astype(np.float32)

log("Preparando TabPFN con caché (unos 4 minutos)...")
modelo = clone(paquete["modelo"]).set_params(fit_mode="fit_with_cache")
modelo.fit(X_train, y_train)
predecir = lambda Z: np.ravel(modelo.predict(np.asarray(Z, dtype=np.float32)))

# ------------------------------------------------------------------------------
# 2. Muestra estratificada: 3 pacientes por cohorte y grupo de edad
# ------------------------------------------------------------------------------
rng = np.random.default_rng(0)
grupo = pd.cut(edad_test, BORDES, right=False, labels=GRUPOS).astype(str)
elegidos = []
for c in sorted(set(cohorte_test)):
    for g in GRUPOS:
        pos = np.where((cohorte_test == c) & (grupo == g))[0]
        elegidos += sorted(rng.choice(pos, size=min(POR_ESTRATO, len(pos)), replace=False).tolist())
log(f"Muestra: {len(elegidos)} pacientes de test")

guardadas = pd.read_csv(os.path.join(M1, "modelos", "particion_pacientes_tabpfn.csv")).set_index("ID_Paciente")
pred = predecir(X_test[elegidos])
dif = np.abs(pred - guardadas.loc[ids_test[elegidos], "Prediccion_TabPFN"].values).max()
log(f"Diferencia máxima con las predicciones guardadas del modelo final: {dif:.4f} años")
assert dif < 0.02, "El modelo con caché no reproduce las predicciones guardadas"

# ------------------------------------------------------------------------------
# 3. Estabilidad primero (2 pacientes con dos órdenes distintos), luego la muestra
# ------------------------------------------------------------------------------
if not os.path.exists(PRECISION):
    filas = []
    for i in elegidos[:2]:
        t = time.time()
        _, a = shap_permutacion(predecir, X_test[i], referencia, semilla=int(i))
        _, b = shap_permutacion(predecir, X_test[i], referencia, semilla=int(i) + 1000)
        top10 = np.argsort(-np.abs(a))[:10]
        filas.append({"id": ids_test[i], "comparacion": "permutación: orden distinto",
                      "error_medio_por_variable": np.abs(a - b).mean(), "error_maximo": np.abs(a - b).max(),
                      "error_medio_top10": np.abs(a - b)[top10].mean(),
                      "aporte_medio_abs": np.abs(a).mean(),
                      "spearman": pd.Series(a).corr(pd.Series(b), method="spearman"),
                      "top10_en_comun": len(set(top10) & set(np.argsort(-np.abs(b))[:10]))})
        log(f"Estabilidad {ids_test[i]}: error medio {filas[-1]['error_medio_por_variable']:.4f} años por variable, "
            f"top 10 en común {filas[-1]['top10_en_comun']}, Spearman {filas[-1]['spearman']:.3f} ({time.time() - t:.0f} s)")
    pd.DataFrame(filas).round(4).to_csv(PRECISION, index=False)

hechos = set(pd.read_csv(SALIDA)["id"]) if os.path.exists(SALIDA) else set()
for k, i in enumerate(elegidos):
    if ids_test[i] in hechos:
        continue
    t = time.time()
    base, v = shap_permutacion(predecir, X_test[i], referencia, semilla=int(i))
    fila = pd.DataFrame([[ids_test[i], cohorte_test[i], edad_test[i], pred[k], base, *v]],
                        columns=["id", "cohorte", "edad_real", "edad_predicha", "base", *columnas])
    fila.to_csv(SALIDA, mode="a", header=not os.path.exists(SALIDA), index=False)
    log(f"{k + 1}/{len(elegidos)} {ids_test[i]} ({cohorte_test[i]}, {edad_test[i]:.0f} años): "
        f"suma {base + v.sum():.3f} vs predicha {pred[k]:.3f} ({time.time() - t:.0f} s)")
log("Listo")
