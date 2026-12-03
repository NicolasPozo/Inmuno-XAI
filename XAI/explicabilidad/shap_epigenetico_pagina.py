# ==============================================================================
# SHAP DEL RELOJ EPIGENÉTICO (TabPFN v2) PARA LA PÁGINA, DE A POCOS PACIENTES
#
#   python -X utf8 explicabilidad/shap_epigenetico_pagina.py --n 20     (20 pacientes nuevos)
#   python -X utf8 explicabilidad/shap_epigenetico_pagina.py --n 20 --dispositivo cpu
#   python -X utf8 explicabilidad/shap_epigenetico_pagina.py --n 0      (solo curvas y exportación)
#
# Cada ejecución:
#   1. explica los siguientes N pacientes de test que faltan (SHAP por permutaciones) y los
#      agrega a resultados/explicabilidad/shap_epigenetico_pagina.csv;
#   2. calcula las curvas del simulador «qué pasaría si» de los pacientes explicados que no
#      las tienen (simulador_epigenetico_pagina.csv);
#   3. exporta los datos de la página (dashboard/exportar_epigenetico_tabpfn.py).
# Si se corta, al repetirla sigue donde quedó.
#
# Método: el mismo de shap_epigenetico_tabpfn.py (permutaciones antitéticas, referencia en
# la mediana del train, semilla = posición del paciente en el test). Los 29 pacientes de la
# muestra de la tesis se copian tal cual al empezar, sin recalcularlos.
#
# Orden: los pacientes se toman por turnos de cohorte y grupo de edad, para que la muestra
# de la página quede equilibrada mientras crece.
#
# Simulador: para cada paciente, sus 6 sondas con más aporte SHAP se mueven una a la vez por
# los percentiles 1, 5, 10, 25, 50, 75, 90, 95 y 99 del train, con el resto fijo.
#
# GPU (GTX 1660, 6 GB, modo fit_with_cache): ~2 minutos de ajuste y ~95 s por paciente,
# frente a ~4 minutos por paciente en CPU. En GPU las predicciones difieren de las guardadas
# (calculadas en CPU) en ~0,02 años de media y menos de 0,1 como máximo; la cascada suma la
# edad que predijo el modelo al explicarla, que se guarda en "edad_predicha".
# ==============================================================================

import argparse
import os
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone

warnings.filterwarnings("ignore")
arg = argparse.ArgumentParser()
arg.add_argument("--n", type=int, default=20, help="pacientes nuevos a explicar en esta ejecución")
arg.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
arg.add_argument("--sin-exportar", action="store_true", help="no regenerar los datos de la página al final")
args = arg.parse_args()
torch.set_num_threads(os.cpu_count())

XAI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITULO = os.path.dirname(XAI)
M1 = os.path.join(TITULO, "Modelo 1")
RES = os.path.join(XAI, "resultados", "explicabilidad")
SALIDA = os.path.join(RES, "shap_epigenetico_pagina.csv")
SIMULADOR = os.path.join(RES, "simulador_epigenetico_pagina.csv")
MUESTRA = os.path.join(RES, "shap_epigenetico_tabpfn_muestra.csv")
EXPORTAR = os.path.join(XAI, "dashboard", "exportar_epigenetico_tabpfn.py")
sys.path.insert(0, os.path.join(M1, "src"))
os.chdir(M1)  # datos.py usa rutas relativas a Modelo 1
from datos import N_SONDAS_TOP, matriz_reales, preparar_particion, rankear_sondas  # noqa: E402

BORDES, GRUPOS = [0, 30, 45, 60, 75, 200], ["<30", "30-44", "45-59", "60-74", "75+"]
TOLERANCIA = {"cpu": 0.02, "cuda": 0.1}  # diferencia máxima aceptada con las predicciones guardadas
PERCENTILES_SIM = [1, 5, 10, 25, 50, 75, 90, 95, 99]
N_SIM = 6
T0 = time.time()
log = lambda m: print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def shap_permutacion(predecir, x, referencia, semilla):
    """Valores de Shapley por una permutación antitética (ida y vuelta). Devuelve (base, aportes, predicción)."""
    m = len(x)
    orden = np.random.default_rng(semilla).permutation(m)
    ida = np.repeat(referencia[None, :], m + 1, axis=0)
    vuelta = np.repeat(x[None, :], m + 1, axis=0)
    for k, j in enumerate(orden, start=1):
        ida[k:, j] = x[j]
        vuelta[k:, j] = referencia[j]
    f = predecir(np.vstack([ida, vuelta[1:-1]]))
    f_ida = f[:m + 1]
    f_vuelta = np.concatenate([[f_ida[-1]], f[m + 1:], [f_ida[0]]])
    aportes = np.zeros(m)
    aportes[orden] = 0.5 * (np.diff(f_ida) + (f_vuelta[:-1] - f_vuelta[1:]))
    return float(f_ida[0]), aportes, float(f_ida[-1])


def exportar():
    if args.sin_exportar:
        return
    log("Exportando los datos de la página...")
    subprocess.run([sys.executable, "-X", "utf8", EXPORTAR], check=True)


# ------------------------------------------------------------------------------
# 1. Datos (misma partición y sondas que 08_guardar_tabpfn.py)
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
percentiles = np.percentile(X_train, PERCENTILES_SIM, axis=0).T.astype(np.float32)  # sonda x percentil
guardadas = pd.read_csv(os.path.join(M1, "modelos", "particion_pacientes_tabpfn.csv")).set_index("ID_Paciente")
pred_guardada = guardadas.loc[ids_test, "Prediccion_TabPFN"].values
COLS = ["id", "cohorte", "edad_real", "edad_predicha_guardada", "edad_predicha", "base", "dispositivo", *columnas]
pos = {pid: k for k, pid in enumerate(ids_test)}

# ------------------------------------------------------------------------------
# 2. Al empezar, copiar los 29 pacientes de la muestra de la tesis (calculados en CPU)
# ------------------------------------------------------------------------------
if not os.path.exists(SALIDA):
    mu = pd.read_csv(MUESTRA)
    mu.insert(3, "edad_predicha_guardada", [pred_guardada[pos[i]] for i in mu["id"]])
    mu["edad_predicha"] = mu["base"] + mu[columnas].sum(axis=1)
    mu["dispositivo"] = "cpu"
    mu[COLS].to_csv(SALIDA, index=False)
    log(f"Copiados {len(mu)} pacientes de la muestra de la tesis")

hechos = set(pd.read_csv(SALIDA, usecols=["id"])["id"])
con_curvas = set(pd.read_csv(SIMULADOR, usecols=["id"])["id"]) if os.path.exists(SIMULADOR) else set()
# Orden por turnos: un paciente de cada cohorte y grupo de edad, y se repite
rng = np.random.default_rng(1)
grupo = pd.cut(edad_test, BORDES, right=False, labels=GRUPOS).astype(str)
colas = [list(rng.permutation(np.where((cohorte_test == c) & (grupo == g))[0]))
         for c in sorted(set(cohorte_test)) for g in GRUPOS]
orden = []
while any(colas):
    for cola in colas:
        if cola:
            orden.append(int(cola.pop(0)))
elegidos = [i for i in orden if ids_test[i] not in hechos][:max(args.n, 0)]
sin_curvas = len(hechos | {ids_test[i] for i in elegidos}) - len(con_curvas & (hechos | {ids_test[i] for i in elegidos}))
log(f"Explicados: {len(hechos)} de {len(ids_test)}. En esta ejecución: {len(elegidos)} nuevos y "
    f"{sin_curvas} con curvas del simulador ({args.dispositivo})")
if not elegidos and not sin_curvas:
    exportar()
    sys.exit(0)

# ------------------------------------------------------------------------------
# 3. Modelo y comprobación de las predicciones
# ------------------------------------------------------------------------------
log("Preparando TabPFN con caché...")
modelo = clone(paquete["modelo"]).set_params(device=args.dispositivo, fit_mode="fit_with_cache",
                                             memory_saving_mode=False if args.dispositivo == "cuda" else "auto")
modelo.fit(X_train, y_train)
predecir = lambda Z: np.ravel(modelo.predict(np.asarray(Z, dtype=np.float32)))
control = elegidos or [pos[i] for i in list(hechos)[:20]]
dif = np.abs(predecir(X_test[control]) - pred_guardada[control]).max()
log(f"Diferencia máxima con las predicciones guardadas: {dif:.4f} años")
assert dif < TOLERANCIA[args.dispositivo], "El modelo no reproduce las predicciones guardadas"

# ------------------------------------------------------------------------------
# 4. Explicar y guardar paciente por paciente
# ------------------------------------------------------------------------------
for k, i in enumerate(elegidos, start=1):
    t = time.time()
    base, v, pred = shap_permutacion(predecir, X_test[i], referencia, semilla=int(i))
    fila = pd.DataFrame([[ids_test[i], cohorte_test[i], edad_test[i], pred_guardada[i], pred, base, args.dispositivo, *v]],
                        columns=COLS)
    fila.to_csv(SALIDA, mode="a", header=False, index=False)
    log(f"{k}/{len(elegidos)} {ids_test[i]} ({cohorte_test[i]}, {edad_test[i]:.0f} años): predicha {pred:.2f} "
        f"(guardada {pred_guardada[i]:.2f}), suma {base + v.sum():.3f} ({time.time() - t:.0f} s)")

# ------------------------------------------------------------------------------
# 5. Curvas del simulador: cada una de las 6 sondas con más aporte, una a la vez
# ------------------------------------------------------------------------------
sh = pd.read_csv(SALIDA).set_index("id")
pend = [pid for pid in sh.index if pid not in con_curvas]
k_sondas = len(columnas) - 1
for a in range(0, len(pend), 20):  # de a 20 pacientes por llamada al modelo
    t = time.time()
    tareas, bloques = [], []
    for pid in pend[a:a + 20]:
        i = pos[pid]
        x = X_test[i]
        aportes = sh.loc[pid, columnas].values.astype(float)
        sondas = [j for j in np.argsort(-np.abs(aportes)) if j < k_sondas][:N_SIM]
        bloques.append(x[None, :])
        tareas.append((pid, None, None, None))
        for r, j in enumerate(sondas, start=1):
            rejilla = percentiles[j][np.abs(percentiles[j] - x[j]) > 1e-6]  # el valor del paciente tiene delta 0
            Z = np.repeat(x[None, :], len(rejilla), axis=0)
            Z[:, j] = rejilla
            bloques.append(Z)
            tareas.append((pid, j, r, rejilla))
    out = predecir(np.vstack(bloques))
    filas, q = [], 0
    for pid, j, r, rejilla in tareas:
        if j is None:
            f0 = out[q]
            q += 1
            continue
        pr = out[q:q + len(rejilla)]
        q += len(rejilla)
        v0 = float(X_test[pos[pid], j])
        for v, d in sorted([(float(g), float(pp - f0)) for g, pp in zip(rejilla, pr)] + [(v0, 0.0)]):
            filas.append({"id": pid, "variable": columnas[j], "orden": r, "valor_paciente": v0, "valor": v, "delta": d})
    pd.DataFrame(filas).to_csv(SIMULADOR, mode="a", header=not os.path.exists(SIMULADOR), index=False)
    log(f"Curvas del simulador: {min(a + 20, len(pend))} de {len(pend)} pacientes ({time.time() - t:.0f} s)")

log(f"Listo: {len(sh)} de {len(ids_test)} pacientes explicados")
del modelo
exportar()
