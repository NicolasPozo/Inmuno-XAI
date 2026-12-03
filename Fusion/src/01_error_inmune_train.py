# ==============================================================================
# FUSIÓN EXPLORATORIA · PASO 1: error del reloj inmunológico SOLO con train
# Proyecto: Immuno-XAI - UTEM
#
# Para pesar los dos relojes en la fusión hace falta saber cuánto se equivoca
# cada uno sin mirar el conjunto de prueba. El reloj epigenético ya tiene su
# validación cruzada fuera de pliegue con los 1.038 perfiles de train. La CV 5x5
# guardada del reloj inmunológico usó los 473 pacientes (incluye a los 119 de
# test), así que aquí se repite solo con los 354 de train.
#
# Modelo : TabPFN v2 con los mismos 45 biomarcadores + sexo del modelo final.
# CV     : agrupada por paciente, 5 pliegues x 3 repeticiones, solo train.
# Uso    : python -X utf8 "Fusion/src/01_error_inmune_train.py"
# Salida : Fusion/resultados/error_inmune_cv_train.csv (métricas agregadas)
#          Fusion/datos/oof_inmune_train.npz (predicciones por paciente; no se publica)
# ==============================================================================

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count())

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "Modelo 2" / "src"))
from config import ARCHIVO_ELISA_10K, ARCHIVO_PAREADOS, ARCHIVO_TEST_K45  # noqa: E402

from tabpfn import TabPFNRegressor  # noqa: E402
from tabpfn.constants import ModelVersion  # noqa: E402

CARPETA_DATOS = RAIZ / "Fusion" / "datos"
CARPETA_RES = RAIZ / "Fusion" / "resultados"
CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
CARPETA_RES.mkdir(parents=True, exist_ok=True)
REPETICIONES = 3
T0 = time.time()
log = lambda m: print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)

# Mismos datos y variables que Modelo 2/src/06_modelo_final_tabpfn.py
par = pd.read_csv(ARCHIVO_PAREADOS)
el = pd.read_csv(ARCHIVO_ELISA_10K)
k = el.assign(edad=el.age.round(2))[["subject_accession", "edad", "study_accession"]].drop_duplicates(["subject_accession", "edad"])
par = par.assign(edad=par.age.round(2)).merge(k, on=["subject_accession", "edad"], how="left")
tr = par[par["conjunto"] == "train"].reset_index(drop=True)

VARIABLES = [c for c in pd.read_csv(ARCHIVO_TEST_K45).columns
             if c not in ["age", "gender", "source_type", "subject_accession", "race"]]
X = np.hstack([tr[VARIABLES].astype(float).values,
               (tr["gender"] == "Male").astype(float).values.reshape(-1, 1)]).astype(np.float32)
y = tr["age"].values.astype(float)
grupos = tr["subject_accession"].values
log(f"Train: {len(y)} muestras de {len(set(grupos))} pacientes | {X.shape[1]} variables")

oof = np.zeros((REPETICIONES, len(y)))
for r in range(REPETICIONES):
    for f, (a, b) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=r).split(X, y, grupos)):
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=0)
        oof[r, b] = m.fit(X[a], y[a]).predict(X[b])
    log(f"Repetición {r + 1}/{REPETICIONES}: MAE {mean_absolute_error(y, oof[r]):.3f}")

mae = [mean_absolute_error(y, o) for o in oof]
rmse = [np.sqrt(mean_squared_error(y, o)) for o in oof]
res = pd.DataFrame([{
    "evaluacion": f"CV agrupada 5x{REPETICIONES} solo train ({len(y)} muestras)",
    "N": len(y), "MAE": np.mean(mae), "MAE_sd": np.std(mae), "RMSE": np.mean(rmse), "RMSE_sd": np.std(rmse),
}]).round(3)
res.to_csv(CARPETA_RES / "error_inmune_cv_train.csv", index=False)
np.savez(CARPETA_DATOS / "oof_inmune_train.npz", oof=oof, y=y, grupos=grupos)
log(f"Listo: MAE {res.MAE[0]:.3f} ± {res.MAE_sd[0]:.3f} | RMSE {res.RMSE[0]:.3f} ± {res.RMSE_sd[0]:.3f}")
