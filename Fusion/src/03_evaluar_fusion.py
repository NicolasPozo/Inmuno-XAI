# ==============================================================================
# FUSIÓN EXPLORATORIA · PASO 3: evaluar la fusión en las parejas sintéticas
# Proyecto: Inmuno-XAI - UTEM
#
# Fusión tardía: la edad fusionada combina las dos predicciones ya calculadas.
#   - Ponderada : pesos inversos a la varianza del error de cada reloj, estimada
#                 SOLO con validación cruzada de train (paso 1 y la CV fuera de
#                 pliegue del reloj epigenético). Nada se ajusta con el test.
#   - Promedio  : 50 % y 50 %, sin ningún ajuste.
# Se compara con cada reloj por separado en las MISMAS parejas.
#
# Intervalos: en cada repetición se mide la fusión en todas las parejas (valor
# central = mediana entre repeticiones) y en 5 remuestreos bootstrap de las
# parejas, de modo que el intervalo del 95 % recoge a la vez la variación del
# emparejamiento y la del tamaño de la muestra.
#
# Uso    : python -X utf8 "Fusion/src/03_evaluar_fusion.py"
# Salida : Fusion/resultados/pesos_fusion.csv
#          Fusion/resultados/metricas_fusion_por_escenario.csv
# ==============================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import epigenetico  # noqa: E402  (predicciones del reloj epigenético: TabPFN v2)
CARPETA_RES = RAIZ / "Fusion" / "resultados"
BOOTSTRAP_POR_REPETICION = 5

# ------------------------------------------------------------------------------
# Pesos: inversos a la varianza del error en la validación cruzada de train
# ------------------------------------------------------------------------------
rmse_inm = pd.read_csv(CARPETA_RES / "error_inmune_cv_train.csv")["RMSE"].iloc[0]
oof_epi = epigenetico.oof_train()
rmse_epi = float(np.sqrt(((oof_epi["Edad_Predicha_Fuera_De_Pliegue"] - oof_epi["Edad"]) ** 2).mean()))
w_inm = (1 / rmse_inm ** 2) / (1 / rmse_inm ** 2 + 1 / rmse_epi ** 2)
w_epi = 1 - w_inm
pd.DataFrame([{"RMSE_cv_train_inmune": rmse_inm, "RMSE_cv_train_epigenetico": rmse_epi,
               "peso_inmune": w_inm, "peso_epigenetico": w_epi}]).round(4).to_csv(CARPETA_RES / "pesos_fusion.csv", index=False)
print(f"RMSE CV train: inmunológico {rmse_inm:.3f} | epigenético {rmse_epi:.3f}")
print(f"Pesos: inmunológico {w_inm:.3f} | epigenético {w_epi:.3f}")

# ------------------------------------------------------------------------------
# Métricas por escenario
# ------------------------------------------------------------------------------
parejas = pd.read_csv(RAIZ / "Fusion" / "datos" / "parejas_sinteticas.csv")
parejas["pred_fusion_ponderada"] = w_inm * parejas["pred_inmune"] + w_epi * parejas["pred_epigenetico"]
parejas["pred_fusion_promedio"] = 0.5 * parejas["pred_inmune"] + 0.5 * parejas["pred_epigenetico"]
RELOJES = {"inmunologico": "pred_inmune", "epigenetico": "pred_epigenetico",
           "fusion_ponderada": "pred_fusion_ponderada", "fusion_promedio": "pred_fusion_promedio"}


def medir(d):
    y = d["edad_pareja"].values
    out = {}
    for nombre, col in RELOJES.items():
        e = d[col].values - y
        out[f"MAE_{nombre}"] = np.abs(e).mean()
        out[f"RMSE_{nombre}"] = np.sqrt((e ** 2).mean())
        out[f"r_{nombre}"] = np.corrcoef(d[col].values, y)[0, 1]
    out["mejora_MAE_vs_epigenetico"] = out["MAE_epigenetico"] - out["MAE_fusion_ponderada"]
    # Diagnóstico (no es un modelo): correlación de los errores brutos y el mejor RMSE
    # posible con pesos óptimos calculados con los propios errores de test (techo teórico).
    ei, ee = d["pred_inmune"].values - y, d["pred_epigenetico"].values - y
    si, se, c = ei.std(), ee.std(), np.corrcoef(ei, ee)[0, 1]
    w = (se ** 2 - c * si * se) / (si ** 2 + se ** 2 - 2 * c * si * se)
    e_opt = w * ei + (1 - w) * ee
    out["corr_errores_brutos"] = c
    out["peso_inmune_optimo_test"] = w
    out["RMSE_techo_teorico"] = np.sqrt((e_opt ** 2).mean())
    return out


filas = []
for rho, d_esc in parejas.groupby("rho_escenario"):
    centrales, remuestreos = [], []
    for rep, d in d_esc.groupby("repeticion"):
        centrales.append(medir(d))
        rng = np.random.default_rng(rep)
        for _ in range(BOOTSTRAP_POR_REPETICION):
            remuestreos.append(medir(d.iloc[rng.integers(0, len(d), len(d))]))
    c, b = pd.DataFrame(centrales), pd.DataFrame(remuestreos)
    fila = {"rho_escenario": rho, "parejas": int(d_esc.groupby("repeticion").size().median()),
            "repeticiones": d_esc["repeticion"].nunique()}
    for k in c.columns:
        fila[k] = c[k].median()
        fila[f"{k}_IC95_bajo"] = b[k].quantile(0.025)
        fila[f"{k}_IC95_alto"] = b[k].quantile(0.975)
    fila["repeticiones_fusion_mejor_que_epigenetico_%"] = (c["mejora_MAE_vs_epigenetico"] > 0).mean() * 100
    filas.append(fila)

res = pd.DataFrame(filas).round(3)
res.to_csv(CARPETA_RES / "metricas_fusion_por_escenario.csv", index=False)

cols = ["rho_escenario", "MAE_inmunologico", "MAE_epigenetico", "MAE_fusion_ponderada", "MAE_fusion_promedio",
        "mejora_MAE_vs_epigenetico", "mejora_MAE_vs_epigenetico_IC95_bajo", "mejora_MAE_vs_epigenetico_IC95_alto",
        "repeticiones_fusion_mejor_que_epigenetico_%"]
print(res[cols].to_string(index=False))
print(res[["rho_escenario", "corr_errores_brutos", "RMSE_epigenetico", "RMSE_fusion_ponderada",
           "RMSE_techo_teorico", "peso_inmune_optimo_test"]].to_string(index=False))
