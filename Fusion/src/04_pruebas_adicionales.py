# ==============================================================================
# FUSIÓN EXPLORATORIA · PASO 4: pruebas adicionales (¿influye el tamaño de muestra?)
# Proyecto: Immuno-XAI - UTEM
#
# Con 115 parejas la mejora de la fusión (0.10 años con rho = 0) no fue
# significativa. Estas pruebas separan dos preguntas: si la mejora es pequeña
# o si solo faltan personas para detectarla. Todo usa SOLO pacientes de test;
# lo que se ajusta (pesos y calibración) sale de la validación cruzada de train.
#
#   A. Tamaño de muestra: la mejora y su IC95 con n = 25 a 2.000 parejas
#      (bootstrap de tamaño n; sobre 115 es una extrapolación con la misma
#      distribución de errores, no información nueva).
#   B. Potencia: cuántas personas harían falta para que la mejora observada
#      sea significativa (alfa 0.05, potencia 80 %) y la mejora mínima
#      detectable con las 115 parejas.
#   C. Todas las parejas posibles: cada paciente inmunológico con TODOS los
#      perfiles epigenéticos compatibles (sexo y edad ± 1 año). Usa los 347
#      perfiles de test y no depende del azar del emparejamiento. IC95 con
#      bootstrap cruzado (se remuestrean a la vez pacientes y perfiles).
#   D. Por dataset epigenético: Hannum (donde el reloj epigenético se equivoca
#      más) y GSE87571, con las parejas de C.
#   E. Fusión calibrada: antes de fusionar, cada reloj se corrige con una
#      recta edad ~ predicción ajustada en su CV de train (ambos subestiman
#      a los mayores, y ese sesgo común es lo que más limita la fusión).
#
# Uso    : python -X utf8 "Fusion/src/04_pruebas_adicionales.py"
# Salida : Fusion/resultados/prueba_A_tamano_muestra.csv
#          Fusion/resultados/prueba_B_potencia.csv
#          Fusion/resultados/prueba_CD_parejas_exhaustivas.csv
#          Fusion/resultados/prueba_E_fusion_calibrada.csv
# ==============================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import epigenetico  # noqa: E402  (predicciones del reloj epigenético: TabPFN v2)
sys.path.insert(0, str(RAIZ / "Modelo 2" / "src"))
from config import ARCHIVO_PAREADOS  # noqa: E402

RES = RAIZ / "Fusion" / "resultados"
DATOS = RAIZ / "Fusion" / "datos"
Z = norm.ppf(0.975) + norm.ppf(0.80)
rng0 = np.random.default_rng(2026)

pesos = pd.read_csv(RES / "pesos_fusion.csv").iloc[0]
W_INM = pesos["peso_inmune"]
parejas = pd.read_csv(DATOS / "parejas_sinteticas.csv")


def ganancia(d, w=W_INM, col_i="pred_inmune", col_e="pred_epigenetico"):
    """Por persona: |error epigenético| - |error fusión| (positivo = la fusión acierta más)."""
    y = d["edad_pareja"].values
    f = w * d[col_i].values + (1 - w) * d[col_e].values
    return np.abs(d[col_e].values - y) - np.abs(f - y)


# ------------------------------------------------------------------------------
# A. Mejora según el tamaño de muestra
# ------------------------------------------------------------------------------
# Se juntan las ganancias por persona de las 200 repeticiones (la distribución de
# ganancias que dejan los datos de test) y se sacan muestras de tamaño n.
TAMANOS = [25, 50, 115, 250, 500, 1000, 1500, 2000, 5000]
filas = []
for rho in [0.0, 0.2]:
    pozo = np.concatenate([ganancia(d) for _, d in parejas[parejas.rho_escenario == rho].groupby("repeticion")])
    for n in TAMANOS:
        medias = np.array([pozo[rng0.integers(0, len(pozo), n)].mean() for _ in range(4000)])
        filas.append({"rho_escenario": rho, "n_parejas": n, "extrapolacion": n > 115,
                      "mejora_MAE_mediana": np.median(medias),
                      "IC95_bajo": np.percentile(medias, 2.5), "IC95_alto": np.percentile(medias, 97.5),
                      "prob_mejora_%": np.mean(medias > 0) * 100})
A = pd.DataFrame(filas).round(3)
A.to_csv(RES / "prueba_A_tamano_muestra.csv", index=False)
print("\n=== A. Tamaño de muestra ===")
print(A.to_string(index=False))

# ------------------------------------------------------------------------------
# B. Potencia
# ------------------------------------------------------------------------------
filas = []
for rho in [0.0, 0.2]:
    st = pd.DataFrame([{"media": g.mean(), "sd": g.std(ddof=1)}
                       for g in (ganancia(d) for _, d in parejas[parejas.rho_escenario == rho].groupby("repeticion"))])
    media, sd = st["media"].median(), st["sd"].median()
    filas.append({"rho_escenario": rho, "mejora_media_por_persona": media, "sd_por_persona": sd,
                  "n_necesario_potencia80": int(np.ceil((Z * sd / media) ** 2)) if media > 0 else None,
                  "mejora_minima_detectable_n115": Z * sd / np.sqrt(115)})
B = pd.DataFrame(filas).round(3)
B.to_csv(RES / "prueba_B_potencia.csv", index=False)
print("\n=== B. Potencia ===")
print(B.to_string(index=False))

# ------------------------------------------------------------------------------
# C y D. Todas las parejas posibles, con bootstrap cruzado
# ------------------------------------------------------------------------------
inm = pd.read_csv(RAIZ / "Modelo 2" / "resultados" / "modelo_final" / "predicciones_test.csv")
par = pd.read_csv(ARCHIVO_PAREADOS)
sexo = par[par["conjunto"] == "test"].drop_duplicates("subject_accession").set_index("subject_accession")["gender"]
inm["sexo"] = inm["subject_accession"].map(sexo).map({"Male": "M", "Female": "F"})
epi = epigenetico.test()  # TabPFN v2, modelo final del reloj epigenético

ii, jj = np.where((inm["sexo"].values[:, None] == epi["Sexo"].values[None, :]) &
                  (np.abs(inm["edad_real"].values[:, None] - epi["Edad"].values[None, :]) <= 1.0))
todas = pd.DataFrame({
    "i": ii, "j": jj, "dataset": epi["Dataset"].values[jj],
    "edad_pareja": (inm["edad_real"].values[ii] + epi["Edad"].values[jj]) / 2,
    "pred_inmune": inm["edad_predicha"].values[ii], "pred_epigenetico": epi["Edad_Predicha"].values[jj],
})


def bootstrap_cruzado(d, cols, n_boot=2000, semilla=0):
    """Remuestrea pacientes inmunológicos y perfiles epigenéticos a la vez (diseño cruzado)."""
    rng = np.random.default_rng(semilla)
    ui, uj = np.unique(d["i"]), np.unique(d["j"])
    pi, pj = np.searchsorted(ui, d["i"]), np.searchsorted(uj, d["j"])
    y = d["edad_pareja"].values
    errores = {c: np.abs(d[c].values - y) for c in cols}
    out = {c: [] for c in cols}
    out["mejora"] = []
    for _ in range(n_boot):
        w = rng.multinomial(len(ui), np.full(len(ui), 1 / len(ui)))[pi] * \
            rng.multinomial(len(uj), np.full(len(uj), 1 / len(uj)))[pj]
        m = {c: (w * errores[c]).sum() / w.sum() for c in cols}
        for c in cols:
            out[c].append(m[c])
        out["mejora"].append(m["pred_epigenetico"] - m["pred_fusion"])
    return {k: np.array(v) for k, v in out.items()}


todas["pred_fusion"] = W_INM * todas["pred_inmune"] + (1 - W_INM) * todas["pred_epigenetico"]
COLS = ["pred_inmune", "pred_epigenetico", "pred_fusion"]
filas = []
for nombre, d in [("Todas", todas), ("Hannum (GSE40279)", todas[todas.dataset == "Hannum"]),
                  ("GSE87571", todas[todas.dataset == "GSE87571"])]:
    d = d.reset_index(drop=True)
    y = d["edad_pareja"].values
    b = bootstrap_cruzado(d, COLS)
    e_i, e_e = d["pred_inmune"].values - y, d["pred_epigenetico"].values - y
    fila = {"conjunto": nombre, "parejas": len(d), "pacientes_inmunes": d["i"].nunique(),
            "perfiles_epigeneticos": d["j"].nunique(), "corr_errores_brutos": np.corrcoef(e_i, e_e)[0, 1]}
    for c, etiqueta in zip(COLS, ["inmunologico", "epigenetico", "fusion"]):
        fila[f"MAE_{etiqueta}"] = np.abs(d[c].values - y).mean()
    fila["mejora_MAE"] = fila["MAE_epigenetico"] - fila["MAE_fusion"]
    fila["mejora_IC95_bajo"], fila["mejora_IC95_alto"] = np.percentile(b["mejora"], [2.5, 97.5])
    fila["prob_mejora_%"] = np.mean(b["mejora"] > 0) * 100
    filas.append(fila)
CD = pd.DataFrame(filas).round(3)
CD.to_csv(RES / "prueba_CD_parejas_exhaustivas.csv", index=False)
print("\n=== C y D. Todas las parejas posibles ===")
print(CD.to_string(index=False))

# ------------------------------------------------------------------------------
# E. Fusión calibrada (rectas y pesos ajustados SOLO con la CV de train)
# ------------------------------------------------------------------------------
oof = np.load(DATOS / "oof_inmune_train.npz", allow_pickle=True)
y_i_tr = np.tile(oof["y"], oof["oof"].shape[0])
p_i_tr = oof["oof"].ravel()
cv_e = epigenetico.oof_train()
y_e_tr, p_e_tr = cv_e["Edad"].values, cv_e["Edad_Predicha_Fuera_De_Pliegue"].values

b_i, a_i = np.polyfit(p_i_tr, y_i_tr, 1)
b_e, a_e = np.polyfit(p_e_tr, y_e_tr, 1)
rmse = lambda y, p: np.sqrt(np.mean((y - p) ** 2))
r_i, r_e = rmse(y_i_tr, a_i + b_i * p_i_tr), rmse(y_e_tr, a_e + b_e * p_e_tr)
W_CAL = (1 / r_i ** 2) / (1 / r_i ** 2 + 1 / r_e ** 2)
print(f"\nCalibración (train): inmune edad = {a_i:.2f} + {b_i:.3f}·pred (RMSE {r_i:.2f}) | "
      f"epigenético edad = {a_e:.2f} + {b_e:.3f}·pred (RMSE {r_e:.2f}) | peso inmune {W_CAL:.3f}")


def calibrar(d):
    d = d.copy()
    d["cal_inmune"] = a_i + b_i * d["pred_inmune"]
    d["cal_epigenetico"] = a_e + b_e * d["pred_epigenetico"]
    return d


filas = []
for rho, d_esc in parejas.groupby("rho_escenario"):
    d_esc = calibrar(d_esc)
    m = []
    for rep, d in d_esc.groupby("repeticion"):
        y = d["edad_pareja"].values
        f0 = W_INM * d["pred_inmune"].values + (1 - W_INM) * d["pred_epigenetico"].values
        f1 = W_CAL * d["cal_inmune"].values + (1 - W_CAL) * d["cal_epigenetico"].values
        m.append({"MAE_epigenetico": np.abs(d["pred_epigenetico"].values - y).mean(),
                  "MAE_epigenetico_calibrado": np.abs(d["cal_epigenetico"].values - y).mean(),
                  "MAE_fusion": np.abs(f0 - y).mean(),
                  "MAE_fusion_calibrada": np.abs(f1 - y).mean(),
                  "corr_errores_calibrados": np.corrcoef(d["cal_inmune"].values - y, d["cal_epigenetico"].values - y)[0, 1]})
    m = pd.DataFrame(m)
    mejora = m["MAE_epigenetico"] - m["MAE_fusion_calibrada"]
    filas.append({"rho_escenario": rho, **m.median().to_dict(), "peso_inmune_calibrado": W_CAL,
                  "mejora_vs_epigenetico_original": mejora.median(),
                  "repeticiones_con_mejora_%": (mejora > 0).mean() * 100})
E = pd.DataFrame(filas).round(3)
E.to_csv(RES / "prueba_E_fusion_calibrada.csv", index=False)
print("\n=== E. Fusión calibrada (parejas de los escenarios) ===")
print(E.to_string(index=False))
