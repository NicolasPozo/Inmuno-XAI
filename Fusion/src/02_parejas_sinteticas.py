# ==============================================================================
# FUSIÓN EXPLORATORIA · PASO 2: dataset sintético de parejas (solo test)
# Proyecto: Inmuno-XAI - UTEM
#
# No existe un dataset público con metilación y perfil inmunológico de las mismas
# personas (Kalyakulina et al., 2025). Para probar la fusión se forman "personas
# sintéticas": cada una une a un paciente de TEST del reloj inmunológico con un
# perfil de TEST del reloj epigenético, del mismo sexo y con hasta 1 año de
# diferencia de edad. Solo se usan pacientes de test, que ningún modelo vio al
# entrenar, para que las métricas no se inflen.
#
# Nadie sabe cuánto se parecen las dos aceleraciones de edad en una misma persona.
# En la única cohorte con ambos datos no se encontró correlación (Yusipov et al.,
# 2022), así que se prueban escenarios: rho = 0 (lo observado), 0.2, 0.4 y 0.6.
#
# Aceleración de edad = residuo de la regresión de la edad predicha sobre la real,
# como en Yusipov et al. (2022). Para cada escenario y repetición:
#   objetivo_i = rho * z_inmune_i + sqrt(1 - rho²) * ruido_i
#   se asigna a cada paciente inmunológico el perfil epigenético compatible
#   (sexo y edad) cuyo z quede más cerca de su objetivo (asignación húngara,
#   cada perfil se usa una sola vez).
# La edad de la persona sintética es el promedio de las dos edades reales.
# Las predicciones no se modifican: son las del modelo final de cada reloj.
#
# Uso    : python -X utf8 "Fusion/src/02_parejas_sinteticas.py"
# Salida : Fusion/datos/parejas_sinteticas.csv (IDs de ImmPort: no se publica)
#          Fusion/resultados/escenarios_correlacion.csv (resumen agregado)
# ==============================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import epigenetico  # noqa: E402  (predicciones del reloj epigenético: TabPFN v2)
sys.path.insert(0, str(RAIZ / "Modelo 2" / "src"))
from config import ARCHIVO_PAREADOS  # noqa: E402

CARPETA_DATOS = RAIZ / "Fusion" / "datos"
CARPETA_RES = RAIZ / "Fusion" / "resultados"
CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
CARPETA_RES.mkdir(parents=True, exist_ok=True)

ESCENARIOS = [0.0, 0.2, 0.4, 0.6]
REPETICIONES = 200
TOLERANCIA_EDAD = 1.0
PROHIBIDO = 1e6

# ------------------------------------------------------------------------------
# Predicciones de test de cada reloj (modelos finales, entrenados sin estos pacientes)
# ------------------------------------------------------------------------------
inm = pd.read_csv(RAIZ / "Modelo 2" / "resultados" / "modelo_final" / "predicciones_test.csv")
par = pd.read_csv(ARCHIVO_PAREADOS)
sexo = par[par["conjunto"] == "test"].drop_duplicates("subject_accession").set_index("subject_accession")["gender"]
inm["sexo"] = inm["subject_accession"].map(sexo).map({"Male": "M", "Female": "F"})
assert inm["sexo"].notna().all() and inm["subject_accession"].is_unique

epi = epigenetico.test()  # TabPFN v2, modelo final del reloj epigenético
inm = inm.rename(columns={"subject_accession": "id", "edad_real": "edad", "edad_predicha": "pred"})
epi = epi.rename(columns={"ID_Paciente": "id", "Edad": "edad", "Edad_Predicha": "pred", "Sexo": "sexo", "Dataset": "dataset"})
print(f"Test inmunológico: {len(inm)} pacientes ({inm.edad.min():.1f} a {inm.edad.max():.1f} años)")
print(f"Test epigenético : {len(epi)} perfiles ({epi.edad.min():.0f} a {epi.edad.max():.0f} años)")


def aceleracion_z(d):
    """Residuo de pred ~ edad (aceleración de edad), estandarizado."""
    b, a = np.polyfit(d["edad"], d["pred"], 1)
    r = d["pred"] - (a + b * d["edad"])
    return ((r - r.mean()) / r.std()).values


inm["z"] = aceleracion_z(inm)
epi["z"] = aceleracion_z(epi)

compatible = (inm["sexo"].values[:, None] == epi["sexo"].values[None, :]) & \
             (np.abs(inm["edad"].values[:, None] - epi["edad"].values[None, :]) <= TOLERANCIA_EDAD)
sin_pareja = ~compatible.any(axis=1)
print(f"Pacientes inmunológicos sin ningún perfil compatible: {sin_pareja.sum()}")

# ------------------------------------------------------------------------------
# Parejas por escenario y repetición
# ------------------------------------------------------------------------------
def emparejar(rho_entrada, semilla):
    """Una asignación: devuelve índices (inmune, epigenético) y la correlación lograda."""
    rng = np.random.default_rng(semilla)
    objetivo = rho_entrada * inm["z"].values + np.sqrt(1 - rho_entrada ** 2) * rng.standard_normal(len(inm))
    costo = (objetivo[:, None] - epi["z"].values[None, :]) ** 2
    costo[~compatible] = PROHIBIDO
    fi, co = linear_sum_assignment(costo)
    ok = costo[fi, co] < PROHIBIDO
    fi, co = fi[ok], co[ok]
    return fi, co, np.corrcoef(inm["z"].values[fi], epi["z"].values[co])[0, 1]


def calibrar(rho_meta, semilla_base, reps=40, iteraciones=12):
    """Al emparejar por sexo y edad, la correlación lograda no es exactamente la pedida
    (ambos relojes comparten un sesgo con la edad). Se busca por bisección el valor de
    entrada que logra, en mediana, la correlación del escenario."""
    lo, hi = -0.9, 0.95
    for _ in range(iteraciones):
        medio = (lo + hi) / 2
        logrado = np.median([emparejar(medio, semilla_base + 500_000 + s)[2] for s in range(reps)])
        lo, hi = (medio, hi) if logrado < rho_meta else (lo, medio)
    return (lo + hi) / 2


filas, resumen = [], []
for i_esc, rho in enumerate(ESCENARIOS):
    rho_entrada = calibrar(rho, 10_000 * i_esc)
    rho_logrados, n_parejas = [], []
    for rep in range(REPETICIONES):
        fi, co, rl = emparejar(rho_entrada, 10_000 * i_esc + rep)
        a, b = inm.iloc[fi].reset_index(drop=True), epi.iloc[co].reset_index(drop=True)
        rho_logrados.append(rl)
        n_parejas.append(len(fi))
        filas.append(pd.DataFrame({
            "rho_escenario": rho, "repeticion": rep,
            "id_inmune": a["id"], "id_epigenetico": b["id"], "dataset_epigenetico": b["dataset"], "sexo": a["sexo"],
            "edad_inmune": a["edad"], "edad_epigenetico": b["edad"], "edad_pareja": (a["edad"] + b["edad"]) / 2,
            "pred_inmune": a["pred"], "pred_epigenetico": b["pred"],
        }))
    resumen.append({"rho_escenario": rho, "rho_entrada_calibrado": rho_entrada, "rho_logrado_mediana": np.median(rho_logrados),
                    "rho_logrado_p2.5": np.percentile(rho_logrados, 2.5), "rho_logrado_p97.5": np.percentile(rho_logrados, 97.5),
                    "parejas_por_repeticion": int(np.median(n_parejas)), "repeticiones": REPETICIONES})
    print(f"rho {rho:.1f}: logrado {np.median(rho_logrados):.3f} | {int(np.median(n_parejas))} parejas por repetición")

parejas = pd.concat(filas, ignore_index=True)
parejas["diferencia_edad"] = (parejas["edad_inmune"] - parejas["edad_epigenetico"]).abs()
parejas.round(3).to_csv(CARPETA_DATOS / "parejas_sinteticas.csv", index=False)
pd.DataFrame(resumen).round(3).to_csv(CARPETA_RES / "escenarios_correlacion.csv", index=False)
print(f"Parejas guardadas: {len(parejas)} | diferencia de edad media {parejas['diferencia_edad'].mean():.2f} años")
