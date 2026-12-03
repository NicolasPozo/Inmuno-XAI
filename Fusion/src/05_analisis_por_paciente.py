# ==============================================================================
# FUSIÓN EXPLORATORIA · PASO 5: análisis por paciente
# Proyecto: Immuno-XAI - UTEM
#
#   1. Cada reloj en TODOS sus pacientes de test, por grupo de edad, sexo y
#      (epigenético) dataset: error medio absoluto, sesgo y acierto a ±5 años.
#   2. Las personas sintéticas del escenario observado (rho = 0, 200
#      repeticiones): los tres modelos por grupo de edad, sexo y dataset, y la
#      razón por la que la fusión ayuda o empeora en cada persona.
#   3. Tabla persona por persona del dataset sintético principal (rho = 0,
#      repetición 0) y gráficos.
#
# La fusión ponderada es la de 03_evaluar_fusion.py (pesos de la CV de train).
# Error = edad predicha - edad real (positivo = el reloj sobreestima).
# Ganancia = |error epigenético| - |error fusión| (positivo = la fusión acierta más).
#
# Uso    : python -X utf8 "Fusion/src/05_analisis_por_paciente.py"
# Salida : Fusion/resultados/analisis_relojes_en_su_test.csv          (agregado)
#          Fusion/resultados/analisis_fusion_por_grupo.csv            (agregado)
#          Fusion/resultados/fig_mae_por_edad.png                     (agregado)
#          Fusion/datos/fusion_por_persona_rho0_rep0.csv              (por persona, no se publica)
#          Fusion/datos/resumen_por_paciente_inmune.csv               (por persona, no se publica)
#          Fusion/datos/fig_errores_por_persona.png                   (por persona, no se publica)
# ==============================================================================

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import epigenetico  # noqa: E402  (predicciones del reloj epigenético: TabPFN v2)
sys.path.insert(0, str(RAIZ / "Modelo 2" / "src"))
from config import ARCHIVO_PAREADOS  # noqa: E402

RES = RAIZ / "Fusion" / "resultados"
DATOS = RAIZ / "Fusion" / "datos"
W_INM = pd.read_csv(RES / "pesos_fusion.csv")["peso_inmune"].iloc[0]
BORDES = [0, 30, 45, 60, 75, 200]
GRUPOS = ["menos de 30", "30 a 44", "45 a 59", "60 a 74", "75 o más"]
grupo_edad = lambda e: pd.cut(e, BORDES, right=False, labels=GRUPOS)

# Colores (paleta validada: azul, naranjo y aqua; textos en tinta neutra)
C_INM, C_EPI, C_FUS = "#2a78d6", "#eb6834", "#1baf7a"
TXT, TXT2, GRILLA, EJE, FONDO = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": EJE, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.facecolor": FONDO, "figure.facecolor": FONDO})


def resumir(err):
    err = np.asarray(err, dtype=float)
    return {"n": len(err), "MAE": np.abs(err).mean(), "sesgo_medio": err.mean(),
            "acierto_5a_%": np.mean(np.abs(err) <= 5) * 100}


# ------------------------------------------------------------------------------
# 1. Cada reloj en todos sus pacientes de test
# ------------------------------------------------------------------------------
inm = pd.read_csv(RAIZ / "Modelo 2" / "resultados" / "modelo_final" / "predicciones_test.csv")
par = pd.read_csv(ARCHIVO_PAREADOS)
sexo = par[par["conjunto"] == "test"].drop_duplicates("subject_accession").set_index("subject_accession")["gender"]
inm["sexo"] = inm["subject_accession"].map(sexo).map({"Male": "M", "Female": "F"})
inm["error"] = inm["edad_predicha"] - inm["edad_real"]
epi = epigenetico.test()  # TabPFN v2, modelo final del reloj epigenético
epi["error"] = epi["Edad_Predicha"] - epi["Edad"]

filas = []
for reloj, d, col_edad, col_sexo in [("Inmunológico", inm, "edad_real", "sexo"), ("Epigenético", epi, "Edad", "Sexo")]:
    filas.append({"reloj": reloj, "corte": "Todos", "grupo": "Todos", **resumir(d["error"])})
    for g, s in d.groupby(grupo_edad(d[col_edad]), observed=True):
        filas.append({"reloj": reloj, "corte": "Edad", "grupo": g, **resumir(s["error"])})
    for g, s in d.groupby(col_sexo):
        filas.append({"reloj": reloj, "corte": "Sexo", "grupo": g, **resumir(s["error"])})
for g, s in epi.groupby("Dataset"):
    filas.append({"reloj": "Epigenético", "corte": "Dataset", "grupo": g, **resumir(s["error"])})
T1 = pd.DataFrame(filas).round(2)
T1.to_csv(RES / "analisis_relojes_en_su_test.csv", index=False)
print("=== 1. Cada reloj en sus pacientes de test ===")
print(T1.to_string(index=False))

# ------------------------------------------------------------------------------
# 2. Personas sintéticas (rho = 0): los tres modelos y por qué ayuda o empeora
# ------------------------------------------------------------------------------
p = pd.read_csv(DATOS / "parejas_sinteticas.csv")
p = p[p["rho_escenario"] == 0.0].copy()
p["pred_fusion"] = W_INM * p["pred_inmune"] + (1 - W_INM) * p["pred_epigenetico"]
for c, col in [("inm", "pred_inmune"), ("epi", "pred_epigenetico"), ("fus", "pred_fusion")]:
    p[f"error_{c}"] = p[col] - p["edad_pareja"]
p["ganancia"] = p["error_epi"].abs() - p["error_fus"].abs()
mismo = np.sign(p["error_inm"]) == np.sign(p["error_epi"])
p["caso"] = np.select(
    [~mismo, mismo & (p["error_inm"].abs() < p["error_epi"].abs())],
    ["Errores en sentidos opuestos", "Mismo sentido, inmunológico más cerca"],
    "Mismo sentido, inmunológico más lejos")
p["grupo_edad"] = grupo_edad(p["edad_pareja"])


def tres_modelos(s):
    n_rep = s["repeticion"].nunique()
    return {"personas_por_repeticion": len(s) / n_rep,
            "MAE_inmunologico": s["error_inm"].abs().mean(), "MAE_epigenetico": s["error_epi"].abs().mean(),
            "MAE_fusion": s["error_fus"].abs().mean(), "ganancia_media": s["ganancia"].mean(),
            "fusion_mejora_%": np.mean(s["ganancia"] > 0) * 100, "fusion_empeora_%": np.mean(s["ganancia"] < 0) * 100}


filas = [{"corte": "Todos", "grupo": "Todos", **tres_modelos(p)}]
for corte, col in [("Edad", "grupo_edad"), ("Sexo", "sexo"), ("Dataset epigenético", "dataset_epigenetico"), ("Caso", "caso")]:
    for g, s in p.groupby(col, observed=True):
        filas.append({"corte": corte, "grupo": g, **tres_modelos(s)})
T2 = pd.DataFrame(filas).round(3)
T2.to_csv(RES / "analisis_fusion_por_grupo.csv", index=False)
print("\n=== 2. Personas sintéticas (rho = 0, 200 repeticiones) ===")
print(T2.to_string(index=False))

# Por paciente inmunológico (promedio de sus 200 emparejamientos)
R = p.groupby("id_inmune").agg(edad=("edad_inmune", "first"), sexo=("sexo", "first"), error_inm=("error_inm", "mean"),
                               error_epi_medio=("error_epi", "mean"), ganancia_media=("ganancia", "mean"),
                               fusion_mejora_pct=("ganancia", lambda g: np.mean(g > 0) * 100),
                               veces_emparejado=("ganancia", "size")).round(3)
R.sort_values("ganancia_media").to_csv(DATOS / "resumen_por_paciente_inmune.csv")
r_abs = np.corrcoef(R["error_inm"].abs(), R["ganancia_media"])[0, 1]
print(f"\nCorrelación entre |error inmunológico| del paciente y la ganancia media de la fusión: {r_abs:.2f}")

# ------------------------------------------------------------------------------
# 3. Tabla persona por persona: dataset sintético principal (rho = 0, repetición 0)
# ------------------------------------------------------------------------------
t = p[p["repeticion"] == 0].sort_values("edad_pareja").reset_index(drop=True)
t.insert(0, "persona", np.arange(1, len(t) + 1))
cols = ["persona", "id_inmune", "id_epigenetico", "dataset_epigenetico", "sexo", "edad_pareja", "pred_inmune",
        "pred_epigenetico", "pred_fusion", "error_inm", "error_epi", "error_fus", "ganancia", "caso"]
t[cols].round(2).to_csv(DATOS / "fusion_por_persona_rho0_rep0.csv", index=False)
print(f"\nRepetición 0: {len(t)} personas | MAE inm {t.error_inm.abs().mean():.2f}, epi {t.error_epi.abs().mean():.2f}, "
      f"fusión {t.error_fus.abs().mean():.2f} | la fusión mejora a {np.mean(t.ganancia > 0) * 100:.0f} %")
print(t["caso"].value_counts().to_string())

# ------------------------------------------------------------------------------
# Gráfico 1 (agregado): MAE de los tres modelos por grupo de edad
# ------------------------------------------------------------------------------
e = T2[T2["corte"] == "Edad"].set_index("grupo").loc[GRUPOS]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
x, ancho = np.arange(len(GRUPOS)), 0.26
for k, (col, nombre, color) in enumerate([("MAE_inmunologico", "Inmunológico", C_INM),
                                          ("MAE_epigenetico", "Epigenético", C_EPI),
                                          ("MAE_fusion", "Fusión", C_FUS)]):
    barras = ax.bar(x + (k - 1) * ancho, e[col], ancho - 0.03, color=color, label=nombre, zorder=3)
    if col == "MAE_fusion":
        for b_, v in zip(barras, e[col]):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=TXT)
ax.set_xticks(x, [f"{g}\n(~{n:.0f} personas)" for g, n in zip(GRUPOS, e["personas_por_repeticion"])])
ax.set_ylabel("Error medio absoluto (años)")
ax.grid(axis="y", color=GRILLA, linewidth=0.8, zorder=0)
for lado in ["top", "right", "left"]:
    ax.spines[lado].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12), labelcolor=TXT)
ax.set_title("Error de cada modelo por grupo de edad (personas sintéticas de test, ρ = 0)", loc="left",
             color=TXT, fontsize=11, pad=28)
fig.tight_layout()
fig.savefig(RES / "fig_mae_por_edad.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------------------
# Gráfico 2 (por persona): error inmunológico vs epigenético, color = ganancia
# ------------------------------------------------------------------------------
cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
lim = np.ceil(max(t["ganancia"].abs().max(), 0.5))
fig, ax = plt.subplots(figsize=(7.2, 6))
sc = ax.scatter(t["error_inm"], t["error_epi"], c=t["ganancia"], cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                s=46, edgecolors=TXT2, linewidths=0.6, zorder=3)
ax.axhline(0, color=EJE, linewidth=1, zorder=1)
ax.axvline(0, color=EJE, linewidth=1, zorder=1)
ax.grid(color=GRILLA, linewidth=0.6, zorder=0)
for lado in ["top", "right"]:
    ax.spines[lado].set_visible(False)
ax.set_xlabel("Error del reloj inmunológico (años; + = sobreestima)")
ax.set_ylabel("Error del reloj epigenético (años; + = sobreestima)")
xl, yl = ax.get_xlim(), ax.get_ylim()
for (xx, yy, txt) in [(xl[1], yl[0], "sentidos opuestos:\nla fusión corrige"), (xl[0], yl[1], "sentidos opuestos:\nla fusión corrige"),
                      (xl[1], yl[1], "mismo sentido"), (xl[0], yl[0], "mismo sentido")]:
    ax.text(xx, yy, txt, ha="right" if xx > 0 else "left", va="bottom" if yy < 0 else "top", fontsize=8.5, color=TXT2)
cb = fig.colorbar(sc, ax=ax, shrink=0.8)
cb.set_label("Ganancia de la fusión (años)\n+ azul = acierta más · − rojo = acierta menos", color=TXT2)
cb.outline.set_visible(False)
ax.set_title(f"Cada punto es una persona sintética ({len(t)}, ρ = 0, repetición 0)", loc="left", color=TXT, fontsize=11)
fig.tight_layout()
fig.savefig(DATOS / "fig_errores_por_persona.png", dpi=200)
plt.close(fig)
print("\nGráficos guardados.")
