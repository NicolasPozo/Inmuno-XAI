# ==============================================================================
# ANÁLISIS DEL SHAP DEL NUEVO RELOJ EPIGENÉTICO (TabPFN v2) Y CONTRASTE CON ELASTICNET
#
#   python -X utf8 explicabilidad/analisis_shap_epigenetico_tabpfn.py      (unos 2 minutos)
#
# Lee los valores SHAP de shap_epigenetico_tabpfn.py (muestra de 29 pacientes de test,
# permutaciones antitéticas) y los compara con:
#   - la explicación exacta del ElasticNet anterior en los mismos pacientes;
#   - el primer intento con KernelSHAP (*_muestra_kernel.csv), descartado por inestable. Para que la comparación sea justa, el ElasticNet se explica con la
# misma referencia (la mediana del train): su SHAP exacto es
#     coeficiente × (valor del paciente − mediana) / desviación del escalador.
#
# Escribe (datos públicos de GEO):
#   resultados/explicabilidad/shap_epigenetico_tabpfn_resumen.csv     (medidas globales)
#   resultados/explicabilidad/shap_epigenetico_tabpfn_importancia.csv (media de |SHAP| por variable, ambos modelos)
#   resultados/explicabilidad/fig_shap_epi_tabpfn_importancia.png
#   resultados/explicabilidad/fig_shap_epi_tabpfn_cascada.png
# ==============================================================================

import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

XAI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITULO = os.path.dirname(XAI)
M1 = os.path.join(TITULO, "Modelo 1")
RES = os.path.join(XAI, "resultados", "explicabilidad")
sys.path.insert(0, os.path.join(M1, "src"))
os.chdir(M1)
from datos import N_SONDAS_TOP, matriz_reales, preparar_particion, rankear_sondas  # noqa: E402

C_TAB, C_EN, C_MAS, C_MENOS = "#2a78d6", "#eb6834", "#e34948", "#2a78d6"
TXT, TXT2, GRILLA, EJE, FONDO = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": EJE, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.facecolor": FONDO, "figure.facecolor": FONDO})

# ------------------------------------------------------------------------------
# 1. SHAP de TabPFN y SHAP exacto del ElasticNet en los mismos pacientes
# ------------------------------------------------------------------------------
sh = pd.read_csv(os.path.join(RES, "shap_epigenetico_tabpfn_muestra.csv"))
paquete = joblib.load(os.path.join(M1, "modelos", "tabpfn_reloj_epigenetico.joblib"))
columnas = list(paquete["columnas"])
S = sh[columnas].values.astype(float)

p = preparar_particion()
top = rankear_sondas(p, p.idx_train)[:N_SONDAS_TOP]
X = matriz_reales(p, top).astype(float)
X_train = X[p.idx_train]
pos = {pid: i for i, pid in enumerate(np.asarray(p.ids))}
Xm = X[[pos[i] for i in sh["id"]]]
mediana = np.median(X_train, axis=0)

en = joblib.load(os.path.join(M1, "modelos", "elasticnet_reloj_epigenetico.joblib"))
assert list(en["columnas"]) == columnas
pipe = en["modelo"]
escala, coef = pipe.named_steps["scaler"].scale_, pipe.named_steps["model"].coef_
E = coef * (Xm - mediana) / escala                                  # SHAP exacto del ElasticNet (referencia = mediana)
pred_en = pipe.predict(Xm)
assert np.allclose(pipe.predict(mediana[None, :])[0] + E.sum(axis=1), pred_en, atol=1e-6)

# ------------------------------------------------------------------------------
# 2. Medidas
# ------------------------------------------------------------------------------
suma = np.abs(sh["base"] + S.sum(axis=1) - sh["edad_predicha"]).max()
imp_t, imp_e = np.abs(S).mean(axis=0), np.abs(E).mean(axis=0)
orden = np.argsort(-imp_t)
rank_t = pd.Series(imp_t).rank(ascending=False).values
rank_e = pd.Series(imp_e).rank(ascending=False).values
abs_ord = np.sort(np.abs(S), axis=1)[:, ::-1]
cuota = lambda k: np.mean(abs_ord[:, :k].sum(axis=1) / abs_ord.sum(axis=1)) * 100
por_paciente = [pd.Series(S[i]).corr(pd.Series(E[i]), method="spearman") for i in range(len(S))]
top10 = orden[:10]
signo = np.mean(np.sign(S[:, top10]) == np.sign(E[:, top10])) * 100
k_sexo = columnas.index("Sexo_M")

# Primer intento con KernelSHAP (1.024 combinaciones) en los mismos pacientes
ke = pd.read_csv(os.path.join(RES, "shap_epigenetico_tabpfn_muestra_kernel.csv")).set_index("id").loc[sh["id"]]
K = ke[columnas].values.astype(float)
imp_k = np.abs(K).mean(axis=0)
rho_kp = pd.Series(imp_k).corr(pd.Series(imp_t), method="spearman")
top_kp = len(set(np.argsort(-imp_k)[:10]) & set(np.argsort(-imp_t)[:10]))
pac_kp = float(np.median([pd.Series(K[i]).corr(pd.Series(S[i]), method="spearman") for i in range(len(S))]))

resumen = pd.DataFrame([
    ("Pacientes explicados", len(S)),
    ("Base (edad predicha del paciente de referencia)", float(sh["base"].iloc[0])),
    ("Suma: diferencia máxima base + SHAP vs edad predicha (años)", suma),
    ("Cuota de |SHAP| de las 10 sondas principales de cada paciente (%)", cuota(10)),
    ("Cuota de |SHAP| de las 50 sondas principales de cada paciente (%)", cuota(50)),
    ("Media de |SHAP| del sexo (años)", imp_t[k_sexo]),
    ("Spearman global TabPFN vs ElasticNet (501 variables)", pd.Series(imp_t).corr(pd.Series(imp_e), method="spearman")),
    ("Sondas en común en el top 10 global", len(set(orden[:10]) & set(np.argsort(-imp_e)[:10]))),
    ("Sondas en común en el top 20 global", len(set(orden[:20]) & set(np.argsort(-imp_e)[:20]))),
    ("Spearman por paciente TabPFN vs ElasticNet (mediana)", float(np.median(por_paciente))),
    ("Mismo signo en las 10 sondas principales de TabPFN (%)", signo),
    ("Spearman global KernelSHAP vs permutaciones (501 variables)", rho_kp),
    ("Sondas en común en el top 10 global KernelSHAP vs permutaciones", top_kp),
    ("Spearman por paciente KernelSHAP vs permutaciones (mediana)", pac_kp),
    ("MAE TabPFN en la muestra (años)", float(np.abs(sh["edad_predicha"] - sh["edad_real"]).mean())),
    ("MAE ElasticNet en la muestra (años)", float(np.abs(pred_en - sh["edad_real"].values).mean())),
], columns=["medida", "valor"])
resumen["valor"] = resumen["valor"].astype(float).round(4)
resumen.to_csv(os.path.join(RES, "shap_epigenetico_tabpfn_resumen.csv"), index=False)
print(resumen.to_string(index=False))

# Dirección: correlación entre el valor de la sonda y su SHAP en los 29 pacientes
direccion = [np.sign(pd.Series(Xm[:, j]).corr(pd.Series(S[:, j]), method="spearman")) for j in range(len(columnas))]
imp = pd.DataFrame({"variable": columnas, "shap_medio_tabpfn": imp_t, "puesto_tabpfn": rank_t.astype(int),
                    "shap_medio_elasticnet": imp_e, "puesto_elasticnet": rank_e.astype(int),
                    "mas_metilacion_suma_anos": [d > 0 for d in direccion]}).sort_values("puesto_tabpfn")
imp.round(4).to_csv(os.path.join(RES, "shap_epigenetico_tabpfn_importancia.csv"), index=False)
print(imp.head(15).round(3).to_string(index=False))

# ------------------------------------------------------------------------------
# 3. Gráfico: importancia global de las 15 variables principales (TabPFN y ElasticNet)
# ------------------------------------------------------------------------------
t15 = imp.head(15).iloc[::-1]
etiqueta = lambda v: "Sexo (hombre)" if v == "Sexo_M" else v
fig, ax = plt.subplots(figsize=(8, 5.6))
y = np.arange(len(t15))
ax.barh(y, t15["shap_medio_tabpfn"], height=0.6, color=C_TAB, label="TabPFN v2 (SHAP por permutaciones)", zorder=3)
ax.scatter(t15["shap_medio_elasticnet"], y, s=46, color=C_EN, edgecolors=FONDO, linewidths=1.5,
           label="ElasticNet (SHAP exacto)", zorder=4)
ax.set_yticks(y, [etiqueta(v) for v in t15["variable"]])
ax.set_xlabel("Aporte medio en valor absoluto (años)")
ax.grid(axis="x", color=GRILLA, linewidth=0.8, zorder=0)
for lado in ["top", "right", "left"]:
    ax.spines[lado].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, loc="lower right", labelcolor=TXT)
ax.set_title(f"Las 15 variables con mayor aporte en TabPFN ({len(S)} pacientes de prueba)", loc="left", color=TXT, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_shap_epi_tabpfn_importancia.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------------------
# 4. Gráfico: cascada de un paciente (el de error más pequeño entre 60 y 75 años)
# ------------------------------------------------------------------------------
err = (sh["edad_predicha"] - sh["edad_real"]).abs()
cand = sh[(sh["edad_real"] >= 60) & (sh["edad_real"] < 75)]
i = int(err.loc[cand.index].idxmin())
v = S[i]
k = 12
idx = np.argsort(-np.abs(v))[:k]
resto = v.sum() - v[idx].sum()
base, pred = float(sh["base"].iloc[i]), float(sh["edad_predicha"].iloc[i])
nombres = [etiqueta(columnas[j]) for j in idx] + [f"Las otras {len(v) - k} variables"]
valores = list(v[idx]) + [resto]
fig, ax = plt.subplots(figsize=(8, 6))
acum = base
for n, (nom, val) in enumerate(zip(nombres, valores)):
    ax.barh(n, val, left=acum, height=0.62, color=C_MAS if val > 0 else C_MENOS, zorder=3)
    ax.text(acum + val + (0.15 if val > 0 else -0.15), n, f"{val:+.2f}", va="center",
            ha="left" if val > 0 else "right", fontsize=8.5, color=TXT)
    acum += val
ax.axvline(base, color=EJE, linewidth=1, linestyle="--", zorder=2)
ax.axvline(pred, color=TXT2, linewidth=1, zorder=2)
recorrido = base + np.concatenate([[0], np.cumsum(valores)])
ax.set_xlim(recorrido.min() - 1.6, recorrido.max() + 1.6)
ax.set_yticks(range(len(nombres)), nombres)
ax.invert_yaxis()
ax.set_xlabel("Edad predicha (años)")
ax.grid(axis="x", color=GRILLA, linewidth=0.8, zorder=0)
for lado in ["top", "right", "left"]:
    ax.spines[lado].set_visible(False)
ax.tick_params(length=0)
ax.text(base, -0.9, f"base {base:.1f}", ha="center", fontsize=8.5, color=TXT2)
ax.text(pred, -0.9, f"predicha {pred:.1f}", ha="center", fontsize=8.5, color=TXT2)
ax.set_title(f"Paciente de prueba de {sh['edad_real'].iloc[i]:.0f} años ({sh['cohorte'].iloc[i]}): rojo suma años, azul resta",
             loc="left", color=TXT, fontsize=11, pad=18)
fig.tight_layout()
fig.savefig(os.path.join(RES, "fig_shap_epi_tabpfn_cascada.png"), dpi=200)
plt.close(fig)
top_pac = pd.DataFrame({"variable": nombres, "aporte": np.round(valores, 3)})
top_pac.insert(0, "id", sh["id"].iloc[i])
top_pac["cohorte"], top_pac["edad_real"] = sh["cohorte"].iloc[i], sh["edad_real"].iloc[i]
top_pac["edad_predicha"], top_pac["base"] = round(pred, 3), round(base, 3)
top_pac.to_csv(os.path.join(RES, "shap_epigenetico_tabpfn_cascada.csv"), index=False)
print(f"\nCascada: {sh['id'].iloc[i]} ({sh['cohorte'].iloc[i]}), edad real {sh['edad_real'].iloc[i]:.1f}, "
      f"predicha {pred:.2f}, base {base:.2f}")
print(top_pac.to_string(index=False))
print("Figuras guardadas.")
