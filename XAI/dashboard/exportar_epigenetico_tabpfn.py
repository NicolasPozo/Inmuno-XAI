# ==============================================================================
# EXPORTA LOS DATOS DEL RELOJ EPIGENÉTICO CON TabPFN v2 PARA LA PÁGINA (v3.7 en adelante)
#
#   python -X utf8 dashboard/exportar_epigenetico_tabpfn.py      (~1 minuto, no usa el modelo)
#
# Lo llama al final explicabilidad/shap_epigenetico_pagina.py, que va explicando a los
# pacientes de test de a pocos. La página muestra solo a los pacientes ya explicados.
#
# Lee:
#   resultados/explicabilidad/shap_epigenetico_pagina.csv       (SHAP por permutaciones)
#   resultados/explicabilidad/simulador_epigenetico_pagina.csv  (curvas «qué pasaría si»)
#   Modelo 1/experimentos/modelos_pesados/resultados/            (métricas de TabPFN y RealMLP)
#   Modelo 1/experimentos/cv_modelos_clasicos/resultados/        (validación cruzada de los otros cuatro clásicos)
#   resultados/modelo_epigenetico/comparacion_5_modelos*.csv     (los cinco algoritmos clásicos)
#   resultados/modelo_epigenetico/curva_sondas.csv               (error según el número de sondas, clásicos)
#   Modelo 1/experimentos/curvas_modelos_pesados/resultados/     (lo mismo con TabPFN y RealMLP)
#   Modelo 1/modelos/elasticnet_reloj_epigenetico.joblib          (el modelo anterior, como referencia)
#
# Escribe dashboard/datos/epi_tabpfn_*.json. Los archivos epi_*.json del ElasticNet no se
# tocan, así las versiones anteriores de la página siguen funcionando.
# Todo son datos públicos de GEO (Hannum GSE40279 y GSE87571).
# ==============================================================================

import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
XAI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M1 = os.path.join(os.path.dirname(XAI), "Modelo 1")
RES = os.path.join(XAI, "resultados", "explicabilidad")
CLASICOS = os.path.join(XAI, "resultados", "modelo_epigenetico")
PESADOS = os.path.join(M1, "experimentos", "modelos_pesados", "resultados")
CURVAS = os.path.join(M1, "experimentos", "curvas_modelos_pesados", "resultados")
SALIDA = os.path.join(XAI, "dashboard", "datos")
sys.path.insert(0, os.path.join(M1, "src"))
os.chdir(M1)
from datos import N_SONDAS_TOP, matriz_reales, preparar_particion, rankear_sondas  # noqa: E402

N_APORTES = 15      # sondas con más efecto por paciente en la cascada (el resto va sumado)
N_SHAP = 20         # variables del enjambre y del mapa por edad
N_SONDAS_EDAD = 15  # sondas del gráfico de metilación según la edad
RECIENTES = ["TabPFN v2", "RealMLP"]


def guardar(nombre, df):
    filas = json.loads(df.to_json(orient="records", force_ascii=False))
    ruta = os.path.join(SALIDA, f"{nombre}.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(filas, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{nombre}.json: {len(filas)} filas, {os.path.getsize(ruta) / 1024:.0f} KB")


# ------------------------------------------------------------------------------
# 1. Datos: SHAP de los pacientes explicados y metilación de todo el test
# ------------------------------------------------------------------------------
sh = pd.read_csv(os.path.join(RES, "shap_epigenetico_pagina.csv"))
paquete = joblib.load(os.path.join(M1, "modelos", "tabpfn_reloj_epigenetico.joblib"))
columnas = list(paquete["columnas"])
nombres = [c if c != "Sexo_M" else "Sexo (hombre)" for c in columnas]
tipos = ["Sexo" if c == "Sexo_M" else "Sonda" for c in columnas]
S = sh[columnas].values.astype(float)

p = preparar_particion()
top = rankear_sondas(p, p.idx_train)[:N_SONDAS_TOP]
assert p.sondas[top].tolist() + ["Sexo_M"] == columnas
X = matriz_reales(p, top).astype(float)
X_train, X_test = X[p.idx_train], X[p.idx_test]
ids_test = np.asarray(p.ids)[p.idx_test]
edad_test = p.edades[p.idx_test].astype(float)
cohorte_test = np.asarray(p.nombres_lote)[p.lote[p.idx_test]]
pos = {pid: k for k, pid in enumerate(ids_test)}
Xs = X_test[[pos[i] for i in sh["id"]]]                       # metilación de los explicados
media, desv = X_train.mean(axis=0), X_train.std(axis=0)
Z = (Xs - media) / np.where(desv > 0, desv, 1)
mediana = np.median(X_train, axis=0)

# El ElasticNet anterior, explicado con la misma referencia (SHAP exacto de un modelo lineal)
en = joblib.load(os.path.join(M1, "modelos", "elasticnet_reloj_epigenetico.joblib"))
assert list(en["columnas"]) == columnas
pipe = en["modelo"]
E = pipe.named_steps["model"].coef_ * (Xs - mediana) / pipe.named_steps["scaler"].scale_

# ------------------------------------------------------------------------------
# 2. Resumen: métricas de TabPFN y comparación de los ocho algoritmos
# ------------------------------------------------------------------------------
mt = pd.read_csv(os.path.join(PESADOS, "metricas_test.csv"))
mc = pd.read_csv(os.path.join(PESADOS, "metricas_cv.csv"))
t = mt[mt["modelo"] == "TabPFN v2"].set_index("test")
c = mc[mc["modelo"] == "TabPFN v2"].iloc[0]
met = pd.DataFrame([
    ("cv", "Validación cruzada, 5 folds (1.038 de train)", c["N"], c["MAE"], c["RMSE"], c["R2"], c["r"], c["acierto_5a_%"]),
    *[(clave, nombre, t.loc[k, "N"], t.loc[k, "MAE"], t.loc[k, "RMSE"], t.loc[k, "R2"], t.loc[k, "r"], t.loc[k, "acierto_5a_%"])
      for clave, nombre, k in [("test", "Test combinado (347 pacientes)", "Combinado"),
                               ("hannum", "Test Hannum GSE40279 (164)", "Hannum"),
                               ("gse87571", "Test GSE87571 (183)", "GSE87571")]]],
    columns=["prueba", "evaluacion", "N", "MAE", "RMSE", "R2", "r", "acierto5"])
guardar("epi_tabpfn_metricas", met.round(3))

c5 = pd.read_csv(os.path.join(CLASICOS, "comparacion_5_modelos.csv"))
c5d = pd.read_csv(os.path.join(CLASICOS, "comparacion_5_modelos_por_dataset.csv"))
clasicos = pd.concat([
    pd.DataFrame({"cohorte": "Combinado", "modelo": c5["Modelo"], "n": 347, "MAE": c5["MAE (Años)"], "R2": c5["R²"]}),
    pd.DataFrame({"cohorte": c5d["Dataset"], "modelo": c5d["Modelo"], "n": c5d["N_test"], "MAE": c5d["MAE (Años)"], "R2": c5d["R²"]})])
recientes = mt[mt["modelo"].isin(RECIENTES)].rename(columns={"test": "cohorte", "N": "n"})[["cohorte", "modelo", "n", "MAE", "R2"]]
mod = pd.concat([clasicos.assign(familia="Clásico"), recientes.assign(familia="Tabular reciente")], ignore_index=True)

# Validación cruzada de los siete (5 folds sin fuga sobre los 1.038 de train, con las 500 sondas
# elegidas en cada fold): TabPFN v2, ElasticNet y RealMLP vienen de modelos_pesados y los otros cuatro
# clásicos de cv_modelos_clasicos, con los mismos pacientes en el mismo orden. El error por cohorte
# se calcula con las predicciones fuera de pliegue; la DE entre folds solo existe para el total.
CV_CLASICOS = os.path.join(M1, "experimentos", "cv_modelos_clasicos", "resultados")
pcv = pd.read_csv(os.path.join(PESADOS, "predicciones_cv.csv"))
pcv2 = pd.read_csv(os.path.join(CV_CLASICOS, "predicciones_cv.csv"))
assert np.allclose(pcv["Edad"].values, pcv2["Edad"].values)
pcv = pd.concat([pcv, pcv2.drop(columns="Edad")], axis=1)
cohorte_de = dict(zip(np.asarray(p.ids), np.asarray(p.nombres_lote)[p.lote]))
pcv["cohorte"] = pcv["ID_Paciente"].map(cohorte_de)
assert pcv["cohorte"].notna().all() and set(pcv["ID_Paciente"]) == set(np.asarray(p.ids)[p.idx_train])
mcv = pd.concat([mc, pd.read_csv(os.path.join(CV_CLASICOS, "metricas_cv.csv"))]).set_index("modelo")
filas_cv = []
for m in mod["modelo"].unique():
    err = (pcv[m] - pcv["Edad"]).abs()
    assert abs(err.mean() - mcv.loc[m, "MAE"]) < 0.001, m
    filas_cv.append({"cohorte": "Combinado", "modelo": m, "n_cv": len(err), "MAE_CV": err.mean(), "MAE_CV_sd": mcv.loc[m, "MAE_sd_folds"]})
    for k, e in err.groupby(pcv["cohorte"]):
        filas_cv.append({"cohorte": k, "modelo": m, "n_cv": len(e), "MAE_CV": e.mean(), "MAE_CV_sd": None})
mod = mod.merge(pd.DataFrame(filas_cv), on=["cohorte", "modelo"], how="left")
assert mod["MAE_CV"].notna().all()
mod.insert(0, "clave", mod["cohorte"] + "|" + mod["modelo"])
guardar("epi_tabpfn_modelos", mod.round(3))

# Error en validación cruzada según el número de sondas: los cuatro clásicos del pipeline (15 valores
# de k) más RealMLP y TabPFN (8 valores, mismos folds y ranking por fold). Solo validación cruzada.
cs = pd.concat([pd.read_csv(os.path.join(CLASICOS, "curva_sondas.csv"))[["k", "Modelo", "MAE_CV", "MAE_CV_SE"]],
                pd.read_csv(os.path.join(CURVAS, "curva_sondas_pesados.csv"))], ignore_index=True)
cs.insert(0, "clave", cs["Modelo"] + "|" + cs["k"].astype(str))
guardar("epi_tabpfn_curva_sondas", cs.rename(columns={"Modelo": "modelo"}).round(4))

# ------------------------------------------------------------------------------
# 3. Pacientes explicados y cascada (las 15 variables con más efecto, el resto sumado)
# ------------------------------------------------------------------------------
pac = pd.DataFrame({"id": sh["id"], "edad_real": sh["edad_real"], "edad_predicha": sh["edad_predicha"],
                    "brecha_edad": sh["edad_predicha"] - sh["edad_real"],
                    "sexo": np.where(Xs[:, -1] == 1, "Male", "Female"), "cohorte": sh["cohorte"], "base": sh["base"],
                    "prediccion_modelo": sh["edad_predicha_guardada"], "calculo": sh["dispositivo"].str.upper()})
guardar("epi_tabpfn_pacientes", pac.round({"edad_real": 2, "edad_predicha": 3, "brecha_edad": 2, "base": 3,
                                           "prediccion_modelo": 2}))
filas = []
for i, pid in enumerate(sh["id"]):
    orden = np.argsort(-np.abs(S[i]))
    for j in orden[:N_APORTES]:
        filas.append({"clave": f"{pid}|{nombres[j]}", "id": pid, "variable": nombres[j], "tipo": tipos[j],
                      "beta": None if tipos[j] == "Sexo" else float(Xs[i, j]), "aporte_anos": float(S[i, j])})
    filas.append({"clave": f"{pid}|otras", "id": pid, "variable": f"Otras {len(columnas) - N_APORTES} variables",
                  "tipo": "Resto", "beta": None, "aporte_anos": float(S[i, orden[N_APORTES:]].sum())})
guardar("epi_tabpfn_aportes", pd.DataFrame(filas).round(4))

# ------------------------------------------------------------------------------
# 4. Importancia global (media de |SHAP| en los explicados), por cohorte y frente al ElasticNet
# ------------------------------------------------------------------------------
es_h = (sh["cohorte"] == "Hannum").values
direccion = [np.sign(pd.Series(Xs[:, j]).corr(pd.Series(S[:, j]), method="spearman")) for j in range(len(columnas))]
imp = pd.DataFrame({"variable": nombres, "tipo": tipos, "media_abs": np.abs(S).mean(axis=0), "media": S.mean(axis=0),
                    "media_abs_hannum": np.abs(S[es_h]).mean(axis=0) if es_h.any() else np.nan,
                    "media_abs_gse": np.abs(S[~es_h]).mean(axis=0) if (~es_h).any() else np.nan,
                    "mas_metilacion_suma": [bool(d > 0) for d in direccion],
                    "media_abs_elasticnet": np.abs(E).mean(axis=0)})
imp["puesto_elasticnet"] = imp["media_abs_elasticnet"].rank(ascending=False, method="first").astype(int)
imp = imp.sort_values("media_abs", ascending=False)
imp.insert(0, "puesto", range(1, len(imp) + 1))
guardar("epi_tabpfn_importancia", imp.round(5))

top_shap = imp["variable"].head(N_SHAP).tolist()
filas = []
for v in top_shap:
    j = nombres.index(v)
    for i, pid in enumerate(sh["id"]):
        filas.append({"clave": f"{pid}|{v}", "id": pid, "variable": v, "aporte_anos": float(S[i, j]),
                      "beta": None if tipos[j] == "Sexo" else float(Xs[i, j]), "z": float(Z[i, j])})
guardar("epi_tabpfn_shap", pd.DataFrame(filas).round(4))

# Metilación según la edad de las 15 sondas de más aporte, en los 347 pacientes de test
sondas_top = [v for v in imp["variable"] if v.startswith("cg")][:N_SONDAS_EDAD]
se = pd.DataFrame([{"clave": f"{ids_test[k]}|{v}", "variable": v, "id": ids_test[k], "cohorte": cohorte_test[k],
                    "edad_real": edad_test[k], "beta": X_test[k, columnas.index(v)]}
                   for v in sondas_top for k in range(len(ids_test))])
guardar("epi_tabpfn_sondas_edad", se.round(4))

# ------------------------------------------------------------------------------
# 5. Simulador «qué pasaría si»: curvas precalculadas, una sonda a la vez
# ------------------------------------------------------------------------------
ruta_sim = os.path.join(RES, "simulador_epigenetico_pagina.csv")
sim = pd.read_csv(ruta_sim) if os.path.exists(ruta_sim) else pd.DataFrame(
    columns=["id", "variable", "orden", "valor_paciente", "valor", "delta"])
sim = sim[sim["id"].isin(set(sh["id"]))].reset_index(drop=True)
sim.insert(0, "clave", sim["id"] + "|" + sim["variable"] + "|" + sim.groupby(["id", "variable"]).cumcount().astype(str))
sim.insert(3, "tipo", "Sonda")
guardar("epi_tabpfn_simulador", sim.round({"valor_paciente": 4, "valor": 4, "delta": 3}))

# ------------------------------------------------------------------------------
# 6. Lo que necesita el servidor para los pacientes que se suben (web/modelos_api.py):
#    el modelo, los pacientes de train como contexto de TabPFN y la referencia de SHAP
# ------------------------------------------------------------------------------
SERVIDOR = os.path.join(XAI, "modelos", "epigenetico_tabpfn")
os.makedirs(SERVIDOR, exist_ok=True)
origen = os.path.join(M1, "modelos", "tabpfn_reloj_epigenetico.joblib")
destino = os.path.join(SERVIDOR, "modelo_tabpfn_epigenetico.joblib")
if not os.path.exists(destino) or os.path.getmtime(destino) < os.path.getmtime(origen):
    import shutil
    shutil.copy2(origen, destino)
np.savez_compressed(os.path.join(SERVIDOR, "contexto_train.npz"), X=X_train.astype(np.float32),
                    y=p.edades[p.idx_train].astype(np.float32))
pcts = np.percentile(X_train, [1, 5, 10, 25, 50, 75, 90, 95, 99], axis=0)
ref = pd.DataFrame({"variable": columnas, "mediana": mediana, "media": media, "desviacion": desv,
                    **{f"p{q}": pcts[k] for k, q in enumerate([1, 5, 10, 25, 50, 75, 90, 95, 99])}})
ref.to_csv(os.path.join(SERVIDOR, "referencia_train.csv"), index=False)
print(f"Recursos del servidor -> {SERVIDOR}")

# Estado: cuántos pacientes hay explicados (lo muestra la página)
estado = pd.DataFrame([{"explicados": len(sh), "test": len(ids_test), "con_simulador": sim["id"].nunique(),
                        "en_gpu": int((sh["dispositivo"] == "cuda").sum()),
                        "dif_max_prediccion": float((sh["edad_predicha"] - sh["edad_predicha_guardada"]).abs().max())}])
guardar("epi_tabpfn_estado", estado.round(4))
print(f"Listo: {len(sh)} de {len(ids_test)} pacientes de test explicados")
