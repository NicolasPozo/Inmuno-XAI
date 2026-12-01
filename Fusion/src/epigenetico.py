# ==============================================================================
# Predicciones del reloj epigenético que usa la fusión.
#
# Desde el 2026-11-30 el modelo final del reloj epigenético es TabPFN v2
# (Modelo 1/src/08_guardar_tabpfn.py), que reemplazó a ElasticNet. Su archivo
# de partición trae, para cada perfil, la predicción del modelo final (test) o
# la predicción fuera de pliegue de la validación cruzada (train).
#
# Las funciones devuelven las mismas columnas que usaban los scripts con el
# ElasticNet, para no cambiar el resto del código.
# ==============================================================================

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ARCHIVO = RAIZ / "Modelo 1" / "modelos" / "particion_pacientes_tabpfn.csv"
MODELO = "TabPFN v2"


def _particion():
    return pd.read_csv(ARCHIVO)


def test():
    """347 perfiles de test: ID_Paciente, Dataset, Edad, Sexo, Edad_Predicha."""
    d = _particion()
    d = d[d["Conjunto"] == "test"].rename(columns={"Prediccion_TabPFN": "Edad_Predicha"})
    return d[["ID_Paciente", "Dataset", "Edad", "Sexo", "Edad_Predicha"]].reset_index(drop=True)


def oof_train():
    """1.038 perfiles de train con su predicción fuera de pliegue: Edad, Edad_Predicha_Fuera_De_Pliegue."""
    d = _particion()
    d = d[d["Conjunto"] == "train"].rename(columns={"Prediccion_TabPFN": "Edad_Predicha_Fuera_De_Pliegue"})
    return d[["ID_Paciente", "Dataset", "Edad", "Sexo", "Edad_Predicha_Fuera_De_Pliegue"]].reset_index(drop=True)
