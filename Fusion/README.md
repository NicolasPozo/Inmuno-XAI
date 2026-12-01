# Fusión exploratoria de los dos relojes

Experimento para **probar** la fusión del reloj inmunológico y el epigenético. No reemplaza a ninguno de los dos relojes, que siguen siendo modelos separados.

## Por qué un dataset sintético

No existe un dataset público con metilación y perfil inmunológico de las mismas personas. Lo afirman Kalyakulina et al. (2025) para su reloj EpInflammAge. En la única cohorte publicada con ambos datos, las aceleraciones de edad de los relojes epigenéticos y del reloj inmunológico ipAGE **no se correlacionaron** (Yusipov et al., 2022).

Por eso se forman **personas sintéticas**. Cada una une a un paciente de test del reloj inmunológico (Stanford 10K) con un perfil de test del reloj epigenético (GSE40279 y GSE87571), del mismo sexo y con hasta 1 año de diferencia de edad.

## Reglas

- **Solo pacientes de test.** Ningún modelo los vio al entrenar, así que las métricas no se inflan.
- **Nada se ajusta con el test.** Los pesos de la fusión salen de la validación cruzada de train de cada reloj.
- **Las predicciones no se modifican.** Son las de los modelos finales.
- **La correlación entre relojes es un supuesto.** No se conoce, así que se prueban escenarios:
  - ρ = 0, lo observado por Yusipov et al. (2022);
  - ρ = 0.2, 0.4 y 0.6.
- **El resultado depende del ρ supuesto.** Muestra cuánto podría ganar la fusión, no cuánto gana en personas reales.

## Pasos

| Script | Qué hace | Salida |
|---|---|---|
| `src/01_error_inmune_train.py` | CV agrupada 5×3 de TabPFN solo con los 354 de train. La CV 5×5 guardada incluía a los de test. | `resultados/error_inmune_cv_train.csv` |
| `src/02_parejas_sinteticas.py` | Forma las parejas por escenario: 200 repeticiones, asignación húngara y correlación calibrada. | `datos/parejas_sinteticas.csv`, `resultados/escenarios_correlacion.csv` |
| `src/03_evaluar_fusion.py` | Evalúa cada reloj, la fusión ponderada y el promedio simple en las mismas parejas. | `resultados/pesos_fusion.csv`, `resultados/metricas_fusion_por_escenario.csv` |
| `src/04_pruebas_adicionales.py` | Pruebas sobre el tamaño de muestra y variantes de la fusión (ver abajo). | `resultados/prueba_*.csv` |
| `src/05_analisis_por_paciente.py` | Cada reloj en su test (por edad, sexo y dataset). Los tres modelos en las personas sintéticas y en qué casos la fusión ayuda o empeora. | `resultados/analisis_*.csv`, `resultados/fig_mae_por_edad.png`, `datos/fusion_por_persona_rho0_rep0.csv`, `datos/fig_errores_por_persona.png` |

```
python -X utf8 "Fusion/src/01_error_inmune_train.py"
python -X utf8 "Fusion/src/02_parejas_sinteticas.py"
python -X utf8 "Fusion/src/03_evaluar_fusion.py"
python -X utf8 "Fusion/src/04_pruebas_adicionales.py"
python -X utf8 "Fusion/src/05_analisis_por_paciente.py"
```

## Resultados principales

Desde el 2026-11-30 el reloj epigenético es TabPFN v2 (`src/epigenetico.py` lee sus predicciones). Pesos de la fusión, sacados de la CV de train: inmunológico 0.136 y epigenético 0.864 (RMSE 9.61 y 3.81 años).

| Prueba | Resultado |
|---|---|
| Fusión con ρ = 0 (115 parejas) | El MAE baja de 2.54 a 2.44 años. La mejora es de 0.10 años, con IC95 de −0.14 a 0.36. |
| Fusión con ρ ≥ 0.2 | Es peor que el reloj epigenético solo. Con ρ = 0.6 empeora 0.30 años (IC95 −0.49 a −0.12). |
| Promedio simple (50 % y 50 %) | Error de 3.7 a 4.2 años: mucho peor que el reloj epigenético solo. |
| A. Tamaño de muestra | La mejora estimada se mantiene en unos 0.10 años con cualquier n. El IC95 deja de incluir el 0 recién con unas 500 parejas. |
| B. Potencia | Con 115 parejas solo se detectan mejoras de 0.29 años o más. Para detectar 0.10 años con un 80 % de potencia se necesitan unas 890 personas. |
| C. Todas las parejas posibles (777 parejas, 118 pacientes inmunológicos y 280 perfiles) | Mejora de 0.07 años, con IC95 de −0.12 a 0.24. |
| D. Por dataset | En Hannum la mejora es de 0.10 años; en GSE87571, de 0.03. Ninguna es significativa. |
| E. Fusión calibrada con train | Mejora de 0.14 años con ρ = 0. La calibración casi no cambia nada, porque las rectas de train tienen pendiente cercana a 1. |
| Por persona (ρ = 0) | La fusión mejora al 57 % de las personas. Cuando los errores van en sentidos opuestos (49 %), gana 0.74 años; cuando van en el mismo sentido y el inmunológico erra más (36 %), pierde 0.87. |

La falta de significancia se debe al tamaño de muestra, pero la mejora es pequeña: unos 0.1 años, un 4 % del MAE epigenético. Con más personas se confirmaría o se descartaría esa mejora, pero no aumentaría.

Con el ElasticNet anterior los resultados fueron casi iguales: mejora de 0.10 años con ρ = 0 (IC95 −0.17 a 0.34).

## Datos que no se publican

`datos/` contiene IDs, edades y predicciones de pacientes de ImmPort, así que está excluida en `.gitignore`. En `resultados/` solo hay métricas agregadas.

## Referencias

- Kalyakulina, A., Yusipov, I., Trukhanov, A., Franceschi, C., Moskalev, A., & Ivanchenko, M. (2025). EpInflammAge: Epigenetic-inflammatory clock for disease-associated biological aging based on deep learning. *International Journal of Molecular Sciences, 26*(13), 6284. https://doi.org/10.3390/ijms26136284
- Yusipov, I., Kondakova, E., Kalyakulina, A., Krivonosov, M., Lobanova, N., Bacalini, M. G., Franceschi, C., Vedunova, M., & Ivanchenko, M. (2022). Accelerated epigenetic aging and inflammatory/immunological profile (ipAGE) in patients with chronic kidney disease. *GeroScience, 44*(2), 817–834. https://doi.org/10.1007/s11357-022-00540-4
