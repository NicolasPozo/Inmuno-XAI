# Condiciones de uso

Este repositorio incluye datos y modelos que vienen de terceros. Cada uno tiene sus condiciones. Si usas o vuelves a compartir estos archivos, debes respetarlas.

**Built with PriorLabs-TabPFN.**

## 1. Datos del reloj inmunológico (ImmPort)

Vienen del 10,000 Immunomes Project, que reúne datos de ImmPort. Estos archivos tienen datos por paciente (IDs codificados, edad, sexo, estudio y biomarcadores):

| Archivo | Contenido |
|---|---|
| `XAI/dashboard/datos/pacientes_test.json`, `brecha.json` | Edad real, edad predicha, sexo y estudio de cada paciente (119 de test; `brecha.json` tiene los 473) |
| `XAI/dashboard/datos/aportes_paciente.json` | Aporte de cada variable a la edad de cada paciente de test |
| `XAI/dashboard/datos/shap_inmune.json` | Valores SHAP de cada paciente de test, con el valor de sus biomarcadores |
| `XAI/dashboard/datos/simulador_inmune.json` | Curvas del simulador, con el valor de cada paciente |
| `XAI/web/publico/ejemplos/ejemplo_inmunologico.csv` | Dos pacientes reales del test, como archivo de ejemplo |
| `XAI/modelos/final_tabpfn/modelo_tabpfn.joblib` | Modelo TabPFN. Guarda dentro a los 354 pacientes de entrenamiento |

El [acuerdo de usuario de ImmPort](https://docs.immport.org/home/agreement/) permite usar y redistribuir sus datos (sección 2.4) siempre que se haga en condiciones equivalentes a las suyas. Por eso, quien use estos archivos acepta:

1. **No intentar identificar a las personas**, ni cruzar estos datos con otros para identificarlas (sección 1.1). Si identificas a alguien por accidente, no uses ni comuniques esa información, y avisa al encargado del programa en NIAID, como indica esa sección.
2. **Reconocer a ImmPort y a los estudios de origen** en cualquier publicación o presentación que use estos datos (sección 3.2.3).
3. **No usar los datos ni los resultados para decisiones clínicas** o de diagnóstico (sección 2.5).
4. **Si los vuelves a compartir, hacerlo con estas mismas condiciones.**

Cómo citar:

- ImmPort: Bhattacharya, S., Dunn, P., Thomas, C. G., Smith, B., Schaefer, H., Chen, J., Hu, Z., Zalocusky, K. A., Shankar, R. D., Shen-Orr, S. S., Thomson, E., Wiser, J., & Butte, A. J. (2018). ImmPort, toward repurposing of open access immunological assay data for translational and clinical research. *Scientific Data, 5*, 180015. https://doi.org/10.1038/sdata.2018.15
- 10K Immunomes: Zalocusky, K. A., Kan, M. J., Hu, Z., Dunn, P., Thomson, E., Wiser, J., Bhattacharya, S., & Butte, A. J. (2018). The 10,000 Immunomes Project: Building a resource for human immunology. *Cell Reports, 25*(2), 513–522.e3. https://doi.org/10.1016/j.celrep.2018.09.021
- Estudios de ImmPort de los que vienen los pacientes: SDY113, SDY311, SDY312, SDY420, SDY478, SDY515 y SDY519 (https://www.immport.org).

## 2. Datos del reloj epigenético (GEO)

Vienen de las series GSE40279 y GSE87571 de GEO. El NCBI, que administra GEO, no pone restricciones al uso ni a la distribución de sus datos, aunque advierte que los autores que los depositaron podrían tener derechos sobre ellos ([políticas de NCBI](https://www.ncbi.nlm.nih.gov/home/about/policies/)). Si los usas, cita a esos autores:

- Hannum, G., Guinney, J., Zhao, L., Zhang, L., Hughes, G., Sadda, S., Klotzle, B., Bibikova, M., Fan, J.-B., Gao, Y., Deconde, R., Chen, M., Rajapakse, I., Friend, S., Ideker, T., & Zhang, K. (2013). Genome-wide methylation profiles reveal quantitative views of human aging rates. *Molecular Cell, 49*(2), 359–367. https://doi.org/10.1016/j.molcel.2012.10.016
- Johansson, Å., Enroth, S., & Gyllensten, U. (2013). Continuous aging of the human DNA methylome throughout the human lifespan. *PLOS ONE, 8*(6), e67378. https://doi.org/10.1371/journal.pone.0067378

## 3. Modelos TabPFN (Prior Labs License)

`XAI/modelos/final_tabpfn/modelo_tabpfn.joblib` y `XAI/modelos/epigenetico_tabpfn/modelo_tabpfn_epigenetico.joblib` llevan dentro los pesos de TabPFN v2, que se distribuyen bajo la **Prior Labs License 1.1** (Apache 2.0 con un requisito de atribución). La copia de la licencia está en [`XAI/modelos/LICENSE_PriorLabs_TabPFN.txt`](XAI/modelos/LICENSE_PriorLabs_TabPFN.txt). Si redistribuyes estos modelos o un producto que los use, debes incluir esa licencia y mostrar «Built with PriorLabs-TabPFN» (sección 10).

## 4. Uso no clínico

Los dos relojes son un proyecto académico. Sus edades son estimaciones de modelos de investigación: no son un diagnóstico médico ni reemplazan una evaluación clínica.
