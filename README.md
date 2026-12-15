# MCDI501 — Bank Marketing

## Estadística Computacional para la Toma de Decisiones

**Universidad:** Universidad Andrés Bello  
**Programa:** Magíster en Ciencia de Datos e Inteligencia Artificial  
**Asignatura:** MCDI501  
**Modalidad:** Proyecto grupal (Grupo 1)

## 1. Descripción del proyecto

Este proyecto tiene como propósito analizar los factores
asociados a la suscripción de depósitos a plazo fijo
mediante campañas de marketing bancario.

Se utiliza el dataset Bank Marketing, correspondiente
a campañas telefónicas de una institución bancaria
portuguesa.

El estudio contempla estadística descriptiva, inferencia
estadística, simulación, remuestreo y modelamiento
predictivo.

## 2. Pregunta de investigación

¿Qué características de los clientes, antecedentes de
contacto y condiciones de las campañas de marketing
bancario se asocian con la suscripción de depósitos a
plazo fijo, y en qué medida pueden utilizarse para
desarrollar modelos estadísticos que apoyen la toma
de decisiones comerciales bajo incertidumbre?

## 3. Objetivo general

Analizar los factores asociados a la suscripción de
depósitos a plazo fijo mediante técnicas estadísticas
y modelos predictivos, con el propósito de generar
evidencia cuantitativa que apoye la toma de decisiones
en campañas de marketing bancario.

## 4. Dataset

**Nombre:** Bank Marketing  
**Archivo:** bank-additional-full.csv  
**Fuente:** UCI Machine Learning Repository  
**Registros originales:** 41.188  
**Variables predictoras:** 20 (en modelamiento predictivo se excluye `duration` para evitar fuga de datos)  
**Variable objetivo:** y (yes/no)

Fuente oficial:
https://archive.ics.uci.edu/dataset/222/bank+marketing

## 5. Estructura del repositorio

- `data/raw/`: dataset original sin modificaciones (`bank-additional-full.csv`).
- `data/processed/`: datos preparados y transformados.
- `notebooks/`: análisis estadísticos en Jupyter (`Exploracion_calidad.ipynb`, `Validacion.ipynb` y `Modelamiento_S3.ipynb`).
- `src/`: funciones Python reutilizables (`analisis_s1.py` y `modelamiento_s3.py`).
- `tests/`: pruebas unitarias con `pytest` (`test_analisis_s1.py` y `test_modelamiento_s3.py`).
- `resultados/`: gráficos y tablas generados en S2 y S3 (figuras consolidadas de S3 en `resultados/S3_revision/`).
- `informes/`: documentos de las evaluaciones.

## 6. Etapas del proyecto

### Sumativa 1 — Análisis exploratorio e inferencial
Estadística descriptiva, intervalos de confianza y
pruebas de hipótesis (`notebooks/Exploracion_calidad.ipynb`).

### Sumativa 2 — Simulación y remuestreo
Simulación Monte Carlo, bootstrap, pruebas de permutación
y evaluación de la incertidumbre estadística (`notebooks/Validacion.ipynb`).

### Sumativa 3 — Modelamiento predictivo
Manejo de datos faltantes mediante imputación, comparación
de modelos de regresión logística, diagnóstico de supuestos
y evaluación de estabilidad con bootstrap (`notebooks/Modelamiento_S3.ipynb`).

## 7. Entorno de trabajo

Se recomienda Python 3.12 o superior y las dependencias
especificadas en `requirements.txt`.

Instalación:

```bash
python -m pip install -r requirements.txt
```

Los notebooks se ejecutan en orden (`Exploracion_calidad.ipynb`, `Validacion.ipynb` y `Modelamiento_S3.ipynb`) desde VS Code o Jupyter utilizando el entorno virtual correspondiente. Todos usan semilla fija (`42`) para reproducibilidad.

Para ejecutar las pruebas unitarias (13 pruebas):

```bash
python -m pytest -v
```

## 8. Estado del proyecto

Completado. Se encuentran integrados los análisis, pruebas y notebooks de las Sumativas 1, 2 y 3.