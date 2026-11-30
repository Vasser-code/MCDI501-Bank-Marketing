
# MCDI501 — Bank Marketing

## Estadística Computacional para la Toma de Decisiones

**Universidad:** Universidad Andrés Bello  
**Programa:** Magíster en Ciencia de Datos e Inteligencia Artificial  
**Asignatura:** MCDI501  
**Modalidad:** Proyecto grupal

## 1. Descripción del proyecto

Este proyecto tiene como propósito analizar los factores
asociados a la suscripción de depósitos a plazo fijo
mediante campañas de marketing bancario.

Se utilizará el dataset Bank Marketing, correspondiente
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
**Variables predictoras:** 20  
**Variable objetivo:** y (yes/no)

Fuente oficial:
https://archive.ics.uci.edu/dataset/222/bank+marketing

## 5. Estructura del repositorio

- `data/raw/`: dataset original sin modificaciones.
- `data/processed/`: datos preparados y transformados.
- `notebooks/`: análisis estadísticos en Jupyter.
- `src/`: funciones Python reutilizables.
- `tests/`: pruebas automatizadas.
- `resultados/`: gráficos y tablas.
- `informes/`: documentos de las evaluaciones.

## 6. Etapas del proyecto

### Sumativa 1 — Análisis exploratorio e inferencial
Estadística descriptiva, intervalos de confianza y
pruebas de hipótesis.

### Sumativa 2 — Simulación y remuestreo
Simulación Monte Carlo, bootstrap y evaluación de
la incertidumbre estadística.

### Sumativa 3 — Modelamiento predictivo
Construcción, validación y comparación de modelos
para estudiar la probabilidad de suscripción.

## 7. Entorno de trabajo

Se recomienda Python 3.12 y las dependencias
especificadas en `requirements.txt`.

Instalación:

```bash
python -m pip install -r requirements.txt
```

Los notebooks se ejecutan desde VS Code o Jupyter
utilizando el entorno Python correspondiente.

## 9. Estado del proyecto

En desarrollo. Actualmente se realiza la exploración
inicial y evaluación de calidad de los datos.
