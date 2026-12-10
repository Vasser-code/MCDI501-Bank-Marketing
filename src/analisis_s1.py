"""Funciones estadísticas reutilizables para la Sumativa 1 (MCDI501)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def resumen_descriptivo_extendido(
    df: pd.DataFrame, columnas: list[str] | None = None
) -> pd.DataFrame:
    """Calcula tendencia central (incluyendo moda), dispersión, asimetría y curtosis."""
    if columnas is None:
        columnas = df.select_dtypes(include="number").columns.tolist()

    filas = []
    for col in columnas:
        serie = df[col].dropna()
        if serie.empty:
            raise ValueError(f"La columna '{col}' no contiene datos válidos.")

        q1 = float(serie.quantile(0.25))
        q3 = float(serie.quantile(0.75))
        modas = serie.mode()
        moda = float(modas.iloc[0]) if not modas.empty else np.nan

        filas.append(
            {
                "Variable": col,
                "N": int(len(serie)),
                "Media": float(serie.mean()),
                "Mediana": float(serie.median()),
                "Moda": moda,
                "Desv_estandar": float(serie.std(ddof=1)),
                "IQR": float(q3 - q1),
                "Minimo": float(serie.min()),
                "Maximo": float(serie.max()),
                "Asimetria": float(serie.skew()),
                "Curtosis": float(serie.kurt()),
            }
        )

    return pd.DataFrame(filas)


def ic_proporcion_wald(
    exitos: int, total: int, confianza: float = 0.95
) -> dict[str, float | int | bool]:
    """Calcula el IC por aproximación normal (Wald) y verifica condiciones n*p >= 10."""
    if total <= 0:
        raise ValueError("El total de observaciones debe ser mayor que cero.")
    if not (0 <= exitos <= total):
        raise ValueError("La cantidad de éxitos debe estar entre 0 y total.")

    p_hat = exitos / total
    np_exitos = total * p_hat
    np_fracasos = total * (1 - p_hat)
    cumple_normalidad = bool(np_exitos >= 10 and np_fracasos >= 10)

    z = float(stats.norm.ppf(1 - (1 - confianza) / 2))
    error_estandar = float(np.sqrt(p_hat * (1 - p_hat) / total))

    return {
        "N": int(total),
        "Exitos": int(exitos),
        "Proporcion": float(p_hat),
        "Error_estandar": error_estandar,
        "IC_inferior": float(p_hat - z * error_estandar),
        "IC_superior": float(p_hat + z * error_estandar),
        "n_p": float(np_exitos),
        "n_1_menos_p": float(np_fracasos),
        "Cumple_condicion_10": cumple_normalidad,
    }


def prueba_welch_con_cohen(
    grupo_a: pd.Series, grupo_b: pd.Series
) -> dict[str, float | int]:
    """Aplica prueba t de Welch y calcula el tamaño del efecto d de Cohen."""
    a = pd.Series(grupo_a).dropna()
    b = pd.Series(grupo_b).dropna()
    n1, n2 = len(a), len(b)

    if n1 < 2 or n2 < 2:
        raise ValueError("Cada grupo debe tener al menos 2 observaciones válidas.")

    res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")

    var1 = float(a.var(ddof=1))
    var2 = float(b.var(ddof=1))
    s_agrupada = float(np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)))
    d_cohen = float((a.mean() - b.mean()) / s_agrupada) if s_agrupada > 0 else 0.0

    return {
        "n_a": int(n1),
        "n_b": int(n2),
        "media_a": float(a.mean()),
        "media_b": float(b.mean()),
        "diferencia_medias": float(a.mean() - b.mean()),
        "estadistico_t": float(res.statistic),
        "valor_p": float(res.pvalue),
        "d_cohen": d_cohen,
    }


def prueba_chi2_con_cramer(tabla: pd.DataFrame) -> dict[str, float | int | bool]:
    """Ejecuta chi-cuadrado de independencia, verifica esperadas >= 5 y calcula V de Cramér."""
    if tabla.empty or tabla.shape[0] < 2 or tabla.shape[1] < 2:
        raise ValueError("La tabla de contingencia debe ser al menos de 2x2.")

    chi2, p_valor, gl, esperadas = stats.chi2_contingency(tabla, correction=False)
    n = float(tabla.to_numpy().sum())
    k_min = min(tabla.shape) - 1
    v_cramer = float(np.sqrt(chi2 / (n * k_min))) if n > 0 and k_min > 0 else 0.0

    return {
        "N": int(n),
        "chi2": float(chi2),
        "grados_libertad": int(gl),
        "valor_p": float(p_valor),
        "esperada_minima": float(esperadas.min()),
        "cumple_esperadas_5": bool(np.all(esperadas >= 5)),
        "v_cramer": v_cramer,
    }