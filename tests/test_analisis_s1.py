"""Pruebas unitarias para validar fórmulas estadísticas de la Sumativa 1."""

import numpy as np
import pandas as pd
import pytest

from src.analisis_s1 import (
    ic_proporcion_wald,
    prueba_chi2_con_cramer,
    prueba_welch_con_cohen,
    resumen_descriptivo_extendido,
)


def test_resumen_descriptivo_calculo_manual():
    # Serie verificable a mano: [1, 2, 2, 3, 7]
    # Media = 15/5 = 3.0 | Mediana = 2.0 | Moda = 2.0 | Q1 = 2.0, Q3 = 3.0 -> IQR = 1.0
    df = pd.DataFrame({"x": [1, 2, 2, 3, 7]})
    res = resumen_descriptivo_extendido(df, ["x"]).iloc[0]

    assert res["N"] == 5
    assert res["Media"] == pytest.approx(3.0)
    assert res["Mediana"] == pytest.approx(2.0)
    assert res["Moda"] == pytest.approx(2.0)
    assert res["IQR"] == pytest.approx(1.0)
    assert res["Asimetria"] > 0  # Cola hacia la derecha por el valor 7


def test_ic_proporcion_cumple_condicion_normalidad():
    # 50 éxitos de 200 -> p = 0.25, n*p = 50 >= 10, n*(1-p) = 150 >= 10
    res = ic_proporcion_wald(exitos=50, total=200)

    assert res["Proporcion"] == pytest.approx(0.25)
    assert res["n_p"] == pytest.approx(50.0)
    assert res["n_1_menos_p"] == pytest.approx(150.0)
    assert res["Cumple_condicion_10"] is True
    assert res["IC_inferior"] < 0.25 < res["IC_superior"]


def test_ic_proporcion_muestra_pequena_alerta_condicion():
    # Caso límite: 2 éxitos de 20 -> n*p = 2 < 10 (no cumple aproximación normal)
    res = ic_proporcion_wald(exitos=2, total=20)

    assert res["n_p"] == pytest.approx(2.0)
    assert res["Cumple_condicion_10"] is False


def test_welch_con_cohen_valores_conocidos():
    # Dos grupos separados por 6 unidades con igual varianza muestral (20/3)
    grupo_a = pd.Series([10, 12, 14, 16])  # media = 13
    grupo_b = pd.Series([4, 6, 8, 10])     # media = 7
    res = prueba_welch_con_cohen(grupo_a, grupo_b)

    s_esperada = np.sqrt(20 / 3)
    d_esperada = 6.0 / s_esperada

    assert res["diferencia_medias"] == pytest.approx(6.0)
    assert res["valor_p"] < 0.05
    assert res["d_cohen"] == pytest.approx(d_esperada, rel=1e-5)


def test_chi2_con_cramer_asociacion_perfecta():
    # Tabla diagonal perfecta 2x2 -> V de Cramér debe ser exactamente 1.0
    tabla = pd.DataFrame(
        [[50, 0], [0, 50]],
        index=["Grupo_1", "Grupo_2"],
        columns=["No", "Si"],
    )
    res = prueba_chi2_con_cramer(tabla)

    assert res["cumple_esperadas_5"] is True
    assert res["valor_p"] < 0.001
    assert res["v_cramer"] == pytest.approx(1.0)


def test_excepciones_entradas_invalidas():
    with pytest.raises(ValueError):
        ic_proporcion_wald(exitos=10, total=5)  # Éxitos mayores al total

    with pytest.raises(ValueError):
        prueba_welch_con_cohen(pd.Series([5]), pd.Series([1, 2, 3]))  # Menos de 2 datos