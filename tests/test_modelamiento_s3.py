"""Pruebas unitarias para el módulo de modelamiento S3."""

import numpy as np
import pandas as pd
import pytest

from src.modelamiento_s3 import (
    calcular_vif,
    construir_estrategias_imputacion,
    correlaciones_spearman_objetivo,
    dividir_y_estandarizar,
    preparar_base_sin_fuga,
    verificar_linealidad_logit,
)

def _dataset_sintetico(n: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    jobs = ["admin.", "blue-collar", "technician", "management"]
    edus = [
        "university.degree",
        "basic.4y",
        "high.school",
        "professional.course",
    ]
    rows = []
    for i in range(n):
        rows.append(
            {
                "age": 25 + (i % 35),
                "job": jobs[i % len(jobs)],
                "education": "unknown" if i < 4 else edus[i % len(edus)],
                "housing": "yes" if i % 2 == 0 else "no",
                "euribor3m": 1.2 + 0.1 * (i % 10),
                "cons.price.idx": 93.2 + 0.05 * (i % 6),
                "duration": 180 + i * 5,
                "pdays": 5 if i % 5 == 0 else 999,
                "y": "yes" if i % 4 == 0 else "no",
            }
        )
    return pd.DataFrame(rows)


def test_preparar_base_sin_fuga_excluye_duration_y_mapea_variables():
    df_raw = _dataset_sintetico(12)
    base = preparar_base_sin_fuga(df_raw)

    assert "duration" not in base.columns
    assert "pdays" not in base.columns
    assert set(base["y_bin"].unique()) == {0, 1}
    assert base.loc[0, "contacto_previo"] == 1  # pdays = 5
    assert base.loc[1, "contacto_previo"] == 0  # pdays = 999
    assert base["edu_anos"].isna().sum() == 4  # 4 unknown


def test_construir_estrategias_imputacion_elimina_nulos_y_acota_rango():
    base = preparar_base_sin_fuga(_dataset_sintetico(24))
    res = construir_estrategias_imputacion(base)

    assert len(res["df_eliminacion"]) == 20
    assert len(res["df_simple"]) == 24
    assert len(res["df_regresion"]) == 24
    assert res["n_imputados"] == 4
    assert res["df_simple"]["edu_anos"].isna().sum() == 0
    assert res["df_regresion"]["edu_anos"].isna().sum() == 0
    assert np.all((res["valores_imputados"] >= 0.0) & (res["valores_imputados"] <= 16.0))


def test_dividir_y_estandarizar_70_30_estratificado():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(10, 2, 40), "b": rng.normal(50, 5, 40)})
    y = pd.Series([1] * 10 + [0] * 30)  # 25 % positivos

    X_tr_s, X_te_s, y_tr, y_te = dividir_y_estandarizar(X, y, test_size=0.30, seed=42)

    assert len(X_tr_s) == 28
    assert len(X_te_s) == 12
    assert y_te.sum() == 3  # Mantiene exactamente 25 % en test
    assert X_tr_s["a"].mean() == pytest.approx(0.0, abs=1e-6)
    assert X_tr_s["a"].std(ddof=0) == pytest.approx(1.0, abs=1e-6)


def test_calcular_vif_detecta_multicolinealidad():
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, 100)
    x2 = 2.0 * x1 + rng.normal(0, 0.01, 100)  # Casi colineal con x1
    x3 = rng.normal(0, 1, 100)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    vif = calcular_vif(X, ["x1", "x2", "x3"]).set_index("Variable")

    assert vif.loc["x1", "VIF"] > 10.0
    assert vif.loc["x2", "VIF"] > 10.0
    assert vif.loc["x3", "VIF"] < 2.0


def test_excepciones_entradas_invalidas_s3():
    df_incompleto = pd.DataFrame({"age": [30, 40]})
    with pytest.raises(ValueError):
        preparar_base_sin_fuga(df_incompleto)

    df_y_invalido = _dataset_sintetico(12)
    df_y_invalido.loc[0, "y"] = "quizas"
    with pytest.raises(ValueError):
        preparar_base_sin_fuga(df_y_invalido)
        
def test_correlaciones_spearman_objetivo_ordenadas():
    df = pd.DataFrame(
        {
            "fuerte": [1, 2, 3, 4, 5, 6],
            "nula": [1, 3, 2, 1, 3, 2],
            "y": ["no", "no", "no", "yes", "yes", "yes"],
        }
    )
    res = correlaciones_spearman_objetivo(df, ["nula", "fuerte"]).reset_index(drop=True)

    assert res.loc[0, "Variable"] == "fuerte"
    assert res.loc[0, "Spearman_vs_y"] > 0.7


def test_verificar_linealidad_logit_box_tidwell():
    rng = np.random.default_rng(42)
    x = rng.uniform(1, 10, 200)
    prob = 1 / (1 + np.exp(-(0.5 * x - 2.5)))
    y = pd.Series(rng.binomial(1, prob))
    X = pd.DataFrame({"x": x})

    res = verificar_linealidad_logit(X, y, ["x"]).iloc[0]
    assert res["Variable"] == "x"
    assert 0.0 <= res["Valor_p"] <= 1.0
    assert bool(res["Lineal_en_logit_p>=0.05"]) in (True, False)