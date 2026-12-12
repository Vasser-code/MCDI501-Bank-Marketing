"""Módulo de modelamiento predictivo e imputación para Sumativa 3 (MCDI501)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

EDU_MAP: dict[str, float] = {
    "illiterate": 0.0,
    "basic.4y": 4.0,
    "basic.6y": 6.0,
    "basic.9y": 9.0,
    "high.school": 12.0,
    "professional.course": 14.0,
    "university.degree": 16.0,
}

COLS_NUMERICAS_S3 = [
    "age",
    "campaign",
    "previous",
    "edu_anos",
    "euribor3m",
    "cons.price.idx",
    "cons.conf.idx",
    "emp.var.rate",
    "nr.employed",
]

VARS_BASE_S1_S2 = ["age", "campaign", "previous", "contact_telephone"]

VARS_PARSIMONIOSAS_VIF = [
    "age",
    "campaign",
    "previous",
    "edu_anos",
    "nr.employed",
    "cons.conf.idx",
    "contact_telephone",
    "poutcome_nonexistent",
    "poutcome_success",
    "default_unknown",
    "housing_yes",
    "month_apr",
    "month_aug",
    "month_dec",
    "month_jul",
    "month_jun",
    "month_mar",
    "month_nov",
    "month_oct",
    "month_sep",
]


def preparar_base_sin_fuga(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara variables objetivo, contacto previo y escolaridad ordinal sin duration."""
    faltantes_req = {"y", "pdays", "education", "duration"} - set(df.columns)
    if faltantes_req:
        raise ValueError(f"Faltan columnas requeridas: {sorted(faltantes_req)}")

    out = df.copy()
    out["y_bin"] = out["y"].map({"no": 0, "yes": 1})
    if out["y_bin"].isna().any():
        raise ValueError("La columna 'y' contiene valores distintos de 'yes'/'no'.")

    out["y_bin"] = out["y_bin"].astype(int)
    out["contacto_previo"] = (out["pdays"] != 999).astype(int)
    out["edu_anos"] = out["education"].map(EDU_MAP)

    return out.drop(columns=["duration", "pdays"])


def construir_estrategias_imputacion(
    df_base: pd.DataFrame,
) -> dict[str, object]:
    """Compara eliminación, imputación simple (mediana) e imputación por regresión."""
    if "edu_anos" not in df_base.columns:
        raise ValueError("Ejecute preparar_base_sin_fuga() antes de imputar.")

    cols_imp = ["age", "euribor3m", "cons.price.idx", "job", "housing"]
    X_imp = pd.get_dummies(df_base[cols_imp], drop_first=True, dtype=float)

    mask_obs = df_base["edu_anos"].notna()
    if mask_obs.sum() < 10:
        raise ValueError("No hay suficientes observaciones completas para ajustar regresión.")

    modelo_imp = LinearRegression().fit(X_imp.loc[mask_obs], df_base.loc[mask_obs, "edu_anos"])
    pred_obs = modelo_imp.predict(X_imp.loc[mask_obs])
    residuos = df_base.loc[mask_obs, "edu_anos"] - pred_obs
    r2_imp = float(r2_score(df_base.loc[mask_obs, "edu_anos"], pred_obs))

    df_eliminacion = df_base.loc[mask_obs].copy()

    mediana_edu = float(df_base.loc[mask_obs, "edu_anos"].median())
    df_simple = df_base.copy()
    df_simple["edu_anos"] = df_simple["edu_anos"].fillna(mediana_edu)

    df_regresion = df_base.copy()
    mask_miss = ~mask_obs
    pred_miss = np.array([], dtype=float)
    if mask_miss.any():
        pred_miss = np.clip(modelo_imp.predict(X_imp.loc[mask_miss]), 0.0, 16.0)
        df_regresion.loc[mask_miss, "edu_anos"] = pred_miss

    resumen = []
    for nombre, d in [
        ("Eliminación", df_eliminacion),
        ("Imputación simple (mediana)", df_simple),
        ("Imputación por regresión", df_regresion),
    ]:
        resumen.append(
            {
                "Estrategia": nombre,
                "N": int(len(d)),
                "Media_edu": float(d["edu_anos"].mean()),
                "Mediana_edu": float(d["edu_anos"].median()),
                "Desv_est_edu": float(d["edu_anos"].std(ddof=1)),
                "Corr_edu_y": float(d["edu_anos"].corr(d["y_bin"])),
            }
        )

    return {
        "df_eliminacion": df_eliminacion,
        "df_simple": df_simple,
        "df_regresion": df_regresion,
        "tabla_comparacion": pd.DataFrame(resumen),
        "r2_regresion": r2_imp,
        "n_imputados": int(mask_miss.sum()),
        "mediana_usada": mediana_edu,
        "pred_obs": pred_obs,
        "residuos": residuos.to_numpy(),
        "valores_imputados": pred_miss,
        "std_observados": float(df_base.loc[mask_obs, "edu_anos"].std(ddof=1)),
        "std_imputados": float(np.std(pred_miss, ddof=1)) if len(pred_miss) > 1 else 0.0,
    }


def construir_matriz_diseno(
    df_tratado: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Genera matriz X y vector y sin fuga usando categorías modales de referencia."""
    cats = pd.get_dummies(
        df_tratado[["contact", "poutcome", "default", "housing", "month"]],
        drop_first=False,
        dtype=float,
    )
    refs = [
        "contact_cellular",
        "poutcome_failure",
        "default_no",
        "default_yes",
        "housing_no",
        "housing_unknown",
        "month_may",
    ]
    cols_drop = [c for c in refs if c in cats.columns]
    X = pd.concat([df_tratado[COLS_NUMERICAS_S3], cats.drop(columns=cols_drop)], axis=1)
    y = df_tratado["y_bin"].astype(int)
    return X, y


def dividir_y_estandarizar(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.30,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide 70/30 estratificado y ajusta StandardScaler solo en entrenamiento."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = pd.DataFrame(scaler.transform(X_tr), columns=X.columns, index=X_tr.index)
    X_te_s = pd.DataFrame(scaler.transform(X_te), columns=X.columns, index=X_te.index)
    return X_tr_s, X_te_s, y_tr, y_te


def seleccion_stepwise_aic(
    X_tr_s: pd.DataFrame,
    y_tr: pd.Series,
    candidatas: list[str] | None = None,
    max_pasos: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Selección hacia adelante por AIC registrando trayectoria AIC y BIC."""
    pendientes = list(candidatas) if candidatas is not None else list(X_tr_s.columns)
    seleccionadas: list[str] = []
    trayectoria: list[dict[str, object]] = []
    paso = 0

    while pendientes and (max_pasos is None or paso < max_pasos):
        mejor = None
        for col in pendientes:
            cols_prueba = seleccionadas + [col]
            ajuste = sm.Logit(
                y_tr, sm.add_constant(X_tr_s[cols_prueba])
            ).fit(disp=False, maxiter=200)
            if mejor is None or ajuste.aic < mejor["AIC"]:
                mejor = {
                    "Paso": paso + 1,
                    "Variable": col,
                    "AIC": float(ajuste.aic),
                    "BIC": float(ajuste.bic),
                }

        seleccionadas.append(str(mejor["Variable"]))
        pendientes.remove(str(mejor["Variable"]))
        trayectoria.append(mejor)
        paso += 1

    df_tray = pd.DataFrame(trayectoria)
    idx_mejor_bic = int(df_tray["BIC"].idxmin())
    vars_bic = df_tray.loc[:idx_mejor_bic, "Variable"].tolist()
    return df_tray, vars_bic


def ajustar_y_evaluar_modelo(
    X_tr_s: pd.DataFrame,
    X_te_s: pd.DataFrame,
    y_tr: pd.Series,
    y_te: pd.Series,
    columnas: list[str],
    nombre: str,
) -> dict[str, object]:
    """Ajusta regresión logística balanceada y calcula métricas en train y test."""
    modelo = LogisticRegression(C=1e9, max_iter=2000, class_weight="balanced")
    modelo.fit(X_tr_s[columnas], y_tr)

    prob_tr = modelo.predict_proba(X_tr_s[columnas])[:, 1]
    prob_te = modelo.predict_proba(X_te_s[columnas])[:, 1]
    pred_tr = (prob_tr >= 0.5).astype(int)
    pred_te = (prob_te >= 0.5).astype(int)

    return {
        "nombre": nombre,
        "columnas": columnas,
        "n_variables": len(columnas),
        "modelo": modelo,
        "auc_train": float(roc_auc_score(y_tr, prob_tr)),
        "auc_test": float(roc_auc_score(y_te, prob_te)),
        "accuracy_test": float(accuracy_score(y_te, pred_te)),
        "precision_test": float(precision_score(y_te, pred_te, zero_division=0)),
        "recall_test": float(recall_score(y_te, pred_te, zero_division=0)),
        "f1_test": float(f1_score(y_te, pred_te, zero_division=0)),
        "prob_test": prob_te,
        "cm_train": confusion_matrix(y_tr, pred_tr),
        "cm_test": confusion_matrix(y_te, pred_te),
    }


def calcular_vif(X_tr_s: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Calcula el Factor de Inflación de Varianza (VIF) para detectar colinealidad."""
    X_mat = X_tr_s[columnas].to_numpy()
    vifs = [variance_inflation_factor(X_mat, i) for i in range(len(columnas))]
    return pd.DataFrame({"Variable": columnas, "VIF": vifs}).sort_values(
        by="VIF", ascending=False
    )


def bootstrap_odds_ratios(
    X_tr_s: pd.DataFrame,
    y_tr: pd.Series,
    columnas: list[str],
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Construye IC 95% bootstrap para coeficientes y Odds Ratios comparando con Wald."""
    sm_fit = sm.Logit(y_tr, sm.add_constant(X_tr_s[columnas])).fit(disp=False, maxiter=300)
    ci_wald = sm_fit.conf_int()

    X_arr = X_tr_s[columnas].to_numpy()
    y_arr = y_tr.to_numpy()
    n_obs = len(y_arr)
    rng = np.random.default_rng(seed)

    boot_coefs = np.zeros((n_boot, len(columnas) + 1))
    for b in range(n_boot):
        idx = rng.integers(0, n_obs, size=n_obs)
        mb = LogisticRegression(C=1e9, max_iter=1000).fit(X_arr[idx], y_arr[idx])
        boot_coefs[b, 0] = float(mb.intercept_[0])
        boot_coefs[b, 1:] = mb.coef_[0]

    nombres = ["const"] + list(columnas)
    filas = []
    for i, nom in enumerate(nombres):
        coef_mle = float(sm_fit.params.iloc[i])
        w_lo, w_hi = float(ci_wald.iloc[i, 0]), float(ci_wald.iloc[i, 1])
        b_lo, b_hi = np.percentile(boot_coefs[:, i], [2.5, 97.5])

        or_mle = float(np.exp(coef_mle))
        or_boot = np.exp(boot_coefs[:, i])
        or_lo, or_hi = np.percentile(or_boot, [2.5, 97.5])
        estable = (or_lo > 1.0 and or_hi > 1.0) or (or_lo < 1.0 and or_hi < 1.0)

        filas.append(
            {
                "Variable": nom,
                "Coef_MLE": coef_mle,
                "Wald_IC_inf": w_lo,
                "Wald_IC_sup": w_hi,
                "Boot_IC_inf": float(b_lo),
                "Boot_IC_sup": float(b_hi),
                "Odds_Ratio": or_mle,
                "OR_Boot_IC_inf": float(or_lo),
                "OR_Boot_IC_sup": float(or_hi),
                "Estable_sin_cruzar_1": bool(estable),
            }
        )

    return pd.DataFrame(filas)

def correlaciones_spearman_objetivo(
    df_raw: pd.DataFrame, columnas: list[str] | None = None
) -> pd.DataFrame:
    """Calcula la correlación de Spearman de predictores numéricos contra la variable objetivo y."""
    if "y" not in df_raw.columns:
        raise ValueError("El DataFrame debe contener la columna objetivo 'y'.")

    y_bin = df_raw["y"].map({"no": 0, "yes": 1})
    if y_bin.isna().any():
        raise ValueError("La columna 'y' contiene valores distintos de 'yes'/'no'.")

    if columnas is None:
        columnas = [
            "pdays",
            "nr.employed",
            "euribor3m",
            "emp.var.rate",
            "previous",
            "campaign",
            "age",
        ]

    filas = []
    for col in columnas:
        if col not in df_raw.columns:
            raise ValueError(f"Columna '{col}' no encontrada en el DataFrame.")
        rho = float(df_raw[col].corr(y_bin, method="spearman"))
        filas.append({"Variable": col, "Spearman_vs_y": rho, "Abs_Spearman": abs(rho)})

    return pd.DataFrame(filas).sort_values(by="Abs_Spearman", ascending=False)


def verificar_linealidad_logit(
    X_tr: pd.DataFrame, y_tr: pd.Series, columnas_continuas: list[str]
) -> pd.DataFrame:
    """Evalúa linealidad en el logit (Box-Tidwell) agregando x * ln(x) en entrenamiento."""
    filas = []
    for col in columnas_continuas:
        s = X_tr[col].astype(float)
        desplazamiento = 1.0 - float(s.min()) if s.min() <= 0 else 0.0
        x_pos = s + desplazamiento
        interaccion = x_pos * np.log(x_pos)
        X_bt = sm.add_constant(
            pd.DataFrame({col: x_pos, f"{col}_x_ln": interaccion}, index=X_tr.index)
        )
        fit = sm.Logit(y_tr, X_bt).fit(disp=False, maxiter=200)
        p_val = float(fit.pvalues[f"{col}_x_ln"])
        filas.append(
            {
                "Variable": col,
                "Coef_interaccion": float(fit.params[f"{col}_x_ln"]),
                "Valor_p": p_val,
                "Lineal_en_logit_p>=0.05": bool(p_val >= 0.05),
            }
        )

    return pd.DataFrame(filas)