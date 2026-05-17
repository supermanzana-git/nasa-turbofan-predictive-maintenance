# ============================================================
# Feature engineering functions for FD002 NASA Turbofan project
# ============================================================

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.config import (
    SEED,
    N_OP_CONDITIONS,
    ID_COL,
    CYCLE_COL,
    SETTING_COLS,
    SENSOR_COLS
)


# ------------------------------------------------------------
# Build features
# ------------------------------------------------------------

def build_features(df, kmeans_model=None, fit_kmeans=False):
    """
    Build features for train, validation, or test data.

    Features created:
    - Operational condition cluster using KMeans
    - Cycle transformations
    - Sensor differences
    - Rolling mean and rolling standard deviation
    """

    df = df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True).copy()

    # --------------------------------------------------------
    # Operational condition clustering
    # --------------------------------------------------------

    if fit_kmeans:
        kmeans_model = KMeans(
            n_clusters=N_OP_CONDITIONS,
            random_state=SEED,
            n_init=20
        )

        df["op_condition"] = kmeans_model.fit_predict(df[SETTING_COLS])

    else:
        if kmeans_model is None:
            raise ValueError("kmeans_model is required when fit_kmeans=False.")

        df["op_condition"] = kmeans_model.predict(df[SETTING_COLS])

    # --------------------------------------------------------
    # Cycle-based features
    # --------------------------------------------------------

    df["cycle_log"] = np.log1p(df[CYCLE_COL])
    df["cycle_sqrt"] = np.sqrt(df[CYCLE_COL])

    # --------------------------------------------------------
    # Sensor rolling features
    # --------------------------------------------------------

    windows = [5, 10]

    for sensor in SENSOR_COLS:
        group = df.groupby(ID_COL)[sensor]

        df[f"{sensor}_diff"] = group.diff().fillna(0)

        for w in windows:
            df[f"{sensor}_roll{w}_mean"] = (
                group.rolling(window=w, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

            df[f"{sensor}_roll{w}_std"] = (
                group.rolling(window=w, min_periods=2)
                .std()
                .reset_index(level=0, drop=True)
                .fillna(0)
            )

    # --------------------------------------------------------
    # Operational condition one-hot encoding
    # --------------------------------------------------------

    op_dummies = pd.get_dummies(
        df["op_condition"],
        prefix="op_condition"
    )

    # --------------------------------------------------------
    # Final feature matrix
    # --------------------------------------------------------

    numeric_features = (
        [CYCLE_COL, "cycle_log", "cycle_sqrt"]
        + SETTING_COLS
        + SENSOR_COLS
        + [f"{s}_diff" for s in SENSOR_COLS]
        + [f"{s}_roll{w}_mean" for s in SENSOR_COLS for w in windows]
        + [f"{s}_roll{w}_std" for s in SENSOR_COLS for w in windows]
    )

    X = pd.concat(
        [df[numeric_features], op_dummies],
        axis=1
    )

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    return X, df, kmeans_model


# ------------------------------------------------------------
# Select feature columns
# ------------------------------------------------------------

def select_feature_columns(X_train, corr_threshold=0.985):
    """
    Remove low-information and highly correlated features.

    This must be fitted only on the training partition.
    """

    # --------------------------------------------------------
    # Remove constant or near-empty columns
    # --------------------------------------------------------

    nunique = X_train.nunique(dropna=False)
    low_info_cols = set(nunique[nunique <= 1].index.tolist())

    X_reduced = X_train.drop(
        columns=list(low_info_cols),
        errors="ignore"
    )

    # --------------------------------------------------------
    # Remove highly correlated columns
    # --------------------------------------------------------

    corr = X_reduced.corr().abs()

    upper = corr.where(
        np.triu(np.ones(corr.shape), k=1).astype(bool)
    )

    high_corr_cols = set(
        col for col in upper.columns
        if any(upper[col] > corr_threshold)
    )

    selected_cols = [
        col for col in X_train.columns
        if col not in low_info_cols
        and col not in high_corr_cols
    ]

    return selected_cols, sorted(low_info_cols), sorted(high_corr_cols)


# ------------------------------------------------------------
# Align features
# ------------------------------------------------------------

def align_features(X, selected_cols):
    """
    Ensure train, validation, and test have exactly the same columns.
    """

    return X.reindex(
        columns=selected_cols,
        fill_value=0.0
    )