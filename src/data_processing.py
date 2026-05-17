# ============================================================
# Data processing functions for FD002 NASA Turbofan project
# ============================================================

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    SEED,
    ID_COL,
    CYCLE_COL,
    COLUMN_NAMES
)


# ------------------------------------------------------------
# Load C-MAPSS text file
# ------------------------------------------------------------

def load_cmaps_file(path):
    """
    Load a C-MAPSS NASA turbofan text file.

    Expected format:
    id cycle op_setting_1 op_setting_2 op_setting_3 sensor_1 ... sensor_21
    """

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, sep=r"\s+", header=None)

    # Remove possible empty columns
    df = df.dropna(axis=1, how="all")

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(COLUMN_NAMES)} columns, "
            f"but found {df.shape[1]} columns in {path}."
        )

    df.columns = COLUMN_NAMES

    return df


# ------------------------------------------------------------
# Create RUL and binary target
# ------------------------------------------------------------

def add_rul_and_target(df, threshold=30):
    """
    Add Remaining Useful Life and binary target.

    RUL = max cycle of each engine - current cycle

    Critico:
        1 if RUL <= threshold
        0 otherwise
    """

    df = df.copy()

    max_cycle = df.groupby(ID_COL)[CYCLE_COL].transform("max")

    df["RUL"] = max_cycle - df[CYCLE_COL]
    df["Critico"] = (df["RUL"] <= threshold).astype(int)

    return df


# ------------------------------------------------------------
# Split data by engine ID
# ------------------------------------------------------------

def split_by_engine(df, test_size=0.20):
    """
    Split data into training and validation sets by engine ID.

    This avoids data leakage because cycles from the same engine
    should not appear in both training and validation sets.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=SEED
    )

    train_idx, val_idx = next(
        splitter.split(
            df,
            df["Critico"],
            groups=df[ID_COL]
        )
    )

    train_part = df.iloc[train_idx].copy()
    val_part = df.iloc[val_idx].copy()

    return train_part, val_part


# ------------------------------------------------------------
# Print basic dataset summary
# ------------------------------------------------------------

def print_dataset_summary(train, test):
    """
    Print basic dataset information.
    """

    print("\nTrain shape:", train.shape)
    print("Test shape: ", test.shape)

    print("\nClass distribution:")
    print(train["Critico"].value_counts(normalize=False))
    print(train["Critico"].value_counts(normalize=True))