# ============================================================
# Configuration file for FD002 NASA Turbofan project
# ============================================================

from pathlib import Path

# ------------------------------------------------------------
# General parameters
# ------------------------------------------------------------

SEED = 42
RUL_THRESHOLD = 30
N_OP_CONDITIONS = 6
N_CV_SPLITS = 5

# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

DATA_DIR = Path("data")
OUTPUT_DIR = Path("results")

TRAIN_PATH = DATA_DIR / "train_FD002.txt"
TEST_PATH = DATA_DIR / "test_FD002.txt"

OUTPUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Column names
# ------------------------------------------------------------

ID_COL = "id"
CYCLE_COL = "cycle"

SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]

COLUMN_NAMES = [ID_COL, CYCLE_COL] + SETTING_COLS + SENSOR_COLS

# ------------------------------------------------------------
# Models selected for cross-validation
# ------------------------------------------------------------

CV_MODEL_NAMES = [
    "LogisticRegression",
    "HistGradientBoosting"
]

# ------------------------------------------------------------
# Cost-benefit assumptions
# ------------------------------------------------------------

COST_TN = 0
COST_FP = 5000       # Unnecessary maintenance
COST_FN = 100000     # Missed critical engine
COST_TP = 10000      # Correct preventive maintenance