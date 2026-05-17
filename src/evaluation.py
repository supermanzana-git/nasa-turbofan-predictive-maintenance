# ============================================================
# Evaluation and submission functions for FD002 project
# ============================================================

from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from src.config import (
    OUTPUT_DIR,
    ID_COL
)

from src.feature_engineering import (
    build_features,
    align_features
)

from src.model_training import get_positive_probability
from src.plots import save_confusion_matrix


# ------------------------------------------------------------
# Generate classification outputs
# ------------------------------------------------------------

def generate_classification_outputs(
    results_df,
    fitted_models,
    X_val,
    y_val
):
    """
    Save validation metrics, confusion matrix, and classification report
    for the best model.
    """

    # --------------------------------------------------------
    # Save model comparison table
    # --------------------------------------------------------

    results_df.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False
    )

    print("\nValidation results:")
    print(results_df)

    # --------------------------------------------------------
    # Select best model
    # --------------------------------------------------------

    best_model_name = results_df.loc[0, "model"]
    best_threshold = results_df.loc[0, "threshold"]

    print("\nBest model:", best_model_name)
    print("Best threshold:", best_threshold)

    best_model = fitted_models[best_model_name]

    # --------------------------------------------------------
    # Evaluate best model
    # --------------------------------------------------------

    val_probas = get_positive_probability(
        best_model,
        X_val
    )

    val_pred = (val_probas >= best_threshold).astype(int)

    cm = confusion_matrix(
        y_val,
        val_pred,
        labels=[0, 1]
    )

    save_confusion_matrix(
        cm,
        OUTPUT_DIR / "confusion_matrix_best_model.png"
    )

    report = classification_report(
        y_val,
        val_pred,
        target_names=["Healthy", "Critical"],
        digits=4
    )

    with open(
        OUTPUT_DIR / "classification_report_best_model.txt",
        "w"
    ) as f:
        f.write(report)

    print("\nClassification report - Best model:")
    print(report)

    return best_model_name, best_threshold, val_probas


# ------------------------------------------------------------
# Generate Kaggle submission
# ------------------------------------------------------------

def generate_submission(
    train,
    test_raw,
    models,
    best_model_name,
    best_threshold,
    selected_cols,
    kmeans_model
):
    """
    Train the best model using all training data and generate
    one prediction per test engine for Kaggle.
    """

    # --------------------------------------------------------
    # Train final model using all training data
    # --------------------------------------------------------

    print("\nTraining final model using all training data...")

    X_all_full, all_feat_df, _ = build_features(
        train,
        kmeans_model=kmeans_model,
        fit_kmeans=False
    )

    X_all = align_features(
        X_all_full,
        selected_cols
    )

    y_all = all_feat_df["Critico"].astype(int)

    final_model = clone(models[best_model_name])
    final_model.fit(X_all, y_all)

    # --------------------------------------------------------
    # Build test features
    # --------------------------------------------------------

    print("\nGenerating test predictions...")

    X_test_full, test_feat_df, _ = build_features(
        test_raw,
        kmeans_model=kmeans_model,
        fit_kmeans=False
    )

    X_test_full = align_features(
        X_test_full,
        selected_cols
    )

    # --------------------------------------------------------
    # Use last cycle of each engine
    # --------------------------------------------------------

    last_rows_idx = test_feat_df.groupby(ID_COL).tail(1).index

    X_test_last = X_test_full.loc[last_rows_idx]

    test_ids = (
        test_feat_df
        .loc[last_rows_idx, ID_COL]
        .astype(int)
        .values
    )

    # --------------------------------------------------------
    # Predict critical state
    # --------------------------------------------------------

    test_probas = get_positive_probability(
        final_model,
        X_test_last
    )

    test_pred = (test_probas >= best_threshold).astype(int)

    # --------------------------------------------------------
    # Save Kaggle submission
    # --------------------------------------------------------

    submission = (
        {
            "engine_id": test_ids,
            "Critico": test_pred
        }
    )

    import pandas as pd

    submission = pd.DataFrame(submission).sort_values("engine_id")

    submission_path = OUTPUT_DIR / "submission_fd002.csv"
    submission.to_csv(
        submission_path,
        index=False
    )

    print("\nSubmission file generated:")
    print(submission_path)

    print("\nSubmission preview:")
    print(submission.head(10))

    return submission