# ============================================================
# FD002 NASA Turbofan - Main Workflow
# ============================================================

import pandas as pd

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    OUTPUT_DIR,
    RUL_THRESHOLD,
    CV_MODEL_NAMES,
    N_CV_SPLITS
)

from src.data_processing import (
    load_cmaps_file,
    add_rul_and_target,
    split_by_engine,
    print_dataset_summary
)

from src.feature_engineering import (
    build_features,
    select_feature_columns,
    align_features
)

from src.model_training import (
    get_models,
    evaluate_models
)

from src.evaluation import (
    generate_classification_outputs,
    generate_submission
)

from src.extra_analysis import (
    run_cost_benefit_analysis,
    run_logistic_regression_analysis,
    run_linear_regression_as_classifier_analysis,
    run_group_kfold_cross_validation
)


def main():

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("Loading data...")

    train_raw = load_cmaps_file(TRAIN_PATH)
    test_raw = load_cmaps_file(TEST_PATH)

    train = add_rul_and_target(
        train_raw,
        threshold=RUL_THRESHOLD
    )

    print_dataset_summary(
        train,
        test_raw
    )

    # --------------------------------------------------------
    # Split data by engine ID
    # --------------------------------------------------------

    train_part, val_part = split_by_engine(
        train,
        test_size=0.20
    )

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    X_train_full, train_feat_df, kmeans_model = build_features(
        train_part,
        fit_kmeans=True
    )

    X_val_full, val_feat_df, _ = build_features(
        val_part,
        kmeans_model=kmeans_model,
        fit_kmeans=False
    )

    y_train = train_feat_df["Critico"].astype(int)
    y_val = val_feat_df["Critico"].astype(int)

    # --------------------------------------------------------
    # Feature selection
    # --------------------------------------------------------

    selected_cols, low_info_cols, high_corr_cols = select_feature_columns(
        X_train_full,
        corr_threshold=0.985
    )

    X_train = align_features(
        X_train_full,
        selected_cols
    )

    X_val = align_features(
        X_val_full,
        selected_cols
    )

    print("\nOriginal number of features:", X_train_full.shape[1])
    print("Selected number of features:", len(selected_cols))
    print("Removed low-information features:", len(low_info_cols))
    print("Removed high-correlation features:", len(high_corr_cols))

    pd.Series(selected_cols).to_csv(
        OUTPUT_DIR / "selected_features.csv",
        index=False,
        header=["feature"]
    )

    # --------------------------------------------------------
    # Train and evaluate models
    # --------------------------------------------------------

    models = get_models()

    results_df, fitted_models = evaluate_models(
        models,
        X_train,
        y_train,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # Save validation outputs
    # --------------------------------------------------------

    best_model_name, best_threshold, val_probas = generate_classification_outputs(
        results_df,
        fitted_models,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # Cost-benefit analysis
    # --------------------------------------------------------

    run_cost_benefit_analysis(
        y_val,
        val_probas
    )

    # --------------------------------------------------------
    # Logistic regression analysis
    # --------------------------------------------------------

    logistic_single_df = run_logistic_regression_analysis(
        X_train,
        y_train,
        X_val,
        y_val,
        selected_cols
    )

    # --------------------------------------------------------
    # Linear regression adapted as classifier
    # --------------------------------------------------------

    candidate_features = logistic_single_df.head(30)["feature"].tolist()

    run_linear_regression_as_classifier_analysis(
        X_train,
        y_train,
        X_val,
        y_val,
        selected_cols,
        candidate_features
    )

    # --------------------------------------------------------
    # GroupKFold cross-validation
    # --------------------------------------------------------

    run_group_kfold_cross_validation(
        train,
        models,
        model_names=CV_MODEL_NAMES,
        n_splits=N_CV_SPLITS
    )

    # --------------------------------------------------------
    # Final training and Kaggle submission
    # --------------------------------------------------------

    generate_submission(
        train,
        test_raw,
        models,
        best_model_name,
        best_threshold,
        selected_cols,
        kmeans_model
    )

    # --------------------------------------------------------
    # End of workflow
    # --------------------------------------------------------

    print("\nDone.")
    print("Generated files are available in the results folder.")


if __name__ == "__main__":
    main()