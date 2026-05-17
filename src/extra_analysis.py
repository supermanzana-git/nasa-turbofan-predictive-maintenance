# ============================================================
# Extra analysis functions for FD002 NASA Turbofan project
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from src.config import (
    SEED,
    OUTPUT_DIR,
    ID_COL,
    COST_TN,
    COST_FP,
    COST_FN,
    COST_TP,
)

from src.feature_engineering import (
    build_features,
    select_feature_columns,
    align_features,
)

from src.model_training import (
    get_positive_probability,
    find_best_threshold,
    find_best_threshold_from_scores,
)

from src.plots import save_cost_benefit_curve


# ------------------------------------------------------------
# Cost-benefit analysis
# ------------------------------------------------------------

def run_cost_benefit_analysis(y_true, probas):
    """
    Evaluate total expected cost for different thresholds.
    """

    rows = []
    thresholds = np.arange(0.05, 0.96, 0.01)

    for threshold in thresholds:
        y_pred = (probas >= threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        total_cost = (
            tn * COST_TN
            + fp * COST_FP
            + fn * COST_FN
            + tp * COST_TP
        )

        rows.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "cost_TN": COST_TN,
            "cost_FP": COST_FP,
            "cost_FN": COST_FN,
            "cost_TP": COST_TP,
            "total_cost": total_cost,
            "expected_cost_per_record": total_cost / len(y_true),
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "f1_critical_class": f1_score(y_true, y_pred, pos_label=1),
        })

    cost_df = pd.DataFrame(rows)
    cost_df.to_csv(OUTPUT_DIR / "cost_benefit_thresholds.csv", index=False)

    save_cost_benefit_curve(
        cost_df,
        OUTPUT_DIR / "cost_benefit_curve.png",
    )

    best_row = cost_df.sort_values("total_cost").iloc[0]

    with open(OUTPUT_DIR / "cost_benefit_best_threshold.txt", "w") as f:
        f.write("Cost-benefit analysis\n")
        f.write("=====================\n\n")
        f.write(f"COST_TN = {COST_TN}\n")
        f.write(f"COST_FP = {COST_FP}\n")
        f.write(f"COST_FN = {COST_FN}\n")
        f.write(f"COST_TP = {COST_TP}\n\n")
        f.write(f"Best threshold by minimum cost: {best_row['threshold']:.2f}\n")
        f.write(f"Total cost: {best_row['total_cost']:.2f}\n")
        f.write(f"Expected cost per record: {best_row['expected_cost_per_record']:.2f}\n")
        f.write(f"Accuracy: {best_row['accuracy']:.4f}\n")
        f.write(f"F1 Macro: {best_row['f1_macro']:.4f}\n")
        f.write(f"F1 Critical Class: {best_row['f1_critical_class']:.4f}\n")
        f.write(f"TN: {int(best_row['TN'])}\n")
        f.write(f"FP: {int(best_row['FP'])}\n")
        f.write(f"FN: {int(best_row['FN'])}\n")
        f.write(f"TP: {int(best_row['TP'])}\n")

    print("\nCost-benefit analysis generated.")
    print(best_row[[
        "threshold",
        "total_cost",
        "expected_cost_per_record",
        "accuracy",
        "f1_macro",
        "FP",
        "FN",
        "TP",
        "TN",
    ]])

    return cost_df


# ------------------------------------------------------------
# Logistic decision boundary plot
# ------------------------------------------------------------

def save_logistic_decision_boundary(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_1,
    feature_2,
    output_path,
):
    """
    Save a two-variable logistic regression decision boundary plot.
    """

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])

    model.fit(X_train[[feature_1, feature_2]], y_train)

    x_min, x_max = np.percentile(X_val[feature_1], [1, 99])
    y_min, y_max = np.percentile(X_val[feature_2], [1, 99])

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 120),
        np.linspace(y_min, y_max, 120),
    )

    grid = pd.DataFrame({
        feature_1: xx.ravel(),
        feature_2: yy.ravel(),
    })

    zz = get_positive_probability(model, grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6, 5))

    contour = ax.contourf(
        xx,
        yy,
        zz,
        levels=20,
        alpha=0.6,
    )

    ax.contour(
        xx,
        yy,
        zz,
        levels=[0.50],
        linewidths=2,
    )

    ax.scatter(
        X_val[feature_1],
        X_val[feature_2],
        c=y_val,
        s=8,
        alpha=0.4,
    )

    ax.set_title("Logistic Regression Decision Boundary")
    ax.set_xlabel(feature_1)
    ax.set_ylabel(feature_2)

    fig.colorbar(contour, label="Predicted probability of Critical")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ------------------------------------------------------------
# Logistic regression analysis
# ------------------------------------------------------------

def run_logistic_regression_analysis(
    X_train,
    y_train,
    X_val,
    y_val,
    selected_cols,
):
    """
    Evaluate logistic regression using individual variables,
    a multivariable model, probability bins, and a decision boundary plot.
    """

    print("\nRunning logistic regression analysis...")

    base_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])

    # --------------------------------------------------------
    # Individual-variable logistic regression
    # --------------------------------------------------------

    single_rows = []

    for feature in selected_cols:
        if X_train[feature].nunique() <= 1:
            continue

        clf = clone(base_model)
        clf.fit(X_train[[feature]], y_train)

        probas = get_positive_probability(clf, X_val[[feature]])
        threshold, f1_macro = find_best_threshold(y_val, probas)
        y_pred = (probas >= threshold).astype(int)

        try:
            auc = roc_auc_score(y_val, probas)
        except ValueError:
            auc = np.nan

        coef = clf.named_steps["model"].coef_[0][0]

        single_rows.append({
            "feature": feature,
            "threshold": threshold,
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_macro,
            "f1_critical_class": f1_score(y_val, y_pred, pos_label=1),
            "roc_auc": auc,
            "coef_standardized": coef,
            "abs_coef_standardized": abs(coef),
            "odds_ratio": np.exp(coef),
        })

    single_df = pd.DataFrame(single_rows).sort_values(
        by="f1_macro",
        ascending=False,
    ).reset_index(drop=True)

    single_df.to_csv(
        OUTPUT_DIR / "logistic_single_variable_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Multivariable logistic regression
    # --------------------------------------------------------

    multi_model = clone(base_model)
    multi_model.fit(X_train[selected_cols], y_train)

    multi_probas = get_positive_probability(multi_model, X_val[selected_cols])
    multi_threshold, multi_f1 = find_best_threshold(y_val, multi_probas)
    multi_pred = (multi_probas >= multi_threshold).astype(int)

    coefs = multi_model.named_steps["model"].coef_[0]

    coef_df = pd.DataFrame({
        "feature": selected_cols,
        "coef_standardized": coefs,
        "abs_coef_standardized": np.abs(coefs),
        "odds_ratio": np.exp(coefs),
    }).sort_values(
        by="abs_coef_standardized",
        ascending=False,
    ).reset_index(drop=True)

    coef_df.to_csv(
        OUTPUT_DIR / "logistic_top_variables.csv",
        index=False,
    )

    with open(OUTPUT_DIR / "logistic_multivariable_summary.txt", "w") as f:
        f.write("Logistic regression multivariable summary\n")
        f.write("=========================================\n\n")
        f.write(f"Threshold: {multi_threshold:.2f}\n")
        f.write(f"Accuracy: {accuracy_score(y_val, multi_pred):.4f}\n")
        f.write(f"F1 Macro: {multi_f1:.4f}\n")
        f.write(f"F1 Critical Class: {f1_score(y_val, multi_pred, pos_label=1):.4f}\n\n")
        f.write("Classification report:\n")
        f.write(classification_report(
            y_val,
            multi_pred,
            target_names=["Healthy", "Critical"],
            digits=4,
        ))

    # --------------------------------------------------------
    # Probability bin analysis
    # --------------------------------------------------------

    probability_df = pd.DataFrame({
        "probability_critical": multi_probas,
        "real_class": y_val.values,
        "predicted_class": multi_pred,
    })

    probability_df["probability_bin"] = pd.cut(
        probability_df["probability_critical"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True,
    )

    probability_summary = (
        probability_df
        .groupby("probability_bin", observed=False)
        .agg(
            n_records=("real_class", "size"),
            mean_predicted_probability=("probability_critical", "mean"),
            observed_critical_rate=("real_class", "mean"),
        )
        .reset_index()
    )

    probability_summary.to_csv(
        OUTPUT_DIR / "logistic_probability_analysis.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Decision boundary plot
    # --------------------------------------------------------

    if len(single_df) >= 2:
        feature_1 = single_df.loc[0, "feature"]
        feature_2 = single_df.loc[1, "feature"]

        save_logistic_decision_boundary(
            X_train,
            y_train,
            X_val,
            y_val,
            feature_1,
            feature_2,
            OUTPUT_DIR / "logistic_decision_boundary.png",
        )

    print("Logistic regression analysis generated.")

    return single_df


# ------------------------------------------------------------
# Linear regression adapted as classifier
# ------------------------------------------------------------

def run_linear_regression_as_classifier_analysis(
    X_train,
    y_train,
    X_val,
    y_val,
    selected_cols,
    candidate_features,
):
    """
    Adapt linear regression models to binary classification.
    The continuous regression output is converted into classes
    using an optimized threshold.
    """

    print("\nRunning linear regression adapted as classifier...")

    rows = []

    regression_models = {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "RidgeRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
    }

    for model_name, model in regression_models.items():

        # ----------------------------------------------------
        # Individual-variable linear regression
        # ----------------------------------------------------

        for feature in candidate_features:
            if X_train[feature].nunique() <= 1:
                continue

            reg = clone(model)
            reg.fit(X_train[[feature]], y_train)

            scores = reg.predict(X_val[[feature]])
            threshold, f1_macro = find_best_threshold_from_scores(y_val, scores)
            y_pred = (scores >= threshold).astype(int)

            rows.append({
                "analysis_type": "single_variable",
                "model": model_name,
                "feature_set": feature,
                "threshold": threshold,
                "accuracy": accuracy_score(y_val, y_pred),
                "f1_macro": f1_macro,
                "f1_critical_class": f1_score(y_val, y_pred, pos_label=1),
                "n_features": 1,
            })

        # ----------------------------------------------------
        # Multivariable linear regression
        # ----------------------------------------------------

        reg = clone(model)
        reg.fit(X_train[selected_cols], y_train)

        scores = reg.predict(X_val[selected_cols])
        threshold, f1_macro = find_best_threshold_from_scores(y_val, scores)
        y_pred = (scores >= threshold).astype(int)

        rows.append({
            "analysis_type": "multivariable",
            "model": model_name,
            "feature_set": "all_selected_features",
            "threshold": threshold,
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_macro,
            "f1_critical_class": f1_score(y_val, y_pred, pos_label=1),
            "n_features": len(selected_cols),
        })

    lin_df = pd.DataFrame(rows).sort_values(
        by=["analysis_type", "f1_macro"],
        ascending=[True, False],
    ).reset_index(drop=True)

    lin_df.to_csv(
        OUTPUT_DIR / "linear_regression_as_classifier_results.csv",
        index=False,
    )

    print("Linear regression classifier analysis generated.")

    return lin_df


# ------------------------------------------------------------
# GroupKFold cross-validation
# ------------------------------------------------------------

def run_group_kfold_cross_validation(
    train_df,
    models,
    model_names,
    n_splits=5,
):
    """
    Run GroupKFold cross-validation by engine ID.
    This avoids leakage between cycles of the same engine.
    """

    print("\nRunning GroupKFold cross-validation...")

    rows = []
    groups = train_df[ID_COL]

    gkf = GroupKFold(n_splits=n_splits)

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(train_df, train_df["Critico"], groups=groups),
        start=1,
    ):
        print(f"\nCV Fold {fold}/{n_splits}")

        fold_train = train_df.iloc[train_idx].copy()
        fold_val = train_df.iloc[val_idx].copy()

        # ----------------------------------------------------
        # Feature engineering inside each fold
        # ----------------------------------------------------

        X_train_full, train_feat_df, fold_kmeans = build_features(
            fold_train,
            fit_kmeans=True,
        )

        X_val_full, val_feat_df, _ = build_features(
            fold_val,
            kmeans_model=fold_kmeans,
            fit_kmeans=False,
        )

        y_train = train_feat_df["Critico"].astype(int)
        y_val = val_feat_df["Critico"].astype(int)

        # ----------------------------------------------------
        # Feature selection inside each fold
        # ----------------------------------------------------

        fold_selected_cols, _, _ = select_feature_columns(
            X_train_full,
            corr_threshold=0.985,
        )

        X_train_fold = align_features(X_train_full, fold_selected_cols)
        X_val_fold = align_features(X_val_full, fold_selected_cols)

        # ----------------------------------------------------
        # Train selected models
        # ----------------------------------------------------

        for model_name in model_names:
            print(f"  Model: {model_name}")

            clf = clone(models[model_name])
            clf.fit(X_train_fold, y_train)

            probas = get_positive_probability(clf, X_val_fold)
            threshold, _ = find_best_threshold(y_val, probas)
            y_pred = (probas >= threshold).astype(int)

            cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()

            rows.append({
                "fold": fold,
                "model": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(y_val, y_pred),
                "f1_macro": f1_score(y_val, y_pred, average="macro"),
                "f1_critical_class": f1_score(y_val, y_pred, pos_label=1),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "n_features": len(fold_selected_cols),
            })

    # --------------------------------------------------------
    # Save fold-level results
    # --------------------------------------------------------

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(
        OUTPUT_DIR / "cross_validation_fold_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save summary results
    # --------------------------------------------------------

    summary_df = (
        cv_df
        .groupby("model")
        .agg({
            "threshold": ["mean", "std"],
            "accuracy": ["mean", "std"],
            "f1_macro": ["mean", "std"],
            "f1_critical_class": ["mean", "std"],
            "FP": "mean",
            "FN": "mean",
            "TP": "mean",
            "TN": "mean",
            "n_features": "mean",
        })
    )

    summary_df.columns = [
        "_".join(col).strip("_")
        for col in summary_df.columns.values
    ]

    summary_df = summary_df.reset_index().sort_values(
        by="f1_macro_mean",
        ascending=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "cross_validation_summary.csv",
        index=False,
    )

    print("\nCross-validation summary:")
    print(summary_df)

    return cv_df, summary_df
