"""Train, evaluate, and persist ML models for all active cardiovascular conditions."""

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.conditions import ACTIVE_CONDITIONS, CAD_CONFIG, ConditionConfig
from src.preprocessing import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    SEVERITY_COLUMN,
    build_condition_preprocessor,
    build_preprocessor,
    load_condition_dataset,
    load_dataset,
    split_features_target,
)
from src.visualization import (
    plot_confusion_matrices,
    plot_decision_tree_diagram,
    plot_model_comparison,
    plot_roc_curves,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_candidate_models(balanced: bool = False) -> Dict[str, Dict[str, Any]]:
    """Return candidate scikit-learn classifiers and output suffixes."""
    cw = "balanced" if balanced else None
    return {
        "Decision Tree": {
            "slug": "decision_tree",
            "estimator": DecisionTreeClassifier(
                max_depth=4, min_samples_leaf=5, class_weight=cw, random_state=42
            ),
        },
        "Random Forest": {
            "slug": "random_forest",
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=7,
                min_samples_leaf=3,
                class_weight=cw,
                random_state=42,
            ),
        },
        "Support Vector Machine (SVM)": {
            "slug": "svm",
            "estimator": SVC(
                kernel="rbf", C=1.0, probability=True, class_weight=cw, random_state=42
            ),
        },
        "Logistic Regression": {
            "slug": "logistic_regression",
            "estimator": LogisticRegression(
                max_iter=1000, class_weight=cw, random_state=42
            ),
        },
    }


def compute_baseline_profile(
    X_train: pd.DataFrame, config: ConditionConfig
) -> Dict[str, Any]:
    """Compute training-set median/mode baseline values for feature attribution."""
    baseline: Dict[str, Any] = {}
    for col in config.numeric_features:
        baseline[col] = float(X_train[col].median())
    for col in config.binary_features + config.categorical_features:
        mode_series = X_train[col].dropna().mode()
        baseline[col] = float(mode_series.iloc[0]) if not mode_series.empty else 0.0
    return baseline


def train_severity_classifier(df: pd.DataFrame) -> Dict[str, Any]:
    """Train a multi-class angiographic CAD severity model on CAD-positive patients."""
    pos_df = df[df["target"] == 1].copy()
    X_train, X_test, y_train, y_test = split_features_target(
        pos_df, target_col=SEVERITY_COLUMN, test_size=0.2, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    severity_results = []
    trained_severity = {}

    for model_name, spec in build_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clone(spec["estimator"])),
            ]
        )
        cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        severity_results.append(
            {
                "model": model_name,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
                "cv_macro_f1_mean": round(float(cv_f1.mean()), 4),
                "cv_macro_f1_std": round(float(cv_f1.std()), 4),
            }
        )
        trained_severity[model_name] = pipeline

    best_sev = max(
        severity_results, key=lambda row: (row["cv_macro_f1_mean"], row["accuracy"])
    )
    best_sev_name = best_sev["model"]
    joblib.dump(trained_severity[best_sev_name], MODELS_DIR / "severity_model.joblib")

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_positive_rows": int(len(pos_df)),
        "best_model": best_sev_name,
        "models": severity_results,
    }


def evaluate_condition(
    config: ConditionConfig, dataset_path: Path | None = None
) -> Dict[str, Any]:
    """Train and evaluate candidate models for one active cardiovascular condition."""
    df = load_condition_dataset(config, dataset_path=dataset_path)
    X_train, X_test, y_train, y_test = split_features_target(
        df,
        target_col=config.target_column,
        feature_cols=config.all_features,
        test_size=0.2,
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pos_ratio = float(y_train.mean())
    use_balanced = pos_ratio < 0.30 or pos_ratio > 0.70

    results: List[Dict[str, Any]] = []
    roc_data: Dict[str, Dict[str, Any]] = {}
    cms: Dict[str, List[List[int]]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, spec in build_candidate_models(balanced=use_balanced).items():
        preprocessor = build_condition_preprocessor(
            config.numeric_features,
            config.binary_features,
            config.categorical_features,
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clone(spec["estimator"])),
            ]
        )

        cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        test_auc = float(roc_auc_score(y_test, y_prob))

        results.append(
            {
                "model": model_name,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(test_auc, 4),
                "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
                "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            }
        )
        roc_data[model_name] = {
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
            "auc": round(test_auc, 4),
        }
        cms[model_name] = confusion_matrix(y_test, y_pred).tolist()
        trained_pipelines[model_name] = pipeline

        # Preserve CAD legacy filenames while saving namespaced models for every condition
        if config.key == "cad":
            joblib.dump(pipeline, MODELS_DIR / f"{spec['slug']}.joblib")
        joblib.dump(pipeline, MODELS_DIR / f"{config.key}_{spec['slug']}.joblib")

    best_entry = max(results, key=lambda row: (row["roc_auc"], row["f1_score"]))
    best_model_name = best_entry["model"]

    if config.key == "cad":
        joblib.dump(trained_pipelines[best_model_name], MODELS_DIR / "best_model.joblib")
    joblib.dump(
        trained_pipelines[best_model_name], MODELS_DIR / f"{config.key}_best.joblib"
    )

    # Save visual reports per condition
    prefix = "" if config.key == "cad" else f"{config.key}_"
    plot_model_comparison(results).savefig(REPORTS_DIR / f"{prefix}model_comparison.png", dpi=150)
    plot_roc_curves(roc_data).savefig(REPORTS_DIR / f"{prefix}roc_curves.png", dpi=150)
    plot_confusion_matrices(cms).savefig(REPORTS_DIR / f"{prefix}confusion_matrices.png", dpi=150)
    if config.key == "cad":
        plot_decision_tree_diagram(trained_pipelines["Decision Tree"]).savefig(
            REPORTS_DIR / "decision_tree.png", dpi=150
        )

    summary: Dict[str, Any] = {
        "condition_key": config.key,
        "condition_name": config.name,
        "dataset": {
            "name": config.dataset_name,
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_cases": int((df[config.target_column] == 1).sum()),
            "negative_cases": int((df[config.target_column] == 0).sum()),
        },
        "best_model": best_model_name,
        "models": results,
        "confusion_matrices": cms,
        "roc_curves": roc_data,
        "baseline_profile": compute_baseline_profile(X_train, config),
    }

    if config.key == "cad":
        summary["severity_staging"] = train_severity_classifier(df)

    return summary


def train_and_evaluate(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict[str, Any]:
    """Train all active cardiovascular condition modules and persist reports."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, Any] = {}
    for cfg in ACTIVE_CONDITIONS:
        ds_path = dataset_path if cfg.key == "cad" else None
        summary = evaluate_condition(cfg, dataset_path=ds_path)
        all_summaries[cfg.key] = summary

    # Preserve reports/metrics.json for CAD backwards compatibility
    with (REPORTS_DIR / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(all_summaries["cad"], fh, indent=2)

    with (REPORTS_DIR / "multi_condition_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(all_summaries, fh, indent=2)

    return all_summaries


if __name__ == "__main__":
    all_output = train_and_evaluate()
    for key, output in all_output.items():
        print(f"\n=== {output['condition_name']} ({output['dataset']['rows']} rows) ===")
        print(f"Best Model: {output['best_model']}")
        for row in output["models"]:
            print(
                f"  - {row['model']}: Acc={row['accuracy']:.4f}, "
                f"F1={row['f1_score']:.4f}, ROC-AUC={row['roc_auc']:.4f} "
                f"(5-fold CV AUC={row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f})"
            )
