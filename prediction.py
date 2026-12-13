"""Model loading, multi-condition inference, and feature attribution helpers."""

import json
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from src.conditions import CONDITION_REGISTRY, ConditionConfig
from src.preprocessing import (
    ALL_FEATURES,
    CHEST_PAIN_OPTIONS,
    PROJECT_ROOT,
    RESTECG_OPTIONS,
    SEVERITY_LABELS,
    SLOPE_OPTIONS,
    THAL_OPTIONS,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
MULTI_METRICS_PATH = REPORTS_DIR / "multi_condition_metrics.json"
SEVERITY_MODEL_FILENAME = "severity_model.joblib"

MODEL_FILES = {
    "Best Model (Auto-Selected)": "best_model.joblib",
    "Random Forest": "random_forest.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Support Vector Machine (SVM)": "svm.joblib",
    "Decision Tree": "decision_tree.joblib",
}

MODEL_SLUGS = {
    "Best Model (Auto-Selected)": "best",
    "Random Forest": "random_forest",
    "Logistic Regression": "logistic_regression",
    "Support Vector Machine (SVM)": "svm",
    "Decision Tree": "decision_tree",
}


def load_metrics() -> Dict[str, Any]:
    """Load saved CAD evaluation metrics JSON from reports/ if available."""
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_metrics() -> Dict[str, Any]:
    """Load evaluation metrics for all active cardiovascular conditions."""
    if not MULTI_METRICS_PATH.exists():
        cad = load_metrics()
        return {"cad": cad} if cad else {}
    with MULTI_METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def available_models() -> List[str]:
    """Return display names of trained CAD models currently saved on disk."""
    return available_models_for_condition("cad")


def available_models_for_condition(condition_key: str) -> List[str]:
    """Return display names of trained models available for a specific condition."""
    models: List[str] = []
    for label, slug in MODEL_SLUGS.items():
        namespaced = MODELS_DIR / f"{condition_key}_{slug}.joblib"
        legacy = MODELS_DIR / MODEL_FILES[label]
        if namespaced.exists() or (condition_key == "cad" and legacy.exists()):
            models.append(label)
    return models


def load_model(model_label: str = "Best Model (Auto-Selected)"):
    """Load a serialized CAD scikit-learn Pipeline by display label."""
    return load_condition_model("cad", model_label=model_label)


def load_condition_model(
    condition_key: str, model_label: str = "Best Model (Auto-Selected)"
):
    """Load a serialized scikit-learn Pipeline for a given condition and model label."""
    if model_label not in MODEL_SLUGS:
        raise ValueError(f"Unknown model label: {model_label}")
    slug = MODEL_SLUGS[model_label]
    namespaced = MODELS_DIR / f"{condition_key}_{slug}.joblib"
    if namespaced.exists():
        return joblib.load(namespaced)
    if condition_key == "cad":
        legacy = MODELS_DIR / MODEL_FILES[model_label]
        if legacy.exists():
            return joblib.load(legacy)
    raise FileNotFoundError(
        f"Model artifact not found for '{condition_key}' ({model_label}). Run train_model.py first."
    )


def load_severity_model():
    """Load the serialized multi-class CAD severity staging model if available."""
    model_path = MODELS_DIR / SEVERITY_MODEL_FILENAME
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def classify_risk_tier(probability: float) -> Tuple[str, str]:
    """Map predicted probability to Low, Moderate, or High risk category."""
    if probability < 0.35:
        return "Low Risk", "low"
    if probability < 0.65:
        return "Moderate Risk", "moderate"
    return "High Risk", "high"


def compute_feature_contributions(
    model,
    input_df: pd.DataFrame,
    config: ConditionConfig,
    baseline_profile: Dict[str, float],
    top_n: int = 6,
) -> List[Dict[str, Any]]:
    """Compute per-patient feature contributions via single-feature baseline perturbation."""
    if not baseline_profile or not hasattr(model, "predict_proba"):
        return []

    base_prob = float(model.predict_proba(input_df)[0][1])
    field_labels = {f.name: f.label for f in config.fields}
    contributions: List[Dict[str, Any]] = []

    for col in config.all_features:
        if col not in baseline_profile:
            continue
        perturbed = input_df.copy()
        perturbed[col] = baseline_profile[col]
        alt_prob = float(model.predict_proba(perturbed)[0][1])
        delta_pct = (base_prob - alt_prob) * 100.0
        contributions.append(
            {
                "feature": col,
                "label": field_labels.get(col, col),
                "entered_value": input_df[col].iloc[0],
                "impact_pct": round(delta_pct, 2),
                "abs_impact": abs(delta_pct),
                "direction": "Increases Risk" if delta_pct > 0.2 else (
                    "Lowers Risk" if delta_pct < -0.2 else "Minimal Impact"
                ),
            }
        )

    contributions.sort(key=lambda item: item["abs_impact"], reverse=True)
    return contributions[:top_n]


def summarize_clinical_indicators(patient_data: Dict[str, float]) -> List[Dict[str, str]]:
    """Summarize observable CAD clinical risk indicators from entered inputs."""
    indicators: List[Dict[str, str]] = []

    cp_val = float(patient_data.get("cp", 1.0))
    cp_label = CHEST_PAIN_OPTIONS.get(cp_val, "Unknown")
    if cp_val == 4.0:
        indicators.append(
            {
                "factor": "Chest Pain Profile",
                "finding": f"{cp_label} (silent ischemia risk in UCI cohort)",
                "level": "elevated",
            }
        )
    elif cp_val == 1.0:
        indicators.append(
            {
                "factor": "Chest Pain Profile",
                "finding": f"{cp_label} (classic exertional angina)",
                "level": "elevated",
            }
        )
    else:
        indicators.append({"factor": "Chest Pain Profile", "finding": cp_label, "level": "normal"})

    restecg_val = float(patient_data.get("restecg", 0.0))
    indicators.append(
        {
            "factor": "Resting ECG",
            "finding": RESTECG_OPTIONS.get(restecg_val, "Unknown"),
            "level": "elevated" if restecg_val > 0 else "normal",
        }
    )

    exang_val = int(patient_data.get("exang", 0))
    oldpeak_val = float(patient_data.get("oldpeak", 0.0))
    slope_val = float(patient_data.get("slope", 1.0))
    if exang_val == 1 or oldpeak_val >= 1.0 or slope_val >= 2.0:
        parts = []
        if exang_val == 1:
            parts.append("Exercise-induced angina present")
        if oldpeak_val >= 1.0:
            parts.append(f"ST depression {oldpeak_val:.1f} mm")
        if slope_val >= 2.0:
            parts.append(f"{SLOPE_OPTIONS.get(slope_val, '')} ST slope")
        indicators.append(
            {
                "factor": "Exercise Stress / Ischemia Signs",
                "finding": "; ".join(parts),
                "level": "elevated",
            }
        )
    else:
        indicators.append(
            {
                "factor": "Exercise Stress / Ischemia Signs",
                "finding": "No exercise angina; normal ST response",
                "level": "normal",
            }
        )

    ca_val = int(patient_data.get("ca", 0))
    indicators.append(
        {
            "factor": "Fluoroscopy Major Vessels (ca)",
            "finding": f"{ca_val} major vessel(s) colored",
            "level": "elevated" if ca_val > 0 else "normal",
        }
    )

    thal_val = float(patient_data.get("thal", 3.0))
    indicators.append(
        {
            "factor": "Thalassemia Perfusion Scan",
            "finding": THAL_OPTIONS.get(thal_val, "Unknown"),
            "level": "elevated" if thal_val in (6.0, 7.0) else "normal",
        }
    )

    trestbps = float(patient_data.get("trestbps", 120.0))
    chol = float(patient_data.get("chol", 200.0))
    fbs = int(patient_data.get("fbs", 0))
    metabolic_flags = []
    if trestbps >= 140:
        metabolic_flags.append(f"Elevated BP ({int(trestbps)} mm Hg)")
    if chol >= 240:
        metabolic_flags.append(f"High cholesterol ({int(chol)} mg/dl)")
    if fbs == 1:
        metabolic_flags.append("Fasting blood sugar > 120 mg/dl")
    indicators.append(
        {
            "factor": "Vitals & Metabolic Risk",
            "finding": "; ".join(metabolic_flags) if metabolic_flags else "Within standard range",
            "level": "elevated" if metabolic_flags else "normal",
        }
    )
    return indicators


def summarize_condition_indicators(
    condition_key: str, patient_data: Dict[str, float]
) -> List[Dict[str, str]]:
    """Return condition-specific clinical risk observations from entered inputs."""
    if condition_key == "cad":
        return summarize_clinical_indicators(patient_data)

    indicators: List[Dict[str, str]] = []
    if condition_key == "heart_failure":
        ef = float(patient_data.get("ejection_fraction", 55))
        cr = float(patient_data.get("serum_creatinine", 1.0))
        na = float(patient_data.get("serum_sodium", 140))
        cpk = float(patient_data.get("creatinine_phosphokinase", 150))
        indicators.append(
            {
                "factor": "Ejection Fraction (LVEF)",
                "finding": f"{int(ef)}% ({'Reduced (<40%)' if ef < 40 else 'Borderline (40-49%)' if ef < 50 else 'Preserved (>=50%)'})",
                "level": "elevated" if ef < 45 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "Renal Function (Serum Creatinine)",
                "finding": f"{cr:.1f} mg/dL",
                "level": "elevated" if cr >= 1.5 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "Electrolytes (Serum Sodium)",
                "finding": f"{int(na)} mEq/L",
                "level": "elevated" if na < 135 or na > 145 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "CPK Enzyme",
                "finding": f"{int(cpk)} mcg/L",
                "level": "elevated" if cpk > 300 else "normal",
            }
        )
        comorb = [
            name
            for key, name in [
                ("anaemia", "Anaemia"),
                ("diabetes", "Diabetes"),
                ("high_blood_pressure", "Hypertension"),
                ("smoking", "Smoking"),
            ]
            if int(patient_data.get(key, 0)) == 1
        ]
        indicators.append(
            {
                "factor": "Comorbidities",
                "finding": ", ".join(comorb) if comorb else "None reported",
                "level": "elevated" if comorb else "normal",
            }
        )

    elif condition_key == "arrhythmia":
        hr = int(patient_data.get("heart_rate", 72))
        qrs = int(patient_data.get("qrs_duration", 85))
        pr = int(patient_data.get("pr_interval", 160))
        qt = int(patient_data.get("qt_interval", 370))
        qrs_ang = int(patient_data.get("qrs_angle", 40))
        indicators.append(
            {
                "factor": "Heart Rate",
                "finding": f"{hr} bpm ({'Bradycardia (<60)' if hr < 60 else 'Tachycardia (>100)' if hr > 100 else 'Normal 60-100 bpm'})",
                "level": "elevated" if hr < 60 or hr > 100 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "QRS Duration",
                "finding": f"{qrs} msec ({'Prolonged (>=120 ms)' if qrs >= 120 else 'Borderline' if qrs > 100 else 'Normal'})",
                "level": "elevated" if qrs > 105 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "P-R Interval",
                "finding": f"{pr} msec ({'Prolonged (>200 ms)' if pr > 200 else 'Short (<120 ms)' if 0 < pr < 120 else 'Normal'})",
                "level": "elevated" if pr > 200 or (0 < pr < 120) else "normal",
            }
        )
        indicators.append(
            {
                "factor": "Q-T Interval",
                "finding": f"{qt} msec",
                "level": "elevated" if qt >= 440 or qt < 320 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "QRS Frontal Axis",
                "finding": f"{qrs_ang}°",
                "level": "elevated" if qrs_ang < -30 or qrs_ang > 90 else "normal",
            }
        )

    elif condition_key == "myocardial_infarction":
        sbp = int(patient_data.get("S_AD_ORIT", 120))
        dbp = int(patient_data.get("D_AD_ORIT", 80))
        shock = int(patient_data.get("K_SH_POST", 0))
        edema = int(patient_data.get("O_L_POST", 0))
        afib = int(patient_data.get("ritm_ecg_p_02", 0))
        k_val = float(patient_data.get("K_BLOOD", 4.2))
        cpk = float(patient_data.get("KFK_BLOOD", 1.0))

        indicators.append(
            {
                "factor": "Admission Hemodynamics",
                "finding": f"BP {sbp}/{dbp} mm Hg"
                + ("; Cardiogenic shock" if shock == 1 else "")
                + ("; Pulmonary edema" if edema == 1 else ""),
                "level": "elevated" if shock == 1 or edema == 1 or sbp < 95 else "normal",
            }
        )
        territories = [
            name
            for col, name in [
                ("ant_im", "Anterior"),
                ("lat_im", "Lateral"),
                ("inf_im", "Inferior"),
                ("post_im", "Posterior"),
            ]
            if float(patient_data.get(col, 0.0)) > 0
        ]
        indicators.append(
            {
                "factor": "ECG Infarct Involvement",
                "finding": ", ".join(territories) if territories else "No ST/Q localization selected",
                "level": "elevated" if territories else "normal",
            }
        )
        indicators.append(
            {
                "factor": "Rhythm & Electrolytes",
                "finding": f"K+ {k_val:.1f} mmol/L" + ("; Atrial fibrillation" if afib == 1 else ""),
                "level": "elevated" if afib == 1 or k_val < 3.5 or k_val > 5.2 else "normal",
            }
        )
        indicators.append(
            {
                "factor": "Myocardial Enzyme (CPK)",
                "finding": f"{cpk:.1f} (×0.1 IU/L)",
                "level": "elevated" if cpk >= 2.5 else "normal",
            }
        )

    return indicators


def predict_condition(
    condition_key: str,
    patient_data: Dict[str, float],
    model_label: str = "Best Model (Auto-Selected)",
) -> Dict[str, Any]:
    """Run risk assessment, feature attribution, and clinical indicator analysis for a condition."""
    config = CONDITION_REGISTRY[condition_key]
    if config.status != "active":
        raise ValueError(f"{config.name} does not have a trained model yet.")

    model = load_condition_model(condition_key, model_label=model_label)
    input_df = pd.DataFrame([patient_data], columns=config.all_features)
    prediction = int(model.predict(input_df)[0])

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_df)[0][1])
    else:
        probability = float(prediction)

    risk_tier, risk_css = classify_risk_tier(probability)

    all_metrics = load_all_metrics()
    baseline = all_metrics.get(condition_key, {}).get("baseline_profile", {})
    contributions = compute_feature_contributions(model, input_df, config, baseline)

    positive_labels = {
        "cad": "Coronary Artery Disease (CAD) Risk Detected",
        "heart_failure": "Elevated Heart Failure Adverse Event Risk",
        "arrhythmia": "Cardiac Arrhythmia Pattern Detected",
        "myocardial_infarction": "High Post-MI Complication / Mortality Risk",
    }
    negative_labels = {
        "cad": "No Coronary Artery Disease Detected",
        "heart_failure": "Lower Follow-Up Heart Failure Risk",
        "arrhythmia": "Normal Sinus Rhythm Pattern",
        "myocardial_infarction": "Lower Post-MI Severe Outcome Risk",
    }

    result: Dict[str, Any] = {
        "condition_key": condition_key,
        "condition_name": config.name,
        "prediction": prediction,
        "label": positive_labels[condition_key] if prediction == 1 else negative_labels[condition_key],
        "condition_scope": config.scope_description,
        "probability": probability,
        "risk_tier": risk_tier,
        "risk_css": risk_css,
        "feature_contributions": contributions,
        "clinical_indicators": summarize_condition_indicators(condition_key, patient_data),
        "severity_stage": 0,
        "severity_label": "",
        "severity_probabilities": {},
    }

    if condition_key == "cad":
        severity_stage = 0
        severity_label = SEVERITY_LABELS[0]
        severity_probs: Dict[str, float] = {}
        if prediction == 1:
            severity_model = load_severity_model()
            if severity_model is not None:
                severity_stage = int(severity_model.predict(input_df)[0])
                severity_label = SEVERITY_LABELS.get(severity_stage, f"Stage {severity_stage}")
                if hasattr(severity_model, "predict_proba"):
                    probs = severity_model.predict_proba(input_df)[0]
                    classes = severity_model.classes_
                    severity_probs = {
                        SEVERITY_LABELS.get(int(cls), f"Stage {int(cls)}"): round(float(p), 4)
                        for cls, p in zip(classes, probs)
                    }
        result["severity_stage"] = severity_stage
        result["severity_label"] = severity_label
        result["severity_probabilities"] = severity_probs

    return result


def predict_single(
    patient_data: Dict[str, float],
    model_label: str = "Best Model (Auto-Selected)",
) -> Dict[str, Any]:
    """Backwards-compatible CAD single-patient prediction wrapper."""
    return predict_condition("cad", patient_data, model_label=model_label)


def predict_condition_batch(
    condition_key: str,
    df: pd.DataFrame,
    model_label: str = "Best Model (Auto-Selected)",
) -> pd.DataFrame:
    """Run batch risk scoring for a condition DataFrame."""
    config = CONDITION_REGISTRY[condition_key]
    missing = [col for col in config.all_features if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required feature columns: {missing}")

    model = load_condition_model(condition_key, model_label=model_label)
    features_df = df[config.all_features].copy()
    preds = model.predict(features_df).astype(int)
    probs = (
        model.predict_proba(features_df)[:, 1]
        if hasattr(model, "predict_proba")
        else preds.astype(float)
    )

    result = df.copy()
    result["predicted_risk_class"] = preds
    result["predicted_probability"] = probs.round(4)
    result["risk_tier"] = [classify_risk_tier(float(p))[0] for p in probs]

    if condition_key == "cad":
        severity_model = load_severity_model()
        if severity_model is not None:
            sev_preds = severity_model.predict(features_df).astype(int)
            result["estimated_severity_stage"] = [
                SEVERITY_LABELS[0] if p == 0 else SEVERITY_LABELS.get(int(s), f"Stage {int(s)}")
                for p, s in zip(preds, sev_preds)
            ]

    return result


def predict_batch(
    df: pd.DataFrame,
    model_label: str = "Best Model (Auto-Selected)",
) -> pd.DataFrame:
    """Backwards-compatible CAD batch prediction wrapper."""
    return predict_condition_batch("cad", df, model_label=model_label)
