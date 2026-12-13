"""Data loading, schema definitions, and leakage-free preprocessing pipelines."""

from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.conditions import CAD_CONFIG, ConditionConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "heart.csv"

TARGET_COLUMN = "target"
SEVERITY_COLUMN = "severity_grade"

NUMERIC_FEATURES = CAD_CONFIG.numeric_features
BINARY_FEATURES = CAD_CONFIG.binary_features
CATEGORICAL_FEATURES = CAD_CONFIG.categorical_features
ALL_FEATURES = CAD_CONFIG.all_features

# Clinical metadata used by CAD validation, reporting, and UI
CHEST_PAIN_OPTIONS = {
    1.0: "Typical Angina",
    2.0: "Atypical Angina",
    3.0: "Non-Anginal Pain",
    4.0: "Asymptomatic",
}

RESTECG_OPTIONS = {
    0.0: "Normal",
    1.0: "ST-T Wave Abnormality",
    2.0: "Left Ventricular Hypertrophy",
}

SLOPE_OPTIONS = {
    1.0: "Upsloping",
    2.0: "Flat",
    3.0: "Downsloping",
}

THAL_OPTIONS = {
    3.0: "Normal",
    6.0: "Fixed Defect",
    7.0: "Reversible Defect",
}

SEVERITY_LABELS = {
    0: "Stage 0 – No Significant Narrowing (<50%)",
    1: "Stage 1 – Mild Coronary Artery Disease",
    2: "Stage 2 – Moderate Coronary Artery Disease",
    3: "Stage 3–4 – Severe / Multi-Vessel CAD",
}


def load_condition_dataset(
    config: ConditionConfig, dataset_path: Optional[Path] = None
) -> pd.DataFrame:
    """Load and validate a condition's CSV dataset."""
    path = dataset_path or config.dataset_path
    df = pd.read_csv(path)
    expected = set(config.all_features + [config.target_column])
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"{config.name} dataset is missing required columns: {sorted(missing_cols)}"
        )
    return df


def load_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the Cleveland Heart Disease (CAD) dataset from CSV."""
    return load_condition_dataset(CAD_CONFIG, dataset_path=dataset_path)


def split_features_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    feature_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into stratified training and test sets."""
    cols = feature_cols or ALL_FEATURES
    X = df[cols].copy()
    y = df[target_col].astype(int).copy()
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_condition_preprocessor(
    numeric_features: List[str],
    binary_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer for arbitrary clinical feature groups."""
    transformers = []

    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )

    if binary_features:
        transformers.append(
            (
                "bin",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
                binary_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for the Coronary Artery Disease (CAD) module."""
    return build_condition_preprocessor(
        NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES
    )
