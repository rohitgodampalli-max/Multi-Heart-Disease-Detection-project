"""Registry of cardiovascular conditions, datasets, schemas, and clinical presets."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"


@dataclass(frozen=True)
class FeatureField:
    """UI and validation specification for a single clinical input field."""

    name: str
    label: str
    kind: str  # "int", "float", "binary", "select"
    min_val: float = 0.0
    max_val: float = 100.0
    step: float = 1.0
    options: Dict[Any, str] = field(default_factory=dict)
    section: str = "Clinical Parameters"
    help_text: str = ""


@dataclass(frozen=True)
class ConditionConfig:
    """Configuration for a cardiovascular assessment module."""

    key: str
    name: str
    status: str  # "active" or "awaiting_dataset"
    dataset_name: str
    dataset_file: str
    target_column: str
    scope_description: str
    numeric_features: List[str] = field(default_factory=list)
    binary_features: List[str] = field(default_factory=list)
    categorical_features: List[str] = field(default_factory=list)
    fields: List[FeatureField] = field(default_factory=list)
    low_risk_preset: Dict[str, Any] = field(default_factory=dict)
    high_risk_preset: Dict[str, Any] = field(default_factory=dict)
    required_data_notes: str = ""
    recommended_clinical_features: List[str] = field(default_factory=list)

    @property
    def all_features(self) -> List[str]:
        return self.numeric_features + self.binary_features + self.categorical_features

    @property
    def dataset_path(self) -> Path:
        return DATASET_DIR / self.dataset_file


CAD_CONFIG = ConditionConfig(
    key="cad",
    name="Coronary Artery Disease (CAD)",
    status="active",
    dataset_name="UCI Cleveland Heart Disease (303 records)",
    dataset_file="heart.csv",
    target_column="target",
    scope_description="Screens for significant coronary artery narrowing (>50% angiographic stenosis) and estimates angiographic severity stage.",
    numeric_features=["age", "trestbps", "chol", "thalach", "oldpeak", "ca"],
    binary_features=["sex", "fbs", "exang"],
    categorical_features=["cp", "restecg", "slope", "thal"],
    fields=[
        FeatureField("age", "Age (years)", "int", 18, 100, 1, section="1. Demographics & Vitals"),
        FeatureField(
            "sex",
            "Sex",
            "select",
            options={1: "Male (1)", 0: "Female (0)"},
            section="1. Demographics & Vitals",
        ),
        FeatureField(
            "trestbps", "Resting BP (mm Hg)", "int", 80, 240, 1, section="1. Demographics & Vitals"
        ),
        FeatureField(
            "chol", "Serum Cholesterol (mg/dl)", "int", 100, 600, 1, section="1. Demographics & Vitals"
        ),
        FeatureField(
            "cp",
            "Chest Pain Type (cp)",
            "select",
            options={
                1.0: "1 - Typical Angina",
                2.0: "2 - Atypical Angina",
                3.0: "3 - Non-Anginal Pain",
                4.0: "4 - Asymptomatic",
            },
            section="2. Symptoms & Resting ECG",
        ),
        FeatureField(
            "fbs",
            "Fasting Blood Sugar > 120 mg/dl",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="2. Symptoms & Resting ECG",
        ),
        FeatureField(
            "restecg",
            "Resting ECG (restecg)",
            "select",
            options={
                0.0: "0 - Normal",
                1.0: "1 - ST-T Wave Abnormality",
                2.0: "2 - Left Ventricular Hypertrophy",
            },
            section="2. Symptoms & Resting ECG",
        ),
        FeatureField(
            "thalach",
            "Max Heart Rate Achieved (bpm)",
            "int",
            60,
            230,
            1,
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
        FeatureField(
            "exang",
            "Exercise-Induced Angina (exang)",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
        FeatureField(
            "oldpeak",
            "ST Depression (oldpeak, mm)",
            "float",
            0.0,
            7.0,
            0.1,
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
        FeatureField(
            "slope",
            "Peak Exercise ST Slope",
            "select",
            options={1.0: "1 - Upsloping", 2.0: "2 - Flat", 3.0: "3 - Downsloping"},
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
        FeatureField(
            "ca",
            "Major Vessels Colored by Fluoroscopy (ca)",
            "select",
            options={0: "0", 1: "1", 2: "2", 3: "3"},
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
        FeatureField(
            "thal",
            "Thalassemia Perfusion Scan (thal)",
            "select",
            options={3.0: "3 - Normal", 6.0: "6 - Fixed Defect", 7.0: "7 - Reversible Defect"},
            section="3. Exercise Stress Test & Fluoroscopy",
        ),
    ],
    low_risk_preset={
        "age": 41, "sex": 0, "cp": 2.0, "trestbps": 120, "chol": 204,
        "fbs": 0, "restecg": 0.0, "thalach": 172, "exang": 0,
        "oldpeak": 0.0, "slope": 1.0, "ca": 0, "thal": 3.0,
    },
    high_risk_preset={
        "age": 63, "sex": 1, "cp": 4.0, "trestbps": 150, "chol": 270,
        "fbs": 1, "restecg": 2.0, "thalach": 115, "exang": 1,
        "oldpeak": 2.6, "slope": 2.0, "ca": 2, "thal": 7.0,
    },
)


HEART_FAILURE_CONFIG = ConditionConfig(
    key="heart_failure",
    name="Heart Failure",
    status="active",
    dataset_name="UCI Heart Failure Clinical Records (299 records)",
    dataset_file="heart_failure.csv",
    target_column="DEATH_EVENT",
    scope_description=(
        "Assesses high-risk follow-up mortality/adverse clinical event risk in heart failure patients "
        "based on ejection fraction, renal biomarkers, and comorbidities."
    ),
    numeric_features=[
        "age", "creatinine_phosphokinase", "ejection_fraction",
        "platelets", "serum_creatinine", "serum_sodium", "time",
    ],
    binary_features=["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"],
    categorical_features=[],
    fields=[
        FeatureField("age", "Age (years)", "int", 18, 100, 1, section="1. Demographics & History"),
        FeatureField(
            "sex",
            "Sex",
            "select",
            options={1: "Male (1)", 0: "Female (0)"},
            section="1. Demographics & History",
        ),
        FeatureField(
            "anaemia",
            "Anaemia (low RBC/hemoglobin)",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="1. Demographics & History",
        ),
        FeatureField(
            "diabetes",
            "Diabetes",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="1. Demographics & History",
        ),
        FeatureField(
            "high_blood_pressure",
            "Hypertension (High BP)",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="1. Demographics & History",
        ),
        FeatureField(
            "smoking",
            "Smoking History",
            "select",
            options={0: "No (0)", 1: "Yes (1)"},
            section="1. Demographics & History",
        ),
        FeatureField(
            "ejection_fraction",
            "Ejection Fraction (%)",
            "int",
            10,
            85,
            1,
            section="2. Cardiac Function & Lab Biomarkers",
            help_text="Normal LVEF is typically 55-70%.",
        ),
        FeatureField(
            "serum_creatinine",
            "Serum Creatinine (mg/dL)",
            "float",
            0.3,
            10.0,
            0.1,
            section="2. Cardiac Function & Lab Biomarkers",
            help_text="Normal adult range ~0.6-1.3 mg/dL.",
        ),
        FeatureField(
            "serum_sodium",
            "Serum Sodium (mEq/L)",
            "int",
            110,
            155,
            1,
            section="2. Cardiac Function & Lab Biomarkers",
            help_text="Normal range ~135-145 mEq/L.",
        ),
        FeatureField(
            "creatinine_phosphokinase",
            "CPK Enzyme (mcg/L)",
            "int",
            20,
            8000,
            10,
            section="2. Cardiac Function & Lab Biomarkers",
        ),
        FeatureField(
            "platelets",
            "Platelets (kiloplatelets/mL)",
            "float",
            25000.0,
            850000.0,
            1000.0,
            section="2. Cardiac Function & Lab Biomarkers",
        ),
        FeatureField(
            "time",
            "Follow-Up Observation Period (days)",
            "int",
            1,
            300,
            1,
            section="2. Cardiac Function & Lab Biomarkers",
        ),
    ],
    low_risk_preset={
        "age": 52, "anaemia": 0, "creatinine_phosphokinase": 160, "diabetes": 0,
        "ejection_fraction": 55, "high_blood_pressure": 0, "platelets": 265000.0,
        "serum_creatinine": 0.9, "serum_sodium": 140, "sex": 0, "smoking": 0, "time": 210,
    },
    high_risk_preset={
        "age": 75, "anaemia": 1, "creatinine_phosphokinase": 582, "diabetes": 1,
        "ejection_fraction": 20, "high_blood_pressure": 1, "platelets": 210000.0,
        "serum_creatinine": 2.7, "serum_sodium": 130, "sex": 1, "smoking": 1, "time": 18,
    },
)


ARRHYTHMIA_CONFIG = ConditionConfig(
    key="arrhythmia",
    name="Arrhythmia",
    status="active",
    dataset_name="UCI Cardiac Arrhythmia (452 records, 15 ECG & clinical features)",
    dataset_file="arrhythmia.csv",
    target_column="target",
    scope_description=(
        "Screens for cardiac arrhythmia vs. normal sinus rhythm using 12-lead ECG intervals, "
        "frontal vector angles, heart rate, and demographics."
    ),
    numeric_features=[
        "age", "height", "weight", "qrs_duration", "pr_interval",
        "qt_interval", "t_interval", "p_interval", "qrs_angle",
        "t_angle", "p_angle", "qrst_angle", "j_angle", "heart_rate",
    ],
    binary_features=["sex"],
    categorical_features=[],
    fields=[
        FeatureField("age", "Age (years)", "int", 1, 100, 1, section="1. Patient Demographics"),
        FeatureField(
            "sex",
            "Sex",
            "select",
            options={0: "Male (0)", 1: "Female (1)"},
            section="1. Patient Demographics",
        ),
        FeatureField("height", "Height (cm)", "int", 100, 220, 1, section="1. Patient Demographics"),
        FeatureField("weight", "Weight (kg)", "int", 20, 200, 1, section="1. Patient Demographics"),
        FeatureField("heart_rate", "Heart Rate (bpm)", "int", 30, 220, 1, section="2. ECG Intervals (msec)"),
        FeatureField(
            "qrs_duration",
            "QRS Duration (msec)",
            "int",
            40,
            220,
            1,
            section="2. ECG Intervals (msec)",
            help_text="Normal QRS duration: 70-100 msec.",
        ),
        FeatureField(
            "pr_interval",
            "P-R Interval (msec)",
            "int",
            0,
            400,
            1,
            section="2. ECG Intervals (msec)",
            help_text="Normal PR interval: 120-200 msec.",
        ),
        FeatureField("qt_interval", "Q-T Interval (msec)", "int", 200, 600, 1, section="2. ECG Intervals (msec)"),
        FeatureField("t_interval", "T Wave Duration (msec)", "int", 60, 400, 1, section="2. ECG Intervals (msec)"),
        FeatureField("p_interval", "P Wave Duration (msec)", "int", 0, 250, 1, section="2. ECG Intervals (msec)"),
        FeatureField("qrs_angle", "QRS Frontal Angle (deg)", "int", -180, 180, 1, section="3. Frontal Vector Angles (deg)"),
        FeatureField("t_angle", "T Vector Angle (deg)", "int", -180, 180, 1, section="3. Frontal Vector Angles (deg)"),
        FeatureField("p_angle", "P Vector Angle (deg)", "int", -180, 180, 1, section="3. Frontal Vector Angles (deg)"),
        FeatureField("qrst_angle", "QRST Angle (deg)", "int", -180, 180, 1, section="3. Frontal Vector Angles (deg)"),
        FeatureField("j_angle", "J-Point Angle (deg)", "int", -180, 180, 1, section="3. Frontal Vector Angles (deg)"),
    ],
    low_risk_preset={
        "age": 34, "sex": 1, "height": 164, "weight": 62,
        "qrs_duration": 82, "pr_interval": 154, "qt_interval": 365,
        "t_interval": 162, "p_interval": 88, "qrs_angle": 42,
        "t_angle": 38, "p_angle": 55, "qrst_angle": 35, "j_angle": 12, "heart_rate": 72,
    },
    high_risk_preset={
        "age": 68, "sex": 0, "height": 172, "weight": 84,
        "qrs_duration": 134, "pr_interval": 228, "qt_interval": 445,
        "t_interval": 215, "p_interval": 118, "qrs_angle": -48,
        "t_angle": 125, "p_angle": 75, "qrst_angle": 115, "j_angle": -65, "heart_rate": 108,
    },
)


MYOCARDIAL_INFARCTION_CONFIG = ConditionConfig(
    key="myocardial_infarction",
    name="Myocardial Infarction",
    status="active",
    dataset_name="UCI Myocardial Infarction Complications (1,700 records)",
    dataset_file="myocardial_infarction.csv",
    target_column="lethal_outcome",
    scope_description=(
        "Evaluates acute post-myocardial infarction severe/fatal complication risk from ICU admission "
        "hemodynamics, ECG infarct location, prior cardiac history, and serum biomarkers."
    ),
    numeric_features=[
        "AGE", "S_AD_ORIT", "D_AD_ORIT", "K_BLOOD", "NA_BLOOD",
        "AST_BLOOD", "KFK_BLOOD", "L_BLOOD", "ROE",
    ],
    binary_features=[
        "SEX", "endocr_01", "O_L_POST", "K_SH_POST",
        "ritm_ecg_p_01", "ritm_ecg_p_02",
    ],
    categorical_features=[
        "INF_ANAM", "STENOK_AN", "GB", "ZSN_A",
        "ant_im", "lat_im", "inf_im", "post_im", "TIME_B_S",
    ],
    fields=[
        FeatureField("AGE", "Age (years)", "int", 20, 100, 1, section="1. Demographics & Prior History"),
        FeatureField("SEX", "Sex", "select", options={1: "Male (1)", 0: "Female (0)"}, section="1. Demographics & Prior History"),
        FeatureField(
            "INF_ANAM",
            "Prior Myocardial Infarctions",
            "select",
            options={0.0: "0 - None", 1.0: "1 - One", 2.0: "2 - Two", 3.0: "3 - Three or more"},
            section="1. Demographics & Prior History",
        ),
        FeatureField(
            "STENOK_AN",
            "Exertional Angina History",
            "select",
            options={
                0.0: "0 - Never", 1.0: "1 - Within past year", 2.0: "2 - 1 year",
                3.0: "3 - 2 years", 4.0: "4 - 3 years", 5.0: "5 - 4-5 years", 6.0: "6 - >5 years",
            },
            section="1. Demographics & Prior History",
        ),
        FeatureField(
            "GB",
            "Essential Hypertension Stage",
            "select",
            options={0.0: "0 - None", 1.0: "1 - Stage 1", 2.0: "2 - Stage 2", 3.0: "3 - Stage 3"},
            section="1. Demographics & Prior History",
        ),
        FeatureField(
            "ZSN_A",
            "Chronic Heart Failure History",
            "select",
            options={0.0: "0 - None", 1.0: "1 - Stage I", 2.0: "2 - Stage IIA", 3.0: "3 - Stage IIB", 4.0: "4 - Stage III"},
            section="1. Demographics & Prior History",
        ),
        FeatureField("endocr_01", "Diabetes Mellitus", "select", options={0: "No (0)", 1: "Yes (1)"}, section="1. Demographics & Prior History"),
        FeatureField("S_AD_ORIT", "ICU Systolic BP (mm Hg)", "int", 40, 260, 5, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField("D_AD_ORIT", "ICU Diastolic BP (mm Hg)", "int", 20, 160, 5, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField("O_L_POST", "Pulmonary Edema on Admission", "select", options={0: "No (0)", 1: "Yes (1)"}, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField("K_SH_POST", "Cardiogenic Shock on Admission", "select", options={0: "No (0)", 1: "Yes (1)"}, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField("ritm_ecg_p_01", "Sinus Rhythm on Admission ECG", "select", options={1: "Yes (1)", 0: "No (0)"}, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField("ritm_ecg_p_02", "Atrial Fibrillation on Admission ECG", "select", options={0: "No (0)", 1: "Yes (1)"}, section="2. Admission Vitals, ECG & Infarct Territory"),
        FeatureField(
            "ant_im",
            "Anterior LV Infarct (V1-V4)",
            "select",
            options={0.0: "0 - Absent", 1.0: "1 - QRS no Q", 2.0: "2 - T wave", 3.0: "3 - ST changes", 4.0: "4 - Q/QS wave"},
            section="2. Admission Vitals, ECG & Infarct Territory",
        ),
        FeatureField(
            "lat_im",
            "Lateral LV Infarct (V5-V6)",
            "select",
            options={0.0: "0 - Absent", 1.0: "1 - QRS no Q", 2.0: "2 - T wave", 3.0: "3 - ST changes", 4.0: "4 - Q/QS wave"},
            section="2. Admission Vitals, ECG & Infarct Territory",
        ),
        FeatureField(
            "inf_im",
            "Inferior LV Infarct (II, III, aVF)",
            "select",
            options={0.0: "0 - Absent", 1.0: "1 - QRS no Q", 2.0: "2 - T wave", 3.0: "3 - ST changes", 4.0: "4 - Q/QS wave"},
            section="2. Admission Vitals, ECG & Infarct Territory",
        ),
        FeatureField(
            "post_im",
            "Posterior LV Infarct (V7-V9)",
            "select",
            options={0.0: "0 - Absent", 1.0: "1 - QRS no Q", 2.0: "2 - T wave", 3.0: "3 - ST changes", 4.0: "4 - Q/QS wave"},
            section="2. Admission Vitals, ECG & Infarct Territory",
        ),
        FeatureField(
            "TIME_B_S",
            "Time From Symptom Onset to Hospital",
            "select",
            options={
                1.0: "1 - <2 hours", 2.0: "2 - 2-4 hours", 3.0: "3 - 4-6 hours",
                4.0: "4 - 6-8 hours", 5.0: "5 - 8-12 hours", 6.0: "6 - 12-24 hours",
                7.0: "7 - 1-2 days", 8.0: "8 - 2-3 days", 9.0: "9 - >3 days",
            },
            section="3. Admission Laboratory Biomarkers",
        ),
        FeatureField("K_BLOOD", "Serum Potassium (mmol/L)", "float", 2.0, 8.0, 0.1, section="3. Admission Laboratory Biomarkers"),
        FeatureField("NA_BLOOD", "Serum Sodium (mmol/L)", "float", 115.0, 160.0, 1.0, section="3. Admission Laboratory Biomarkers"),
        FeatureField("AST_BLOOD", "Serum AST (IU/L ×0.1)", "float", 0.05, 3.0, 0.05, section="3. Admission Laboratory Biomarkers"),
        FeatureField("KFK_BLOOD", "Serum CPK (IU/L ×0.1)", "float", 0.1, 15.0, 0.1, section="3. Admission Laboratory Biomarkers"),
        FeatureField("L_BLOOD", "White Blood Cell Count (×10^9/L)", "float", 2.0, 35.0, 0.5, section="3. Admission Laboratory Biomarkers"),
        FeatureField("ROE", "ESR (mm/hr)", "int", 1, 120, 1, section="3. Admission Laboratory Biomarkers"),
    ],
    low_risk_preset={
        "AGE": 52, "SEX": 1, "INF_ANAM": 0.0, "STENOK_AN": 0.0, "GB": 0.0, "ZSN_A": 0.0,
        "endocr_01": 0, "S_AD_ORIT": 125, "D_AD_ORIT": 80, "O_L_POST": 0, "K_SH_POST": 0,
        "ant_im": 0.0, "lat_im": 0.0, "inf_im": 1.0, "post_im": 0.0,
        "ritm_ecg_p_01": 1, "ritm_ecg_p_02": 0, "K_BLOOD": 4.2, "NA_BLOOD": 139.0,
        "AST_BLOOD": 0.25, "KFK_BLOOD": 1.2, "L_BLOOD": 7.5, "ROE": 10, "TIME_B_S": 2.0,
    },
    high_risk_preset={
        "AGE": 76, "SEX": 0, "INF_ANAM": 2.0, "STENOK_AN": 4.0, "GB": 3.0, "ZSN_A": 2.0,
        "endocr_01": 1, "S_AD_ORIT": 85, "D_AD_ORIT": 55, "O_L_POST": 1, "K_SH_POST": 1,
        "ant_im": 4.0, "lat_im": 2.0, "inf_im": 0.0, "post_im": 0.0,
        "ritm_ecg_p_01": 0, "ritm_ecg_p_02": 1, "K_BLOOD": 3.3, "NA_BLOOD": 132.0,
        "AST_BLOOD": 0.95, "KFK_BLOOD": 5.5, "L_BLOOD": 16.5, "ROE": 38, "TIME_B_S": 7.0,
    },
)


AWAITING_DATASET_MODULES: List[ConditionConfig] = [
    ConditionConfig(
        key="cardiomyopathy",
        name="Cardiomyopathy",
        status="awaiting_dataset",
        dataset_name="No standalone open validated clinical dataset available",
        dataset_file="cardiomyopathy.csv",
        target_column="target",
        scope_description="Requires validated echocardiographic and structural myocardial cohort data (e.g., hypertrophic/dilated/restrictive phenotypes).",
        required_data_notes=(
            "Public open repositories (UCI/OpenML) do not offer a standalone validated tabular dataset specifically labeled for Cardiomyopathy. "
            "Training requires an approved EHR/echocardiography dataset (e.g., credentialed PhysioNet MIMIC-IV cardiac cohort or hospital echo records)."
        ),
        recommended_clinical_features=[
            "Left Ventricular Ejection Fraction (LVEF %)",
            "Interventricular Septal / Posterior Wall Thickness (mm)",
            "LV End-Diastolic Diameter (LVEDD mm)",
            "BNP / NT-proBNP Biomarker (pg/mL)",
            "NYHA Functional Class (I-IV)",
            "Family History of Cardiomyopathy / Sudden Cardiac Death",
        ],
    ),
    ConditionConfig(
        key="valvular_heart_disease",
        name="Valvular Heart Disease",
        status="awaiting_dataset",
        dataset_name="No standalone open validated clinical dataset available",
        dataset_file="valvular_heart_disease.csv",
        target_column="target",
        scope_description="Requires validated Doppler echocardiography and auscultation labels (aortic/mitral stenosis or regurgitation).",
        required_data_notes=(
            "Open tabular ML repositories lack a standalone validated clinical CSV for Valvular Heart Disease; "
            "available open datasets are primarily raw heart-sound audio (PCG) or restricted EHR cohorts."
        ),
        recommended_clinical_features=[
            "Mean Transvalvular Pressure Gradient (mm Hg)",
            "Valve Area / Regurgitant Jet Severity",
            "Auscultated Systolic/Diastolic Murmur Grade",
            "Aortic/Mitral Annular Calcification",
            "History of Rheumatic Fever or Endocarditis",
        ],
    ),
    ConditionConfig(
        key="congenital_heart_disease",
        name="Congenital Heart Disease",
        status="awaiting_dataset",
        dataset_name="No standalone open validated clinical dataset available",
        dataset_file="congenital_heart_disease.csv",
        target_column="target",
        scope_description="Requires pediatric/adult congenital cardiac structural anomaly labels (ASD, VSD, Tetralogy of Fallot, etc.).",
        required_data_notes=(
            "Validated Congenital Heart Disease surveillance datasets (such as CDC CHD STAR or hospital fetal/pediatric echo registries) "
            "require restricted institutional access and are not openly downloadable."
        ),
        recommended_clinical_features=[
            "Pre/Post-Ductal Oxygen Saturation (SpO2 %)",
            "Central Cyanosis / Clubbing",
            "Echocardiographic Shunt or Septal Defect Finding",
            "Maternal Risk Factors / Genetic Screening (e.g., Trisomy 21)",
            "Pediatric Heart Murmur & Failure to Thrive Indicators",
        ],
    ),
    ConditionConfig(
        key="hypertensive_heart_disease",
        name="Hypertensive Heart Disease",
        status="awaiting_dataset",
        dataset_name="No standalone open validated clinical dataset available",
        dataset_file="hypertensive_heart_disease.csv",
        target_column="target",
        scope_description="Requires longitudinal blood pressure burden paired with echocardiographic LV hypertrophy / diastolic dysfunction labels.",
        required_data_notes=(
            "General hypertension datasets do not distinguish uncomplicated hypertension from target-organ Hypertensive Heart Disease "
            "(LVH, diastolic dysfunction, hypertensive heart failure) without echocardiographic or ICD-verified EHR labels."
        ),
        recommended_clinical_features=[
            "Duration & Severity of Chronic Hypertension (years, mm Hg)",
            "Left Ventricular Mass Index (LVMI g/m²)",
            "ECG LV Hypertrophy Criteria (Sokolow-Lyon / Cornell)",
            "E/e' Diastolic Dysfunction Ratio",
            "Antihypertensive Medication Adherence & Renal Status",
        ],
    ),
]


CONDITION_REGISTRY: Dict[str, ConditionConfig] = {
    cfg.key: cfg
    for cfg in [
        CAD_CONFIG,
        HEART_FAILURE_CONFIG,
        ARRHYTHMIA_CONFIG,
        MYOCARDIAL_INFARCTION_CONFIG,
        *AWAITING_DATASET_MODULES,
    ]
}

ACTIVE_CONDITIONS: List[ConditionConfig] = [
    cfg for cfg in CONDITION_REGISTRY.values() if cfg.status == "active"
]
