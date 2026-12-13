"""Multi-Heart Disease Risk Assessment System (Streamlit Dashboard)."""

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.conditions import CONDITION_REGISTRY, ConditionConfig, FeatureField
from src.prediction import (
    available_models_for_condition,
    load_all_metrics,
    predict_condition,
    predict_condition_batch,
)
from src.preprocessing import PROJECT_ROOT, load_condition_dataset
from src.visualization import (
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_feature_by_target,
    plot_feature_contributions,
    plot_model_comparison,
    plot_roc_curves,
    plot_severity_distribution,
    plot_target_distribution,
)

CSS_PATH = PROJECT_ROOT / "assets" / "style.css"
REPORTS_DIR = PROJECT_ROOT / "reports"


def inject_custom_css(css_path: Path) -> None:
    """Load custom stylesheet into the Streamlit page."""
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def state_key(condition_key: str, field_name: str) -> str:
    """Generate a unique Streamlit session state key per condition and field."""
    return f"{condition_key}__{field_name}"


def init_condition_defaults(config: ConditionConfig) -> None:
    """Initialize session state defaults for a condition's input form."""
    for field_name, val in config.low_risk_preset.items():
        k = state_key(config.key, field_name)
        if k not in st.session_state:
            st.session_state[k] = val


def apply_condition_preset(config: ConditionConfig, preset: Dict[str, Any]) -> None:
    """Apply a low-risk or high-risk preset into session state for a condition."""
    for field_name, val in preset.items():
        st.session_state[state_key(config.key, field_name)] = val


def render_field_widget(condition_key: str, field: FeatureField) -> Any:
    """Render an individual medical input widget based on FeatureField metadata."""
    k = state_key(condition_key, field.name)
    help_arg = field.help_text or None
    if field.kind == "select":
        options = list(field.options.keys())
        return st.selectbox(
            field.label,
            options=options,
            format_func=lambda v: field.options.get(v, str(v)),
            key=k,
            help=help_arg,
        )
    if field.kind == "int":
        return st.number_input(
            field.label,
            min_value=int(field.min_val),
            max_value=int(field.max_val),
            step=int(field.step),
            key=k,
            help=help_arg,
        )
    return st.number_input(
        field.label,
        min_value=float(field.min_val),
        max_value=float(field.max_val),
        step=float(field.step),
        key=k,
        help=help_arg,
    )


def render_medical_disclaimer() -> None:
    """Render standard educational screening & healthcare consultation disclaimer."""
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Screening Disclaimer:</strong> This system is an educational Machine Learning screening
            and clinical data-exploration tool—it is <strong>not</strong> a medical device and does not provide a medical
            diagnosis. Always consult a qualified physician or cardiologist for clinical evaluation, diagnosis, and
            treatment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_tab(
    config: ConditionConfig, models: List[str], condition_metrics: Dict[str, Any]
) -> None:
    """Render single-patient assessment form and explainable prediction results."""
    init_condition_defaults(config)
    st.subheader(f"{config.name} – Individual Risk Assessment")

    col_p1, col_p2, col_m = st.columns([1, 1, 2])
    with col_p1:
        if st.button("Load Low-Risk Example", key=f"{config.key}_low_btn", width="stretch"):
            apply_condition_preset(config, config.low_risk_preset)
    with col_p2:
        if st.button("Load High-Risk Example", key=f"{config.key}_high_btn", width="stretch"):
            apply_condition_preset(config, config.high_risk_preset)
    with col_m:
        selected_model = st.selectbox(
            "Prediction Model", options=models, key=f"{config.key}_model_select"
        )

    best_name = condition_metrics.get("best_model")
    if selected_model == "Best Model (Auto-Selected)" and best_name:
        st.caption(f"Auto-selected best performing model for {config.name}: **{best_name}**")

    # Group fields cleanly by clinical section
    sections: OrderedDict[str, List[FeatureField]] = OrderedDict()
    for fld in config.fields:
        sections.setdefault(fld.section, []).append(fld)

    entered_values: Dict[str, float] = {}
    with st.form(f"{config.key}_assessment_form"):
        for sec_title, sec_fields in sections.items():
            st.markdown(f"##### {sec_title}")
            n_cols = 3 if len(sec_fields) >= 3 else max(len(sec_fields), 1)
            for idx in range(0, len(sec_fields), n_cols):
                row_fields = sec_fields[idx : idx + n_cols]
                cols = st.columns(len(row_fields))
                for col_ui, fld in zip(cols, row_fields):
                    with col_ui:
                        entered_values[fld.name] = float(
                            render_field_widget(config.key, fld)
                        )

        submitted = st.form_submit_button(
            f"Assess {config.name} Risk", type="primary"
        )

    if submitted:
        result = predict_condition(
            config.key, entered_values, model_label=selected_model
        )
        prob_pct = result["probability"] * 100
        css_cls = result["risk_css"]

        severity_html = ""
        if config.key == "cad" and result["severity_label"]:
            severity_html = (
                f"<div class='result-meta'><strong>Estimated Angiographic Severity:</strong> "
                f"{result['severity_label']}</div>"
            )

        st.markdown(
            f"""
            <div class="result-card {css_cls}">
                <div class="result-title">
                    {result['label']}
                    <span class="risk-badge {css_cls}">{result['risk_tier']}</span>
                </div>
                <div class="result-meta">
                    <strong>Assessment Scope:</strong> {result['condition_scope']}
                </div>
                <div class="result-meta">
                    <strong>Estimated Risk Probability:</strong> {prob_pct:.1f}%
                </div>
                {severity_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(result["probability"], 0.0), 1.0))

        if config.key == "cad" and result["severity_probabilities"]:
            st.markdown("##### Estimated CAD Severity Stage Breakdown")
            sev_df = pd.DataFrame(
                [
                    {"Severity Stage": stage, "Probability (%)": round(prob * 100, 1)}
                    for stage, prob in result["severity_probabilities"].items()
                ]
            )
            st.dataframe(sev_df, width="stretch", hide_index=True)

        col_exp, col_ind = st.columns(2)
        with col_exp:
            st.markdown("##### Top Model-Driven Contributing Factors")
            if result["feature_contributions"]:
                st.pyplot(plot_feature_contributions(result["feature_contributions"]))
            else:
                st.info("Feature contribution plot is unavailable for this model.")

        with col_ind:
            st.markdown("##### Clinical Risk Indicators (Entered Parameters)")
            for item in result["clinical_indicators"]:
                badge = "Elevated" if item["level"] == "elevated" else "Normal"
                st.markdown(
                    f"""
                    <div class="indicator-row {item['level']}">
                        <span><strong>{item['factor']}:</strong> {item['finding']}</span>
                        <span><strong>{badge}</strong></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    render_medical_disclaimer()


def render_batch_tab(config: ConditionConfig, models: List[str]) -> None:
    """Render CSV upload for batch condition screening."""
    st.subheader(f"{config.name} – Batch Patient Screening (CSV)")
    st.write(
        f"Upload a CSV containing the {len(config.all_features)} validated clinical columns: "
        f"`{', '.join(config.all_features)}`"
    )

    sample_df = pd.DataFrame(
        [config.low_risk_preset, config.high_risk_preset], columns=config.all_features
    )
    st.download_button(
        label="Download Sample Input CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name=f"sample_{config.key}_patients.csv",
        mime="text/csv",
        key=f"{config.key}_sample_dl",
    )

    selected_model = st.selectbox(
        "Model for Batch Scoring", options=models, key=f"{config.key}_batch_model"
    )
    uploaded_file = st.file_uploader(
        "Upload Patient CSV", type=["csv"], key=f"{config.key}_batch_upload"
    )

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            scored_df = predict_condition_batch(
                config.key, batch_df, model_label=selected_model
            )
            st.success(f"Scored {len(scored_df)} patient records.")
            st.dataframe(scored_df, width="stretch")
            st.download_button(
                label="Download Predictions CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{config.key}_predictions.csv",
                mime="text/csv",
                key=f"{config.key}_pred_dl",
            )
        except Exception as exc:
            st.error(f"Could not process uploaded CSV: {exc}")


def render_performance_tab(config: ConditionConfig, metrics_data: Dict[str, Any]) -> None:
    """Display trained model metrics, ROC curves, confusion matrices, and CAD tree rules."""
    st.subheader(f"{config.name} – Model Training & Evaluation Metrics")
    if not metrics_data:
        st.warning("No evaluation report found. Run `python train_model.py` first.")
        return

    ds_info = metrics_data["dataset"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Rows", ds_info["rows"])
    m2.metric("Training Split", ds_info["train_rows"])
    m3.metric("Test Split", ds_info["test_rows"])
    m4.metric("Best Model", metrics_data["best_model"])

    st.dataframe(pd.DataFrame(metrics_data["models"]), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_model_comparison(metrics_data["models"]))
    with c2:
        st.pyplot(plot_roc_curves(metrics_data["roc_curves"]))

    st.pyplot(plot_confusion_matrices(metrics_data["confusion_matrices"]))

    if config.key == "cad":
        sev_info = metrics_data.get("severity_staging")
        if sev_info:
            st.subheader(
                f"CAD Angiographic Severity Staging Metrics ({sev_info['total_positive_rows']} CAD+ Records)"
            )
            st.caption(
                f"Best Severity Model: **{sev_info['best_model']}** "
                "(predicts Stage 1 Mild, Stage 2 Moderate, or Stage 3–4 Severe when CAD is detected)."
            )
            st.dataframe(pd.DataFrame(sev_info["models"]), width="stretch", hide_index=True)

        tree_img = REPORTS_DIR / "decision_tree.png"
        if tree_img.exists():
            st.markdown("##### Decision Tree Top-Level Rules (CAD)")
            st.image(str(tree_img), width="stretch")


def render_eda_tab(config: ConditionConfig) -> None:
    """Render exploratory data analysis charts for the condition's real UCI dataset."""
    st.subheader(f"{config.name} – Dataset Explorer")
    st.caption(f"Source: {config.dataset_name}")
    df = load_condition_dataset(config)

    pos_count = int((df[config.target_column] == 1).sum())
    neg_count = int((df[config.target_column] == 0).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Positive / Event Cases (1)", pos_count)
    c3.metric("Negative / Baseline Cases (0)", neg_count)

    with st.expander("Preview Raw Dataset (First 15 Rows)"):
        st.dataframe(df.head(15), width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        st.pyplot(
            plot_target_distribution(
                df,
                target_col=config.target_column,
                labels=("Negative (0)", "Positive / Risk (1)"),
            )
        )
    with col_right:
        if config.key == "cad" and "severity_grade" in df.columns:
            st.pyplot(plot_severity_distribution(df))
        else:
            feat = st.selectbox(
                "Select Numeric Feature to Compare",
                options=config.numeric_features,
                key=f"{config.key}_eda_feat_top",
            )
            st.pyplot(plot_feature_by_target(df, feat, target_col=config.target_column))

    if config.key == "cad":
        feat_cad = st.selectbox(
            "Select Numeric Feature to Compare by Diagnosis",
            options=config.numeric_features,
            key="cad_eda_feat",
        )
        st.pyplot(plot_feature_by_target(df, feat_cad, target_col=config.target_column))

    heat_cols = config.numeric_features[:12] + [config.target_column]
    st.pyplot(plot_correlation_heatmap(df, columns=heat_cols))


def render_awaiting_dataset_module(config: ConditionConfig) -> None:
    """Render transparent status and required clinical schema for modules awaiting data."""
    st.markdown(
        f"""
        <div class="condition-header">
            <h3>{config.name} <span class="status-pill pending">Awaiting Validated Dataset</span></h3>
            <p>{config.scope_description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="awaiting-card">
            <strong>Why this module is not yet active:</strong><br/>
            {config.required_data_notes}<br/><br/>
            To preserve medical integrity, this application <strong>does not</strong> repurpose Coronary Artery Disease
            models or synthesize artificial patient records for {config.name}.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Required Clinical & Diagnostic Features for Validated Modeling")
    for feat in config.recommended_clinical_features:
        st.markdown(f"- {feat}")

    st.subheader("Inspect a Validated Local Dataset (Optional)")
    uploaded = st.file_uploader(
        f"If you have an institutionally approved CSV for {config.name}, preview its schema here:",
        type=["csv"],
        key=f"{config.key}_custom_csv",
    )
    if uploaded is not None:
        custom_df = pd.read_csv(uploaded)
        st.info(
            f"Loaded preview of `{uploaded.name}` ({custom_df.shape[0]} rows × {custom_df.shape[1]} columns)."
        )
        st.dataframe(custom_df.head(15), width="stretch")

    render_medical_disclaimer()


def render_sidebar(all_metrics: Dict[str, Any]) -> ConditionConfig:
    """Render sidebar navigation across all 8 cardiovascular modules."""
    st.sidebar.title("Cardiovascular Modules")
    st.sidebar.caption("Select a condition module to assess risk or inspect datasets.")

    active_keys = [k for k, v in CONDITION_REGISTRY.items() if v.status == "active"]
    pending_keys = [k for k, v in CONDITION_REGISTRY.items() if v.status != "active"]

    options = active_keys + pending_keys
    selected_key = st.sidebar.radio(
        "Select Heart Condition (8 Modules)",
        options=options,
        format_func=lambda k: (
            f"✅ {CONDITION_REGISTRY[k].name}"
            if CONDITION_REGISTRY[k].status == "active"
            else f"⏳ {CONDITION_REGISTRY[k].name}"
        ),
    )

    st.sidebar.divider()
    st.sidebar.markdown("#### System Coverage")
    st.sidebar.markdown(f"- **Active ML Models:** {len(active_keys)} / {len(options)}")
    st.sidebar.markdown(f"- **Awaiting Validated Dataset:** {len(pending_keys)} / {len(options)}")

    if selected_key in all_metrics:
        m = all_metrics[selected_key]
        best = m.get("best_model", "N/A")
        best_row = next((r for r in m.get("models", []) if r["model"] == best), None)
        if best_row:
            st.sidebar.markdown(f"- **Selected Best Model:** {best}")
            st.sidebar.markdown(f"- **Test ROC-AUC:** {best_row['roc_auc']:.3f}")

    return CONDITION_REGISTRY[selected_key]


def main() -> None:
    """Run the Multi-Heart Disease Risk Assessment System."""
    st.set_page_config(
        page_title="Multi-Heart Disease Risk Assessment",
        page_icon="❤️",
        layout="wide",
    )
    inject_custom_css(CSS_PATH)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>❤️ Multi-Heart Disease Risk Assessment System</h1>
            <p>Condition-specific Machine Learning clinical screening across validated cardiovascular datasets (Scikit-learn &amp; Streamlit)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_metrics = load_all_metrics()
    selected_config = render_sidebar(all_metrics)

    if selected_config.status != "active":
        render_awaiting_dataset_module(selected_config)
        return

    st.markdown(
        f"""
        <div class="condition-header">
            <h3>{selected_config.name} <span class="status-pill active">Active ML Module</span></h3>
            <p><strong>Validated Dataset:</strong> {selected_config.dataset_name} — {selected_config.scope_description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    models = available_models_for_condition(selected_config.key)
    if not models:
        st.error(
            f"No trained models found for {selected_config.name}. Run `python train_model.py` first."
        )
        return

    condition_metrics = all_metrics.get(selected_config.key, {})

    tab_predict, tab_batch, tab_perf, tab_eda = st.tabs(
        [
            "🩺 Risk Assessment",
            "📂 Batch Screening",
            "📊 Model Performance",
            "🔬 Dataset Explorer",
        ]
    )

    with tab_predict:
        render_prediction_tab(selected_config, models, condition_metrics)
    with tab_batch:
        render_batch_tab(selected_config, models)
    with tab_perf:
        render_performance_tab(selected_config, condition_metrics)
    with tab_eda:
        render_eda_tab(selected_config)


if __name__ == "__main__":
    main()
