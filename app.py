
import json
import math
from pathlib import Path

import streamlit as st

from model.predict import (
    MODEL_PATH,
    load_model,
)
from ui.analytics import render_analytics
from ui.history import render_history
from ui.overview import render_overview
from ui.scanner import render_scanner
from ui.theme import get_theme_tokens
from utils.data_utils import load_dataset as read_dataset


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "model_metrics.json"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="ScripSift",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================
# SESSION STATE
# =====================================================
if "history" not in st.session_state:
    st.session_state.history = []
st.session_state.setdefault("active_page", "Overview")


C = get_theme_tokens()

# =====================================================
# CUSTOM STYLING
# =====================================================

st.markdown(
    (
        "<style>"
        + Path(BASE_DIR / "assets" / "styles.css").read_text(encoding="utf-8")
        + "</style>"
    ),
    unsafe_allow_html=True,
)
# =====================================================
# LOAD MODEL METRICS
# =====================================================

@st.cache_data
def load_project_data():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return metrics, metadata


@st.cache_data
def load_cached_dataset():
    return read_dataset()


@st.cache_resource
def load_cached_model():
    return load_model()


try:
    metrics, metadata = load_project_data()
except Exception as error:
    st.error(f"Could not load project analytics: {error}")
    st.stop()

INDEPENDENT_TEST_SPLIT = "grouped_independent_test"
TEST_METRIC_FIELDS = (
    ("accuracy", "Accuracy", "Overall correct classifications"),
    ("precision_spam", "Spam Precision", "Precision for the spam class"),
    ("recall_spam", "Spam Recall", "Recall for the spam class"),
    ("f1_spam", "Spam F1-score", "F1-score for the spam class"),
    ("roc_auc", "ROC-AUC", "Area under the ROC curve"),
    ("average_precision", "Average Precision", "Area under the precision-recall curve"),
)


def is_metric_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def resolve_independent_test_metrics(metrics_data, metadata_data):
    selected_name = metadata_data.get("selected_model") or metadata_data.get(
        "best_model"
    )
    if not isinstance(selected_name, str) or not selected_name:
        return None, None, [
            "Model metadata is missing both 'selected_model' and 'best_model'."
        ]

    selected_results = metrics_data.get(selected_name)
    if not isinstance(selected_results, dict):
        return selected_name, None, [
            f"Metrics for selected model '{selected_name}' are missing."
        ]

    test_results = selected_results.get("final_test")
    if not isinstance(test_results, dict):
        return selected_name, None, [
            f"The selected model '{selected_name}' has no 'final_test' metrics."
        ]
    if test_results.get("evaluation_split") != INDEPENDENT_TEST_SPLIT:
        return selected_name, None, [
            "The selected model's final_test entry is not marked as "
            f"'{INDEPENDENT_TEST_SPLIT}'; it will not be displayed as test data."
        ]

    missing_fields = [
        key
        for key, _, _ in TEST_METRIC_FIELDS
        if not is_metric_number(test_results.get(key))
    ]
    if "confusion_matrix" not in test_results:
        missing_fields.append("confusion_matrix")

    warnings = []
    if missing_fields:
        warnings.append(
            "Independent test results are incomplete or invalid for: "
            + ", ".join(missing_fields)
            + ". Available valid results are shown."
        )
    return selected_name, test_results, warnings


if not isinstance(metrics, dict):
    metrics = {}
    metrics_root_warning = "model_metrics.json must contain a model-to-metrics object."
else:
    metrics_root_warning = None

if not isinstance(metadata, dict):
    metadata = {}
    metadata_root_warning = "model_metadata.json must contain a JSON object."
else:
    metadata_root_warning = None

selected_model_name, independent_test_metrics, analytics_warnings = (
    resolve_independent_test_metrics(metrics, metadata)
)
if metrics_root_warning:
    analytics_warnings.insert(0, metrics_root_warning)
if metadata_root_warning:
    analytics_warnings.insert(0, metadata_root_warning)

# =====================================================
# HEADER AND HORIZONTAL NAVIGATION
# =====================================================

header_left, header_nav = st.columns(
    [2.4, 8.0],
    vertical_alignment="center",
)

with header_left:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark" aria-hidden="true">
                <svg viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M16 3.5 26 7v7.1c0 6.3-4.1 11.2-10 14.4-5.9-3.2-10-8.1-10-14.4V7l10-3.5Z"
                        stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M10 10.5h12l-4.5 5v4.1L14.5 22v-6.5l-4.5-5Z"
                        stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M13.5 12.5h5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="brand-copy">
                <div class="brand">ScripSift</div>
                <div class="brand-caption">INTELLIGENT EMAIL SECURITY</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def set_active_page(page_name: str) -> None:
    st.session_state.active_page = page_name


with header_nav:
    with st.container(key="sg-nav-bar"):
        page_names = ("Overview", "Email Scanner", "Analytics", "History", "About")
        nav_columns = st.columns(5, gap="small")
        for column, page_name in zip(nav_columns, page_names):
            with column:
                st.button(
                    page_name,
                    key=f"nav_{page_name.lower().replace(' ', '_')}",
                    type=(
                        "primary"
                        if page_name == st.session_state.active_page
                        else "secondary"
                    ),
                    use_container_width=True,
                    on_click=set_active_page,
                    args=(page_name,),
                )

page = st.session_state.active_page

st.divider()


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def hero(title, description):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":
    overview_model = None
    if MODEL_PATH.exists():
        try:
            overview_model = load_cached_model()
        except Exception as error:
            st.error(f"Could not load trained model for the overview sample: {error}")
    render_overview(
        metadata,
        selected_model_name,
        independent_test_metrics,
        analytics_warnings,
        overview_model,
        st.session_state.history,
    )


# =====================================================
# EMAIL SCANNER
# =====================================================

elif page == "Email Scanner":
    scanner_model = None
    if MODEL_PATH.exists():
        try:
            scanner_model = load_cached_model()
        except Exception as error:
            st.error(f"Could not load trained model: {error}")
    render_scanner(scanner_model, model_available=MODEL_PATH.exists())


# =====================================================
# ANALYTICS
# =====================================================

elif page == "Analytics":
    analytics_model = None
    analytics_dataset = None
    if MODEL_PATH.exists():
        try:
            analytics_model = load_cached_model()
            analytics_dataset = load_cached_dataset()
        except Exception as error:
            st.error(f"Could not load analytics model or dataset: {error}")
    render_analytics(
        metrics,
        metadata,
        selected_model_name,
        independent_test_metrics,
        analytics_warnings,
        analytics_model,
        analytics_dataset,
        st.session_state.get("scanner_result"),
    )


# =====================================================
# ABOUT
# =====================================================

elif page == "About":

    hero(
        "About ScripSift",
        "A machine learning project exploring natural language processing and email classification.",
    )

    st.markdown("### How the System Works")

    steps = [
        ("01", "Email Input", "The user provides an email message."),
        ("02", "Text Processing", "The message is processed by the model pipeline."),
        ("03", "Feature Extraction", "CountVectorizer converts text into numerical features."),
        ("04", "Classification", "Multinomial Naive Bayes predicts the email category."),
        ("05", "Prediction", "The application displays the predicted label and probabilities."),
    ]

    for number, title, description in steps:
        st.markdown(
            f"""
            <div class="info-card" style="margin-bottom:12px;">
                <span style="color:{C['accent']};font-weight:800;">{number}</span>
                <strong style="margin-left:14px;">{title}</strong>
                <p style="color:{C['muted']};margin:8px 0 0 36px;">{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("### Technology Stack")
        st.write(
            "Python · Pandas · Scikit-learn · "
            "Multinomial Naive Bayes · Streamlit · Plotly · Joblib"
        )

    with st.container(border=True):
        st.markdown("### Dataset Summary")

        a, b, d = st.columns(3)
        a.metric("Total records", f"{len(load_cached_dataset()):,}")
        b.metric("Training records", f"{metadata['train_rows']:,}")
        d.metric("Testing records", f"{metadata['test_rows']:,}")

    with st.container(border=True):
        st.markdown("### Project Limitations")
        st.warning(
            "This educational project analyzes email text only. "
            "It does not inspect sender identity, attachments, URLs or email headers. "
            "It should not be used as the sole security control for real email accounts."
        )


# =====================================================
# PREDICTION HISTORY
# =====================================================

elif page == "History":
    render_history(st.session_state.history)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    f"""
    <div style="text-align:center;color:{C['muted']};font-size:12px;padding:12px;">
        <strong>ScripSift</strong> · Intelligent Email Security
    </div>
    """,
    unsafe_allow_html=True,
)
