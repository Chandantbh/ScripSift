
import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from model.predict import (
    MODEL_PATH,
    load_model,
)
from ui.components import glass_card, metric_explainer, render_empty_state
from ui.scanner import render_scanner
from ui.theme import apply_plotly_theme, get_theme_tokens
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

best_model_name = selected_model_name or "Unavailable"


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


def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(fig):
    return apply_plotly_theme(fig, C)


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":

    hero(
        "ScripSift Email Security Command Center",
        "Monitor email classification performance and analyze suspicious messages with machine learning.",
    )

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True,
    )
    metric_explainer(
        "Model metrics",
        "Accuracy is the share of all messages classified correctly. Precision "
        "measures how often flagged messages are spam; recall measures how "
        "many spam messages are caught. F1-score balances precision and recall.",
    )

    overview_fields = (
        ("TEST ACCURACY", "accuracy", "Independent grouped test set"),
        ("SPAM PRECISION", "precision_spam", "Precision for spam class"),
        ("SPAM RECALL", "recall_spam", "Recall for spam class"),
        ("SPAM F1-SCORE", "f1_spam", "F1-score for spam class"),
    )
    available_overview_fields = [
        (label, independent_test_metrics[key], note)
        for label, key, note in overview_fields
        if independent_test_metrics is not None
        and is_metric_number(independent_test_metrics.get(key))
    ]
    if available_overview_fields:
        columns = st.columns(len(available_overview_fields))
        for column, (label, value, note) in zip(
            columns, available_overview_fields
        ):
            with column:
                metric_card(label, f"{value * 100:.2f}%", note)
    else:
        st.warning(
            "Independent test metrics are unavailable. Validation metrics are "
            "not shown as test results. "
            + " ".join(analytics_warnings)
        )
    if available_overview_fields and analytics_warnings:
        st.warning(" ".join(analytics_warnings))

    st.markdown(
        '<div class="section-heading">System Overview</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1])

    with left:
        with st.container(border=True):
            st.markdown("#### Selected Machine Learning Model")
            st.info(best_model_name)

            st.markdown("#### Dataset Statistics")

            a, b, d = st.columns(3)
            a.metric("Total samples", f"{metadata['rows_used']:,}")
            b.metric("Training", f"{metadata['train_rows']:,}")
            d.metric("Testing", f"{metadata['test_rows']:,}")

    with right:
        with st.container(border=True):
            distribution = pd.DataFrame({
                "Category": ["Not Spam", "Spam"],
                "Messages": [
                    metadata["class_distribution"]["not_spam"],
                    metadata["class_distribution"]["spam"],
                ],
            })

            fig = px.pie(
                distribution,
                names="Category",
                values="Messages",
                hole=0.68,
                title="Email Dataset Distribution",
                color="Category",
                color_discrete_map={
                    "Not Spam": C["success"],
                    "Spam": C["danger"],
                },
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True,
                theme="streamlit",
            )

    st.markdown(
        '<div class="section-heading">Recent Scans</div>',
        unsafe_allow_html=True,
    )

    with glass_card():
        if st.session_state.history:
            st.dataframe(
                pd.DataFrame(
                    [
                        {key: value for key, value in item.items() if key != "_case_id"}
                        for item in st.session_state.history
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            render_empty_state(
                "No scans yet",
                "Open Email Scanner to analyze your first message.",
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

    hero(
        "Machine Learning Analytics",
        "Review independent test performance and validation-only model comparisons.",
    )

    with st.container(border=True):
        st.markdown("### Evaluation Method")
        st.write(
            "Candidates are fitted on training data and selected using "
            "validation spam F1. The selected pipeline is refitted on training "
            "plus validation data, then evaluated on the grouped independent test set."
        )
        split_strategy = metadata.get("split_strategy")
        grouping_method = metadata.get("grouping_method")
        selection_metric = metadata.get(
            "model_selection_metric",
            metadata.get("selection_metric"),
        )
        if all(
            isinstance(value, str) and value
            for value in (split_strategy, grouping_method, selection_metric)
        ):
            st.caption(f"Split strategy: {split_strategy}")
            st.caption(f"Grouping: {grouping_method}")
            st.caption(f"Selection metric: {selection_metric}")
        else:
            st.warning(
                "Evaluation metadata is incomplete; showing the methodology "
                "summary without the missing metadata details."
            )

    st.markdown(
        '<div class="section-heading">Independent Test Results</div>',
        unsafe_allow_html=True,
    )
    if selected_model_name:
        st.caption(f"Selected model: {selected_model_name}")

    if independent_test_metrics is None:
        st.warning(
            "Independent test results are unavailable; validation metrics are "
            "not used as a fallback. "
            + " ".join(analytics_warnings)
        )
    else:
        if analytics_warnings:
            st.warning(" ".join(analytics_warnings))

        test_cards = [
            (label, independent_test_metrics[key], note)
            for key, label, note in TEST_METRIC_FIELDS
            if is_metric_number(independent_test_metrics.get(key))
        ]
        for start in range(0, len(test_cards), 3):
            columns = st.columns(3)
            for column, (label, value, note) in zip(
                columns, test_cards[start : start + 3]
            ):
                with column:
                    metric_card(label, f"{value * 100:.2f}%", note)

        matrix = independent_test_metrics.get("confusion_matrix")
        valid_matrix = (
            isinstance(matrix, list)
            and len(matrix) == 2
            and all(isinstance(row, list) and len(row) == 2 for row in matrix)
            and all(is_metric_number(value) for row in matrix for value in row)
        )
        if valid_matrix:
            with st.container(border=True):
                matrix_df = pd.DataFrame(
                    matrix,
                    index=["Actual Not Spam", "Actual Spam"],
                    columns=["Predicted Not Spam", "Predicted Spam"],
                )
                fig = px.imshow(
                    matrix_df,
                    text_auto=True,
                    color_continuous_scale=[
                        [0, C["surface2"]],
                        [1, C["text"]],
                    ],
                    title="Independent Test Confusion Matrix",
                    aspect="auto",
                    labels={
                        "x": "Predicted label",
                        "y": "Actual label",
                        "color": "Messages",
                    },
                )
                st.plotly_chart(
                    chart_layout(fig),
                    use_container_width=True,
                    theme="streamlit",
                )
        else:
            st.warning(
                "The independent test confusion matrix is missing or invalid."
            )

        test_report = independent_test_metrics.get("classification_report")
        if isinstance(test_report, dict):
            with st.container(border=True):
                st.markdown("### Independent Test Classification Report")
                st.dataframe(
                    pd.DataFrame(test_report).T.round(4),
                    use_container_width=True,
                )
        else:
            st.warning(
                "The independent test classification report is missing or invalid."
            )

    st.markdown(
        '<div class="section-heading">Validation Model Comparison</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "These scores are from the validation split and are used for model "
        "selection; they are not final test results."
    )

    comparison_rows = []
    validation_warnings = []
    for name, result in metrics.items():
        if not isinstance(result, dict):
            validation_warnings.append(
                f"Validation metrics for '{name}' are not a JSON object."
            )
            continue
        if result.get("evaluation_split") != "validation":
            validation_warnings.append(
                f"Skipped '{name}' because it is not explicitly marked as validation."
            )
            continue

        classification_report = result.get("classification_report")
        spam_report = (
            classification_report.get("Spam", {})
            if isinstance(classification_report, dict)
            else {}
        )
        values = {
            "accuracy": result.get("accuracy"),
            "precision_spam": result.get(
                "precision_spam",
                spam_report.get("precision"),
            ),
            "recall_spam": result.get(
                "recall_spam",
                spam_report.get("recall"),
            ),
            "f1_spam": result.get(
                "f1_spam",
                spam_report.get("f1-score"),
            ),
        }
        if not all(is_metric_number(value) for value in values.values()):
            validation_warnings.append(
                f"Skipped '{name}' because one or more validation metrics are missing."
            )
            continue

        comparison_rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(values["accuracy"] * 100, 2),
                "Spam Precision (%)": round(values["precision_spam"] * 100, 2),
                "Spam Recall (%)": round(values["recall_spam"] * 100, 2),
                "Spam F1 (%)": round(values["f1_spam"] * 100, 2),
            }
        )

    if validation_warnings:
        st.warning(" ".join(validation_warnings))

    if comparison_rows:
        comparison_df = pd.DataFrame(comparison_rows)
        with st.container(border=True):
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
            )
            fig = px.bar(
                comparison_df,
                x="Model",
                y="Accuracy (%)",
                color="Model",
                text="Accuracy (%)",
                title="Validation Accuracy by Model",
            )
            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
            )
            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True,
                theme="streamlit",
            )
    else:
        st.warning("No valid validation model comparisons are available.")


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

    hero(
        "Prediction History",
        "Review email scans completed during this application session.",
    )

    with st.container(border=True):
        if st.session_state.history:
            history_df = pd.DataFrame(
                [
                    {key: value for key, value in item.items() if key != "_case_id"}
                    for item in st.session_state.history
                ]
            )
            spam_scans = int((history_df["Prediction"] == "Spam").sum())
            not_spam_scans = int((history_df["Prediction"] == "Not Spam").sum())

            total_column, spam_column, safe_column = st.columns(3)
            total_column.metric("Scans this session", f"{len(history_df):,}")
            spam_column.metric("Spam flagged", f"{spam_scans:,}")
            safe_column.metric("Not spam", f"{not_spam_scans:,}")

            st.markdown("#### Recent email analyses")
            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "No scans in this session yet. Open Email Scanner to analyze a message."
            )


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
