"""Model analytics charts and per-email feature-contribution explanations."""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from model.train import create_grouped_splits
from ui.theme import apply_plotly_theme, get_theme_tokens
from utils.data_utils import add_group_ids, normalize_dataset


@st.cache_data(show_spinner=False)
def _independent_test_scores(_model, dataset: pd.DataFrame, test_seed: int):
    normalized = normalize_dataset(dataset)
    grouped = add_group_ids(normalized)
    test_data = create_grouped_splits(grouped, random_seed=test_seed)["test"]
    classes = list(_model.classes_)
    if 1 not in classes or 0 not in classes:
        raise ValueError("The selected model must expose Spam (1) and Not Spam (0) classes.")
    spam_index = classes.index(1)
    probabilities = np.asarray(_model.predict_proba(test_data["text"]))[:, spam_index]
    if len(probabilities) != len(test_data) or not np.isfinite(probabilities).all():
        raise ValueError("The model returned invalid probabilities for the independent test split.")
    return test_data["spam"].to_numpy(dtype=int), probabilities


def _feature_weights(model) -> tuple[list[str], list[float]]:
    named_steps = getattr(model, "named_steps", None)
    if not named_steps:
        raise ValueError("The selected model does not expose a fitted pipeline.")

    vectorizer = next(
        (
            step
            for step in named_steps.values()
            if callable(getattr(step, "get_feature_names_out", None))
        ),
        None,
    )
    classifier = next(
        (
            step
            for step in named_steps.values()
            if hasattr(step, "classes_")
            and (hasattr(step, "coef_") or hasattr(step, "feature_log_prob_"))
        ),
        None,
    )
    if vectorizer is None or classifier is None:
        raise ValueError("The selected model does not expose compatible token weights.")

    classes = np.asarray(classifier.classes_)
    if classes.ndim != 1 or set(classes.tolist()) != {0, 1}:
        raise ValueError("Token weights require a binary Spam/Not Spam classifier.")
    if hasattr(classifier, "coef_"):
        coefficients = np.asarray(classifier.coef_)
        if coefficients.ndim != 2 or coefficients.shape[0] != 1:
            raise ValueError("The selected classifier has an unsupported coefficient shape.")
        direction = 1.0 if classes[1] == 1 else -1.0
        weights = coefficients[0] * direction
    else:
        probabilities = np.asarray(classifier.feature_log_prob_)
        spam_index = int(np.flatnonzero(classes == 1)[0])
        not_spam_index = int(np.flatnonzero(classes == 0)[0])
        weights = probabilities[spam_index] - probabilities[not_spam_index]

    features = vectorizer.get_feature_names_out()
    if len(features) != len(weights) or not np.isfinite(weights).all():
        raise ValueError("The model's token weights are missing or invalid.")
    return [str(feature) for feature in features], [float(weight) for weight in weights]


def _apply_theme(fig):
    colors = get_theme_tokens()
    fig.update_layout(
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
        hoverlabel=dict(
            font=dict(family='"IBM Plex Mono", ui-monospace, monospace'),
            bgcolor=colors["surface"],
        ),
    )
    return apply_plotly_theme(fig, colors)


def _render_confusion_matrix(test_metrics: dict | None) -> None:
    matrix = test_metrics.get("confusion_matrix") if isinstance(test_metrics, dict) else None
    if (
        not isinstance(matrix, list)
        or len(matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for row in matrix
            for value in row
        )
    ):
        st.warning("The independent test confusion matrix is missing or invalid.")
        return

    colors = get_theme_tokens()
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Not Spam", "Spam"],
            y=["Not Spam", "Spam"],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(family='"IBM Plex Mono", ui-monospace, monospace', size=18),
            colorscale=[[0, colors["surface2"]], [1, colors["accent"]]],
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Messages: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Independent test confusion matrix",
        xaxis_title="Predicted label",
        yaxis_title="Actual label",
        yaxis=dict(autorange="reversed"),
        height=390,
    )
    st.plotly_chart(_apply_theme(fig), use_container_width=True, theme=None)


def _render_curves(labels: np.ndarray, probabilities: np.ndarray) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Receiver operating characteristic", "Precision-recall"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(
            x=false_positive_rate,
            y=true_positive_rate,
            mode="lines",
            name="ROC",
            line=dict(width=2.5),
            hovertemplate="False positive rate: %{x:.3f}<br>True positive rate: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(dash="dot"),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name="Precision–Recall",
            line=dict(width=2.5),
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="True positive rate", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=2)
    fig.update_layout(title="Independent test discrimination curves", height=410)
    st.plotly_chart(_apply_theme(fig), use_container_width=True, theme=None)


def _render_probability_distribution(labels: np.ndarray, probabilities: np.ndarray) -> None:
    colors = get_theme_tokens()
    fig = go.Figure()
    for label, name, color in (
        (0, "Not Spam", colors["success"]),
        (1, "Spam", colors["danger"]),
    ):
        fig.add_trace(
            go.Histogram(
                x=probabilities[labels == label] * 100,
                name=name,
                histnorm="probability density",
                opacity=0.68,
                marker_color=color,
                nbinsx=30,
                hovertemplate=f"{name}<br>Spam probability: %{{x:.1f}}%<br>Density: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Spam probability distribution",
        barmode="overlay",
        xaxis_title="Predicted spam probability (%)",
        yaxis_title="Density",
        height=390,
    )
    st.plotly_chart(_apply_theme(fig), use_container_width=True, theme=None)


def _render_token_weights(model) -> None:
    try:
        features, weights = _feature_weights(model)
    except ValueError as error:
        st.warning(str(error))
        return

    spam_indices = sorted(
        (index for index, value in enumerate(weights) if value > 0),
        key=lambda index: weights[index],
        reverse=True,
    )[:15]
    ham_indices = sorted(
        (index for index, value in enumerate(weights) if value < 0),
        key=lambda index: weights[index],
    )[:15]
    indices = spam_indices + ham_indices
    if not indices:
        st.info("No non-zero token weights are available.")
        return

    colors = get_theme_tokens()
    labels = [features[index] for index in indices]
    values = [weights[index] for index in indices]
    bar_colors = [colors["danger"] if value > 0 else colors["success"] for value in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=bar_colors,
            customdata=["Spam" if value > 0 else "Ham" for value in values],
            hovertemplate="%{y}<br>Direction: %{customdata}<br>Log-weight: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=colors["border"], line_width=1)
    fig.update_layout(
        title="Top 15 Spam vs Ham token weights",
        xaxis_title="Spam-direction model log-weight",
        yaxis_title="Token",
        height=max(440, len(indices) * 23),
        showlegend=False,
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(_apply_theme(fig), use_container_width=True, theme=None)
    st.caption("Positive weights favor Spam; negative weights favor Not Spam. The chart shows the top 15 tokens in each direction.")


def _render_waterfall(scanner_result: dict | None) -> None:
    st.markdown('<div class="section-heading">Per-email explanation</div>', unsafe_allow_html=True)
    if not isinstance(scanner_result, dict):
        st.info("Run an email scan to see its word-contribution waterfall here.")
        return
    details = scanner_result.get("details", {})
    if not details.get("explanation_available"):
        st.info(details.get("explanation_message") or "Token contributions are unavailable for this scan.")
        return

    contributions = sorted(
        details.get("spam_features", []) + details.get("not_spam_features", []),
        key=lambda item: abs(float(item["contribution"])),
        reverse=True,
    )
    if not contributions:
        st.info("No non-zero token contributions are available for this scan.")
        return
    labels = [str(item["feature"]) for item in contributions]
    values = [float(item["contribution"]) for item in contributions]
    fig = go.Figure(
        go.Waterfall(
            name="Token evidence",
            orientation="v",
            measure=["relative"] * len(values) + ["total"],
            x=labels + ["Net evidence"],
            y=values + [0],
            connector=dict(line=dict(color=get_theme_tokens()["border"], width=1)),
            increasing=dict(marker=dict(color=get_theme_tokens()["danger"])),
            decreasing=dict(marker=dict(color=get_theme_tokens()["success"])),
            totals=dict(marker=dict(color=get_theme_tokens()["accent"])),
            hovertemplate="%{x}<br>Contribution: %{y:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Word contribution to this scan",
        xaxis_title="Model feature",
        yaxis_title="Spam-direction contribution",
        height=390,
    )
    st.plotly_chart(_apply_theme(fig), use_container_width=True, theme=None)
    st.caption("These are feature contributions, not probabilities or proof of malicious intent.")


def render_analytics(
    metrics: dict,
    metadata: dict,
    selected_model_name: str | None,
    test_metrics: dict | None,
    warnings: list[str],
    model,
    dataset: pd.DataFrame | None,
    scanner_result: dict | None,
) -> None:
    st.markdown(
        """
        <section class="hero">
            <p class="case-kicker">SCRIPSIFT / MODEL EVIDENCE</p>
            <h1>Analytics</h1>
            <p>Independent grouped-test behavior, token weights, and per-email evidence.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if selected_model_name:
        st.caption(f"Selected model: {selected_model_name} · grouped independent test set")
    if warnings:
        st.warning(" ".join(warnings))
    st.caption(
        "Model selection uses validation spam F1. The selected model is evaluated on a separate grouped test set; curves are reconstructed using the same split procedure."
    )

    st.markdown('<div class="section-heading">Independent test performance</div>', unsafe_allow_html=True)
    chart_columns = st.columns(2)
    with chart_columns[0]:
        _render_confusion_matrix(test_metrics)
    with chart_columns[1]:
        if model is not None and dataset is not None:
            split_seeds = metadata.get("split_seeds", {})
            test_seed = split_seeds.get("test", metadata.get("random_seed", 42))
            if not isinstance(test_seed, int) or isinstance(test_seed, bool):
                st.warning("The independent test split seed is invalid; ROC/PR curves and probability distributions are unavailable.")
                labels = probabilities = None
            else:
                try:
                    labels, probabilities = _independent_test_scores(
                        model,
                        dataset,
                        test_seed,
                    )
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    st.error(f"Could not reconstruct independent test scores: {error}")
                    labels = probabilities = None
            if labels is not None:
                _render_curves(labels, probabilities)
        else:
            st.warning("A fitted model and dataset are required for ROC/PR curves and probability distributions.")

    if model is not None and dataset is not None:
        if labels is not None:
            _render_probability_distribution(labels, probabilities)
    _render_token_weights(model) if model is not None else st.warning(
        "A fitted model is required to calculate token weights."
    )

    st.markdown('<div class="section-heading">Validation model comparison</div>', unsafe_allow_html=True)
    comparison = []
    for name, result in metrics.items():
        if not isinstance(result, dict) or result.get("evaluation_split") != "validation":
            continue
        report = result.get("classification_report", {})
        spam_report = report.get("Spam", {}) if isinstance(report, dict) else {}
        values = {
            "Accuracy (%)": result.get("accuracy"),
            "Spam Precision (%)": result.get("precision_spam", spam_report.get("precision")),
            "Spam Recall (%)": result.get("recall_spam", spam_report.get("recall")),
            "Spam F1 (%)": result.get("f1_spam", spam_report.get("f1-score")),
        }
        if all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in values.values()
        ):
            comparison.append(
                {"Model": name, **{key: round(value * 100, 2) for key, value in values.items()}}
            )
    if comparison:
        st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
    else:
        st.info("No validation model-comparison results are available.")

    _render_waterfall(scanner_result)
