"""Overview page for ScripSift model performance and forensic evidence."""

import html
import math
import re

import plotly.express as px
import streamlit as st

from ui.theme import apply_plotly_theme, get_theme_tokens


SAMPLE_EMAIL = (
    "Subject: Re: payment review\n\n"
    "This is not spam. Urgent wire transfer required today."
)


def _metric_value(test_metrics: dict | None, key: str) -> float | None:
    if not isinstance(test_metrics, dict):
        return None
    value = test_metrics.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None
    return float(value)


def _sample_evidence(model) -> tuple[dict | None, float | None, str | None]:
    if model is None:
        return None, None, "The trained model is unavailable for live sample analysis."

    try:
        from model.predict import predict_email_details

        details = predict_email_details(SAMPLE_EMAIL, model=model)
        classes = list(model.classes_)
        spam_index = classes.index(1)
        not_spam_index = classes.index(0)
        log_probabilities = model.predict_log_proba([SAMPLE_EMAIL])[0]
        log_odds = float(
            log_probabilities[spam_index] - log_probabilities[not_spam_index]
        )
    except (AttributeError, IndexError, ValueError, TypeError) as error:
        return None, None, f"Could not calculate sample evidence: {error}"
    return details, log_odds, None


def _annotated_email(details: dict) -> str:
    highlights = {
        str(item["feature"]).casefold(): "hero-token"
        for item in details.get("spam_features", [])
    }
    highlights.update(
        {
            str(item["feature"]).casefold(): "hero-safe-token"
            for item in details.get("not_spam_features", [])
        }
    )
    for token in ("spam", "urgent", "wire", "transfer"):
        highlights.setdefault(token, "hero-token")
    highlights["not"] = "hero-negation-token"
    escaped = html.escape(SAMPLE_EMAIL)
    for token, style_class in sorted(
        highlights.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if not token:
            continue
        escaped = re.sub(
            rf"(?<![\w])({re.escape(html.escape(token))})(?![\w])",
            rf'<mark class="{style_class}">\1</mark>',
            escaped,
            flags=re.IGNORECASE,
        )
    return escaped.replace("\n", "<br>")


def _render_hero(model) -> None:
    details, log_odds, error = _sample_evidence(model)
    st.markdown(
        """
        <section class="hero">
            <p class="case-kicker">SCRIPSIFT / NEGATION-AWARE FORENSICS</p>
            <h1>Read the evidence, not just the words.</h1>
            <p>A live model analysis of a message that says “not spam” while demanding an urgent wire transfer.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if error:
        st.warning(error)
        return

    spam_probability = float(details["spam_probability"])
    not_spam_probability = float(details["not_spam_probability"])
    st.markdown(
        f"""
        <section class="overview-forensic-card">
            <div class="overview-email">
                <div class="overview-email-meta">
                    <span>SPECIMEN / SAMPLE MESSAGE</span>
                    <span>MODEL VERDICT: {html.escape(details["label"].upper())}</span>
                </div>
                <div class="overview-email-body">{_annotated_email(details)}</div>
            </div>
            <div class="overview-evidence">
                <div class="overview-score">
                    <span class="overview-evidence-label">SPAM PROBABILITY</span>
                    <strong>{spam_probability:.2f}%</strong>
                    <span class="overview-evidence-label">NOT SPAM {not_spam_probability:.2f}%</span>
                </div>
                <div class="overview-log-odds">
                    <span class="overview-evidence-label">LIVE LOG-ODDS / SPAM : NOT SPAM</span>
                    <strong>{log_odds:+.3f}</strong>
                    <p>Positive values favor Spam. “not” remains in the feature stream; the separate urgency and transfer tokens still contribute their learned evidence.</p>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if details.get("explanation_available"):
        evidence = sorted(
            details.get("spam_features", []) + details.get("not_spam_features", []),
            key=lambda item: abs(float(item["contribution"])),
            reverse=True,
        )
        if evidence:
            st.caption(
                "Observed token contributions (Spam direction): "
                + " · ".join(
                    f"`{item['feature']}` {float(item['contribution']):+.3f}"
                    for item in evidence[:6]
                )
            )


def render_overview(
    metadata: dict,
    selected_model_name: str | None,
    test_metrics: dict | None,
    warnings: list[str],
    model,
    history: list[dict],
) -> None:
    _render_hero(model)

    st.markdown('<div class="section-heading">Independent test metrics</div>', unsafe_allow_html=True)
    definitions = {
        "Accuracy": ("accuracy", "Share of all messages classified correctly."),
        "Precision": ("precision_spam", "How often a spam prediction is correct."),
        "Recall": ("recall_spam", "Share of spam messages successfully caught."),
        "F1": ("f1_spam", "Balances spam precision and spam recall."),
    }
    metric_columns = st.columns(4)
    for column, (label, (key, explanation)) in zip(metric_columns, definitions.items()):
        value = _metric_value(test_metrics, key)
        with column:
            if value is None:
                st.metric(label, "Unavailable")
            else:
                st.metric(label, f"{value * 100:.2f}%")
            with st.popover("Definition"):
                st.markdown(f"**{label}**")
                st.write(explanation)
                st.caption("Measured on the grouped independent test set.")

    if warnings:
        st.warning(" ".join(warnings))
    if test_metrics is None:
        st.info("Independent test metrics are unavailable; validation scores are not substituted.")

    st.markdown('<div class="section-heading">System overview</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Selected model")
            st.write(selected_model_name or "Unavailable")
            st.markdown("#### Dataset split")
            dataset_columns = st.columns(3)
            for column, label, key in zip(
                dataset_columns,
                ("Total", "Training", "Testing"),
                ("rows_used", "train_rows", "test_rows"),
            ):
                value = metadata.get(key)
                column.metric(
                    label,
                    f"{value:,}" if isinstance(value, int) else "Unavailable",
                )

    with right:
        distribution = metadata.get("class_distribution", {})
        not_spam = distribution.get("not_spam") if isinstance(distribution, dict) else None
        spam = distribution.get("spam") if isinstance(distribution, dict) else None
        if all(isinstance(value, int) and value >= 0 for value in (not_spam, spam)):
            fig = px.pie(
                names=["Not Spam", "Spam"],
                values=[not_spam, spam],
                hole=0.68,
                title="Dataset class distribution",
                color=["Not Spam", "Spam"],
                color_discrete_map={
                    "Not Spam": get_theme_tokens()["success"],
                    "Spam": get_theme_tokens()["danger"],
                },
            )
            fig.update_traces(
                textinfo="label+percent",
                marker=dict(line=dict(color="rgba(0,0,0,0)", width=0)),
            )
            st.plotly_chart(
                apply_plotly_theme(fig),
                use_container_width=True,
                theme=None,
            )
        else:
            st.info("Dataset class distribution is unavailable.")

    st.markdown('<div class="section-heading">Recent scans</div>', unsafe_allow_html=True)
    if history:
        from ui.history import history_frame

        st.dataframe(
            history_frame(history).head(5),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No scans yet. Open Email Scanner to analyze your first message.")
