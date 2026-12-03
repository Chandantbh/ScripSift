"""Session scan history, filters, timeline, and export."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import render_empty_state
from ui.theme import apply_plotly_theme, get_theme_tokens


def history_frame(history: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in history
        ]
    )


def _open_scanner() -> None:
    st.session_state.active_page = "Email Scanner"


def _render_timeline(frame: pd.DataFrame) -> None:
    timeline = frame.iloc[::-1].reset_index(drop=True).copy()
    timeline["Scan"] = range(1, len(timeline) + 1)
    if "Spam Probability" in timeline.columns:
        timeline["Spam Probability (%)"] = pd.to_numeric(
            timeline["Spam Probability"].astype(str).str.rstrip("%"),
            errors="coerce",
        )
    else:
        timeline["Spam Probability (%)"] = None

    if timeline["Spam Probability (%)"].notna().any():
        fig = px.scatter(
            timeline,
            x="Scan",
            y="Spam Probability (%)",
            color="Prediction",
            hover_data=[
                column
                for column in ("Timestamp", "Time", "Feedback", "Message Preview")
                if column in timeline.columns
            ],
            color_discrete_map={
                "Spam": get_theme_tokens()["danger"],
                "Not Spam": get_theme_tokens()["success"],
            },
            title="Scan timeline",
        )
        fig.update_traces(
            mode="lines+markers",
            marker=dict(size=10, line=dict(width=1)),
            line=dict(width=1),
        )
        fig.update_yaxes(range=[0, 100], title="Spam probability (%)")
        fig.update_xaxes(title="Scan sequence")
        st.plotly_chart(
            apply_plotly_theme(fig),
            use_container_width=True,
            theme=None,
        )
    else:
        st.info("Spam-probability values are unavailable for the scan timeline.")


def render_history(history: list[dict]) -> None:
    st.markdown(
        """
        <section class="hero">
            <p class="case-kicker">SCRIPSIFT / SESSION RECORD</p>
            <h1>Scan history</h1>
            <p>Review verdicts, model probabilities, and feedback from this session.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if not history:
        render_empty_state(
            "No scans in this session",
            "Your analysis timeline and exports will appear here.",
        )
        st.button(
            "Scan your first email",
            type="primary",
            on_click=_open_scanner,
            use_container_width=True,
        )
        return

    frame = history_frame(history)
    prediction = frame.get("Prediction", pd.Series(dtype=str))
    feedback = frame.get("Feedback", pd.Series(dtype=str))
    total_column, spam_column, clear_column = st.columns(3)
    total_column.metric("Scans this session", f"{len(frame):,}")
    spam_column.metric("Spam flagged", f"{int((prediction == 'Spam').sum()):,}")
    clear_column.metric("Not Spam", f"{int((prediction == 'Not Spam').sum()):,}")

    verdict_options = ["All", *sorted(str(value) for value in prediction.dropna().unique())]
    feedback_options = ["All", *sorted(str(value) for value in feedback.dropna().unique())]
    filter_columns = st.columns(2)
    selected_verdict = filter_columns[0].selectbox(
        "Verdict",
        verdict_options,
        key="history_verdict_filter",
    )
    selected_feedback = filter_columns[1].selectbox(
        "Feedback",
        feedback_options,
        key="history_feedback_filter",
    )

    filtered = frame.copy()
    if selected_verdict != "All":
        filtered = filtered[filtered["Prediction"] == selected_verdict]
    if selected_feedback != "All":
        filtered = filtered[filtered["Feedback"] == selected_feedback]

    st.markdown('<div class="section-heading">Scan timeline</div>', unsafe_allow_html=True)
    _render_timeline(filtered)

    donut_column, table_column = st.columns([1, 2])
    with donut_column:
        verdict_counts = filtered.get("Prediction", pd.Series(dtype=str)).value_counts()
        if not verdict_counts.empty:
            donut_counts = verdict_counts.rename(index={"Not Spam": "Ham"})
            fig = px.pie(
                names=donut_counts.index,
                values=donut_counts.values,
                hole=0.68,
                title="Spam vs Ham",
                color=donut_counts.index,
                color_discrete_map={
                    "Spam": get_theme_tokens()["danger"],
                    "Ham": get_theme_tokens()["success"],
                },
            )
            fig.update_traces(textinfo="label+value")
            st.plotly_chart(
                apply_plotly_theme(fig),
                use_container_width=True,
                theme=None,
            )

    with table_column:
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        export_data = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export filtered history (CSV)",
            data=export_data,
            file_name="scripsift-scan-history.csv",
            mime="text/csv",
            use_container_width=True,
        )
