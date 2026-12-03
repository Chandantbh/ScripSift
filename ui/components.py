"""Reusable Streamlit components used throughout the dashboard."""

import html

import streamlit as st


def glass_card(key: str | None = None):
    return st.container(border=True, key=key)


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="sg-empty-state">
            <svg viewBox="0 0 64 64" role="img" aria-hidden="true">
                <rect x="10" y="12" width="44" height="38" rx="8"
                    fill="none" stroke="currentColor" stroke-width="2"/>
                <path d="M18 23h28M18 31h18M18 39h12"
                    fill="none" stroke="currentColor" stroke-width="2"
                    stroke-linecap="round"/>
                <circle cx="47" cy="45" r="8" fill="var(--sg-surface-soft)"/>
                <path d="M44 45h6M47 42v6" stroke="currentColor"
                    stroke-width="1.5" stroke-linecap="round"/>
            </svg>
            <strong>{html.escape(title)}</strong>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_explainer(label: str, explanation: str) -> None:
    with st.popover(f"About {label}"):
        st.markdown(f"**{label}**")
        st.write(explanation)
