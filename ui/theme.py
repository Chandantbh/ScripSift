"""Shared color tokens and Plotly styling for the dashboard."""


FONT_FAMILY = (
    "Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "
    '"Segoe UI", sans-serif'
)

LIGHT_PALETTE = {
    "background": "#EEF1F5",
    "surface": "#FFFFFF",
    "surface2": "#E2E7EE",
    "border": "rgba(15, 23, 42, 0.12)",
    "text": "#0F172A",
    "muted": "#475569",
    "accent": "#52525B",
    "success": "#16A34A",
    "danger": "#DC2626",
    "grid": "rgba(0, 0, 0, 0.08)",
}

DARK_PALETTE = {
    "background": "#0B0B0D",
    "surface": "#131316",
    "surface2": "#1A1A1F",
    "border": "rgba(255, 255, 255, 0.08)",
    "text": "#F4F4F6",
    "muted": "#8E8E98",
    "accent": "#A1A1AA",
    "success": "#22C55E",
    "danger": "#EF4444",
    "grid": "rgba(255, 255, 255, 0.08)",
}

_CSS_PALETTE = {
    "background": "var(--sg-background)",
    "surface": "var(--sg-surface)",
    "surface2": "var(--sg-surface-soft)",
    "border": "var(--sg-border)",
    "text": "var(--sg-text)",
    "muted": "var(--sg-muted)",
    "accent": "var(--sg-accent)",
    "success": "var(--sg-success)",
    "danger": "var(--sg-danger)",
    "grid": "var(--sg-grid)",
}


def get_theme_tokens(theme: str = "auto") -> dict[str, str]:
    if theme == "light":
        return LIGHT_PALETTE.copy()
    if theme == "dark":
        return DARK_PALETTE.copy()
    return _CSS_PALETTE.copy()


def apply_plotly_theme(fig, palette: dict[str, str] | None = None):
    colors = palette or _CSS_PALETTE
    fig.update_layout(
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family=FONT_FAMILY, size=12, color=colors["text"]),
        colorway=[
            colors["accent"],
            colors["muted"],
            colors["success"],
            colors["danger"],
        ],
        title_font=dict(size=16, color=colors["text"]),
        margin=dict(l=24, r=24, t=58, b=24),
    )
    fig.update_xaxes(
        gridcolor=colors["grid"],
        linecolor=colors["border"],
        zerolinecolor=colors["grid"],
        tickfont_color=colors["muted"],
        title_font_color=colors["text"],
    )
    fig.update_yaxes(
        gridcolor=colors["grid"],
        linecolor=colors["border"],
        zerolinecolor=colors["grid"],
        tickfont_color=colors["muted"],
        title_font_color=colors["text"],
    )
    return fig
