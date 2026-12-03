"""Shared case-file color tokens and Plotly styling."""


FONT_FAMILY = '"IBM Plex Sans", ui-sans-serif, -apple-system, sans-serif'
MONO_FONT_FAMILY = '"IBM Plex Mono", ui-monospace, SFMono-Regular, monospace'

LIGHT_PALETTE = {
    "background": "#F1F2F4",
    "surface": "#FFFFFF",
    "surface2": "#E8EAED",
    "border": "#C9CDD3",
    "text": "#1D2733",
    "muted": "#596575",
    "accent": "#A32636",
    "success": "#3E5064",
    "danger": "#A32636",
    "grid": "#DDE0E4",
}

DARK_PALETTE = {
    "background": "#151A20",
    "surface": "#1D242C",
    "surface2": "#252E38",
    "border": "#3A4653",
    "text": "#E8EBEF",
    "muted": "#A5AFBB",
    "accent": "#D65A68",
    "success": "#9AAABD",
    "danger": "#D65A68",
    "grid": "#303B47",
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
        gridwidth=1,
        griddash="solid",
        linecolor=colors["border"],
        linewidth=1,
        zerolinecolor=colors["grid"],
        tickfont=dict(family=MONO_FONT_FAMILY, color=colors["muted"]),
        title_font=dict(family=FONT_FAMILY, color=colors["text"]),
    )
    fig.update_yaxes(
        gridcolor=colors["grid"],
        gridwidth=1,
        griddash="solid",
        linecolor=colors["border"],
        linewidth=1,
        zerolinecolor=colors["grid"],
        tickfont=dict(family=MONO_FONT_FAMILY, color=colors["muted"]),
        title_font=dict(family=FONT_FAMILY, color=colors["text"]),
    )
    return fig
