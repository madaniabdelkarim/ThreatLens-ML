"""
IBM Carbon-inspired light theme for the ThreatLens ML laboratory.

Design direction (Phase 9): light professional interface, neutral
background, strong typography (IBM Plex Sans), consistent 8px spacing,
subtle 1px borders, purposeful charts. No gradients, no decorative cards.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Carbon Design System core palette
CARBON = {
    "blue": "#0f62fe",       # interactive / primary
    "red": "#da1e28",        # danger / attack
    "green": "#198038",      # success / normal
    "purple": "#8a3ffc",
    "teal": "#007d79",
    "yellow": "#f1c21b",     # warning
    "gray_100": "#161616",   # text
    "gray_70": "#525252",    # secondary text
    "gray_30": "#c6c6c6",
    "gray_10": "#e0e0e0",    # borders
    "gray_5": "#f4f4f4",     # subtle background
    "white": "#ffffff",
}

CLASS_COLORS = {0: CARBON["blue"], 1: CARBON["red"]}
MODEL_COLORS = {
    "logistic_regression": CARBON["blue"],
    "random_forest": CARBON["teal"],
    "isolation_forest": CARBON["purple"],
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', -apple-system, 'Segoe UI', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }

h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif; color: #161616; letter-spacing: -0.01em; }
h1 { font-weight: 600; font-size: 1.9rem; }
h2 { font-weight: 600; font-size: 1.35rem; margin-top: 1.6rem; }
h3 { font-weight: 600; font-size: 1.05rem; }

.tl-page-header { border-bottom: 1px solid #e0e0e0; padding-bottom: 0.9rem; margin-bottom: 1.4rem; }
.tl-page-title { font-size: 1.9rem; font-weight: 600; color: #161616; margin: 0; }
.tl-page-desc { color: #525252; font-size: 0.95rem; margin: 0.35rem 0 0 0; max-width: 70ch; }

.tl-section-caption { color: #525252; font-size: 0.85rem; margin: -0.4rem 0 0.8rem 0; }

.tl-tile { background: #ffffff; border: 1px solid #e0e0e0; border-left: 3px solid #0f62fe;
           padding: 0.8rem 1rem; margin-bottom: 0.6rem; }
.tl-tile-label { font-size: 0.78rem; color: #525252; text-transform: uppercase; letter-spacing: 0.04em; }
.tl-tile-value { font-size: 1.5rem; font-weight: 600; color: #161616; margin-top: 0.15rem; }
.tl-tile-sub { font-size: 0.8rem; color: #525252; }

.tl-badge { display: inline-block; padding: 0.15rem 0.6rem; font-size: 0.75rem; font-weight: 600;
            border-radius: 2px; letter-spacing: 0.03em; }
.tl-badge-synthetic { background: #fff1f1; color: #a2191f; border: 1px solid #ffd7d9; }
.tl-badge-real { background: #defbe6; color: #0e6027; border: 1px solid #a7f0ba; }
.tl-badge-external { background: #fff8e1; color: #8e6a00; border: 1px solid #fddc69; }
.tl-badge-info { background: #edf5ff; color: #0043ce; border: 1px solid #d0e2ff; }

.tl-callout { border: 1px solid #e0e0e0; border-left: 3px solid #f1c21b; background: #fcf4d6;
              padding: 0.7rem 1rem; font-size: 0.88rem; color: #161616; margin: 0.8rem 0; }
.tl-callout-info { border-left-color: #0f62fe; background: #edf5ff; }

.tl-flow { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; margin: 0.8rem 0; }
.tl-flow-step { border: 1px solid #e0e0e0; background: #f4f4f4; padding: 0.45rem 0.8rem;
                font-size: 0.82rem; font-weight: 500; color: #161616; }
.tl-flow-arrow { color: #525252; font-size: 0.9rem; }

div[data-testid="stSidebar"] { background: #f4f4f4; border-right: 1px solid #e0e0e0; }
div[data-testid="stSidebar"] * { font-family: 'IBM Plex Sans', sans-serif; }

.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #e0e0e0; }
.stTabs [data-baseweb="tab"] { font-weight: 500; font-size: 0.9rem; }

code, .stCodeBlock { font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family="IBM Plex Sans, sans-serif", color=CARBON["gray_100"], size=13),
        paper_bgcolor=CARBON["white"],
        plot_bgcolor=CARBON["white"],
        colorway=[CARBON["blue"], CARBON["red"], CARBON["teal"], CARBON["purple"],
                  CARBON["yellow"], CARBON["gray_70"]],
        xaxis=dict(gridcolor=CARBON["gray_10"], zerolinecolor=CARBON["gray_30"],
                   linecolor=CARBON["gray_10"], ticks="outside", tickcolor=CARBON["gray_30"]),
        yaxis=dict(gridcolor=CARBON["gray_10"], zerolinecolor=CARBON["gray_30"],
                   linecolor=CARBON["gray_10"], ticks="outside", tickcolor=CARBON["gray_30"]),
        title=dict(font=dict(size=15, color=CARBON["gray_100"]), x=0, xanchor="left"),
        legend=dict(bgcolor="rgba(255,255,255,0)"),
        margin=dict(l=60, r=30, t=60, b=50),
        hoverlabel=dict(font=dict(family="IBM Plex Sans, sans-serif")),
    )
    pio.templates["threatlens"] = template
    pio.templates.default = "plotly_white+threatlens"


def page_header(title: str, description: str) -> None:
    st.markdown(
        f'<div class="tl-page-header"><p class="tl-page-title">{title}</p>'
        f'<p class="tl-page-desc">{description}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None) -> None:
    st.markdown(f"## {title}")
    if caption:
        st.markdown(f'<p class="tl-section-caption">{caption}</p>', unsafe_allow_html=True)


def tile(label: str, value: str, sub: str | None = None, accent: str = CARBON["blue"]) -> str:
    sub_html = f'<div class="tl-tile-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="tl-tile" style="border-left-color:{accent}">'
        f'<div class="tl-tile-label">{label}</div>'
        f'<div class="tl-tile-value">{value}</div>{sub_html}</div>'
    )


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="tl-badge tl-badge-{kind}">{text}</span>'


def data_source_badge(source_type: str | None) -> str:
    if source_type == "synthetic":
        return badge("SYNTHETIC DATA — DEMO ONLY", "synthetic")
    if source_type == "real":
        return badge("REAL UNSW-NB15", "real")
    if source_type == "external":
        return badge("EXTERNAL UPLOAD — UNVERIFIED", "external")
    return badge("NO DATA LOADED", "info")


def synthetic_callout(source_type: str | None) -> None:
    if source_type == "synthetic":
        st.markdown(
            '<div class="tl-callout"><b>Synthetic data.</b> All metrics on this page come from '
            'generated demonstration data, not real network traffic. They show the pipeline '
            'works — they do <b>not</b> measure real-world detection performance.</div>',
            unsafe_allow_html=True,
        )


def flow_diagram(steps: list[str]) -> None:
    parts = []
    for i, s in enumerate(steps):
        parts.append(f'<div class="tl-flow-step">{s}</div>')
        if i < len(steps) - 1:
            parts.append('<div class="tl-flow-arrow">→</div>')
    st.markdown(f'<div class="tl-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def model_label(name: str) -> str:
    return name.replace("_", " ").title()
