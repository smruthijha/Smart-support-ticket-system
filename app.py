from pathlib import Path
import sys
from datetime import datetime
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.classification import (
    load_dataset,
    load_model,
    predict_ticket,
    evaluate_model
)
from modules.priority_detection import predict_priority
from modules.sentiment_analysis import analyze_sentiment
from modules.ticket_routing import route_ticket
from utils.visualizations import (
    category_chart,
    priority_chart,
    sentiment_chart
)


def render_html(block):
    """Render an HTML snippet.

    Lines are stripped and joined so Markdown never mistakes indented or
    blank-line-separated HTML for a code block.
    """
    flat = "".join(line.strip() for line in str(block).splitlines())
    st.markdown(flat, unsafe_allow_html=True)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SupportIQ | Ticket Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# PREMIUM UI THEME
# ==================================================

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0A101D;
    --bg-deep: #070B15;
    --surface: #111B2E;
    --surface-2: #16233B;
    --line: #223250;
    --line-2: #2E4268;
    --ink: #FFFFFF;
    --ink-2: #E2E8F0;
    --muted: #A5B3C7;
    --blue: #4F8CFF;
    --blue-dark: #2F6BE0;
    --cyan: #38BDF8;
    --teal: #2DD4BF;
    --blue-soft: rgba(79,140,255,.14);
    --shadow-sm: 0 1px 2px rgba(0,0,0,.25), 0 8px 22px rgba(0,0,0,.28);
    --shadow-md: 0 2px 6px rgba(0,0,0,.30), 0 18px 40px rgba(0,0,0,.40);
}

/* ---------- BASE ---------- */

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', -apple-system, 'Segoe UI', sans-serif;
}

.stApp {
    color-scheme: dark;
    color: var(--ink) !important;
    background:
        radial-gradient(900px 480px at 100% -8%, rgba(79,140,255,.14), transparent 60%),
        radial-gradient(800px 520px at -8% 0%, rgba(45,212,191,.07), transparent 55%),
        var(--bg) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"] *,
[data-testid="stExpandSidebarButton"] * {
    color: var(--ink) !important;
}

.block-container {
    max-width: 1440px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* ---------- TYPOGRAPHY ---------- */

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: var(--ink) !important;
    font-weight: 800 !important;
    letter-spacing: -.03em;
}

.stApp h3 {
    font-size: 1.45rem !important;
}

.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: var(--ink-2);
}

.stApp [data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
    font-size: .88rem;
}

.stApp [data-testid="stWidgetLabel"] p,
.stApp label p {
    color: var(--ink) !important;
    font-weight: 700 !important;
    font-size: .8rem !important;
    letter-spacing: .07em;
    text-transform: uppercase;
}

/* ---------- SIDEBAR ---------- */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--bg-deep) 0%, #0B1424 100%) !important;
    border-right: 1px solid var(--line);
}

section[data-testid="stSidebar"] * {
    color: var(--ink-2);
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * {
    color: var(--muted) !important;
}

section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: var(--muted) !important;
    font-size: .68rem !important;
    font-weight: 800 !important;
    letter-spacing: .16em;
    text-transform: uppercase;
}

section[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 12px;
    padding: 11px 14px;
    transition: background .2s ease, border-color .2s ease;
    width: 100%;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
    background: rgba(255,255,255,.05);
    border-color: var(--line);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: var(--blue-soft);
    border-color: rgba(79,140,255,.55);
    box-shadow: inset 3px 0 0 var(--blue);
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label p {
    color: var(--ink-2) !important;
    font-size: .92rem !important;
    font-weight: 600 !important;
    letter-spacing: 0;
    text-transform: none;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--line);
}

.brand-lockup {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 6px 0 4px;
}

.brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: linear-gradient(135deg, #4F8CFF, #38BDF8);
    color: #FFFFFF !important;
    display: grid;
    place-items: center;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 6px 18px rgba(79,140,255,.40);
}

.brand-name {
    font-size: 1.3rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -.03em;
}

.brand-sub {
    font-family: 'DM Mono', monospace;
    color: var(--muted) !important;
    font-size: .6rem;
    letter-spacing: .14em;
    margin: 4px 0 28px 54px;
}

.side-card {
    margin-top: 34px;
    padding: 16px 16px 14px;
    border: 1px solid var(--line);
    background: rgba(255,255,255,.03);
    border-radius: 14px;
}

.side-title {
    font-family: 'DM Mono', monospace;
    color: var(--cyan) !important;
    font-size: .64rem;
    font-weight: 500;
    letter-spacing: .16em;
    margin-bottom: 11px;
}

.side-line {
    display: flex;
    align-items: center;
    gap: 9px;
    color: var(--ink-2) !important;
    font-size: .8rem;
    line-height: 1.5;
    padding: 4px 0;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 0 3px rgba(52,211,153,.20);
    flex-shrink: 0;
}

.side-dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--blue);
    flex-shrink: 0;
}

.side-meta {
    margin-top: 16px;
    color: var(--muted) !important;
    font-size: .72rem;
    line-height: 1.6;
}

/* ---------- HERO ---------- */

.hero {
    position: relative;
    overflow: hidden;
    padding: 40px 44px;
    border-radius: 24px;
    border: 1px solid rgba(79,140,255,.25);
    background:
        radial-gradient(520px 260px at 90% 0%, rgba(56,189,248,.28), transparent 65%),
        linear-gradient(120deg, #0B1B3A 0%, #13306B 55%, #1A5C8F 100%);
    margin-bottom: 30px;
    box-shadow: var(--shadow-md);
    animation: slideUp .55s ease both;
}

.hero:after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -70px;
    top: -120px;
    border: 1px solid rgba(147,197,253,.40);
    border-radius: 50%;
    box-shadow:
        0 0 0 28px rgba(147,197,253,.05),
        0 0 0 60px rgba(147,197,253,.035),
        0 0 0 96px rgba(147,197,253,.02);
}

.hero h1 {
    font-size: clamp(2rem, 4vw, 2.9rem);
    font-weight: 800 !important;
    color: #FFFFFF !important;
    letter-spacing: -.045em;
    line-height: 1.12;
    margin: 12px 0 14px;
    padding: 0;
}

.hero p {
    color: #E2E8F0 !important;
    font-size: .98rem;
    max-width: 640px;
    line-height: 1.75;
    margin: 0;
}

.eyebrow {
    font-family: 'DM Mono', monospace;
    color: #93C5FD !important;
    font-size: .7rem;
    letter-spacing: .18em;
    text-transform: uppercase;
}

.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 24px;
}

.hero-chip {
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,.25);
    background: rgba(255,255,255,.08);
    color: #FFFFFF !important;
    font-size: .76rem;
    font-weight: 600;
    letter-spacing: .02em;
}

/* ---------- SECTION LABEL ---------- */

.section-label {
    font-family: 'DM Mono', monospace;
    color: var(--cyan) !important;
    font-size: .7rem;
    font-weight: 500;
    letter-spacing: .15em;
    text-transform: uppercase;
    margin-bottom: 6px;
}

/* ---------- CARDS ---------- */

.kpi, .panel, .result-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: var(--shadow-sm);
}

.kpi {
    position: relative;
    overflow: hidden;
    padding: 22px 22px 20px;
    min-height: 128px;
    height: 100%;
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}

.kpi:before {
    content: "";
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    background: linear-gradient(180deg, var(--blue), var(--teal));
}

.kpi:hover {
    transform: translateY(-3px);
    border-color: var(--line-2);
    box-shadow: var(--shadow-md);
}

.kpi-label {
    color: var(--muted) !important;
    font-size: .7rem;
    font-weight: 800;
    letter-spacing: .12em;
}

.kpi-value {
    font-size: 2.1rem;
    font-weight: 800;
    color: #FFFFFF !important;
    margin-top: 8px;
    letter-spacing: -.04em;
    line-height: 1.1;
}

.kpi-sub {
    color: var(--muted) !important;
    font-size: .76rem;
    margin-top: 6px;
}

.panel {
    padding: 24px;
    height: 100%;
}

.panel > b,
.panel-label {
    display: block;
    font-family: 'DM Mono', monospace;
    color: var(--cyan) !important;
    font-size: .7rem;
    font-weight: 500;
    letter-spacing: .15em;
    margin-bottom: 10px;
}

.small-muted {
    color: var(--muted) !important;
    font-size: .88rem;
    line-height: 1.7;
}

.small-muted b {
    color: #FFFFFF !important;
}

.overview-panel {
    min-height: 345px;
}

/* ---------- WORKFLOW ---------- */

.workflow-list {
    display: flex;
    flex-direction: column;
    gap: 22px;
}

.workflow-step {
    display: grid;
    grid-template-columns: 44px 1fr;
    gap: 14px;
    align-items: start;
}

.workflow-number {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: var(--blue-soft);
    border: 1px solid rgba(79,140,255,.35);
    color: #A9C8FF !important;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
    font-size: .86rem;
}

.workflow-title {
    color: #FFFFFF !important;
    font-weight: 800;
    font-size: .82rem;
    letter-spacing: .1em;
    margin-bottom: 3px;
}

.category-list {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin: 14px 0 22px;
}

.category-tag {
    display: inline-flex;
    align-items: center;
    background: var(--blue-soft);
    color: #CFE0FF !important;
    padding: 7px 13px;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 700;
    border: 1px solid rgba(79,140,255,.35);
}

.engine-list {
    display: flex;
    flex-direction: column;
    gap: 13px;
    margin-top: 6px;
}

.engine-item {
    display: flex;
    align-items: center;
    gap: 11px;
    color: var(--ink-2) !important;
    font-size: .88rem;
    font-weight: 500;
}

.engine-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--teal);
    flex-shrink: 0;
}

/* ---------- RESULT CARDS + BADGES ---------- */

.result-card {
    padding: 18px 20px;
    min-height: 98px;
}

.result-label {
    color: var(--muted) !important;
    font-size: .68rem;
    font-weight: 800;
    letter-spacing: .13em;
    margin-bottom: 10px;
}

.result-value {
    color: #FFFFFF !important;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -.015em;
    line-height: 1.3;
}

.badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: .88rem;
    font-weight: 800;
    letter-spacing: .01em;
    border: 1px solid transparent;
}

.badge-high    { background: rgba(248,113,113,.16); color: #FCA5A5 !important; border-color: rgba(248,113,113,.40); }
.badge-medium  { background: rgba(251,191,36,.15);  color: #FCD34D !important; border-color: rgba(251,191,36,.40); }
.badge-low     { background: rgba(52,211,153,.15);  color: #6EE7B7 !important; border-color: rgba(52,211,153,.40); }
.badge-neutral { background: rgba(148,163,184,.16); color: #E2E8F0 !important; border-color: rgba(148,163,184,.40); }

/* ---------- BUTTONS ---------- */

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 700;
    transition: all .2s ease;
    background: var(--surface-2);
    border: 1px solid var(--line-2);
    color: #FFFFFF !important;
}

div.stButton > button p,
div.stDownloadButton > button p {
    color: inherit !important;
    font-size: .9rem !important;
    font-weight: 700 !important;
    letter-spacing: 0 !important;
    text-transform: none !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border-color: var(--blue);
    background: #1B2C4A;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #4F8CFF, #2F6BE0);
    border: 1px solid #4F8CFF;
    color: #FFFFFF !important;
    box-shadow: 0 8px 22px rgba(47,107,224,.40);
}

div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #6199FF, #3B78F0);
    border-color: #6199FF;
    color: #FFFFFF !important;
}

/* ---------- INPUTS ---------- */

.stApp div[data-baseweb="textarea"],
.stApp div[data-baseweb="base-input"],
.stApp div[data-baseweb="input"] {
    background: #0D1626 !important;
    border-radius: 12px !important;
    border: 1px solid var(--line-2) !important;
}

.stApp div[data-baseweb="textarea"]:focus-within,
.stApp div[data-baseweb="input"]:focus-within {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(79,140,255,.22) !important;
}

.stApp textarea,
.stApp input {
    background: transparent !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF;
    font-size: .95rem !important;
}

.stApp textarea::placeholder,
.stApp input::placeholder {
    color: #8394AB !important;
    -webkit-text-fill-color: #8394AB !important;
    opacity: 1;
}

/* Main-area radio (segmented pills) */

.stApp [data-testid="stRadio"] [role="radiogroup"] label {
    background: var(--surface);
    border: 1px solid var(--line-2);
    border-radius: 999px;
    padding: 7px 16px;
}

.stApp [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: var(--blue-soft);
    border-color: var(--blue);
}

.stApp [data-testid="stRadio"] [role="radiogroup"] label p {
    color: #FFFFFF !important;
    font-size: .86rem !important;
    letter-spacing: 0;
    text-transform: none;
}

/* Selectbox + dropdown popover (rendered outside the app container) */

.stApp div[data-baseweb="select"] > div {
    background: #0D1626 !important;
    border: 1px solid var(--line-2) !important;
    border-radius: 12px !important;
}

.stApp div[data-baseweb="select"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stApp div[data-baseweb="select"] svg {
    fill: var(--muted) !important;
}

div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="popover"] ul,
div[data-baseweb="menu"] {
    background: var(--surface-2) !important;
    border-radius: 12px;
}

div[data-baseweb="popover"] li,
div[data-baseweb="popover"] li * {
    background: var(--surface-2);
    color: #FFFFFF !important;
}

div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] li:hover *,
div[data-baseweb="popover"] li[aria-selected="true"],
div[data-baseweb="popover"] li[aria-selected="true"] * {
    background: #22385F !important;
}

/* ---------- METRICS ---------- */

div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
}

[data-testid="stMetricLabel"] *,
[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-weight: 700;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #FFFFFF !important;
    font-weight: 800;
}

[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] * {
    color: var(--teal) !important;
}

/* ---------- TABLES / CHARTS ---------- */

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    background: var(--surface);
}

[data-testid="stPlotlyChart"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 10px 8px 4px;
    box-shadow: var(--shadow-sm);
    overflow: hidden;
}

/* ---------- TABS ---------- */

.stTabs [data-baseweb="tab"] {
    color: var(--ink-2) !important;
}

.stTabs [aria-selected="true"] {
    color: var(--blue) !important;
}

/* ---------- ALERTS / EMPTY-STATE MESSAGES (white text) ---------- */

[data-testid="stAlert"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-left: 4px solid var(--blue) !important;
    border-radius: 12px;
    box-shadow: var(--shadow-sm);
}

[data-testid="stAlert"],
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

[data-testid="stAlert"] svg {
    fill: var(--cyan) !important;
}

/* ---------- FILE UPLOADER ---------- */

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: #0D1626 !important;
    border: 1.5px dashed var(--line-2) !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: var(--ink-2) !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: var(--surface-2) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--line-2) !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

[data-testid="stFileUploaderFile"] * {
    color: #FFFFFF !important;
}

/* ---------- PROGRESS / SPINNER ---------- */

[data-testid="stProgress"] p,
.stProgress p {
    color: #FFFFFF !important;
    font-weight: 600;
    text-transform: none;
    letter-spacing: 0;
}

.stProgress div[role="progressbar"],
.stProgress > div > div {
    background: var(--line) !important;
    border-radius: 999px;
}

.stProgress div[role="progressbar"] > div,
.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--blue), var(--teal)) !important;
    border-radius: 999px;
}

[data-testid="stSpinner"] * {
    color: #FFFFFF !important;
}

/* ---------- MISC ---------- */

hr {
    border-color: var(--line) !important;
}

footer {
    visibility: hidden;
}

::selection {
    background: rgba(79,140,255,.45);
    color: #FFFFFF;
}

@keyframes slideUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}

@media (max-width: 768px) {
    .hero { padding: 28px 24px; }
    .block-container { padding-top: 1rem; }
}
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

TICKET_COLUMNS = [
    "ticket_id", "text", "category", "confidence",
    "priority", "priority_reason", "department",
    "sentiment", "created_at"
]

if "tickets" not in st.session_state:
    st.session_state.tickets = pd.DataFrame(columns=TICKET_COLUMNS)

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None


# ==================================================
# LOAD MODEL AND DATA
# ==================================================

@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_training_data():
    return load_dataset()


try:
    model = get_model()
    training_df = get_training_data()
except Exception as exc:
    st.error(f"Could not load the model or dataset: {exc}")
    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    render_html("""
    <div class="brand-lockup">
        <div class="brand-mark">S</div>
        <div class="brand-name">SupportIQ</div>
    </div>
    <div class="brand-sub">SERVICE INTELLIGENCE PLATFORM</div>
    """)

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Analyze Ticket",
            "Ticket Management",
            "Analytics",
            "Model Evaluation"
        ],
        key="main_navigation"
    )

    render_html("""
    <div class="side-card">
        <div class="side-title">SYSTEM STATUS</div>
        <div class="side-line"><span class="status-dot"></span>NLP engine active</div>
        <div class="side-line"><span class="side-dot"></span>Classifier · TF-IDF + ML</div>
        <div class="side-line"><span class="side-dot"></span>Version 1.0.0</div>
    </div>
    <div class="side-card" style="margin-top:14px;">
        <div class="side-title">MODEL INFORMATION</div>
        <div class="side-line"><span class="side-dot"></span>TF-IDF + Logistic Regression</div>
        <div class="side-line"><span class="side-dot"></span>Classical NLP pipeline</div>
        <div class="side-line"><span class="side-dot"></span>No Transformers or LLM APIs</div>
    </div>
    <div class="side-meta">Prototype build · Human review recommended</div>
    """)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def enrich_ticket(ticket_text, ticket_id=None):

    prediction = predict_ticket(ticket_text, model)
    priority, reason = predict_priority(ticket_text)
    sentiment, sentiment_score = analyze_sentiment(ticket_text)

    return {
        "ticket_id": ticket_id or (
            f"SUP-{datetime.now().strftime('%y%m%d%H%M%S%f')[-8:]}"
        ),
        "text": ticket_text,
        "category": prediction["category"],
        "confidence": prediction["confidence"],
        "priority": priority,
        "priority_reason": reason,
        "department": route_ticket(prediction["category"]),
        "sentiment": sentiment,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }


PRIORITY_TONE = {"high": "high", "medium": "medium", "low": "low"}
SENTIMENT_TONE = {"positive": "low", "neutral": "neutral", "negative": "high"}

CHART_PALETTE = ["#4F8CFF", "#2DD4BF", "#F5B84B", "#A78BFA", "#38BDF8", "#F472B6"]


def style_fig(fig):
    """Apply a consistent, readable theme to every Plotly figure."""
    ink, muted, grid = "#E5ECF6", "#A5B3C7", "#22304A"

    fig.update_layout(
        paper_bgcolor="#111B2E",
        plot_bgcolor="#111B2E",
        colorway=CHART_PALETTE,
        font=dict(family="Manrope, sans-serif", color=ink, size=12),
        title=dict(font=dict(size=15, color=ink)),
        legend=dict(font=dict(color=ink), title=dict(font=dict(color=muted))),
        margin=dict(l=18, r=18, t=52, b=18),
        hoverlabel=dict(
            bgcolor="#16233B",
            font=dict(color=ink, family="Manrope, sans-serif"),
            bordercolor="#2E4268"
        ),
    )
    fig.update_xaxes(
        gridcolor=grid, linecolor="#2E4268", zerolinecolor=grid,
        tickfont=dict(color=muted), title_font=dict(color=muted)
    )
    fig.update_yaxes(
        gridcolor=grid, linecolor="#2E4268", zerolinecolor=grid,
        tickfont=dict(color=muted), title_font=dict(color=muted)
    )
    fig.update_coloraxes(showscale=False)
    return fig


def result_card(label, value, tone=None):
    value_html = escape(str(value))

    if tone:
        value_html = f'<span class="badge badge-{tone}">{value_html}</span>'

    render_html(
        f"""
        <div class="result-card">
            <div class="result-label">{escape(str(label))}</div>
            <div class="result-value">{value_html}</div>
        </div>
        """
    )


def kpi(label, value, sub=""):
    render_html(f"""
        <div class="kpi">
            <div class="kpi-label">{escape(str(label))}</div>
            <div class="kpi-value">{escape(str(value))}</div>
            <div class="kpi-sub">{escape(str(sub))}</div>
        </div>
        """)


def section_label(text):
    st.markdown(
        f'<div class="section-label">{escape(str(text))}</div>',
        unsafe_allow_html=True
    )


def add_tickets(rows, append=False):
    """Store analyzed tickets.

    By default the new batch REPLACES the previous data so old tickets
    never linger. Tick "Keep previous tickets" to append instead.
    """
    if not rows:
        return

    new_df = pd.DataFrame(rows)

    if append and not st.session_state.tickets.empty:
        st.session_state.tickets = pd.concat(
            [st.session_state.tickets, new_df],
            ignore_index=True
        )
    else:
        st.session_state.tickets = new_df.reset_index(drop=True)


# ==================================================
# PAGE HERO
# ==================================================

render_html("""
<div class="hero">
    <div class="eyebrow">CUSTOMER EXPERIENCE / INTELLIGENCE</div>
    <h1>Support operations,<br>made smarter.</h1>
    <p>
        An intelligent ticket management workspace for classifying,
        prioritizing and routing customer requests.
        Turn customer messages into structured support insights.
    </p>
    <div class="hero-chips">
        <span class="hero-chip">Classify</span>
        <span class="hero-chip">Prioritize</span>
        <span class="hero-chip">Detect sentiment</span>
        <span class="hero-chip">Route</span>
    </div>
</div>
""")

tickets = st.session_state.tickets


# ==================================================
# 1. OVERVIEW
# ==================================================

if page == "Overview":

    section_label("WORKSPACE / OVERVIEW")
    st.subheader("Your support command centre")
    st.caption("A real-time summary of tickets processed during this session.")

    total = len(tickets)
    high = int((tickets["priority"] == "High").sum()) if total else 0
    avg_conf = float(tickets["confidence"].mean()) if total else 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi("TOTAL TICKETS", total, "Processed this session")

    with c2:
        kpi("HIGH PRIORITY", high, "Requires prompt human review")

    with c3:
        kpi(
            "CATEGORIES",
            training_df["category"].nunique(),
            "Supported ticket classes"
        )

    with c4:
        kpi(
            "AVG. CONFIDENCE",
            f"{avg_conf:.0%}" if total else "—",
            "Average classification confidence"
        )

    st.write("")

    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.subheader("How SupportIQ works")

        render_html("""
        <div class="panel overview-panel">
            <div class="workflow-list">

                <div class="workflow-step">
                    <div class="workflow-number">01</div>
                    <div>
                        <div class="workflow-title">UNDERSTAND</div>
                        <div class="small-muted">
                            Clean customer messages and convert text into TF-IDF features.
                        </div>
                    </div>
                </div>

                <div class="workflow-step">
                    <div class="workflow-number">02</div>
                    <div>
                        <div class="workflow-title">CLASSIFY</div>
                        <div class="small-muted">
                            Logistic Regression predicts the most likely support category.
                        </div>
                    </div>
                </div>

                <div class="workflow-step">
                    <div class="workflow-number">03</div>
                    <div>
                        <div class="workflow-title">PRIORITIZE</div>
                        <div class="small-muted">
                            Transparent keyword rules estimate the urgency of a ticket.
                        </div>
                    </div>
                </div>

                <div class="workflow-step">
                    <div class="workflow-number">04</div>
                    <div>
                        <div class="workflow-title">ROUTE</div>
                        <div class="small-muted">
                            Assign the predicted category to a responsible support department.
                        </div>
                    </div>
                </div>

            </div>
        </div>
        """)

    with right:
        st.subheader("Supported categories")

        categories_html = "".join(
            f'<span class="category-tag">{escape(str(cat))}</span>'
            for cat in sorted(
                training_df["category"].dropna().unique()
            )
        )

        st.markdown(
            f'<div class="category-list">{categories_html}</div>',
            unsafe_allow_html=True
        )

        render_html("""
        <div class="panel overview-panel">
            <b>PROCESSING ENGINE</b>

            <div class="engine-list">
                <div class="engine-item">
                    <span class="engine-dot"></span>
                    Classical NLP architecture
                </div>
                <div class="engine-item">
                    <span class="engine-dot"></span>
                    TF-IDF vectorization
                </div>
                <div class="engine-item">
                    <span class="engine-dot"></span>
                    Logistic Regression
                </div>
                <div class="engine-item">
                    <span class="engine-dot"></span>
                    Rule-based priority detection
                </div>
                <div class="engine-item">
                    <span class="engine-dot"></span>
                    Rule-based department routing
                </div>
            </div>
        </div>
        """)

    if total:
        st.write("")
        st.subheader("Recently processed tickets")

        recent = tickets.sort_values(
            "created_at",
            ascending=False
        ).head(5)

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "No tickets have been analyzed in this session. "
            "Open Analyze Ticket to process your first request."
        )


# ==================================================
# 2. ANALYZE TICKET
# ==================================================

elif page == "Analyze Ticket":

    section_label("WORKSPACE / TICKET ANALYSIS")
    st.subheader("Analyze a support request")
    st.caption(
        "Classify customer messages, estimate priority, "
        "detect sentiment and recommend a department."
    )

    input_mode = st.radio(
        "Choose input method",
        ["Single ticket", "CSV upload"],
        horizontal=True,
        key="ticket_input_method"
    )

    keep_previous = st.checkbox(
        "Keep previous tickets (add to existing data)",
        value=False,
        key="keep_previous_tickets",
        help="Off: each new analysis or CSV upload replaces the earlier data. "
             "On: new tickets are added to the earlier ones."
    )

    # SINGLE TICKET

    if input_mode == "Single ticket":

        sample = (
            "I was charged twice for my subscription "
            "and need help getting a refund urgently."
        )

        if st.button("Load sample ticket", key="load_sample"):
            st.session_state.ticket_text = sample

        ticket_text = st.text_area(
            "CUSTOMER MESSAGE",
            key="ticket_text",
            height=160,
            placeholder="Describe the customer's issue here..."
        )

        if st.button(
            "Analyze and route ticket",
            type="primary",
            use_container_width=True,
            key="analyze_single"
        ):

            if len(ticket_text.strip()) < 5:
                st.warning(
                    "Enter a little more detail before analyzing the ticket."
                )
            else:
                try:
                    result = enrich_ticket(ticket_text)
                    add_tickets([result], append=keep_previous)
                    st.session_state.last_result = result

                    st.success("Ticket successfully analyzed.")

                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

        result = st.session_state.last_result

        if result:

            st.divider()
            section_label("ANALYSIS / PREDICTION")
            st.subheader("Prediction results")

            a, b, c, d = st.columns(4)

            with a:
                result_card("CATEGORY", result["category"])
            with b:
                result_card(
                    "PRIORITY", result["priority"],
                    PRIORITY_TONE.get(str(result["priority"]).lower(), "neutral")
                )
            with c:
                result_card("DEPARTMENT", result["department"])
            with d:
                result_card(
                    "SENTIMENT", result["sentiment"],
                    SENTIMENT_TONE.get(str(result["sentiment"]).lower(), "neutral")
                )

            st.write("")

            st.progress(
                min(max(float(result["confidence"]), 0), 1),
                text=f"Category confidence: {result['confidence']:.1%}"
            )

            render_html(f"""
                <div class="panel">
                    <b>PRIORITY RATIONALE</b>
                    <div class="small-muted">
                        {escape(str(result['priority_reason']))}
                    </div>
                    <br>
                    <b>TICKET ID</b>
                    <div class="small-muted">
                        {escape(str(result['ticket_id']))}
                    </div>
                </div>
                """)

            st.warning(
                "These predictions are decision-support suggestions. "
                "A support agent should verify the category, urgency "
                "and routing before acting."
            )

    # CSV UPLOAD

    else:

        render_html("""
        <div class="panel">
            <b>BULK TICKET PROCESSING</b>
            <div class="small-muted">
                Upload a CSV file containing a column named
                <b>text</b>. Each row will be analyzed independently.
            </div>
        </div>
        """)

        uploaded = st.file_uploader(
            "Upload ticket CSV",
            type=["csv"],
            key="ticket_csv"
        )

        if uploaded:

            try:
                incoming = pd.read_csv(uploaded)

                if "text" not in incoming.columns:
                    st.error("The CSV must contain a column named 'text'.")
                else:
                    st.subheader("Dataset preview")

                    st.dataframe(
                        incoming.head(),
                        use_container_width=True,
                        hide_index=True
                    )

                    if st.button(
                        "Process uploaded tickets",
                        type="primary",
                        key="process_csv"
                    ):

                        valid_rows = incoming.dropna(subset=["text"])

                        rows = [
                            enrich_ticket(str(row["text"]))
                            for _, row in valid_rows.iterrows()
                            if len(str(row["text"]).strip()) >= 5
                        ]

                        if rows:
                            add_tickets(rows, append=keep_previous)

                            if not keep_previous:
                                st.session_state.last_result = None

                            st.success(
                                f"Successfully processed {len(rows)} tickets."
                            )

                            st.dataframe(
                                pd.DataFrame(rows),
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            st.warning("No usable ticket text was found.")

            except Exception as exc:
                st.error(f"Could not read this CSV: {exc}")


# ==================================================
# 3. TICKET MANAGEMENT
# ==================================================

elif page == "Ticket Management":

    section_label("WORKSPACE / TICKET OPERATIONS")
    st.subheader("Ticket management")
    st.caption(
        "Search, filter, review and export analyzed support tickets."
    )

    if tickets.empty:

        st.info("Tickets analyzed in this session will appear here.")

    else:

        f1, f2, f3 = st.columns(3)

        categories = ["All"] + sorted(
            tickets["category"].dropna().unique().tolist()
        )

        priorities = ["All", "High", "Medium", "Low"]
        sentiments = ["All", "Positive", "Neutral", "Negative"]

        with f1:
            cat_filter = st.selectbox(
                "Category",
                categories,
                key="filter_category"
            )

        with f2:
            pri_filter = st.selectbox(
                "Priority",
                priorities,
                key="filter_priority"
            )

        with f3:
            sen_filter = st.selectbox(
                "Sentiment",
                sentiments,
                key="filter_sentiment"
            )

        filtered = tickets.copy()

        if cat_filter != "All":
            filtered = filtered[filtered["category"] == cat_filter]

        if pri_filter != "All":
            filtered = filtered[filtered["priority"] == pri_filter]

        if sen_filter != "All":
            filtered = filtered[filtered["sentiment"] == sen_filter]

        st.divider()

        st.markdown(
            f"**Showing {len(filtered)} of {len(tickets)} tickets**"
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download filtered tickets CSV",
            csv_data,
            "support_ticket_report.csv",
            "text/csv",
            key="download_tickets"
        )

        st.divider()

        if st.button("Clear session tickets", key="clear_tickets"):

            st.session_state.tickets = pd.DataFrame(
                columns=TICKET_COLUMNS
            )

            st.session_state.last_result = None
            st.rerun()


# ==================================================
# 4. ANALYTICS
# ==================================================

elif page == "Analytics":

    section_label("WORKSPACE / BUSINESS INTELLIGENCE")
    st.subheader("Ticket analytics")
    st.caption(
        "Visualize ticket distribution, urgency, sentiment "
        "and departmental workload."
    )

    if tickets.empty:

        st.info("Analyze tickets first to populate the analytics dashboard.")

    else:

        a, b, c = st.columns(3)

        with a:
            st.plotly_chart(
                style_fig(category_chart(tickets)),
                use_container_width=True
            )

        with b:
            st.plotly_chart(
                style_fig(priority_chart(tickets)),
                use_container_width=True
            )

        with c:
            st.plotly_chart(
                style_fig(sentiment_chart(tickets)),
                use_container_width=True
            )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Department workload")

            dept = (
                tickets["department"]
                .value_counts()
                .rename_axis("Department")
                .reset_index(name="Tickets")
            )

            fig_dept = px.bar(
                dept,
                x="Department",
                y="Tickets",
                color="Tickets",
                color_continuous_scale=["#1E3A8A", "#38BDF8"],
                template="plotly_white"
            )

            fig_dept.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#14243A",
                showlegend=False,
                margin=dict(l=15, r=15, t=20, b=15)
            )

            st.plotly_chart(
                style_fig(fig_dept),
                use_container_width=True
            )

        with right:

            st.subheader("Confidence distribution")

            fig_conf = px.histogram(
                tickets,
                x="confidence",
                nbins=10,
                color_discrete_sequence=["#4F8CFF"],
                template="plotly_white"
            )

            fig_conf.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#14243A",
                margin=dict(l=15, r=15, t=40, b=15)
            )

            st.plotly_chart(
                style_fig(fig_conf),
                use_container_width=True
            )


# ==================================================
# 5. MODEL EVALUATION
# ==================================================

elif page == "Model Evaluation":

    section_label("WORKSPACE / MODEL PERFORMANCE")
    st.subheader("Model evaluation")
    st.caption(
        "Evaluate the baseline text classification model "
        "using a stratified holdout split."
    )

    render_html("""
    <div class="panel">
        <b>MODEL ARCHITECTURE</b>
        <div class="small-muted">
            Text preprocessing → TF-IDF vectorization
            → Logistic Regression → Predicted category
        </div>
    </div>
    """)

    st.write("")

    if st.button(
        "Run model evaluation",
        type="primary",
        key="run_evaluation"
    ):

        try:
            with st.spinner(
                "Training and evaluating the baseline model..."
            ):
                metrics = evaluate_model()

            st.session_state.evaluation = metrics

        except Exception as exc:
            st.error(f"Model evaluation failed: {exc}")

    metrics = st.session_state.evaluation

    if metrics:

        st.divider()

        left, right = st.columns(2)

        with left:
            st.metric(
                "Holdout accuracy",
                f"{metrics['accuracy']:.1%}"
            )

        with right:
            st.metric(
                "Test samples",
                metrics["test_size"]
            )

        st.subheader("Classification report")

        report = pd.DataFrame(metrics["report"]).T

        st.dataframe(
            report.round(3),
            use_container_width=True
        )

        st.caption(
            "The included demonstration dataset is small. "
            "These results demonstrate the evaluation workflow "
            "and should not be treated as production benchmarks."
        )

    else:

        st.info(
            "Select Run model evaluation to calculate "
            "the model's holdout metrics."
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

render_html("""
<div style="
    display:flex;
    justify-content:space-between;
    flex-wrap:wrap;
    gap:10px;
    color:#A5B3C7;
    font-size:.76rem;
    padding:5px 0;
">
    <span>
        <b style="color:#4F8CFF;">SupportIQ</b>
        · Ticket Intelligence Platform
    </span>
    <span>Classical NLP · TF-IDF · Logistic Regression</span>
</div>
""")