import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import streamlit as st

# ==========================================================
# BREAST CANCER CLASSIFICATION
# Artificial Neural Network + Taguchi L9 Optimization
# Advanced Machine Learning - Sujet n°1
# ==========================================================

st.set_page_config(
    page_title="Breast Cancer AI | Research Dashboard",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================
# 1. GENERAL CONFIGURATION & STYLING
# =========================

st.markdown("""
<style>
/* ── Global canvas & typography ────────────────────────────── */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 20% 0%, #111F38 0%, #0B1120 45%);
}
[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"] {
    display: none !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #090F1D 100%) !important;
    border-right: 1px solid #1E2D45 !important;
}
[data-testid="stSidebar"] > div {
    padding-top: 0.4rem;
}
.block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 2.25rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1460px;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
    letter-spacing: -0.015em;
}
p, li, .stMarkdown {
    color: #CBD5E1;
}

/* ── Custom scrollbar ──────────────────────────────────────── */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #0B1120; }
::-webkit-scrollbar-thumb { background: #26344D; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #33486B; }

/* ── Sidebar brand block ───────────────────────────────────── */
.dashboard-brand {
    display: flex;
    gap: 0.75rem;
    align-items: center;
    padding: 0.7rem 0.4rem 0.95rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid #1E2D45;
}
.brand-mark {
    width: 40px;
    height: 40px;
    display: grid;
    place-items: center;
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.24), rgba(56, 189, 248, 0.16));
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.38);
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.15);
    font-size: 1.25rem;
    flex-shrink: 0;
}
.brand-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.2;
}
.brand-subtitle {
    color: #94A3B8;
    font-size: 0.71rem;
    margin-top: 0.14rem;
    white-space: nowrap;
}
.sidebar-section-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0.4rem 0 0.45rem 0.25rem;
}

/* ── Sidebar button navigation ─────────────────────────────── */
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    gap: 0.55rem !important;
    padding: 0.55rem 0.85rem !important;
    border-radius: 10px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    transition: all 0.16s ease !important;
    margin-bottom: 0.1rem !important;
}
[data-testid="stSidebar"] .stButton > button[kind="tertiary"] {
    background: transparent !important;
    color: #94A3B8 !important;
    border: 1px solid transparent !important;
}
[data-testid="stSidebar"] .stButton > button[kind="tertiary"]:hover {
    background: rgba(23, 32, 51, 0.85) !important;
    border-color: #23324C !important;
    color: #F8FAFC !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.20) 0%, rgba(23, 32, 51, 0.96) 100%) !important;
    border: 1px solid rgba(16, 185, 129, 0.42) !important;
    border-left: 3px solid #10B981 !important;
    color: #ECFDF5 !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.10);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    border-color: rgba(16, 185, 129, 0.65) !important;
}

.sidebar-meta-card {
    background: rgba(19, 28, 46, 0.85);
    border: 1px solid #1E2D45;
    border-radius: 12px;
    padding: 0.65rem 0.8rem;
    font-size: 0.74rem;
    color: #94A3B8;
}
.sidebar-meta-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.24rem 0;
    border-bottom: 1px dashed rgba(38, 52, 77, 0.55);
}
.sidebar-meta-row:last-child {
    border-bottom: none;
}
.sidebar-meta-row strong {
    color: #E2E8F0;
    font-weight: 600;
}
.team-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.35rem;
}
.team-pill {
    background: #151F33;
    border: 1px solid #23324C;
    color: #CBD5E1;
    border-radius: 8px;
    padding: 0.3rem 0.45rem;
    font-size: 0.72rem;
    font-weight: 500;
    text-align: center;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ── App header ────────────────────────────────────────────── */
.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 1.05rem 1.35rem;
    background: linear-gradient(135deg, rgba(22, 33, 54, 0.94) 0%, rgba(14, 21, 38, 0.94) 100%);
    border: 1px solid #24344F;
    border-radius: 16px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25);
    margin-bottom: 1.25rem;
}
.app-header-brand {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.app-header-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(56, 189, 248, 0.16));
    border: 1px solid rgba(56, 189, 248, 0.30);
    font-size: 1.35rem;
    flex-shrink: 0;
}
.app-header-left h1 {
    font-size: 1.48rem !important;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.18rem !important;
}
.app-header-left p {
    color: #94A3B8;
    font-size: 0.82rem;
    margin: 0;
}
.header-badges {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.meta-chip {
    display: inline-flex;
    align-items: center;
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.26);
    color: #BAE6FD;
    border-radius: 999px;
    padding: 0.3rem 0.78rem;
    font-size: 0.72rem;
    font-weight: 600;
}
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.34);
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
    font-size: 0.72rem;
    font-weight: 600;
    color: #A7F3D0;
}
.status-dot {
    width: 7px;
    height: 7px;
    background: #10B981;
    border-radius: 50%;
    box-shadow: 0 0 8px #10B981;
    animation: pulse 2s infinite;
}
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }

/* ── Workflow pipeline ─────────────────────────────────────── */
.workflow {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
    padding: 0.35rem 0 1.15rem;
}
.workflow-step {
    background: #172033;
    border: 1px solid #26344D;
    border-radius: 10px;
    padding: 0.5rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: #E2E8F0;
    white-space: nowrap;
    transition: border-color 0.18s ease, transform 0.18s ease;
}
.workflow-step:hover {
    border-color: #10B981;
    color: #A7F3D0;
    transform: translateY(-1px);
}
.workflow-arrow {
    color: #10B981;
    font-weight: 700;
    font-size: 0.9rem;
}

/* ── Info banner ───────────────────────────────────────────── */
.info-box {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.10) 0%, rgba(23, 32, 51, 0.7) 100%);
    padding: 1rem 1.25rem;
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-left: 4px solid #38BDF8;
    border-radius: 12px;
    margin-bottom: 1.25rem;
    color: #E0F2FE;
    font-size: 0.9rem;
    line-height: 1.6;
}

/* ── Stat cards ────────────────────────────────────────────── */
.stat-card {
    background: linear-gradient(180deg, #182338 0%, #131C2E 100%);
    border: 1px solid #23324C;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    position: relative;
    overflow: hidden;
    height: 100%;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.20);
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.stat-card:hover {
    transform: translateY(-2px);
    border-color: #354B70;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: var(--accent, #10B981);
}
.stat-label {
    font-size: 0.7rem;
    color: #94A3B8;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.4rem;
}
.stat-value {
    font-size: 2rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}
.stat-delta {
    font-size: 0.74rem;
    margin-top: 0.45rem;
    color: #34D399;
    font-weight: 500;
}
.stat-icon {
    position: absolute;
    top: 0.95rem;
    right: 1rem;
    font-size: 1.45rem;
    opacity: 0.42;
}

/* ── Key-Value & Step cards ────────────────────────────────── */
.kv-card {
    background: linear-gradient(180deg, #182338 0%, #131C2E 100%);
    border: 1px solid #23324C;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
    margin-bottom: 0.75rem;
}
.kv-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent, #10B981), rgba(56, 189, 248, 0.35));
}
.kv-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
    padding-bottom: 0.55rem;
    border-bottom: 1px solid #23324C;
}
.kv-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #F8FAFC;
}
.kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.42rem 0;
    border-bottom: 1px dashed rgba(38, 52, 77, 0.65);
    font-size: 0.84rem;
}
.kv-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}
.kv-key {
    color: #94A3B8;
    font-weight: 500;
}
.kv-val {
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 0.82rem;
    background: rgba(11, 17, 32, 0.55);
    border: 1px solid #26344D;
    border-radius: 6px;
    padding: 0.14rem 0.5rem;
}

.step-card {
    background: #172033;
    border: 1px solid #23324C;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.75rem;
    display: flex;
    gap: 0.85rem;
    align-items: flex-start;
    transition: border-color 0.18s ease;
}
.step-card:hover {
    border-color: #38BDF8;
}
.step-num {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #34D399;
    font-weight: 700;
    font-size: 0.8rem;
    display: grid;
    place-items: center;
    flex-shrink: 0;
}
.step-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.2rem;
}
.step-desc {
    font-size: 0.82rem;
    color: #94A3B8;
    line-height: 1.5;
}

/* ── Section header accent ─────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 1.35rem 0 0.75rem;
}
.section-header-bar {
    width: 4px;
    height: 22px;
    background: #10B981;
    border-radius: 3px;
}
.section-header-text {
    font-size: 1.04rem;
    font-weight: 700;
    color: #F8FAFC;
}
.section-subtitle {
    font-size: 0.78rem;
    color: #64748B;
    margin-left: auto;
}

/* ── Badges ────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.badge-green  { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }
.badge-blue   { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.3); }
.badge-red    { background: rgba(251, 113, 133, 0.16); color: #FDA4AF; border: 1px solid rgba(251, 113, 133, 0.3); }
.badge-yellow { background: rgba(251, 191, 36, 0.16); color: #FDE68A; border: 1px solid rgba(251, 191, 36, 0.3); }

/* ── Native st.metric refinement ───────────────────────────── */
[data-testid="stMetric"] {
    background: linear-gradient(180deg, #182338 0%, #131C2E 100%) !important;
    border: 1px solid #23324C !important;
    border-radius: 14px !important;
    padding: 1rem 1.15rem 0.95rem !important;
    position: relative;
    overflow: hidden;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
}
[data-testid="stMetric"]::after {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #10B981, #38BDF8);
}
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em !important;
}
[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-size: 1.78rem !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] {
    font-size: 0.75rem !important;
    font-weight: 600 !important;
}

/* ── Dataframes & Plotly chart containers ──────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #23324C;
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stPlotlyChart"] {
    background: linear-gradient(180deg, #182338 0%, #131C2E 100%);
    border: 1px solid #23324C;
    border-radius: 14px;
    padding: 0 !important;
    overflow: hidden !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
}
[data-testid="stPlotlyChart"] > div {
    overflow: hidden !important;
}

/* ── Divider & alerts ──────────────────────────────────────── */
hr {
    border-color: #1E2D45 !important;
    margin: 1.5rem 0 !important;
}
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-width: 1px !important;
}
[data-testid="stAlert"][data-baseweb="notification"] {
    background: rgba(23, 32, 51, 0.85) !important;
}
div[data-testid="stAlert"] > div {
    border-radius: 12px !important;
}
/* Harmonize warning / info / success tints with dark navy theme */
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: rgba(245, 158, 11, 0.08) !important;
    border: 1px solid rgba(245, 158, 11, 0.28) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background: rgba(56, 189, 248, 0.08) !important;
    border: 1px solid rgba(56, 189, 248, 0.26) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background: rgba(16, 185, 129, 0.09) !important;
    border: 1px solid rgba(16, 185, 129, 0.28) !important;
}
</style>
""", unsafe_allow_html=True)


# =========================
# 2. DATASET INFORMATION (Verified vs Notebook)
# =========================

DATASET_SIZE = 569
FEATURES = 30

BENIGN = 357
MALIGNANT = 212

MISSING_VALUES = 0
DUPLICATES = 0

TRAIN_SIZE = 455
TEST_SIZE = 114

TRAIN_BENIGN = 285
TRAIN_MALIGNANT = 170

TEST_BENIGN = 72
TEST_MALIGNANT = 42


# =========================
# 3. BASELINE ANN RESULTS (Notebook Sections 4 & 5)
# =========================

baseline_metrics = {
    "Accuracy": 0.9737,
    "Precision": 0.9756,
    "Recall": 0.9524,
    "F1-score": 0.9639,
    "ROC-AUC": 0.9987,
}

baseline_confusion_matrix = np.array([
    [71, 1],
    [2, 40],
])

baseline_parameters = {
    "Hidden layers": "1",
    "Neurons": "16",
    "Activation": "ReLU",
    "Solver": "Adam",
    "Learning rate": "0.001",
    "Alpha (L2)": "0.0001",
    "Batch size": "32",
    "Maximum iterations": "500",
    "Early stopping": "True",
    "Validation fraction": "0.15",
    "Patience (n_iter_no_change)": "20",
    "Random state": "42",
    "Epochs trained": "47",
    "Training accuracy": "97.80%",
    "Validation accuracy": "98.55%",
    "Final loss": "0.0680",
    "Training time": "0.208 seconds",
}


# =========================
# 4. TAGUCHI L9 RESULTS (Notebook Section 6)
# =========================

taguchi_results = pd.DataFrame({
    "Run": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "Neurons": [10, 10, 10, 15, 15, 15, 20, 20, 20],
    "Learning Rate": [0.001, 0.01, 0.1, 0.001, 0.01, 0.1, 0.001, 0.01, 0.1],
    "Alpha": [0.0001, 0.001, 0.01, 0.001, 0.01, 0.0001, 0.01, 0.0001, 0.001],
    "Activation": [
        "relu", "tanh", "logistic",
        "logistic", "relu", "tanh",
        "tanh", "logistic", "relu",
    ],
    "Mean CV Accuracy": [
        0.9385, 0.9626, 0.9736,
        0.9363, 0.9582, 0.9692,
        0.9604, 0.9604, 0.9648,
    ],
    "CV Standard Deviation": [
        0.0300, 0.0215, 0.0054,
        0.0189, 0.0128, 0.0082,
        0.0132, 0.0149, 0.0082,
    ],
    "S/N Ratio": [
        -0.5652, -0.3375, -0.2326,
        -0.5773, -0.3728, -0.2724,
        -0.3531, -0.3538, -0.3119,
    ],
}).set_index("Run")

MEAN_SN_RATIO = float(taguchi_results["S/N Ratio"].mean())  # -0.3752 dB


# =========================
# 5. TAGUCHI S/N ANALYSIS (Notebook Section 6.3)
# =========================

sn_analysis = pd.DataFrame({
    "Neurons": [-0.3784, -0.4075, -0.3396],
    "Learning Rate": [-0.4985, -0.3547, -0.2723],
    "Alpha": [-0.3971, -0.4089, -0.3195],
    "Activation": [-0.4166, -0.3210, -0.3879],
}, index=["Level 1", "Level 2", "Level 3"])

sn_analysis.loc["Delta"] = [0.0679, 0.2263, 0.0894, 0.0956]
sn_analysis.loc["Rank"] = [4, 1, 3, 2]

factor_level_labels = {
    "Neurons": ["10", "15", "20"],
    "Learning Rate": ["0.001", "0.01", "0.1"],
    "Alpha": ["0.0001", "0.001", "0.01"],
    "Activation": ["relu", "tanh", "logistic"],
}

best_parameters = {
    "Neurons": 20,
    "Learning Rate": 0.1,
    "Alpha": 0.01,
    "Activation": "tanh",
}

best_observed_run = {
    "Run": 3,
    "Neurons": 10,
    "Learning Rate": 0.1,
    "Alpha": 0.01,
    "Activation": "logistic",
    "Mean CV Accuracy": "97.36%",
    "CV Standard Deviation": "0.54%",
}

cv_comparison = pd.DataFrame({
    "Mean CV Accuracy": [0.9604, 0.9670],
    "Standard Deviation": [0.0112, 0.0098],
}, index=["Baseline ANN", "Taguchi ANN"])


# =========================
# 6. FINAL TAGUCHI ANN (Notebook Sections 7 & 8)
# =========================

final_metrics = {
    "Accuracy": 0.9825,
    "Precision": 1.0000,
    "Recall": 0.9524,
    "F1-score": 0.9756,
    "ROC-AUC": 0.9864,
}

final_confusion_matrix = np.array([
    [72, 0],
    [2, 40],
])

final_parameters = {
    "Hidden layers": "1",
    "Neurons": "20",
    "Activation": "tanh",
    "Solver": "Adam",
    "Learning rate": "0.1",
    "Alpha (L2)": "0.01",
    "Batch size": "32",
    "Maximum iterations": "500",
    "Early stopping": "True",
    "Validation fraction": "0.15",
    "Patience (n_iter_no_change)": "20",
    "Random state": "42",
    "Epochs trained": "25",
    "Training accuracy": "98.90%",
    "Validation accuracy": "100.00%",
    "Final loss": "0.0592",
    "Training time": "0.144 seconds",
}


# =========================
# 7. COMPARISON DATA
# =========================

comparison = pd.DataFrame({
    "Baseline ANN": baseline_metrics,
    "Taguchi ANN": final_metrics,
})

comparison_with_delta = pd.DataFrame({
    "Baseline ANN": [f"{v:.2%}" for v in baseline_metrics.values()],
    "Taguchi ANN": [f"{v:.2%}" for v in final_metrics.values()],
    "Delta (vs Baseline)": [
        f"{(final_metrics[k] - baseline_metrics[k]) * 100:+.2f} pp"
        for k in baseline_metrics
    ],
}, index=list(baseline_metrics.keys()))


# =========================
# 8. REPRODUCED NOTEBOOK CURVES & FEATURE DISTRIBUTIONS
# =========================

@st.cache_data(show_spinner=False)
def get_reproduced_notebook_artifacts():
    """Reproduce exact notebook curves and EDA distributions from scikit-learn's WDBC dataset."""
    dataset = load_breast_cancer()
    X = dataset.data
    y = 1 - dataset.target  # 0 = Benign, 1 = Malignant (matching notebook encoding)

    eda_df = pd.DataFrame({
        "radius_mean": X[:, 0],
        "texture_mean": X[:, 1],
        "Diagnosis": np.where(y == 1, "Malignant (1)", "Benign (0)"),
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    base_model = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=42,
    )
    base_model.fit(X_train_scaled, y_train)
    base_proba = base_model.predict_proba(X_test_scaled)[:, 1]
    base_fpr, base_tpr, _ = roc_curve(y_test, base_proba)

    taguchi_model = MLPClassifier(
        hidden_layer_sizes=(20,),
        activation="tanh",
        solver="adam",
        alpha=0.01,
        batch_size=32,
        learning_rate_init=0.1,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=42,
    )
    taguchi_model.fit(X_train_scaled, y_train)
    taguchi_proba = taguchi_model.predict_proba(X_test_scaled)[:, 1]
    taguchi_fpr, taguchi_tpr, _ = roc_curve(y_test, taguchi_proba)

    return {
        "eda_df": eda_df,
        "base_loss": list(base_model.loss_curve_),
        "base_val": list(base_model.validation_scores_),
        "base_fpr": base_fpr.tolist(),
        "base_tpr": base_tpr.tolist(),
        "taguchi_loss": list(taguchi_model.loss_curve_),
        "taguchi_val": list(taguchi_model.validation_scores_),
        "taguchi_fpr": taguchi_fpr.tolist(),
        "taguchi_tpr": taguchi_tpr.tolist(),
    }


# =========================
# 9. HELPER FUNCTIONS
# =========================

def section_header(title, color="#10B981", subtitle=None):
    sub_html = f'<span class="section-subtitle">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header">
          <div class="section-header-bar" style="background:{color};"></div>
          <div class="section-header-text">{title}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(column, label, value, delta, icon, accent="#10B981"):
    column.markdown(
        f"""
        <div class="stat-card" style="--accent:{accent};">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-delta">{delta}</div>
            <div class="stat-icon">{icon}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kv_card(title, data, badge_text=None, badge_class="badge-green", accent="#10B981"):
    badge_html = f'<span class="badge {badge_class}">{badge_text}</span>' if badge_text else ""
    rows_html = "".join(
        f'<div class="kv-row"><span class="kv-key">{k}</span><span class="kv-val">{v}</span></div>'
        for k, v in data.items()
    )
    st.markdown(
        f"""
        <div class="kv-card" style="--accent:{accent};">
            <div class="kv-card-header">
                <span class="kv-card-title">{title}</span>
                {badge_html}
            </div>
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_metrics(metrics, reference_metrics=None):
    columns = st.columns(len(metrics))
    for column, (name, value) in zip(columns, metrics.items()):
        delta = None
        delta_color = "normal"
        delta_arrow = "auto"
        if reference_metrics and name in reference_metrics:
            diff_pp = (value - reference_metrics[name]) * 100
            if abs(diff_pp) < 1e-6:
                delta = "0.00 pp (Unchanged)"
                delta_color = "off"
                delta_arrow = "off"
            else:
                delta = f"{diff_pp:+.2f} pp vs Baseline"
        column.metric(
            name,
            f"{value * 100:.2f}%",
            delta=delta,
            delta_color=delta_color,
            delta_arrow=delta_arrow,
            border=False,
        )


def plot_confusion_matrix(matrix, title):
    labels = ["Benign (0)", "Malignant (1)"]
    total = int(matrix.sum())

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=labels,
            y=labels,
            xgap=5,
            ygap=5,
            colorscale=[[0.0, "#0D1729"], [0.45, "#0F4C4C"], [1.0, "#10B981"]],
            showscale=True,
            colorbar=dict(
                thickness=12,
                len=0.82,
                y=0.5,
                tickfont=dict(color="#94A3B8", size=11),
                outlinewidth=0,
            ),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )

    annotations = []
    for i in range(2):
        for j in range(2):
            val = int(matrix[i, j])
            pct = val / total * 100
            short_tag = ["TN", "FP"][j] if i == 0 else ["FN", "TP"][j]
            text_color = "#FFFFFF" if val >= matrix.max() * 0.35 else "#E2E8F0"
            if short_tag == "FN" and val > 0:
                tag_color = "#FDA4AF"
            elif short_tag == "FP" and val > 0:
                tag_color = "#FDE68A"
            else:
                tag_color = "#A7F3D0"

            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=(
                        f"<b style='font-size:22px; color:{text_color};'>{val}</b>"
                        f"<br><span style='font-size:11px; color:{tag_color};'>"
                        f"{short_tag} · {pct:.1f}%</span>"
                    ),
                    showarrow=False,
                    xref="x",
                    yref="y",
                )
            )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=15), x=0.03, y=0.95),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=390,
        margin=dict(l=34, r=24, t=60, b=46),
        annotations=annotations,
        xaxis=dict(title="Predicted Label", tickfont=dict(color="#CBD5E1"), side="bottom", showgrid=False),
        yaxis=dict(title="Actual Label", tickfont=dict(color="#CBD5E1"), autorange="reversed", showgrid=False),
    )
    return fig


def plot_roc_curves(curves, title):
    """Plot one or more ROC curves with exact 4-decimal AUC values."""
    fig = go.Figure()
    for label, fpr, tpr, auc_val, color, dash in curves:
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{label} (AUC = {auc_val:.4f})",
                line=dict(color=color, width=2.8, dash=dash),
                hovertemplate=f"{label}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC = 0.5000)",
            line=dict(color="#64748B", width=1.6, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=15), x=0.03, y=0.95),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=32, r=24, t=60, b=36),
        legend=dict(
            x=0.98,
            y=0.04,
            xanchor="right",
            yanchor="bottom",
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#26344D",
            borderwidth=1,
            font=dict(color="#E2E8F0", size=11),
        ),
        xaxis=dict(
            title="False Positive Rate (1 - Specificity)",
            range=[-0.02, 1.02],
            gridcolor="rgba(38, 52, 77, 0.45)",
            tickfont=dict(color="#94A3B8"),
        ),
        yaxis=dict(
            title="True Positive Rate (Recall)",
            range=[-0.02, 1.03],
            gridcolor="rgba(38, 52, 77, 0.45)",
            tickfont=dict(color="#94A3B8"),
        ),
    )
    return fig


def plot_training_curves(curves, title):
    """Plot Training Loss and Internal Validation Accuracy across epochs."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Training Loss Curve", "Validation Accuracy Curve"),
        horizontal_spacing=0.1,
    )
    for label, loss_vals, val_vals, color in curves:
        epochs = list(range(1, len(loss_vals) + 1))
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=loss_vals,
                mode="lines",
                name=f"{label} Loss",
                line=dict(color=color, width=2.5),
                hovertemplate=f"{label}<br>Epoch %{{x}}<br>Loss: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100 for v in val_vals],
                mode="lines",
                name=f"{label} Val Acc",
                line=dict(color=color, width=2.5, dash="dot" if len(curves) > 1 and "Taguchi" in label else "solid"),
                hovertemplate=f"{label}<br>Epoch %{{x}}<br>Val Acc: %{{y:.2f}}%<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    for ann in fig.layout.annotations:
        ann.font.color = "#E2E8F0"
        ann.font.size = 13

    fig.update_xaxes(title_text="Epoch", gridcolor="rgba(38, 52, 77, 0.45)", tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(title_text="Loss", gridcolor="rgba(38, 52, 77, 0.45)", tickfont=dict(color="#94A3B8"), row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", gridcolor="rgba(38, 52, 77, 0.45)", tickfont=dict(color="#94A3B8"), row=1, col=2)

    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=15), x=0.02, y=0.96),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 26, 46, 0.45)",
        height=380,
        margin=dict(l=30, r=24, t=82, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color="#CBD5E1", size=11),
        ),
    )
    return fig


def plot_main_effects(sn_df, mean_sn):
    factors = list(sn_df.columns)
    colors = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA"]
    levels = ["Level 1", "Level 2", "Level 3"]

    subplot_titles = [
        f"{f} (Rank #{int(sn_df.loc['Rank', f])} · Δ {sn_df.loc['Delta', f]:.4f})"
        for f in factors
    ]

    fig = make_subplots(
        rows=1,
        cols=4,
        shared_yaxes=True,
        horizontal_spacing=0.05,
        subplot_titles=subplot_titles,
    )

    for col_idx, (factor, color) in enumerate(zip(factors, colors), start=1):
        y_vals = sn_df.loc[levels, factor].tolist()
        x_labels = factor_level_labels[factor]
        best_idx = int(np.argmax(y_vals))

        fig.add_hline(
            y=mean_sn,
            line_dash="dash",
            line_color="rgba(148, 163, 184, 0.45)",
            line_width=1.2,
            row=1,
            col=col_idx,
        )

        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=y_vals,
                mode="lines+markers",
                name=factor,
                line=dict(color=color, width=3),
                marker=dict(size=9, color=color, line=dict(color="#0B1120", width=2)),
                hovertemplate=f"{factor}: %{{x}}<br>Mean S/N: %{{y:.4f}} dB<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

        fig.add_trace(
            go.Scatter(
                x=[x_labels[best_idx]],
                y=[y_vals[best_idx]],
                mode="markers+text",
                marker=dict(
                    size=14,
                    symbol="diamond",
                    color="#F8FAFC",
                    line=dict(color=color, width=2.5),
                ),
                text=[f"{y_vals[best_idx]:.3f}"],
                textposition="top center",
                textfont=dict(color=color, size=11),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

        fig.update_xaxes(
            tickfont=dict(color="#CBD5E1", size=11),
            showgrid=False,
            linecolor="#26344D",
            row=1,
            col=col_idx,
        )

    fig.update_yaxes(
        gridcolor="rgba(38, 52, 77, 0.45)",
        tickfont=dict(color="#94A3B8", size=11),
        range=[-0.54, -0.22],
    )
    fig.update_yaxes(title_text="Mean S/N (dB)", title_font=dict(color="#94A3B8"), row=1, col=1)

    for ann in fig.layout.annotations:
        ann.font.color = "#E2E8F0"
        ann.font.size = 12

    fig.update_layout(
        title=dict(
            text=f"Taguchi Main Effects Plot (Shared Y-Axis · Overall Mean S/N = {mean_sn:.4f} dB)",
            font=dict(color="#F8FAFC", size=15),
            x=0.02,
            y=0.96,
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 26, 46, 0.55)",
        height=400,
        margin=dict(l=28, r=24, t=78, b=36),
    )
    return fig


def plot_taguchi_runs(results_df):
    runs = [f"Run {r}" for r in results_df.index]
    means = results_df["Mean CV Accuracy"] * 100
    stds = results_df["CV Standard Deviation"] * 100
    bar_colors = [
        "#F59E0B" if r == 3 else "#38BDF8"
        for r in results_df.index
    ]

    fig = go.Figure(
        data=go.Bar(
            x=runs,
            y=means,
            error_y=dict(type="data", array=stds, color="#94A3B8", thickness=1.5, width=4),
            marker=dict(color=bar_colors, line=dict(color="#0B1120", width=1.5)),
            text=[f"{m:.2f}%" for m in means],
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
            customdata=np.stack([results_df["Activation"], results_df["S/N Ratio"], stds], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Mean CV Accuracy: %{y:.2f}% ± %{customdata[2]:.2f}%<br>"
                "Activation: %{customdata[0]}<br>"
                "S/N Ratio: %{customdata[1]:.4f} dB<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text="5-Fold Stratified CV Accuracy Across L9 Experiments (Run 3 Highlighted)",
            font=dict(color="#F8FAFC", size=14),
            x=0.02,
            y=0.95,
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=28, r=24, t=58, b=34),
        yaxis=dict(
            title="Mean CV Accuracy (%)",
            range=[89, 100.5],
            gridcolor="rgba(38, 52, 77, 0.45)",
            tickfont=dict(color="#94A3B8"),
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#CBD5E1")),
    )
    return fig


def plot_model_comparison(comparison_df, zoomed=True):
    metrics_list = list(comparison_df.index)
    baseline_vals = (comparison_df["Baseline ANN"] * 100).tolist()
    taguchi_vals = (comparison_df["Taguchi ANN"] * 100).tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline ANN",
            x=metrics_list,
            y=baseline_vals,
            marker=dict(color="#38BDF8", line=dict(color="#0B1120", width=1)),
            text=[f"{v:.2f}%" for v in baseline_vals],
            textposition="outside",
            textfont=dict(color="#BAE6FD", size=11),
            hovertemplate="Baseline ANN<br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Taguchi ANN",
            x=metrics_list,
            y=taguchi_vals,
            marker=dict(color="#10B981", line=dict(color="#0B1120", width=1)),
            text=[f"{v:.2f}%" for v in taguchi_vals],
            textposition="outside",
            textfont=dict(color="#A7F3D0", size=11),
            hovertemplate="Taguchi ANN<br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )

    y_range = [92, 101.8] if zoomed else [0, 108]
    scale_note = "Zoomed 92%–100%" if zoomed else "Full 0%–100%"

    fig.update_layout(
        title=dict(
            text=f"Test Set Performance: Baseline ANN vs Taguchi ANN ({scale_note})",
            font=dict(color="#F8FAFC", size=15),
            x=0.02,
            y=0.96,
        ),
        barmode="group",
        bargap=0.28,
        bargroupgap=0.1,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=28, r=24, t=64, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(color="#CBD5E1", size=12),
        ),
        yaxis=dict(
            title="Score (%)",
            range=y_range,
            gridcolor="rgba(38, 52, 77, 0.45)",
            tickfont=dict(color="#94A3B8"),
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#CBD5E1", size=12)),
    )
    return fig


def display_parameters(parameters):
    dataframe = pd.DataFrame(
        list(parameters.items()),
        columns=["Parameter", "Value"],
    )
    st.dataframe(dataframe, hide_index=True, width="stretch")


# =========================
# 9. SIDEBAR NAVIGATION
# =========================

st.sidebar.markdown("""
<div class="dashboard-brand">
  <div class="brand-mark">🔬</div>
  <div>
    <div class="brand-title">Breast Cancer AI</div>
    <div class="brand-subtitle">ANN + Taguchi L9 · ML Lab</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)

navigation = [
    ("Overview", ":material/space_dashboard:", "Overview"),
    ("Dataset exploration", ":material/dataset:", "Dataset Exploration"),
    ("Baseline ANN", ":material/model_training:", "Baseline ANN"),
    ("Taguchi L9 optimization", ":material/tune:", "Taguchi L9 Optimization"),
    ("Model comparison", ":material/compare_arrows:", "Final Model Comparison"),
    ("Methodology", ":material/schema:", "Methodology & Conclusion"),
]
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

def _set_page(target_page):
    st.session_state.active_page = target_page

for label, icon, key in navigation:
    btn_type = "primary" if st.session_state.active_page == key else "tertiary"
    st.sidebar.button(
        label,
        key=f"nav_{key}",
        icon=icon,
        type=btn_type,
        width="stretch",
        on_click=_set_page,
        args=(key,),
    )

page = st.session_state.active_page

st.sidebar.divider()

st.sidebar.markdown('<div class="sidebar-section-label">Experiment Protocol</div>', unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="sidebar-meta-card">
  <div class="sidebar-meta-row"><span>Dataset</span><strong>WDBC (569 × 30)</strong></div>
  <div class="sidebar-meta-row"><span>Split</span><strong>80/20 Stratified</strong></div>
  <div class="sidebar-meta-row"><span>Scaler</span><strong>StandardScaler</strong></div>
  <div class="sidebar-meta-row"><span>CV</span><strong>5-Fold · Seed 42</strong></div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-section-label" style="margin-top:0.85rem;">Project Team</div>', unsafe_allow_html=True)
team_members = [
    "Adem Jazi",
    "Mariem Madeni",
    "Arij Sellami",
    "Chedli Gharieni",
    "Oussama Ajmi",
    "Ramez Hafsi",
]
st.sidebar.markdown(
    '<div class="team-grid">' + "".join(f'<span class="team-pill">{member}</span>' for member in team_members) + "</div>",
    unsafe_allow_html=True,
)

st.sidebar.divider()
st.sidebar.caption("WDBC Dataset · UCI ML Repository · DOI: 10.24432/C5DW2B")


# =========================
# 10. APPLICATION HEADER
# =========================

st.markdown("""
<div class="app-header">
  <div class="app-header-brand">
    <div class="app-header-icon">🔬</div>
    <div class="app-header-left">
      <h1>Breast Cancer Classification</h1>
      <p>Artificial Neural Network with Taguchi L9 Optimization &nbsp;·&nbsp; WDBC Dataset &nbsp;·&nbsp; Sujet n°1</p>
    </div>
  </div>
  <div class="header-badges">
    <span class="meta-chip">MLPClassifier · Scikit-learn</span>
    <span class="live-badge"><span class="status-dot"></span>Experiment Verified</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# PAGE 1 — OVERVIEW
# ==========================================================

if page == "Overview":

    st.markdown("""
    <div class="info-box">
    <b>Project Objective</b><br>
    Develop an Artificial Neural Network to classify breast cancer cases as
    <b>Benign (0)</b> or <b>Malignant (1)</b>, then evaluate the effect of
    hyperparameter optimization using the <b>Taguchi L9 (3⁴)</b> orthogonal array.
    </div>
    """, unsafe_allow_html=True)

    section_header("Experimental Pipeline", "#10B981", "End-to-End Reproducible Flow")

    st.markdown(
        '<div class="workflow">'
        '<span class="workflow-step">1. 📊 WDBC Dataset</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">2. 🔧 Stratified Split & Scaling</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">3. 🧠 Baseline ANN</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">4. ⚙️ Taguchi L9 (5-Fold CV)</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">5. 📈 Test Evaluation</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    render_stat_card(col1, "Dataset Samples", DATASET_SIZE, "357 Benign · 212 Malignant", "🗃️", "#10B981")
    render_stat_card(col2, "Input Features", FEATURES, "30 numerical features · 0 missing", "📐", "#38BDF8")
    render_stat_card(col3, "Taguchi Runs", 9, "L9 (3⁴) · 5-fold CV on train", "🧪", "#F59E0B")
    render_stat_card(col4, "Held-out Test Set", TEST_SIZE, "72 Benign · 42 Malignant (20%)", "🔬", "#A78BFA")

    st.divider()

    section_header("Final Taguchi ANN Performance", "#10B981", "Evaluated on 114 Held-out Test Samples")
    display_metrics(final_metrics, reference_metrics=baseline_metrics)

    st.divider()

    section_header("Baseline vs Taguchi ANN Summary", "#38BDF8", "Same Test Set & Protocol")
    st.dataframe(comparison_with_delta, width="stretch")

    section_header("Key Taguchi Findings", "#F59E0B", "Main Effects vs Single Best Run")

    col1, col2 = st.columns(2)
    with col1:
        render_kv_card(
            "Selected Taguchi Configuration",
            best_parameters,
            badge_text="Main-Effects Winner",
            badge_class="badge-green",
            accent="#10B981",
        )
    with col2:
        render_kv_card(
            "Best Individual L9 Experiment",
            best_observed_run,
            badge_text="Highest Single CV",
            badge_class="badge-blue",
            accent="#38BDF8",
        )

    st.info(
        "The best individual experiment (Run 3: 97.36% CV accuracy) differs from "
        "the configuration selected via Taguchi main-effects S/N analysis (20 neurons, "
        "LR = 0.1, alpha = 0.01, tanh -> 96.70% CV accuracy)."
    )

    st.warning(
        "Educational project only. This model is not clinically validated "
        "and must not be used as a medical diagnostic tool."
    )


# ==========================================================
# PAGE 2 — DATASET EXPLORATION
# ==========================================================

elif page == "Dataset Exploration":

    section_header("Dataset Overview", "#10B981", "Breast Cancer Wisconsin Diagnostic (WDBC)")

    col1, col2, col3, col4 = st.columns(4)
    render_stat_card(col1, "Observations", DATASET_SIZE, "Total patient samples", "🗃️", "#10B981")
    render_stat_card(col2, "Features", FEATURES, "Mean, SE & worst descriptors", "📐", "#38BDF8")
    render_stat_card(col3, "Missing Values", MISSING_VALUES, "Complete dataset", "✅", "#10B981")
    render_stat_card(col4, "Duplicate Rows", DUPLICATES, "Verified clean records", "✅", "#10B981")

    st.divider()

    section_header("Diagnosis Distribution", "#38BDF8", "Moderate Class Imbalance (62.74% / 37.26%)")

    distribution = pd.DataFrame({
        "Diagnosis": ["Benign (0)", "Malignant (1)"],
        "Samples": [BENIGN, MALIGNANT],
        "Percentage": [BENIGN / DATASET_SIZE * 100, MALIGNANT / DATASET_SIZE * 100],
    })

    col1, col2 = st.columns([1.25, 1])

    with col1:
        fig = px.bar(
            distribution,
            x="Diagnosis",
            y="Samples",
            color="Diagnosis",
            text=[f"{s} ({p:.2f}%)" for s, p in zip(distribution["Samples"], distribution["Percentage"])],
            color_discrete_map={"Benign (0)": "#38BDF8", "Malignant (1)": "#10B981"},
            title="Class Distribution (WDBC Full Dataset)",
        )
        fig.update_traces(textposition="outside", textfont=dict(color="#F8FAFC", size=12))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#F8FAFC"},
            height=350,
            margin={"l": 28, "r": 24, "t": 56, "b": 32},
            showlegend=False,
        )
        fig.update_yaxes(
            gridcolor="rgba(38, 52, 77, 0.45)",
            range=[0, 420],
            title="Number of Samples",
        )
        fig.update_xaxes(showgrid=False, title="")
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt="Bar chart showing 357 benign (62.74%) and 212 malignant (37.26%) observations.",
        )

    with col2:
        st.dataframe(
            distribution.style.format({"Percentage": "{:.2f}%"}),
            hide_index=True,
            width="stretch",
        )
        render_kv_card(
            "Preprocessing & Target Encoding",
            {
                "Identifier dropped": "ID column",
                "Benign label": "0 (357 samples)",
                "Malignant label": "1 (212 samples)",
                "Scaling method": "StandardScaler (fit on train)",
            },
            badge_text="Zero Data Leakage",
            badge_class="badge-green",
            accent="#38BDF8",
        )

    st.divider()

    section_header("Stratified Train / Test Split", "#A78BFA", "80% Training · 20% Testing · random_state = 42")

    split_data = pd.DataFrame({
        "Subset": ["Training (80%)", "Testing (20%)"],
        "Total": [TRAIN_SIZE, TEST_SIZE],
        "Benign (0)": [TRAIN_BENIGN, TEST_BENIGN],
        "Malignant (1)": [TRAIN_MALIGNANT, TEST_MALIGNANT],
        "Benign %": [TRAIN_BENIGN / TRAIN_SIZE * 100, TEST_BENIGN / TEST_SIZE * 100],
        "Malignant %": [TRAIN_MALIGNANT / TRAIN_SIZE * 100, TEST_MALIGNANT / TEST_SIZE * 100],
    })

    col1, col2 = st.columns([1.2, 1])

    with col1:
        split_fig = go.Figure()
        split_fig.add_trace(
            go.Bar(
                name="Benign (0)",
                x=["Training (455)", "Testing (114)"],
                y=[TRAIN_BENIGN, TEST_BENIGN],
                marker_color="#38BDF8",
                text=[f"{TRAIN_BENIGN} (62.64%)", f"{TEST_BENIGN} (63.16%)"],
                textposition="inside",
            )
        )
        split_fig.add_trace(
            go.Bar(
                name="Malignant (1)",
                x=["Training (455)", "Testing (114)"],
                y=[TRAIN_MALIGNANT, TEST_MALIGNANT],
                marker_color="#10B981",
                text=[f"{TRAIN_MALIGNANT} (37.36%)", f"{TEST_MALIGNANT} (36.84%)"],
                textposition="inside",
            )
        )
        split_fig.update_layout(
            barmode="stack",
            title=dict(text="Class Preservation Across Train & Test Splits", font=dict(color="#F8FAFC", size=14), x=0.03),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=315,
            margin=dict(l=28, r=24, t=56, b=32),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            yaxis=dict(title="Samples", gridcolor="rgba(38, 52, 77, 0.45)"),
            xaxis=dict(showgrid=False),
        )
        st.plotly_chart(
            split_fig,
            width="stretch",
            config={"displayModeBar": False},
            alt="Stacked bar chart of stratified training (285 benign, 170 malignant) and testing (72 benign, 42 malignant) splits.",
        )

    with col2:
        st.dataframe(
            split_data.style.format({"Benign %": "{:.2f}%", "Malignant %": "{:.2f}%"}),
            hide_index=True,
            width="stretch",
        )
        render_kv_card(
            "Dataset Source",
            {
                "Name": "Breast Cancer Wisconsin (Diagnostic)",
                "Repository": "UCI Machine Learning Repository",
                "DOI": "10.24432/C5DW2B",
            },
            badge_text="UCI Official",
            badge_class="badge-yellow",
            accent="#F59E0B",
        )
        st.markdown(
            "[Open Official UCI Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)"
        )

    st.divider()

    section_header("Feature Distributions (Notebook Section 2.3)", "#F59E0B", "Mean Radius & Mean Texture")
    artifacts = get_reproduced_notebook_artifacts()
    eda_df = artifacts["eda_df"]

    col1, col2 = st.columns(2)
    with col1:
        hist_fig = px.histogram(
            eda_df,
            x="radius_mean",
            color="Diagnosis",
            nbins=30,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"Benign (0)": "#38BDF8", "Malignant (1)": "#10B981"},
            title="Distribution of Mean Radius",
        )
        hist_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=28, r=24, t=56, b=34),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, title=""),
            xaxis=dict(title="Mean Radius", gridcolor="rgba(38, 52, 77, 0.35)"),
            yaxis=dict(title="Frequency", gridcolor="rgba(38, 52, 77, 0.45)"),
        )
        st.plotly_chart(
            hist_fig,
            width="stretch",
            config={"displayModeBar": False},
            alt="Overlaid histogram of mean radius comparing Benign and Malignant samples.",
        )

    with col2:
        scatter_fig = px.scatter(
            eda_df,
            x="radius_mean",
            y="texture_mean",
            color="Diagnosis",
            opacity=0.78,
            color_discrete_map={"Benign (0)": "#38BDF8", "Malignant (1)": "#10B981"},
            title="Mean Radius vs Mean Texture",
        )
        scatter_fig.update_traces(marker=dict(size=7, line=dict(width=0.6, color="#0B1120")))
        scatter_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=28, r=24, t=56, b=34),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, title=""),
            xaxis=dict(title="Mean Radius", gridcolor="rgba(38, 52, 77, 0.45)"),
            yaxis=dict(title="Mean Texture", gridcolor="rgba(38, 52, 77, 0.45)"),
        )
        st.plotly_chart(
            scatter_fig,
            width="stretch",
            config={"displayModeBar": False},
            alt="Scatter plot of mean radius versus mean texture colored by diagnosis.",
        )


# ==========================================================
# PAGE 3 — BASELINE ANN
# ==========================================================

elif page == "Baseline ANN":

    section_header("Baseline ANN Evaluation", "#10B981", "Test Set Performance (n = 114)")
    display_metrics(baseline_metrics)

    artifacts = get_reproduced_notebook_artifacts()

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            plot_confusion_matrix(
                baseline_confusion_matrix,
                "Baseline ANN — Confusion Matrix",
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt="Baseline ANN confusion matrix with 71 true negatives, 1 false positive, 2 false negatives, and 40 true positives.",
        )

    with col2:
        st.plotly_chart(
            plot_roc_curves(
                [("Baseline ANN", artifacts["base_fpr"], artifacts["base_tpr"], baseline_metrics["ROC-AUC"], "#38BDF8", "solid")],
                "Baseline ANN — ROC Curve",
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt="Baseline ANN ROC curve with area under the curve equal to 0.9987.",
        )

    col1, col2 = st.columns([1.05, 1])

    with col1:
        render_kv_card(
            "Confusion Matrix Breakdown",
            {
                "True Negative (Benign → Benign)": "71",
                "False Positive (Benign → Malignant)": "1",
                "False Negative (Malignant → Benign)": "2",
                "True Positive (Malignant → Malignant)": "40",
                "Total Errors": "3 / 114 (2.63%)",
            },
            badge_text="Positive = Malignant (1)",
            badge_class="badge-blue",
            accent="#38BDF8",
        )

    with col2:
        st.warning(
            "The model misclassified 2 malignant cases as benign (95.24% recall). "
            "With 42 malignant test cases, each missed cancer shifts recall by ~2.4 percentage points."
        )
        st.info(
            "Training converged in 47 epochs via early stopping (patience = 20), "
            "reaching 97.80% training accuracy and 98.55% internal validation accuracy (ROC-AUC = 0.9987)."
        )

    st.divider()

    section_header("Training Dynamics (Notebook Section 4.2)", "#38BDF8", "47 Epochs · Early Stopping Enabled")
    st.plotly_chart(
        plot_training_curves(
            [("Baseline ANN", artifacts["base_loss"], artifacts["base_val"], "#38BDF8")],
            "Baseline ANN — Loss & Internal Validation Accuracy",
        ),
        width="stretch",
        config={"displayModeBar": False},
        alt="Baseline ANN training loss decreasing to 0.0680 and internal validation accuracy reaching 98.55% over 47 epochs.",
    )

    st.divider()

    section_header("Baseline Architecture & Training Details", "#A78BFA", "MLPClassifier Configuration")
    display_parameters(baseline_parameters)


# ==========================================================
# PAGE 4 — TAGUCHI L9
# ==========================================================

elif page == "Taguchi L9 Optimization":

    section_header("Taguchi L9 Experimental Design", "#10B981", "4 Factors × 3 Levels in 9 Runs")

    factors_df = pd.DataFrame({
        "Factor": ["A: Hidden Neurons", "B: Learning Rate", "C: Alpha (L2)", "D: Activation"],
        "Level 1": ["10", "0.001", "0.0001", "relu"],
        "Level 2": ["15", "0.01", "0.001", "tanh"],
        "Level 3": ["20", "0.1", "0.01", "logistic"],
    })
    st.dataframe(factors_df, hide_index=True, width="stretch")

    st.divider()

    section_header("Nine L9 Experimental Runs", "#38BDF8", "5-Fold Stratified CV on Training Set (n = 455)")

    st.dataframe(
        taguchi_results.style.format({
            "Learning Rate": "{:.3g}",
            "Alpha": "{:.4g}",
            "Mean CV Accuracy": "{:.2%}",
            "CV Standard Deviation": "{:.2%}",
            "S/N Ratio": "{:.4f}",
        }),
        width="stretch",
    )

    st.plotly_chart(
        plot_taguchi_runs(taguchi_results),
        width="stretch",
        config={"displayModeBar": False},
        alt="Bar chart showing 5-fold cross-validation accuracy and standard deviation across Taguchi L9 runs 1 through 9.",
    )

    st.divider()

    section_header("Signal-to-Noise (S/N) Ratio Analysis", "#F59E0B", "Larger-the-Better Criterion")

    sn_display = sn_analysis.copy().astype(object)
    for idx in ["Level 1", "Level 2", "Level 3", "Delta"]:
        for col in sn_display.columns:
            sn_display.loc[idx, col] = f"{sn_analysis.loc[idx, col]:.4f}"
    for col in sn_display.columns:
        sn_display.loc["Rank", col] = f"#{int(sn_analysis.loc['Rank', col])}"

    st.dataframe(sn_display, width="stretch")
    st.caption("Larger-the-better S/N criterion: -10 · log10(mean(1 / y²)) across the 5 CV folds. Higher S/N values are preferred.")

    st.divider()

    section_header("Main Effects Plot", "#A78BFA", "Diamonds Indicate Optimal Level per Factor")

    st.plotly_chart(
        plot_main_effects(sn_analysis, MEAN_SN_RATIO),
        width="stretch",
        config={"displayModeBar": False},
        alt="Four-panel Taguchi main effects plot sharing the y-axis, showing mean signal-to-noise ratio across three levels for Neurons, Learning Rate, Alpha, and Activation.",
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        render_kv_card(
            "Selected Taguchi Configuration",
            best_parameters,
            badge_text="Main-Effects Winner",
            badge_class="badge-green",
            accent="#10B981",
        )
    with col2:
        render_kv_card(
            "Best Observed Single Run",
            best_observed_run,
            badge_text="Run 3",
            badge_class="badge-blue",
            accent="#38BDF8",
        )

    st.divider()

    section_header("Cross-Validation Confirmation", "#F59E0B", "Same 5 Stratified Folds on Training Data")

    col1, col2 = st.columns([1, 1.35])
    with col1:
        st.dataframe(cv_comparison.style.format("{:.2%}"), width="stretch")
    with col2:
        st.info(
            "The selected Taguchi configuration reached 96.70% (±0.98%) mean CV accuracy "
            "compared with 96.04% (±1.12%) for the baseline (+0.66 percentage points, ~3 samples out of 455)."
        )

    st.warning(
        "L9 orthogonality tests 9 combinations instead of 81, so factor interactions cannot be separated. "
        "Notice also that optimal Learning Rate (0.1) and Alpha (0.01) lie at the upper edge of the tested grid."
    )


# ==========================================================
# PAGE 5 — FINAL MODEL COMPARISON
# ==========================================================

elif page == "Final Model Comparison":

    section_header("Final Taguchi ANN Evaluation", "#10B981", "Deltas Shown vs Baseline ANN on Test Set")
    display_metrics(final_metrics, reference_metrics=baseline_metrics)

    st.divider()

    col1, col2 = st.columns([1.15, 1])

    with col1:
        st.plotly_chart(
            plot_confusion_matrix(
                final_confusion_matrix,
                "Final Taguchi ANN — Confusion Matrix",
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt="Final Taguchi ANN confusion matrix with 72 true negatives, 0 false positives, 2 false negatives, and 40 true positives.",
        )

    with col2:
        render_kv_card(
            "Confusion Matrix Breakdown",
            {
                "True Negative (Benign → Benign)": "72",
                "False Positive (Benign → Malignant)": "0",
                "False Negative (Malignant → Benign)": "2",
                "True Positive (Malignant → Malignant)": "40",
                "Total Errors": "2 / 114 (1.75%)",
            },
            badge_text="0 False Positives",
            badge_class="badge-green",
            accent="#10B981",
        )
        st.warning(
            "100.00% precision means zero false alarms, but the final model still missed "
            "2 malignant cases (95.24% recall) — identical malignant sensitivity to the baseline."
        )

    st.divider()

    section_header("Baseline ANN vs Taguchi ANN", "#38BDF8", "Side-by-Side Test Metrics")

    scale_choice = st.segmented_control(
        "Y-axis scale",
        ["Zoomed (92%–100%)", "Full Scale (0%–100%)"],
        default="Zoomed (92%–100%)",
        label_visibility="collapsed",
    ) or "Zoomed (92%–100%)"
    st.plotly_chart(
        plot_model_comparison(comparison, zoomed=(scale_choice == "Zoomed (92%–100%)")),
        width="stretch",
        config={"displayModeBar": False},
        alt="Grouped bar chart comparing Baseline ANN and Taguchi ANN across Accuracy, Precision, Recall, F1-score, and ROC-AUC.",
    )

    st.dataframe(comparison_with_delta, width="stretch")

    st.divider()

    section_header("ROC & Convergence Curves Comparison", "#10B981", "Baseline (47 Epochs) vs Taguchi (25 Epochs)")
    artifacts = get_reproduced_notebook_artifacts()

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            plot_roc_curves(
                [
                    ("Baseline ANN", artifacts["base_fpr"], artifacts["base_tpr"], baseline_metrics["ROC-AUC"], "#38BDF8", "solid"),
                    ("Taguchi ANN", artifacts["taguchi_fpr"], artifacts["taguchi_tpr"], final_metrics["ROC-AUC"], "#10B981", "solid"),
                ],
                "ROC Curve Comparison (Test Set)",
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt="ROC curves comparing Baseline ANN (AUC 0.9987) and Taguchi ANN (AUC 0.9864).",
        )
    with col2:
        st.plotly_chart(
            plot_training_curves(
                [
                    ("Baseline ANN", artifacts["base_loss"], artifacts["base_val"], "#38BDF8"),
                    ("Taguchi ANN", artifacts["taguchi_loss"], artifacts["taguchi_val"], "#10B981"),
                ],
                "Training Loss & Validation Curves",
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt="Training loss and internal validation accuracy comparing Baseline ANN (47 epochs) and Taguchi ANN (25 epochs).",
        )

    st.divider()

    section_header("Architecture & Training Comparison", "#A78BFA", "Hyperparameters & Convergence")

    side_by_side_params = pd.DataFrame({
        "Baseline ANN": baseline_parameters,
        "Taguchi ANN": final_parameters,
    })
    st.dataframe(side_by_side_params, width="stretch")

    section_header("Discussion", "#F59E0B", "Trade-offs & Clinical Perspective")

    col1, col2 = st.columns(2)
    with col1:
        st.success(
            "**Improvements with Taguchi ANN:**\n"
            "- Accuracy improved from **97.37%** to **98.25%** (+0.88 pp)\n"
            "- Precision improved from **97.56%** to **100.00%** (+2.44 pp, 0 false positives)\n"
            "- F1-score improved from **96.39%** to **97.56%** (+1.17 pp)\n"
            "- Faster convergence: **25 epochs** (0.144 s) vs **47 epochs** (0.208 s)"
        )
    with col2:
        st.info(
            "**Trade-offs observed:**\n"
            "- Malignant Recall stayed unchanged at **95.24%** (2 false negatives in both models)\n"
            "- ROC-AUC decreased from **99.87%** to **98.64%** (-1.23 pp)\n"
            "- Overall ranking separation was slightly stronger in the baseline model despite higher thresholded accuracy in Taguchi."
        )


# ==========================================================
# PAGE 6 — METHODOLOGY & CONCLUSION
# ==========================================================

elif page == "Methodology & Conclusion":

    section_header("Experimental Workflow", "#10B981", "8-Step Controlled Pipeline")

    workflow_steps = [
        ("1", "Dataset Exploration", "Loaded the WDBC dataset containing 569 observations, 30 numerical features, 0 missing values, and 0 duplicates."),
        ("2", "Data Preprocessing", "Removed the non-predictive ID column and encoded Benign = 0 (357) and Malignant = 1 (212)."),
        ("3", "Stratified Train/Test Split", "Divided data 80/20 (455 train / 114 test) using stratified sampling with random_state = 42."),
        ("4", "Leak-Free Feature Scaling", "Fitted StandardScaler exclusively on the training data before transforming training and test features."),
        ("5", "Baseline ANN Model", "Trained an MLPClassifier with 1 hidden layer of 16 neurons, ReLU activation, Adam solver, and early stopping."),
        ("6", "Taguchi L9 Experimental Design", "Evaluated 4 hyperparameters across 3 levels in 9 runs instead of a full 81-run factorial grid."),
        ("7", "5-Fold Stratified CV & S/N Analysis", "Ran 5-fold CV inside a Pipeline(StandardScaler, MLPClassifier) and computed larger-the-better S/N ratios."),
        ("8", "Final Model & Comparison", "Trained the main-effects configuration (20 neurons, tanh, LR=0.1, alpha=0.01) and evaluated on the held-out test set."),
    ]

    left_col, right_col = st.columns(2)
    for idx, (num, title, desc) in enumerate(workflow_steps):
        target_col = left_col if idx % 2 == 0 else right_col
        target_col.markdown(
            f"""
            <div class="step-card">
              <div class="step-num">{num}</div>
              <div>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        section_header("Data Leakage Prevention", "#10B981")
        st.success(
            "During Taguchi cross-validation, StandardScaler was placed inside a scikit-learn "
            "Pipeline so scaling parameters were fitted independently inside each training fold. "
            "The 114-sample test set remained untouched until final evaluation."
        )
    with col2:
        section_header("Reference Study", "#38BDF8")
        st.info(
            "**Rahman et al. (2021)**, *PeerJ Computer Science*, e344. "
            "Our L9 (3⁴) design is an adaptation inspired by the reference study's neuron range "
            "(10–20) and logistic activation, not an exact reproduction of its L21/L4 design."
        )
        st.markdown("[Read the reference paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)")

    st.divider()

    section_header("General Conclusion", "#A78BFA")
    st.markdown("""
    This project built and evaluated an Artificial Neural Network for breast cancer classification on the WDBC dataset.
    The Taguchi L9 orthogonal array offered a structured, computationally efficient framework to study four hyperparameters
    across nine experiments, identifying **learning rate** as the most influential factor (Δ = 0.2263 dB).

    While the Taguchi-selected configuration improved test accuracy (**97.37% → 98.25%**) and eliminated false positives
    (**100.00% precision**), malignant recall remained unchanged (**95.24%**, 2 missed malignant cases) and ROC-AUC
    decreased slightly (**99.87% → 98.64%**). Evaluating multiple clinical metrics alongside accuracy remains essential.
    """)

    st.warning(
        "Important: This project is an educational machine-learning experiment. "
        "It is not clinically validated and must not be used as a medical diagnostic tool."
    )


# =========================
# FOOTER
# =========================

st.divider()

st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center;
    padding:.35rem 0; color:#64748B; font-size:.75rem;">
  <span>🔬 Advanced Machine Learning · Sujet n°1 · ANN + Taguchi L9</span>
  <span>WDBC Dataset · UCI Repository · 569 Samples × 30 Features</span>
</div>
""", unsafe_allow_html=True)
