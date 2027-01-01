
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

# ==========================================================
# BREAST CANCER CLASSIFICATION
# Artificial Neural Network + Taguchi L9 Optimization
# Advanced Machine Learning - Sujet n°1
# ==========================================================

st.set_page_config(
    page_title="Breast Cancer AI | Research Dashboard",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# 1. GENERAL CONFIGURATION
# =========================

st.markdown("""
<style>
/* ── Global resets ─────────────────────────────────────────── */
[data-testid="stAppViewContainer"] { background:#0B1120; }
[data-testid="stSidebar"] { background:#0F172A !important; border-right:1px solid #1E2D45 !important; }
[data-testid="stSidebar"] > div { padding-top:.5rem; }

/* ── Typography ────────────────────────────────────────────── */
h1,h2,h3,h4 { color:#F8FAFC !important; letter-spacing:-.01em; }
p, li, .stMarkdown { color:#CBD5E1; }

/* ── Sidebar brand block ───────────────────────────────────── */
.dashboard-brand {
    display:flex; gap:.75rem; align-items:center;
    padding:.85rem 1rem 1rem; margin-bottom:.25rem;
    border-bottom:1px solid #1E2D45;
}
.brand-mark {
    width:40px; height:40px; display:grid; place-items:center;
    border-radius:12px; background:rgba(16,185,129,.15);
    color:#10B981; border:1px solid rgba(16,185,129,.3);
    font-size:1.3rem; flex-shrink:0;
}
.brand-title { font-size:.93rem; font-weight:700; color:#F8FAFC; line-height:1.2; }
.brand-subtitle { color:#64748B; font-size:.68rem; margin-top:.1rem; }

/* ── Status pill ───────────────────────────────────────────── */
.status-pill {
    display:inline-flex; align-items:center; gap:.4rem;
    color:#A7F3D0; background:rgba(16,185,129,.10);
    border:1px solid rgba(16,185,129,.25); border-radius:999px;
    padding:.3rem .75rem; font-size:.72rem; font-weight:600;
    letter-spacing:.02em;
}
.status-dot {
    width:7px; height:7px; background:#10B981; border-radius:50%;
    box-shadow:0 0 8px #10B981; animation:pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

/* ── Workflow pipeline ─────────────────────────────────────── */
.workflow {
    display:flex; align-items:center; gap:.35rem;
    flex-wrap:wrap; padding:.5rem 0 1.1rem;
}
.workflow-step {
    background:#172033; border:1px solid #26344D;
    border-radius:8px; padding:.5rem .8rem;
    font-size:.75rem; color:#CBD5E1; white-space:nowrap;
}
.workflow-step:hover { border-color:#10B981; color:#A7F3D0; }
.workflow-arrow { color:#10B981; font-weight:700; font-size:.85rem; }

/* ── Info / section banner ─────────────────────────────────── */
.info-box {
    background:rgba(56,189,248,.07);
    padding:16px 20px;
    border-left:3px solid #38BDF8;
    border-radius:0 10px 10px 0;
    margin-bottom:1.25rem;
    color:#E0F2FE;
    font-size:.88rem;
    line-height:1.6;
}

/* ── Stat cards (metric-like containers) ───────────────────── */
.stat-card {
    background:#172033;
    border:1px solid #1E2D45;
    border-radius:14px;
    padding:1.1rem 1.25rem;
    position:relative;
    overflow:hidden;
}
.stat-card::before {
    content:'';
    position:absolute; top:0; left:0; right:0; height:3px;
    background:var(--accent, #10B981);
    border-radius:14px 14px 0 0;
}
.stat-label { font-size:.7rem; color:#64748B; font-weight:600;
    text-transform:uppercase; letter-spacing:.06em; margin-bottom:.35rem; }
.stat-value { font-size:2rem; font-weight:700; color:#F8FAFC;
    line-height:1.1; }
.stat-delta { font-size:.72rem; margin-top:.4rem; color:#34D399; }
.stat-icon { position:absolute; top:.9rem; right:1rem; font-size:1.5rem; opacity:.4; }

/* ── Section header accent ─────────────────────────────────── */
.section-header {
    display:flex; align-items:center; gap:.6rem;
    margin:1.5rem 0 .75rem;
}
.section-header-bar {
    width:4px; height:20px; background:#10B981;
    border-radius:2px;
}
.section-header-text {
    font-size:1rem; font-weight:700; color:#F8FAFC;
}

/* ── Comparison badge ──────────────────────────────────────── */
.badge {
    display:inline-block; padding:.2rem .6rem;
    border-radius:6px; font-size:.7rem; font-weight:700;
    margin-left:.4rem;
}
.badge-green  { background:rgba(16,185,129,.15); color:#34D399; }
.badge-blue   { background:rgba(56,189,248,.15); color:#7DD3FC; }
.badge-red    { background:rgba(251,113,133,.15); color:#FDA4AF; }
.badge-yellow { background:rgba(251,191,36,.15);  color:#FDE68A; }

/* ── Metric cards (native st.metric override) ──────────────── */
[data-testid="stMetric"] {
    background:#172033 !important;
    border:1px solid #1E2D45 !important;
    border-radius:12px !important;
    padding:1rem 1.1rem .9rem !important;
    position:relative; overflow:hidden;
}
[data-testid="stMetric"]::after {
    content:'';
    position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg, #10B981, #38BDF8);
}
[data-testid="stMetricLabel"] { color:#64748B !important;
    font-size:.7rem !important; text-transform:uppercase;
    letter-spacing:.05em !important; }
[data-testid="stMetricValue"] { color:#F8FAFC !important;
    font-size:1.75rem !important; font-weight:700 !important; }
[data-testid="stMetricDelta"] { font-size:.72rem !important; }

/* ── Dataframe / table ─────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius:10px; overflow:hidden; }

/* ── Plotly chart card wrapper ─────────────────────────────── */
[data-testid="stPlotlyChart"] {
    background:#172033;
    border:1px solid #1E2D45;
    border-radius:14px;
    padding:.5rem;
}

/* ── Divider ────────────────────────────────────────────────── */
hr { border-color:#1E2D45 !important; margin:1.5rem 0 !important; }

/* ── Tabs ───────────────────────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap:.35rem;
    border-bottom:1px solid #1E2D45;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background:transparent;
    border-radius:8px 8px 0 0;
    color:#64748B; font-size:.8rem; font-weight:600;
    padding:.5rem 1rem;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background:#172033;
    color:#10B981 !important;
    border-bottom:2px solid #10B981;
}

/* ── Sidebar nav radio ──────────────────────────────────────── */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display:flex; align-items:center; gap:.6rem;
    padding:.55rem .9rem; border-radius:9px;
    color:#94A3B8; font-size:.82rem; cursor:pointer;
    transition:background .15s, color .15s;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#172033; color:#F8FAFC;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] + div label,
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-active="true"] {
    background:#172033; color:#10B981;
    border-left:3px solid #10B981; padding-left:.7rem;
}

/* ── Info/warning/success boxes ────────────────────────────── */
[data-testid="stAlert"] {
    border-radius:10px !important;
    border-width:1px !important;
}

/* ── App header area ───────────────────────────────────────── */
.app-header {
    display:flex; justify-content:space-between; align-items:flex-start;
    padding:.5rem 0 1rem;
    border-bottom:1px solid #1E2D45;
    margin-bottom:1.25rem;
}
.app-header-left h1 {
    font-size:1.6rem !important; font-weight:700; color:#F8FAFC;
    margin:0 0 .15rem !important;
}
.app-header-left p {
    color:#64748B; font-size:.82rem; margin:0;
}
.live-badge {
    display:inline-flex; align-items:center; gap:.35rem;
    background:rgba(16,185,129,.10); border:1px solid rgba(16,185,129,.25);
    border-radius:999px; padding:.3rem .8rem;
    font-size:.72rem; font-weight:600; color:#A7F3D0;
}
</style>
""", unsafe_allow_html=True)


# =========================
# 2. DATASET INFORMATION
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
# 3. BASELINE ANN RESULTS
# =========================

baseline_metrics = {
    "Accuracy": 0.9737,
    "Precision": 0.9756,
    "Recall": 0.9524,
    "F1-score": 0.9639,
    "ROC-AUC": 0.9987
}

baseline_confusion_matrix = np.array([
    [71, 1],
    [2, 40]
])

baseline_parameters = {
    "Hidden layers": "1",
    "Neurons": "16",
    "Activation": "ReLU",
    "Solver": "Adam",
    "Learning rate": "0.001",
    "Alpha": "0.0001",
    "Batch size": "32",
    "Maximum iterations": "500",
    "Early stopping": "True",
    "Epochs": "47",
    "Training accuracy": "97.80%",
    "Validation accuracy": "98.55%",
    "Final loss": "0.0680",
    "Training time": "0.208 seconds"
}


# =========================
# 4. TAGUCHI L9 RESULTS
# =========================

taguchi_results = pd.DataFrame({
    "Run": [1, 2, 3, 4, 5, 6, 7, 8, 9],

    "Neurons": [
        10, 10, 10,
        15, 15, 15,
        20, 20, 20
    ],

    "Learning Rate": [
        0.001, 0.01, 0.1,
        0.001, 0.01, 0.1,
        0.001, 0.01, 0.1
    ],

    "Alpha": [
        0.0001, 0.001, 0.01,
        0.001, 0.01, 0.0001,
        0.01, 0.0001, 0.001
    ],

    "Activation": [
        "relu", "tanh", "logistic",
        "logistic", "relu", "tanh",
        "tanh", "logistic", "relu"
    ],

    "Mean CV Accuracy": [
        0.9385, 0.9626, 0.9736,
        0.9363, 0.9582, 0.9692,
        0.9604, 0.9604, 0.9648
    ],

    "CV Standard Deviation": [
        0.0300, 0.0215, 0.0054,
        0.0189, 0.0128, 0.0082,
        0.0132, 0.0149, 0.0082
    ],

    "S/N Ratio": [
        -0.5652, -0.3375, -0.2326,
        -0.5773, -0.3728, -0.2724,
        -0.3531, -0.3538, -0.3119
    ]
}).set_index("Run")


# =========================
# 5. TAGUCHI S/N ANALYSIS
# =========================

sn_analysis = pd.DataFrame({
    "Neurons": [-0.3784, -0.4075, -0.3396],
    "Learning Rate": [-0.4985, -0.3547, -0.2723],
    "Alpha": [-0.3971, -0.4089, -0.3195],
    "Activation": [-0.4166, -0.3210, -0.3879]
}, index=["Level 1", "Level 2", "Level 3"])

sn_analysis.loc["Delta"] = [
    0.0679,
    0.2263,
    0.0894,
    0.0956
]

sn_analysis.loc["Rank"] = [4, 1, 3, 2]


best_parameters = {
    "Neurons": 20,
    "Learning Rate": 0.1,
    "Alpha": 0.01,
    "Activation": "tanh"
}


best_observed_run = {
    "Run": 3,
    "Neurons": 10,
    "Learning Rate": 0.1,
    "Alpha": 0.01,
    "Activation": "logistic",
    "Mean CV Accuracy": 0.9736,
    "CV Standard Deviation": 0.0054
}


cv_comparison = pd.DataFrame({
    "Mean CV Accuracy": [0.9604, 0.9670],
    "Standard Deviation": [0.0112, 0.0098]
}, index=["Baseline ANN", "Taguchi ANN"])


# =========================
# 6. FINAL TAGUCHI ANN
# =========================

final_metrics = {
    "Accuracy": 0.9825,
    "Precision": 1.0000,
    "Recall": 0.9524,
    "F1-score": 0.9756,
    "ROC-AUC": 0.9864
}

final_confusion_matrix = np.array([
    [72, 0],
    [2, 40]
])

final_parameters = {
    "Hidden layers": "1",
    "Neurons": "20",
    "Activation": "tanh",
    "Solver": "Adam",
    "Learning rate": "0.1",
    "Alpha": "0.01",
    "Batch size": "32",
    "Maximum iterations": "500",
    "Early stopping": "True",
    "Epochs": "25",
    "Training accuracy": "98.90%",
    "Validation accuracy": "100.00%",
    "Final loss": "0.0592",
    "Training time": "0.144 seconds"
}


# =========================
# 7. COMPARISON DATA
# =========================

comparison = pd.DataFrame({
    "Baseline ANN": baseline_metrics,
    "Taguchi ANN": final_metrics
})


# =========================
# 8. HELPER FUNCTIONS
# =========================

def display_metrics(metrics):

    columns = st.columns(len(metrics))

    for column, (name, value) in zip(columns, metrics.items()):

        column.metric(
            name,
            f"{value * 100:.2f}%",
            border=True,
        )


def display_confusion_matrix(matrix, title):

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#172033")
    ax.set_facecolor("#172033")

    colors = ["#10B981", "#38BDF8", "#FB7185", "#10B981"]
    cmap = plt.cm.colors.LinearSegmentedColormap.from_list(
        "custom", ["#172033", "#10B981"], N=256
    )

    image = ax.imshow(matrix, cmap=cmap)

    ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold", pad=12)

    ax.set_xlabel("Predicted Label", color="#94A3B8", fontsize=10)
    ax.set_ylabel("Actual Label", color="#94A3B8", fontsize=10)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Benign", "Malignant"], color="#CBD5E1")
    ax.set_yticklabels(["Benign", "Malignant"], color="#CBD5E1")

    for spine in ax.spines.values():
        spine.set_edgecolor("#26344D")

    ax.tick_params(colors="#64748B")

    threshold = matrix.max() / 2

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white",
                fontsize=16,
                fontweight="bold"
            )

    cbar = fig.colorbar(image, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="#64748B")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#CBD5E1")

    fig.tight_layout()

    return fig


def display_parameters(parameters):

    dataframe = pd.DataFrame(
        list(parameters.items()),
        columns=["Parameter", "Value"]
    )

    st.dataframe(
        dataframe,
        hide_index=True,
        width="stretch"
    )


# =========================
# 9. SIDEBAR NAVIGATION
# =========================

st.sidebar.markdown("""
<div class="dashboard-brand">
  <div class="brand-mark">🔬</div>
  <div>
    <div class="brand-title">Breast Cancer AI</div>
    <div class="brand-subtitle">ANN + Taguchi L9 · Sujet n°1</div>
  </div>
</div>
""", unsafe_allow_html=True)

navigation = {
    ":material/space_dashboard: Overview": "Overview",
    ":material/dataset: Dataset exploration": "Dataset Exploration",
    ":material/model_training: Baseline ANN": "Baseline ANN",
    ":material/tune: Taguchi L9 optimization": "Taguchi L9 Optimization",
    ":material/compare_arrows: Model comparison": "Final Model Comparison",
    ":material/schema: Methodology & conclusion": "Methodology & Conclusion",
}
selected_navigation = st.sidebar.radio(
    "Navigation",
    list(navigation),
    label_visibility="collapsed",
)
page = navigation[selected_navigation]

st.sidebar.divider()

st.sidebar.markdown("### Project Team")

st.sidebar.write("""
- Adem Jazi
- Mariem Madeni
- Arij Sellami
- Chedli Gharieni
- Oussama Ajmi
- Ramez Hafsi
""")

st.sidebar.divider()

st.sidebar.caption(
    "Dataset: Breast Cancer Wisconsin Diagnostic (WDBC)"
)


# =========================
# 10. APPLICATION HEADER
# =========================

st.markdown("""
<div class="app-header">
  <div class="app-header-left">
    <h1>🔬 Breast Cancer Classification</h1>
    <p>Artificial Neural Network with Taguchi L9 Optimization &nbsp;·&nbsp; WDBC Dataset &nbsp;·&nbsp; UCI Repository</p>
  </div>
  <div>
    <span class="live-badge"><span class="status-dot"></span>Experiment Complete</span>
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
    Develop an Artificial Neural Network to classify breast cancer
    cases as Benign or Malignant, then study the impact of
    hyperparameter optimization using the Taguchi L9 method.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Project Overview</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="workflow">'
        '<span class="workflow-step">📊 Dataset</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">🔧 Preprocessing</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">🧠 Baseline ANN</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">⚙️ Taguchi L9</span><span class="workflow-arrow">→</span>'
        '<span class="workflow-step">📈 Evaluation</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(f"""<div class="stat-card" style="--accent:#10B981;">
        <div class="stat-label">Dataset Samples</div>
        <div class="stat-value">{DATASET_SIZE}</div>
        <div class="stat-delta">569 observations · WDBC</div>
        <div class="stat-icon">🗃️</div>
    </div>""", unsafe_allow_html=True)

    col2.markdown(f"""<div class="stat-card" style="--accent:#38BDF8;">
        <div class="stat-label">Features</div>
        <div class="stat-value">{FEATURES}</div>
        <div class="stat-delta">30 numerical features</div>
        <div class="stat-icon">📐</div>
    </div>""", unsafe_allow_html=True)

    col3.markdown(f"""<div class="stat-card" style="--accent:#F59E0B;">
        <div class="stat-label">Taguchi Experiments</div>
        <div class="stat-value">9</div>
        <div class="stat-delta">L9 orthogonal array</div>
        <div class="stat-icon">🧪</div>
    </div>""", unsafe_allow_html=True)

    col4.markdown(f"""<div class="stat-card" style="--accent:#A78BFA;">
        <div class="stat-label">Test Samples</div>
        <div class="stat-value">{TEST_SIZE}</div>
        <div class="stat-delta">80/20 stratified split</div>
        <div class="stat-icon">🔬</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Final Model Performance</div>
    </div>
    """, unsafe_allow_html=True)

    display_metrics(final_metrics)

    st.divider()

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Baseline vs Taguchi ANN</div>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        comparison.style.format("{:.2%}"),
        width="stretch"
    )

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#F59E0B"></div>
      <div class="section-header-text">Main Findings</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar"></div>
          <div class="section-header-text">Selected Taguchi Configuration</div>
        </div>""", unsafe_allow_html=True)

        st.json(best_parameters)

    with col2:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar" style="background:#38BDF8"></div>
          <div class="section-header-text">Best Individual L9 Experiment</div>
        </div>""", unsafe_allow_html=True)

        st.json(best_observed_run)

    st.info(
        "The best individual experiment (Run 3) is different from "
        "the configuration selected using the Taguchi main-effects analysis."
    )

    st.warning(
        "Educational project only. This model is not clinically validated "
        "and must not be used as a medical diagnostic tool."
    )


# ==========================================================
# PAGE 2 — DATASET EXPLORATION
# ==========================================================

elif page == "Dataset Exploration":

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Dataset Exploration</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Dataset Overview</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(f"""<div class="stat-card" style="--accent:#10B981;">
        <div class="stat-label">Observations</div>
        <div class="stat-value">{DATASET_SIZE}</div>
        <div class="stat-delta">Total samples</div>
        <div class="stat-icon">🗃️</div>
    </div>""", unsafe_allow_html=True)

    col2.markdown(f"""<div class="stat-card" style="--accent:#38BDF8;">
        <div class="stat-label">Features</div>
        <div class="stat-value">{FEATURES}</div>
        <div class="stat-delta">Input dimensions</div>
        <div class="stat-icon">📐</div>
    </div>""", unsafe_allow_html=True)

    col3.markdown(f"""<div class="stat-card" style="--accent:#10B981;">
        <div class="stat-label">Missing Values</div>
        <div class="stat-value">{MISSING_VALUES}</div>
        <div class="stat-delta">Clean dataset</div>
        <div class="stat-icon">✅</div>
    </div>""", unsafe_allow_html=True)

    col4.markdown(f"""<div class="stat-card" style="--accent:#10B981;">
        <div class="stat-label">Duplicates</div>
        <div class="stat-value">{DUPLICATES}</div>
        <div class="stat-delta">No duplicates found</div>
        <div class="stat-icon">✅</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Diagnosis Distribution</div>
    </div>""", unsafe_allow_html=True)

    distribution = pd.DataFrame({
        "Diagnosis": ["Benign", "Malignant"],
        "Samples": [BENIGN, MALIGNANT],
        "Percentage": [BENIGN / DATASET_SIZE * 100, MALIGNANT / DATASET_SIZE * 100],
    })

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            distribution,
            x="Diagnosis",
            y="Samples",
            color="Diagnosis",
            text="Samples",
            color_discrete_map={"Benign": "#38BDF8", "Malignant": "#10B981"},
            title="Benign vs Malignant Distribution",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#F8FAFC"},
            height=320,
            margin={"l": 10, "r": 10, "t": 45, "b": 10},
            showlegend=False,
        )
        fig.update_yaxes(showgrid=False, title="Number of samples")
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            alt="Bar chart showing 357 benign and 212 malignant observations.",
        )

    with col2:

        st.dataframe(
            distribution.style.format({
                "Percentage": "{:.2f}%"
            }),
            hide_index=True,
            width="stretch"
        )

        st.markdown("""
        **Class Encoding**

        - 0 = Benign
        - 1 = Malignant

        The dataset contains more benign cases than malignant cases.
        """)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#A78BFA"></div>
      <div class="section-header-text">Training and Testing Split</div>
    </div>""", unsafe_allow_html=True)

    split_data = pd.DataFrame({
        "Dataset": ["Training", "Testing"],
        "Total": [TRAIN_SIZE, TEST_SIZE],
        "Benign": [TRAIN_BENIGN, TEST_BENIGN],
        "Malignant": [TRAIN_MALIGNANT, TEST_MALIGNANT]
    })

    st.dataframe(
        split_data,
        hide_index=True,
        width="stretch"
    )

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#F59E0B"></div>
      <div class="section-header-text">Dataset Source</div>
    </div>""", unsafe_allow_html=True)

    st.write("Name: Breast Cancer Wisconsin (Diagnostic) - WDBC")
    st.write("Repository: UCI Machine Learning Repository")
    st.write("DOI: 10.24432/C5DW2B")

    st.markdown(
        "[Open Official UCI Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)"
    )


# ==========================================================
# PAGE 3 — BASELINE ANN
# ==========================================================

elif page == "Baseline ANN":

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Baseline ANN Evaluation</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Test Set Performance</div>
    </div>
    """, unsafe_allow_html=True)

    display_metrics(baseline_metrics)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.pyplot(
            display_confusion_matrix(
                baseline_confusion_matrix,
                "Baseline ANN Confusion Matrix"
            ),
            alt="Baseline ANN confusion matrix with 71 true negatives, 1 false positive, 2 false negatives, and 40 true positives.",
        )

        plt.close("all")

    with col2:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar" style="background:#38BDF8"></div>
          <div class="section-header-text">Confusion Matrix Interpretation</div>
        </div>""", unsafe_allow_html=True)

        st.write("""
        - True Negative: 71
        - False Positive: 1
        - False Negative: 2
        - True Positive: 40
        """)

        st.warning(
            "The model incorrectly classified 2 malignant cases as benign."
        )

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#A78BFA"></div>
      <div class="section-header-text">Baseline Model Configuration</div>
    </div>""", unsafe_allow_html=True)

    display_parameters(baseline_parameters)

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Interpretation</div>
    </div>""", unsafe_allow_html=True)

    st.write("""
    The baseline ANN achieved 97.37% accuracy on the test set.

    The positive class is Malignant (1).

    The recall is 95.24%, meaning that the model detected 40
    out of 42 malignant cases.

    In this medical classification task, false negatives are
    particularly important because they represent malignant
    cases incorrectly classified as benign.
    """)


# ==========================================================
# PAGE 4 — TAGUCHI L9
# ==========================================================

elif page == "Taguchi L9 Optimization":

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Taguchi L9 Optimization</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Experimental Design</div>
    </div>
    """, unsafe_allow_html=True)

    factors = pd.DataFrame({
        "Factor": [
            "Hidden Neurons",
            "Learning Rate",
            "Alpha",
            "Activation"
        ],
        "Level 1": [
            "10", "0.001", "0.0001", "relu"
        ],
        "Level 2": [
            "15", "0.01", "0.001", "tanh"
        ],
        "Level 3": [
            "20", "0.1", "0.01", "logistic"
        ]
    })

    st.dataframe(
        factors,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Nine Experimental Runs</div>
    </div>""", unsafe_allow_html=True)

    st.dataframe(
        taguchi_results.style.format({
            "Learning Rate": "{:.3g}",
            "Alpha": "{:.4g}",
            "Mean CV Accuracy": "{:.2%}",
            "CV Standard Deviation": "{:.2%}",
            "S/N Ratio": "{:.4f}"
        }),
        width="stretch"
    )

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#F59E0B"></div>
      <div class="section-header-text">Signal-to-Noise Ratio Analysis</div>
    </div>""", unsafe_allow_html=True)

    st.dataframe(
        sn_analysis.style.format("{:.4f}"),
        width="stretch"
    )

    st.caption(
        "Larger-the-better S/N criterion. Higher S/N values are preferred."
    )

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#A78BFA"></div>
      <div class="section-header-text">Main Effects Plot</div>
    </div>""", unsafe_allow_html=True)

    fig, axes = plt.subplots(
        1, 4,
        figsize=(16, 4)
    )

    fig.patch.set_facecolor("#172033")

    levels = ["Level 1", "Level 2", "Level 3"]
    accent_colors = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA"]

    for ax, factor, color in zip(axes, sn_analysis.columns, accent_colors):

        ax.set_facecolor("#0F1A2E")

        values = sn_analysis.loc[levels, factor]

        ax.plot(
            [1, 2, 3],
            values,
            marker="o",
            color=color,
            linewidth=2,
            markersize=7,
            markerfacecolor=color,
            markeredgecolor="#0B1120",
            markeredgewidth=2
        )

        ax.fill_between([1, 2, 3], values, alpha=0.12, color=color)

        ax.set_title(factor, color="#F8FAFC", fontweight="600", fontsize=11)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["L1", "L2", "L3"], color="#94A3B8")
        ax.set_ylabel("Mean S/N (dB)", color="#64748B", fontsize=9)
        ax.tick_params(axis="y", colors="#64748B")
        ax.grid(alpha=0.15, color="#26344D")

        for spine in ax.spines.values():
            spine.set_edgecolor("#26344D")

    plt.tight_layout()

    st.pyplot(fig, alt="Taguchi main effects plot showing mean signal-to-noise ratio across three levels for four factors.")
    plt.close(fig)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar"></div>
          <div class="section-header-text">Selected Configuration</div>
        </div>""", unsafe_allow_html=True)

        st.json(best_parameters)

    with col2:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar" style="background:#38BDF8"></div>
          <div class="section-header-text">Best Observed Run</div>
        </div>""", unsafe_allow_html=True)

        st.json(best_observed_run)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#F59E0B"></div>
      <div class="section-header-text">Cross-Validation Confirmation</div>
    </div>""", unsafe_allow_html=True)

    st.dataframe(
        cv_comparison.style.format("{:.2%}"),
        width="stretch"
    )

    st.write("""
    The selected Taguchi configuration achieved 96.70% mean
    cross-validation accuracy compared with 96.04% for the baseline.

    This represents an improvement of 0.66 percentage points.
    """)

    st.warning("""
    The best individual L9 run is not necessarily the same as
    the configuration selected from the average main effects.

    The L9 design also has limitations in identifying interactions
    between factors.
    """)


# ==========================================================
# PAGE 5 — FINAL MODEL COMPARISON
# ==========================================================

elif page == "Final Model Comparison":

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Final Taguchi ANN Evaluation</div>
    </div>
    """, unsafe_allow_html=True)

    display_metrics(final_metrics)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.pyplot(
            display_confusion_matrix(
                final_confusion_matrix,
                "Final Taguchi ANN Confusion Matrix"
            ),
            alt="Final Taguchi ANN confusion matrix with 72 true negatives, 0 false positives, 2 false negatives, and 40 true positives.",
        )

        plt.close("all")

    with col2:

        st.markdown("""<div class="section-header">
          <div class="section-header-bar" style="background:#38BDF8"></div>
          <div class="section-header-text">Confusion Matrix Interpretation</div>
        </div>""", unsafe_allow_html=True)

        st.write("""
        - True Negative: 72
        - False Positive: 0
        - False Negative: 2
        - True Positive: 40
        """)

        st.warning(
            "The final model still missed 2 malignant cases. "
            "100% precision does not mean 100% malignant-case detection."
        )

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#A78BFA"></div>
      <div class="section-header-text">Final Model Configuration</div>
    </div>""", unsafe_allow_html=True)

    display_parameters(final_parameters)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Baseline ANN vs Taguchi ANN</div>
    </div>""", unsafe_allow_html=True)

    st.dataframe(
        comparison.style.format("{:.2%}"),
        width="stretch"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    fig.patch.set_facecolor("#172033")
    ax.set_facecolor("#0F1A2E")

    comparison.plot(
        kind="bar",
        ax=ax,
        color=["#38BDF8", "#10B981"],
        edgecolor="#0B1120",
        width=0.6
    )

    ax.set_title("Baseline ANN vs Taguchi ANN", color="#F8FAFC",
                 fontweight="bold", fontsize=12, pad=12)
    ax.set_ylabel("Performance Score", color="#94A3B8")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.15, color="#26344D")
    ax.tick_params(colors="#94A3B8")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, color="#CBD5E1")

    for spine in ax.spines.values():
        spine.set_edgecolor("#26344D")

    legend = ax.legend(facecolor="#172033", edgecolor="#26344D",
                       labelcolor="#CBD5E1", fontsize=9)

    plt.tight_layout()

    st.pyplot(fig, alt="Grouped bar chart comparing baseline and Taguchi ANN performance metrics.")
    plt.close(fig)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#F59E0B"></div>
      <div class="section-header-text">Discussion</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    **Accuracy:** Increased from 97.37% to 98.25%.

    **Precision:** Increased from 97.56% to 100%.

    **Recall:** Remained unchanged at 95.24%.

    **F1-score:** Increased from 96.39% to 97.56%.

    **ROC-AUC:** Decreased from 99.87% to 98.64%.
    """)

    st.info(
        "Both models missed 2 malignant cases. The Taguchi model improved "
        "some test metrics, but the ROC-AUC decreased."
    )


# ==========================================================
# PAGE 6 — METHODOLOGY & CONCLUSION
# ==========================================================

elif page == "Methodology & Conclusion":

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">Methodology</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Experimental Workflow</div>
    </div>
    """, unsafe_allow_html=True)

    workflow = [
        ("1. Dataset Exploration",
         "Loaded the WDBC dataset containing 569 observations and 30 features."),

        ("2. Data Preprocessing",
         "Removed the ID column and encoded Benign = 0 and Malignant = 1."),

        ("3. Train/Test Split",
         "Used stratified 80/20 splitting with random_state = 42."),

        ("4. Feature Scaling",
         "Applied StandardScaler fitted only on training data."),

        ("5. Baseline ANN",
         "Trained an ANN with 16 hidden neurons, ReLU and Adam."),

        ("6. Taguchi L9",
         "Evaluated four hyperparameters using nine experimental combinations."),

        ("7. Cross-Validation",
         "Used stratified 5-fold cross-validation on training data."),

        ("8. Final Evaluation",
         "Evaluated the selected model on the held-out test set.")
    ]

    for title, description in workflow:

        st.markdown(f"**{title}**")
        st.write(description)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#10B981"></div>
      <div class="section-header-text">Data Leakage Prevention</div>
    </div>""", unsafe_allow_html=True)

    st.success("""
    During Taguchi cross-validation, StandardScaler was placed inside
    the scikit-learn Pipeline.

    Therefore, the scaler was fitted separately within each training fold.

    The test set was not used during Taguchi hyperparameter selection.
    """)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar" style="background:#38BDF8"></div>
      <div class="section-header-text">Reference Paper</div>
    </div>""", unsafe_allow_html=True)

    st.write(
        "Rahman et al. (2021), PeerJ Computer Science, e344."
    )

    st.markdown(
        "[Read the reference paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)"
    )

    st.write("""
    Our L9 design is an adaptation of the reference study,
    not an exact reproduction of its experimental design.
    """)

    st.divider()

    st.markdown("""<div class="section-header">
      <div class="section-header-bar"></div>
      <div class="section-header-text">General Conclusion</div>
    </div>""", unsafe_allow_html=True)

    st.write("""
    This project developed an Artificial Neural Network for
    classifying breast cancer cases using the WDBC dataset.

    The Taguchi L9 method provided a structured way to study
    four hyperparameters using only nine experiments.

    The selected Taguchi configuration improved the final test
    accuracy from 97.37% to 98.25%.

    However, malignant recall remained at 95.24%, and the ROC-AUC
    decreased compared with the baseline model.

    These results demonstrate the usefulness of systematic
    hyperparameter experimentation while highlighting the
    importance of evaluating several metrics rather than accuracy alone.
    """)

    st.warning("""
    Important: This project is an educational machine-learning experiment.
    It is not clinically validated and must not be used as a medical
    diagnostic tool.
    """)


# =========================
# FOOTER
# =========================

st.divider()

st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center;
    padding:.5rem 0; color:#334155; font-size:.72rem;">
  <span>🔬 Advanced Machine Learning · Sujet n°1 · ANN + Taguchi L9</span>
  <span>WDBC Dataset · UCI Repository</span>
</div>
""", unsafe_allow_html=True)
