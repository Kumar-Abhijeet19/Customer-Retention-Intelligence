from __future__ import annotations

from pathlib import Path
from html import escape
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CUSTOMER RETENTION INTELLIGENCE — EXECUTIVE BI
# Historical decision-support application for UCI Online Retail II
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "outputs"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

CUTOFFS = ["2011-06-01", "2011-09-01"]
FEATURES = [
    "Recency", "Frequency", "Monetary", "Total_Quantity",
    "Product_Variety", "Active_Days", "Average_Order_Value",
    "Customer_Tenure", "Country",
]

THEMES = {
    "Dark": {
        "bg": "#101418", "panel": "#181F25", "panel2": "#202830",
        "border": "#303B44", "text": "#E8EDF2", "muted": "#9AA7B2",
        "amber": "#F0A830", "teal": "#29B6A6", "blue": "#5799E8",
        "red": "#E46B64", "green": "#62BD8A", "purple": "#A58ADB",
        "plot_template": "plotly_dark",
    },
    "Light": {
        "bg": "#F3F6F9", "panel": "#FFFFFF", "panel2": "#EDF2F6",
        "border": "#D7E0E8", "text": "#18232D", "muted": "#647482",
        "amber": "#B87508", "teal": "#087F73", "blue": "#2868B2",
        "red": "#C34D48", "green": "#268354", "purple": "#7653A6",
        "plot_template": "plotly_white",
    },
}
# This dashboard intentionally uses a fixed executive dark theme.
_effective_theme = "Dark"


st.set_page_config(
    page_title="CRI | Customer Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------- DESIGN SYSTEM -------------------------

# Fixed dark theme: no appearance toggle is exposed in the UI.
THEME = THEMES["Dark"]

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
    :root {{
      --cri-bg:{THEME['bg']}; --cri-panel:{THEME['panel']};
      --cri-panel2:{THEME['panel2']}; --cri-border:{THEME['border']};
      --cri-text:{THEME['text']}; --cri-muted:{THEME['muted']};
      --cri-accent:{THEME['amber']};
    }}
    html, body, [class*="css"] {{ font-family:'IBM Plex Sans',sans-serif; }}
    .stApp {{ background:var(--cri-bg); color:var(--cri-text); }}
    [data-testid="stHeader"] {{ background:var(--cri-bg); }}
    /* Keep the application in a fixed dark presentation: hide Streamlit's
       built-in menu/toolbar so viewers cannot switch the app appearance. */
    #MainMenu, button[data-testid="stMainMenu"],
    [data-testid="stToolbar"], [data-testid="stStatusWidget"] {{
      display:none !important; visibility:hidden !important;
    }}
    /* Navigation is in the top command bar; hide the old sidebar entirely. */
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none !important; }}
    /* Keep the brand header in normal document flow. This avoids the logo or
       title being clipped by Streamlit's sticky header/scroll containers. */
    .cri-brandbar {{
      position:relative; z-index:2; display:flex; align-items:center;
      gap:16px; width:100%; min-height:76px; box-sizing:border-box;
      overflow:visible; white-space:normal;
      background:var(--cri-bg); padding:12px 4px 15px;
      margin:0 0 10px; border-bottom:1px solid var(--cri-border);
    }}
    .cri-brand-logo {{
      flex:0 0 54px; width:54px; height:54px; min-width:54px;
      box-sizing:border-box; border:1px solid var(--cri-accent);
      border-radius:7px; display:flex; align-items:center; justify-content:center;
      color:var(--cri-accent); font-weight:700; font-family:monospace;
      font-size:17px; line-height:1; overflow:visible;
    }}
    .cri-brand-copy {{ flex:1 1 auto; min-width:0; overflow:visible; }}
    .cri-brand-title {{
      display:block; color:var(--cri-text); font-size:clamp(.92rem,1.35vw,1.18rem);
      font-weight:700; letter-spacing:.55px; line-height:1.4;
      white-space:normal; overflow:visible; overflow-wrap:anywhere;
    }}
    .cri-brand-subtitle {{
      display:block; color:var(--cri-muted); font-family:monospace;
      font-size:.67rem; letter-spacing:1.1px; line-height:1.5;
      margin-top:4px; white-space:normal;
    }}
    .block-container {{ max-width:1840px; padding:1.35rem 2.1rem 2rem; }}
    h1,h2,h3,h4 {{ color:var(--cri-text) !important; letter-spacing:-.35px; }}
    p, label {{ color:var(--cri-text); }}
    [data-testid="stMetric"] {{
      background:var(--cri-panel); border:1px solid var(--cri-border);
      border-radius:6px; padding:14px 16px; min-height:112px; min-width:0;
    }}
    [data-testid="stMetricLabel"] {{ color:var(--cri-muted) !important; font-size:.72rem !important; text-transform:uppercase; letter-spacing:.7px; }}
    [data-testid="stMetricValue"] {{
      color:var(--cri-accent) !important; font-family:'IBM Plex Mono',monospace;
      font-size:clamp(1.05rem,1.55vw,1.55rem) !important;
      white-space:normal !important; overflow-wrap:anywhere; line-height:1.25;
    }}
    [data-testid="stMetricDelta"] {{ font-size:.75rem; }}
    [data-testid="stVerticalBlockBorderWrapper"] {{ border-color:var(--cri-border) !important; border-radius:6px; }}
    .cri-kicker {{ color:var(--cri-accent); font-family:'IBM Plex Mono',monospace; font-size:.70rem; letter-spacing:1.5px; text-transform:uppercase; }}
    .cri-title {{ color:var(--cri-text); font-size:1.8rem; font-weight:700; margin-top:5px; }}
    .cri-subtitle {{ color:var(--cri-muted); font-size:.84rem; margin-top:5px; }}
    .cri-header {{ border-bottom:2px solid var(--cri-accent); padding-bottom:13px; margin-bottom:15px; }}
    .cri-section {{ color:var(--cri-accent); font-family:'IBM Plex Mono',monospace; font-size:.73rem; letter-spacing:1px; text-transform:uppercase; border-bottom:1px solid var(--cri-border); padding-bottom:8px; margin:18px 0 12px; }}
    .cri-strip {{ background:var(--cri-panel); border:1px solid var(--cri-border); border-left:3px solid {THEME['teal']}; border-radius:4px; padding:10px 13px; color:var(--cri-muted); font-size:.79rem; margin-bottom:16px; }}
    .cri-insight {{ background:var(--cri-panel); border:1px solid var(--cri-border); border-left:3px solid var(--cri-accent); border-radius:4px; padding:12px 14px; margin:8px 0; color:var(--cri-text); font-size:.84rem; }}
    .cri-small {{ color:var(--cri-muted); font-size:.74rem; }} .cri-mono {{ font-family:'IBM Plex Mono',monospace; }}
    .stButton button {{ background:var(--cri-accent); color:{THEME['bg']}; border:0; border-radius:4px; font-weight:700; }}
    .stButton button:hover {{ filter:brightness(1.08); color:{THEME['bg']}; border:0; }}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {{ background:var(--cri-panel2); border-color:var(--cri-border); }}
    [data-testid="stDataFrame"] {{ border:1px solid var(--cri-border); }}
    [data-testid="stRadio"] div[role="radiogroup"] {{ gap:5px; flex-wrap:wrap; }}
    [data-testid="stRadio"] div[role="radiogroup"] label {{ background:var(--cri-panel); border:1px solid var(--cri-border); border-radius:5px; padding:7px 11px; }}
    [data-testid="stRadio"] div[role="radiogroup"] label:hover {{ border-color:var(--cri-accent); }}
    hr {{ border-color:var(--cri-border); }} footer {{ visibility:hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- HELPERS -------------------------

def section(label: str) -> None:
    st.markdown(f'<div class="cri-section">{escape(label)}</div>', unsafe_allow_html=True)


def money(value, decimals=0) -> str:
    if pd.isna(value):
        return "—"
    return f"£{float(value):,.{decimals}f}"


def safe_float(value, default=0.0) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def normalize_id(value) -> str:
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def show_table(df: pd.DataFrame, height=340, **kwargs) -> None:
    if df is None or df.empty:
        st.info("No records available for this selection.")
        return
    st.dataframe(
        df, use_container_width=True, hide_index=True,
        height=height, **kwargs
    )


def chart_style(fig, height=350):
    fig.update_layout(
        template=THEME["plot_template"],
        paper_bgcolor=THEME["panel"],
        plot_bgcolor=THEME["panel"],
        font=dict(family="IBM Plex Sans", color=THEME["text"], size=11),
        height=height,
        margin=dict(l=18, r=18, t=48, b=22),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
        xaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
        yaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
        title=dict(font=dict(size=14, color=THEME["text"]), x=.02),
    )
    return fig


def empty_state(message: str) -> None:
    st.info(message)


# ------------------------- DATA LOADING -------------------------

@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    path = OUTPUT_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_parquet(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_model(model_name: str, cutoff: str):
    path = MODEL_DIR / f"{model_name}_{cutoff}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_all_data():
    files = {
        "rfm": ("csv", "customer_rfm.csv"),
        "metrics": ("csv", "model_metrics.csv"),
        "predictions": ("csv", "model_predictions.csv"),
        "budget": ("csv", "budget_optimization_results.csv"),
        "drift": ("csv", "drift_report.csv"),
        "shap": ("csv", "shap_feature_importance.csv"),
        "sensitivity": ("csv", "sensitivity_analysis.csv"),
        "bootstrap": ("csv", "bootstrap_confidence_intervals.csv"),
        "snapshots": ("parquet", "churn_snapshots.parquet"),
        "sales": ("parquet", "cleaned_sales.parquet"),
    }
    result = {}
    for key, (kind, filename) in files.items():
        result[key] = load_csv(filename) if kind == "csv" else load_parquet(filename)
    return result


try:
    DATA = load_all_data()
except Exception as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

# Normalize date/id columns without changing source files.
for key in ("metrics", "predictions", "budget", "drift", "bootstrap"):
    frame = DATA[key]
    if not frame.empty:
        for date_col in ("Test_Cutoff", "Cutoff_Date"):
            if date_col in frame.columns:
                frame[date_col] = frame[date_col].astype(str)

for key in ("snapshots", "rfm", "predictions"):
    frame = DATA[key]
    if not frame.empty and "Customer ID" in frame.columns:
        frame["Customer ID"] = frame["Customer ID"].map(normalize_id)

if not DATA["snapshots"].empty:
    DATA["snapshots"]["Cutoff_Date"] = (
        pd.to_datetime(DATA["snapshots"]["Cutoff_Date"], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

if not DATA["sales"].empty:
    DATA["sales"]["Customer ID"] = DATA["sales"]["Customer ID"].map(normalize_id)
    DATA["sales"]["InvoiceDate"] = pd.to_datetime(
        DATA["sales"]["InvoiceDate"], errors="coerce"
    )


# ------------------------- TOP COMMAND BAR & NAVIGATION -------------------------

available_cutoffs = CUTOFFS
if not DATA["snapshots"].empty:
    found = sorted(DATA["snapshots"]["Cutoff_Date"].dropna().unique())
    available_cutoffs = [c for c in CUTOFFS if c in found] or found[-2:]

st.markdown(
    f"""
    <div class="cri-brandbar">
      <div class="cri-brand-logo">CRI</div>
      <div class="cri-brand-copy">
        <div class="cri-brand-title">CUSTOMER RETENTION INTELLIGENCE</div>
        <div class="cri-brand-subtitle">EXECUTIVE DECISION TERMINAL&nbsp; · &nbsp;HISTORICAL ANALYTICS</div>
      </div>
    </div>
    """, unsafe_allow_html=True,
)

st.markdown(
    f'<div style="height:1px;background:{THEME["border"]};margin:2px 0 12px;"></div>',
    unsafe_allow_html=True,
)
page = st.radio(
    "Primary navigation",
    [
        "Executive Overview", "Model Intelligence", "Retention Strategy Lab",
        "Customer 360", "Risk & Explainability", "Business Decision Report",
    ],
    horizontal=True, label_visibility="collapsed", key="cri_top_navigation",
)

st.markdown(
    f'<div class="cri-header" style="margin-top:7px;"><div class="cri-kicker">CUSTOMER RETENTION INTELLIGENCE / RESEARCH & ANALYTICS</div><div class="cri-title">{escape(page)}</div><div class="cri-subtitle">Predictive customer analytics · Retention economics · Model monitoring</div></div>',
    unsafe_allow_html=True,
)
cutoff_col, status_col = st.columns([0.28, 0.72], vertical_alignment="center")
with cutoff_col:
    st.markdown('<div style="font-family:monospace;font-size:.66rem;letter-spacing:1px;color:var(--cri-muted);margin-bottom:4px;">ANALYSIS CUTOFF</div>', unsafe_allow_html=True)
    cutoff = st.selectbox(
        "Historical backtest cutoff", available_cutoffs,
        index=len(available_cutoffs) - 1,
        label_visibility="collapsed", key="global_backtest_cutoff",
    )
with status_col:
    st.markdown(
        f'<div class="cri-strip" style="margin:0;"><span style="color:{THEME["green"]};">● DATA READY</span> &nbsp; | &nbsp; HISTORICAL EVALUATION MODE &nbsp; | &nbsp; SELECTED CUTOFF: <b style="color:{THEME["amber"]};">{escape(cutoff)}</b> &nbsp; | &nbsp; CURRENCY: GBP</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# ============================================================

def page_executive():
    st.subheader("Executive Command Center")
    st.caption("A consolidated view of portfolio value, churn exposure, model quality and retention economics.")

    rfm = DATA["rfm"]
    snapshots = DATA["snapshots"]
    metrics = DATA["metrics"]
    budget = DATA["budget"]

    if rfm.empty or snapshots.empty:
        empty_state("RFM or churn snapshot data is missing.")
        return

    snap = snapshots[snapshots["Cutoff_Date"] == cutoff].copy()
    if snap.empty:
        empty_state(f"No historical customer snapshot exists for {cutoff}.")
        return

    n_customers = rfm["Customer ID"].nunique()
    revenue = safe_float(rfm["Monetary"].sum())
    avg_value = safe_float(rfm["Monetary"].mean())
    churn_rate = safe_float(snap["Churn"].mean())
    churn_count = int(snap["Churn"].sum())

    st.markdown("#### Portfolio snapshot")
    cols = st.columns(4, gap="medium")
    with cols[0]:
        st.metric("CUSTOMER PORTFOLIO", f"{n_customers:,}", "Unique historical customers")
    with cols[1]:
        st.metric("HISTORICAL CUSTOMER VALUE", money(revenue), "Sum of customer RFM monetary value")
    with cols[2]:
        st.metric("AVERAGE CUSTOMER VALUE", money(avg_value), "Historical monetary value per customer")
    with cols[3]:
        st.metric("OBSERVED TEST CHURN", f"{churn_rate:.1%}", f"{churn_count:,} churn labels")

    st.caption("Portfolio value is derived from the descriptive full-history RFM table. Churn is the observed label in the selected historical 90-day test horizon.")

    section("01 / CUSTOMER PORTFOLIO & RETENTION ECONOMICS")
    left, right = st.columns([1, 1.35], gap="large")

    with left:
        if "Segment" in rfm.columns:
            counts = rfm.groupby("Segment")["Customer ID"].nunique().sort_values(ascending=False)
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values, hole=.68,
                marker=dict(
                    colors=[THEME["amber"], THEME["teal"], THEME["blue"], THEME["purple"], "#C97964", "#75818B"],
                    line=dict(color=THEME["panel"], width=2),
                ),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
            ))
            fig.update_layout(
                title="Customer segment mix", height=355,
                annotations=[dict(text=f"<b>{n_customers:,}</b><br>Customers", x=.5, y=.5, showarrow=False, font=dict(size=15, color=THEME["text"]))],
                legend=dict(orientation="h", y=-.12),
            )
            st.plotly_chart(chart_style(fig, 355), use_container_width=True, config={"displayModeBar": False})
        else:
            empty_state("Segment column not found in RFM data.")

    with right:
        if not budget.empty:
            policy = budget[budget["Test_Cutoff"] == cutoff].copy()
            if not policy.empty:
                policy = policy.sort_values("Expected_Net_Profit")
                bar_colors = [THEME["teal"] if x >= 0 else THEME["red"] for x in policy["Expected_Net_Profit"]]
                fig = go.Figure(go.Bar(
                    x=policy["Policy"], y=policy["Expected_Net_Profit"],
                    marker_color=bar_colors,
                    text=[money(x) for x in policy["Expected_Net_Profit"]],
                    textposition="outside",
                    hovertemplate="%{x}<br>Expected net profit: £%{y:,.2f}<extra></extra>",
                ))
                fig.add_hline(y=0, line_dash="dash", line_color=THEME["muted"])
                fig.update_layout(title="Backtested retention policy economics", yaxis_title="Expected net profit (£)", height=355, showlegend=False)
                st.plotly_chart(chart_style(fig, 355), use_container_width=True, config={"displayModeBar": False})
            else:
                empty_state("No policy results for this cutoff.")
        else:
            empty_state("Retention policy results are unavailable.")

    section("02 / PREDICTIVE MODEL PERFORMANCE")
    selected_metrics = metrics[metrics["Test_Cutoff"] == cutoff].copy() if not metrics.empty else pd.DataFrame()
    if not selected_metrics.empty:
        best_pr = selected_metrics.loc[selected_metrics["PR_AUC"].idxmax()]
        best_roc = selected_metrics.loc[selected_metrics["ROC_AUC"].idxmax()]
        best_brier = selected_metrics.loc[selected_metrics["Brier_Score"].idxmin()]
        a, b, c = st.columns(3)
        a.metric("LEADING PR-AUC", f"{best_pr['PR_AUC']:.4f}", str(best_pr["Model"]))
        b.metric("LEADING ROC-AUC", f"{best_roc['ROC_AUC']:.4f}", str(best_roc["Model"]))
        c.metric("LOWEST BRIER", f"{best_brier['Brier_Score']:.4f}", str(best_brier["Model"]))

        fig = go.Figure()
        fig.add_trace(go.Bar(x=selected_metrics["Model"], y=selected_metrics["PR_AUC"], name="PR-AUC", marker_color=THEME["amber"]))
        fig.add_trace(go.Bar(x=selected_metrics["Model"], y=selected_metrics["ROC_AUC"], name="ROC-AUC", marker_color=THEME["teal"]))
        fig.update_layout(title="Model discrimination comparison", barmode="group", yaxis_title="Score", height=330)
        st.plotly_chart(chart_style(fig, 330), use_container_width=True, config={"displayModeBar": False})
        show_table(selected_metrics, height=170)
    else:
        empty_state("Model metrics unavailable for the selected cutoff.")

    section("03 / EXECUTIVE DECISION SIGNALS")
    insights = [
        f"Selected test cohort contains {len(snap):,} customer snapshots, with an observed churn label rate of {churn_rate:.1%}.",
    ]
    if not selected_metrics.empty:
        insights.append(f"{best_pr['Model']} achieves the strongest PR-AUC ({best_pr['PR_AUC']:.4f}) at this cutoff.")
    if not budget.empty:
        policy = budget[budget["Test_Cutoff"] == cutoff]
        if not policy.empty:
            best_policy = policy.loc[policy["Expected_Net_Profit"].idxmax()]
            insights.append(f"{best_policy['Policy']} has the highest model-based expected net profit ({money(best_policy['Expected_Net_Profit'])}) under the recorded assumptions.")
    top10_share = rfm.nlargest(10, "Monetary")["Monetary"].sum() / revenue if revenue else 0
    insights.append(f"Top 10 customers account for {top10_share:.1%} of total customer RFM monetary value.")
    for item in insights:
        st.markdown(f'<div class="cri-insight">{escape(item)}</div>', unsafe_allow_html=True)

    section("04 / TOP CUSTOMER VALUE")
    if {"Customer ID", "Monetary", "Segment"}.issubset(rfm.columns):
        top = rfm.nlargest(10, "Monetary")[["Customer ID", "Country", "Frequency", "Monetary", "Segment"]].copy()
        top["Monetary"] = top["Monetary"].map(money)
        show_table(top, height=300)


# ============================================================
# PAGE 2 — MODEL INTELLIGENCE
# ============================================================

def page_models():
    st.subheader("Model Intelligence")
    st.caption("Chronological holdout evaluation. Metrics are reported from the existing model evaluation pipeline.")

    metrics = DATA["metrics"]
    if metrics.empty:
        empty_state("model_metrics.csv is missing or empty.")
        return

    current = metrics[metrics["Test_Cutoff"] == cutoff].copy()
    if current.empty:
        empty_state("No model metrics for this cutoff.")
        return

    pr_best = current.loc[current["PR_AUC"].idxmax()]
    roc_best = current.loc[current["ROC_AUC"].idxmax()]
    brier_best = current.loc[current["Brier_Score"].idxmin()]

    a, b, c = st.columns(3)
    a.metric("BEST PR-AUC", f"{pr_best['PR_AUC']:.4f}", str(pr_best["Model"]))
    b.metric("BEST ROC-AUC", f"{roc_best['ROC_AUC']:.4f}", str(roc_best["Model"]))
    c.metric("BEST BRIER SCORE", f"{brier_best['Brier_Score']:.4f}", str(brier_best["Model"]))

    section("01 / MODEL LEADERBOARD")
    display = current.sort_values("PR_AUC", ascending=False).copy()
    show_table(display, height=190)

    fig = go.Figure()
    for name, color in [("PR_AUC", THEME["amber"]), ("ROC_AUC", THEME["teal"])]:
        fig.add_trace(go.Bar(x=current["Model"], y=current[name], name=name, marker_color=color))
    fig.update_layout(title="Discrimination metrics by model", barmode="group", yaxis_title="Score")
    st.plotly_chart(chart_style(fig, 360), use_container_width=True, config={"displayModeBar": False})

    section("02 / PROBABILITY QUALITY")
    fig = px.bar(current, x="Model", y="Brier_Score", color="Model", color_discrete_sequence=[THEME["amber"], THEME["teal"], THEME["blue"]], title="Brier score comparison — lower is better")
    fig.update_layout(showlegend=False, yaxis_title="Brier score")
    st.plotly_chart(chart_style(fig, 310), use_container_width=True, config={"displayModeBar": False})

    section("03 / BOOTSTRAP UNCERTAINTY")
    boot = DATA["bootstrap"]
    if not boot.empty:
        rows = boot[boot["Test_Cutoff"] == cutoff]
        if not rows.empty:
            row = rows.iloc[0]
            x, y = st.columns(2)
            x.metric("EXPECTED NET PROFIT", money(row["Original_Net_Profit"]))
            y.metric("95% PROFIT INTERVAL", f"{money(row['Profit_CI_Lower'])} to {money(row['Profit_CI_Upper'])}")
            st.write(
                f"PR-AUC: **{row['Original_PR_AUC']:.4f}** · "
                f"95% interval: **{row['PR_AUC_CI_Lower']:.4f}–{row['PR_AUC_CI_Upper']:.4f}** · "
                f"Resamples: **{int(row['Bootstrap_Iterations']):,}**"
            )
        else:
            empty_state("No bootstrap record for this cutoff.")
    else:
        empty_state("Bootstrap report unavailable.")

    st.warning("The saved bootstrap intervals resample customers at a fixed test cutoff; the model is not retrained inside each resample. These intervals do not represent causal uncertainty.")


# ============================================================
# PAGE 3 — RETENTION STRATEGY LAB
# ============================================================

def page_retention():
    st.subheader("Retention Strategy Lab")
    st.caption("Interactive what-if economics using historical model probabilities and customer spend.")

    predictions = DATA["predictions"]
    sales = DATA["sales"]
    if predictions.empty or sales.empty:
        empty_state("Predictions or cleaned sales data are unavailable.")
        return

    model_options = sorted(predictions["Model"].dropna().unique())
    default_model = "Logistic_Regression" if "Logistic_Regression" in model_options else model_options[0]
    chosen_model = st.selectbox("Prediction model", model_options, index=model_options.index(default_model))

    p = predictions[(predictions["Cutoff_Date"] == cutoff) & (predictions["Model"] == chosen_model)].copy()
    if p.empty:
        empty_state("No saved predictions for this model and cutoff.")
        return

    p["Customer ID"] = p["Customer ID"].map(normalize_id)
    sales_local = sales.copy()
    sales_local["Customer ID"] = sales_local["Customer ID"].map(normalize_id)
    sales_local["InvoiceDate"] = pd.to_datetime(sales_local["InvoiceDate"], errors="coerce")

    st.markdown("#### Scenario assumptions")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        save_rate_input = st.number_input(
            "Save rate (%)", min_value=5, max_value=60, value=25, step=1,
            help="Assumed share of targeted at-risk customers retained. Enter a percentage.",
        )
    with c2:
        margin_input = st.number_input(
            "Profit margin (%)", min_value=5, max_value=60, value=30, step=1,
            help="Assumed profit margin applied to expected customer spend.",
        )
    with c3:
        cost = st.number_input(
            "Cost per contact (£)", min_value=0.0, max_value=500.0,
            value=15.0, step=1.0, format="%.2f",
        )
    with c4:
        capacity_input = st.number_input(
            "Contact capacity (%)", min_value=5, max_value=50, value=20, step=1,
            help="Maximum share of scored customers that can be contacted.",
        )
    save_rate = save_rate_input / 100.0
    margin = margin_input / 100.0
    capacity = capacity_input / 100.0

    cutoff_ts = pd.Timestamp(cutoff)
    recent = sales_local[
        (sales_local["InvoiceDate"] >= cutoff_ts - pd.Timedelta(days=90))
        & (sales_local["InvoiceDate"] < cutoff_ts)
    ].copy()
    recent["Revenue"] = recent["Quantity"] * recent["Price"]
    spend = recent.groupby("Customer ID")["Revenue"].sum()

    p["Expected_Spend"] = p["Customer ID"].map(spend).fillna(0).clip(lower=0)
    p["Expected_Gross_Value"] = p["Predicted_Churn_Probability"] * save_rate * margin * p["Expected_Spend"]
    p["Expected_Net_Value"] = p["Expected_Gross_Value"] - cost

    count = max(1, int(np.ceil(len(p) * capacity)))
    ranked = p[p["Expected_Net_Value"] > 0].nlargest(count, "Expected_Net_Value").copy()
    gross = ranked["Expected_Gross_Value"].sum()
    total_cost = len(ranked) * cost
    net = gross - total_cost
    roi = net / total_cost * 100 if total_cost > 0 else np.nan

    a, b, c, d = st.columns(4)
    a.metric("CUSTOMERS TARGETED", f"{len(ranked):,}")
    b.metric("EXPECTED GROSS VALUE", money(gross))
    c.metric("EXPECTED NET PROFIT", money(net))
    d.metric("EXPECTED ROI", f"{roi:.1f}%" if pd.notna(roi) else "N/A")

    st.caption("This is a scenario estimate. Save rate and margin are assumptions, not measured treatment effects.")
    
    last = sales_local[sales_local["InvoiceDate"] < cutoff_ts].groupby("Customer ID")["InvoiceDate"].max()
    p["Recency"] = (cutoff_ts - p["Customer ID"].map(last)).dt.days
    rows = []
    for name, g in [("Recency", p.nlargest(count, "Recency")),
                    ("Churn only", p.nlargest(count, "Predicted_Churn_Probability")),
                    ("Expected value", ranked)]:
        profit = (g["Actual_Churn"] * save_rate * margin * g["Expected_Spend"] - cost).sum()
        spent = cost * len(g)
        rows.append({"Policy": name, "Targeted": len(g), "Net profit (£)": round(profit),
                     "ROI": f"{profit / spent:.0%}" if spent else "N/A"})
    st.markdown("#### Test-window result (actual churn)")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    section("01 / CUSTOMER VALUE DISTRIBUTION")
    fig = px.histogram(p, x="Expected_Net_Value", nbins=40, color_discrete_sequence=[THEME["amber"]], title="Expected net value across scored customers")
    fig.add_vline(x=0, line_dash="dash", line_color=THEME["red"])
    fig.update_layout(xaxis_title="Expected net value (£)", yaxis_title="Customer count")
    st.plotly_chart(chart_style(fig, 340), use_container_width=True, config={"displayModeBar": False})

    section("02 / BACKTESTED POLICY BENCHMARK")
    historical = DATA["budget"]
    if not historical.empty:
        h = historical[historical["Test_Cutoff"] == cutoff].copy()
        if not h.empty:
            fig = px.bar(h, x="Policy", y="Expected_Net_Profit", color="Policy", color_discrete_sequence=[THEME["blue"], THEME["teal"], THEME["amber"]], title="Saved policy comparison")
            fig.add_hline(y=0, line_dash="dash", line_color=THEME["muted"])
            fig.update_layout(showlegend=False, yaxis_title="Expected net profit (£)")
            st.plotly_chart(chart_style(fig, 330), use_container_width=True, config={"displayModeBar": False})
            show_table(h, height=180)

    section("03 / PRIORITY RETENTION QUEUE")
    view = ranked[["Customer ID", "Predicted_Churn_Probability", "Expected_Spend", "Expected_Gross_Value", "Expected_Net_Value"]].copy()
    view["Predicted_Churn_Probability"] = view["Predicted_Churn_Probability"].map(lambda x: f"{x:.1%}")
    for col in ["Expected_Spend", "Expected_Gross_Value", "Expected_Net_Value"]:
        view[col] = view[col].map(money)
    show_table(view.head(50), height=430)

    st.download_button(
        "Download priority customer list",
        data=ranked.to_csv(index=False).encode("utf-8"),
        file_name=f"cri_priority_customers_{cutoff}.csv",
        mime="text/csv",
    )


# ============================================================
# PAGE 4 — CUSTOMER 360
# ============================================================

def page_customer():
    st.subheader("Customer 360")
    st.caption("Historical customer profile, churn score and transaction behaviour.")

    snapshots = DATA["snapshots"]
    if snapshots.empty:
        empty_state("Customer snapshots are unavailable.")
        return

    cohort = snapshots[snapshots["Cutoff_Date"] == cutoff].copy()
    if cohort.empty:
        empty_state("No customer records for the selected cutoff.")
        return

    model_name = "Logistic_Regression"
    try:
        model = load_model(model_name, cutoff)
    except Exception as exc:
        st.error(f"Unable to load historical scoring model: {exc}")
        return

    ids = sorted(cohort["Customer ID"].dropna().unique().tolist())
    selected_id = st.selectbox("Find customer ID", ids)
    row = cohort[cohort["Customer ID"] == selected_id].iloc[[0]].copy()

    missing_features = [col for col in FEATURES if col not in row.columns]
    if missing_features:
        st.error(f"Required model features are missing: {missing_features}")
        return

    try:
        probability = float(model.predict_proba(row[FEATURES])[0][1])
    except Exception as exc:
        st.error(f"Customer scoring failed: {exc}")
        return

    customer = row.iloc[0]
    risk = "HIGH" if probability >= .70 else "MEDIUM" if probability >= .40 else "LOW"
    risk_color = THEME["red"] if risk == "HIGH" else THEME["amber"] if risk == "MEDIUM" else THEME["teal"]

    st.markdown(
        f'<div class="cri-strip">CUSTOMER RECORD: <b>{escape(selected_id)}</b> &nbsp; | &nbsp; CUTOFF: <b>{cutoff}</b> &nbsp; | &nbsp; MODEL: <b>{model_name}</b></div>',
        unsafe_allow_html=True,
    )

    a, b, c, d = st.columns(4)
    a.metric("PREDICTED CHURN PROBABILITY", f"{probability:.1%}")
    b.metric("RISK BAND", risk)
    c.metric("HISTORICAL MONETARY VALUE", money(customer["Monetary"]))
    d.metric("RECENCY", f"{customer['Recency']:.0f} days")

    sales = DATA["sales"]
    end = pd.Timestamp(cutoff)
    dates = pd.to_datetime(sales["InvoiceDate"])
    mine = sales[(sales["Customer ID"].map(normalize_id) == normalize_id(selected_id))
                 & (dates >= end - pd.Timedelta(days=90)) & (dates < end)]
    spend = max(0.0, float((mine["Quantity"] * mine["Price"]).sum()))
    ev = probability * 0.25 * 0.30 * spend - 15
    x, y = st.columns(2)
    x.metric("EXPECTED NET VALUE", f"£{ev:,.2f}")
    y.metric("DECISION", "TARGET" if ev > 0 else "SKIP")
    st.caption("Assumes 25% save rate, 30% margin, £15 cost; ignores the capacity limit.")
    section("01 / CUSTOMER PROFILE")
    profile = pd.DataFrame({
        "Metric": ["Country", "Frequency", "Monetary", "Total quantity", "Product variety", "Active days", "Average order value", "Customer tenure"],
        "Value": [
            customer.get("Country", "—"),
            f"{customer['Frequency']:,.0f}",
            money(customer["Monetary"], 2),
            f"{customer['Total_Quantity']:,.0f}",
            f"{customer['Product_Variety']:,.0f}",
            f"{customer['Active_Days']:,.0f}",
            money(customer["Average_Order_Value"], 2),
            f"{customer['Customer_Tenure']:,.0f} days",
        ],
    })
    show_table(profile, height=330)

    section("02 / CHURN RISK")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={"suffix": "%", "font": {"color": THEME["amber"], "size": 34}},
        title={"text": "Model-estimated churn probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": risk_color},
            "bgcolor": THEME["panel2"],
            "bordercolor": THEME["border"],
            "steps": [
                {"range": [0, 40], "color": "#24473E"},
                {"range": [40, 70], "color": "#594A2C"},
                {"range": [70, 100], "color": "#563333"},
            ],
        },
    ))
    st.plotly_chart(chart_style(fig, 285), use_container_width=True, config={"displayModeBar": False})

    section("03 / TRANSACTION HISTORY")
    sales = DATA["sales"]
    if not sales.empty:
        customer_sales = sales[sales["Customer ID"] == selected_id].copy()
        customer_sales["Revenue"] = customer_sales["Quantity"] * customer_sales["Price"]
        customer_sales = customer_sales.sort_values("InvoiceDate")
        if not customer_sales.empty:
            monthly = customer_sales.set_index("InvoiceDate").resample("MS")["Revenue"].sum().reset_index()
            fig = px.area(monthly, x="InvoiceDate", y="Revenue", title="Monthly customer revenue", color_discrete_sequence=[THEME["amber"]])
            fig.update_traces(fillcolor="rgba(240,168,48,.10)")
            fig.update_layout(xaxis_title="", yaxis_title="Revenue (£)")
            st.plotly_chart(chart_style(fig, 310), use_container_width=True, config={"displayModeBar": False})

            recent_tx = customer_sales[["InvoiceDate", "Invoice", "StockCode", "Description", "Quantity", "Price", "Revenue"]].tail(30).copy()
            recent_tx["InvoiceDate"] = recent_tx["InvoiceDate"].dt.strftime("%Y-%m-%d")
            recent_tx["Revenue"] = recent_tx["Revenue"].map(money)
            recent_tx["Price"] = recent_tx["Price"].map(money)
            show_table(recent_tx.sort_values("InvoiceDate", ascending=False), height=380)
        else:
            empty_state("No transaction rows found for this customer.")
    else:
        empty_state("Cleaned transaction data is unavailable.")

    section("04 / MODEL EXPLANATION")
    shap = DATA["shap"]
    if not shap.empty:
        st.write("Global model drivers from the saved SHAP analysis (not customer-specific explanations):")
        top = shap.sort_values("Mean_Absolute_SHAP", ascending=False).head(8)
        fig = px.bar(top.sort_values("Mean_Absolute_SHAP"), x="Mean_Absolute_SHAP", y="Feature", orientation="h", color_discrete_sequence=[THEME["amber"]])
        fig.update_layout(title="Global feature importance", xaxis_title="Mean absolute SHAP value", yaxis_title="")
        st.plotly_chart(chart_style(fig, 320), use_container_width=True, config={"displayModeBar": False})
    st.caption("Risk bands are interface conventions, not validated intervention thresholds. Global SHAP importance does not explain this individual prediction.")


# ============================================================
# PAGE 5 — RISK & EXPLAINABILITY
# ============================================================

def page_risk():
    st.subheader("Risk & Explainability")
    st.caption("Model drivers, feature drift and retention assumption sensitivity.")

    shap = DATA["shap"]
    drift = DATA["drift"]
    sensitivity = DATA["sensitivity"]

    section("01 / GLOBAL SHAP FEATURE IMPORTANCE")
    if not shap.empty:
        top = shap.sort_values("Mean_Absolute_SHAP", ascending=True)
        fig = px.bar(top, x="Mean_Absolute_SHAP", y="Feature", orientation="h", color_discrete_sequence=[THEME["amber"]])
        fig.update_layout(title="Mean absolute SHAP importance", xaxis_title="Mean absolute SHAP value", yaxis_title="")
        st.plotly_chart(chart_style(fig, 430), use_container_width=True, config={"displayModeBar": False})
        show_table(shap.sort_values("Mean_Absolute_SHAP", ascending=False), height=250)
    else:
        empty_state("SHAP feature importance report unavailable.")

    section("02 / POPULATION STABILITY INDEX")
    if not drift.empty:
        drift_cutoff = st.selectbox("Drift report cutoff", sorted(drift["Test_Cutoff"].unique()), key="drift_cutoff")
        current = drift[drift["Test_Cutoff"] == drift_cutoff].copy()
        current = current.sort_values("PSI")
        fig = px.bar(current, x="PSI", y="Feature", orientation="h", color="Drift_Level",
                     color_discrete_map={"Low": THEME["teal"], "Moderate": THEME["amber"], "Significant": THEME["red"]})
        fig.add_vline(x=.10, line_dash="dash", line_color=THEME["amber"], annotation_text="0.10 reference")
        fig.add_vline(x=.25, line_dash="dash", line_color=THEME["red"], annotation_text="0.25 reference")
        fig.update_layout(title="Feature population stability", xaxis_title="PSI", yaxis_title="")
        st.plotly_chart(chart_style(fig, 390), use_container_width=True, config={"displayModeBar": False})
        show_table(current, height=260)
    else:
        empty_state("Drift report unavailable.")

    section("03 / RETENTION ASSUMPTION SENSITIVITY")
    if not sensitivity.empty:
        sensitivity_cutoff = st.selectbox("Sensitivity cutoff", sorted(sensitivity["Cutoff_Date"].unique()), key="sensitivity_cutoff")
        current = sensitivity[sensitivity["Cutoff_Date"] == sensitivity_cutoff]
        pivot = current.pivot(index="Save_Rate", columns="Profit_Margin", values="Expected_Net_Profit")
        fig = px.imshow(
            pivot, text_auto=".0f", aspect="auto",
            color_continuous_scale=["#A74747", "#242D34", "#D99B32"],
            color_continuous_midpoint=0,
            labels={"x": "Profit margin", "y": "Save rate", "color": "Expected net profit (£)"},
        )
        fig.update_layout(title="Expected net profit sensitivity matrix")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart_style(fig, 390), use_container_width=True, config={"displayModeBar": False})
        show_table(current, height=260)
    else:
        empty_state("Sensitivity analysis report unavailable.")

    st.caption("SHAP measures model contribution, not causality. PSI indicates distribution movement, not automatic model failure. Sensitivity depends on assumed save rate, margin and contact cost.")


# ============================================================
# PAGE 6 — BUSINESS DECISION REPORT
# ============================================================

def page_report():
    st.subheader("Business Decision Report")
    st.caption("A concise, evidence-linked summary for an executive or interview reviewer.")

    rfm = DATA["rfm"]
    snapshots = DATA["snapshots"]
    metrics = DATA["metrics"]
    budget = DATA["budget"]
    boot = DATA["bootstrap"]
    drift = DATA["drift"]

    snap = snapshots[snapshots["Cutoff_Date"] == cutoff] if not snapshots.empty else pd.DataFrame()
    current_metrics = metrics[metrics["Test_Cutoff"] == cutoff] if not metrics.empty else pd.DataFrame()
    current_budget = budget[budget["Test_Cutoff"] == cutoff] if not budget.empty else pd.DataFrame()

    section("01 / EXECUTIVE SUMMARY")
    if not snap.empty:
        st.markdown(f'<div class="cri-insight">The {cutoff} evaluation cohort contains <b>{len(snap):,}</b> customers with an observed 90-day churn rate of <b>{snap["Churn"].mean():.1%}</b>.</div>', unsafe_allow_html=True)
    if not current_metrics.empty:
        best = current_metrics.loc[current_metrics["PR_AUC"].idxmax()]
        st.markdown(f'<div class="cri-insight"><b>Predictive result:</b> {escape(str(best["Model"]))} delivered the highest PR-AUC of <b>{best["PR_AUC"]:.4f}</b> for this cutoff.</div>', unsafe_allow_html=True)
    if not current_budget.empty:
        best_policy = current_budget.loc[current_budget["Expected_Net_Profit"].idxmax()]
        st.markdown(f'<div class="cri-insight"><b>Economic result:</b> {escape(str(best_policy["Policy"]))} produced the highest expected net profit of <b>{money(best_policy["Expected_Net_Profit"], 2)}</b> under the project assumptions.</div>', unsafe_allow_html=True)

    section("02 / BACKTEST COMPARISON")
    if not metrics.empty:
        show_table(metrics.sort_values(["Test_Cutoff", "PR_AUC"], ascending=[True, False]), height=260)
    if not budget.empty:
        show_table(budget.sort_values(["Test_Cutoff", "Expected_Net_Profit"], ascending=[True, False]), height=260)

    section("03 / UNCERTAINTY & MONITORING")
    if not boot.empty:
        show_table(boot, height=180)
    if not drift.empty:
        show_table(drift, height=280)

    section("04 / METHODOLOGY & LIMITATIONS")
    st.markdown(
        """
        - Churn is defined using a historical feature window and a future 90-day label window.
        - Model evaluation uses chronological cutoffs; training labels must have matured before each test cutoff.
        - PR-AUC is emphasized because churn targeting is a ranking problem and class balance can vary by cutoff.
        - Expected retention profit is calculated from predicted churn probability, assumed save rate, assumed margin, expected spend and contact cost.
        - The retention scenario is not a causal estimate. No randomized campaign outcomes are available in this dataset.
        - Bootstrap intervals resample the fixed test cohort and do not include model retraining uncertainty.
        - SHAP values describe model behaviour, not causal drivers of customer churn.
        - PSI measures feature distribution change; the observed tenure shift should be interpreted in light of the time composition of the reference sample.
        """
    )

    st.download_button(
        "Download executive report tables (CSV)",
        data=pd.concat([
            metrics.assign(Report_Table="Model metrics") if not metrics.empty else pd.DataFrame(),
            budget.assign(Report_Table="Retention economics") if not budget.empty else pd.DataFrame(),
        ], ignore_index=True, sort=False).to_csv(index=False).encode("utf-8"),
        file_name=f"cri_executive_report_{cutoff}.csv",
        mime="text/csv",
    )


# ------------------------- ROUTER -------------------------

ROUTES = {
    "Executive Overview": page_executive,
    "Model Intelligence": page_models,
    "Retention Strategy Lab": page_retention,
    "Customer 360": page_customer,
    "Risk & Explainability": page_risk,
    "Business Decision Report": page_report,
}

ROUTES[page]()

st.divider()
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;
                color:#7F8B95;font-size:.68rem;
                font-family:'IBM Plex Mono',monospace;">
      <span>CRI / CUSTOMER RETENTION INTELLIGENCE</span>
      <span>UCI ONLINE RETAIL II · GBP</span>
      <span>HISTORICAL DECISION-SUPPORT ENVIRONMENT</span>
    </div>
    """,
    unsafe_allow_html=True,
)
