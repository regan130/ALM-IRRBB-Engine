import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Pastikan root proyek berada di sys.path agar impor modul app.* selalu berhasil
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.yield_curve import generate_shock_curves
from app.behavioral_models import fit_behavioral_models
from app.balance_sheet import map_balance_sheet_to_buckets, compute_repricing_gap
from app.irrbb_engine import (
    SCENARIO_COLUMNS,
    compute_duration_metrics,
    compute_irrbb_scenarios,
    compute_lcr_stress,
    recommend_irs_notional,
)

# ---------------------------------------------------------------------------
# Konfigurasi Halaman (Tanpa Emoji — Menggunakan Material Icon)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ALM & IRRBB Engine — ALCO Executive Dashboard",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_processed_data() -> dict:
    """Memuat seluruh dataset hasil Tahap 1 dari data/processed/."""
    data_dir = ROOT_DIR / "data" / "processed"
    curve_df = pd.read_parquet(data_dir / "current_sbn_curve.parquet")
    hist_df = pd.read_parquet(data_dir / "historical_macro_behavioral.parquet")
    pos_df = pd.read_parquet(data_dir / "banking_book_positions_oct2026.parquet")
    meta = pd.read_parquet(data_dir / "bank_capital_meta.parquet").iloc[0].to_dict()

    shock_curves_df, nss_params = generate_shock_curves(curve_df)
    behav_params = fit_behavioral_models(hist_df)

    return {
        "curve_df": curve_df,
        "hist_df": hist_df,
        "pos_df": pos_df,
        "meta": meta,
        "shock_curves_df": shock_curves_df,
        "nss_params": nss_params,
        "behav_params": behav_params,
    }


data = load_processed_data()
curve_df = data["curve_df"]
hist_df = data["hist_df"]
pos_df = data["pos_df"]
meta = data["meta"]
shock_curves_df = data["shock_curves_df"]
nss_params = data["nss_params"]
behav_params = data["behav_params"]

default_core_casa_pct = round(behav_params["core_casa_ratio"] * 100.0, 1)
default_cpr_pct = round(float(hist_df["cpr_annual_pct"].iloc[-1]), 1)

# ---------------------------------------------------------------------------
# Sidebar Kontrol Simulasi ALCO & Theme Switcher (Light / Dark)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon"><i class="ri-equalizer-line"></i></div>
            <div>
                <div class="sidebar-brand-title">ALCO Control Panel</div>
                <div class="sidebar-brand-sub">ALM-IRRBB Interactive Engine</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    theme_mode = st.radio(
        "Appearance Mode",
        options=["Light", "Dark"],
        index=0,
        horizontal=True,
        help="Pilih mode tampilan Claymorphism terang (Light) atau gelap (Dark).",
    )

    st.divider()
    st.markdown("##### :material/psychology: 1. Behavioral Assumptions")
    core_casa_pct = st.slider(
        "Core CASA Ratio (%)",
        min_value=40.0,
        max_value=85.0,
        value=default_core_casa_pct,
        step=0.5,
        help="Proporsi giro & tabungan (CASA) yang stabil (sticky) dan dialokasikan ke tenor menengah.",
    )
    cpr_pct = st.slider(
        "Annual Prepayment Rate / CPR (%)",
        min_value=1.5,
        max_value=18.0,
        value=default_cpr_pct,
        step=0.5,
        help="Tingkat pelunasan dipercepat tahunan pada portofolio kredit ritel/KPR.",
    )

    st.divider()
    st.markdown("##### :material/swap_horiz: 2. Interest Rate Swap (IRS) Hedging")
    irs_notional_tn = st.slider(
        "Notional Pay-Fixed IRS (Rp Triliun)",
        min_value=0.0,
        max_value=400.0,
        value=0.0,
        step=10.0,
        help="Nilai nosional kontrak Pay-Fixed / Receive-Floating IRS untuk memangkas Duration Gap.",
    )
    irs_tenor_years = st.slider(
        "Tenor IRS (Tahun)",
        min_value=2,
        max_value=10,
        value=5,
        step=1,
    )

    st.divider()
    st.markdown("##### :material/bolt: 3. Macro & Liquidity Stress Test")
    extra_bi_shock_bps = st.slider(
        "Shock Tambahan BI-Rate (bps)",
        min_value=-200,
        max_value=300,
        value=0,
        step=25,
        help="Pergeseran paralel tambahan terhadap kurva suku bunga dan valuasi SBN HQLA.",
    )
    runoff_multiplier = st.slider(
        "Deposit Run-Off Stress Multiplier",
        min_value=1.0,
        max_value=3.0,
        value=1.0,
        step=0.1,
        help="Pengali tingkat penarikan DPK 30 hari pada skenario krisis likuiditas.",
    )

    st.divider()
    st.markdown(
        f"""
        <div class="sidebar-meta-card">
            <div class="meta-row"><i class="ri-building-2-line"></i> <span><b>Entitas:</b> {meta['bank_reference']}</span></div>
            <div class="meta-row"><i class="ri-calendar-check-line"></i> <span><b>Neraca:</b> {meta['as_of_date']} | <b>SBN:</b> {meta['yield_curve_date']}</span></div>
            <div class="meta-row"><i class="ri-funds-box-line"></i> <span><b>Tier 1 Capital:</b> Rp {meta['tier1_capital_bn']:,.2f} M</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Definisi Palet Warna Claymorphism (Light & Dark Mode)
# ---------------------------------------------------------------------------
THEMES = {
    "Light": {
        "app_bg": "#EDF2FA",
        "sidebar_bg": "#E3EBF7",
        "surface": "#F8FAFF",
        "surface_alt": "#FFFFFF",
        "text_primary": "#182235",
        "text_secondary": "#4E5D78",
        "border": "rgba(255, 255, 255, 0.85)",
        "shadow_outer": "10px 16px 32px rgba(133, 152, 189, 0.28)",
        "shadow_inset": "inset 0 4px 8px rgba(255, 255, 255, 0.92), inset 0 -6px 12px rgba(133, 152, 189, 0.16)",
        "shadow_hover": "14px 22px 42px rgba(133, 152, 189, 0.36)",
        "tab_bg": "#E2E9F6",
        "tab_active_bg": "#5A67FF",
        "tab_active_text": "#FFFFFF",
        "pill_bg": "#E7ECFF",
        "pill_text": "#3544CC",
        "grid_color": "rgba(24, 34, 53, 0.10)",
        "zero_line": "rgba(24, 34, 53, 0.30)",
        "baseline_line": "#1E2A4A",
        "hero_grad": "linear-gradient(135deg, #5468FF 0%, #7C5CFF 55%, #9B5DE5 100%)",
        "hero_shadow": "0 20px 40px rgba(90, 103, 255, 0.34), inset 0 -6px 14px rgba(18, 22, 68, 0.20), inset 0 4px 10px rgba(255, 255, 255, 0.28)",
    },
    "Dark": {
        "app_bg": "#111625",
        "sidebar_bg": "#161D30",
        "surface": "#1C253B",
        "surface_alt": "#202A44",
        "text_primary": "#F2F6FF",
        "text_secondary": "#A3B1CF",
        "border": "rgba(255, 255, 255, 0.08)",
        "shadow_outer": "0 18px 36px rgba(4, 7, 16, 0.58)",
        "shadow_inset": "inset 0 3px 6px rgba(255, 255, 255, 0.07), inset 0 -6px 12px rgba(4, 7, 16, 0.45)",
        "shadow_hover": "0 24px 48px rgba(4, 7, 16, 0.72)",
        "tab_bg": "#1A2237",
        "tab_active_bg": "#6370FF",
        "tab_active_text": "#FFFFFF",
        "pill_bg": "rgba(99, 112, 255, 0.22)",
        "pill_text": "#B7C2FF",
        "grid_color": "rgba(242, 246, 255, 0.10)",
        "zero_line": "rgba(242, 246, 255, 0.32)",
        "baseline_line": "#F2F6FF",
        "hero_grad": "linear-gradient(135deg, #4353E8 0%, #6B4EE6 55%, #8A49D6 100%)",
        "hero_shadow": "0 20px 42px rgba(67, 83, 232, 0.38), inset 0 -6px 14px rgba(8, 10, 32, 0.38), inset 0 4px 10px rgba(255, 255, 255, 0.18)",
    },
}

T = THEMES[theme_mode]

# ---------------------------------------------------------------------------
# Injeksi Icon CDN (Remix Icon), Google Font, & Claymorphism CSS via st.html
# ---------------------------------------------------------------------------
clay_css = f"""
<link href="https://cdn.jsdelivr.net/npm/remixicon@4.6.0/fonts/remixicon.css" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stApp {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}
.stApp {{
    background-color: {T['app_bg']} !important;
    color: {T['text_primary']} !important;
}}
header[data-testid="stHeader"] {{
    background-color: transparent !important;
}}
section[data-testid="stSidebar"] {{
    background-color: {T['sidebar_bg']} !important;
    border-right: 1px solid {T['border']} !important;
}}
section[data-testid="stSidebar"] * {{
    color: {T['text_primary']};
}}
h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {{
    color: {T['text_primary']};
}}
.stCaption, small {{
    color: {T['text_secondary']} !important;
}}
.sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    background: {T['surface']};
    padding: 14px 16px;
    border-radius: 22px;
    margin-bottom: 14px;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']};
}}
.sidebar-brand-icon {{
    width: 42px;
    height: 42px;
    border-radius: 14px;
    background: linear-gradient(135deg, #5468FF, #8B5CF6);
    color: #FFFFFF !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    box-shadow: 0 8px 16px rgba(84, 104, 255, 0.35), inset 0 -3px 6px rgba(0,0,0,0.18);
}}
.sidebar-brand-icon i {{
    color: #FFFFFF !important;
}}
.sidebar-brand-title {{
    font-weight: 800;
    font-size: 0.98rem;
    color: {T['text_primary']} !important;
    line-height: 1.2;
}}
.sidebar-brand-sub {{
    font-size: 0.76rem;
    color: {T['text_secondary']} !important;
    margin-top: 2px;
}}
.sidebar-meta-card {{
    background: {T['surface']};
    padding: 14px 16px;
    border-radius: 20px;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']};
    font-size: 0.80rem;
    line-height: 1.55;
}}
.meta-row {{
    display: flex;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 6px;
    color: {T['text_secondary']} !important;
}}
.meta-row:last-child {{
    margin-bottom: 0;
}}
.meta-row i {{
    color: #5A67FF !important;
    font-size: 0.95rem;
    margin-top: 2px;
}}
.clay-hero {{
    background: {T['hero_grad']};
    border-radius: 28px;
    padding: 26px 32px;
    color: #FFFFFF !important;
    box-shadow: {T['hero_shadow']};
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    transition: transform 0.28s ease, box-shadow 0.28s ease;
}}
.clay-hero:hover {{
    transform: translateY(-3px);
}}
.clay-hero-left {{
    display: flex;
    align-items: center;
    gap: 18px;
}}
.clay-hero-icon {{
    width: 58px;
    height: 58px;
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.85rem;
    color: #FFFFFF !important;
    box-shadow: inset 0 3px 6px rgba(255,255,255,0.35), inset 0 -4px 8px rgba(0,0,0,0.16);
    flex-shrink: 0;
}}
.clay-hero h1 {{
    margin: 0;
    font-size: 1.65rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.3px;
}}
.clay-hero p {{
    margin: 5px 0 0 0;
    font-size: 0.90rem;
    color: rgba(255, 255, 255, 0.88) !important;
}}
.clay-hero-badge {{
    background: rgba(255, 255, 255, 0.20);
    color: #FFFFFF !important;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 0.80rem;
    font-weight: 700;
    white-space: nowrap;
    box-shadow: inset 0 2px 4px rgba(255,255,255,0.30), inset 0 -3px 6px rgba(0,0,0,0.14);
    display: flex;
    align-items: center;
    gap: 6px;
}}
.clay-kpi {{
    border-radius: 28px;
    padding: 22px 24px;
    color: #FFFFFF !important;
    transform: translateZ(0);
    transition: all 0.3s cubic-bezier(0.22, 1, 0.36, 1);
    min-height: 174px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 10px;
}}
.clay-kpi:hover {{
    transform: translateY(-6px);
}}
.clay-kpi-coral {{
    background: linear-gradient(145deg, #FF7676 0%, #EE5253 100%);
    box-shadow: 0 18px 34px rgba(238, 82, 83, 0.36), inset 0 4px 8px rgba(255, 255, 255, 0.30), inset 0 -6px 12px rgba(130, 18, 22, 0.22);
}}
.clay-kpi-coral:hover {{
    box-shadow: 0 26px 46px rgba(238, 82, 83, 0.46), inset 0 4px 8px rgba(255, 255, 255, 0.32), inset 0 -6px 12px rgba(130, 18, 22, 0.22);
}}
.clay-kpi-emerald {{
    background: linear-gradient(145deg, #2AD19E 0%, #10A37F 100%);
    box-shadow: 0 18px 34px rgba(16, 163, 127, 0.34), inset 0 4px 8px rgba(255, 255, 255, 0.30), inset 0 -6px 12px rgba(6, 78, 59, 0.22);
}}
.clay-kpi-emerald:hover {{
    box-shadow: 0 26px 46px rgba(16, 163, 127, 0.44), inset 0 4px 8px rgba(255, 255, 255, 0.32), inset 0 -6px 12px rgba(6, 78, 59, 0.22);
}}
.clay-kpi-indigo {{
    background: linear-gradient(145deg, #6478FF 0%, #4854E8 100%);
    box-shadow: 0 18px 34px rgba(72, 84, 232, 0.36), inset 0 4px 8px rgba(255, 255, 255, 0.30), inset 0 -6px 12px rgba(22, 27, 108, 0.24);
}}
.clay-kpi-indigo:hover {{
    box-shadow: 0 26px 46px rgba(72, 84, 232, 0.46), inset 0 4px 8px rgba(255, 255, 255, 0.32), inset 0 -6px 12px rgba(22, 27, 108, 0.24);
}}
.clay-kpi-amber {{
    background: linear-gradient(145deg, #FFB142 0%, #F28B1D 100%);
    box-shadow: 0 18px 34px rgba(242, 139, 29, 0.34), inset 0 4px 8px rgba(255, 255, 255, 0.32), inset 0 -6px 12px rgba(128, 62, 4, 0.22);
}}
.clay-kpi-amber:hover {{
    box-shadow: 0 26px 46px rgba(242, 139, 29, 0.45), inset 0 4px 8px rgba(255, 255, 255, 0.34), inset 0 -6px 12px rgba(128, 62, 4, 0.22);
}}
.clay-kpi-sky {{
    background: linear-gradient(145deg, #38BDF8 0%, #0284C7 100%);
    box-shadow: 0 18px 34px rgba(2, 132, 199, 0.34), inset 0 4px 8px rgba(255, 255, 255, 0.32), inset 0 -6px 12px rgba(7, 57, 94, 0.22);
}}
.clay-kpi-sky:hover {{
    box-shadow: 0 26px 46px rgba(2, 132, 199, 0.45), inset 0 4px 8px rgba(255, 255, 255, 0.34), inset 0 -6px 12px rgba(7, 57, 94, 0.22);
}}
.clay-kpi-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}}
.clay-kpi-label {{
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    color: rgba(255, 255, 255, 0.90) !important;
}}
.clay-kpi-icon {{
    width: 38px;
    height: 38px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    color: #FFFFFF !important;
    box-shadow: inset 0 2px 4px rgba(255,255,255,0.35), inset 0 -3px 6px rgba(0,0,0,0.14);
    flex-shrink: 0;
}}
.clay-kpi-value {{
    font-size: 1.85rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.5px;
    margin: 8px 0 4px 0;
    line-height: 1.15;
}}
.clay-kpi-footer {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 6px;
}}
.clay-kpi-pill {{
    background: rgba(255, 255, 255, 0.22);
    color: #FFFFFF !important;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    box-shadow: inset 0 1px 3px rgba(255,255,255,0.28);
}}
.clay-kpi-sub {{
    font-size: 0.76rem;
    color: rgba(255, 255, 255, 0.88) !important;
    font-weight: 500;
}}
.clay-surface {{
    background: {T['surface']};
    border-radius: 26px;
    padding: 22px 26px;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']};
    margin-bottom: 18px;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.clay-section-title {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.15rem;
    font-weight: 800;
    color: {T['text_primary']} !important;
    margin: 6px 0 14px 0;
}}
.clay-section-title i {{
    width: 34px;
    height: 34px;
    border-radius: 12px;
    background: {T['pill_bg']};
    color: {T['pill_text']} !important;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.05rem;
    box-shadow: inset 0 -2px 5px rgba(0,0,0,0.08);
}}
.clay-alco-memo {{
    background: {T['surface_alt']};
    color: {T['text_primary']} !important;
    border-radius: 28px;
    padding: 26px 30px;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']};
    border-left: 7px solid #5A67FF;
    line-height: 1.72;
    font-size: 0.94rem;
    margin-top: 8px;
}}
.clay-alco-memo * {{
    color: {T['text_primary']};
}}
.clay-alco-memo .memo-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    padding-bottom: 14px;
    margin-bottom: 16px;
    border-bottom: 1px dashed {T['zero_line']};
    font-size: 0.85rem;
    color: {T['text_secondary']} !important;
}}
.clay-alco-memo .memo-meta span {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: {T['text_secondary']} !important;
}}
.clay-alco-memo .memo-meta i {{
    color: #5A67FF !important;
}}
.clay-alco-memo .memo-item {{
    margin-bottom: 14px;
}}
.clay-alco-memo .memo-item:last-child {{
    margin-bottom: 0;
}}
.clay-alco-memo .memo-heading {{
    font-weight: 800;
    font-size: 0.96rem;
    color: {T['text_primary']} !important;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
}}
.clay-alco-memo .memo-heading i {{
    color: #5A67FF !important;
}}
.clay-pill {{
    background: {T['pill_bg']} !important;
    color: {T['pill_text']} !important;
    padding: 2px 9px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.88em;
    display: inline-block;
}}
.clay-pill-pass {{
    background: rgba(16, 163, 127, 0.16) !important;
    color: #10A37F !important;
    padding: 2px 10px;
    border-radius: 10px;
    font-weight: 800;
    font-size: 0.86em;
    display: inline-block;
}}
.clay-pill-breach {{
    background: rgba(238, 82, 83, 0.18) !important;
    color: #EE5253 !important;
    padding: 2px 10px;
    border-radius: 10px;
    font-weight: 800;
    font-size: 0.86em;
    display: inline-block;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 10px;
    background: {T['tab_bg']};
    padding: 8px;
    border-radius: 22px;
    box-shadow: inset 0 3px 8px rgba(0, 0, 0, 0.08);
    margin-bottom: 18px;
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 16px !important;
    padding: 10px 18px !important;
    font-weight: 700 !important;
    color: {T['text_secondary']} !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.25s ease !important;
}}
.stTabs [aria-selected="true"] {{
    background: {T['tab_active_bg']} !important;
    color: {T['tab_active_text']} !important;
    box-shadow: 0 8px 18px rgba(90, 103, 255, 0.35), inset 0 -3px 6px rgba(0, 0, 0, 0.16) !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
    display: none !important;
}}
div[data-testid="stAlert"] {{
    background: {T['surface']} !important;
    color: {T['text_primary']} !important;
    border-radius: 20px !important;
    border: none !important;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']} !important;
}}
div[data-testid="stExpander"] {{
    background: {T['surface']} !important;
    border-radius: 20px !important;
    border: none !important;
    box-shadow: {T['shadow_outer']}, {T['shadow_inset']} !important;
}}
</style>
"""
st.html(clay_css)


def apply_clay_plotly_layout(fig: go.Figure, title: str, height: int = 440, **kwargs) -> go.Figure:
    """Menerapkan tema Plotly transparan dan kontras tinggi sesuai mode Light / Dark."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=T["text_primary"], family="Plus Jakarta Sans, sans-serif"),
            x=0.01,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=T["text_primary"], family="Plus Jakarta Sans, sans-serif", size=12),
        height=height,
        hoverlabel=dict(
            bgcolor=T["surface_alt"],
            font_color=T["text_primary"],
            bordercolor="#5A67FF",
        ),
        **kwargs,
    )
    fig.update_xaxes(
        gridcolor=T["grid_color"],
        zerolinecolor=T["zero_line"],
        tickfont=dict(color=T["text_secondary"]),
        title_font=dict(color=T["text_primary"]),
    )
    fig.update_yaxes(
        gridcolor=T["grid_color"],
        zerolinecolor=T["zero_line"],
        tickfont=dict(color=T["text_secondary"]),
        title_font=dict(color=T["text_primary"]),
    )
    return fig


# ---------------------------------------------------------------------------
# Eksekusi Mesin Kalkulasi Real-Time
# ---------------------------------------------------------------------------
core_casa_ratio = core_casa_pct / 100.0
irs_notional_bn = irs_notional_tn * 1_000.0

mapped_bs = map_balance_sheet_to_buckets(
    pos_df=pos_df,
    core_casa_ratio=core_casa_ratio,
    cpr_annual_pct=cpr_pct,
)
gap_df = compute_repricing_gap(mapped_bs)

dur_metrics = compute_duration_metrics(
    mapped_bs=mapped_bs,
    shock_curves_df=shock_curves_df,
    irs_notional_bn=irs_notional_bn,
    irs_tenor_years=float(irs_tenor_years),
)

irrbb_df = compute_irrbb_scenarios(
    mapped_bs=mapped_bs,
    shock_curves_df=shock_curves_df,
    behav_params=behav_params,
    meta=meta,
    irs_notional_bn=irs_notional_bn,
    irs_tenor_years=float(irs_tenor_years),
    extra_bi_shock_bps=float(extra_bi_shock_bps),
)

lcr_res = compute_lcr_stress(
    pos_df=pos_df,
    mapped_bs=mapped_bs,
    meta=meta,
    core_casa_ratio=core_casa_ratio,
    sbn_duration_y=dur_metrics["duration_sbn_y"],
    extra_bi_shock_bps=float(extra_bi_shock_bps),
    runoff_multiplier=float(runoff_multiplier),
)

rec_hedge = recommend_irs_notional(
    mapped_bs=mapped_bs,
    shock_curves_df=shock_curves_df,
    behav_params=behav_params,
    meta=meta,
    irs_tenor_years=float(irs_tenor_years),
    target_max_loss_pct=12.0,
    extra_bi_shock_bps=float(extra_bi_shock_bps),
)

# ---------------------------------------------------------------------------
# Hero Header (Claymorphism)
# ---------------------------------------------------------------------------
mode_icon = "ri-sun-line" if theme_mode == "Light" else "ri-moon-clear-line"
st.markdown(
    f"""
    <div class="clay-hero">
        <div class="clay-hero-left">
            <div class="clay-hero-icon"><i class="ri-bank-line"></i></div>
            <div>
                <h1>ALM & IRRBB Engine — ALCO Executive Dashboard</h1>
                <p>Basel III / SEOJK IRRBB Stress Testing, Liquidity Coverage Ratio (LCR) & IRS Hedging Simulator | {meta['bank_reference']}</p>
            </div>
        </div>
        <div class="clay-hero-badge">
            <i class="{mode_icon}"></i> {theme_mode} Clay Theme
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 4 KPI Utama (Vibrant 3D Claymorphism Cards)
# ---------------------------------------------------------------------------
worst_eve_unhedged_pct = float(irrbb_df["Delta_EVE_Pct_Tier1_Unhedged"].min())
worst_eve_hedged_pct = float(irrbb_df["Delta_EVE_Pct_Tier1_Hedged"].min())
worst_eve_scen = str(irrbb_df.loc[irrbb_df["Delta_EVE_Pct_Tier1_Hedged"].idxmin(), "Scenario"])
eve_ojk_ok = abs(min(0.0, worst_eve_hedged_pct)) <= float(meta["ojk_eve_limit_pct"])

worst_nii_hedged_bn = float(irrbb_df["Delta_NII_Hedged_bn"].min())
worst_nii_hedged_pct = float(irrbb_df["Delta_NII_Pct_Hedged"].min())
worst_nii_scen = str(irrbb_df.loc[irrbb_df["Delta_NII_Hedged_bn"].idxmin(), "Scenario"])

d_gap_unhedged = dur_metrics["duration_gap_unhedged_y"]
d_gap_hedged = dur_metrics["duration_gap_hedged_y"]
lcr_ok = lcr_res["lcr_compliant"]

k1, k2, k3, k4 = st.columns(4)

with k1:
    eve_card_cls = "clay-kpi-emerald" if eve_ojk_ok else "clay-kpi-coral"
    eve_status_icon = "ri-checkbox-circle-line" if eve_ojk_ok else "ri-error-warning-line"
    eve_status_lbl = "COMPLIANT <= 15% OJK" if eve_ojk_ok else "BREACH > 15% OJK"
    eve_sub = (
        f"{worst_eve_hedged_pct - worst_eve_unhedged_pct:+.2f}% vs Unhedged"
        if irs_notional_tn > 0
        else worst_eve_scen
    )
    st.markdown(
        f"""
        <div class="clay-kpi {eve_card_cls}">
            <div class="clay-kpi-top">
                <span class="clay-kpi-label">Worst-Case ΔEVE (% Tier 1)</span>
                <span class="clay-kpi-icon"><i class="ri-shield-flash-line"></i></span>
            </div>
            <div class="clay-kpi-value">{worst_eve_hedged_pct:+.2f}%</div>
            <div class="clay-kpi-footer">
                <span class="clay-kpi-pill"><i class="{eve_status_icon}"></i> {eve_status_lbl}</span>
                <span class="clay-kpi-sub">{eve_sub}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="clay-kpi clay-kpi-indigo">
            <div class="clay-kpi-top">
                <span class="clay-kpi-label">Worst-Case ΔNII (12 Bulan)</span>
                <span class="clay-kpi-icon"><i class="ri-line-chart-line"></i></span>
            </div>
            <div class="clay-kpi-value">Rp {worst_nii_hedged_bn / 1_000:+.2f} T</div>
            <div class="clay-kpi-footer">
                <span class="clay-kpi-pill"><i class="ri-percent-line"></i> {worst_nii_hedged_pct:+.2f}% NII</span>
                <span class="clay-kpi-sub">{worst_nii_scen}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    dur_pill = (
        f"IRS Shift {d_gap_hedged - d_gap_unhedged:+.2f} Thn"
        if irs_notional_tn > 0
        else f"DA {dur_metrics['duration_assets_y']:.2f} | DL {dur_metrics['duration_liabilities_y']:.2f}"
    )
    st.markdown(
        f"""
        <div class="clay-kpi clay-kpi-amber">
            <div class="clay-kpi-top">
                <span class="clay-kpi-label">Leverage Duration Gap</span>
                <span class="clay-kpi-icon"><i class="ri-scales-3-line"></i></span>
            </div>
            <div class="clay-kpi-value">{d_gap_hedged:+.2f} Thn</div>
            <div class="clay-kpi-footer">
                <span class="clay-kpi-pill"><i class="ri-timer-line"></i> {dur_pill}</span>
                <span class="clay-kpi-sub">L/A: {dur_metrics['leverage_ratio'] * 100:.1f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k4:
    lcr_card_cls = "clay-kpi-sky" if lcr_ok else "clay-kpi-coral"
    lcr_status_icon = "ri-checkbox-circle-line" if lcr_ok else "ri-alert-line"
    lcr_status_lbl = "COMPLIANT >= 100% OJK" if lcr_ok else "BREACH < 100% OJK"
    st.markdown(
        f"""
        <div class="clay-kpi {lcr_card_cls}">
            <div class="clay-kpi-top">
                <span class="clay-kpi-label">Stressed LCR (30-Day)</span>
                <span class="clay-kpi-icon"><i class="ri-drop-line"></i></span>
            </div>
            <div class="clay-kpi-value">{lcr_res['lcr_pct']:.1f}%</div>
            <div class="clay-kpi-footer">
                <span class="clay-kpi-pill"><i class="{lcr_status_icon}"></i> {lcr_status_lbl}</span>
                <span class="clay-kpi-sub">HQLA: Rp {lcr_res['total_hqla_bn'] / 1_000:.1f} T</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4 Tab Analisis Utama (Menggunakan Material Symbols — Tanpa Emoji)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    ":material/show_chart: 1. Yield Curve & 6 Skenario Basel III",
    ":material/bar_chart: 2. Repricing Gap & Behavioral Insights",
    ":material/verified_user: 3. IRRBB Stress Matrix (ΔEVE & ΔNII)",
    ":material/water_drop: 4. Liquidity Risk (LCR) & Executive ALCO Memo",
])

# ===========================================================================
# TAB 1: YIELD CURVE & 6 SKENARIO BASEL III
# ===========================================================================
with tab1:
    st.markdown(
        '<div class="clay-section-title"><i class="ri-pulse-line"></i> Kurva Imbal Hasil SBN (Nelson-Siegel-Svensson) & 6 Skenario Shock SEOJK IRRBB</div>',
        unsafe_allow_html=True,
    )

    col_chart, col_params = st.columns([2.4, 1.0])

    with col_chart:
        fig_yc = go.Figure()

        fig_yc.add_trace(
            go.Scatter(
                x=shock_curves_df["tenor_years"],
                y=shock_curves_df["Baseline"] + extra_bi_shock_bps / 100.0,
                mode="lines+markers",
                name="Baseline (NSS)",
                line=dict(color=T["baseline_line"], width=3.5),
                marker=dict(size=6),
            )
        )

        fig_yc.add_trace(
            go.Scatter(
                x=curve_df["tenor_years"],
                y=curve_df["market_yield_pct"],
                mode="markers",
                name="Market SBN Actual",
                marker=dict(color="#FF9F43", size=9, symbol="diamond"),
            )
        )

        palette = ["#FF6B6B", "#1DD1A1", "#A55EEA", "#45AAF2", "#FD9644", "#26DE81"]
        for scen, color in zip(SCENARIO_COLUMNS, palette):
            fig_yc.add_trace(
                go.Scatter(
                    x=shock_curves_df["tenor_years"],
                    y=np.maximum(0.0, shock_curves_df[scen] + extra_bi_shock_bps / 100.0),
                    mode="lines",
                    name=scen,
                    line=dict(color=color, width=2.2, dash="dot"),
                )
            )

        apply_clay_plotly_layout(
            fig_yc,
            title=f"Zero-Coupon Yield Curve & Regulatory Shocks (As of {meta['yield_curve_date']})",
            height=470,
            xaxis_title="Tenor (Tahun)",
            yaxis_title="Yield (% p.a.)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
            margin=dict(l=40, r=20, t=50, b=85),
        )
        st.plotly_chart(fig_yc, width="stretch")

    with col_params:
        st.markdown(
            '<div class="clay-section-title"><i class="ri-function-line"></i> Parameter Kalibrasi NSS</div>',
            unsafe_allow_html=True,
        )
        nss_df = pd.DataFrame({
            "Parameter": [
                "β0 (Level Jangka Panjang)",
                "β1 (Slope Jangka Pendek)",
                "β2 (Curvature 1)",
                "β3 (Curvature 2)",
                "λ1 (Decay Factor 1)",
                "λ2 (Decay Factor 2)",
            ],
            "Nilai": [round(float(x), 6) for x in nss_params],
        })
        st.dataframe(nss_df, hide_index=True, width="stretch")

        swap_note = (
            f"Par Swap Rate ({irs_tenor_years}Y IRS): <b>{dur_metrics['irs_par_rate_pct']:.2f}%</b>"
            if irs_notional_tn > 0
            else "Kurva dikalibrasi terhadap 17 titik tenor riil (ON s.d. 30Y) dan diproyeksikan ke <b>19 IRRBB time buckets</b>."
        )
        st.markdown(
            f"""
            <div class="clay-surface" style="padding: 16px 18px; margin-top: 12px; font-size: 0.86rem;">
                <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:6px;">
                    <i class="ri-information-line" style="color:#5A67FF; font-size:1.1rem;"></i> Ringkasan Kalibrasi
                </div>
                Shock Tambahan BI-Rate Aktif: <span class="clay-pill">{extra_bi_shock_bps:+d} bps</span><br>
                <div style="margin-top:6px; color:{T['text_secondary']};">{swap_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Lihat Tabel Lengkap 19 IRRBB Time Buckets & 6 Skenario Shock (%)", icon=":material/table_chart:", expanded=False):
        display_shocks = shock_curves_df.copy()
        num_cols = ["Baseline"] + SCENARIO_COLUMNS
        for c in num_cols:
            display_shocks[c] = np.maximum(0.0, display_shocks[c] + extra_bi_shock_bps / 100.0).round(3)
        display_shocks["tenor_years"] = display_shocks["tenor_years"].round(4)
        st.dataframe(display_shocks, hide_index=True, width="stretch")

# ===========================================================================
# TAB 2: REPRICING GAP & BEHAVIORAL INSIGHTS
# ===========================================================================
with tab2:
    st.markdown(
        '<div class="clay-section-title"><i class="ri-bar-chart-grouped-line"></i> Repricing Gap Ladder (19 Time Buckets) & Pemodelan Perilaku Ekonometrika</div>',
        unsafe_allow_html=True,
    )

    fig_gap = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = ["#1DD1A1" if v >= 0 else "#FF6B6B" for v in gap_df["Periodic_Gap_bn"]]

    fig_gap.add_trace(
        go.Bar(
            x=gap_df["bucket"],
            y=gap_df["Periodic_Gap_bn"] / 1_000.0,
            name="Periodic Gap (Rp Triliun)",
            marker_color=bar_colors,
            opacity=0.90,
        ),
        secondary_y=False,
    )
    fig_gap.add_trace(
        go.Scatter(
            x=gap_df["bucket"],
            y=gap_df["Cumulative_Gap_bn"] / 1_000.0,
            name="Cumulative Gap (Rp Triliun)",
            mode="lines+markers",
            line=dict(color="#5A67FF", width=3.2),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )
    fig_gap.add_hline(y=0, line_dash="dash", line_color=T["zero_line"])
    apply_clay_plotly_layout(
        fig_gap,
        title="Profil Repricing Gap (RSA - RSL) & Cumulative Gap per Time Bucket",
        height=440,
        xaxis_title="IRRBB Repricing Bucket",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig_gap.update_yaxes(title_text="Periodic Gap (Rp Triliun)", secondary_y=False)
    fig_gap.update_yaxes(title_text="Cumulative Gap (Rp Triliun)", secondary_y=True)
    st.plotly_chart(fig_gap, width="stretch")

    c_bs, c_beh = st.columns([1.25, 1.0])

    with c_bs:
        st.markdown(
            '<div class="clay-section-title"><i class="ri-file-list-3-line"></i> Komposisi Neraca Banking Book BRI (31 Oktober 2026)</div>',
            unsafe_allow_html=True,
        )
        pos_disp = pos_df.copy()
        pos_disp["nominal_tn"] = (pos_disp["nominal_bn"] / 1_000.0).round(2)
        st.dataframe(
            pos_disp[["position_id", "side", "instrument_name", "nominal_tn", "coupon_pct", "rate_type", "hqla_level"]].rename(
                columns={
                    "position_id": "ID",
                    "side": "Sisi",
                    "instrument_name": "Instrumen",
                    "nominal_tn": "Nominal (Rp T)",
                    "coupon_pct": "Kupon (%)",
                    "rate_type": "Tipe Bunga",
                    "hqla_level": "HQLA",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    with c_beh:
        st.markdown(
            '<div class="clay-section-title"><i class="ri-git-branch-line"></i> Statistik Regresi OLS Behavioral Models</div>',
            unsafe_allow_html=True,
        )
        beh_table = pd.DataFrame([
            {"Model / Parameter": "Pass-Through Beta CASA (vs BI-Rate)", "Estimasi": f"{behav_params['beta_casa']:.4f}", "R²": f"{behav_params['r2_casa']:.4f}"},
            {"Model / Parameter": "Pass-Through Beta Time Deposit 3M", "Estimasi": f"{behav_params['beta_td']:.4f}", "R²": f"{behav_params['r2_td']:.4f}"},
            {"Model / Parameter": "Core CASA Ratio (Calibrated / Active)", "Estimasi": f"{behav_params['core_casa_ratio']*100:.1f}% / {core_casa_pct:.1f}%", "R²": "-"},
            {"Model / Parameter": "CPR Base / Slope (Refi Incentive)", "Estimasi": f"{behav_params['cpr_base_pct']:.2f}% / {behav_params['cpr_slope']:.2f}", "R²": f"{behav_params['r2_cpr']:.4f}"},
        ])
        st.dataframe(beh_table, hide_index=True, width="stretch")

        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["bi_rate_pct"], name="BI-Rate (%)", line=dict(color="#5A67FF", width=2.4)))
        fig_hist.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["td_3m_rate_pct"], name="Deposito 3M (%)", line=dict(color="#FF9F43", width=2.4)))
        fig_hist.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["casa_rate_pct"], name="CASA Rate (%)", line=dict(color="#1DD1A1", width=2.4)))
        apply_clay_plotly_layout(
            fig_hist,
            title="Histori Transmisi Suku Bunga (Pass-Through)",
            height=265,
            margin=dict(l=20, r=10, t=42, b=30),
            yaxis_title="% p.a.",
            legend=dict(orientation="h", yanchor="bottom", y=-0.38, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_hist, width="stretch")

# ===========================================================================
# TAB 3: IRRBB STRESS MATRIX (ΔEVE & ΔNII)
# ===========================================================================
with tab3:
    st.markdown(
        '<div class="clay-section-title"><i class="ri-shield-check-line"></i> Matriks Stress Test IRRBB — Perbandingan Sebelum vs Sesudah IRS Hedging</div>',
        unsafe_allow_html=True,
    )

    col_eve, col_nii = st.columns(2)

    with col_eve:
        fig_eve = go.Figure()
        fig_eve.add_trace(
            go.Bar(
                x=irrbb_df["Scenario"],
                y=irrbb_df["Delta_EVE_Pct_Tier1_Unhedged"],
                name="Unhedged ΔEVE (% Tier 1)",
                marker_color="#8395A7",
                text=irrbb_df["Delta_EVE_Pct_Tier1_Unhedged"].map(lambda v: f"{v:+.1f}%"),
                textposition="outside",
            )
        )
        fig_eve.add_trace(
            go.Bar(
                x=irrbb_df["Scenario"],
                y=irrbb_df["Delta_EVE_Pct_Tier1_Hedged"],
                name=f"Hedged ΔEVE (IRS Rp {irs_notional_tn:.0f}T)",
                marker_color="#5A67FF",
                text=irrbb_df["Delta_EVE_Pct_Tier1_Hedged"].map(lambda v: f"{v:+.1f}%"),
                textposition="outside",
            )
        )
        fig_eve.add_hline(
            y=-float(meta["ojk_eve_limit_pct"]),
            line_dash="dash",
            line_color="#FF5252",
            line_width=2.6,
            annotation_text="Batas Maksimum OJK (-15% Tier 1)",
            annotation_position="bottom right",
            annotation_font_color="#FF5252",
        )
        apply_clay_plotly_layout(
            fig_eve,
            title="Dampak ΔEVE (% Modal Inti Tier 1) — 6 Skenario Basel III",
            height=430,
            yaxis_title="ΔEVE (% Tier 1 Capital)",
            barmode="group",
            margin=dict(l=40, r=20, t=55, b=95),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_eve, width="stretch")

    with col_nii:
        fig_nii = go.Figure()
        fig_nii.add_trace(
            go.Bar(
                x=irrbb_df["Scenario"],
                y=irrbb_df["Delta_NII_Unhedged_bn"] / 1_000.0,
                name="Unhedged ΔNII (Rp T)",
                marker_color="#8395A7",
                text=(irrbb_df["Delta_NII_Unhedged_bn"] / 1_000.0).map(lambda v: f"{v:+.1f}T"),
                textposition="outside",
            )
        )
        fig_nii.add_trace(
            go.Bar(
                x=irrbb_df["Scenario"],
                y=irrbb_df["Delta_NII_Hedged_bn"] / 1_000.0,
                name=f"Hedged ΔNII (IRS Rp {irs_notional_tn:.0f}T)",
                marker_color="#1DD1A1",
                text=(irrbb_df["Delta_NII_Hedged_bn"] / 1_000.0).map(lambda v: f"{v:+.1f}T"),
                textposition="outside",
            )
        )
        fig_nii.add_hline(y=0, line_dash="solid", line_color=T["zero_line"])
        apply_clay_plotly_layout(
            fig_nii,
            title="Dampak ΔNII (Horizon 12 Bulan, Rp Triliun)",
            height=430,
            yaxis_title="ΔNII (Rp Triliun)",
            barmode="group",
            margin=dict(l=40, r=20, t=55, b=95),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_nii, width="stretch")

    st.markdown(
        '<div class="clay-section-title"><i class="ri-table-line"></i> Tabel Komparasi Lengkap 6 Skenario IRRBB (Rp Miliar)</div>',
        unsafe_allow_html=True,
    )
    disp_irrbb = irrbb_df[[
        "Scenario",
        "Delta_EVE_Unhedged_bn",
        "Delta_EVE_Pct_Tier1_Unhedged",
        "OJK_Compliant_Unhedged",
        "IRS_MTM_bn",
        "Delta_EVE_Hedged_bn",
        "Delta_EVE_Pct_Tier1_Hedged",
        "OJK_Compliant_Hedged",
        "Delta_NII_Unhedged_bn",
        "Delta_NII_Hedged_bn",
        "Delta_NII_Pct_Hedged",
    ]].rename(columns={
        "Scenario": "Skenario Basel III",
        "Delta_EVE_Unhedged_bn": "ΔEVE Unhedged (Rp M)",
        "Delta_EVE_Pct_Tier1_Unhedged": "ΔEVE Unhedged (% T1)",
        "OJK_Compliant_Unhedged": "OJK (Unhedged)",
        "IRS_MTM_bn": "IRS MTM (Rp M)",
        "Delta_EVE_Hedged_bn": "ΔEVE Hedged (Rp M)",
        "Delta_EVE_Pct_Tier1_Hedged": "ΔEVE Hedged (% T1)",
        "OJK_Compliant_Hedged": "OJK (Hedged)",
        "Delta_NII_Unhedged_bn": "ΔNII Unhedged (Rp M)",
        "Delta_NII_Hedged_bn": "ΔNII Hedged (Rp M)",
        "Delta_NII_Pct_Hedged": "ΔNII Hedged (%)",
    })
    st.dataframe(disp_irrbb, hide_index=True, width="stretch")

# ===========================================================================
# TAB 4: LIQUIDITY RISK (LCR) & EXECUTIVE ALCO MEMO
# ===========================================================================
with tab4:
    st.markdown(
        '<div class="clay-section-title"><i class="ri-water-flash-line"></i> Analisis Risiko Likuiditas (LCR 30-Hari) & Memo Kebijakan Eksekutif ALCO</div>',
        unsafe_allow_html=True,
    )

    col_lcr_chart, col_lcr_tbl = st.columns([1.3, 1.0])

    with col_lcr_chart:
        bdf = lcr_res["breakdown_df"]
        cat_colors = {"HQLA": "#5A67FF", "Cash Outflow": "#FF6B6B", "Cash Inflow": "#1DD1A1"}
        fig_lcr = go.Figure()
        for cat in ["HQLA", "Cash Outflow", "Cash Inflow"]:
            sub = bdf[bdf["Category"] == cat]
            fig_lcr.add_trace(
                go.Bar(
                    y=sub["Component"],
                    x=sub["Amount_bn"] / 1_000.0,
                    name=cat,
                    orientation="h",
                    marker_color=cat_colors[cat],
                    text=(sub["Amount_bn"] / 1_000.0).map(lambda v: f"Rp {v:.1f} T"),
                    textposition="outside",
                )
            )
        apply_clay_plotly_layout(
            fig_lcr,
            title=f"Komponen HQLA vs 30-Day Cash Flows (Stressed LCR: {lcr_res['lcr_pct']:.1f}%)",
            height=420,
            xaxis_title="Nilai (Rp Triliun)",
            margin=dict(l=20, r=70, t=55, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_lcr, width="stretch")

    with col_lcr_tbl:
        st.markdown(
            '<div class="clay-section-title"><i class="ri-funds-line"></i> Ringkasan Posisi Likuiditas 30-Hari</div>',
            unsafe_allow_html=True,
        )
        lcr_summary = pd.DataFrame([
            {"Metrik Likuiditas": "Total HQLA Level 1 (MTM Adjusted)", "Nilai": f"Rp {lcr_res['total_hqla_bn'] / 1_000:,.2f} Triliun"},
            {"Metrik Likuiditas": "SBN MTM Valuation Factor", "Nilai": f"{lcr_res['sbn_mtm_factor'] * 100:.2f}%"},
            {"Metrik Likuiditas": "Total 30-Day Cash Outflows", "Nilai": f"Rp {lcr_res['total_outflows_bn'] / 1_000:,.2f} Triliun"},
            {"Metrik Likuiditas": "Capped 30-Day Cash Inflows", "Nilai": f"Rp {lcr_res['capped_inflows_bn'] / 1_000:,.2f} Triliun"},
            {"Metrik Likuiditas": "Net Cash Outflows (30-Day)", "Nilai": f"Rp {lcr_res['net_cash_outflows_bn'] / 1_000:,.2f} Triliun"},
            {"Metrik Likuiditas": "Stressed LCR Ratio", "Nilai": f"{lcr_res['lcr_pct']:.2f}% (Min OJK: 100%)"},
        ])
        st.dataframe(lcr_summary, hide_index=True, width="stretch")

    st.markdown(
        '<div class="clay-section-title" style="margin-top:18px;"><i class="ri-file-text-line"></i> Executive ALCO Policy Memo (Otomatis)</div>',
        unsafe_allow_html=True,
    )

    eve_badge_html = (
        '<span class="clay-pill-pass">PATUH (COMPLIANT)</span>'
        if eve_ojk_ok
        else '<span class="clay-pill-breach">MELAMPAUI BATAS (BREACH)</span>'
    )

    if not eve_ojk_ok and rec_hedge["recommended_notional_bn"] > 0:
        hedge_rec_text = (
            f"Disarankan mengeksekusi transaksi <b>Pay-Fixed / Receive-Floating IRS tenor {irs_tenor_years} tahun</b> "
            f"dengan nosional minimal sekitar <span class='clay-pill'>Rp {rec_hedge['recommended_notional_bn'] / 1_000:,.0f} Triliun</span> "
            f"(saat ini aktif: Rp {irs_notional_tn:,.0f} Triliun) untuk menurunkan Worst-Case ΔEVE dari "
            f"<span class='clay-pill'>-{rec_hedge['unhedged_worst_loss_pct']:.2f}%</span> menuju batas internal ALCO "
            f"<span class='clay-pill'>-{rec_hedge['hedged_worst_loss_pct']:.2f}%</span> Tier 1."
        )
    elif irs_notional_tn > 0:
        hedge_rec_text = (
            f"Strategi <b>Pay-Fixed IRS Rp {irs_notional_tn:,.0f} Triliun (tenor {irs_tenor_years}Y)</b> yang disimulasikan "
            f"berhasil menekan Leverage-Adjusted Duration Gap dari <span class='clay-pill'>{d_gap_unhedged:+.2f} thn</span> "
            f"menjadi <span class='clay-pill'>{d_gap_hedged:+.2f} thn</span> serta memperbaiki Worst-Case ΔEVE sebesar "
            f"<span class='clay-pill'>{worst_eve_hedged_pct - worst_eve_unhedged_pct:+.2f}%</span> Tier 1."
        )
    else:
        hedge_rec_text = (
            "Profil risiko suku bunga berada dalam koridor aman tanpa memerlukan penambahan derivatif IRS baru pada skenario saat ini."
        )

    lcr_memo_text = (
        f"Likuiditas berada pada level <span class='clay-pill-pass'>SANGAT MEMADAI (LCR {lcr_res['lcr_pct']:.1f}%)</span>, "
        f"ditopang cadangan HQLA Level 1 sebesar <span class='clay-pill'>Rp {lcr_res['total_hqla_bn'] / 1_000:,.2f} Triliun</span> "
        f"terhadap Net Cash Outflows sebesar <span class='clay-pill'>Rp {lcr_res['net_cash_outflows_bn'] / 1_000:,.2f} Triliun</span>."
        if lcr_res["lcr_compliant"]
        else f"<span class='clay-pill-breach'>PERINGATAN LIKUIDITAS</span> Stressed LCR turun ke "
        f"<span class='clay-pill'>{lcr_res['lcr_pct']:.1f}%</span> (&lt; 100% OJK). ALCO perlu segera meningkatkan buffer HQLA Level 1 "
        "dan membatasi ketergantungan pendanaan jangka pendek berisiko tinggi."
    )

    st.markdown(
        f"""
        <div class="clay-alco-memo">
            <div class="memo-meta">
                <span><i class="ri-team-line"></i> <b>Kepada:</b> Asset-Liability Committee (ALCO) — {meta['bank_reference']}</span>
                <span><i class="ri-calendar-event-line"></i> <b>Tanggal Laporan:</b> {meta['as_of_date']}</span>
                <span><i class="ri-government-line"></i> <b>Basis Regulasi:</b> Basel III IRRBB / SEOJK 12/SEOJK.03/2018 & POJK LCR</span>
            </div>
            <div class="memo-item">
                <div class="memo-heading"><i class="ri-shield-star-line"></i> 1. Status Kepatuhan IRRBB (ΔEVE)</div>
                Portofolio Banking Book saat ini berstatus {eve_badge_html} terhadap batas outlier OJK (15.0% Modal Inti Tier 1)
                dengan eksposur terburuk <span class="clay-pill">{worst_eve_hedged_pct:+.2f}%</span> pada skenario <b>{worst_eve_scen}</b>.
                Leverage-Adjusted Duration Gap berada pada <span class="clay-pill">{d_gap_hedged:+.2f} tahun</span>
                (Durasi Aset <span class="clay-pill">{dur_metrics['duration_assets_y']:.2f} thn</span> vs Durasi Liabilitas <span class="clay-pill">{dur_metrics['duration_liabilities_y']:.2f} thn</span>).
            </div>
            <div class="memo-item">
                <div class="memo-heading"><i class="ri-exchange-funds-line"></i> 2. Sensitivitas Pendapatan Bunga Bersih (ΔNII 12 Bulan)</div>
                Dengan <i>Pass-Through Beta CASA</i> yang rendah (<span class="clay-pill">{behav_params['beta_casa']:.2f}</span>) dibanding
                <i>Time Deposit</i> (<span class="clay-pill">{behav_params['beta_td']:.2f}</span>), skenario kenaikan suku bunga cenderung menguntungkan
                NII jangka pendek, sedangkan penurunan suku bunga menjadi risiko utama dengan dampak terburuk
                <span class="clay-pill">Rp {worst_nii_hedged_bn / 1_000:+.2f} Triliun</span> (<span class="clay-pill">{worst_nii_hedged_pct:+.2f}%</span> dari Annualized NII)
                pada skenario <b>{worst_nii_scen}</b>.
            </div>
            <div class="memo-item">
                <div class="memo-heading"><i class="ri-swap-box-line"></i> 3. Rekomendasi Strategi Lindung Nilai (IRS Hedging)</div>
                {hedge_rec_text}
            </div>
            <div class="memo-item">
                <div class="memo-heading"><i class="ri-drop-line"></i> 4. Ketahanan Likuiditas (Stressed LCR)</div>
                {lcr_memo_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
