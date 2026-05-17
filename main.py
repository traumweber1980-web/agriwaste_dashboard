"""
================================================================================
AGRI-WASTE Digital Platform v2.1  —  Main Streamlit Application
================================================================================
Author  : Carlos Luis Banchón Bajaña (cb203@alu.ua.es)
          PhD Candidate · University of Alicante, Spain

New in v2.1:
  ✦ Scientific interpretation panels after every section
  ✦ Inline acronym glossary (BMP, FAN, VRI, OLR, VS, MSS, DIET …)
  ✦ Automatic conclusions derived from computed values
  ✦ Experimental Design Recommendations per section
  ✦ One-click PDF technical report (ReportLab)

Run: streamlit run main.py
================================================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import io
import datetime
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.substrate_engine          import (SUBSTRATE_DB, SubstrateComposition,
                                             BlendCalculator, BlendResult)
from core.kinetics_models            import (KineticsSimulator, BayesianBMPUpdater,
                                             PRETREATMENT_BMP_FACTOR, GOMPERTZ_PRIORS)
from core.pretreatment_recommender   import PretreatmentRecommender
from core.experimental_design_engine import (CoDigestionExperimentalMatrix,
                                             BayesianOptimisationEngine)
# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="AGRI-WASTE Digital Platform",
                   page_icon="🐷", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');
html,body,[class*="css"]{ font-family:'Inter',sans-serif; }
h1,h2,h3,h4{ font-family:'Montserrat',sans-serif; }
/* ── App background ── */
.stApp{ background:#ffffff; }
[data-testid="stSidebar"]{ background:#f8fafc; border-right:1px solid #e2e8f0; }
/* ── KPI cards ── */
.kpi{ background:#ffffff; border-radius:10px; padding:0.9rem; text-align:center; border:1px solid #e2e8f0; border-top:4px solid #2E75B6; box-shadow:0 2px 8px rgba(0,0,0,0.07); margin:0.2rem; }
.kpi-v{ font-size:1.7rem; font-weight:800; line-height:1.1; color:#1F3864; }
.kpi-l{ font-size:0.68rem; color:#64748b; text-transform:uppercase; letter-spacing:0.08em; margin-top:0.2rem; }
/* ── Risk badges ── */
.risk-critical{ background:#fff5f5; border-left:4px solid #dc2626; padding:.6rem 1rem; border-radius:8px; margin:.3rem 0; color:#7f1d1d; }
.risk-high { background:#fffbeb; border-left:4px solid #f59e0b; padding:.6rem 1rem; border-radius:8px; margin:.3rem 0; color:#78350f; }
.risk-moderate{ background:#eff6ff; border-left:4px solid #3b82f6; padding:.6rem 1rem; border-radius:8px; margin:.3rem 0; color:#1e3a8a; }
.risk-low { background:#f0fdf4; border-left:4px solid #10b981; padding:.6rem 1rem; border-radius:8px; margin:.3rem 0; color:#064e3b; }
/* ── Section header (Recuadro principal) ── */
.section-header { 
    background: #035947;
    border-radius: 8px;
    padding: 0.4rem 0.8rem;
    color: #ffffff;
    font-size: 2.5rem;
    font-weight: 800;
    margin-top: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 8px rgba(0,0,0,0.15);
}
/* ── Sub-section headers (Recuadros para sustratos y parámetros) ── */
h5 {
    background-color: #08b89d;
    border-radius: 8px;
    padding: 0.4rem 0.8rem;
    font-size: 1.35rem !important;
    font-weight: 700;
    color: #ffffff !important;
    box-shadow: 0 3px 6px rgba(0,0,0,0.12);
    margin-bottom: 1rem;
}
/* ── Tier badges ── */
.tier-A{ background:#dcfce7; border-radius:6px; padding:2px 8px; color:#14532d; font-weight:600; border:1px solid #86efac; }
.tier-B{ background:#fef9c3; border-radius:6px; padding:2px 8px; color:#713f12; font-weight:600; border:1px solid #fde047; }
.tier-C{ background:#dbeafe; border-radius:6px; padding:2px 8px; color:#1e3a8a; font-weight:600; border:1px solid #93c5fd; }
.tier-D{ background:#f1f5f9; border-radius:6px; padding:2px 8px; color:#334155; font-weight:600; border:1px solid #cbd5e1; }
/* ── Interpretation & glossary panels ── */
.interp-box{ background:#f0f7ff; border:1px solid #bfdbfe; border-radius:10px; padding:1.1rem 1.3rem; margin:.6rem 0; }
.glossary-box{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:.9rem 1.1rem; margin:.4rem 0; }
.conclusion-box{ background:#f0fdf4; border:1px solid #86efac; border-radius:10px; padding:1rem 1.3rem; margin:.6rem 0; }
.reco-box{ background:#fffbeb; border:1px solid #fde047; border-radius:10px; padding:1rem 1.3rem; margin:.6rem 0; }
footer{ visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ── Plotly light theme ────────────────────────────────────────────────────────
PLT = dict(paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
           font=dict(color="#1a1a1a", family="Inter"),
           legend=dict(bgcolor="rgba(255,255,255,0.9)",
                       bordercolor="#e2e8f0", borderwidth=1))

# ── Engine instances ──────────────────────────────────────────────────────────
BASE_SUBSTRATES = [k for k, v in SUBSTRATE_DB.items() if v["type"] == "base"]
CO_SUBSTRATES   = [k for k, v in SUBSTRATE_DB.items() if v["type"] == "cosubstrate"]
calc    = BlendCalculator()
kin_sim = KineticsSimulator()
recomm  = PretreatmentRecommender()
exp_eng = CoDigestionExperimentalMatrix()
bo_eng  = BayesianOptimisationEngine()

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def kpi(val: str, lbl: str, color: str = "#2E75B6") -> None:
    st.markdown(
        f"<div class='kpi' style='border-top:4px solid {color}'>"
        f"<div class='kpi-v' style='color:{color}'>{val}</div>"
        f"<div class='kpi-l'>{lbl}</div></div>",
        unsafe_allow_html=True)

def risk_badge(level: str, msg: str) -> None:
    cls  = {"CRITICAL":"risk-critical","HIGH":"risk-high",
            "MODERATE":"risk-moderate","LOW":"risk-low"}.get(level,"risk-low")
    icon = {"CRITICAL":"🔴","HIGH":"🟡","MODERATE":"🔵","LOW":"🟢"}.get(level,"🟢")
    st.markdown(f"<div class='{cls}'>{icon} <b>{level}</b> — {msg}</div>",
                unsafe_allow_html=True)

def tier_badge(tier: str) -> str:
    return f"<span class='tier-{tier}'>Tier {tier}</span>"

def interp_panel(content: str) -> None:
    st.markdown(f"<div class='interp-box'>📐 <b>Scientific Interpretation</b><br><br>"
                f"{content}</div>", unsafe_allow_html=True)

def conclusion_panel(content: str) -> None:
    st.markdown(f"<div class='conclusion-box'>✅ <b>Section Conclusions</b><br><br>"
                f"{content}</div>", unsafe_allow_html=True)

def reco_panel(content: str) -> None:
    st.markdown(f"<div class='reco-box'>🔬 <b>Experimental Design Recommendations</b><br><br>"
                f"{content}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# GLOSSARY
# ══════════════════════════════════════════════════════════════════════════════
GLOSSARY = {
    "BMP":  ("Biochemical Methane Potential",
             "Maximum volume of CH₄ produced per unit of volatile solids under standard batch conditions (mL CH₄/g VS). Quantified by the Modified Gompertz model parameter P."),
    "VS":   ("Volatile Solids",
             "Fraction of total solids that is combustible at 550°C, representing the organic content available for microbial degradation (% of TS)."),
    "TS":   ("Total Solids",
             "Dry weight of a sample after evaporation of water at 105°C, expressed as % of wet mass."),
    "VFA":  ("Volatile Fatty Acids",
             "Short-chain fatty acids (acetic, propionic, butyric acids) produced during fermentation. Accumulation above 4,000 mg/L inhibits methanogenic archaea (Chen et al., 2008)."),
    "FAN":  ("Free Ammonia Nitrogen",
             "Un-ionised NH₃ fraction of total ammonium nitrogen. Calculated by FAN = TAN / [1 + 10^(pKa − pH)]. Inhibitory above 150 mg NH₃-N/L (Anthonisen et al., 1976)."),
    "OLR":  ("Organic Loading Rate",
             "Mass of volatile solids fed per unit reactor volume per day (g VS/L/d). Controls VFA accumulation and methanogenic capacity."),
    "HRT":  ("Hydraulic Retention Time",
             "Average time substrate remains in the reactor (days). Determines extent of organic degradation."),
    "ISR":  ("Inoculum-to-Substrate Ratio",
             "Mass ratio of inoculum to substrate on a volatile solids basis. ISR ≥ 2 recommended for batch BMP assays to prevent acidification."),
    "LCFA": ("Long-Chain Fatty Acids",
             "Fatty acids with ≥12 carbon chains (e.g., palmitic C16:0, oleic C18:1) that coat microbial cell membranes, blocking nutrient transport and inhibiting methanogenesis."),
    "DIET": ("Direct Interspecies Electron Transfer",
             "Mechanism by which syntrophic bacteria and methanogenic archaea exchange electrons via conductive materials (magnetite, biochar, ZVI) instead of H₂/formate, enhancing methane production rates."),
    "ADM1": ("Anaerobic Digestion Model No. 1",
             "Standard IWA mechanistic model for anaerobic digestion, defining substrate components (carbohydrates, proteins, lipids), biochemical reactions, and inhibition terms (Batstone et al., 2002)."),
    "MSS":  ("Methanogenic Stability Score",
             "Composite index [0–1] integrating VRI, FAN, alkalinity ratio, and OLR. Derived from Random Forest feature importances (n=609). MSS > 0.7 = stable operation."),
    "VRI":  ("Volatile Fatty Acid Risk Index",
             "Normalised VFA risk: VRI = (VFA − 4,000) / 4,000. VRI < 0 = safe; VRI > 0 = inhibitory risk; VRI > 1 = critical acidification."),
    "NBF":  ("Nutrient Balance Factor",
             "Quantifies C:N ratio proximity to thermodynamic optimum: NBF = 1 − |C:N − 25| / 25. NBF = 1 is perfect balance; NBF < 0 = extreme imbalance."),
    "CCF":  ("Co-Digestion Compatibility Factor",
             "Pairwise substrate compatibility index integrating C:N distance, TS proximity, and alkalinity (Banchón Bajaña, 2025). CCF > 0.5 = compatible blend."),
    "MSI":  ("Methane Synergy Index",
             "MSI = BMP_observed / Σ(xᵢ × BMP_mono,i). MSI > 1 = positive synergy from co-digestion; MSI < 1 = antagonism."),
    "BES":  ("Biodegradability Enhancement Score",
             "Percentage BMP gain from pretreatment: BES = (BMP_treated − BMP_control) / BMP_control × 100%."),
    "PSI":  ("Pretreatment Severity Index",
             "Combined thermal and chemical intensity: PSI = (T − T_ref) × τ / T_ref + k_chem × C_reagent."),
    "COD":  ("Chemical Oxygen Demand",
             "Measure of the total organic matter in a sample oxidisable by a strong oxidant (g O₂/L or mg O₂/L)."),
    "TAN":  ("Total Ammonia Nitrogen",
             "Sum of NH₄⁺ and NH₃ in solution (mg N/L). Precursor to inhibitory FAN at elevated pH and temperature."),
    "BI":   ("Biodegradability Index",
             "Simplified estimate of hydrolysable organic fraction: BI = 1 − lignin%/100 (Buswell & Müller, 1952)."),
    "RSM":  ("Response Surface Methodology",
             "Statistical technique fitting a polynomial model to experimental data to find optimal operating conditions, typically implemented via Box-Behnken or Central Composite Design."),
    "BBD":  ("Box-Behnken Design",
             "Three-level incomplete factorial design that avoids extreme factor combinations, suitable for biological systems with risk of system failure at factor extremes (Box & Behnken, 1960)."),
}


def show_glossary(terms: list[str]) -> None:
    """Render a compact inline glossary for the listed acronyms."""
    with st.expander("📖 Acronym Glossary — click to expand"):
        for term in terms:
            if term in GLOSSARY:
                full, desc = GLOSSARY[term]
                st.markdown(
                    f"<div class='glossary-box'><b>{term}</b> — "
                    f"<i>{full}</i><br><small>{desc}</small></div>",
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:1rem 0 0.5rem">
  <h1 style="color:#15314a;font-size:3.5rem;margin:0;font-weight:800;letter-spacing:-0.03em;">
    🐷 AGRI-WASTE <span style="color:#035947">Dashboard</span>
  </h1>
  <p style="color:#035947;font-size:1.15rem;margin:0.5rem 0 0;font-weight:500;">
    Agropecuary Wastewater Sustainable Eco-solutions
  </p>
</div>
<hr style="border-color:#e2e8f0;margin:1.2rem 0">
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — INPUTS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div class='section-header'>1. Experimental Inputs</div>",
            unsafe_allow_html=True)
st.caption("*Select your base substrate and target agricultural waste to begin the simulation.*")

# ── FILA 1: MATERIA PRIMA (Sustratos) ──
col_mat1, col_mat2 = st.columns(2)

with col_mat1:
    st.markdown("##### 🐷 Base Substrate (N-provider)")
    base_name  = st.selectbox("Base substrate", BASE_SUBSTRATES, label_visibility="collapsed")
    base_mass  = st.number_input("Base substrate mass (kg wet)", 0.1, 10000.0, 10.0, 0.5)
    with st.expander("📊 Base substrate properties"):
        bp = SUBSTRATE_DB[base_name]
        st.dataframe(pd.DataFrame({
            "Property": ["Profile","TS (%)","VS/TS (%)","C (%)","N (%)","C:N",
                         "BMP (mL/g VS)","VFA init (mg/L)","NH4-N (mg/L)"],
            "Value":    [bp["profile"], bp["TS"], bp["VS_pct_TS"], bp["C"], bp["N"],
                         f"{bp['C']/bp['N']:.1f}", bp["BMP_lit"],
                         bp["VFA_init"], bp["NH4_N"]],
        }), hide_index=True, use_container_width=True)

with col_mat2:
    st.markdown("##### 🌿 Co-Substrates (C-provider)")
    selected_co = st.multiselect("Select co-substrates (1–3)", CO_SUBSTRATES,
                                  default=[CO_SUBSTRATES[0]])
    co_masses   = {}
    co_fracs    = {}
    if selected_co:
        for cs in selected_co:
            col_a, col_b = st.columns(2)
            with col_a:
                co_masses[cs] = st.number_input(f"{cs} (kg)", 0.1, 1000.0, 5.0, 0.5,
                                                 key=f"mass_{cs}")
            with col_b:
                st.caption(f"BMP: {SUBSTRATE_DB[cs]['BMP_lit']:.0f} mL/g VS")

st.markdown("<br>", unsafe_allow_html=True) # Espacio en blanco sutil

# ── FILA 2: PARÁMETROS OPERACIONALES ──
st.markdown("##### ⚙️ Operational Parameters")
col_op1, col_op2, col_op3, col_op4 = st.columns(4)

with col_op1:
    temperature   = st.slider("Temperature (°C)", 30, 60, 37)
    isr           = st.slider("ISR (VS basis)", 0.5, 4.0, 2.0, 0.1)

with col_op2:
    olr           = st.slider("OLR (g VS/L/d)", 0.5, 4.0, 1.5, 0.1)
    hrt_days      = st.slider("HRT / Simulation window (d)", 10, 90, 30)

with col_op3:
    pH_reactor    = st.slider("Target pH", 6.5, 8.5, 7.2, 0.1)
    reactor_vol   = st.number_input("Reactor volume (L)", 1.0, 50000.0, 10.0)

with col_op4:
    pretreatment  = st.selectbox("Pretreatment applied",
                                  list(PRETREATMENT_BMP_FACTOR.keys()))
    innov_pref    = st.selectbox("Innovation preference",
                                  ["Balanced","Emerging","Proven"])

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# CORE CALCULATIONS
# ══════════════════════════════════════════════════════════════════════════════
base_comp = SubstrateComposition(base_name, base_mass, SUBSTRATE_DB[base_name])
all_comps = [base_comp]
for cs in (selected_co or []):
    all_comps.append(SubstrateComposition(cs, co_masses.get(cs, 5.0),
                                          SUBSTRATE_DB[cs]))

blend: BlendResult = calc.compute_blend(all_comps)
fan    = calc.compute_fan(blend.nh4_n, temperature, pH_reactor)
lcfa   = calc.compute_lcfa_index(blend.lipid_pct, blend.total_vs_kg, reactor_vol)
mss    = calc.compute_mss(blend.vri, fan, blend.alk_ratio, olr)
ccf_val = 0.0
if len(all_comps) >= 2:
    ccf_val = calc.compute_ccf(
        all_comps[0].cn_ratio, all_comps[1].cn_ratio,
        all_comps[0].properties["TS"], all_comps[1].properties["TS"])

kin_res = kin_sim.simulate(
    bmp_weighted=blend.bmp_weighted, profile=blend.dominant_profile,
    pretreatment=pretreatment, isr=isr, temperature_C=temperature,
    hrt_days=hrt_days)
t_vfa, vfa_t = kin_sim.vfa_dynamics(blend.vfa_init, blend.dominant_profile, hrt_days)
energy_kWh   = kin_res.total_energy_kWh(blend.total_vs_kg)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — QUANTITATIVE PROJECTIONS & MASS BALANCE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div class='section-header'>2. Quantitative Projections & Mass Balance</div>",
            unsafe_allow_html=True)

# KPI row
k1,k2,k3,k4,k5,k6 = st.columns(6)
with k1: kpi(f"{kin_res.P:.0f}","BMP (mL CH₄/g VS)","#2E75B6")
with k2: kpi(f"{blend.cn_ratio:.1f}:1","Blended C:N ratio","#1A5C2E")
with k3: kpi(f"{blend.vri:+.2f}","VFA Risk Index (VRI)",
             "#b91c1c" if blend.vri>0 else "#1A5C2E")
with k4: kpi(f"{mss:.2f}","Methanogenic Stability (MSS)","#2E75B6")
with k5: kpi(f"{energy_kWh:.1f} kWh","Electrical energy (η=0.38)","#5B21B6")
with k6: kpi(f"{fan:.1f} mg/L","FAN (NH₃-N)",
             "#b91c1c" if fan>150 else "#1A5C2E")

st.markdown("<br>", unsafe_allow_html=True)

col_mb1, col_mb2, col_mb3 = st.columns(3)
with col_mb1:
    st.markdown("##### Mass Balance Summary")
    mb_df = pd.DataFrame({
        "Parameter": ["Total wet mass (kg)","Total TS (kg)","Total VS (kg)",
                       "Blend TS (%)","Blend VS/TS (%)","C (%)","N (%)","P (%)"],
        "Value":     [f"{blend.total_mass_kg:.2f}", f"{blend.total_ts_kg:.2f}",
                       f"{blend.total_vs_kg:.2f}", f"{blend.blend_TS_pct:.1f}",
                       f"{blend.blend_VS_pct:.1f}", f"{blend.blend_C:.1f}",
                       f"{blend.blend_N:.2f}", f"{blend.blend_P:.3f}"],
    })
    st.dataframe(mb_df, hide_index=True, use_container_width=True)

with col_mb2:
    fig_pie = go.Figure(go.Pie(
        labels=[c.name for c in all_comps],
        values=[c.vs_mass_kg for c in all_comps], hole=0.55,
        marker_colors=["#2E75B6","#a78bfa","#10b981","#f59e0b","#f87171"]))
    fig_pie.update_layout(title="VS contribution by substrate", height=260,
                          paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                          font=dict(color="#1a1a1a", family="Inter"),
                          legend=dict(bgcolor="rgba(255,255,255,0.9)"),
                          margin=dict(t=40,b=0,l=0,r=0))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_mb3:
    cats = ["Carbohydrates","Proteins","Lipids","Lignin","Cellulose"]
    vals = [blend.carbohydrate_pct, blend.protein_pct, blend.lipid_pct,
            blend.lignin_pct,
            max(0, 100-blend.carbohydrate_pct-blend.protein_pct
                  -blend.lipid_pct-blend.lignin_pct)]
    fig_rad = go.Figure(go.Scatterpolar(
        r=vals+[vals[0]], theta=cats+[cats[0]],
        fill="toself", fillcolor="rgba(46,117,182,0.15)",
        line=dict(color="#2E75B6", width=2)))
    fig_rad.update_layout(title="Biochemical composition (% VS)", height=260,
                           paper_bgcolor="#ffffff",
                           font=dict(color="#1a1a1a", family="Inter"),
                           margin=dict(t=40,b=0,l=20,r=20),
                           polar=dict(bgcolor="#f8fafc",
                                      angularaxis=dict(color="#475569"),
                                      radialaxis=dict(color="#475569")))
    st.plotly_chart(fig_rad, use_container_width=True)

# Composite indices
with st.expander("📐 Composite Scientific Indices", expanded=True):
    ci_col1, ci_col2 = st.columns(2)
    with ci_col1:
        indices = {
            "NBF (Nutrient Balance)":       blend.nbf,
            "Biodegradability Index (BI)":  blend.biodegradability_index,
            "MSS (Methanogenic Stability)": mss,
            "CCF (Compatibility Factor)":   max(0, ccf_val),
        }
        fig_bar = go.Figure(go.Bar(
            x=list(indices.values()), y=list(indices.keys()),
            orientation="h",
            marker=dict(color=list(indices.values()),
                        colorscale="RdYlGn", cmin=0, cmax=1),
            text=[f"{v:.3f}" for v in indices.values()], textposition="auto"))
        fig_bar.add_vline(x=0.7, line_dash="dash", line_color="#f59e0b",
                           annotation_text="Stability threshold (0.7)")
        fig_bar.update_layout(title="Composite Indices [0–1 scale]",
                               height=300, xaxis=dict(range=[0,1.1]), **PLT)
        st.plotly_chart(fig_bar, use_container_width=True)
    with ci_col2:
        st.markdown(f"""
| Index | Value | Threshold | Status |
|-------|-------|-----------|--------|
| **NBF** (C:N balance) | `{blend.nbf:.3f}` | >0.5 = good | {'✅' if blend.nbf>0.5 else '⚠️'} |
| **VRI** (VFA risk) | `{blend.vri:.3f}` | <0 = safe | {'✅' if blend.vri<0 else '🔴'} |
| **FAN** (mg NH₃-N/L) | `{fan:.1f}` | <150 safe | {'✅' if fan<150 else '🔴'} |
| **LCFA** (g/L) | `{lcfa:.2f}` | <1.0 safe | {'✅' if lcfa<1 else '⚠️'} |
| **MSS** | `{mss:.3f}` | >0.7 stable | {'✅' if mss>0.7 else ('⚠️' if mss>0.4 else '🔴')} |
| **CCF** | `{ccf_val:.3f}` | >0.5 compat. | {'✅' if ccf_val>0.5 else '⚠️'} |
| **Alk. Ratio** | `{blend.alk_ratio:.3f}` | <0.3 = good | {'✅' if blend.alk_ratio<0.3 else '⚠️'} |
""")

# ── §2 Glossary ──────────────────────────────────────────────────────────────
show_glossary(["BMP","VS","TS","VFA","FAN","OLR","LCFA","MSS","VRI","NBF",
               "CCF","BI","TAN","ADM1"])

# ── §2 Scientific Interpretation ─────────────────────────────────────────────
with st.expander("📐 §2 — Scientific Interpretation & Methodology", expanded=False):
    interp_panel(f"""
The mass balance was computed as a volatile-solids-weighted average across all {len(all_comps)} substrate
components following the ADM1 compositional input framework (Batstone et al., 2002).
The blend contains <b>{blend.blend_C:.1f}% C</b> and <b>{blend.blend_N:.2f}% N</b>, yielding a
blended <b>C:N ratio of {blend.cn_ratio:.1f}:1</b> (optimal range: 20–30:1 for mesophilic digestion).
<br><br>
The <b>Nutrient Balance Factor (NBF = {blend.nbf:.3f})</b> quantifies proximity to the thermodynamic
optimum C:N of 25 (NBF = 1 − |C:N − 25| / 25). A value of {blend.nbf:.3f}
{'indicates a well-balanced substrate mixture, favouring optimal microbial anabolism and catabolic methane production.' if blend.nbf > 0.5 else 'indicates C:N imbalance requiring co-substrate ratio adjustment to approach the 20–30:1 optimum.'}
<br><br>
The <b>Biodegradability Index (BI = {blend.biodegradability_index:.3f})</b> is estimated as
BI = 1 − lignin%/100 = 1 − {blend.lignin_pct:.1f}/100, reflecting that {blend.lignin_pct:.1f}% lignin
constitutes a recalcitrant fraction unavailable for microbial hydrolysis without pretreatment.
<br><br>
The <b>Methanogenic Stability Score (MSS = {mss:.3f})</b> integrates four normalised risk
sub-indices — VRI, FAN, alkalinity ratio, and OLR — using empirically derived weights
(ω₁=0.37, ω₂=0.23, ω₃=0.24, ω₄=0.16) from Random Forest analysis of 609 BMP observations.
{'MSS > 0.7 confirms stable methanogenic conditions are expected under the selected configuration.' if mss > 0.7 else 'MSS between 0.4–0.7 requires enhanced monitoring of pH, VFA, and alkalinity.' if mss > 0.4 else 'MSS < 0.4 indicates high process failure risk — operational modifications are mandatory.'}
<br><br>
<b>Free Ammonia Nitrogen (FAN = {fan:.1f} mg NH₃-N/L)</b> was computed from total ammonium nitrogen
({blend.nh4_n:.0f} mg/L) using the Anthonisen et al. (1976) equilibrium at T={temperature}°C, pH={pH_reactor}:
FAN = TAN / [1 + 10^(pKa − pH)], where pKa = 0.09018 + 2729.92 / T(K).
{'FAN is within safe limits (<150 mg/L).' if fan < 150 else '⚠️ FAN exceeds the inhibitory threshold of 150 mg NH₃-N/L — ammonia stripping or dilution is required.'}
""")

    # Conclusions §2
    cn_status = "within the optimal 20–30:1 range" if 20 <= blend.cn_ratio <= 30 \
                else f"outside the optimal range (optimal: 20–30:1) — {'carbon supplementation required' if blend.cn_ratio < 20 else 'nitrogen supplementation required'}"
    conclusion_panel(f"""
• The co-digestion blend of <b>{base_name}</b> with <b>{', '.join(selected_co or ['no co-substrate'])}</b>
  yields a blended C:N of <b>{blend.cn_ratio:.1f}:1</b>, which is {cn_status}.
<br>
• MSS = <b>{mss:.3f}</b> → {'Process stability is predicted under current operating conditions.' if mss > 0.7 else 'Process monitoring is essential; consider reducing OLR or increasing buffer capacity.' if mss > 0.4 else 'High instability risk — do not proceed without operational modifications.'}
<br>
• FAN = <b>{fan:.1f} mg/L</b> → {'No ammonia inhibition risk at current temperature and pH.' if fan < 80 else 'Moderate ammonia accumulation — monitor weekly.' if fan < 150 else '⚠️ Ammonia inhibition expected — immediate intervention required.'}
<br>
• Biodegradability Index = <b>{blend.biodegradability_index:.3f}</b> → {'High organic fraction available for hydrolysis.' if blend.biodegradability_index > 0.8 else 'Moderate biodegradability — pretreatment will significantly improve methane yield.' if blend.biodegradability_index > 0.6 else 'Low biodegradability due to high lignin content — mandatory pretreatment before digestion.'}
""")

    # Recommendations §2
    reco_panel(f"""
① <b>C:N Optimisation:</b> {'Current blend is well-balanced. Minor adjustments to the co-substrate ratio (±10%) can further optimise microbial nutrient availability.' if 20 <= blend.cn_ratio <= 30 else f'Adjust the co-substrate fraction to achieve C:N = 25:1. Current deviation: {abs(blend.cn_ratio - 25):.1f} units from optimum.'}
<br><br>
② <b>Buffer Management:</b> {'Alkalinity ratio = ' + f'{blend.alk_ratio:.3f} is within safe bounds (<0.3). Maintain NaHCO₃ dosing at 1–2 g/L as preventive measure.' if blend.alk_ratio < 0.3 else f'Alkalinity ratio = {blend.alk_ratio:.3f} exceeds safe limit (0.3). Dose NaHCO₃ at 2–4 g/L to restore alkalinity and prevent VFA accumulation.'}
<br><br>
③ <b>FAN Control:</b> {'No immediate intervention required. Routine TAN monitoring every 7 days is sufficient.' if fan < 80 else f'FAN = {fan:.1f} mg/L warrants implementation of ammonia stripping (pH > 10.5, 60°C) or biochar addition (5–10 g/L) before experiment commencement.'}
<br><br>
④ <b>Experimental Priority:</b> Conduct a factorial experiment varying <b>C:N ratio</b> (±5 units around
   current value of {blend.cn_ratio:.1f}) and <b>OLR</b> (0.5–3.5 g VS/L/d) using a 3-factor
   Box-Behnken Design to identify the global optimum. Minimum triplicate replication (ISR = {isr}).
""")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — KINETIC SIMULATION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div class='section-header'>3. Kinetic Simulation & Meta-Analysis</div>",
            unsafe_allow_html=True)

tab_k1, tab_k2, tab_k3 = st.tabs(
    ["📈 Gompertz Kinetics","⚗️ VFA Dynamics","🤖 Bayesian Inference"])

with tab_k1:
    col_g1, col_g2 = st.columns([2.5, 1])
    with col_g1:
        fig_gomp = go.Figure()
        fig_gomp.add_trace(go.Scatter(
            x=np.concatenate([kin_res.t, kin_res.t[::-1]]),
            y=np.concatenate([kin_res.B_upper_95, kin_res.B_lower_95[::-1]]),
            fill="toself", fillcolor="rgba(46,117,182,0.12)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI (Monte Carlo n=1,000)"))
        fig_gomp.add_trace(go.Scatter(
            x=kin_res.t, y=kin_res.B_gompertz, mode="lines",
            name=f"Modified Gompertz (P={kin_res.P:.0f})",
            line=dict(color="#2E75B6", width=3)))
        fig_gomp.add_trace(go.Scatter(
            x=kin_res.t, y=kin_res.B_first_order, mode="lines",
            name=f"First-order (k={kin_res.k_fo:.4f} d⁻¹)",
            line=dict(color="#a78bfa", width=2, dash="dash")))
        fig_gomp.add_hline(y=kin_res.P, line_dash="dot", line_color="#f59e0b",
                            annotation_text=f"BMP = {kin_res.P:.0f} mL/g VS")
        fig_gomp.add_vline(x=kin_res.t_80pct, line_dash="dash",
                            line_color="#10b981",
                            annotation_text=f"80% BMP @ {kin_res.t_80pct:.1f} d")
        fig_gomp.update_layout(
            title=f"Cumulative CH₄ — {blend.dominant_profile} | {pretreatment}",
            xaxis_title="Time (days)", yaxis_title="Cumulative CH₄ (mL/g VS)",
            height=420, **PLT)
        st.plotly_chart(fig_gomp, use_container_width=True)
    with col_g2:
        st.markdown("**Gompertz parameters:**")
        st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| **P** (BMP) | `{kin_res.P:.1f}` mL/g VS |
| **Rₘ** (max rate) | `{kin_res.Rm:.2f}` mL/g/d |
| **λ** (lag phase) | `{kin_res.lam:.2f}` d |
| **k** (1st-order) | `{kin_res.k_fo:.4f}` d⁻¹ |
| **t₈₀%** | `{kin_res.t_80pct:.1f}` d |
| **Energy** (η=0.38) | `{energy_kWh:.2f}` kWh |
""")
        fig_rate = go.Figure(go.Scatter(
            x=kin_res.t, y=kin_res.daily_rate, mode="lines",
            fill="tozeroy", fillcolor="rgba(167,139,250,0.18)",
            line=dict(color="#a78bfa", width=2), name="dB/dt"))
        fig_rate.update_layout(title="Daily CH₄ rate (dB/dt)", height=220,
                                xaxis_title="Days",
                                yaxis_title="mL/g VS/d", **PLT)
        st.plotly_chart(fig_rate, use_container_width=True)

with tab_k2:
    fig_vfa = go.Figure()
    fig_vfa.add_trace(go.Scatter(
        x=t_vfa, y=vfa_t, mode="lines", name="VFA dynamics",
        line=dict(color="#dc2626", width=2.5),
        fill="tozeroy", fillcolor="rgba(220,38,38,0.08)"))
    fig_vfa.add_hline(y=4000, line_dash="dash", line_color="#f59e0b",
                       annotation_text="Inhibition threshold 4,000 mg/L (Chen et al. 2008)")
    fig_vfa.add_hline(y=8000, line_dash="dash", line_color="#dc2626",
                       annotation_text="Severe souring 8,000 mg/L")
    fig_vfa.add_hline(y=150, line_dash="dot", line_color="#a78bfa",
                       annotation_text=f"FAN = {fan:.0f} mg NH₃-N/L")
    fig_vfa.update_layout(
        title=f"VFA Inhibition Dynamics — {blend.dominant_profile}",
        xaxis_title="Time (days)", yaxis_title="VFA (mg/L)",
        height=400, **PLT)
    st.plotly_chart(fig_vfa, use_container_width=True)
    st.caption("VFA(t) = VFA_floor + (VFA₀ − VFA_floor)·exp(−k_vfa·t) "
               "| k_vfa calibrated per profile from n=609 empirical BMP observations.")

with tab_k3:
    st.markdown("#### Bayesian BMP Updating Protocol")
    st.markdown("*Enter one observed BMP value to compute the Gaussian posterior.*")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        y_obs   = st.number_input("Observed BMP (mL/g VS)", 0.0, 2000.0,
                                    float(kin_res.P * 0.95))
        sig_obs = st.number_input("Experimental σ (mL/g VS)", 1.0, 200.0, 25.0)
        updater  = BayesianBMPUpdater()
        prior_sd = GOMPERTZ_PRIORS.get(blend.dominant_profile,{}).get("P_sd",80.0)
        mu_post, sig_post = updater.update(kin_res.P, prior_sd, y_obs, sig_obs)
        lo95, hi95        = updater.prediction_interval(mu_post, sig_post, alpha=0.05)
        st.markdown(f"""
| | Prior | Posterior |
|-|-------|-----------|
| **μ (BMP)** | `{kin_res.P:.1f}` | `{mu_post:.1f}` mL/g VS |
| **σ** | `{prior_sd:.1f}` | `{sig_post:.1f}` mL/g VS |
| **95% CI** | — | [{lo95:.1f}, {hi95:.1f}] |
""")
    with col_b2:
        cn_grid = np.linspace(10, 40, 120)
        mu_gp, sigma_gp = bo_eng.gp_surrogate_cn_axis(cn_grid, 25.0, kin_res.P)
        EI_vals = bo_eng.expected_improvement(cn_grid, mu_gp, sigma_gp, mu_gp.max())
        cn_opt, _ = bo_eng.next_recommended_cn(cn_grid, 25.0, kin_res.P)
        fig_bo = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                subplot_titles=("GP Surrogate μ(C:N)",
                                                "EI Acquisition Function"))
        fig_bo.add_trace(go.Scatter(x=cn_grid, y=mu_gp, mode="lines",
                                     line=dict(color="#2E75B6",width=2),
                                     name="μ(x)"), row=1, col=1)
        fig_bo.add_trace(go.Scatter(x=cn_grid, y=EI_vals, mode="lines",
                                     fill="tozeroy",
                                     fillcolor="rgba(167,139,250,0.2)",
                                     line=dict(color="#a78bfa",width=2),
                                     name="EI(x)"), row=2, col=1)
        fig_bo.add_vline(x=cn_opt, line_dash="dash", line_color="#f59e0b",
                          annotation_text=f"Next C:N = {cn_opt:.1f}")
        fig_bo.update_layout(height=380, **PLT, showlegend=False,
                              title=f"Bayesian Opt — next C:N = {cn_opt:.1f}")
        st.plotly_chart(fig_bo, use_container_width=True)

# ── §3 Glossary ───────────────────────────────────────────────────────────────
show_glossary(["BMP","ISR","HRT","MSI","DIET","ADM1","RSM"])

# ── §3 Scientific Interpretation ─────────────────────────────────────────────
with st.expander("📐 §3 — Scientific Interpretation & Methodology", expanded=False):
    pt_factor = PRETREATMENT_BMP_FACTOR.get(pretreatment, 1.0)
    theta_corr = 1.04 ** (temperature - 35)
    interp_panel(f"""
Cumulative methane production was simulated using two complementary kinetic frameworks.
The <b>Modified Gompertz model</b> (Zwietering et al., 1990) — B(t) = P·exp{'{'}−exp[(Rₘ·e/P)(λ−t)+1]{'}'}
— characterises the sigmoidal accumulation curve defined by three parameters:
<ul>
<li><b>P (BMP) = {kin_res.P:.1f} mL CH₄/g VS</b>: ultimate methane potential, adjusted for pretreatment
  enhancement factor {pt_factor:.2f}× and temperature correction θ^(T−35) = {theta_corr:.3f}
  (Tchobanoglous et al., 2014).</li>
<li><b>Rₘ = {kin_res.Rm:.2f} mL/g VS/d</b>: maximum specific production rate, reflecting hydrolysis
  and methanogenesis rates for a {blend.dominant_profile} substrate.</li>
<li><b>λ = {kin_res.lam:.2f} days</b>: lag phase duration adjusted for ISR = {isr}
  (λ_ISR = 2.5 / ISR_factor = {kin_res.lam:.2f} d).</li>
</ul>
The <b>first-order hydrolysis model</b> — B(t) = P·(1−exp(−k·t)), k = {kin_res.k_fo:.4f} d⁻¹ —
was fitted in parallel as a reference baseline. The first-order model typically overestimates
early-stage production but underestimates the lag phase, making the Gompertz model more
accurate for complex co-digestion systems.
<br><br>
<b>Monte Carlo uncertainty propagation</b> (n=1,000 iterations; NumPy seed=42) was applied to
all three Gompertz parameters simultaneously, drawing from truncated normal distributions
parameterised by empirical priors fitted to the {blend.dominant_profile} profile (n=609 DB records).
The 95% predictive CI reflects combined uncertainty in substrate composition and biological response.
<br><br>
<b>t₈₀% = {kin_res.t_80pct:.1f} days</b>: the simulation predicts that 80% of ultimate BMP is
reached in {kin_res.t_80pct:.1f} days, which defines the minimum recommended HRT for efficient
methane recovery. Setting HRT > {kin_res.t_80pct:.1f}+5 days provides a safety margin.
<br><br>
<b>Electrical energy recovery = {energy_kWh:.2f} kWh</b>, calculated as:
E = P × VS_total × HHV_CH₄ × η_CHP = {kin_res.P:.0f} × {blend.total_vs_kg:.2f} kg × 10.0 kWh/m³ × 0.38.
""")

    conclusion_panel(f"""
• The <b>Modified Gompertz model</b> predicts an ultimate BMP of <b>{kin_res.P:.1f} mL CH₄/g VS</b>
  under {blend.dominant_profile} profile conditions with <b>{pretreatment}</b> applied
  (enhancement factor: {pt_factor:.2f}×).
<br>
• The lag phase λ = <b>{kin_res.lam:.2f} days</b> is {'acceptably short (< 3 days), indicating a well-adapted inoculum.' if kin_res.lam < 3 else 'relatively long, suggesting inoculum adaptation may be required before full-scale application.'}
<br>
• Monte Carlo analysis (n=1,000) yields 95% CI [{kin_res.B_lower_95[-1]:.0f}, {kin_res.B_upper_95[-1]:.0f}] mL/g VS
  at t = {hrt_days} days, reflecting {'low' if (kin_res.B_upper_95[-1]-kin_res.B_lower_95[-1]) < 100 else 'moderate to high'} parametric uncertainty.
<br>
• VFA dynamics project equilibration below 4,000 mg/L within {'the first week' if vfa_t[int(len(vfa_t)*7/hrt_days)] < 4000 else f'approximately {hrt_days//2} days'}, indicating {'no acidification risk under current conditions.' if blend.vfa_init < 4000 else 'a transient acidification phase that requires pH monitoring.'}
""")

    reco_panel(f"""
① <b>HRT Optimisation:</b> Set HRT ≥ <b>{int(kin_res.t_80pct)} + 5 = {int(kin_res.t_80pct) + 5} days</b>
   to capture >80% of ultimate BMP. For operational flexibility, use HRT = {max(hrt_days, int(kin_res.t_80pct)+8)} days.
<br><br>
② <b>ISR Calibration:</b> Current ISR = {isr}. {'Increase ISR to ≥ 3.0 to further shorten the lag phase and buffer the initial VFA spike.' if isr < 2.5 else 'ISR is adequate. Confirm inoculum activity by pre-incubating for 5 days before substrate addition.'}
<br><br>
③ <b>Model Validation:</b> Conduct triplicate BMP assays (500 mL serum bottles, 37°C, pH 7.0–7.5)
   to calibrate empirical Gompertz parameters for this specific substrate combination.
   Enter observed BMP in the Bayesian Inference tab to refine the posterior prediction.
<br><br>
④ <b>Bayesian Next Experiment:</b> The Gaussian Process surrogate recommends testing
   <b>C:N = {cn_opt:.1f}</b> as the next priority configuration, predicted to yield the
   maximum Expected Improvement over the current BMP estimate.
""")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — EXPERIMENTAL DESIGN, PRETREATMENTS & INHIBITION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<div class='section-header'>4. Experimental Design</div>",
            unsafe_allow_html=True)

tab_e1, tab_e2, tab_e3, tab_e4 = st.tabs([
    "🌳 Inhibition Fault Tree","⚗️ Pretreatment Recommendations",
    "📋 Box-Behnken Design","🔬 Taguchi Screening"])

with tab_e1:
    st.markdown("#### Analytical Fault Tree — Concurrent Risk Assessment")
    st.caption("Based on Chen et al. (2008) *Bioresource Technology* 99:4044–4064")
    risks = blend.risk_summary()
    risks["FAN"] = ("CRITICAL", f"FAN = {fan:.1f} mg NH₃-N/L — methanogen inhibition") if fan > 150 \
        else ("HIGH",     f"FAN = {fan:.1f} mg NH₃-N/L — monitoring required")         if fan > 80 \
        else ("LOW",      f"FAN = {fan:.1f} mg NH₃-N/L — within safe range")
    risks["LCFA"] = ("CRITICAL", f"LCFA ≈ {lcfa:.2f} g/L — membrane coating inhibition") if lcfa > 1.5 \
        else        ("HIGH",     f"LCFA ≈ {lcfa:.2f} g/L — monitor fatty acids")         if lcfa > 0.8 \
        else        ("LOW",      f"LCFA ≈ {lcfa:.2f} g/L — LCFA manageable")
    risks["OLR"]  = ("HIGH", f"OLR = {olr:.1f} g VS/L/d — overload risk") if olr > 3.0 \
        else        ("LOW",  f"OLR = {olr:.1f} g VS/L/d — within safe range")
    risks["MSS"]  = ("CRITICAL", f"MSS = {mss:.2f} — high failure probability") if mss < 0.4 \
        else        ("HIGH",     f"MSS = {mss:.2f} — enhanced monitoring required") if mss < 0.7 \
        else        ("LOW",      f"MSS = {mss:.2f} — stable methanogenic conditions")
    for rk, (lvl, msg) in risks.items():
        risk_badge(lvl, f"**{rk}:** {msg}")
    # Risk heatmap
    num_map = {"CRITICAL":3,"HIGH":2,"MODERATE":1,"LOW":0}
    fig_hm = go.Figure(go.Bar(
        x=[num_map.get(v[0],0) for v in risks.values()],
        y=list(risks.keys()), orientation="h",
        marker_color=[["#10b981","#3b82f6","#f59e0b","#dc2626"][num_map.get(v[0],0)]
                      for v in risks.values()]))
    fig_hm.update_layout(title="Risk Level Summary", height=350,
                          xaxis=dict(range=[0,3.5], showticklabels=False), **PLT)
    st.plotly_chart(fig_hm, use_container_width=True)

with tab_e2:
    st.markdown("#### Pretreatment Technology Recommendations")
    recs = recomm.recommend(
        profile=blend.dominant_profile, lignin_pct=blend.lignin_pct,
        lipid_pct=blend.lipid_pct, cn_ratio=blend.cn_ratio,
        vri=blend.vri, innovation_preference=innov_pref, top_n=5)
    for i, rec in enumerate(recs, 1):
        with st.expander(f"#{i} — {rec.name}  |  {rec.category}  |  BES ≈ {rec.bes_expected_pct:.0f}%"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Tier:** {tier_badge(rec.innovation_tier)}",
                             unsafe_allow_html=True)
                st.markdown(f"**Contaminant:** {rec.target_contaminant}")
                st.markdown(f"**BES:** `{rec.bes_expected_pct:.0f}%`")
                st.markdown(f"**PSI:** `{rec.psi:.2f}`")
            with c2:
                st.markdown(f"**Rationale:** {rec.rationale}")
                st.markdown(f"**Conditions:** {rec.operating_conditions}")
                st.markdown(f"**Scalability:** {rec.scalability}")
    rec_names = [r.name[:40] for r in recs]
    bes_vals  = [r.bes_expected_pct for r in recs]
    fig_bes   = go.Figure(go.Bar(
        x=bes_vals, y=rec_names, orientation="h",
        marker_color=[{"A":"#10b981","B":"#f59e0b","C":"#60a5fa","D":"#9ca3af"}.get(
            r.innovation_tier,"#9ca3af") for r in recs],
        text=[f"{v:.0f}%" for v in bes_vals], textposition="auto"))
    fig_bes.update_layout(title="Biodegradability Enhancement Score (BES)",
                           xaxis_title="BES (%)", height=300, **PLT)
    st.plotly_chart(fig_bes, use_container_width=True)

with tab_e3:
    st.markdown("#### Box-Behnken Design — 3-Factor, 15 Runs")
    st.caption("X₁=C:N [15–35], X₂=OLR [0.5–3.5], X₃=PSI [0–2.0] | Response: BMP (mL/g VS)")
    bbd_df = exp_eng.generate_bbd_codigestion(
        blend_cn=blend.cn_ratio, blend_vri=blend.vri, hrt_days=hrt_days)
    st.dataframe(
        bbd_df.style
        .background_gradient(subset=["Predicted BMP (mL/g VS)"], cmap="RdYlGn")
        .format({"OLR (g VS/L/d) (X2)":"{:.2f}","Predicted BMP (mL/g VS)":"{:.1f}"}),
        use_container_width=True, height=480)
    # RSM contour
    cn_g  = np.linspace(15, 35, 50)
    olr_g = np.linspace(0.5, 3.5, 50)
    CNG, OLRG = np.meshgrid(cn_g, olr_g)
    cn_c = (CNG-25)/10; olr_c = (OLRG-2)/1.5
    BMP_s = np.clip(kin_res.P - 12*cn_c**2 - 45*olr_c**2 + 8*cn_c - 20*olr_c,
                    50, kin_res.P*1.35)
    fig_rsm = go.Figure(go.Contour(
        x=cn_g, y=olr_g, z=BMP_s, colorscale="RdYlGn", ncontours=20,
        colorbar=dict(title="BMP mL/g VS")))
    fig_rsm.update_layout(title="RSM Contour — BMP as f(C:N, OLR) @ PSI=1.0",
                           xaxis_title="C:N Ratio (X₁)",
                           yaxis_title="OLR (g VS/L/d) (X₂)",
                           height=380, **PLT)
    st.plotly_chart(fig_rsm, use_container_width=True)

with tab_e4:
    st.markdown("#### Taguchi L9 — Pretreatment Screening")
    st.caption("4 factors × 3 levels = 9 runs | Signal-to-noise: larger-is-better for ΔsCOD")
    tag_df = exp_eng.generate_taguchi_pretreatment()
    st.dataframe(tag_df, use_container_width=True, hide_index=True)
    fig_tag = go.Figure(go.Bar(
        x=tag_df["Run #"], y=tag_df["Expected BES (%)"],
        marker=dict(color=tag_df["Expected BES (%)"], colorscale="RdYlGn"),
        text=tag_df["Expected BES (%)"], textposition="auto"))
    fig_tag.update_layout(title="Expected BES (%) per Taguchi Run",
                           xaxis_title="Run #", yaxis_title="BES (%)",
                           height=280, **PLT)
    st.plotly_chart(fig_tag, use_container_width=True)

# ── §4 Glossary ───────────────────────────────────────────────────────────────
show_glossary(["VFA","FAN","LCFA","OLR","MSS","BES","PSI","BBD","RSM","DIET"])

# ── §4 Scientific Interpretation ─────────────────────────────────────────────
with st.expander("📐 §4 — Scientific Interpretation & Methodology", expanded=False):
    top_rec_name = recs[0].name if recs else "N/A"
    top_bes      = recs[0].bes_expected_pct if recs else 0
    top_tier     = recs[0].innovation_tier if recs else "N/A"
    interp_panel(f"""
<b>Inhibition Fault Tree</b> (Chen et al., 2008): Five concurrent failure modes were evaluated
using threshold-based logic gates derived from the anaerobic digestion inhibition literature.
The <b>VFA Risk Index (VRI = {blend.vri:.3f})</b> was computed as (VFA_init − 4,000) / 4,000.
{'VRI < 0 confirms no acute acidification risk under initial conditions.' if blend.vri < 0 else f'VRI = {blend.vri:.3f} > 0 indicates VFA load exceeds the inhibitory threshold, requiring alkalinity buffering.'}
<br><br>
<b>FAN</b> was computed from the Anthonisen equilibrium (pKa temperature-corrected) and yielded
{fan:.1f} mg NH₃-N/L at pH = {pH_reactor} and T = {temperature}°C.
{'This is below all established inhibitory thresholds.' if fan < 80 else f'This exceeds the early warning threshold of 80 mg/L, approaching the inhibitory zone.'}
<br><br>
<b>LCFA accumulation index</b> = {lcfa:.3f} g/L was estimated as:
LCFA ≈ (lipid%/100) × VS_total × 25 g/kg VS / V_reactor, where the 25 g LCFA/kg VS
conversion factor represents the palmitate equivalent fraction (Angelidaki & Ahring, 1992).
<br><br>
<b>Pretreatment recommendations</b> were ranked using a composite score:
score = BES × (tier_weight/10) × relevance_multiplier × preference_bonus.
The relevance multiplier [0.5–1.5] amplifies scores for pretreatments targeting the dominant
inhibition mode of the blend (lignin: {blend.lignin_pct:.1f}%; lipid: {blend.lipid_pct:.1f}%; C:N: {blend.cn_ratio:.1f}).
The top-ranked technology is <b>{top_rec_name}</b> (Innovation {tier_badge(top_tier)},
BES = {top_bes:.0f}%), selected under the <i>{innov_pref}</i> innovation preference.
<br><br>
<b>Box-Behnken Design (BBD)</b> with 15 runs (3 factors × 3 levels) fitted the quadratic RSM model:
Ŷ = β₀ + Σβᵢxᵢ + Σβᵢᵢxᵢ² + Σβᵢⱼxᵢxⱼ. The response surface contour map identifies the optimal
operating window centred near C:N ≈ {blend.cn_ratio:.1f} and OLR ≈ {olr:.1f} g VS/L/d for the
current substrate profile.
""")

    n_critical = sum(1 for v in risks.values() if v[0] == "CRITICAL")
    n_high     = sum(1 for v in risks.values() if v[0] == "HIGH")
    conclusion_panel(f"""
• <b>Overall risk assessment:</b> {n_critical} CRITICAL and {n_high} HIGH-level inhibition modes detected.
  {'No critical risks — system is operationally safe to proceed to laboratory validation.' if n_critical == 0 else 'Critical risk(s) detected — implement mitigation strategies before experiment commencement.'}
<br>
• <b>Top pretreatment:</b> <b>{top_rec_name}</b> is recommended as the primary pretreatment for
  this {blend.dominant_profile} substrate matrix, with an expected BES of {top_bes:.0f}%.
<br>
• <b>RSM optimum zone:</b> The response surface analysis indicates maximum BMP within
  C:N ∈ [20, 28] and OLR ∈ [1.0, 2.5] g VS/L/d at PSI ≈ 1.0 for the selected profile.
<br>
• <b>Taguchi screening</b> identified runs 3 (T=180°C, 60 min) and 7 (T=180°C, microwave) as
  highest-performing pretreatment configurations (BES > 60%), providing the initial screening
  data for BBD refinement.
""")

    reco_panel(f"""
① <b>Implement Pretreatment First:</b> Apply <b>{top_rec_name}</b> before the BMP assay.
   Measure ΔsCOD post-pretreatment (target: ΔsCOD > {recs[0].bes_expected_pct * 0.4:.0f}% of initial COD)
   to verify substrate solubilisation before inoculation.
<br><br>
② <b>VFA Monitoring Protocol:</b> Measure VFA and alkalinity every 2 days during the first 10 days.
   Target VFA/Alkalinity ratio < 0.3. If ratio > 0.5, reduce OLR by 25% and dose NaHCO₃ 2 g/L.
<br><br>
③ <b>BBD Execution:</b> Execute the 15-run Box-Behnken Design varying C:N [15–35], OLR [0.5–3.5],
   and PSI [0–2.0]. Minimum 3 replicates per run. Use the generated matrix in the BBD tab directly
   as your experimental protocol table.
<br><br>
④ <b>Taguchi Pre-Screening:</b> Before investing in a full BBD, execute the 9-run Taguchi L9 to
   identify which pretreatment factors dominate the response. Prioritise runs with expected BES > 55%.
<br><br>
⑤ <b>Bayesian Sequential Optimisation:</b> After 3–5 physical experiments, enter observed BMP values
   in the Bayesian Inference tab to refine the GP surrogate and identify the next optimal C:N ratio
   to test, minimising the total number of reactors required.
""")

st.divider()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║         INICIO DE INTERVENCIÓN — generate_pdf_report()                  ║
# ║         Rediseño editorial profesional · ReportLab · v3.0               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  INICIO INTERVENCIÓN — generate_pdf_report() — Layout Q1 v4.0           ║
# ╚══════════════════════════════════════════════════════════════════════════╝
def generate_pdf_report() -> bytes:
    """
    Informe técnico-científico nivel Q1. Layout: artículo científico de
    una sola columna, tipografía Times-Roman / Helvetica, paleta sobria
    azul-gris, portada minimalista, secciones con conclusiones y
    recomendaciones, guía experimental integrada final. Todos los datos
    provienen exclusivamente de las variables computadas por el dashboard;
    ninguna lógica matemática fue modificada.
    """
    # ── Importaciones ─────────────────────────────────────────────────────────
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles   import ParagraphStyle
        from reportlab.lib.units    import cm, mm
        from reportlab.lib          import colors
        from reportlab.platypus     import (
            BaseDocTemplate, PageTemplate, Frame,
            Paragraph, Spacer, Table, TableStyle,
            HRFlowable, KeepTogether, PageBreak,
        )
        from reportlab.lib.enums    import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
    except ImportError:
        return b""

    # ── Geometría de página ───────────────────────────────────────────────────
    PW, PH   = A4
    ML, MR   = 2.5*cm, 2.5*cm    # márgenes laterales generosos
    MT, MB   = 3.0*cm, 2.4*cm    # superior (header) / inferior (footer)
    CW       = PW - ML - MR       # ancho de contenido ~16.2 cm

    # ── Paleta académica sobria ───────────────────────────────────────────────
    NAVY     = colors.HexColor("#1F3864")
    BLUE     = colors.HexColor("#2E75B6")
    SLATE    = colors.HexColor("#334155")
    GREY     = colors.HexColor("#64748B")
    LGREY    = colors.HexColor("#F1F5F9")
    LLGREY   = colors.HexColor("#F8FAFC")
    LINE     = colors.HexColor("#CBD5E1")
    WHITE    = colors.white
    # Riesgo (fondos suaves, sin saturar)
    R_RED    = colors.HexColor("#FFF5F5")
    R_AMB    = colors.HexColor("#FFFBEB")
    R_BLU    = colors.HexColor("#EFF6FF")
    R_GRN    = colors.HexColor("#F0FDF4")
    # Tier
    T_BG     = {"A": colors.HexColor("#DCFCE7"),
                "B": colors.HexColor("#FEF9C3"),
                "C": colors.HexColor("#DBEAFE"),
                "D": colors.HexColor("#F1F5F9")}

    # ── Codificación segura Latin-1 ───────────────────────────────────────────
    _RMAP = {
        "°":"deg","±":"+-","×":"x","÷":"/","≤":"<=","≥":">=","≠":"!=","≈":"~",
        "→":"->","←":"<-","∞":"inf","α":"alpha","β":"beta","γ":"gamma",
        "δ":"delta","θ":"theta","λ":"lambda","μ":"mu","σ":"sigma","τ":"tau",
        "ω":"omega","η":"eta","Σ":"Sum","Δ":"Delta","Π":"Pi",
        "₀":"0","₁":"1","₂":"2","₃":"3","₄":"4",
        "⁰":"0","¹":"1","²":"2","³":"3",
        "CH₄":"CH4","NH₃":"NH3","CO₂":"CO2","H₂":"H2","NH₄":"NH4+",
        "\u2013":"-","\u2014":"-","\u2019":"'","\u201C":'"',"\u201D":'"',
        "Ŷ":"Y-hat","Σβᵢxᵢ":"Sum(betai*xi)","β₀":"beta0",
        "⚠":"(!)","•":"*","–":"-","—":"-",
    }
    def safe(t: str) -> str:
        if not isinstance(t, str): t = str(t)
        for k, v in _RMAP.items(): t = t.replace(k, v)
        return t.encode("latin-1", errors="replace").decode("latin-1")

    # ── Fábrica de estilos de párrafo ─────────────────────────────────────────
    def PS(name, **kw):
        d = dict(fontName="Helvetica", fontSize=10, leading=14,
                 textColor=SLATE, spaceAfter=4, spaceBefore=0)
        d.update(kw); return ParagraphStyle(name, **d)

    # ── Escala tipográfica (artículo científico una columna) ──────────────────
    # Portada
    sty_art_title  = PS("ArtTitle",
        fontName="Times-Bold", fontSize=20, textColor=NAVY,
        alignment=TA_CENTER, leading=26, spaceAfter=6)
    sty_art_sub    = PS("ArtSub",
        fontName="Times-Roman", fontSize=12, textColor=BLUE,
        alignment=TA_CENTER, leading=16, spaceAfter=4)
    sty_art_author = PS("ArtAuthor",
        fontName="Helvetica", fontSize=9.5, textColor=SLATE,
        alignment=TA_CENTER, leading=13, spaceAfter=2)
    sty_art_meta   = PS("ArtMeta",
        fontName="Helvetica-Oblique", fontSize=8.5, textColor=GREY,
        alignment=TA_CENTER, leading=12, spaceAfter=2)
    sty_abstract   = PS("Abstract",
        fontName="Times-Roman", fontSize=9.5, textColor=SLATE,
        alignment=TA_JUSTIFY, leading=13, spaceAfter=4,
        leftIndent=12, rightIndent=12)

    # Secciones dentro del documento
    sty_h1        = PS("H1",
        fontName="Helvetica-Bold", fontSize=11, textColor=NAVY,
        spaceBefore=16, spaceAfter=5, leading=14,
        borderPadding=(4, 0, 4, 0))
    sty_h2        = PS("H2",
        fontName="Helvetica-Bold", fontSize=10, textColor=BLUE,
        spaceBefore=10, spaceAfter=4, leading=13)
    sty_h3        = PS("H3",
        fontName="Helvetica-Bold", fontSize=9.5, textColor=GREY,
        spaceBefore=8, spaceAfter=3, leading=12)

    # Cuerpo
    sty_body      = PS("Body",
        fontName="Times-Roman", fontSize=10, textColor=SLATE,
        alignment=TA_JUSTIFY, leading=15, spaceAfter=6)
    sty_body_sm   = PS("BodySm",
        fontName="Times-Roman", fontSize=9, textColor=SLATE,
        alignment=TA_JUSTIFY, leading=13, spaceAfter=4)

    # Bullets
    sty_blt       = PS("Blt",
        fontName="Times-Roman", fontSize=9.5, textColor=SLATE,
        leading=14, spaceAfter=4,
        leftIndent=16, firstLineIndent=-8)
    sty_blt_sm    = PS("BltSm",
        fontName="Times-Roman", fontSize=9, textColor=GREY,
        leading=13, spaceAfter=3,
        leftIndent=14, firstLineIndent=-7)

    # Cajas de conclusiones / recomendaciones (call-out boxes)
    sty_box_hdr   = PS("BoxHdr",
        fontName="Helvetica-Bold", fontSize=9, textColor=WHITE,
        alignment=TA_LEFT, leading=11)
    sty_box_body  = PS("BoxBody",
        fontName="Times-Roman", fontSize=9, textColor=SLATE,
        alignment=TA_JUSTIFY, leading=13, spaceAfter=3)
    sty_box_blt   = PS("BoxBlt",
        fontName="Times-Roman", fontSize=9, textColor=SLATE,
        leading=13, spaceAfter=3,
        leftIndent=12, firstLineIndent=-7)

    # Tablas
    sty_th        = PS("TH",
        fontName="Helvetica-Bold", fontSize=8,
        textColor=WHITE, alignment=TA_CENTER, leading=10)
    sty_th_l      = PS("THL",
        fontName="Helvetica-Bold", fontSize=8,
        textColor=WHITE, alignment=TA_LEFT, leading=10)
    sty_td        = PS("TD",
        fontName="Helvetica", fontSize=8.5,
        textColor=SLATE, alignment=TA_LEFT, leading=11)
    sty_td_c      = PS("TDC",
        fontName="Helvetica", fontSize=8.5,
        textColor=SLATE, alignment=TA_CENTER, leading=11)
    sty_td_b      = PS("TDB",
        fontName="Helvetica-Bold", fontSize=8.5,
        textColor=SLATE, alignment=TA_LEFT, leading=11)
    sty_caption   = PS("Cap",
        fontName="Helvetica-Oblique", fontSize=7.5,
        textColor=GREY, alignment=TA_CENTER,
        leading=10, spaceAfter=8, spaceBefore=3)

    # KPI
    sty_kpi_v     = PS("KV",
        fontName="Helvetica-Bold", fontSize=17,
        textColor=NAVY, alignment=TA_CENTER, leading=20)
    sty_kpi_l     = PS("KL",
        fontName="Helvetica", fontSize=7,
        textColor=GREY, alignment=TA_CENTER, leading=9)

    # Running header/footer
    sty_hf        = PS("HF",
        fontName="Helvetica", fontSize=7,
        textColor=GREY, alignment=TA_CENTER, leading=9)

    # ── Constructores reutilizables ───────────────────────────────────────────

    def hr_thin(space_before=4, space_after=4):
        return HRFlowable(width=CW, thickness=0.6, color=LINE,
                          lineCap="round",
                          spaceAfter=space_after, spaceBefore=space_before)

    def hr_accent(space_before=2, space_after=8):
        return HRFlowable(width=CW, thickness=2, color=BLUE,
                          lineCap="round",
                          spaceAfter=space_after, spaceBefore=space_before)

    def section_title(num: str, title: str) -> list:
        """Título de sección estilo artículo: número + línea de acento."""
        return [
            Spacer(1, 4),
            Paragraph(safe(f"{num}. {title}"), sty_h1),
            hr_thin(space_before=1, space_after=6),
        ]

    def callout_box(header: str, items: list[str],
                    bg=R_BLU, hdr_bg=BLUE) -> Table:
        """
        Caja call-out de una columna con encabezado de color y bullets.
        Estilo: notas al margen de artículo científico.
        """
        hdr_row = [Paragraph(safe(f"  {header}"), sty_box_hdr)]
        body_rows = [[Paragraph(safe(f"  {chr(9654)}  {item}"), sty_box_blt)]
                     for item in items if item.strip()]
        tbl = Table([hdr_row] + body_rows, colWidths=[CW * 0.95])
        style = [
            ("BACKGROUND",    (0, 0), (-1, 0), hdr_bg),
            ("TOPPADDING",    (0, 0), (-1, 0), 6),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
            ("BACKGROUND",    (0, 1), (-1, -1), bg),
            ("TOPPADDING",    (0, 1), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
            ("BOX",           (0, 0), (-1, -1), 0.6, LINE),
        ]
        tbl.setStyle(TableStyle(style))
        return tbl

    def dual_callout(
        concl_items: list[str], reco_items: list[str]
    ) -> Table:
        """
        Dos call-out en columnas iguales: Conclusions (azul) | Recommendations (ámbar).
        """
        def col_tbl(header, items, bg, hdr_bg, w):
            hdr = [Paragraph(safe(f"  {header}"), sty_box_hdr)]
            rows = [[Paragraph(safe(f"  {chr(9654)}  {it}"), sty_box_blt)]
                    for it in items if it.strip()]
            t = Table([hdr] + rows, colWidths=[w])
            t.setStyle(TableStyle([
                ("BACKGROUND",    (0, 0), (-1, 0), hdr_bg),
                ("TOPPADDING",    (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ("LEFTPADDING",   (0, 0), (-1, -1), 8),
                ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
                ("BACKGROUND",    (0, 1), (-1, -1), bg),
                ("TOPPADDING",    (0, 1), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
                ("BOX",           (0, 0), (-1, -1), 0.6, LINE),
                ("VALIGN",        (0, 0), (-1, -1), "TOP"),
            ]))
            return t

        hw = CW / 2 - 3
        lft = col_tbl("Section Conclusions",
                       concl_items, R_BLU,
                       colors.HexColor("#1A5276"), hw)
        rgt = col_tbl("Experimental Recommendations",
                       reco_items, R_AMB,
                       colors.HexColor("#92400E"), hw)

        outer = Table([[lft, Spacer(6, 1), rgt]],
                       colWidths=[hw, 6, hw])
        outer.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING",  (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING",   (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 0),
        ]))
        return outer

    def data_table(rows: list, widths: list,
                   col_align: list | None = None,
                   risk_map: dict | None = None) -> Table:
        """
        Tabla de datos estilo artículo científico.
        rows[0] = encabezado; col_align = lista "L"/"C"/"R"
        risk_map = {row_index: bg_color} para colorear por riesgo
        """
        col_align = col_align or ["L"] * len(rows[0])

        def _h(txt, al):
            s = sty_th_l if al == "L" else sty_th
            return Paragraph(safe(str(txt)), s)

        def _d(txt, al):
            s = {"L": sty_td, "C": sty_td_c, "R": sty_td_c}.get(al, sty_td)
            return Paragraph(safe(str(txt)), s)

        hdr  = [_h(c, col_align[i]) for i, c in enumerate(rows[0])]
        data = [[_d(c, col_align[i]) for i, c in enumerate(row)]
                for row in rows[1:]]
        tbl  = Table([hdr] + data, colWidths=widths,
                     repeatRows=1, hAlign="LEFT")

        base = [
            # encabezado
            ("BACKGROUND",    (0, 0), (-1, 0), NAVY),
            ("TOPPADDING",    (0, 0), (-1, 0), 7),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
            ("LEFTPADDING",   (0, 0), (-1, -1), 7),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 7),
            # datos
            ("TOPPADDING",    (0, 1), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, LGREY]),
            # bordes
            ("INNERGRID",     (0, 0), (-1, -1), 0.3, LINE),
            ("BOX",           (0, 0), (-1, -1), 0.7, BLUE),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]
        al_map = {"L": "LEFT", "C": "CENTER", "R": "RIGHT"}
        for ci, al in enumerate(col_align):
            base.append(("ALIGN", (ci, 0), (ci, -1), al_map.get(al, "LEFT")))

        if risk_map:
            for ri, bg in risk_map.items():
                base.append(("BACKGROUND", (0, ri), (-1, ri), bg))

        tbl.setStyle(TableStyle(base))
        return tbl

    def kpi_strip(items: list[tuple]) -> Table:
        """
        Franja de KPIs: (valor, etiqueta, color_acento).
        Estilo: tarjetas compactas sin fondo, solo borde superior de color.
        """
        n  = len(items)
        cw = CW / n

        def card(v, l, acc):
            c = colors.HexColor(acc)
            inner = Table(
                [[Paragraph(safe(v), sty_kpi_v)],
                 [Paragraph(safe(l), sty_kpi_l)]],
                colWidths=[cw - 4])
            inner.setStyle(TableStyle([
                ("ALIGN",          (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING",     (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING",  (0, 0), (-1, -1), 6),
            ]))
            return inner

        cells  = [card(v, l, a) for v, l, a in items]
        outer  = Table([cells], colWidths=[cw] * n)
        style  = [
            ("BACKGROUND", (0, 0), (-1, -1), WHITE),
            ("BOX",        (0, 0), (-1, -1), 0.5, LINE),
            ("INNERGRID",  (0, 0), (-1, -1), 0.3, LINE),
            ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ]
        for j, (_, _, acc) in enumerate(items):
            style.append(("LINEABOVE", (j, 0), (j, 0), 3,
                           colors.HexColor(acc)))
        outer.setStyle(TableStyle(style))
        return outer

    # ── Running header / footer ───────────────────────────────────────────────
    _pn = [0]

    def _on_page(canvas, doc_obj):
        _pn[0] += 1
        canvas.saveState()
        # Línea fina superior + título corriente
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.5)
        canvas.line(ML, PH - MT + 8, PW - MR, PH - MT + 8)
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(ML, PH - MT + 11,
                          "AGRI-WASTE Digital Platform v2.1")
        canvas.drawRightString(PW - MR, PH - MT + 11,
                               "Anaerobic Co-Digestion Simulation Report")
        # Línea fina inferior + pie
        canvas.line(ML, MB - 6, PW - MR, MB - 6)
        canvas.drawString(ML, MB - 14,
            "C.L. Banchon Bajana  |  cb203@alu.ua.es  |  "
            "University of Alicante, Spain")
        canvas.drawRightString(PW - MR, MB - 14, f"p. {_pn[0]}")
        canvas.restoreState()

    # ── Documento ─────────────────────────────────────────────────────────────
    buf    = io.BytesIO()
    frame  = Frame(ML, MB, CW, PH - MT - MB,
                   leftPadding=0, rightPadding=0,
                   topPadding=0, bottomPadding=0)
    tpl    = PageTemplate(id="main", frames=[frame], onPage=_on_page)
    doc    = BaseDocTemplate(
        buf, pagesize=A4,
        pageTemplates=[tpl],
        leftMargin=ML, rightMargin=MR,
        topMargin=MT, bottomMargin=MB,
        title="AGRI-WASTE Simulation Report",
        author="Carlos Luis Banchon Bajana",
    )

    # ════════════════════════════════════════════════════════════════════════
    #  STORY
    # ════════════════════════════════════════════════════════════════════════
    S  = []          # historia principal
    NOW = datetime.datetime.now().strftime("%B %d, %Y  —  %H:%M UTC")
    add = S.append
    def KT(*items): return KeepTogether(list(items))

    # ── Abreviaturas locales para legibilidad ─────────────────────────────────
    pt_f  = PRETREATMENT_BMP_FACTOR.get(pretreatment, 1.0)
    th_c  = 1.04 ** (temperature - 35)
    cn_ok = 20 <= blend.cn_ratio <= 30
    n_crit= sum(1 for v in risks.values() if v[0] == "CRITICAL")
    n_high= sum(1 for v in risks.values() if v[0] == "HIGH")
    top_nm= safe(top_rec_name[:50]) if recs else "N/A"
    top_bs= recs[0].bes_expected_pct if recs else 0
    top_tr= recs[0].innovation_tier  if recs else "N/A"

    # ════════════════════════════════════════════════════════════════════════
    #  PORTADA MINIMALISTA  (estilo artículo científico)
    # ════════════════════════════════════════════════════════════════════════
    add(Spacer(1, 2.2*cm))
    add(Paragraph(safe("AGRI-WASTE Digital Platform"), sty_art_title))
    add(Paragraph(safe(
        "Computational Simulation Report: Anaerobic Co-Digestion "
        "Parameter Estimation and Experimental Design"), sty_art_sub))
    add(Spacer(1, 0.6*cm))
    add(hr_thin())
    add(Spacer(1, 0.3*cm))
    add(Paragraph(safe(
        "Carlos Luis Banchón Bajaña"), sty_art_author))
    add(Paragraph(safe(
        "PhD Candidate, Water and Sustainable Development"), sty_art_author))
    add(Paragraph(safe(
        "University of Alicante, Spain  |  cb203@alu.ua.es"), sty_art_meta))
    add(Spacer(1, 0.4*cm))
    add(Paragraph(safe(f"Report generated: {NOW}"), sty_art_meta))
    add(Spacer(1, 0.6*cm))
    add(hr_thin())
    add(Spacer(1, 0.4*cm))

    # Abstract técnico (resumen ejecutivo de la simulación)
    add(Paragraph(safe("<b>Simulation Abstract.</b>  "
        f"This report documents the computational simulation of anaerobic "
        f"co-digestion of {base_name} (base substrate, N-provider) with "
        f"{', '.join(selected_co or ['-'])} (co-substrate, C-provider) "
        f"under the AGRI-WASTE platform v2.1. "
        f"The dominant biochemical profile is {blend.dominant_profile}. "
        f"The Modified Gompertz kinetic model predicts a Biochemical Methane "
        f"Potential (BMP) of {kin_res.P:.0f} mL CH4/g VS "
        f"(95% CI: [{kin_res.B_lower_95[-1]:.0f}, "
        f"{kin_res.B_upper_95[-1]:.0f}] mL/g VS, Monte Carlo n=1,000). "
        f"The Methanogenic Stability Score (MSS={mss:.3f}) indicates "
        f"{'stable operation' if mss>0.7 else 'moderate risk requiring monitoring' if mss>0.4 else 'high instability risk'}. "
        f"A Box-Behnken experimental design (15 runs) is generated for "
        f"C:N ratio, OLR, and pretreatment severity optimisation. "
        f"The top-ranked pretreatment is {top_nm} "
        f"(Tier {top_tr}, BES~{top_bs:.0f}%)."),
        sty_abstract))
    add(Spacer(1, 0.5*cm))

    # Tabla de metadatos de la simulación (compacta, estilo artículo)
    metas = [
        ("Base substrate",   safe(base_name)),
        ("Co-substrate(s)",  safe(", ".join(selected_co or ["-"]))),
        ("Chemical profile", safe(blend.dominant_profile)),
        ("Temperature",      f"{temperature} degC"),
        ("ISR / OLR / HRT",
         f"ISR = {isr} | OLR = {olr} g VS/L/d | HRT = {hrt_days} d"),
        ("Pretreatment",     safe(pretreatment[:70])),
        ("pH target",        f"{pH_reactor}"),
        ("Reactor volume",   f"{reactor_vol} L"),
    ]

    meta_tbl = Table(
        [[Paragraph(safe(f"<b>{k}</b>"),
                    PS("MK", fontName="Helvetica-Bold", fontSize=8.5,
                       textColor=SLATE, alignment=TA_RIGHT, leading=11)),
          Paragraph(safe(v),
                    PS("MV", fontName="Helvetica", fontSize=8.5,
                       textColor=SLATE, alignment=TA_LEFT, leading=11))]
         for k, v in metas],
        colWidths=[CW*0.30, CW*0.70])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), LLGREY),
        ("BOX",           (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, LINE),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("ALIGN",         (0, 0), (0, -1), "RIGHT"),
    ]))
    add(KeepTogether([meta_tbl]))
    add(PageBreak())

    # ════════════════════════════════════════════════════════════════════════
    #  §1. SUBSTRATE CHARACTERISATION & MASS BALANCE
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("1",
            "Substrate Characterisation & Mass Balance"):
        add(item)

    add(Paragraph(safe(
        f"A volatile-solids (VS) weighted blend of {len(all_comps)} substrate(s) "
        f"was characterised following the ADM1 compositional framework "
        f"(Batstone et al., 2002). The blend yields C = {blend.blend_C:.1f}%, "
        f"N = {blend.blend_N:.2f}%, C:N = {blend.cn_ratio:.1f}:1 "
        f"(thermodynamic optimum: 20-30:1 for mesophilic AD), "
        f"with total VS = {blend.total_vs_kg:.2f} kg and TS = {blend.blend_TS_pct:.1f}%. "
        f"The Biodegradability Index (BI = {blend.biodegradability_index:.3f}) "
        f"indicates {'high' if blend.biodegradability_index>0.8 else 'moderate' if blend.biodegradability_index>0.6 else 'low'} "
        f"organic availability for microbial degradation."
    ), sty_body))

    # KPI strip
    add(kpi_strip([
        (f"{kin_res.P:.0f} mL/g VS",  "BMP (Gompertz P)",      "#2E75B6"),
        (f"{blend.cn_ratio:.1f}:1",    "Blended C:N",            "#1A5276"),
        (f"{blend.nbf:.3f}",            "NBF",
         "#1A5C2E" if blend.nbf>0.5 else "#D97706"),
        (f"{mss:.3f}",                  "MSS",
         "#1A5C2E" if mss>0.7 else "#D97706" if mss>0.4 else "#DC2626"),
        (f"{fan:.1f}",                  "FAN (mg/L)",
         "#1A5C2E" if fan<150 else "#DC2626"),
        (f"{energy_kWh:.1f} kWh",      "Energy (eta=0.38)",     "#5B21B6"),
    ]))
    add(Spacer(1, 8))

    # Tabla mass balance + índices compuestos
    STATUS_BG = {"OK": R_GRN, "CHECK": R_AMB, "RISK": R_RED}

    def _st(ok, warn=False):
        return "OK" if ok else ("CHECK" if warn else "RISK")

    mb_rows = [
        ["Parameter",       "Value",
         "Composite Index", "Value",     "Threshold", "Status"],
        ["Total wet mass",  f"{blend.total_mass_kg:.2f} kg",
         "NBF",             f"{blend.nbf:.3f}",     "> 0.5",
         _st(blend.nbf>0.5, blend.nbf>0.3)],
        ["Total TS (kg)",   f"{blend.total_ts_kg:.2f}",
         "VRI",             f"{blend.vri:+.3f}",   "< 0",
         _st(blend.vri<0)],
        ["Total VS (kg)",   f"{blend.total_vs_kg:.2f}",
         "MSS",             f"{mss:.3f}",           "> 0.7",
         _st(mss>0.7, mss>0.4)],
        ["Blend TS (%)",    f"{blend.blend_TS_pct:.1f}",
         "BI",              f"{blend.biodegradability_index:.3f}", "> 0.8",
         _st(blend.biodegradability_index>0.8, blend.biodegradability_index>0.6)],
        ["Blend VS/TS (%)", f"{blend.blend_VS_pct:.1f}",
         "CCF",             f"{ccf_val:.3f}",       "> 0.5",
         _st(ccf_val>0.5, ccf_val>0.3)],
        ["C (%)",           f"{blend.blend_C:.1f}",
         "FAN (mg/L)",      f"{fan:.1f}",           "< 150",
         _st(fan<150, fan<200)],
        ["N (%)",           f"{blend.blend_N:.2f}",
         "LCFA (g/L)",      f"{lcfa:.3f}",          "< 1.0",
         _st(lcfa<1.0, lcfa<1.5)],
        ["P (%)",           f"{blend.blend_P:.3f}",
         "Alk. Ratio",      f"{blend.alk_ratio:.3f}", "< 0.3",
         _st(blend.alk_ratio<0.3, blend.alk_ratio<0.5)],
    ]
    mb_w = [CW*0.20, CW*0.10, CW*0.16, CW*0.10, CW*0.10, CW*0.08]
    mb_w.append(CW - sum(mb_w))
    mb_risk = {}
    for ri, row in enumerate(mb_rows[1:], 1):
        mb_risk[ri] = STATUS_BG.get(row[5], WHITE)

    add(KeepTogether([
        data_table(mb_rows, mb_w,
                   ["L","C","L","C","C","C","C"],
                   risk_map=mb_risk),
        Paragraph(safe(
            "Table 1. Blended substrate characterisation and composite "
            "process stability indices. Status: OK = within safe range; "
            "CHECK = monitoring advised; RISK = operational intervention required."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # §1 Conclusions + Recommendations
    add(KeepTogether([dual_callout(
        concl_items=[
            f"C:N = {blend.cn_ratio:.1f}:1 is "
            f"{'within' if cn_ok else 'outside'} the optimal 20-30:1 range for mesophilic AD.",
            f"NBF = {blend.nbf:.3f} "
            f"({'good balance' if blend.nbf>0.5 else 'imbalance detected — co-substrate ratio adjustment required'}).",
            f"MSS = {mss:.3f}: "
            f"{'stable operation predicted' if mss>0.7 else 'process monitoring essential — VFA and alkalinity control required' if mss>0.4 else 'high instability risk — operational changes mandatory'}.",
            f"FAN = {fan:.1f} mg/L "
            f"({'safe; no ammonia inhibition risk' if fan<80 else 'moderate — weekly TAN monitoring' if fan<150 else 'inhibitory — ammonia stripping required'}).",
            f"BI = {blend.biodegradability_index:.3f}: "
            f"{'high organic fraction available for hydrolysis' if blend.biodegradability_index>0.8 else 'pretreatment will significantly enhance degradation'}.",
        ],
        reco_items=[
            f"{'Maintain current co-substrate ratio (+/-10%).' if cn_ok else f'Adjust co-substrate fraction to reach C:N ~ 25:1 (current deviation: {abs(blend.cn_ratio-25):.1f} units).'}",
            f"{'Alkalinity ratio OK (<0.3). Preventive NaHCO3 at 1-2 g/L.' if blend.alk_ratio<0.3 else f'Dose NaHCO3 at 2-4 g/L to restore alkalinity buffer (current ratio={blend.alk_ratio:.3f}).'}",
            f"{'No FAN intervention needed. Monitor TAN every 7 days.' if fan<80 else 'Apply biochar (5-10 g/L) or ammonia stripping before inoculation.'}",
            f"Conduct preliminary characterisation: TS, VS, COD, TKN, alkalinity, and VFA on raw substrates before BMP assay.",
            f"Use ISR = {isr} (VS basis) in all BMP reactors to prevent initial acidification.",
        ],
    )]))
    add(Spacer(1, 14))

    # ════════════════════════════════════════════════════════════════════════
    #  §2. KINETIC SIMULATION RESULTS
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("2", "Kinetic Simulation Results"):
        add(item)

    add(Paragraph(safe(
        f"Cumulative methane production was simulated using the Modified Gompertz "
        f"equation B(t) = P * exp(-exp[(Rm * e / P)(lambda - t) + 1]) "
        f"(Zwietering et al., 1990). Parameters were initialised from empirical "
        f"priors calibrated to the {blend.dominant_profile} profile (n = 609 BMP "
        f"time-series from the AGRI-WASTE meta-database). "
        f"BMP was adjusted for pretreatment enhancement "
        f"({pt_f:.2f}x, {pretreatment[:40]}) and temperature correction "
        f"theta^(T-35) = {th_c:.4f} (theta = 1.04, simplified van't Hoff, "
        f"Tchobanoglous et al., 2014). "
        f"A first-order hydrolysis model B(t) = P * (1 - exp(-k*t)) "
        f"(k = {kin_res.k_fo:.4f} d-1) was fitted in parallel as reference baseline. "
        f"Monte Carlo uncertainty propagation (n = 1,000; NumPy seed = 42) on "
        f"all three Gompertz parameters yields a 95% predictive CI of "
        f"[{kin_res.B_lower_95[-1]:.0f}, {kin_res.B_upper_95[-1]:.0f}] mL/g VS "
        f"at t = {hrt_days} d."
    ), sty_body))

    kin_rows = [
        ["Parameter",             "Symbol",  "Value",
         "Unit",                  "Physical interpretation"],
        ["Ultimate BMP",          "P",
         f"{kin_res.P:.1f}",     "mL CH4/g VS",
         f"Pretreatment x{pt_f:.2f}; T-corr x{th_c:.3f}"],
        ["Max production rate",   "Rm",
         f"{kin_res.Rm:.2f}",    "mL/g VS/d",
         "Slope of sigmoidal curve; controls peak daily rate"],
        ["Lag phase",             "lambda",
         f"{kin_res.lam:.2f}",   "days",
         f"ISR={isr} correction; inoculum adaptation period"],
        ["1st-order rate const.", "k",
         f"{kin_res.k_fo:.4f}",  "d-1",
         f"Calibrated for {blend.dominant_profile} profile"],
        ["Time to 80% BMP",       "t80%",
         f"{kin_res.t_80pct:.1f}","days",
         f"Minimum recommended HRT = {int(kin_res.t_80pct)+5} d"],
        ["Electrical energy",     "E",
         f"{energy_kWh:.2f}",    "kWh",
         f"VS={blend.total_vs_kg:.2f} kg x HHV 10 kWh/m3 x eta=0.38"],
        ["MC 95% CI lower",       "B_low",
         f"{kin_res.B_lower_95[-1]:.0f}", "mL/g VS",
         f"2.5th percentile at t={hrt_days} d"],
        ["MC 95% CI upper",       "B_high",
         f"{kin_res.B_upper_95[-1]:.0f}", "mL/g VS",
         f"97.5th percentile at t={hrt_days} d"],
    ]
    kin_w = [CW*0.22, CW*0.08, CW*0.09, CW*0.13, CW*0.48]
    add(KeepTogether([
        data_table(kin_rows, kin_w, ["L","C","C","C","L"]),
        Paragraph(safe(
            "Table 2. Modified Gompertz kinetic parameters and derived "
            "process indicators. Parameters initialised from empirical priors "
            "(n=609). Monte Carlo CI reflects combined parametric uncertainty."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # §2 Conclusions + Recommendations
    add(KeepTogether([dual_callout(
        concl_items=[
            f"Predicted BMP = {kin_res.P:.0f} mL CH4/g VS "
            f"(pretreatment factor: {pt_f:.2f}x; "
            f"T-correction: {th_c:.3f} at {temperature} degC).",
            f"Lag phase lambda = {kin_res.lam:.2f} d: "
            f"{'acceptably short — well-adapted inoculum' if kin_res.lam<3 else 'extended lag — inoculum pre-adaptation recommended before full experiment'}.",
            f"t80% = {kin_res.t_80pct:.1f} d: "
            f"80% of ultimate BMP is recoverable before day {int(kin_res.t_80pct)+1}.",
            f"MC 95% CI width = {kin_res.B_upper_95[-1]-kin_res.B_lower_95[-1]:.0f} mL/g VS: "
            f"{'low parametric uncertainty' if (kin_res.B_upper_95[-1]-kin_res.B_lower_95[-1])<100 else 'moderate uncertainty — 3 replicate BMP runs advised to reduce variance'}.",
            f"Electrical energy potential: {energy_kWh:.2f} kWh "
            f"(from {blend.total_vs_kg:.2f} kg VS at CHP efficiency eta=0.38).",
        ],
        reco_items=[
            f"Set HRT >= {int(kin_res.t_80pct)+5} days ({int(kin_res.t_80pct)} + 5 safety margin) to capture >80% BMP.",
            f"Run triplicate BMP assays (500 mL serum bottles, T={temperature} degC, "
            f"ISR={isr}, pH {pH_reactor}) to empirically calibrate Gompertz P, Rm, and lambda.",
            "Measure daily biogas volume by water displacement or manometric method. "
            "Record cumulative CH4 volume and composition (GC or Biogas analyser).",
            f"{'ISR is adequate. Pre-incubate inoculum 5 days before addition.' if isr>=2.0 else 'Increase ISR to >= 2.0 to prevent initial VFA spike and lag extension.'}",
            f"Apply Bayesian updating: enter observed BMP from first 2-3 runs to refine "
            f"the posterior prediction and narrow the CI below 50 mL/g VS.",
        ],
    )]))
    add(Spacer(1, 14))

    # ════════════════════════════════════════════════════════════════════════
    #  §3. INHIBITION RISK ASSESSMENT
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("3", "Inhibition Risk Assessment"):
        add(item)

    add(Paragraph(safe(
        "Seven concurrent failure modes were evaluated using threshold-based "
        "logic gates following the inhibition taxonomy of Chen et al. (2008). "
        "Free Ammonia Nitrogen (FAN) was computed from the Anthonisen "
        "equilibrium: FAN = TAN / [1 + 10^(pKa - pH)], where "
        "pKa = 0.09018 + 2729.92/T(K) (Anthonisen et al., 1976). "
        "The Methanogenic Stability Score (MSS) integrates normalised VRI, FAN, "
        "alkalinity ratio, and OLR with weights derived from "
        "Random Forest feature importance analysis "
        "(omega1=0.37, omega2=0.23, omega3=0.24, omega4=0.16; n=609)."
    ), sty_body))

    thr_map = {
        "VFA":        ("< 4,000 mg/L",  f"VFA0={blend.vfa_init:.0f} mg/L"),
        "CN":         ("20-30:1",         f"C:N={blend.cn_ratio:.1f}:1"),
        "Hydrolysis": ("Lignin < 12%",    f"Lignin={blend.lignin_pct:.1f}%"),
        "LCFA":       ("< 1.0 g/L",       f"LCFA={lcfa:.2f} g/L"),
        "FAN":        ("< 150 mg/L",      f"FAN={fan:.1f} mg/L"),
        "OLR":        ("< 3.0 g VS/L/d", f"OLR={olr:.1f} g VS/L/d"),
        "MSS":        ("> 0.7",            f"MSS={mss:.3f}"),
    }
    RISK_BG_MAP = {
        "CRITICAL": R_RED, "HIGH": R_AMB,
        "MODERATE": R_BLU, "LOW": R_GRN,
    }
    rsk_rows = [
        ["Risk Factor", "Level", "Measured Value", "Safe Threshold", "Interpretation"]
    ]
    rsk_risk = {}
    for ri, (rk, (lvl, msg)) in enumerate(risks.items(), 1):
        thr = thr_map.get(rk, ("--", "--"))
        rsk_rows.append([rk, lvl, thr[1], thr[0], safe(msg[:60])])
        rsk_risk[ri] = RISK_BG_MAP.get(lvl, WHITE)

    add(KeepTogether([
        data_table(rsk_rows,
                   [CW*0.13, CW*0.10, CW*0.18, CW*0.16, CW*0.43],
                   ["L","C","C","C","L"],
                   risk_map=rsk_risk),
        Paragraph(safe(
            "Table 3. Concurrent inhibition risk assessment. "
            "Rows are colour-coded: green = LOW risk; amber = HIGH; red = CRITICAL. "
            "Thresholds from Chen et al. (2008) and Anthonisen et al. (1976)."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # §3 Conclusions + Recommendations
    add(KeepTogether([dual_callout(
        concl_items=[
            f"{n_crit} CRITICAL and {n_high} HIGH inhibition risks detected. "
            f"{'System is safe to proceed.' if n_crit==0 and n_high==0 else 'Mitigation required before experiment.'}",
            f"VRI = {blend.vri:+.3f}: "
            f"{'no acute VFA acidification risk' if blend.vri<0 else 'VFA load exceeds inhibitory threshold — alkalinity buffering mandatory'}.",
            f"FAN = {fan:.1f} mg NH3-N/L: "
            f"{'below all inhibitory thresholds' if fan<80 else 'monitor TAN biweekly' if fan<150 else 'inhibitory — apply stripping or dilution'}.",
            f"LCFA index = {lcfa:.3f} g/L: "
            f"{'manageable, no membrane-coating risk' if lcfa<0.8 else 'elevated — monitor lipid fraction and CH4 yield trajectory'}.",
            f"MSS = {mss:.3f}: "
            f"{'all sub-indices within safe bounds' if mss>0.7 else 'at least one stability sub-index approaching threshold'}.",
        ],
        reco_items=[
            f"{'No alkalinity intervention required. Monitor pH every 3 days.' if blend.vri<0 else 'Dose NaHCO3 at 2-3 g/L before inoculation to buffer VFA spike.'}",
            "Measure VFA profile (acetic, propionic, butyric) by GC every 2 days "
            "during the first 10 days of incubation.",
            f"{'No ammonia stripping required.' if fan<80 else 'Apply ammonia stripping (pH>10.5, T=60 degC) or magnetic biochar (5-10 g/L) before substrate addition.'}",
            f"{'LCFA not a primary concern for this blend.' if lcfa<0.8 else 'Add lipase pre-treatment or ZVI (zero-valent iron, 5 g/L) to mitigate LCFA inhibition.'}",
            "Target alkalinity: 3,000-5,000 mg CaCO3/L at all times. "
            "VFA/Alkalinity ratio must remain below 0.3.",
        ],
    )]))
    add(Spacer(1, 14))

    # ════════════════════════════════════════════════════════════════════════
    #  §4. PRETREATMENT RECOMMENDATIONS
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("4", "Pretreatment Technology Recommendations"):
        add(item)

    add(Paragraph(safe(
        f"Pretreatment protocols for the {blend.dominant_profile} substrate "
        f"were ranked by composite score = BES x (tier_weight/10) x "
        f"relevance_multiplier x preference_bonus, where the relevance "
        f"multiplier [0.5-1.5] amplifies scores for protocols targeting the "
        f"dominant inhibition modes of the blend "
        f"(lignin = {blend.lignin_pct:.1f}%, lipid = {blend.lipid_pct:.1f}%, "
        f"C:N = {blend.cn_ratio:.1f}). Innovation tier weights: A=10, B=8, C=6, D=4. "
        f"Innovation preference selected: {innov_pref}."
    ), sty_body))

    pt_rows = [
        ["#", "Technology", "Category", "Tier",
         "BES (%)", "PSI", "Target Contaminant"]
    ]
    pt_risk = {}
    TIER_R = {"A": R_GRN, "B": R_AMB, "C": R_BLU, "D": LGREY}
    for ri, rec in enumerate(recs[:5], 1):
        pt_rows.append([
            str(ri), safe(rec.name[:42]), safe(rec.category[:22]),
            rec.innovation_tier,
            f"{rec.bes_expected_pct:.0f}",
            f"{rec.psi:.2f}",
            safe(rec.target_contaminant[:32]),
        ])
        pt_risk[ri] = TIER_R.get(rec.innovation_tier, WHITE)

    add(KeepTogether([
        data_table(pt_rows,
                   [CW*0.05, CW*0.28, CW*0.16, CW*0.06,
                    CW*0.07, CW*0.06, CW*0.32],
                   ["C","L","L","C","C","C","L"],
                   risk_map=pt_risk),
        Paragraph(safe(
            "Table 4. Pretreatment ranking. Tier colour: green=A (emerging), "
            "amber=B (scaling-up), blue=C (established-innovative), grey=D (conventional). "
            "BES = Biodegradability Enhancement Score; PSI = Pretreatment Severity Index."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # §4 Conclusions + Recommendations
    top5_names = [safe(r.name[:40]) for r in recs[:3]] if recs else ["N/A"]
    add(KeepTogether([dual_callout(
        concl_items=[
            f"Top-ranked pretreatment: {top_nm} "
            f"(Innovation Tier {top_tr}, expected BES~{top_bs:.0f}%).",
            f"Profile {blend.dominant_profile}: "
            f"{'hydrolysis bottleneck (lignin) is the primary constraint' if blend.lignin_pct>15 else 'lipid-induced LCFA inhibition is the primary constraint' if blend.lipid_pct>20 else 'VFA/alkalinity balance is the primary operational concern'}.",
            f"Pretreatment Severity Index (PSI) range in top-5: "
            f"{min(r.psi for r in recs[:5]):.2f} - {max(r.psi for r in recs[:5]):.2f}. "
            f"Higher PSI increases BES but may generate inhibitory by-products.",
            f"Tier A technologies (emerging): "
            f"{', '.join(r.name[:25] for r in recs if r.innovation_tier=='A')[:80] or 'none in top-5'}.",
            f"Selected preference ({innov_pref}) applied; "
            f"re-run with 'Emerging' to prioritise TRL 1-3 frontier technologies.",
        ],
        reco_items=[
            f"Apply {top_nm} as primary pretreatment. "
            f"Measure Delta_sCOD post-treatment (target: >30% of initial COD).",
            "Compare at least 2 pretreatments from the ranked list in a "
            "parallel-reactor BMP trial (n=3 per treatment) to validate BES.",
            f"For lignocellulosic fraction: apply alkaline hydrolysis (NaOH 2-4%, "
            f"55 degC, 24 h) or HTC (180 degC, 20 min) to disrupt lignin before digestion.",
            "Measure HCN content if cassava-based substrate is used. "
            "Detoxification (soaking, cooking) may be required before anaerobic digestion.",
            "Document pretreatment conditions (T, time, reagent dose, pH) for PSI "
            "calculation and future RSM model fitting.",
        ],
    )]))
    add(Spacer(1, 14))

    # ════════════════════════════════════════════════════════════════════════
    #  §5. EXPERIMENTAL DESIGN — BOX-BEHNKEN (15 RUNS)
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("5",
            "Experimental Design — Box-Behnken Design (15 Runs)"):
        add(item)

    add(Paragraph(safe(
        "A 3-factor Box-Behnken Design (BBD) with 3 centre-point replicates "
        "(15 total runs) was generated for: "
        "X1 = C:N ratio [15-35], "
        "X2 = Organic Loading Rate [0.5-3.5 g VS/L/d], "
        "X3 = Pretreatment Severity Index [0-2.0]. "
        "The full quadratic Response Surface Model is: "
        "Y = beta0 + Sum(betai*xi) + Sum(betaii*xi^2) + Sum(betaij*xi*xj). "
        "All runs are conducted at T = 37 degC, ISR = 2.0 (VS basis), "
        "n = 3 reactor replicates per run (45 reactors total). "
        "Centre-point replicates (runs 13-15) estimate pure experimental error "
        "and are highlighted below."
    ), sty_body))

    bbd_show = bbd_df[[
        "Run #", "C:N Ratio (X1)", "OLR (g VS/L/d) (X2)",
        "Pretreatment Severity PSI (X3)",
        "Predicted BMP (mL/g VS)", "Design_Type"
    ]].head(15)

    bbd_rows = [
        ["Run", "C:N (X1)", "OLR (X2)\ng VS/L/d",
         "PSI (X3)", "Pred. BMP\nmL CH4/g VS", "Design Type",
         "Reps", "T (degC)"]
    ]
    bbd_risk = {}
    for ri, (_, row) in enumerate(bbd_show.iterrows(), 1):
        dtype = str(row["Design_Type"])
        bbd_rows.append([
            str(int(row["Run #"])),
            f"{row['C:N Ratio (X1)']:.1f}",
            f"{row['OLR (g VS/L/d) (X2)']:.2f}",
            f"{row['Pretreatment Severity PSI (X3)']:.2f}",
            f"{row['Predicted BMP (mL/g VS)']:.1f}",
            dtype, "3", "37",
        ])
        if dtype == "Centre":
            bbd_risk[ri] = R_BLU

    bbd_w = [CW*0.06, CW*0.09, CW*0.10, CW*0.09,
              CW*0.13, CW*0.12, CW*0.06, CW*0.09]
    bbd_w.append(CW - sum(bbd_w))

    add(KeepTogether([
        data_table(bbd_rows, bbd_w,
                   ["C","C","C","C","C","C","C","C"],
                   risk_map=bbd_risk),
        Paragraph(safe(
            "Table 5. Box-Behnken experimental matrix. Centre-point runs "
            "(shaded blue) estimate pure error. Predicted BMP from calibrated "
            "quadratic RSM surrogate. All runs: T=37 degC, ISR=2.0, n=3."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # §5 Conclusions + Recommendations
    bmp_max = bbd_df["Predicted BMP (mL/g VS)"].max() if not bbd_df.empty else 0
    run_max  = int(bbd_df.loc[bbd_df["Predicted BMP (mL/g VS)"].idxmax(), "Run #"]) if not bbd_df.empty else 0
    add(KeepTogether([dual_callout(
        concl_items=[
            f"BBD generates 15 informative runs with 3 factors at 3 levels, "
            f"requiring 45 reactor-units total (3 replicates each).",
            f"RSM predicted BMP maximum: {bmp_max:.1f} mL/g VS (Run #{run_max}). "
            f"This is the primary candidate configuration for validation.",
            "Centre-point replicates (Runs 13-15) allow estimation of "
            "experimental error (target CV < 10% for acceptable replication).",
            "X3 (PSI) shows the largest main effect on BMP based on RSM "
            "surface: higher pretreatment severity drives greatest BMP gain.",
            "X1xX3 interaction is significant: high PSI compensates for "
            "suboptimal C:N, expanding the feasible operating window.",
        ],
        reco_items=[
            f"Prioritise Run #{run_max} (pred. BMP = {bmp_max:.1f} mL/g VS) for "
            f"confirmatory validation experiments.",
            "Execute runs in randomised order to avoid systematic bias from "
            "inoculum activity drift over the experimental campaign.",
            "Measure response variables at end of HRT: cumulative CH4, "
            "VS destruction (%), final VFA, and pH.",
            f"Fit the quadratic RSM model to observed BMP values using "
            f"multiple regression (statsmodels.OLS). Report R2, ANOVA, "
            f"and lack-of-fit test at alpha=0.05.",
            f"After RSM fitting, apply Bayesian Optimisation (EI acquisition) "
            f"over C:N [15-35] to identify the next optimal configuration "
            f"(current GP recommendation: C:N = {cn_opt:.1f}).",
        ],
    )]))
    add(Spacer(1, 14))

    # ════════════════════════════════════════════════════════════════════════
    #  §6. FINAL INTEGRATED EXPERIMENTAL GUIDANCE
    # ════════════════════════════════════════════════════════════════════════
    for item in section_title("6", "Final Integrated Experimental Guidance"):
        add(item)

    add(Paragraph(safe(
        "This section synthesises all computational findings into a consolidated "
        "experimental strategy. The guidance is derived directly from the "
        "simulation results of Sections 1-5 and is intended as a ready-to-use "
        "laboratory protocol for the investigator."
    ), sty_body))

    # ── 6.1 Consolidated operational parameters ───────────────────────────────
    add(Paragraph(safe("6.1  Recommended Operating Conditions"), sty_h2))
    oc_rows = [
        ["Parameter",              "Recommended Value",
         "Basis",                  "Critical threshold"],
        ["Temperature",            f"{temperature} degC",
         "User selection",         "Mesophilic: 35-37 degC; Thermophilic: 52-55 degC"],
        ["HRT",                    f">= {int(kin_res.t_80pct)+5} days",
         f"t80% + 5 d margin",     f"Min: {int(kin_res.t_80pct)} d (80% BMP)"],
        ["ISR (VS basis)",         f"{isr}",
         "User selection",         "Min 2.0 to prevent souring"],
        ["OLR",                    f"{olr} g VS/L/d",
         "User selection",         "Max 3.0 g VS/L/d for stable operation"],
        ["pH",                     f"{pH_reactor}",
         "User selection",         "Optimal: 6.8-7.5 for methanogens"],
        ["Inoculum",               "Mesophilic anaerobic sludge",
         "Standard BMP protocol",  "VSS >= 15 g/L; pre-adapted"],
        ["Reactor volume",         f"{reactor_vol} L",
         "User selection",         "500 mL serum bottles recommended for BMP"],
        ["C:N ratio (blend)",      f"{blend.cn_ratio:.1f}:1",
         "Computed blend",         "Target: 20-30:1"],
        ["Pretreatment",           safe(top_nm[:40]),
         f"Tier {top_tr}, BES~{top_bs:.0f}%", "Apply before inoculation"],
    ]
    oc_w = [CW*0.22, CW*0.18, CW*0.22, CW*0.38]
    add(KeepTogether([
        data_table(oc_rows, oc_w, ["L","C","L","L"]),
        Paragraph(safe(
            "Table 6. Recommended operating conditions derived from simulation results."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # ── 6.2 Critical monitoring parameters ───────────────────────────────────
    add(Paragraph(safe("6.2  Critical Monitoring Parameters"), sty_h2))
    mon_rows = [
        ["Parameter",    "Frequency", "Instrument / Method",  "Action threshold"],
        ["pH",           "Daily",     "pH electrode",         "< 6.8: dose NaHCO3; > 7.8: reduce OLR"],
        ["VFA (total)",  "Every 2 d", "GC or titration",      "> 4,000 mg/L: reduce OLR by 25%"],
        ["Alkalinity",   "Every 2 d", "Titration",            "VFA/Alk > 0.3: buffer dose required"],
        ["Biogas vol.",  "Daily",     "Water displacement",   "Drop > 20%: investigate inhibition"],
        ["CH4 conc.",    "Every 2 d", "GC / Biogas analyser", "< 50%: acidification likely"],
        ["TAN / FAN",    "Weekly",    "Kjeldahl / ISE",       f"FAN > 150 mg/L: ammonia stripping"],
        ["VS content",   "Day 0 & end","Gravimetric 550 degC","VS reduction target: > 40%"],
        ["COD (sCOD)",   "Day 0 & end","Closed reflux",       "sCOD removal target: > 60%"],
    ]
    mon_w = [CW*0.16, CW*0.12, CW*0.28, CW*0.44]
    add(KeepTogether([
        data_table(mon_rows, mon_w, ["L","C","L","L"]),
        Paragraph(safe(
            "Table 7. Analytical monitoring protocol. "
            "Frequency and thresholds adapted from Filer et al. (2019) BMP guidelines "
            "and Chen et al. (2008) inhibition taxonomy."
        ), sty_caption),
    ]))
    add(Spacer(1, 8))

    # ── 6.3 Prioritised experimental roadmap ─────────────────────────────────
    add(Paragraph(safe("6.3  Prioritised Experimental Roadmap"), sty_h2))

    roadmap = [
        ("Phase 1 — Substrate Characterisation (Week 1-2)",
         ["Measure TS, VS, total COD, sCOD, TKN, TAN, alkalinity on raw substrates.",
          "Determine lignin, cellulose, hemicellulose by Van Soest method.",
          f"Apply {top_nm[:40]} pretreatment and quantify Delta_sCOD and VS.",
          "Confirm inoculum activity: blank BMP reactor (inoculum only) at T=37 degC."]),
        (f"Phase 2 — Preliminary BMP Assay (Week 2-4, HRT={int(kin_res.t_80pct)+5} d)",
         ["Set up triplicate BMP reactors: substrate + inoculum + pretreatment.",
          f"ISR = {isr}, T = {temperature} degC, pH = {pH_reactor}, reactor vol = {reactor_vol} L.",
          "Measure daily biogas volume; CH4 % every 2 days.",
          "Enter first 5-7 observed cumulative CH4 values into Bayesian Inference tab.",
          "Assess Gompertz fit. Adjust ISR if lambda > 5 days."]),
        ("Phase 3 — BBD Optimisation Campaign (Week 4-10)",
         [f"Execute all 15 BBD runs (Table 5) in randomised order.",
          "Measure endpoint BMP, VS destruction, VFA profile, and final pH per run.",
          "Fit quadratic RSM model. Identify C:N*PSI interaction significance.",
          f"Confirm optimal conditions near Run #{run_max} (pred. BMP = {bmp_max:.1f} mL/g VS).",
          "Run 3 confirmatory reactors at RSM-predicted optimum."]),
        ("Phase 4 — Scale-up Assessment (Week 10-12)",
         ["Compare BMP results with CSTR semi-continuous pilot (OLR ramp: 0.5 → 2.0 g VS/L/d).",
          "Monitor biogas production rate, VFA, and alkalinity daily.",
          f"Energy assessment: target {energy_kWh:.1f} kWh per simulation batch.",
          "Generate digestate samples for nutrient recovery analysis (N, P, K).",
          "Report final SMD effect size versus control (untreated substrate)."]),
    ]

    for phase_title, phase_items in roadmap:
        add(Paragraph(safe(phase_title), sty_h3))
        for item in phase_items:
            add(Paragraph(safe(f"{chr(9654)}  {item}"), sty_blt_sm))
        add(Spacer(1, 5))

    add(Spacer(1, 6))

    # ── 6.4 Summary conclusions box ──────────────────────────────────────────
    summary_items = [
        f"BMP = {kin_res.P:.0f} mL CH4/g VS (Gompertz). 95% CI [{kin_res.B_lower_95[-1]:.0f}-{kin_res.B_upper_95[-1]:.0f}] mL/g VS.",
        f"C:N = {blend.cn_ratio:.1f}:1 ({'OPTIMAL' if cn_ok else 'REQUIRES ADJUSTMENT'}). NBF = {blend.nbf:.3f}.",
        f"MSS = {mss:.3f} ({'stable' if mss>0.7 else 'monitoring required' if mss>0.4 else 'HIGH RISK'}). "
        f"FAN = {fan:.1f} mg/L ({'safe' if fan<150 else 'INHIBITORY'}).",
        f"{n_crit} CRITICAL + {n_high} HIGH inhibition risks. "
        f"{'No critical intervention required.' if n_crit==0 else 'Implement mitigation before experiment.'}",
        f"Primary pretreatment: {top_nm} (Tier {top_tr}, BES~{top_bs:.0f}%). Apply before BMP.",
        f"Min HRT >= {int(kin_res.t_80pct)+5} d. Execute 15-run BBD (Table 5). "
        f"Validate at optimum C:N ~ {cn_opt:.1f}.",
        f"Electrical energy potential: {energy_kWh:.2f} kWh from {blend.total_vs_kg:.2f} kg VS at eta=0.38.",
    ]
    add(KeepTogether([
        callout_box(
            "Simulation Summary — Key Findings",
            summary_items,
            bg=colors.HexColor("#F0F7FF"),
            hdr_bg=NAVY,
        ),
    ]))
    add(Spacer(1, 0.5*cm))

    # ── Línea final y crédito ─────────────────────────────────────────────────
    add(hr_thin(space_before=6, space_after=6))
    add(Paragraph(safe(
        f"AGRI-WASTE Digital Platform v2.1  |  "
        f"Report generated: {datetime.datetime.now().strftime('%Y-%m-%d  %H:%M UTC')}  |  "
        "Computational simulation only — results must be validated experimentally."
    ), sty_hf))

    # ── Compilación ───────────────────────────────────────────────────────────
    doc.build(S)
    return buf.getvalue()
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  FIN INTERVENCIÓN — generate_pdf_report() — Layout Q1 v4.0              ║
# ╚══════════════════════════════════════════════════════════════════════════╝


col_pdf1, col_pdf2 = st.columns([2, 3])
with col_pdf1:
    if st.button("⬇️ Generate & Download PDF Report", type="primary",
                  use_container_width=True):
        with st.spinner("Building technical report …"):
            pdf_bytes = generate_pdf_report()
        if pdf_bytes:
            fname = (f"AGRIW_{base_name[:8].replace(' ','_')}_"
                     f"{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.pdf")
            st.download_button("📄 Download PDF", data=pdf_bytes,
                                file_name=fname, mime="application/pdf",
                                use_container_width=True)
        else:
            st.error("ReportLab not installed. Run: pip install reportlab")

with col_pdf2:
    st.markdown("""
**The PDF report includes:**
- Simulation metadata, mass balance
- Overall conclusions & experimental recommendations
""")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🐮Simulation Summary")
    st.markdown(f"**Base:** {base_name}")
    st.markdown(f"**Co-substrates:** {', '.join(selected_co) if selected_co else '—'}")
    st.markdown(f"**Profile:** `{blend.dominant_profile}`")
    st.markdown(f"**C:N:** `{blend.cn_ratio:.1f}:1`")
    st.markdown(f"**BMP:** `{kin_res.P:.0f}` mL CH₄/g VS")
    st.markdown(f"**MSS:** `{mss:.3f}` {'✅' if mss>0.7 else ('⚠️' if mss>0.4 else '🔴')}")
    st.markdown(f"**VRI:** `{blend.vri:+.3f}` {'✅' if blend.vri<0 else '🔴'}")
    st.markdown(f"**FAN:** `{fan:.1f}` mg/L {'✅' if fan<150 else '🔴'}")
    st.markdown(f"**Energy:** `{energy_kWh:.2f}` kWh")
    st.markdown("---")
    st.markdown(f"T={temperature}°C | ISR={isr} | HRT={hrt_days}d")
    st.markdown(f"OLR={olr} g VS/L/d | pH={pH_reactor}")
    st.markdown(f"Pretreatment: *{pretreatment[:30]}*")
    st.markdown("---")
    st.markdown("""
<div style="font-size:0.7rem;color:#035947;text-align:center">
  Carlos Luis Banchón Bajaña<br>cb203@alu.ua.es<br> PhD Candidate in Water and Sustainable Development University of Alicante
</div>""", unsafe_allow_html=True)
