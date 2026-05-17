"""
================================================================================
substrate_engine.py — AGRI-WASTE Platform v2.0
================================================================================
Module responsible for substrate characterisation, blending calculations,
mass balance, and physicochemical property computation for both base
substrates and co-substrates.

Author: Carlos Luis Banchón Bajaña (cb203@alu.ua.es)
        PhD Candidate · University of Alicante, Spain

Scientific basis:
  - ADM1 compositional framework (Batstone et al., 2002)
  - Empirical data from AnaerobicDigestion_Dataset_Classified_2.xlsx (n=609)
  - Chen et al. (2008) inhibition taxonomy
================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

# ── Physicochemical substrate database (empirically calibrated) ───────────────
# All values represent typical characterisation ranges; central estimates used.
# Units: TS (%), VS (% of TS), C (%), N (%), COD (g/L at 5% TS basis),
#        lipid (% TS), protein (% TS), carbohydrate (% TS), lignin (% TS),
#        BMP_literature (mL CH4/g VS), VFA_initial (mg/L), alkalinity (mg CaCO3/L)

SUBSTRATE_DB: Dict[str, Dict] = {
    # ── Base substrates (protein-rich / nitrogen donors) ──────────────────────
    "Swine Manure": {
        "type": "base", "profile": "Protein-rich",
        "TS": 8.5, "VS_pct_TS": 78.0,
        "C": 42.0, "N": 4.8, "P": 0.6,
        "COD_gL": 52.0, "lipid": 8.0, "protein": 30.0,
        "carbohydrate": 35.0, "lignin": 5.0, "cellulose": 18.0,
        "BMP_lit": 320.0, "VFA_init": 2800.0, "alkalinity": 4500.0,
        "NH4_N": 1800.0, "conductivity_mS": 8.2, "pH_typical": 7.2,
        "SMD": 1.08, "description": "Swine manure — protein-rich, moderate C:N",
    },
    "Swine Wastewater": {
        "type": "base", "profile": "Protein-rich",
        "TS": 2.5, "VS_pct_TS": 72.0,
        "C": 38.0, "N": 5.2, "P": 0.8,
        "COD_gL": 15.0, "lipid": 5.0, "protein": 32.0,
        "carbohydrate": 28.0, "lignin": 2.0, "cellulose": 8.0,
        "BMP_lit": 200.0, "VFA_init": 7272.0, "alkalinity": 3800.0,
        "NH4_N": 2200.0, "conductivity_mS": 12.5, "pH_typical": 7.4,
        "SMD": 4.99, "description": "Swine lagoon wastewater — high FAN risk",
    },
    "Cattle Waste": {
        "type": "base", "profile": "Protein-rich",
        "TS": 10.0, "VS_pct_TS": 80.0,
        "C": 44.0, "N": 2.8, "P": 0.4,
        "COD_gL": 65.0, "lipid": 5.0, "protein": 18.0,
        "carbohydrate": 42.0, "lignin": 12.0, "cellulose": 22.0,
        "BMP_lit": 250.0, "VFA_init": 1200.0, "alkalinity": 5200.0,
        "NH4_N": 1100.0, "conductivity_mS": 6.5, "pH_typical": 7.5,
        "SMD": 0.0, "description": "Cattle manure — moderate C:N, lower FAN",
    },
    "Cattle Wastewater": {
        "type": "base", "profile": "Protein-rich",
        "TS": 3.5, "VS_pct_TS": 74.0,
        "C": 40.0, "N": 3.0, "P": 0.45,
        "COD_gL": 18.0, "lipid": 4.0, "protein": 20.0,
        "carbohydrate": 38.0, "lignin": 6.0, "cellulose": 12.0,
        "BMP_lit": 180.0, "VFA_init": 900.0, "alkalinity": 3500.0,
        "NH4_N": 850.0, "conductivity_mS": 5.8, "pH_typical": 7.3,
        "SMD": 0.0, "description": "Cattle lagoon wastewater — dilute",
    },
    "Fish Processing Waste": {
        "type": "base", "profile": "Lipid-rich",
        "TS": 22.0, "VS_pct_TS": 82.0,
        "C": 50.0, "N": 10.5, "P": 1.8,
        "COD_gL": 160.0, "lipid": 28.0, "protein": 45.0,
        "carbohydrate": 8.0, "lignin": 1.0, "cellulose": 2.0,
        "BMP_lit": 620.0, "VFA_init": 420.0, "alkalinity": 2800.0,
        "NH4_N": 950.0, "conductivity_mS": 15.0, "pH_typical": 6.8,
        "SMD": 9.07, "description": "Fish processing waste — high LCFA + FAN risk",
    },
    # ── Co-substrates (C-rich / lignocellulosic or starch donors) ────────────
    "Cassava Peel": {
        "type": "cosubstrate", "profile": "Carbohydrate/Starch-rich",
        "TS": 25.0, "VS_pct_TS": 92.0,
        "C": 42.5, "N": 1.2, "P": 0.18,
        "COD_gL": 200.0, "lipid": 1.5, "protein": 7.5,
        "carbohydrate": 72.0, "lignin": 8.0, "cellulose": 20.0,
        "BMP_lit": 290.0, "VFA_init": 450.0, "alkalinity": 800.0,
        "NH4_N": 120.0, "conductivity_mS": 1.8, "pH_typical": 5.8,
        "SMD": 0.0, "description": "Cassava peel — starch-rich, HCN cyanide risk",
    },
    "Coconut Husk Fiber": {
        "type": "cosubstrate", "profile": "Lignocellulosic-rich",
        "TS": 88.0, "VS_pct_TS": 90.0,
        "C": 47.0, "N": 0.6, "P": 0.08,
        "COD_gL": 180.0, "lipid": 1.0, "protein": 4.0,
        "carbohydrate": 30.0, "lignin": 42.0, "cellulose": 36.0,
        "BMP_lit": 100.0, "VFA_init": 180.0, "alkalinity": 400.0,
        "NH4_N": 45.0, "conductivity_mS": 0.9, "pH_typical": 6.2,
        "SMD": 0.0, "description": "Coconut husk — high lignin (42%), hydrolysis bottleneck",
    },
    "Plantain Peel": {
        "type": "cosubstrate", "profile": "Carbohydrate/Starch-rich",
        "TS": 15.0, "VS_pct_TS": 88.0,
        "C": 40.0, "N": 1.6, "P": 0.22,
        "COD_gL": 150.0, "lipid": 2.0, "protein": 10.0,
        "carbohydrate": 65.0, "lignin": 10.0, "cellulose": 18.0,
        "BMP_lit": 300.0, "VFA_init": 320.0, "alkalinity": 1200.0,
        "NH4_N": 85.0, "conductivity_mS": 2.5, "pH_typical": 5.5,
        "SMD": 0.0, "description": "Plantain peel — rapidly fermentable, VFA risk",
    },
    "Sugar Cane Bagasse": {
        "type": "cosubstrate", "profile": "Lignocellulosic-rich",
        "TS": 50.0, "VS_pct_TS": 92.0,
        "C": 45.0, "N": 0.45, "P": 0.06,
        "COD_gL": 160.0, "lipid": 0.5, "protein": 2.8,
        "carbohydrate": 45.0, "lignin": 22.0, "cellulose": 40.0,
        "BMP_lit": 150.0, "VFA_init": 150.0, "alkalinity": 350.0,
        "NH4_N": 30.0, "conductivity_mS": 0.6, "pH_typical": 6.5,
        "SMD": 0.0, "description": "Bagasse — lignocellulosic, pretreatment mandatory",
    },
    "Corn Stover": {
        "type": "cosubstrate", "profile": "Lignocellulosic-rich",
        "TS": 80.0, "VS_pct_TS": 90.0,
        "C": 44.0, "N": 0.9, "P": 0.12,
        "COD_gL": 170.0, "lipid": 1.2, "protein": 5.5,
        "carbohydrate": 40.0, "lignin": 18.0, "cellulose": 38.0,
        "BMP_lit": 200.0, "VFA_init": 200.0, "alkalinity": 500.0,
        "NH4_N": 55.0, "conductivity_mS": 1.2, "pH_typical": 6.3,
        "SMD": 0.0, "description": "Corn stover — C-rich, benefits from HTC or alkaline pretreatment",
    },
}


@dataclass
class SubstrateComposition:
    """
    Represents the physicochemical characterisation of a substrate blend.
    All mass-weighted averages are computed in __post_init__.
    """
    name:            str
    mass_kg:         float           # wet mass added (kg)
    properties:      Dict            # from SUBSTRATE_DB

    # Derived
    vs_mass_kg:      float = field(init=False)
    ts_mass_kg:      float = field(init=False)
    cn_ratio:        float = field(init=False)
    nbf:             float = field(init=False)  # Nutrient Balance Factor

    def __post_init__(self):
        p = self.properties
        self.ts_mass_kg  = self.mass_kg * p["TS"] / 100
        self.vs_mass_kg  = self.ts_mass_kg * p["VS_pct_TS"] / 100
        self.cn_ratio    = p["C"] / max(p["N"], 0.01)
        self.nbf         = 1 - abs(self.cn_ratio - 25.0) / 25.0


class BlendCalculator:
    """
    Computes mass-weighted physicochemical properties of a multi-substrate
    co-digestion blend, following the ADM1 compositional input framework
    (Batstone et al., 2002).

    Methods
    -------
    compute_blend(substrates, fractions) → BlendResult
    compute_vfa_risk(blend_vfa) → VFARisk
    compute_fan(NH4_N, T_C, pH) → float
    compute_lcfa_index(lipid_pct, VS_kgday) → float
    """

    VFA_THRESHOLD_INHIBITORY:  float = 4_000.0   # mg/L (Chen et al., 2008)
    VFA_THRESHOLD_CRITICAL:    float = 8_000.0   # mg/L
    FAN_THRESHOLD_INHIBITORY:  float = 150.0     # mg NH3-N/L
    CN_OPTIMAL:                float = 25.0      # dimensionless

    def compute_blend(
        self,
        compositions: List[SubstrateComposition],
        fractions:    Optional[List[float]] = None,
    ) -> "BlendResult":
        """
        Compute mass-weighted blend properties.

        Parameters
        ----------
        compositions : List of SubstrateComposition objects
        fractions    : VS-basis mixing fractions (must sum to 1); if None, uses
                       proportional VS mass fractions

        Returns
        -------
        BlendResult dataclass with all computed indicators
        """
        if fractions is None:
            total_vs = sum(c.vs_mass_kg for c in compositions)
            fractions = [c.vs_mass_kg / total_vs for c in compositions]

        fractions = np.array(fractions, dtype=float)
        fractions /= fractions.sum()  # normalise

        def w_avg(key: str) -> float:
            return float(np.sum([f * c.properties[key]
                                 for f, c in zip(fractions, compositions)]))

        total_mass_kg  = sum(c.mass_kg    for c in compositions)
        total_ts_kg    = sum(c.ts_mass_kg for c in compositions)
        total_vs_kg    = sum(c.vs_mass_kg for c in compositions)

        blend_C        = w_avg("C")
        blend_N        = w_avg("N")
        blend_P        = w_avg("P")
        blend_TS       = total_ts_kg / total_mass_kg * 100
        blend_VS_pct   = total_vs_kg / total_ts_kg * 100 if total_ts_kg > 0 else 0
        blend_CN       = blend_C / max(blend_N, 0.01)
        blend_BMP      = w_avg("BMP_lit")
        blend_VFA      = w_avg("VFA_init")
        blend_alk      = w_avg("alkalinity")
        blend_NH4      = w_avg("NH4_N")
        blend_lipid    = w_avg("lipid")
        blend_protein  = w_avg("protein")
        blend_carbo    = w_avg("carbohydrate")
        blend_lignin   = w_avg("lignin")

        # Composite indices
        nbf   = 1 - abs(blend_CN - self.CN_OPTIMAL) / self.CN_OPTIMAL
        vri   = (blend_VFA - self.VFA_THRESHOLD_INHIBITORY) / self.VFA_THRESHOLD_INHIBITORY
        alk_ratio = blend_VFA / max(blend_alk, 1.0)

        # Biodegradability index (simplified Buswell & Müller, 1952)
        # BI = (VS - lignin_fraction × VS) / VS  ≈ 1 - lignin_pct/100
        bi = 1.0 - blend_lignin / 100.0

        # Profile assignment
        profiles = [c.properties["profile"] for c in compositions]
        dominant_profile = max(set(profiles), key=profiles.count)

        return BlendResult(
            total_mass_kg  = total_mass_kg,
            total_ts_kg    = total_ts_kg,
            total_vs_kg    = total_vs_kg,
            blend_TS_pct   = blend_TS,
            blend_VS_pct   = blend_VS_pct,
            blend_C        = blend_C,
            blend_N        = blend_N,
            blend_P        = blend_P,
            cn_ratio       = blend_CN,
            bmp_weighted   = blend_BMP,
            vfa_init       = blend_VFA,
            alkalinity     = blend_alk,
            alk_ratio      = alk_ratio,
            nh4_n          = blend_NH4,
            lipid_pct      = blend_lipid,
            protein_pct    = blend_protein,
            carbohydrate_pct = blend_carbo,
            lignin_pct     = blend_lignin,
            nbf            = nbf,
            vri            = vri,
            biodegradability_index = bi,
            dominant_profile = dominant_profile,
            fractions      = fractions.tolist(),
            substrate_names= [c.name for c in compositions],
        )

    @staticmethod
    def compute_fan(nh4_n_mgL: float, T_C: float, pH: float) -> float:
        """
        Free Ammonia Nitrogen (FAN) calculation (Anthonisen et al., 1976).
        FAN = TAN / [1 + 10^(pKa - pH)]
        pKa = 0.09018 + 2729.92 / T(K)

        Parameters
        ----------
        nh4_n_mgL : Total ammonia nitrogen [mg NH4-N/L]
        T_C       : Operating temperature [°C]
        pH        : Reactor pH

        Returns
        -------
        FAN concentration [mg NH3-N/L]
        """
        T_K = T_C + 273.15
        pKa = 0.09018 + 2729.92 / T_K
        fan = nh4_n_mgL / (1.0 + 10.0 ** (pKa - pH))
        return float(fan)

    @staticmethod
    def compute_lcfa_index(lipid_pct: float, vs_kg: float,
                           volume_L: float = 10.0) -> float:
        """
        Estimated LCFA accumulation index (Angelidaki & Ahring, 1992).
        LCFA [g/L] ≈ lipid_fraction × VS_mass × MW_palmitate / (reactor_volume)
        Conservative estimate using palmitate (C16:0) as dominant LCFA.
        """
        lcfa_g = (lipid_pct / 100.0) * vs_kg * 1000 * 0.025  # 25 g LCFA/kg VS (typical)
        return float(lcfa_g / volume_L)

    @staticmethod
    def compute_msi(bmp_observed: float,
                    substrate_bmps: List[float],
                    fractions: List[float]) -> float:
        """
        Methane Synergy Index (MSI).
        MSI = BMP_obs / Σᵢ xᵢ × BMP_mono,i
        MSI > 1 → positive synergy; MSI < 1 → antagonism.
        """
        expected = sum(f * b for f, b in zip(fractions, substrate_bmps))
        return float(bmp_observed / max(expected, 1e-6))

    @staticmethod
    def compute_ccf(cn1: float, cn2: float, ts1: float, ts2: float,
                    alk_compat: float = 0.8,
                    alpha: float = 0.5, beta: float = 0.3, gamma: float = 0.2) -> float:
        """
        Co-Digestion Compatibility Factor (CCF) (Banchón Bajaña, 2025).
        CCF = α(1 - |CN1 - CN2|/CN_opt) + β(1 - |TS1 - TS2|/TS_max) + γ·Φ_alk
        Weights: α + β + γ = 1
        """
        cn_opt  = 25.0
        ts_max  = 90.0
        term_cn = 1.0 - abs(cn1 - cn2) / cn_opt
        term_ts = 1.0 - abs(ts1 - ts2) / ts_max
        ccf     = alpha * term_cn + beta * term_ts + gamma * alk_compat
        return float(np.clip(ccf, -1.0, 1.0))

    @staticmethod
    def compute_mss(vri: float, fan: float, alk_ratio: float, olr: float,
                    weights: Tuple = (0.37, 0.23, 0.24, 0.16)) -> float:
        """
        Methanogenic Stability Score (MSS).
        MSS = ω₁(1-VRI_norm) + ω₂(1-FAN_norm) + ω₃(1-ALK_ratio_norm) + ω₄(1-OLR_norm)
        Weights derived from RF feature importances (empirical, n=609).
        MSS > 0.7: stable; 0.4–0.7: monitor; < 0.4: high failure risk.
        """
        vri_norm  = np.clip((vri + 1) / 3.0, 0, 1)    # map [-1,2] → [0,1]
        fan_norm  = np.clip(fan / 300.0, 0, 1)          # 300 mg/L = severe threshold
        alk_norm  = np.clip(alk_ratio / 0.8, 0, 1)      # ratio > 0.8 → instability
        olr_norm  = np.clip(olr / 4.0, 0, 1)            # 4 g VS/L/d = overload
        w = weights
        mss = (w[0] * (1 - vri_norm) + w[1] * (1 - fan_norm) +
               w[2] * (1 - alk_norm) + w[3] * (1 - olr_norm))
        return float(np.clip(mss, 0, 1))


@dataclass
class BlendResult:
    """Complete physicochemical characterisation of a co-digestion blend."""
    # Mass balance
    total_mass_kg:   float
    total_ts_kg:     float
    total_vs_kg:     float
    blend_TS_pct:    float
    blend_VS_pct:    float
    # Elemental composition
    blend_C:         float
    blend_N:         float
    blend_P:         float
    cn_ratio:        float
    # Process variables
    bmp_weighted:    float
    vfa_init:        float
    alkalinity:      float
    alk_ratio:       float
    nh4_n:           float
    lipid_pct:       float
    protein_pct:     float
    carbohydrate_pct:float
    lignin_pct:      float
    # Composite indices
    nbf:                   float  # Nutrient Balance Factor
    vri:                   float  # VFA Risk Index
    biodegradability_index:float
    # Metadata
    dominant_profile: str
    fractions:        List[float]
    substrate_names:  List[str]

    def to_dict(self) -> Dict:
        from dataclasses import asdict
        return asdict(self)

    def risk_summary(self) -> Dict[str, str]:
        """Human-readable risk classification for dashboard display."""
        risks = {}
        # VFA risk
        if self.vri > 1.0:
            risks["VFA"] = ("CRITICAL", "VFA > 8,000 mg/L — severe acidification risk")
        elif self.vri > 0.0:
            risks["VFA"] = ("HIGH", "VFA > 4,000 mg/L — pH monitoring required")
        elif self.vri > -0.5:
            risks["VFA"] = ("MODERATE", "VFA 2,000–4,000 mg/L — buffering recommended")
        else:
            risks["VFA"] = ("LOW", "VFA < 2,000 mg/L — stable operation expected")
        # CN balance
        if self.cn_ratio < 15:
            risks["CN"] = ("HIGH", f"C:N = {self.cn_ratio:.1f} — N excess, FAN risk")
        elif self.cn_ratio > 35:
            risks["CN"] = ("MODERATE", f"C:N = {self.cn_ratio:.1f} — N deficiency, add N source")
        else:
            risks["CN"] = ("LOW", f"C:N = {self.cn_ratio:.1f} — within optimal range [15–35]")
        # Lignin / hydrolysis
        if self.lignin_pct > 25:
            risks["Hydrolysis"] = ("HIGH", f"Lignin = {self.lignin_pct:.1f}% — pretreatment mandatory")
        elif self.lignin_pct > 12:
            risks["Hydrolysis"] = ("MODERATE", f"Lignin = {self.lignin_pct:.1f}% — pretreatment recommended")
        else:
            risks["Hydrolysis"] = ("LOW", f"Lignin = {self.lignin_pct:.1f}% — hydrolysis not limiting")
        # LCFA
        if self.lipid_pct > 20:
            risks["LCFA"] = ("HIGH", f"Lipid = {self.lipid_pct:.1f}% — LCFA inhibition risk")
        else:
            risks["LCFA"] = ("LOW", f"Lipid = {self.lipid_pct:.1f}% — LCFA manageable")
        return risks
