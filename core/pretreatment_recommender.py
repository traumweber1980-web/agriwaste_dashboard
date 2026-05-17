"""
================================================================================
pretreatment_recommender.py — AGRI-WASTE Platform v2.0
================================================================================
Rule-based + NLP-informed pretreatment recommendation engine.
Integrates the Innovation Tier taxonomy from the Pretreatment Knowledge Layer
(Banchón Bajaña, 2025) and the empirical BMP enhancement factors.
================================================================================
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class PretreatmentRecommendation:
    """Structured pretreatment recommendation output."""
    name:              str
    category:          str
    innovation_tier:   str   # A, B, C, D, E
    bes_expected_pct:  float # Biodegradability Enhancement Score [%]
    psi:               float # Pretreatment Severity Index
    rationale:         str
    target_contaminant:str
    operating_conditions: str
    scalability:       str
    reference:         str


# Knowledge Layer — 38 records mapped to substrate profile
PRETREATMENT_KNOWLEDGE: Dict[str, List[PretreatmentRecommendation]] = {
    "Protein-rich": [
        PretreatmentRecommendation(
            name="Biochar Addition (magnetic, 5–10 g/L)",
            category="Nanomaterial / Adsorption", innovation_tier="A",
            bes_expected_pct=42.0, psi=0.2,
            rationale="Hydrochar mediates DIET; adsorbs FAN on O-functional groups (Zhao et al., 2015)",
            target_contaminant="Free Ammonia Nitrogen (FAN)",
            operating_conditions="5–10 g/L, no additional energy input",
            scalability="Pilot to full-scale; biochar regenerable",
            reference="Zhao et al. (2015), Bioresource Technology",
        ),
        PretreatmentRecommendation(
            name="Thermal (120°C, 30 min autoclave)",
            category="Thermal", innovation_tier="D",
            bes_expected_pct=45.0, psi=1.2,
            rationale="Protein denaturation increases sCOD; reduces pathogen load",
            target_contaminant="Recalcitrant proteins, pathogens",
            operating_conditions="120°C, 30 min, 1.5 bar",
            scalability="Fully commercial (WAS thermal hydrolysis)",
            reference="Carrere et al. (2010), J. Hazardous Materials",
        ),
        PretreatmentRecommendation(
            name="Ultrasound (20 kHz, 16 min, 0.88 W/mL)",
            category="Physical", innovation_tier="B",
            bes_expected_pct=85.0, psi=0.8,
            rationale="Cavitation induces cell disruption → sCOD ↑ 300–500%; highest BMP factor (1.85×) in DB",
            target_contaminant="Flocculent sludge, protein matrices",
            operating_conditions="20 kHz, 0.88 W/mL, 16 min",
            scalability="Lab to pilot; energy-intensive at scale",
            reference="Empirical DB (n=9, mean BMP=4678 mL/g VS)",
        ),
        PretreatmentRecommendation(
            name="Ammonia Stripping (pH>10.5, 60°C)",
            category="Physical-Chemical", innovation_tier="D",
            bes_expected_pct=25.0, psi=0.9,
            rationale="Direct FAN removal; reduces inhibitory TAN to <2000 mg/L",
            target_contaminant="Free Ammonia Nitrogen (FAN)",
            operating_conditions="pH >10.5, T=60°C, air:liquid=200:1",
            scalability="Commercial technology",
            reference="Anthonisen et al. (1976)",
        ),
        PretreatmentRecommendation(
            name="Cold Plasma DBD (10 min)",
            category="Non-thermal Plasma", innovation_tier="A",
            bes_expected_pct=60.0, psi=0.3,
            rationale="Reactive species degrade inhibitory compounds; no thermal damage to methanogens",
            target_contaminant="Refractory organics, ammonia",
            operating_conditions="DBD reactor, 10 min exposure",
            scalability="TRL 3–4; emerging",
            reference="Banchón Bajaña (2025) Innovation Tier A",
        ),
    ],
    "Lipid-rich": [
        PretreatmentRecommendation(
            name="Enzymatic Lipase (Novozym 51032, 0.5 g/L, 37°C, 6h)",
            category="Enzymatic", innovation_tier="C",
            bes_expected_pct=38.0, psi=0.4,
            rationale="Hydrolyses triglycerides → prevents LCFA membrane coating of archaea",
            target_contaminant="Long-Chain Fatty Acids (LCFA)",
            operating_conditions="0.5 g/L, 37°C, 6h pre-incubation",
            scalability="Lab-pilot; enzyme cost limiting",
            reference="Angelidaki & Ahring (1992)",
        ),
        PretreatmentRecommendation(
            name="Ultrasonication + Low-T Thermal (70°C, 1h)",
            category="Physical / Combined", innovation_tier="B",
            bes_expected_pct=55.0, psi=0.7,
            rationale="Emulsification of fats; prevents cell-membrane coating; β-oxidation acceleration",
            target_contaminant="Emulsified lipids, LCFA",
            operating_conditions="25 kHz 20 min + 70°C 1h sequential",
            scalability="Pilot-scale; moderate energy",
            reference="Empirical DB (Lipid-rich, n=42)",
        ),
        PretreatmentRecommendation(
            name="Magnetite NP + DIET Stimulation",
            category="Nanomaterial / Bioelectrochemical", innovation_tier="A",
            bes_expected_pct=75.0, psi=0.1,
            rationale="Fe3O4 conductive surface mediates DIET between LCFA oxidisers and methanogens",
            target_contaminant="Inhibitory LCFA, syntrophic limitations",
            operating_conditions="10–20 mM Fe3O4, no external energy",
            scalability="TRL 4–5; promising",
            reference="Cruz Viggi et al. (2014), ES&T",
        ),
        PretreatmentRecommendation(
            name="Hydrothermal Carbonisation (200°C, 15 min)",
            category="Thermochemical", innovation_tier="B",
            bes_expected_pct=50.0, psi=1.5,
            rationale="HTC solubilises fat globules; reduces LCFA crystallinity",
            target_contaminant="Solid fat fractions",
            operating_conditions="200°C, 15 min, pressurised HTC reactor",
            scalability="Pilot commercial (HTC well-established)",
            reference="Banchón Bajaña (2025) Knowledge Layer",
        ),
    ],
    "Lignocellulosic-rich": [
        PretreatmentRecommendation(
            name="Alkaline Hydrolysis (NaOH 4%, 55°C, 24h)",
            category="Chemical", innovation_tier="D",
            bes_expected_pct=65.0, psi=0.9,
            rationale="Saponification disrupts crystalline lignin → cellulose accessibility ↑↑",
            target_contaminant="Crystalline lignin",
            operating_conditions="NaOH 4% w/v, 55°C, 24h",
            scalability="Commercial; NaOH cost manageable",
            reference="Carrere et al. (2010)",
        ),
        PretreatmentRecommendation(
            name="Hydrothermal (180–200°C, 20–30 min)",
            category="Thermochemical", innovation_tier="B",
            bes_expected_pct=70.0, psi=1.6,
            rationale="Hemicellulose solubilisation; partial lignin removal; 70% BES increase",
            target_contaminant="Hemicellulose, partial lignin",
            operating_conditions="180–200°C, 15–30 min saturated steam",
            scalability="Pilot-commercial",
            reference="Empirical DB (Lignocellulosic, n=67)",
        ),
        PretreatmentRecommendation(
            name="Cellulase Cocktail (Celluclast 1.5L, 0.5 FPU/g VS)",
            category="Enzymatic", innovation_tier="C",
            bes_expected_pct=38.0, psi=0.3,
            rationale="Enzymatic hydrolysis of crystalline cellulose after lignin removal",
            target_contaminant="Crystalline cellulose",
            operating_conditions="0.5 FPU/g VS, 50°C, 24–48h",
            scalability="Lab; high enzyme cost at scale",
            reference="Banchón Bajaña (2025) Knowledge Layer",
        ),
        PretreatmentRecommendation(
            name="Cold Plasma (Non-thermal, 5 min, DBD)",
            category="Non-thermal Plasma", innovation_tier="A",
            bes_expected_pct=60.0, psi=0.2,
            rationale="Reactive O/N species oxidise lignin without inhibitor generation",
            target_contaminant="Lignin shield, phenolics",
            operating_conditions="DBD, 5 min, atmospheric pressure",
            scalability="TRL 3; emerging Vision 2030",
            reference="Banchón Bajaña (2025) Innovation Tier A",
        ),
        PretreatmentRecommendation(
            name="Pulsed Electric Field (40 kV/cm, 1 ms)",
            category="Electrokinetic", innovation_tier="B",
            bes_expected_pct=50.0, psi=0.5,
            rationale="Electroporation of plant cell walls; disintegrates lignocellulosic structure",
            target_contaminant="Cell wall matrix",
            operating_conditions="40 kV/cm, 1 ms pulse width, 20 pulses",
            scalability="Pilot; commercial PEF equipment available",
            reference="Empirical DB Innovation Tier B",
        ),
    ],
    "Carbohydrate/Starch-rich": [
        PretreatmentRecommendation(
            name="NaHCO₃ Buffering (2–3 g/L) + Staged OLR",
            category="Chemical / Process Control", innovation_tier="D",
            bes_expected_pct=20.0, psi=0.1,
            rationale="Prevents kinetic decoupling (pH < 6.5) during rapid acidogenesis",
            target_contaminant="VFA accumulation, acidification",
            operating_conditions="2–3 g/L NaHCO3; stage OLR 25→50→100%",
            scalability="Commercial, low cost",
            reference="Chen et al. (2008)",
        ),
        PretreatmentRecommendation(
            name="Enzymatic Amylase (0.3 g/L, 55°C, 4h)",
            category="Enzymatic", innovation_tier="C",
            bes_expected_pct=40.0, psi=0.3,
            rationale="Starch gelatinisation; improves accessibility for acidogens",
            target_contaminant="Starch, amylose, amylopectin",
            operating_conditions="0.3 g/L amylase, 55°C, 4h",
            scalability="Lab-pilot",
            reference="Banchón Bajaña (2025) Knowledge Layer",
        ),
        PretreatmentRecommendation(
            name="Microwave Irradiation (700W, 5 min, 80°C)",
            category="Physical", innovation_tier="B",
            bes_expected_pct=55.0, psi=0.6,
            rationale="Rapid gelatinisation + selective heating disrupts cell wall",
            target_contaminant="Starch, polysaccharides",
            operating_conditions="700W, target 80°C, 5 min",
            scalability="Pilot",
            reference="Empirical DB Tier B",
        ),
        PretreatmentRecommendation(
            name="Machine Learning OLR Control (ANN feedback)",
            category="AI-Driven Process Control", innovation_tier="A",
            bes_expected_pct=30.0, psi=0.0,
            rationale="Real-time OLR adjustment minimises VFA accumulation without chemical input",
            target_contaminant="VFA/alkalinity imbalance",
            operating_conditions="Sensor array + ANN/PID controller",
            scalability="TRL 4; digital twin integration",
            reference="Cai et al. (2021), Bioresource Technology",
        ),
    ],
    "Mixed/Complex": [
        PretreatmentRecommendation(
            name="Ozonation (O₃, 10 mg/L, 30 min)",
            category="Advanced Oxidation", innovation_tier="B",
            bes_expected_pct=35.0, psi=0.7,
            rationale="Oxidises refractory micropollutants; increases sCOD",
            target_contaminant="Pharmaceuticals, PPCPs, xenobiotics",
            operating_conditions="O3 10 mg/L, 30 min contact, pH 7–8",
            scalability="Commercial (water treatment)", reference="DB Tier B",
        ),
        PretreatmentRecommendation(
            name="Electro-Fenton (Fe²⁺/H₂O₂, 10 mA/cm²)",
            category="Advanced Oxidation / Electrochemical", innovation_tier="A",
            bes_expected_pct=60.0, psi=1.0,
            rationale="•OH radical generation destroys refractory COD",
            target_contaminant="Refractory COD, xenobiotics",
            operating_conditions="10 mA/cm², Fe²⁺ 0.3 mM, pH 3",
            scalability="TRL 5; pilot systems operational",
            reference="Banchón Bajaña (2025) Knowledge Layer",
        ),
        PretreatmentRecommendation(
            name="Mechanical Milling (<5mm) + Thermal (90°C, 20 min)",
            category="Physical / Thermal Combined", innovation_tier="D",
            bes_expected_pct=22.0, psi=0.5,
            rationale="Surface area maximisation; no chemical input required",
            target_contaminant="Heterogeneous particle matrix",
            operating_conditions="<5mm grinding + 90°C 20 min",
            scalability="Commercial", reference="Chen et al. (2008)",
        ),
        PretreatmentRecommendation(
            name="MXene Nanosheet Adsorption",
            category="2D Nanomaterial", innovation_tier="A",
            bes_expected_pct=55.0, psi=0.1,
            rationale="Ti₃C₂Tx MXene adsorbs micropollutants with high surface area",
            target_contaminant="PPCPs, heavy metals",
            operating_conditions="0.1–0.5 g/L, neutral pH, 1h",
            scalability="TRL 2–3; Vision 2030",
            reference="Banchón Bajaña (2025) Innovation Tier A",
        ),
    ],
}


class PretreatmentRecommender:
    """
    Recommends pretreatment technologies based on substrate profile,
    lignin content, lipid content, VRI risk, and innovation preference.
    """

    TIER_WEIGHTS = {"A": 10, "B": 8, "C": 6, "D": 4, "E": 2}

    def recommend(
        self,
        profile:      str,
        lignin_pct:   float,
        lipid_pct:    float,
        cn_ratio:     float,
        vri:          float,
        innovation_preference: str = "Balanced",  # "Emerging", "Proven", "Balanced"
        top_n:        int = 4,
    ) -> List[PretreatmentRecommendation]:
        """
        Returns ranked list of pretreatment recommendations.

        Ranking score = BES × tier_weight × relevance_bonus
        """
        candidates = PRETREATMENT_KNOWLEDGE.get(profile, PRETREATMENT_KNOWLEDGE["Mixed/Complex"])

        scored = []
        for rec in candidates:
            tier_w    = self.TIER_WEIGHTS.get(rec.innovation_tier, 4)
            relevance = self._compute_relevance(rec, lignin_pct, lipid_pct, cn_ratio, vri)

            # Innovation preference adjustment
            if innovation_preference == "Emerging" and rec.innovation_tier in ("A", "B"):
                pref_bonus = 1.5
            elif innovation_preference == "Proven" and rec.innovation_tier in ("C", "D"):
                pref_bonus = 1.5
            else:
                pref_bonus = 1.0

            score = rec.bes_expected_pct * (tier_w / 10) * relevance * pref_bonus
            scored.append((score, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [rec for _, rec in scored[:top_n]]

    def _compute_relevance(
        self, rec: PretreatmentRecommendation,
        lignin_pct: float, lipid_pct: float,
        cn_ratio: float, vri: float,
    ) -> float:
        """Computes a [0.5–1.5] relevance multiplier based on substrate properties."""
        r = 1.0
        cat = rec.category.lower()

        # Boost ligno-targeted pretreatments for high-lignin substrates
        if "alkalin" in cat or "hydrothermal" in cat or "plasma" in cat:
            r += 0.4 if lignin_pct > 20 else 0.0
        # Boost lipid-targeted for high-lipid substrates
        if "lipase" in cat or "lcfa" in rec.target_contaminant.lower():
            r += 0.4 if lipid_pct > 15 else 0.0
        # Boost FAN-targeted for low C:N
        if "fan" in rec.target_contaminant.lower() or "ammonia" in rec.target_contaminant.lower():
            r += 0.4 if cn_ratio < 15 else 0.0
        # Boost VFA-targeted for high-risk scenarios
        if "vfa" in rec.target_contaminant.lower() or "acidif" in rec.target_contaminant.lower():
            r += 0.3 if vri > 0 else 0.0
        return float(np.clip(r, 0.5, 1.5))

    @staticmethod
    def compute_psi(T_C: float, tau_min: float, T_ref: float = 25.0,
                    k_chem: float = 0.0, C_reagent: float = 0.0) -> float:
        """
        Pretreatment Severity Index (PSI).
        PSI = (T - T_ref) × τ_pt / T_ref + k_chem × C_reagent
        """
        thermal_term = (T_C - T_ref) * tau_min / T_ref
        chem_term    = k_chem * C_reagent
        return float(max(0, thermal_term + chem_term))
