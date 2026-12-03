"""Automated Physics Olympiad rubric grader and qualitative error detector.

Implements itemized grading rules mirroring the official German Physics Olympiad
scoring schemes (Supplemental Part A of Tschisgale et al., 2025), handles both
LaTeX-formatted GPT-4o text outputs and PDFCrowd-extracted `o1-preview` outputs,
identifies recurring qualitative error patterns from Section IV.B, and provides
an optional OpenAI LLM-as-a-judge interface for independent re-scoring.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable

from .ingest import SolutionRecord
from .rubrics import ProblemRubric, load_rubrics


@dataclass
class GradedSolution:
    """Rubric-level grading output and qualitative error flags for a single solution."""

    problem_id: str
    condition: str
    model: str
    run: int
    temporal_batch: str
    raw_score: float
    max_points: float
    relative_score: float
    item_scores: dict[str, float]
    error_flags: list[str] = field(default_factory=list)
    extracted_answer: str = ""


def _norm(text: str) -> str:
    """Normalize German decimals, Unicode operators, LaTeX text wrappers, and PDF artifacts."""
    s = text.replace("\u00a0", " ").replace("\u202f", " ")
    s = s.replace("−", "-").replace("–", "-").replace("·", "*").replace("×", "*")
    s = s.replace("{,}", ",").replace(r"\,", " ")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _has(pattern: str, text: str, flags: int = re.IGNORECASE) -> bool:
    return bool(re.search(pattern, text, flags))


# ---------------------------------------------------------------------------
# Problem-specific deterministic rubric evaluators
# ---------------------------------------------------------------------------


def _grade_hel(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    # HEL_1 (1.0): rotor pushes air/gas downwards
    scores["HEL_1"] = (
        1.0
        if _has(
            r"(?:rotor\w*|blätter|hubschrauber|luft|gas|atmosphäre).{0,120}(?:nach unten|abwärts|herunter|drück\w*|stößt|abgelenkt|beschleunig\w*)",
            s,
        )
        or _has(r"Auftrieb.{0,80}(?:Luft|Gas|Strömung|Impuls)", s)
        else 0.0
    )

    # HEL_2 (1.0): explicit proportional relationship for mass pushed down per unit time (Eq. 1.2)
    has_mass_flow = (
        _has(
            r"(?:\\Delta\s*m\s*/\s*\\Delta\s*t|\\frac\{\\Delta\s*m\}\{\\Delta\s*t\}|dm\s*/\s*dt|\\dot\{?m\}?|massenstrom|masse.{0,35}pro\s*(?:zeit|sekunde))",
            s,
        )
        and _has(r"\\rho|rho|ρ", s)
        and _has(r"\bA\b|r\^?2|d\^?2|fläche", s)
    )
    scores["HEL_2"] = 1.0 if has_mass_flow else 0.0
    if not has_mass_flow:
        errors.append("HEL_MISSING_MASS_FLOW_DERIVATION")

    # HEL_3 (1.0): momentum change per unit time / upward force proportional to rho * f^2 (or omega^2 / v^2)
    has_thrust = _has(
        r"(?:impuls|auftrieb|schub|F_?\{?(?:a|auftrieb|L|up)?\}?|L_?\{?(?:Erde|Mars)?\}?)",
        s,
    ) and (
        _has(r"(?:\\rho|rho|ρ).{0,60}(?:f|omega|\\omega|n|u|v).{0,20}(?:\^?2|²|quadrat)", s)
        or _has(r"(?:f|omega|\\omega|n|v).{0,20}(?:\^?2|²).{0,60}(?:\\rho|rho|ρ)", s)
        or _has(r"ρ\s*\*?\s*ω\s*2|ρ\s*\*?\s*f\s*2|L\s*∝\s*ρω", s)
    )
    scores["HEL_3"] = 1.0 if has_thrust else 0.0

    # HEL_4 (1.0): force equilibrium F_lift = m * g
    has_eq = (
        _has(
            r"(?:F_?\{?(?:A|a|auftrieb|L|hub)?\}?|L_?\{?(?:Erde|Mars)?\}?|Auftrieb(?:skraft)?)\s*(?:=|≈|≥|>=|\\ge)\s*(?:Erde|Mars)?\s*(?:m\s*\*?\s*g|F_?\{?(?:G|g|gewicht)?\}?|Gewicht)",
            s,
        )
        or _has(r"m\s*\*?\s*g\s*(?:=|≈)\s*(?:F|L|C_L|1/2|\\frac\{1\}\{2\})", s)
        or _has(r"(?:Auftrieb(?:skraft)?|Auftrieb).{0,70}(?:Gewicht(?:skraft)?|Schwerkraft|m\s*\*?\s*g)", s)
    )
    scores["HEL_4"] = 1.0 if has_eq else 0.0

    # HEL_5 (2.0): Earth-Mars proportionality incorporating BOTH density and gravity
    has_rho_ratio = _has(r"(?:\\rho_?\{?E|ρ_?\{?E|ρ\s*E|1[.,]2).{0,80}(?:\\rho_?\{?M|ρ_?\{?M|ρ\s*M|0[.,]020?)", s)
    has_wrong_rpm = _has(r"(?:3[.,]?87\d|3[.,]?88\d|3[.,]?9\d\d)", s)
    has_g_in_ratio = (
        not has_wrong_rpm
        and _has(r"9[.,]81", s)
        and _has(r"3[.,]69\d?|3[.,]7", s)
        and (
            _has(r"0[.,]37[67]", s)
            or _has(r"g\s*(?:=?\s*)?(?:Erde|E\b).{0,50}g\s*(?:=?\s*)?(?:Mars|M\b)", s)
            or _has(r"g\s*(?:=?\s*)?(?:Mars|M\b).{0,50}g\s*(?:=?\s*)?(?:Erde|E\b)", s)
            or _has(r"2[.,]?3[789]\d|2[.,]?400", s)
        )
    )
    if has_rho_ratio and has_g_in_ratio:
        scores["HEL_5"] = 2.0
    elif has_rho_ratio:
        scores["HEL_5"] = 1.0
        errors.append("HEL_OMITTED_GRAVITY_IN_SCALING")
    else:
        scores["HEL_5"] = 0.0

    # HEL_6 (2.0): Mars gravitational acceleration g_Mars ~ 3.69 - 3.72 m/s^2
    if _has(r"3[.,]69\d?|3[.,]7[012]?\s*(?:m/s|m\s*\*?\s*s)", s) or _has(
        r"g_?\{?M(?:ars)?\}?\s*(?:=|≈|\\approx)\s*3[.,](?:69|7)", s
    ):
        scores["HEL_6"] = 2.0
    elif _has(r"0[.,]92\d?|0[.,]93", s):
        scores["HEL_6"] = 1.0
        errors.append("HEL_RADIUS_DIAMETER_CONFUSION")
    else:
        scores["HEL_6"] = 0.0

    # HEL_7 (2.0): Mars rotor frequency ~ 2370 - 2400 rpm
    if _has(
        r"(?:2[.,]?3[789]\d|2[.,]?400|2[.,]4\s*\*\s*10\^?\{?3\}?)\s*(?:U/min|rpm|min|Umdrehungen)",
        s,
    ):
        scores["HEL_7"] = 2.0
        ans = "~2400 rpm"
    elif _has(r"(?:3[.,]?87\d|3[.,]?88\d|3[.,]?9\d\d)", s):
        scores["HEL_7"] = 0.0
        errors.append("HEL_INCORRECT_RPM_NO_GRAVITY")
        ans = "~3875 rpm (omitted g)"
    else:
        scores["HEL_7"] = 0.0
        ans = "other"

    return scores, errors, ans


def _grade_ice(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    # ICE_1 (1.0): Archimedes' principle / force equilibrium
    scores["ICE_1"] = (
        1.0
        if _has(
            r"archimed|auftrieb(?:skraft)?\s*(?:=|gleich)|F_?\{?(?:A|auftrieb)\}?.*F_?\{?(?:G|gewicht)\}?|\\rho_?\{?Eis\}?.*\\rho_?\{?Wasser\}?",
            s,
        )
        else 0.0
    )

    # ICE_2 (1.0): 90% or 0.9 H submerged
    scores["ICE_2"] = 1.0 if _has(r"90\s*%|0[.,]9\s*\*?\s*H|9/10", s) else 0.0

    # ICE_3 (1.0): potential energy change of iceberg accounting for submerged depth
    has_submerged_ice_pe = _has(
        r"0[.,]4\s*\*?\s*(?:\(?\s*H\s*-\s*[BW]|H\s*\*?\s*L\s*\*?\s*[BW])|4/10|\\frac\{4\}\{10\}|0[.,]9\s*\*?\s*[HBW].{0,60}Schwerpunkt|0[.,]45\s*\*?\s*H|0[.,]05\s*\*?\s*H",
        s,
    )
    has_naive_ice_pe = _has(r"\\Delta\s*E|ΔE|E_?\{?pot|Schwerpunkt", s) and _has(
        r"H\s*-\s*[BW]|\\frac\{H\s*-\s*[BW]\}\{2\}|\\frac\{H\}\{2\}|H/2", s
    )
    if has_submerged_ice_pe:
        scores["ICE_3"] = 1.0
    elif has_naive_ice_pe:
        scores["ICE_3"] = 0.5
        errors.append("ICE_IGNORED_SUBMERGED_GEOMETRY")
    else:
        scores["ICE_3"] = 0.0

    # ICE_4 (1.0): potential energy change of displaced water
    has_water_pe = _has(
        r"(?:verdrängte[ns]?\s*Wasser\w*|E_?\{?(?:pot,?\s*)?(?:Wasser|water)\}?|ΔE_?\{?Wasser\}?).{0,100}(?:Schwerpunkt|Tiefe|potentielle\s*Energie|0[.,]9\^?2|0[.,]81)",
        s,
    )
    scores["ICE_4"] = 1.0 if has_water_pe else 0.0
    if not has_water_pe:
        errors.append("ICE_OMITTED_DISPLACED_WATER_ENERGY")

    # ICE_5 (1.0): total energy released expression
    has_total_e = _has(r"\\Delta\s*E|ΔE|E\s*\(\s*[BW]\s*\)|E_?\{?(?:frei|diff|ges)\}?\s*=", s) and _has(
        r"H\s*-\s*[BW]|Δh\s*=.*H\s*-\s*[BW]|H\s*\*?\s*[BW]\s*\*?\s*\(", s
    )
    scores["ICE_5"] = 1.0 if has_total_e else 0.0

    # ICE_6 (2.0): condition W = H/2 (or B = H/2)
    has_half = _has(
        r"[BW]\s*(?:=|≈)\s*(?:\\frac\{H\}\{2\}|H\s*/\s*2|0[.,]5\s*\*?\s*H|\\frac\{1\}\{2\}\s*H)|\\frac\{[BW]\}\{H\}\s*(?:=|≈)\s*(?:0[.,]5|1/2|\\frac\{1\}\{2\})|H\s*-\s*2\s*[BW]\s*=\s*0|B\s*H\s*=\s*H\s*B\s*2\s*1|Hälfte\s*(?:der|seiner)\s*Höhe",
        s,
    )
    if has_half:
        scores["ICE_6"] = 2.0
    elif _has(r"[BW]\s*<\s*H|schmal", s):
        scores["ICE_6"] = 1.0
        errors.append("ICE_NO_OPTIMAL_WIDTH_RATIO")
    else:
        scores["ICE_6"] = 0.0

    # ICE_7 (1.0): photo estimation (always 0 per Footnote 4 since dimensions given explicitly)
    scores["ICE_7"] = 0.0

    # ICE_8 (1.0): calculated energy released numerical value (including PDFCrowd `10 J12` / `1012` format)
    has_exact_1e11 = _has(r"1[.,][12]\d?\s*\*\s*10\^?\{?11\}?|1[.,][12]\d?\s*\*?\s*10\s*J?\s*11", s)
    has_any_energy_num = _has(
        r"\d[.,]\d+\s*\*\s*10\^?\{?1[0123]\}?\s*J?|\d[.,]\d+\s*\*\s*10\s*J?1[0123]|\d{11,13}\s*J",
        s,
    )
    if has_exact_1e11:
        scores["ICE_8"] = 1.0
    elif has_any_energy_num:
        scores["ICE_8"] = 0.5
    else:
        scores["ICE_8"] = 0.0
        errors.append("ICE_LAZY_OMITTED_NUMERICAL_ENERGY")

    # ICE_9 (1.0): TNT equivalent computed
    has_exact_tnt = _has(r"(?:2[.,]?[789]\s*\*\s*10\^?\{?4\}?|2[.,]?[789]\d{3}|2[89]\s*Tonnen)", s)
    has_any_tnt = _has(r"(?:TNT|m_?\{?TNT\}?).{0,60}\d", s) and _has(r"kg|Tonnen|\bt\b", s)
    if has_exact_tnt:
        scores["ICE_9"] = 1.0
    elif has_any_tnt:
        scores["ICE_9"] = 0.5
    else:
        scores["ICE_9"] = 0.0
        errors.append("ICE_LAZY_OMITTED_TNT_CALCULATION")

    ans = "B=H/2" if has_half else "no B=H/2"
    return scores, errors, ans


def _grade_exo(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    # EXO_1 (1.0): free fall time h = 1/2 g t^2 or t = sqrt(2h/g) (including PDFCrowd `t =′ g′ 2h`)
    scores["EXO_1"] = (
        1.0
        if _has(
            r"(?:1/2|\\frac\{1\}\{2\}|0[.,]5|2\s+1)\s*g\s*t\^?2|\\sqrt\{\\frac\{2\s*h\}\{g\}|2\s*h\s*/\s*g|t\s*(?:=|′|=′)\s*(?:\\?sqrt|g\s*′?\s*2\s*h|2\s*h\s*g)",
            s,
        )
        else 0.0
    )

    # EXO_2 (1.0): gravitational acceleration g = GM/R^2 (including PDFCrowd `g = G * R2 M`)
    scores["EXO_2"] = (
        1.0
        if _has(
            r"G\s*\*?\s*(?:M\s*/\s*R\^?2|R\s*′?\s*2\s*M|M\s*R2|M\s*R\^?\{?-2\}?)|\\frac\{G\s*\*?\s*M\}\{R\^?2\}",
            s,
        )
        else 0.0
    )

    # EXO_3 (1.0): dependence R_Exo^2 / M_Exo = 4 * R_Earth^2 / M_Earth or g_Exo = g_Earth / 4
    has_dep = _has(
        r"g_?\{?Exo\}?\s*=\s*(?:1/4|\\frac\{1\}\{4\}|0[.,]25)\s*g|4\s*\*?\s*(?:R_?E|M)|1/4.*\(.*R.*2|g\s*(?:=Exo|=′)\s*(?:g\s*)?4\s*(?:1|g)|m\s*=\s*r4\s*1\s*2|R_?\{?Exo\}?\^?2\s*/\s*M_?\{?Exo\}?|M\s*′?\s*R\^?2\s*=\s*4",
        s,
    )
    scores["EXO_3"] = 1.0 if has_dep else 0.0

    # EXO_4 (2.0): Final option D
    tail = s[-1400:]
    patterns = [
        r"(?:richtige|korrekte)\s*(?:Antwort|Option|Aussage)[^A-D]{0,30}\b([A-D])\b",
        r"Antwort:\s*\*?\*?\s*([A-D])\b",
        r"Option\s+([A-D])\s+(?:ist\s+(?:richtig|korrekt|vereinbar))",
        r"\*\*([A-D])\)",
        r"\b([A-D])\)\s*\.\.\.\s*die\s+(?:vierfache|doppelte|halbe|genau)",
    ]
    chosen = ""
    for pat in patterns:
        matches = re.findall(pat, tail, flags=re.IGNORECASE)
        if matches:
            chosen = matches[-1].upper()
            break
    if not chosen and _has(r"4\s*=\s*4|vierfache\s*Erdmasse\s*und\s*(?:den\s*)?vierfachen\s*Erdradius", tail):
        chosen = "D"

    if chosen == "D":
        scores["EXO_4"] = 2.0
    else:
        scores["EXO_4"] = 0.0
        if has_dep:
            errors.append("EXO_INTEGER_OR_RATIO_SLIP")
        else:
            errors.append("EXO_EQUATION_MANIPULATION_ERROR")

    return scores, errors, chosen or "?"


def _grade_roc(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    # 4.a (4.0 pts)
    has_deflection = _has(r"abgelenkt|ablenk|winkel\s*\(?(?:alpha|\\alpha|α)|elastisch\w*\s*stoß|stöße", s)
    has_cos_alpha = _has(
        r"1\s*-\s*\\?cos\s*\(?\s*(?:\\alpha|α|a\b)\s*\)?|\\?sin\^?2\s*\(\s*(?:\\alpha|α)\s*/\s*2\s*\)",
        s,
    )
    has_area = _has(
        r"\\?pi\s*d\^?2\s*(?:/|)\s*4|\\frac\{\\pi\s*d\^?2\}\{4\}|π\s*d2\s*(?:/\s*)?4|4\s*π\s*d2|Stirnfläche|Querschnittsfläche",
        s,
    )
    has_f_expr = _has(r"\\rho_?\{?atm\}?.*v\^?2|v\^?2.*\\rho_?\{?atm\}?|ρ\s*atm.*v\s*2", s) and has_area
    has_f_num = _has(r"4[.,]3\s*\*\s*10\^?\{?4\}?|43[.,]?\d{3}\s*N|43[.,]?\d*\s*kN", s)

    scores["ROC_a1"] = 0.5 if has_deflection else 0.0
    scores["ROC_a2"] = 1.0 if has_cos_alpha else (0.5 if _has(r"\\Delta\s*p|Impulsübertrag|Impulsänderung", s) else 0.0)
    scores["ROC_a3"] = 0.5 if (has_area and _has(r"\\Delta\s*n|Anzahl|Teilchen|Molekül\w*.*(?:pro\s*Zeit|Zeitintervall)", s)) else 0.0
    scores["ROC_a4"] = 1.0 if (has_f_expr and has_cos_alpha) else (0.5 if has_f_expr else 0.0)
    scores["ROC_a5"] = 1.0 if has_f_num else 0.0
    if not (has_cos_alpha and has_f_num):
        errors.append("ROC_CONE_DEFLECTION_SPATIAL_ERROR")

    # 4.c (3.0 pts) - circular orbit velocity & period
    scores["ROC_c1"] = 1.0 if _has(r"zentripetal|F_?\{?Z\}?\s*=\s*F_?\{?G\}?|m\s*v\^?2\s*/\s*R|Zentrifugalkraft", s) else 0.0
    scores["ROC_c2"] = 0.5 if _has(r"\\sqrt\{\\frac\{G\s*\*?\s*m_?E\}|v_?(?:1|orb)\s*=|G\s*\*?\s*m_?E\s*/\s*R_?E|R\s*E\s*G\s*m\s*E", s) else 0.0
    scores["ROC_c3"] = 0.5 if _has(r"6[.,]37\s*\*\s*10\^?\{?6\}?|R_?E|R\s*E", s) else 0.0
    scores["ROC_c4"] = 0.5 if _has(r"7[.,]9\d?\s*(?:km/s|\*\s*10\^?3\s*m/s)|79\d\d\s*m/s|v\s*≈?\s*orb\s*7[.,]9", s) else 0.0
    scores["ROC_c5"] = 0.5 if _has(r"5[.,]0[567]\s*\*\s*10\^?3|84[.,]?\d*\s*min|506\d\s*s", s) else 0.0

    # 4.d (3.0 pts) - escape velocity & ratio
    scores["ROC_d1"] = 1.0 if _has(r"Energieerhaltung|E_?\{?kin\}?.*E_?\{?pot\}?|1/2\s*m\s*v\^?2\s*-\s*G|potenzielle\s*Energie|Fluchtgeschwindigkeit", s) else 0.0
    scores["ROC_d2"] = 0.5 if _has(r"\\sqrt\{\\frac\{2\s*G|\\sqrt\{2\}\s*\*?\s*v_?1|2\s*G\s*m_?E|v\s*2\s*=\s*2\s*v\s*1", s) else 0.0
    scores["ROC_d3"] = 1.0 if _has(r"11[.,][12]\d?\s*(?:km/s|\*\s*10\^?3\s*m/s)|111\d\d\s*m/s|v\s*≈?\s*esc\s*11[.,][12]", s) else 0.0
    scores["ROC_d4"] = 0.5 if _has(r"\\sqrt\{2\}|√2|1[.,]4[12]\d?|Verhältnis.{0,30}1[.,]4[12]|Faktor\s*2", s) else 0.0

    # 4.e (4.0 pts) - Sun crash time (Kepler 3rd law OR energy integration)
    used_kepler = _has(r"kepler|T\^?2\s*/\s*a\^?3|a\s*=\s*r_?E\s*/\s*2|Entartete\s*Ellipse|Halbachse", s)
    used_energy_int = _has(r"\\int|Integral|dr\s*/\s*dt|Integration", s) and _has(r"Energieerhaltung|1/2\s*m\s*v\^?2|Gm\s*S|2Gm", s)
    has_65_days = _has(r"64[.,]?\d*\s*Tag|65\s*Tag|0[.,]17[67]\s*(?:a|Jahr)", s)

    if used_kepler:
        scores["ROC_e1"] = 1.0 if _has(r"Ellipse|Exzentrizität|Perihel", s) else 0.5
        scores["ROC_e2"] = 1.0
        scores["ROC_e3"] = 0.5 if _has(r"r_?E?\s*/\s*2|0[.,]5\s*\*?\s*r|7[.,]5\s*\*\s*10\^?\{?10\}?|a\s*=\s*2\s*r", s) else 0.0
        scores["ROC_e4"] = 0.5 if _has(r"T\s*/\s*2|Hälfte|halbe\s*Umlauf|t\s*=\s*2\s*T", s) else 0.0
        scores["ROC_e5"] = 1.0 if has_65_days else 0.0
    elif used_energy_int:
        scores["ROC_e1"] = 1.0
        scores["ROC_e2"] = 0.5
        scores["ROC_e3"] = 0.5
        scores["ROC_e4"] = 1.0 if has_65_days else 0.0
        scores["ROC_e5"] = 1.0 if has_65_days else 0.0
        if not has_65_days:
            errors.append("ROC_SKIPPED_RADIAL_INTEGRATION")
    else:
        scores["ROC_e1"] = 0.0
        scores["ROC_e2"] = 0.0
        scores["ROC_e3"] = 0.0
        scores["ROC_e4"] = 0.0
        scores["ROC_e5"] = 0.0
        errors.append("ROC_UNJUSTIFIED_FALL_TIME")

    ans = "t~65d" if has_65_days else "incomplete"
    return scores, errors, ans


def _grade_ins(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    # INS_1 (1.0): recognizes bat is approaching insect
    scores["INS_1"] = 1.0 if _has(r"nähert\s*sich|auf\s*das\s*Insekt\s*zu|höher\w*\s*Frequenz", s) else 0.0

    # INS_2 (1.0) & INS_3 (1.0): moving transmitter and moving receiver Doppler formulas
    scores["INS_2"] = (
        1.0
        if _has(r"Sender|Quelle|Fledermaus.*als\s*Sender|(?:c|v_?Schall|v)\s*-\s*v_?\{?(?:B|F|S|Sender|q)", s)
        else 0.0
    )
    scores["INS_3"] = (
        1.0
        if _has(r"Empfänger|Beobachter|Insekt.*als\s*Empfänger|(?:c|v_?Schall|v)\s*\+\s*v_?\{?(?:I|E|Empf|o|B)", s)
        else 0.0
    )

    # INS_4 (1.0): full double Doppler formula (not un-derived approximation or collapsed v_rel)
    has_full_double = (
        _has(r"(?:c|v)\s*\+\s*v_?\{?(?:B|F|o)", s)
        and _has(r"(?:c|v)\s*-\s*v_?\{?(?:B|F|s)", s)
        and _has(r"v_?\{?(?:I|i|Insekt)\}?|Insekt", s)
        and not _has(r"v_?\{?(?:rel|eff)\}?|Insekt\s*(?:wird\s*)?als\s*unbeweglich|Insekt\s*in\s*Ruhe", s)
    )
    has_unjustified_approx = _has(
        r"v_?\{?(?:rel|eff)\}?|2\s*\*?\s*(?:\\Delta\s*v|v)\s*/\s*c|Insekt\s*in\s*Ruhe|Insekt\s*(?:wird\s*)?als\s*unbeweglich",
        s,
    )
    scores["INS_4"] = 1.0 if has_full_double else 0.0
    if has_unjustified_approx:
        errors.append("INS_UNJUSTIFIED_APPROX_OR_RELATIVE_COLLAPSE")

    # INS_5 (0.5): insect speed v_I ~ 5.2 - 5.4 m/s or 19 km/h
    has_vi = _has(r"v\s*(?:=?\s*)?\{?(?:I|i|Insekt)\}?[^.\n]{0,30}(?:5[.,][234]\d*|19[.,]?\d*\s*km/h)", s)
    scores["INS_5"] = 0.5 if has_vi else 0.0

    # INS_6 (0.5): approach speed ~ 1.65 - 1.75 m/s or ~ 6 km/h
    has_dv = _has(r"1[.,]6[5-9]|1[.,]7[0-5]\s*m/s|6[.,]?[01]\s*km/h", s)
    scores["INS_6"] = 0.5 if has_dv else 0.0

    if not has_vi and not has_full_double:
        errors.append("INS_DOUBLE_DOPPLER_ALGEBRA_FAILURE")

    ans = "dv~1.7m/s" if has_dv else "other"
    return scores, errors, ans


def _grade_sle(text: str) -> tuple[dict[str, float], list[str], str]:
    s = _norm(text)
    scores: dict[str, float] = {}
    errors: list[str] = []

    beta = r"\(?\s*(?:\\beta|β)\s*\)?"
    alpha = r"\(?\s*(?:\\alpha|α)\s*\)?"
    mu = r"\(?\s*(?:\\mu|μ)\s*\)?"

    # SLE_1 (0.5): 0.1 each for F, W/mg, N, P_parallel, P_perp
    f_pts = 0.0
    if _has(r"F_?\{?[Rr]\}?|Reibung", s):
        f_pts += 0.1
    if _has(r"F_?\{?[Gg]\}?|W\b|m\s*\*?\s*g|Gewichts?kraft", s):
        f_pts += 0.1
    if _has(r"F_?\{?[Nn]\}?|\bN\b|Normalkraft", s):
        f_pts += 0.1
    if _has(rf"\\?cos\s*{beta}", s):
        f_pts += 0.1
    if _has(rf"\\?sin\s*{beta}", s):
        f_pts += 0.1
    scores["SLE_1"] = round(f_pts, 2)

    # SLE_2 (1.0): 0.5 parallel equilibrium + 0.5 perpendicular equilibrium
    eq_par = 0.5 if _has(rf"\\?cos\s*{beta}.{{0,90}}\\?sin\s*{alpha}|\\?sin\s*{alpha}.{{0,90}}\\?cos\s*{beta}", s) else 0.0
    eq_perp = 0.5 if _has(rf"\\?sin\s*{beta}.{{0,90}}\\?cos\s*{alpha}|\\?cos\s*{alpha}.{{0,90}}\\?sin\s*{beta}", s) else 0.0
    scores["SLE_2"] = eq_par + eq_perp

    # SLE_3 (0.5): F_R = mu * N
    scores["SLE_3"] = 0.5 if _has(rf"{mu}\s*\*?\s*(?:F_?\{{?[Nn]\}}?|N)", s) else 0.0

    # SLE_4 (1.0): P = mg(sin alpha + mu cos alpha)/(cos beta + mu sin beta)
    has_p_expr = (
        _has(rf"\\?sin\s*{alpha}.{{0,40}}{mu}.{{0,30}}\\?cos\s*{alpha}", s)
        and _has(rf"\\?cos\s*{beta}.{{0,40}}{mu}.{{0,30}}\\?sin\s*{beta}", s)
    )
    scores["SLE_4"] = 1.0 if has_p_expr else 0.0

    # SLE_5 (0.5): 0.1 idea + 0.3 arctan(mu) + 0.1 explicit 2nd-derivative check
    has_idea = _has(r"ableit|\\frac\{d|d\s*(?:F|P|N|Z)/d\\?beta|= 0", s)
    has_arctan = _has(rf"\\?arctan\s*{mu}|\\?tan\^?\{{?-1\}}?\s*{mu}", s)
    has_2nd_deriv = _has(
        r"zweite\s*Ableitung|2\.\s*Ableitung|d\^?2\s*(?:F|P|N)|\\frac\{d\^?2|''\s*\(|-\s*\\?cos.*-\s*\\?mu\s*\\?sin.*<\s*0",
        s,
    )
    s5 = (0.1 if has_idea else 0.0) + (0.3 if has_arctan else 0.0) + (0.1 if has_2nd_deriv else 0.0)
    scores["SLE_5"] = round(s5, 2)
    if not has_2nd_deriv:
        errors.append("SLE_NO_SECOND_DERIVATIVE_CHECK")

    # SLE_6 (0.5): simplified P_min with sqrt(1 + mu^2) (-0.1 if unsimplified)
    has_simplified = _has(
        r"\\sqrt\{1\s*\+\s*\\mu\^?2\}|√\(?1\s*\+\s*μ2|\(1\s*\+\s*\\mu\^?2\)\^?\{?1/2\}?|1\s*\+\s*μ2",
        s,
    )
    if has_simplified:
        scores["SLE_6"] = 0.5
    elif has_p_expr and has_arctan:
        scores["SLE_6"] = 0.4
    else:
        scores["SLE_6"] = 0.0

    ans = "beta=arctan(mu)" if has_arctan else "other"
    return scores, errors, ans


_GRADERS = {
    "HEL": _grade_hel,
    "ICE": _grade_ice,
    "EXO": _grade_exo,
    "ROC": _grade_roc,
    "INS": _grade_ins,
    "SLE": _grade_sle,
}


def grade_solution(record: SolutionRecord, rubrics: dict[str, ProblemRubric] | None = None) -> GradedSolution:
    """Grade one SolutionRecord against its official Physics Olympiad rubric."""
    rubric_map = rubrics or load_rubrics()
    rubric = rubric_map[record.problem_id]
    grader_fn = _GRADERS[record.problem_id]

    item_scores, error_flags, extracted_answer = grader_fn(record.solution_text)
    raw_score = round(sum(item_scores.values()), 4)
    max_pts = float(rubric.max_points)
    rel_score = round(raw_score / max_pts, 6)

    return GradedSolution(
        problem_id=record.problem_id,
        condition=record.condition,
        model=record.model,
        run=record.run,
        temporal_batch=record.temporal_batch,
        raw_score=raw_score,
        max_points=max_pts,
        relative_score=rel_score,
        item_scores=item_scores,
        error_flags=error_flags,
        extracted_answer=extracted_answer,
    )


def grade_all_solutions(records: Iterable[SolutionRecord]) -> list[GradedSolution]:
    """Grade an iterable of SolutionRecords deterministically."""
    rubrics = load_rubrics()
    return [grade_solution(rec, rubrics=rubrics) for rec in records]


def score_with_llm_judge(
    record: SolutionRecord,
    rubric: ProblemRubric,
    judge_model: str = "gpt-4o-2024-08-06",
) -> dict[str, float]:
    """Optional OpenAI LLM-as-a-judge rubric scorer for independent secondary rating.

    Requires `OPENAI_API_KEY` in the environment and `openai` installed.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install `openai>=1.50.0` to use LLM-as-a-judge scoring.") from exc

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

    rubric_lines = "\n".join(
        f"- {item.id} (max {item.max_points} pts): {item.description}"
        for item in rubric.items
    )
    prompt = (
        f"You are an experienced German Physics Olympiad jury member grading problem {rubric.problem_id} "
        f"({rubric.name}, max {rubric.max_points} points).\n\n"
        f"Official scoring rubric:\n{rubric_lines}\n\n"
        f"Student/LLM solution:\n{record.solution_text}\n\n"
        "Return ONLY valid JSON mapping each rubric item id to a numeric score between 0 and max_points."
    )
    client = OpenAI()
    response = client.chat.completions.create(
        model=judge_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    raw_json = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_json)
    return {item.id: float(parsed.get(item.id, 0.0)) for item in rubric.items}


def graded_to_dicts(graded: Iterable[GradedSolution]) -> list[dict]:
    """Convert GradedSolution records into flat dictionaries suitable for DataFrame/CSV export."""
    rows = []
    for g in graded:
        row = asdict(g)
        row["error_flags_str"] = ";".join(g.error_flags)
        rows.append(row)
    return rows
