"""LungRay Grounded Clinical Report Generator.

Produces deterministic, evidence-grounded preliminary structured radiology reports
in international thoracic radiology English (Fleischner Society & WHO ICD-10):
1. Active disease predictions from Head A (NIH-14), Head B (TB), and Head C (COVID-19).
2. Anatomical localization extracted directly from Grad-CAM activation peak & extent.
3. Standard WHO ICD-10 reference codes and clinical follow-up templates (plain text,
   no raw HTML tags so textarea and JSON consumers render cleanly).
4. Strict Fail-Safe Lockout: blocks automated narrative when REJECTED by SafetyPolicy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.safety.reject_policy import SafetyDecision

# WHO ICD-10 Candidate Reference Categories for LungRay 14 NIH pathologies + TB + COVID-19
ICD10_MAP: Dict[str, str] = {
    "Atelectasis": "J98.11 (Atelectasis)",
    "Cardiomegaly": "I51.7 (Cardiomegaly)",
    "Effusion": "J90 (Pleural effusion)",
    "Infiltration": "R91 (Pulmonary parenchymal opacity)",
    "Mass": "R91.8 (Pulmonary mass lesion)",
    "Nodule": "R91.1 (Solitary/focal pulmonary nodule)",
    "Pneumonia": "J18.9 (Pneumonia, unspecified)",
    "Pneumothorax": "J93.9 (Pneumothorax)",
    "Consolidation": "R91 (Airspace consolidation)",
    "Edema": "J81.0 (Pulmonary edema)",
    "Emphysema": "J43.9 (Emphysema)",
    "Fibrosis": "J84.10 (Pulmonary fibrosis)",
    "Pleural_Thickening": "J94.1 (Pleural thickening)",
    "Hernia": "K44.9 (Diaphragmatic/hiatal hernia)",
    "Tuberculosis": "A16.2 (Pulmonary tuberculosis, unconfirmed)",
    "COVID-19": "U07.1 (COVID-19, virus confirmation required)",
}

DISEASE_DISPLAY_NAME: Dict[str, str] = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Effusion": "Pleural Effusion",
    "Infiltration": "Pulmonary Infiltration",
    "Mass": "Pulmonary Mass",
    "Nodule": "Pulmonary Nodule",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
    "Consolidation": "Airspace Consolidation",
    "Edema": "Pulmonary Edema",
    "Emphysema": "Emphysema",
    "Fibrosis": "Pulmonary Fibrosis",
    "Pleural_Thickening": "Pleural Thickening",
    "Hernia": "Diaphragmatic Hernia",
    "Tuberculosis": "Active Tuberculosis",
    "COVID-19": "COVID-19 Pneumonia",
}


@dataclass
class ClinicalReport:
    """Dataclass holding structured clinical report fields."""

    status: str  # "GENERATED" or "BLOCKED"
    is_blocked: bool
    findings: List[str] = field(default_factory=list)
    active_findings: List[str] = field(default_factory=list)
    anatomical_locations: List[str] = field(default_factory=list)
    icd10_codes: List[str] = field(default_factory=list)
    impression: str = ""
    recommendations: List[str] = field(default_factory=list)
    disclaimer: str = (
        "Automated preliminary summary synthesized from AI probabilities and Grad-CAM localization; "
        "intended solely as second-reader decision support and does not replace formal physician interpretation."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "is_blocked": self.is_blocked,
            "findings": self.findings,
            "active_findings": self.active_findings,
            "anatomical_locations": self.anatomical_locations,
            "icd10_codes": self.icd10_codes,
            "impression": self.impression,
            "recommendations": self.recommendations,
            "disclaimer": self.disclaimer,
        }


def extract_anatomical_zone_from_heatmap(
    heatmap: Optional[np.ndarray],
) -> Tuple[str, str]:
    """Extract lateral and vertical anatomical zones from Grad-CAM activation peak."""
    if heatmap is None or not isinstance(heatmap, np.ndarray) or heatmap.size == 0:
        return "Bilateral lung parenchyma", "Diffuse pulmonary fields"

    if heatmap.ndim == 3:
        heatmap_2d = np.mean(heatmap, axis=-1)
    else:
        heatmap_2d = heatmap

    h, w = heatmap_2d.shape[:2]
    if h == 0 or w == 0:
        return "Bilateral lung parenchyma", "Diffuse pulmonary fields"

    y_idx, x_idx = np.unravel_index(np.argmax(heatmap_2d), heatmap_2d.shape)
    norm_x = x_idx / float(w)
    norm_y = y_idx / float(h)

    if norm_x < 0.45:
        lateral = "Right hemithorax"
    elif norm_x > 0.55:
        lateral = "Left hemithorax"
    else:
        lateral = "Mediastinal / hilar region"

    if norm_y < 0.35:
        vertical = "Upper lung zone"
    elif norm_y > 0.65:
        vertical = "Lower zone / costophrenic angle"
    else:
        vertical = "Mid lung zone"

    return lateral, vertical


class ClinicalReportGenerator:
    """Generates deterministic grounded reports in plain international clinical English."""

    def generate(
        self,
        predictions_a: Dict[str, float],
        thresholds_a: Dict[str, float],
        head_b_result: Optional[Dict[str, Any]] = None,
        head_c_result: Optional[Dict[str, Any]] = None,
        heatmap: Optional[np.ndarray] = None,
        safety_decision: Optional[SafetyDecision] = None,
        in_lung_ratio: Optional[float] = None,
        guardrail_reasons: Optional[List[str]] = None,
    ) -> ClinicalReport:
        """Generate structured clinical report. Blocks automated output if REJECTED."""
        if safety_decision is not None and not safety_decision.is_safe:
            return ClinicalReport(
                status="BLOCKED",
                is_blocked=True,
                findings=[
                    "Radiograph rejected by OOD Fail-Safe Gatekeeper due to out-of-distribution features or excessive predictive uncertainty."
                ],
                anatomical_locations=[],
                icd10_codes=[],
                impression=(
                    "AUTOMATED REPORT LOCKED (FAIL-SAFE): Input image does not meet adult frontal chest radiograph "
                    "quality or distribution criteria. Automated interpretation is withheld to ensure patient safety."
                ),
                recommendations=[
                    "Verify patient positioning and acquisition protocol (upright frontal PA/AP adult chest radiograph).",
                    "Remove extrathoracic radiopaque artifacts or re-acquire a diagnostic-quality radiograph.",
                    "Escalate directly to an attending radiologist for manual review.",
                ],
            )

        active_items: List[Dict[str, Any]] = []

        for disease, prob in predictions_a.items():
            thresh = thresholds_a.get(disease, 0.5)
            if prob >= thresh:
                active_items.append(
                    {
                        "disease": disease,
                        "display_name": DISEASE_DISPLAY_NAME.get(disease, disease),
                        "prob": prob,
                        "thresh": thresh,
                        "delta": prob - thresh,
                        "head": "head_a",
                        "icd": ICD10_MAP.get(disease, disease),
                    }
                )

        if head_b_result and head_b_result.get("is_positive", False):
            tb_prob = head_b_result.get("tb_probability", 0.0)
            active_items.append(
                {
                    "disease": "Tuberculosis",
                    "display_name": DISEASE_DISPLAY_NAME["Tuberculosis"],
                    "prob": tb_prob,
                    "thresh": 0.5,
                    "delta": tb_prob - 0.5 + 0.1,
                    "head": "head_b",
                    "icd": ICD10_MAP["Tuberculosis"],
                }
            )

        if head_c_result and head_c_result.get("is_positive", False):
            cov_prob = head_c_result.get("covid_probability", 0.0)
            active_items.append(
                {
                    "disease": "COVID-19",
                    "display_name": DISEASE_DISPLAY_NAME["COVID-19"],
                    "prob": cov_prob,
                    "thresh": 0.5,
                    "delta": cov_prob - 0.5 + 0.05,
                    "head": "head_c",
                    "icd": ICD10_MAP["COVID-19"],
                }
            )

        lateral, vertical = extract_anatomical_zone_from_heatmap(heatmap)
        locations = [f"{lateral} ({vertical})"]

        if not active_items:
            findings = [
                "Bilateral lung fields appear clear without focal airspace consolidation, infiltration, or suspicious pulmonary nodule.",
                "Cardiomediastinal silhouette and bilateral costophrenic angles are within normal limits.",
            ]
            icd_codes: List[str] = []
            impression = (
                "No acute parenchymal consolidation, pleural effusion, or focal pulmonary lesion detected above "
                "operating thresholds across evaluated conditions. Cardiomediastinal silhouette is unremarkable."
            )
            recommendations = [
                "Correlate with clinical history and physical examination; routine clinical follow-up as indicated.",
                "Consider repeat imaging or chest CT if persistent respiratory symptoms remain unexplained.",
            ]
        else:
            active_items.sort(key=lambda x: x["delta"], reverse=True)
            top_items = active_items[:3]

            icd_codes = [item["icd"] for item in active_items]

            findings = []
            for idx, it in enumerate(top_items):
                role_label = "Primary Finding" if idx == 0 else "Concurrent Finding"
                findings.append(
                    f"{role_label}: {it['display_name']} ({it['disease']}, model score {it['prob'] * 100:.1f}%, "
                    f"threshold {it['thresh'] * 100:.1f}%), localized near {locations[0]}."
                )

            if in_lung_ratio is not None and in_lung_ratio < 0.80:
                findings.append(
                    f"[XAI Audit Notice] In-lung Grad-CAM activation ratio is {in_lung_ratio * 100:.1f}% (< 80%). "
                    "Activation may reflect extrathoracic markers or edge artifacts."
                )

            has_effusion = any(x["disease"] == "Effusion" for x in active_items)
            has_cardio = any(x["disease"] == "Cardiomegaly" for x in active_items)
            has_tb = any(x["disease"] == "Tuberculosis" for x in active_items)
            has_covid = any(x["disease"] == "COVID-19" for x in active_items)
            has_pneumonia = any(
                x["disease"] in ("Pneumonia", "Consolidation", "Infiltration") for x in active_items
            )
            has_pneu_thorax = any(x["disease"] == "Pneumothorax" for x in active_items)

            has_parenchymal_infiltrate = any(
                predictions_a.get(p, 0.0) >= thresholds_a.get(p, 0.45)
                for p in ("Infiltration", "Consolidation", "Pneumonia")
            )
            is_shortcut_alarm = in_lung_ratio is not None and in_lung_ratio < 0.80
            only_infection_positive = (has_tb or has_covid) and not has_parenchymal_infiltrate

            if is_shortcut_alarm or only_infection_positive:
                infection_tags = " / ".join(
                    tag for tag, flag in (("COVID-19", has_covid), ("Tuberculosis", has_tb)) if flag
                ) or "infectious triage"
                ratio_note = (
                    f" (in-lung energy {in_lung_ratio * 100:.1f}%, < 80% threshold)"
                    if in_lung_ratio is not None
                    else " (no corroborating Head A parenchymal infiltrate)"
                )
                findings = [
                    "Bilateral lung parenchyma shows no corresponding threshold-positive airspace consolidation or infiltration.",
                    f"[CLINICAL SAFETY ALERT — SUSPECTED FALSE POSITIVE / SHORTCUT ARTIFACT]: Elevated score on {infection_tags}{ratio_note}. "
                    "Verify original radiograph to exclude chest-wall marker (R/L) or acquisition border bias before acting on subtle ground-glass opacities.",
                ]
                impression = (
                    "NO CONFIRMED PARENCHYMAL CONSOLIDATION IDENTIFIED (SUSPECTED FALSE-POSITIVE / SHORTCUT ARTIFACT). "
                    "Clinical correlation is required to exclude extrapulmonary text or border bias; if respiratory symptoms "
                    "raise suspicion for early ground-glass COVID-19 or latent TB, obtain chest CT and microbiological testing (RT-PCR / Xpert MTB/RIF)."
                )
                recommendations = [
                    "Safety verification: inspect unmasked full-frame radiograph to rule out R/L marker or collimation border shortcuts.",
                    "Clinical correlation: perform RT-PCR / rapid molecular sputum assay (Xpert) or HRCT if infectious etiology remains clinically suspected.",
                ]
            elif has_effusion and has_cardio:
                impression = (
                    f"Radiographic features suggestive of Pleural Effusion (Effusion) combined with Cardiomegaly, "
                    f"compatible with congestive cardiac decompensation or pulmonary venous congestion; peak activation localized to {locations[0]}."
                )
            elif has_tb:
                impression = (
                    f"Parenchymal opacity and/or apical infiltrative pattern suggestive of Pulmonary Tuberculosis (Tuberculosis) "
                    f"with focal activation at {locations[0]}. Prompt clinical correlation and WHO-recommended rapid molecular sputum testing (Xpert) advised."
                )
            elif has_covid:
                impression = (
                    f"Peripheral or bilateral parenchymal opacities compatible with viral / COVID-19 Pneumonia (COVID-19), "
                    f"predominantly localized to {locations[0]}. Correlate with RT-PCR or viral antigen testing."
                )
            elif has_pneu_thorax:
                impression = (
                    f"URGENT CLINICAL ALERT: Suspected visceral pleural line and peripheral lucency compatible with Pneumothorax "
                    f"at {locations[0]}. Immediate bedside clinical and hemodynamic assessment recommended."
                )
            elif has_pneumonia:
                primary_pneu = next(
                    x for x in active_items if x["disease"] in ("Pneumonia", "Consolidation", "Infiltration")
                )
                impression = (
                    f"Airspace opacity pattern consistent with {primary_pneu['display_name']} ({primary_pneu['disease']}) "
                    f"localized to {locations[0]}, warranting correlation with infectious workup and inflammatory markers."
                )
            else:
                top_str = ", ".join(f"{it['display_name']} ({it['disease']})" for it in top_items)
                impression = (
                    f"Chest radiograph demonstrates findings suggestive of: {top_str}, "
                    f"with primary Grad-CAM activation localized to {locations[0]}."
                )

            if not (is_shortcut_alarm or only_infection_positive):
                recommendations = [
                    f"Imaging correlation: compare {top_items[0]['display_name']} against prior radiographs and consider chest CT for definitive anatomical characterization if indicated.",
                    "Clinical management: correlate with laboratory biomarkers and specialist pulmonology or cardiology consultation.",
                ]

        warnings = list(guardrail_reasons or [])
        if in_lung_ratio is not None and in_lung_ratio < 0.80:
            warning = f"In-lung activation energy is {in_lung_ratio:.1%}, below the 80% review threshold."
            if warning not in warnings:
                warnings.append(warning)
        if warnings:
            findings.append(
                "Safety alert: clinical suspicion flag downgraded; " + " ".join(warnings)
            )
            recommendations.insert(
                0,
                "Attending radiologist must review the original radiograph independently before clinical sign-off.",
            )
            impression = (
                "Model output requires independent clinician verification because anatomical or parenchymal safety criteria were not met. "
                + impression
            )

        return ClinicalReport(
            status="GENERATED",
            is_blocked=False,
            findings=findings,
            anatomical_locations=locations,
            active_findings=[item["disease"] for item in active_items],
            icd10_codes=icd_codes,
            impression=impression,
            recommendations=recommendations,
        )
