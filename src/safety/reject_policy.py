"""
LungRay Fail-Safe Decision Policy (Reject Policy)
================================================
Evaluates computed energy and entropy against calibrated clinical thresholds.
Enforces the safety invariant:
    REJECT if Energy < tau_E_low OR Energy > tau_E_high OR Entropy > tau_H.
"""
from dataclasses import dataclass, field
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Empirical safety thresholds calibrated on Adult Frontal CXR (NIH holdout)
DEFAULT_ENERGY_THRESHOLD = 5.50
DEFAULT_ENERGY_UPPER_THRESHOLD = 24.0
DEFAULT_ENTROPY_THRESHOLD = 0.6800


def safety_bypass_allowed() -> bool:
    """Production requires an explicit operator opt-in, including direct service calls."""
    return (os.getenv("LUNGRAY_ENV", "").strip().lower() != "production"
            or os.getenv("LUNGRAY_ALLOW_SAFETY_BYPASS") == "1")


@dataclass
class SafetyDecision:
    """Dataclass holding safety evaluation result."""
    decision: str  # "ACCEPT" or "REJECT"
    is_safe: bool
    energy_score: float
    entropy_score: float
    rejection_reasons: List[str] = field(default_factory=list)

    ood_policy_profile: str = "standard"
    ood_policy_status: str = "uncalibrated_shared_fallback"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "ood_policy_profile": self.ood_policy_profile,
            "ood_policy_status": self.ood_policy_status,
            "is_safe": self.is_safe,
            "energy_score": round(float(self.energy_score), 4),
            "entropy_score": round(float(self.entropy_score), 4),
            "rejection_reasons": self.rejection_reasons,
        }


class SafetyPolicy:
    """
    Evaluates OOD scores and enforces the clinical reject policy.
    Dual-bounded energy + upper-bounded entropy for safe medical deployment.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        energy_threshold: Optional[float] = None,
        energy_upper_threshold: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        model_id: Optional[str] = None,
        *,
        ood_policy_profile: Optional[str] = None,
    ):
        self.config_path = config_path or os.path.join("configs", "ood_thresholds.json")
        self.energy_threshold = DEFAULT_ENERGY_THRESHOLD
        self.energy_upper_threshold = DEFAULT_ENERGY_UPPER_THRESHOLD
        self.entropy_threshold = DEFAULT_ENTROPY_THRESHOLD
        self._explicit_profile = ood_policy_profile or model_id
        self.ood_policy_profile = self._explicit_profile or "standard"
        self.ood_policy_status = "uncalibrated_shared_fallback"
        self._load_config()
        if energy_threshold is not None:
            self.energy_threshold = energy_threshold
        if energy_upper_threshold is not None:
            self.energy_upper_threshold = energy_upper_threshold
        if entropy_threshold is not None:
            self.entropy_threshold = entropy_threshold

    def _load_config(self) -> None:
        """Loads thresholds from JSON config if available."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as fh:
                    cfg = json.load(fh)
                # Profiles inherit the shared bounds unless independently calibrated.
                # No-argument callers retain the original shared policy and its provenance.
                profile = cfg.get("profiles", {}).get(self._explicit_profile, {})
                if self._explicit_profile is None:
                    self.ood_policy_status = cfg.get("legacy_status", self.ood_policy_status)
                for key in ("energy_score", "entropy_score"):
                    cfg[key] = {**cfg.get(key, {}), **profile.get(key, {})}
                if "energy_score" in cfg:
                    if "threshold" in cfg["energy_score"]:
                        self.energy_threshold = float(cfg["energy_score"]["threshold"])
                    if "upper_threshold" in cfg["energy_score"]:
                        self.energy_upper_threshold = float(cfg["energy_score"]["upper_threshold"])
                if "entropy_score" in cfg and "threshold" in cfg["entropy_score"]:
                    self.entropy_threshold = float(cfg["entropy_score"]["threshold"])
                self.ood_policy_status = profile.get("calibration_status", profile.get("status", self.ood_policy_status))
                logger.info(
                    "Loaded OOD thresholds from %s (Energy: [%.2f, %.2f], Entropy: %.2f)",
                    self.config_path,
                    self.energy_threshold,
                    self.energy_upper_threshold,
                    self.entropy_threshold,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to parse %s (%s); using defaults (Energy: [%.2f, %.2f], Entropy: %.2f)",
                    self.config_path,
                    exc,
                    self.energy_threshold,
                    self.energy_upper_threshold,
                    self.entropy_threshold,
                )

    def evaluate(
        self,
        energy_score: float,
        entropy_score: float,
        failsafe_enabled: bool = True,
    ) -> SafetyDecision:
        """
        Evaluates energy and entropy against calibrated safety thresholds.

        Reject criteria:
        1. Energy < tau_E_low: Image feature distribution deviates significantly from
           valid adult frontal CXR patterns (e.g. noise, inverted, lateral, CT, natural images).
        2. Energy > tau_E_high: Extreme feature explosion / saturation anomaly (e.g. pediatric scan
           evaluated on adult model triggering massive false co-activations across all heads).
        3. Entropy > tau_H: Multi-label probability distribution exhibits excessive
           predictive ambiguity / conflict.
        4. If failsafe_enabled is False: Safety evaluation remains available for audit,
           but decision is marked as "ACCEPT (Bypassed)" and is_safe is True.
        """
        reasons: List[str] = []

        if energy_score < self.energy_threshold:
            reasons.append(
                f"Low Helmholtz energy score ({energy_score:.2f} < {self.energy_threshold:.2f}): "
                "Input features deviate significantly from standard adult frontal CXR distribution (OOD or corrupted projection)."
            )
        elif energy_score > self.energy_upper_threshold:
            reasons.append(
                f"Abnormal energy saturation ({energy_score:.2f} > {self.energy_upper_threshold:.2f}): "
                "Extreme activation saturation consistent with severe domain shift (pediatric or non-frontal anatomy)."
            )

        if entropy_score > self.entropy_threshold:
            reasons.append(
                f"High predictive uncertainty ({entropy_score:.2f} > {self.entropy_threshold:.2f}): "
                "Mean Shannon entropy exceeds the calibrated clinical safety limit."
            )

        if not failsafe_enabled and safety_bypass_allowed():
            is_safe = True
            decision = "ACCEPT (Bypassed)"
            if reasons:
                reasons = ["[Safety Gate Bypassed] " + r for r in reasons]
        else:
            is_safe = len(reasons) == 0
            decision = "ACCEPT" if is_safe else "REJECT"

        return SafetyDecision(
            decision=decision,
            is_safe=is_safe,
            energy_score=float(energy_score),
            entropy_score=float(entropy_score),
            rejection_reasons=reasons,
            ood_policy_profile=self.ood_policy_profile,
            ood_policy_status=self.ood_policy_status,
        )
