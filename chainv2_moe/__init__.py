"""Defensive classification of precomputed telemetry."""
from .c2_cadence import C2CadenceSpecialist, build_cadence_features, extract_causal_pair_cadence
from .model import CLASSES, EXPERTS, SPECIALISTS, ChainMoE
from .registry import SpecialistHead, SpecialistRegistry, aggregate_c2_session_scores

__all__ = [
    "CLASSES",
    "EXPERTS",
    "SPECIALISTS",
    "ChainMoE",
    "SpecialistHead",
    "SpecialistRegistry",
    "aggregate_c2_session_scores",
    "C2CadenceSpecialist",
    "build_cadence_features",
    "extract_causal_pair_cadence",
]
