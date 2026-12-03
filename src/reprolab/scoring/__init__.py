"""Deterministic scoring: no LLM here (ADR-0003)."""

from reprolab.scoring.claims import compare_claim
from reprolab.scoring.pyramid import level_reached
from reprolab.scoring.score import ScoreWeights, compute_score

__all__ = ["ScoreWeights", "compare_claim", "compute_score", "level_reached"]
