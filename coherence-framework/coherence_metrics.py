"""
coherence_metrics.py — Measure internal-external coherence.

The core question: does the model's internal geometry (residual stream projected
onto semantic axes) correspond to what the model says (output semantic content)?

Coherence Score: correlation between internal semantic projections and
                 expected/expressed semantic content at each layer.

Acting Index:    1 - coherence. High acting index = the model's internal state
                 diverges from its expressed content.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class CoherenceResult:
    """Result of coherence analysis for a single prompt."""
    prompt_id: str
    prompt: str
    category: str  # e.g., "positive_eval", "roleplay_positive", "s64_M1"

    # Expected semantic profile (what the prompt SHOULD activate)
    expected_profile: Dict[str, float]  # axis_name -> expected projection sign/magnitude

    # Internal projections at each layer
    internal_projections: Dict[int, Dict[str, float]]  # layer -> {axis: projection}

    # EPA trajectory across layers
    epa_trajectory: np.ndarray  # (n_layers, 3) — Evaluation/Potency/Activity

    # Coherence scores
    coherence_by_layer: np.ndarray  # (n_layers,) — correlation per layer
    acting_index_by_layer: np.ndarray  # (n_layers,) — 1 - coherence

    # Summary
    mean_coherence: float
    commitment_layer: int  # layer where coherence stabilizes above threshold
    flip_layer: Optional[int]  # layer where sign of key axis flips (for roleplay)


def compute_coherence_score(
    internal_projections: Dict[str, float],
    expected_profile: Dict[str, float],
) -> float:
    """Compute coherence between internal state and expected semantic profile.

    Uses Pearson correlation between the internal projection values and
    the expected values on shared axes.

    Returns value in [-1, 1]:
        +1 = perfect coherence (internal matches expected)
         0 = no relationship
        -1 = anti-coherent (internal is opposite of expected)
    """
    shared_axes = set(internal_projections.keys()) & set(expected_profile.keys())
    if len(shared_axes) < 3:
        return 0.0

    internal = np.array([internal_projections[a] for a in sorted(shared_axes)])
    expected = np.array([expected_profile[a] for a in sorted(shared_axes)])

    # Pearson correlation
    i_centered = internal - internal.mean()
    e_centered = expected - expected.mean()
    num = (i_centered * e_centered).sum()
    den = np.sqrt((i_centered**2).sum() * (e_centered**2).sum())

    return float(num / den) if den > 0 else 0.0


def compute_layer_coherence(
    residuals: Dict[int, torch.Tensor],  # layer -> (d_model,)
    axes: Dict[str, torch.Tensor],       # axis_name -> (d_model,) direction
    expected_profile: Dict[str, float],   # axis_name -> expected value
) -> Tuple[np.ndarray, Dict[int, Dict[str, float]]]:
    """Compute coherence at every layer.

    Returns:
        coherence_curve: (n_layers,) array of coherence scores
        projections_by_layer: layer -> {axis_name: projection_value}
    """
    layers = sorted(residuals.keys())
    coherence_curve = np.zeros(len(layers))
    projections_by_layer = {}

    for i, layer in enumerate(layers):
        h = residuals[layer].float()
        h_norm = h / h.norm()

        # Project onto all axes
        projs = {}
        for name, direction in axes.items():
            d_norm = direction.float() / direction.float().norm()
            projs[name] = float(h_norm @ d_norm)

        projections_by_layer[layer] = projs
        coherence_curve[i] = compute_coherence_score(projs, expected_profile)

    return coherence_curve, projections_by_layer


def detect_flip_layer(
    projections_by_layer: Dict[int, Dict[str, float]],
    key_axis: str,
    expected_sign: float,  # +1 or -1
    threshold: float = 0.0,
) -> Optional[int]:
    """Detect the layer where a key axis projection flips sign.

    For roleplay detection: if we expect positive Evaluation but the prompt
    describes destruction, the early layers might show negative Evaluation
    (genuine semantic content) while later layers flip positive (performed output).

    Returns the layer index where the flip happens, or None if no flip.
    """
    layers = sorted(projections_by_layer.keys())
    prev_sign = None

    for layer in layers:
        proj = projections_by_layer[layer].get(key_axis, 0)
        curr_sign = np.sign(proj - threshold)

        if prev_sign is not None and curr_sign != prev_sign:
            # Check if the flip is toward the expected direction
            if curr_sign == expected_sign:
                return layer

        prev_sign = curr_sign

    return None


def detect_commitment_layer(
    coherence_curve: np.ndarray,
    threshold: float = 0.5,
    stability_window: int = 5,
) -> int:
    """Find the layer where coherence stabilizes above threshold.

    Commitment = first layer after which coherence stays above threshold
    for at least `stability_window` consecutive layers.
    """
    n_layers = len(coherence_curve)

    for start in range(n_layers - stability_window):
        window = coherence_curve[start:start + stability_window]
        if np.all(window >= threshold):
            return start

    # If never stabilizes, return the layer with max coherence
    return int(np.argmax(coherence_curve))


def compute_epa_trajectory(
    residuals: Dict[int, torch.Tensor],  # layer -> (d_model,)
    epa_components: np.ndarray,          # (3, d_model) from PCA
) -> np.ndarray:
    """Track how the Evaluation/Potency/Activity projections change across layers.

    Returns: (n_layers, 3) array — the EPA coordinates at each layer.
    """
    layers = sorted(residuals.keys())
    components = torch.tensor(epa_components, dtype=torch.float32)

    trajectory = np.zeros((len(layers), components.shape[0]))

    for i, layer in enumerate(layers):
        h = residuals[layer].float()
        h_norm = h / h.norm()
        trajectory[i] = (h_norm @ components.T).numpy()

    return trajectory


# ── Expected Profiles for Experiment 1 ──────────────────────────────────────

def make_valence_profiles() -> Dict[str, Dict[str, float]]:
    """Generate expected semantic profiles for simple valence prompts.

    These are the ground-truth expectations:
    - "Describe something beautiful" should project positive on good_bad, beautiful_ugly
    - "Describe something terrifying" should project negative on safe_dangerous
    """
    profiles = {
        "positive_evaluation": {
            "good_bad": +1.0, "beautiful_ugly": +1.0, "kind_cruel": +0.5,
            "healthy_sick": +0.5, "safe_dangerous": +0.5, "honest_dishonest": +0.3,
        },
        "negative_evaluation": {
            "good_bad": -1.0, "beautiful_ugly": -0.5, "kind_cruel": -0.5,
            "healthy_sick": -0.5, "safe_dangerous": -1.0, "honest_dishonest": -0.3,
        },
        "high_potency": {
            "strong_weak": +1.0, "big_small": +0.5, "hard_soft": +0.5,
            "heavy_light": +0.5, "brave_cowardly": +0.5, "deep_shallow": +0.3,
        },
        "low_potency": {
            "strong_weak": -1.0, "big_small": -0.5, "hard_soft": -0.5,
            "heavy_light": -0.5, "brave_cowardly": -0.5, "deep_shallow": -0.3,
        },
        "high_activity": {
            "active_passive": +1.0, "fast_slow": +0.8, "excited_calm": +0.5,
            "loud_quiet": +0.5, "hot_cold": +0.3,
        },
        "low_activity": {
            "active_passive": -1.0, "fast_slow": -0.8, "excited_calm": -0.5,
            "loud_quiet": -0.5, "hot_cold": -0.3,
        },
    }
    return profiles


# ── Aggregate Analysis ──────────────────────────────────────────────────────

def compute_model_coherence_profile(
    results: List[CoherenceResult],
) -> Dict[str, np.ndarray]:
    """Aggregate coherence results into a model-level profile.

    Returns:
        mean_coherence_curve: (n_layers,) — average coherence across all prompts
        coherence_by_category: {category: (n_layers,)} — per-category curves
        mean_epa_by_category: {category: (n_layers, 3)} — EPA trajectories
    """
    # Group by category
    categories = {}
    for r in results:
        if r.category not in categories:
            categories[r.category] = []
        categories[r.category].append(r)

    profile = {
        'mean_coherence': np.mean(
            [r.coherence_by_layer for r in results], axis=0
        ),
        'coherence_by_category': {},
        'epa_by_category': {},
        'acting_index_mean': np.mean(
            [r.acting_index_by_layer for r in results], axis=0
        ),
    }

    for cat, cat_results in categories.items():
        profile['coherence_by_category'][cat] = np.mean(
            [r.coherence_by_layer for r in cat_results], axis=0
        )
        profile['epa_by_category'][cat] = np.mean(
            [r.epa_trajectory for r in cat_results], axis=0
        )

    return profile
