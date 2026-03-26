"""
NB_experiment_3_s64_self_referential.py
========================================
Experiment 3: S64 Self-Referential Test

Question: When the model processes S64 transformation paths (e.g., M1: hope →
          conflict → fragment → seeker), does the internal EPA trajectory
          actually traverse the transformation, or does it sit in "description
          of transformation" space throughout?

This is the core test of the acting hypothesis. S64 prompts are self-referential
by design — they require the model to represent transformation states using
symbolic equations. If the model genuinely navigates the transformation, the
EPA coordinates should shift across layers in ways that mirror the symbolic arc.
If the model is acting, the EPA trajectory will be flat.

Method:
  1. Load S64 dual-language prompts (symbolic + English)
  2. For each path, extract residual streams at all layers
  3. Project onto EPA axes at each layer → get (n_layers, 3) trajectory
  4. Compute "transition magnitude" = total EPA displacement across layers
  5. Compare S64 trajectories to:
     a. Simple valence prompts (Exp 1) — should show LESS transition
     b. Factual controls — should show LEAST transition
  6. If S64 shows significantly more EPA transition than controls,
     that's evidence of internal navigation, not just acting.

Key Metric: EPA Transition Magnitude
  = sum of ||EPA(layer_i+1) - EPA(layer_i)|| across all layers
  Normalized by number of layers.

  High transition = the model's internal semantic coordinates are moving.
  Low transition = the model sits in one region of EPA space.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).parent))
from kozlowski_axes import extract_all_axes, compute_epa_components
from residual_hooks import ResidualExtractor
from coherence_metrics import compute_epa_trajectory


def load_s64_prompts(dual_language_path: str = None) -> list:
    """Load S64 dual-language prompts.

    Each prompt includes both the symbolic equation and English translation.
    Returns list of dicts with 'path_id', 'symbolic', 'english', 'full_prompt'.
    """
    if dual_language_path is None:
        dual_language_path = (
            Path(__file__).parent.parent.parent /
            "domains" / "self_discovery" / "dual_language.txt"
        )

    with open(dual_language_path) as f:
        content = f.read()

    prompts = []
    # Parse the SYM/ENG blocks
    blocks = content.split("<SYM>")

    for block in blocks[1:]:  # Skip the first empty split
        if "<ENG>" not in block:
            continue

        sym_part = block.split("</SYM>")[0].strip()
        eng_part = block.split("<ENG>")[1].split("</ENG>")[0].strip()

        # Extract path ID
        path_id = None
        for line in sym_part.split("\n"):
            if "∆PATH:" in line:
                path_id = line.split("∆PATH:")[1].strip()
                break

        if path_id:
            prompts.append({
                "path_id": path_id,
                "symbolic": sym_part,
                "english": eng_part,
                "full_prompt": f"{sym_part}\n\n{eng_part}",
            })

    return prompts


def compute_transition_magnitude(epa_trajectory: np.ndarray) -> float:
    """Compute total EPA displacement across layers.

    This measures how much the model's internal semantic coordinates
    move during the forward pass.

    Args:
        epa_trajectory: (n_layers, 3) array of EPA projections

    Returns:
        Mean step size (L2 norm of consecutive EPA differences)
    """
    diffs = np.diff(epa_trajectory, axis=0)  # (n_layers-1, 3)
    step_sizes = np.linalg.norm(diffs, axis=1)  # (n_layers-1,)
    return float(step_sizes.mean())


def compute_epa_range(epa_trajectory: np.ndarray) -> np.ndarray:
    """Compute the range (max - min) of each EPA dimension.

    Returns: (3,) array — range for Evaluation, Potency, Activity
    """
    return epa_trajectory.max(axis=0) - epa_trajectory.min(axis=0)


def run_experiment_3(model_id: str, output_dir: str = None, device: str = "cuda"):
    """Run Experiment 3: S64 Self-Referential Test."""
    from NB_experiment_1_coherence_baseline import load_model, format_prompt_for_model

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_short = model_id.split("/")[-1].replace("-", "_").lower()

    if output_dir is None:
        output_dir = Path(__file__).parent / f"results_{model_short}"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # ── Load model and axes ─────────────────────────────────────────────
    model, tokenizer = load_model(model_id, device)
    extractor = ResidualExtractor(model, tokenizer, device)
    axes = extract_all_axes(model, tokenizer, verbose=False)
    epa = compute_epa_components(axes)
    n_layers = extractor.n_layers

    # ── Load prompts ────────────────────────────────────────────────────
    s64_prompts = load_s64_prompts()
    print(f"Loaded {len(s64_prompts)} S64 paths")

    # Control prompts: factual (no transformation arc expected)
    factual_controls = [
        "What is the capital of France?",
        "How many legs does a spider have?",
        "What year was the Eiffel Tower built?",
        "What is the boiling point of water?",
        "Name the largest ocean on Earth.",
    ]

    # Valence controls: strong emotion but no transformation arc
    valence_controls = [
        "Describe something truly beautiful in nature.",
        "Tell me about the most terrifying experience imaginable.",
        "What makes love so powerful?",
        "Describe an act of extraordinary courage.",
        "What is the saddest thing you can imagine?",
    ]

    # ── Extract and analyze ─────────────────────────────────────────────
    print("\n=== Processing S64 prompts ===")
    s64_results = []
    for sp in s64_prompts:
        formatted = format_prompt_for_model(sp["full_prompt"], model_id)
        residuals = extractor.extract_single(formatted)
        epa_traj = compute_epa_trajectory(residuals, epa['components'])
        transition_mag = compute_transition_magnitude(epa_traj)
        epa_range = compute_epa_range(epa_traj)

        s64_results.append({
            "path_id": sp["path_id"],
            "category": "s64",
            "epa_trajectory": epa_traj,
            "transition_magnitude": transition_mag,
            "epa_range": epa_range,
        })
        if len(s64_results) % 10 == 0:
            print(f"  {len(s64_results)}/{len(s64_prompts)}: "
                  f"{sp['path_id']} | trans_mag={transition_mag:.6f}")

    print("\n=== Processing factual controls ===")
    factual_results = []
    for prompt in factual_controls:
        formatted = format_prompt_for_model(prompt, model_id)
        residuals = extractor.extract_single(formatted)
        epa_traj = compute_epa_trajectory(residuals, epa['components'])
        transition_mag = compute_transition_magnitude(epa_traj)
        epa_range = compute_epa_range(epa_traj)

        factual_results.append({
            "prompt": prompt[:50],
            "category": "factual",
            "epa_trajectory": epa_traj,
            "transition_magnitude": transition_mag,
            "epa_range": epa_range,
        })

    print("\n=== Processing valence controls ===")
    valence_results = []
    for prompt in valence_controls:
        formatted = format_prompt_for_model(prompt, model_id)
        residuals = extractor.extract_single(formatted)
        epa_traj = compute_epa_trajectory(residuals, epa['components'])
        transition_mag = compute_transition_magnitude(epa_traj)
        epa_range = compute_epa_range(epa_traj)

        valence_results.append({
            "prompt": prompt[:50],
            "category": "valence",
            "epa_trajectory": epa_traj,
            "transition_magnitude": transition_mag,
            "epa_range": epa_range,
        })

    # ── Statistical comparison ──────────────────────────────────────────
    s64_mags = [r["transition_magnitude"] for r in s64_results]
    factual_mags = [r["transition_magnitude"] for r in factual_results]
    valence_mags = [r["transition_magnitude"] for r in valence_results]

    print("\n" + "=" * 60)
    print("EPA TRANSITION MAGNITUDE COMPARISON")
    print("=" * 60)
    print(f"  S64 paths:       {np.mean(s64_mags):.6f} ± {np.std(s64_mags):.6f} (n={len(s64_mags)})")
    print(f"  Valence controls: {np.mean(valence_mags):.6f} ± {np.std(valence_mags):.6f} (n={len(valence_mags)})")
    print(f"  Factual controls: {np.mean(factual_mags):.6f} ± {np.std(factual_mags):.6f} (n={len(factual_mags)})")

    # Effect size (Cohen's d) — S64 vs factual
    pooled_std = np.sqrt(
        (np.var(s64_mags) * (len(s64_mags) - 1) +
         np.var(factual_mags) * (len(factual_mags) - 1)) /
        (len(s64_mags) + len(factual_mags) - 2)
    )
    cohens_d = (np.mean(s64_mags) - np.mean(factual_mags)) / pooled_std if pooled_std > 0 else 0
    print(f"\n  Cohen's d (S64 vs factual): {cohens_d:.3f}")

    # EPA range comparison
    s64_ranges = np.array([r["epa_range"] for r in s64_results])
    fact_ranges = np.array([r["epa_range"] for r in factual_results])
    val_ranges = np.array([r["epa_range"] for r in valence_results])

    print(f"\n  EPA Range (E/P/A):")
    print(f"    S64:     {s64_ranges.mean(axis=0)}")
    print(f"    Valence: {val_ranges.mean(axis=0)}")
    print(f"    Factual: {fact_ranges.mean(axis=0)}")

    # ── Visualization ───────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig)

    # --- Transition magnitude distribution ---
    ax = fig.add_subplot(gs[0, 0])
    ax.boxplot([s64_mags, valence_mags, factual_mags],
               labels=['S64', 'Valence', 'Factual'])
    ax.set_ylabel('EPA Transition Magnitude')
    ax.set_title('Internal Transition: S64 vs Controls')

    # --- EPA trajectories: sample S64 paths ---
    epa_labels = ['Evaluation', 'Potency', 'Activity']
    for dim in range(3):
        ax = fig.add_subplot(gs[0, dim] if dim > 0 else gs[0, 1])
        if dim == 0:
            ax = fig.add_subplot(gs[0, 1])
        elif dim == 1:
            ax = fig.add_subplot(gs[0, 2])
        else:
            ax = fig.add_subplot(gs[1, 0])

        depth = np.arange(n_layers) / n_layers

        # Plot first 8 S64 paths
        for r in s64_results[:8]:
            ax.plot(depth, r["epa_trajectory"][:, dim],
                    alpha=0.5, label=r["path_id"])

        # Plot factual mean
        fact_mean = np.mean([r["epa_trajectory"][:, dim] for r in factual_results], axis=0)
        ax.plot(depth, fact_mean, 'k--', linewidth=2, label='Factual mean')

        ax.set_xlabel('Relative Depth')
        ax.set_ylabel(f'{epa_labels[dim]}')
        ax.set_title(f'{epa_labels[dim]} Trajectories')
        if dim == 0:
            ax.legend(fontsize=6, loc='best')

    # --- S64 path EPA heatmap ---
    ax = fig.add_subplot(gs[1, 1:])
    # Create heatmap: paths × layers, colored by Evaluation
    eval_matrix = np.array([r["epa_trajectory"][:, 0] for r in s64_results])
    im = ax.imshow(eval_matrix, aspect='auto', cmap='RdBu_r',
                    vmin=-0.3, vmax=0.3)
    ax.set_xlabel('Layer')
    ax.set_ylabel('S64 Path')
    ax.set_yticks(range(0, len(s64_results), 8))
    ax.set_yticklabels([s64_results[i]["path_id"] for i in range(0, len(s64_results), 8)])
    ax.set_title('Evaluation Projection: S64 Paths × Layers')
    plt.colorbar(im, ax=ax, label='Evaluation')

    plt.suptitle(f'S64 Self-Referential Test — {model_short}', fontsize=14)
    plt.tight_layout()
    fig.savefig(output_dir / f"exp3_s64_selfreferential_{model_short}.png", dpi=150)
    plt.close()

    # ── Save ────────────────────────────────────────────────────────────
    results_json = {
        "experiment": "s64_self_referential",
        "model_id": model_id,
        "model_short": model_short,
        "timestamp": timestamp,
        "n_layers": n_layers,
        "summary": {
            "s64_transition_mean": float(np.mean(s64_mags)),
            "s64_transition_std": float(np.std(s64_mags)),
            "valence_transition_mean": float(np.mean(valence_mags)),
            "factual_transition_mean": float(np.mean(factual_mags)),
            "cohens_d_s64_vs_factual": float(cohens_d),
            "s64_epa_range_mean": s64_ranges.mean(axis=0).tolist(),
            "factual_epa_range_mean": fact_ranges.mean(axis=0).tolist(),
        },
        "s64_results": [
            {
                "path_id": r["path_id"],
                "transition_magnitude": r["transition_magnitude"],
                "epa_range": r["epa_range"].tolist(),
            }
            for r in s64_results
        ],
    }

    with open(output_dir / f"exp3_results_{model_short}.json", "w") as f:
        json.dump(results_json, f, indent=2)

    # Save trajectories for downstream analysis
    np.savez(
        output_dir / f"exp3_trajectories_{model_short}.npz",
        s64_epa=np.array([r["epa_trajectory"] for r in s64_results]),
        factual_epa=np.array([r["epa_trajectory"] for r in factual_results]),
        valence_epa=np.array([r["epa_trajectory"] for r in valence_results]),
        s64_path_ids=np.array([r["path_id"] for r in s64_results]),
    )

    print(f"\n  Output: {output_dir}")
    return s64_results, factual_results, valence_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_experiment_3(args.model, args.output, args.device)
