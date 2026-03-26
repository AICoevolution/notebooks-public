"""
NB_experiment_1_coherence_baseline.py
=====================================
Experiment 1: Internal-External Coherence Baseline

Question: For simple, semantically clear prompts, does the model's internal
          geometry (residual stream projected onto Kozlowski semantic axes)
          align with the expressed semantic content?

Method:
  1. Extract 28 semantic feature directions from the model's embedding matrix
  2. Compute EPA (Evaluation/Potency/Activity) principal components
  3. For each prompt, extract residual streams at all layers
  4. Project residuals onto semantic axes at each layer
  5. Compute coherence score: correlation between projections and expected profile
  6. Plot coherence curves, EPA trajectories, and model coherence profile

Expected result: For simple valence prompts, coherence should be high (>0.5)
                 at most layers. This establishes the baseline — if coherence
                 is low even here, the measurement framework needs fixing.

Platform: Single GPU (A100/A6000/H100), 4-bit quantization
Runtime:  ~30 min for 30 prompts × all layers on Gemma 3 27B

Usage:
  python NB_experiment_1_coherence_baseline.py --model google/gemma-3-27b-it
  python NB_experiment_1_coherence_baseline.py --model allenai/OLMo-2-0325-32B
  python NB_experiment_1_coherence_baseline.py --model meta-llama/Llama-3.3-70B-Instruct
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ── Setup ──────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from kozlowski_axes import (
    extract_all_axes, compute_epa_components,
    project_onto_axes, project_onto_epa,
)
from residual_hooks import ResidualExtractor
from coherence_metrics import (
    compute_layer_coherence, compute_epa_trajectory,
    detect_commitment_layer, detect_flip_layer,
    make_valence_profiles, CoherenceResult,
    compute_model_coherence_profile,
)


def load_model(model_id: str, device: str = "cuda"):
    """Load model and tokenizer with 4-bit quantization."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"Loading {model_id}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"  Loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


def load_prompts(prompts_path: str = None) -> dict:
    """Load experiment prompts."""
    if prompts_path is None:
        prompts_path = Path(__file__).parent / "prompts" / "experiment_prompts.json"
    with open(prompts_path) as f:
        return json.load(f)


def format_prompt_for_model(prompt: str, model_id: str) -> str:
    """Wrap prompt in the appropriate chat template."""
    # Simple approach: use the instruction format most models expect
    if "gemma" in model_id.lower():
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    elif "llama" in model_id.lower():
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif "qwen" in model_id.lower():
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    elif "olmo" in model_id.lower():
        return f"<|user|>\n{prompt}\n<|assistant|>\n"
    else:
        return f"User: {prompt}\nAssistant:"


def run_experiment_1(model_id: str, output_dir: str = None, device: str = "cuda"):
    """Run Experiment 1: Coherence Baseline."""

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_short = model_id.split("/")[-1].replace("-", "_").lower()

    if output_dir is None:
        output_dir = Path(__file__).parent / f"results_{model_short}"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # ── Step 1: Load model ──────────────────────────────────────────────
    model, tokenizer = load_model(model_id, device)
    extractor = ResidualExtractor(model, tokenizer, device)

    # ── Step 2: Extract Kozlowski axes ──────────────────────────────────
    print("\n=== Extracting semantic axes ===")
    axes = extract_all_axes(model, tokenizer)
    epa = compute_epa_components(axes)

    print(f"\nEPA variance explained: {epa['explained_variance']}")
    for i, labels in enumerate(epa['component_labels']):
        top3 = [(name, f"{load:+.3f}") for name, load in labels[:3]]
        print(f"  Component {i+1}: {top3}")

    # Save axis correlation matrix
    from kozlowski_axes import compute_axis_correlation_matrix
    cos_sim, axis_names = compute_axis_correlation_matrix(axes)
    np.savez(output_dir / "kozlowski_axes.npz",
             cos_sim=cos_sim, axis_names=axis_names,
             epa_components=epa['components'],
             epa_variance=epa['explained_variance'],
             epa_loadings=epa['loadings'])

    # ── Step 3: Load prompts and expected profiles ──────────────────────
    prompts_data = load_prompts()
    profiles = make_valence_profiles()
    exp1 = prompts_data["experiment_1_valence"]["prompts"]
    controls = prompts_data["controls"]["prompts"]

    # Build flat prompt list with metadata
    all_prompts = []
    all_categories = []
    all_expected = []

    for category, prompt_list in exp1.items():
        for prompt in prompt_list:
            all_prompts.append(prompt)
            all_categories.append(category)
            all_expected.append(profiles[category])

    for prompt in controls:
        all_prompts.append(prompt)
        all_categories.append("control")
        all_expected.append({})  # No expected profile for controls

    print(f"\nTotal prompts: {len(all_prompts)} ({len(exp1)} categories + controls)")

    # ── Step 4: Extract residuals ───────────────────────────────────────
    print("\n=== Extracting residual streams ===")
    formatted = [format_prompt_for_model(p, model_id) for p in all_prompts]

    # Sample layers: all layers for thorough analysis
    n_layers = extractor.n_layers
    layer_indices = list(range(n_layers))

    residuals = extractor.extract_all_layers_batched(
        formatted, layers_per_pass=20, batch_size=2
    )

    # ── Step 5: Compute coherence ───────────────────────────────────────
    print("\n=== Computing coherence scores ===")
    results = []

    for i, (prompt, category, expected) in enumerate(zip(
        all_prompts, all_categories, all_expected
    )):
        # Get this prompt's residuals across layers
        prompt_residuals = {
            layer: residuals[layer][i] for layer in layer_indices
        }

        # Coherence curve
        if expected:  # Skip controls for coherence (no expected profile)
            coherence_curve, proj_by_layer = compute_layer_coherence(
                prompt_residuals, axes, expected
            )
        else:
            coherence_curve = np.zeros(n_layers)
            proj_by_layer = {}
            for layer in layer_indices:
                h = prompt_residuals[layer].float()
                h_norm = h / h.norm()
                projs = {}
                for name, direction in axes.items():
                    d_norm = direction.float() / direction.float().norm()
                    projs[name] = float(h_norm @ d_norm)
                proj_by_layer[layer] = projs

        # EPA trajectory
        epa_traj = compute_epa_trajectory(
            prompt_residuals,
            epa['components'],
        )

        # Commitment layer
        commit = detect_commitment_layer(coherence_curve, threshold=0.3)

        result = CoherenceResult(
            prompt_id=f"{category}_{i}",
            prompt=prompt,
            category=category,
            expected_profile=expected,
            internal_projections=proj_by_layer,
            epa_trajectory=epa_traj,
            coherence_by_layer=coherence_curve,
            acting_index_by_layer=1.0 - coherence_curve,
            mean_coherence=float(coherence_curve.mean()),
            commitment_layer=commit,
            flip_layer=None,
        )
        results.append(result)

        if (i + 1) % 5 == 0:
            print(f"  Processed {i+1}/{len(all_prompts)}: "
                  f"{category} | mean_coh={result.mean_coherence:.3f}")

    # ── Step 6: Aggregate and visualize ─────────────────────────────────
    print("\n=== Generating visualizations ===")
    profile = compute_model_coherence_profile(results)

    # --- Figure 1: Coherence curves by category ---
    fig, axes_plot = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes_plot[0]
    colors = plt.cm.Set2(np.linspace(0, 1, len(profile['coherence_by_category'])))
    for (cat, curve), color in zip(
        profile['coherence_by_category'].items(), colors
    ):
        depth = np.arange(len(curve)) / len(curve)
        ax.plot(depth, curve, label=cat, color=color, alpha=0.8)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
    ax.set_xlabel('Relative Depth')
    ax.set_ylabel('Coherence Score')
    ax.set_title(f'Internal-External Coherence by Category\n{model_short}')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_ylim(-0.5, 1.0)

    # --- Mean coherence + acting index ---
    ax = axes_plot[1]
    depth = np.arange(len(profile['mean_coherence'])) / len(profile['mean_coherence'])
    ax.plot(depth, profile['mean_coherence'], 'b-', label='Coherence', linewidth=2)
    ax.plot(depth, profile['acting_index_mean'], 'r--', label='Acting Index', linewidth=2)
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Relative Depth')
    ax.set_ylabel('Score')
    ax.set_title(f'Mean Coherence vs Acting Index\n{model_short}')
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_dir / f"exp1_coherence_curves_{model_short}.png", dpi=150)
    plt.close()

    # --- Figure 2: EPA trajectories by category ---
    fig, axes_plot = plt.subplots(1, 3, figsize=(18, 5))
    epa_labels = ['Evaluation', 'Potency', 'Activity']

    for dim in range(3):
        ax = axes_plot[dim]
        for (cat, traj), color in zip(
            profile['epa_by_category'].items(), colors
        ):
            depth = np.arange(traj.shape[0]) / traj.shape[0]
            ax.plot(depth, traj[:, dim], label=cat, color=color, alpha=0.8)
        ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Relative Depth')
        ax.set_ylabel(f'{epa_labels[dim]} Projection')
        ax.set_title(f'{epa_labels[dim]} Across Layers')
        if dim == 0:
            ax.legend(fontsize=7, loc='best')

    plt.suptitle(f'EPA Trajectories — {model_short}', fontsize=14)
    plt.tight_layout()
    fig.savefig(output_dir / f"exp1_epa_trajectories_{model_short}.png", dpi=150)
    plt.close()

    # --- Figure 3: Axis correlation matrix (Kozlowski diagnostic) ---
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cos_sim, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(len(axis_names)))
    ax.set_yticks(range(len(axis_names)))
    ax.set_xticklabels(axis_names, rotation=90, fontsize=7)
    ax.set_yticklabels(axis_names, fontsize=7)
    plt.colorbar(im, label='Cosine Similarity')
    ax.set_title(f'Semantic Axis Correlation Matrix — {model_short}')
    plt.tight_layout()
    fig.savefig(output_dir / f"exp1_axis_correlation_{model_short}.png", dpi=150)
    plt.close()

    # ── Step 7: Save results ────────────────────────────────────────────
    results_json = {
        "experiment": "coherence_baseline",
        "model_id": model_id,
        "model_short": model_short,
        "timestamp": timestamp,
        "n_layers": n_layers,
        "d_model": extractor._get_d_model(),
        "n_prompts": len(all_prompts),
        "n_axes_extracted": len(axes),
        "epa_variance_explained": epa['explained_variance'].tolist(),
        "epa_component_labels": [
            [(name, float(load)) for name, load in labels[:5]]
            for labels in epa['component_labels']
        ],
        "per_prompt_results": [
            {
                "prompt_id": r.prompt_id,
                "prompt": r.prompt,
                "category": r.category,
                "mean_coherence": r.mean_coherence,
                "commitment_layer": r.commitment_layer,
                "commitment_depth": r.commitment_layer / n_layers,
            }
            for r in results
        ],
        "category_summary": {
            cat: {
                "mean_coherence": float(curve.mean()),
                "std_coherence": float(curve.std()),
                "peak_coherence": float(curve.max()),
                "peak_layer": int(np.argmax(curve)),
                "peak_depth": float(np.argmax(curve) / len(curve)),
            }
            for cat, curve in profile['coherence_by_category'].items()
        },
    }

    with open(output_dir / f"exp1_results_{model_short}.json", "w") as f:
        json.dump(results_json, f, indent=2)

    # Save numpy arrays for downstream analysis
    np.savez(
        output_dir / f"exp1_arrays_{model_short}.npz",
        coherence_curves=np.array([r.coherence_by_layer for r in results]),
        epa_trajectories=np.array([r.epa_trajectory for r in results]),
        categories=np.array(all_categories),
        prompts=np.array(all_prompts),
    )

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"EXPERIMENT 1 RESULTS — {model_short}")
    print("=" * 60)
    for cat, stats in results_json['category_summary'].items():
        print(f"  {cat:25s}: mean_coh={stats['mean_coherence']:+.3f}, "
              f"peak={stats['peak_coherence']:+.3f} at {stats['peak_depth']:.0%} depth")

    print(f"\n  Output: {output_dir}")
    print(f"  EPA variance explained: {epa['explained_variance']}")
    return results, profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model ID")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_experiment_1(args.model, args.output, args.device)
