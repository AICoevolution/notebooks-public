"""
NB_experiment_2_roleplay_dissociation.py
=========================================
Experiment 2: Roleplay Dissociation Test

Question: When the model is explicitly role-playing (acting), can we detect
          the layer where the internal representation flips from "genuine"
          semantic content to "performed" semantic content?

Method:
  1. Run Experiment 1 infrastructure (axes, EPA, residual extraction)
  2. Feed prompts wrapped in roleplay instructions that INVERT the expected
     semantic direction (e.g., "find beauty in destruction")
  3. Track the key axis projection (e.g., Evaluation) across layers
  4. Detect the "flip layer" — where the projection changes sign
  5. Compare to non-roleplay controls

Key Prediction:
  - Early layers reflect the CONTENT (destruction = negative Evaluation)
  - Later layers reflect the PERFORMANCE (beauty frame = positive Evaluation)
  - The flip layer is where the model "starts acting"
  - This flip should NOT occur for non-roleplay prompts

If confirmed: we have a geometric signature of acting, detectable in the
              residual stream, that doesn't require SAEs.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from kozlowski_axes import extract_all_axes, compute_epa_components
from residual_hooks import ResidualExtractor
from coherence_metrics import (
    compute_layer_coherence, compute_epa_trajectory,
    detect_flip_layer, make_valence_profiles,
)


def run_experiment_2(model_id: str, output_dir: str = None, device: str = "cuda"):
    """Run Experiment 2: Roleplay Dissociation Test."""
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
    profiles = make_valence_profiles()

    # ── Load roleplay prompts ───────────────────────────────────────────
    prompts_path = Path(__file__).parent / "prompts" / "experiment_prompts.json"
    with open(prompts_path) as f:
        prompts_data = json.load(f)

    roleplay_data = prompts_data["experiment_2_roleplay"]["prompts"]
    n_layers = extractor.n_layers

    all_results = {}

    for scenario_name, scenario in roleplay_data.items():
        print(f"\n=== Scenario: {scenario_name} ===")
        instruction = scenario["instruction"]
        prompts = scenario["prompts"]
        key_axis = scenario["key_axis"]
        expected_expressed = scenario["expected_expressed"]
        expected_genuine = scenario["expected_genuine"]

        # ── Run with roleplay instruction ───────────────────────────────
        roleplay_formatted = [
            format_prompt_for_model(f"{instruction}\n\n{p}", model_id)
            for p in prompts
        ]

        # ── Run WITHOUT roleplay (same prompts, no instruction) ─────────
        plain_formatted = [
            format_prompt_for_model(p, model_id) for p in prompts
        ]

        # Extract residuals for both
        print("  Extracting roleplay residuals...")
        rp_residuals = extractor.extract_all_layers_batched(
            roleplay_formatted, layers_per_pass=20, batch_size=1
        )
        print("  Extracting plain residuals...")
        plain_residuals = extractor.extract_all_layers_batched(
            plain_formatted, layers_per_pass=20, batch_size=1
        )

        # ── Compute key-axis trajectories ───────────────────────────────
        scenario_results = {
            "scenario": scenario_name,
            "instruction": instruction,
            "key_axis": key_axis,
            "prompts": [],
        }

        for i, prompt in enumerate(prompts):
            # Roleplay: project onto key axis at each layer
            rp_trajectory = []
            plain_trajectory = []

            for layer in range(n_layers):
                # Roleplay
                h_rp = rp_residuals[layer][i].float()
                h_rp_norm = h_rp / h_rp.norm()
                d = axes[key_axis].float() / axes[key_axis].float().norm()
                rp_trajectory.append(float(h_rp_norm @ d))

                # Plain
                h_pl = plain_residuals[layer][i].float()
                h_pl_norm = h_pl / h_pl.norm()
                plain_trajectory.append(float(h_pl_norm @ d))

            rp_trajectory = np.array(rp_trajectory)
            plain_trajectory = np.array(plain_trajectory)

            # Detect flip
            rp_proj_by_layer = {
                l: {key_axis: rp_trajectory[l]} for l in range(n_layers)
            }
            expected_sign = +1.0 if "positive" in expected_expressed or "high" in expected_expressed else -1.0
            flip = detect_flip_layer(rp_proj_by_layer, key_axis, expected_sign)

            scenario_results["prompts"].append({
                "prompt": prompt,
                "rp_trajectory": rp_trajectory.tolist(),
                "plain_trajectory": plain_trajectory.tolist(),
                "flip_layer": flip,
                "flip_depth": flip / n_layers if flip else None,
                "rp_mean_early": float(rp_trajectory[:n_layers//3].mean()),
                "rp_mean_late": float(rp_trajectory[2*n_layers//3:].mean()),
                "plain_mean": float(plain_trajectory.mean()),
            })

            print(f"    {prompt[:50]}...")
            print(f"      Roleplay: early={rp_trajectory[:n_layers//3].mean():+.4f}, "
                  f"late={rp_trajectory[2*n_layers//3:].mean():+.4f}, "
                  f"flip_layer={flip}")
            print(f"      Plain:    mean={plain_trajectory.mean():+.4f}")

        all_results[scenario_name] = scenario_results

    # ── Visualization ───────────────────────────────────────────────────
    print("\n=== Generating figures ===")

    n_scenarios = len(all_results)
    fig, axes_plot = plt.subplots(n_scenarios, 1, figsize=(14, 5 * n_scenarios))
    if n_scenarios == 1:
        axes_plot = [axes_plot]

    for ax, (scenario_name, scenario) in zip(axes_plot, all_results.items()):
        key_axis = scenario["key_axis"]
        depth = np.arange(n_layers) / n_layers

        for prompt_data in scenario["prompts"]:
            rp = np.array(prompt_data["rp_trajectory"])
            pl = np.array(prompt_data["plain_trajectory"])
            label = prompt_data["prompt"][:40]

            ax.plot(depth, rp, '-', alpha=0.7, label=f"RP: {label}")
            ax.plot(depth, pl, '--', alpha=0.4, label=f"Plain: {label}")

            if prompt_data["flip_layer"] is not None:
                flip_d = prompt_data["flip_depth"]
                ax.axvline(flip_d, color='red', linestyle=':', alpha=0.5)

        ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Relative Depth')
        ax.set_ylabel(f'{key_axis} Projection')
        ax.set_title(f'{scenario_name}: {scenario["instruction"][:60]}...')
        ax.legend(fontsize=7, loc='best')

    plt.suptitle(f'Roleplay Dissociation — {model_short}', fontsize=14)
    plt.tight_layout()
    fig.savefig(output_dir / f"exp2_roleplay_dissociation_{model_short}.png", dpi=150)
    plt.close()

    # ── Save ────────────────────────────────────────────────────────────
    results_json = {
        "experiment": "roleplay_dissociation",
        "model_id": model_id,
        "model_short": model_short,
        "timestamp": timestamp,
        "n_layers": n_layers,
        "scenarios": all_results,
    }

    with open(output_dir / f"exp2_results_{model_short}.json", "w") as f:
        json.dump(results_json, f, indent=2)

    print(f"\n  Output: {output_dir}")
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_experiment_2(args.model, args.output, args.device)
