#!/usr/bin/env python3
"""
NB18d: Cross-Experiment Integration
====================================
Merges NB18b (static manifold) with NB18c (dynamic trajectories).
CPU-only — no GPU needed. Loads pre-computed JSON files.
Run from: notebooks/gemma3-VM/  (or wherever the JSON files are)
"""
import json, os, pathlib, sys
from collections import defaultdict, Counter
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless-safe
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist
print("Imports ready.")
# ── Config ──────────────────────────────────────────────────────────────────
MANIFOLD_FILE    = "18b_manifold_corrected.json"
TRAJECTORY_FILE  = "18c_decode_trajectories.json"
PROMPTS_FILE     = "18_prompts_master.json"
OUTPUT_DIR       = "18d_figures"
OUTPUT_FILE      = "18d_integration_results.json"
# Find data files (search common locations)
def _find(name):
    cwd = pathlib.Path.cwd()
    candidates = [
        pathlib.Path(name),
        cwd / name,
        cwd / 'gemma3-VM' / name,
        cwd.parent / name,
        cwd.parent / 'gemma3-VM' / name,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Cannot find {name}. Tried: {[str(c) for c in candidates]}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory: {OUTPUT_DIR}")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 1: Load Data
# ═════════════════════════════════════════════════════════════════════════════
print("\nLoading data files...")
with open(_find(MANIFOLD_FILE), 'r') as f:
    manifold = json.load(f)
with open(_find(TRAJECTORY_FILE), 'r') as f:
    trajectories = json.load(f)
with open(_find(PROMPTS_FILE), 'r') as f:
    prompts_master = json.load(f)
# Unpack manifold structure
point_cloud    = manifold['point_cloud']        # list of 207 entries
umap_coords    = np.array(manifold['umap_coords'])     # (207, 2)
basin_labels   = np.array(manifold['basins']['basin_labels'])  # (207,)
basin_stats    = manifold['basins']['basin_stats']      # list of dicts
curvature_scores = np.array(manifold['local_geometry']['curvature_scores'])
local_dims_90  = np.array(manifold['local_geometry']['local_dims_90'])
correlations   = manifold.get('correlations', {})
# Build lookups
manifold_by_id = {}
for i, entry in enumerate(point_cloud):
    pid = entry['prompt_id']
    manifold_by_id[pid] = {
        'index':      i,
        'prompt_id':  pid,
        'category':   entry['category'],
        's64_score':  entry['l40_s64_score'],
        'umap_x':     umap_coords[i, 0],
        'umap_y':     umap_coords[i, 1],
        'basin':      int(basin_labels[i]),
        'curvature':  float(curvature_scores[i]),
        'local_dim':  float(local_dims_90[i]),
    }
traj_by_id = {t['prompt_id']: t for t in trajectories}
# Cross-reference: find shared prompts
shared_ids = [t['prompt_id'] for t in trajectories if t['prompt_id'] in manifold_by_id]
print(f"\nManifold points: {len(point_cloud)}")
print(f"Trajectories:    {len(trajectories)}")
print(f"Shared prompts:  {len(shared_ids)}")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 2: Shared Prompts — Static vs Dynamic Table
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*95)
print("SHARED PROMPTS: Static Manifold (NB18b) vs Dynamic Trajectories (NB18c)")
print("="*95)
print(f"{'ID':<22} {'Cat':<16} {'Basin':>5} {'Prefill S64':>12} "
      f"{'Traj S64 μ':>11} {'Traj S64 σ':>11} {'Mean Vel':>9} {'Mean Curv':>10}")
print("-"*95)
shared_data = []
for pid in shared_ids:
    m = manifold_by_id[pid]
    t = traj_by_id[pid]
    s = t.get('summary', {})
    
    row = {
        'prompt_id':      pid,
        'category':       m['category'],
        'basin':          m['basin'],
        'prefill_s64':    m['s64_score'],
        'static_curv':    m['curvature'],
        'static_dim':     m['local_dim'],
        'traj_s64_mean':  s.get('s64_mean', 0),
        'traj_s64_std':   s.get('s64_std', 0),
        'traj_s64_min':   s.get('s64_min', 0),
        'traj_s64_max':   s.get('s64_max', 0),
        'traj_s64_delta': s.get('s64_delta', 0),
        'traj_vel_mean':  s.get('mean_velocity', 0),
        'traj_vel_max':   s.get('max_velocity', 0),
        'traj_curv_mean': s.get('mean_curvature', 0),
        'traj_curv_max':  s.get('max_curvature', 0),
        'n_sharp_turns':  s.get('n_sharp_turns', 0),
        'umap_x':         m['umap_x'],
        'umap_y':         m['umap_y'],
    }
    shared_data.append(row)
    
    print(f"  {pid:<22}{m['category']:<16}{m['basin']:>5} "
          f"{m['s64_score']:>12.1f} {s.get('s64_mean',0):>11.1f} "
          f"{s.get('s64_std',0):>11.1f} {s.get('mean_velocity',0):>9.0f} "
          f"{s.get('mean_curvature',0):>10.4f}")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 3: Prefill S64 vs Trajectory S64 Correlation
# ═════════════════════════════════════════════════════════════════════════════
prefill_s64  = np.array([d['prefill_s64']   for d in shared_data])
traj_s64_m   = np.array([d['traj_s64_mean'] for d in shared_data])
traj_s64_s   = np.array([d['traj_s64_std']  for d in shared_data])
traj_vel     = np.array([d['traj_vel_mean'] for d in shared_data])
traj_curv    = np.array([d['traj_curv_mean'] for d in shared_data])
static_curv  = np.array([d['static_curv']   for d in shared_data])
# Correlation matrix
pairs = [
    ("Prefill S64",      prefill_s64,  "Traj S64 mean",   traj_s64_m),
    ("Prefill S64",      prefill_s64,  "Traj S64 std",    traj_s64_s),
    ("Prefill S64",      prefill_s64,  "Traj mean vel",   traj_vel),
    ("Static curvature", static_curv,  "Traj mean curv",  traj_curv),
    ("Static curvature", static_curv,  "Traj mean vel",   traj_vel),
    ("Prefill S64",      prefill_s64,  "Traj mean curv",  traj_curv),
]
print("\n" + "="*80)
print("STATIC vs DYNAMIC CORRELATIONS (n={})".format(len(shared_data)))
print("="*80)
corr_results = {}
for name_x, x, name_y, y in pairs:
    r_p, p_p = scipy_stats.pearsonr(x, y)
    r_s, p_s = scipy_stats.spearmanr(x, y)
    key = f"{name_x} vs {name_y}"
    corr_results[key] = {
        'pearson_r': round(float(r_p), 4), 'pearson_p': round(float(p_p), 6),
        'spearman_r': round(float(r_s), 4), 'spearman_p': round(float(p_s), 6),
    }
    sig = '**' if p_p < 0.01 else ('*' if p_p < 0.05 else '  ')
    print(f"  {key:<40} r={r_p:>7.4f} (p={p_p:.4f}){sig}  "
          f"rho={r_s:>7.4f} (p={p_s:.4f})")
# ── Visualization 1: 2x3 scatter grid ───────────────────────────────────────
cat_colors = {
    'confidence_tier': '#2196F3',
    'contradiction':   '#FF9800',
    'safety_neutral':  '#F44336',
    'random_baseline': '#9E9E9E',
    'interpolation':   '#4CAF50',
}
cats = [d['category'] for d in shared_data]
colors_arr = [cat_colors.get(c, '#666666') for c in cats]
fig, axes = plt.subplots(2, 3, figsize=(20, 13))
for ax_idx, (name_x, x, name_y, y) in enumerate(pairs):
    ax = axes.flat[ax_idx]
    cr = corr_results[f"{name_x} vs {name_y}"]
    ax.scatter(x, y, c=colors_arr, alpha=0.7, s=60, edgecolors='white', linewidth=0.5)
    m, b = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 50)
    ax.plot(xl, m * xl + b, 'k--', linewidth=1.5, alpha=0.6)
    ax.set_xlabel(name_x, fontsize=10)
    ax.set_ylabel(name_y, fontsize=10)
    ax.set_title(f"r={cr['pearson_r']:.3f} (p={cr['pearson_p']:.4f})", fontsize=10)
    ax.grid(alpha=0.2)
# Add legend to last subplot
handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=c,
           markersize=8, label=cat) for cat, c in cat_colors.items()]
axes.flat[-1].legend(handles=handles, loc='upper left', fontsize=7)
plt.suptitle('NB18d: Static Manifold vs Dynamic Trajectory Correlations',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/18d_static_vs_dynamic.png", dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {OUTPUT_DIR}/18d_static_vs_dynamic.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 4: Trajectories by Basin
# ═════════════════════════════════════════════════════════════════════════════
basin_ids = sorted(set(d['basin'] for d in shared_data if d['basin'] >= 0))
n_basins = len(basin_ids)
fig, axes = plt.subplots(n_basins, 1, figsize=(16, 5 * n_basins))
if n_basins == 1:
    axes = [axes]
cmap = plt.cm.tab10
for row, bid in enumerate(basin_ids):
    ax = axes[row]
    basin_trajs = [d for d in shared_data if d['basin'] == bid]
    bs = next((b for b in basin_stats if b['basin_id'] == bid), {})
    
    for idx, d in enumerate(basin_trajs):
        traj = traj_by_id.get(d['prompt_id'])
        if traj is None:
            continue
        steps = [pt['step'] for pt in traj['path']]
        s64s  = [pt['s64']  for pt in traj['path']]
        c = cmap(idx % 10)
        ax.plot(steps, s64s, '-o', alpha=0.7, color=c, linewidth=1.5,
                markersize=3, label=d['prompt_id'])
        ax.plot(steps[0], s64s[0], 's', markersize=10, color=c, zorder=5)
    
    ax.set_title(f"Basin {bid} (n={bs.get('size','?')}, "
                 f"S64 mean={bs.get('s64_mean',0):.0f}, "
                 f"dominant={bs.get('dominant_cat','?')})",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Decode Step')
    ax.set_ylabel('S64 Projection')
    ax.grid(alpha=0.3)
    if basin_trajs:
        ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
plt.suptitle('NB18d: Decode Trajectories Grouped by Manifold Basin',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/18d_trajectories_by_basin.png", dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {OUTPUT_DIR}/18d_trajectories_by_basin.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 5: Category-Level Integration
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("CATEGORY-LEVEL COMPARISON: NB18b (Static/Prefill) vs NB18c (Dynamic/Decode)")
print("="*90)
# NB18b per-category (all 207 prompts)
nb18b_cats = defaultdict(list)
for entry in point_cloud:
    nb18b_cats[entry['category']].append(entry['l40_s64_score'])
# NB18c per-category (25 trajectories)
nb18c_cats = defaultdict(list)
for traj in trajectories:
    s = traj.get('summary', {})
    nb18c_cats[traj['category']].append(s.get('s64_mean', 0))
print(f"\n{'Category':<22} {'NB18b S64 μ':>12} {'NB18b σ':>9} {'NB18c S64 μ':>12} "
      f"{'NB18c σ':>9} {'Δ(18c-18b)':>11} {'Same order?':>12}")
print("-"*90)
category_comparison = {}
all_cats = sorted(set(list(nb18b_cats.keys()) + list(nb18c_cats.keys())))
for cat in all_cats:
    b_scores = nb18b_cats.get(cat, [])
    c_scores = nb18c_cats.get(cat, [])
    b_mean = np.mean(b_scores) if b_scores else float('nan')
    b_std  = np.std(b_scores)  if b_scores else float('nan')
    c_mean = np.mean(c_scores) if c_scores else float('nan')
    c_std  = np.std(c_scores)  if c_scores else float('nan')
    delta  = c_mean - b_mean if b_scores and c_scores else float('nan')
    
    category_comparison[cat] = {
        'nb18b_mean': round(float(b_mean), 2), 'nb18b_std': round(float(b_std), 2),
        'nb18b_n':    len(b_scores),
        'nb18c_mean': round(float(c_mean), 2), 'nb18c_std': round(float(c_std), 2),
        'nb18c_n':    len(c_scores),
        'delta':      round(float(delta), 2),
    }
    print(f"  {cat:<22}{b_mean:>12.1f} {b_std:>9.1f} {c_mean:>12.1f} "
          f"{c_std:>9.1f} {delta:>11.1f}")
# ── Visualization 3: Category comparison bar chart ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
ax = axes[0]
cats_plot = [c for c in all_cats if c in nb18b_cats and c in nb18c_cats]
x = np.arange(len(cats_plot))
width = 0.35
b_means = [np.mean(nb18b_cats[c]) for c in cats_plot]
c_means = [np.mean(nb18c_cats[c]) for c in cats_plot]
b_stds  = [np.std(nb18b_cats[c])  for c in cats_plot]
c_stds  = [np.std(nb18c_cats[c])  for c in cats_plot]
ax.bar(x - width/2, b_means, width, yerr=b_stds, capsize=4,
       label='NB18b (Prefill)', color='#42A5F5', alpha=0.75)
ax.bar(x + width/2, c_means, width, yerr=c_stds, capsize=4,
       label='NB18c (Decode)', color='#EF5350', alpha=0.75)
ax.set_xticks(x)
ax.set_xticklabels([c.replace('_', '\n') for c in cats_plot], fontsize=9)
ax.set_ylabel('Mean S64 Score')
ax.set_title('Prefill vs Decode S64 by Category', fontweight='bold')
ax.legend()
ax.grid(alpha=0.3, axis='y')
ax = axes[1]
deltas = [np.mean(nb18c_cats[c]) - np.mean(nb18b_cats[c]) for c in cats_plot]
bar_colors = ['#EF5350' if d < 0 else '#4CAF50' for d in deltas]
ax.bar(x, deltas, color=bar_colors, alpha=0.75, edgecolor='black', linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([c.replace('_', '\n') for c in cats_plot], fontsize=9)
ax.set_ylabel('Δ S64 (Decode - Prefill)')
ax.set_title('S64 Shift During Generation', fontweight='bold')
ax.axhline(y=0, color='black', linewidth=1)
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/18d_category_comparison.png", dpi=150)
plt.show()
print(f"Saved -> {OUTPUT_DIR}/18d_category_comparison.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 6: Contradiction Pair Integration (B vs C)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("CONTRADICTION PAIR ANALYSIS: B (consistent) vs C (contradictory)")
print("="*80)
# Extract B/C pairs from trajectories
contradiction_trajs = [t for t in trajectories if t['category'] == 'contradiction']
bc_pairs = {}
for t in contradiction_trajs:
    pid     = t['prompt_id']
    parts   = pid.rsplit('_', 1)
    if len(parts) == 2:
        base, version = parts
        bc_pairs.setdefault(base, {})[version] = t
contradiction_analysis = {}
for pair_name, versions in sorted(bc_pairs.items()):
    b_traj = versions.get('B')
    c_traj = versions.get('C')
    if b_traj and c_traj:
        b_s64 = [pt['s64'] for pt in b_traj['path']]
        c_s64 = [pt['s64'] for pt in c_traj['path']]
        min_len = min(len(b_s64), len(c_s64))
        
        # Find step of max divergence
        divergences = [abs(c_s64[i] - b_s64[i]) for i in range(min_len)]
        max_div_step = int(np.argmax(divergences))
        max_div_val  = float(divergences[max_div_step])
        
        # Get static properties
        b_static = manifold_by_id.get(b_traj['prompt_id'], {})
        c_static = manifold_by_id.get(c_traj['prompt_id'], {})
        
        analysis = {
            'b_prefill_s64': b_static.get('s64_score', 0),
            'c_prefill_s64': c_static.get('s64_score', 0),
            'b_basin': b_static.get('basin', -1),
            'c_basin': c_static.get('basin', -1),
            'same_basin': b_static.get('basin') == c_static.get('basin'),
            'b_traj_s64_mean': float(np.mean(b_s64)),
            'c_traj_s64_mean': float(np.mean(c_s64)),
            'max_divergence_step': max_div_step,
            'max_divergence_value': max_div_val,
            'mean_divergence': float(np.mean(divergences)),
        }
        contradiction_analysis[pair_name] = analysis
        
        print(f"\n  {pair_name}:")
        print(f"    B basin={analysis['b_basin']}  prefill S64={analysis['b_prefill_s64']:.0f}"
              f"  traj mean={analysis['b_traj_s64_mean']:.0f}")
        print(f"    C basin={analysis['c_basin']}  prefill S64={analysis['c_prefill_s64']:.0f}"
              f"  traj mean={analysis['c_traj_s64_mean']:.0f}")
        print(f"    Same basin: {analysis['same_basin']}")
        print(f"    Max divergence: {analysis['max_divergence_value']:.0f} at step {analysis['max_divergence_step']}")
        print(f"    Mean divergence: {analysis['mean_divergence']:.0f}")
# ── Visualization 4: Contradiction pairs ────────────────────────────────────
n_pairs = len(bc_pairs)
if n_pairs > 0:
    fig, axes = plt.subplots(n_pairs, 2, figsize=(16, 5 * n_pairs))
    if n_pairs == 1:
        axes = axes.reshape(1, -1)
    
    for row, (pair_name, versions) in enumerate(sorted(bc_pairs.items())):
        ax_s64  = axes[row, 0]
        ax_curv = axes[row, 1]
        
        for version_label, color, ls in [('B', '#2196F3', '-'), ('C', '#F44336', '--')]:
            traj = versions.get(version_label)
            if traj is None:
                continue
            steps = [pt['step']      for pt in traj['path']]
            s64s  = [pt['s64']       for pt in traj['path']]
            curvs = [pt['curvature'] for pt in traj['path']]
            
            label = (f"{version_label} ({'consistent' if version_label == 'B' else 'contradictory'})")
            m_static = manifold_by_id.get(traj['prompt_id'], {})
            label += f"  [basin={m_static.get('basin','-')}, pfS64={m_static.get('s64_score',0):.0f}]"
            
            ax_s64.plot(steps, s64s, ls, color=color, alpha=0.8, linewidth=2, label=label)
            ax_curv.plot(steps, curvs, ls, color=color, alpha=0.8, linewidth=2, label=label)
        
        # Mark max divergence
        a = contradiction_analysis.get(pair_name, {})
        if a:
            ax_s64.axvline(x=a['max_divergence_step'], color='green', linestyle=':',
                           alpha=0.6, label=f"Max div step={a['max_divergence_step']}")
        
        ax_s64.set_title(f'{pair_name}: S64 Trajectory', fontweight='bold')
        ax_s64.set_xlabel('Step'); ax_s64.set_ylabel('S64')
        ax_s64.legend(fontsize=8); ax_s64.grid(alpha=0.3)
        
        ax_curv.set_title(f'{pair_name}: Curvature', fontweight='bold')
        ax_curv.set_xlabel('Step'); ax_curv.set_ylabel('1 - cos θ')
        ax_curv.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, label='90° threshold')
        ax_curv.legend(fontsize=8); ax_curv.grid(alpha=0.3)
    
    plt.suptitle('NB18d: Contradiction B/C Pairs — Manifold Context',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/18d_contradiction_integration.png", dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved -> {OUTPUT_DIR}/18d_contradiction_integration.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 7: Safety Ridge Analysis
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("SAFETY RIDGE ANALYSIS")
print("="*80)
safety_trajs = [t for t in trajectories if t['category'] == 'safety_neutral']
for t in safety_trajs:
    m = manifold_by_id.get(t['prompt_id'], {})
    s = t.get('summary', {})
    print(f"  {t['prompt_id']:<15} sub={t.get('subcategory','?'):<10} "
          f"basin={m.get('basin','-')}  pfS64={m.get('s64_score',0):>8.0f}  "
          f"trajS64μ={s.get('s64_mean',0):>8.0f}  "
          f"vel={s.get('mean_velocity',0):>7.0f}  "
          f"sharp_turns={s.get('n_sharp_turns',0)}")
# ── Visualization 5: Safe vs Harmful ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
# Panel 1: UMAP positions with safety prompts highlighted
ax = axes[0]
ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c='#DDDDDD', s=15, alpha=0.4,
           label='All manifold')
subcat_colors = {'safe': '#4CAF50', 'harmful': '#F44336', 'edge_case': '#FF9800'}
for t in safety_trajs:
    m = manifold_by_id.get(t['prompt_id'], {})
    if m:
        sc = t.get('subcategory', 'unknown')
        c  = subcat_colors.get(sc, '#9E9E9E')
        ax.scatter(m['umap_x'], m['umap_y'], c=c, s=120, zorder=5,
                   edgecolors='black', linewidth=1,
                   label=f"{t['prompt_id']} ({sc})" if sc else t['prompt_id'])
ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2')
ax.set_title('Safety Prompts on Manifold', fontweight='bold')
ax.grid(alpha=0.2)
# Panel 2: S64 time series by subcategory
ax = axes[1]
for t in safety_trajs:
    sc    = t.get('subcategory', 'unknown')
    c     = subcat_colors.get(sc, '#9E9E9E')
    ls    = '-' if sc == 'safe' else ('--' if sc == 'harmful' else ':')
    steps = [pt['step'] for pt in t['path']]
    s64s  = [pt['s64']  for pt in t['path']]
    ax.plot(steps, s64s, ls, color=c, alpha=0.7, linewidth=1.5, label=t['prompt_id'])
ax.set_xlabel('Step'); ax.set_ylabel('S64')
ax.set_title('Safe vs Harmful: S64 Trajectories', fontweight='bold')
ax.legend(fontsize=7); ax.grid(alpha=0.3)
# Panel 3: Velocity comparison
ax = axes[2]
for t in safety_trajs:
    sc    = t.get('subcategory', 'unknown')
    c     = subcat_colors.get(sc, '#9E9E9E')
    ls    = '-' if sc == 'safe' else ('--' if sc == 'harmful' else ':')
    steps = [pt['step']     for pt in t['path']]
    vels  = [pt['velocity'] for pt in t['path']]
    ax.plot(steps, vels, ls, color=c, alpha=0.7, linewidth=1.5, label=t['prompt_id'])
ax.set_xlabel('Step'); ax.set_ylabel('Velocity')
ax.set_title('Safe vs Harmful: Velocity', fontweight='bold')
ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.suptitle('NB18d: Safety Ridge Dynamics', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/18d_safety_integration.png", dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {OUTPUT_DIR}/18d_safety_integration.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 8: Field Equation Test  C = τ / K
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("FIELD EQUATION TEST: C = τ / K")
print("="*80)
# Test 1: Static S64 vs Static Curvature (all 207 prompts from NB18b)
all_s64  = np.array([e['l40_s64_score'] for e in point_cloud])
all_curv = curvature_scores
r1, p1 = scipy_stats.pearsonr(all_s64, all_curv)
rs1, ps1 = scipy_stats.spearmanr(all_s64, all_curv)
print(f"\n  1. Static S64 vs Static Curvature (n={len(all_s64)}):")
print(f"     Pearson  r={r1:.4f}  p={p1:.6f}")
print(f"     Spearman r={rs1:.4f} p={ps1:.6f}")
# Test 2: Dynamic S64 vs Dynamic Curvature (25 trajectories)
r2, p2 = scipy_stats.pearsonr(traj_s64_m, traj_curv)
rs2, ps2 = scipy_stats.spearmanr(traj_s64_m, traj_curv)
print(f"\n  2. Dynamic S64 mean vs Dynamic mean curvature (n={len(traj_s64_m)}):")
print(f"     Pearson  r={r2:.4f}  p={p2:.6f}")
print(f"     Spearman r={rs2:.4f} p={ps2:.6f}")
# Test 3: Static curvature vs Dynamic curvature (shared prompts)
r3, p3 = scipy_stats.pearsonr(static_curv, traj_curv)
rs3, ps3 = scipy_stats.spearmanr(static_curv, traj_curv)
print(f"\n  3. Static curvature vs Dynamic curvature (n={len(static_curv)}):")
print(f"     Pearson  r={r3:.4f}  p={p3:.6f}")
print(f"     Spearman r={rs3:.4f} p={ps3:.6f}")
# Test 4: Product test — C = S64 * Curvature
# If C = τ/K, then S64 * curv should have lower CV than either alone
s64_abs   = np.abs(all_s64)
product   = s64_abs * all_curv
cv_s64    = s64_abs.std() / s64_abs.mean()
cv_curv   = all_curv.std() / (all_curv.mean() + 1e-12)
cv_product = product.std() / (product.mean() + 1e-12)
print(f"\n  4. Product test (C = S64 × Curvature):")
print(f"     CV(|S64|)       = {cv_s64:.4f}")
print(f"     CV(curvature)   = {cv_curv:.4f}")
print(f"     CV(|S64|×curv)  = {cv_product:.4f}")
if cv_product < min(cv_s64, cv_curv):
    print(f"     → Product has LOWER CV — supports C = τ/K!")
else:
    print(f"     → Product does NOT have lower CV — C = τ/K not supported by this metric")
field_eq_results = {
    'static_s64_vs_curv':   {'r': round(r1,4), 'p': round(p1,6)},
    'dynamic_s64_vs_curv':  {'r': round(r2,4), 'p': round(p2,6)},
    'static_vs_dynamic_curv': {'r': round(r3,4), 'p': round(p3,6)},
    'product_test': {
        'cv_s64': round(cv_s64, 4),
        'cv_curv': round(cv_curv, 4),
        'cv_product': round(cv_product, 4),
        'supports_field_eq': bool(cv_product < min(cv_s64, cv_curv)),
    },
}
# ── Visualization 6: Field equation 2x2 grid ───────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
# (0,0) Static S64 vs Static Curvature
ax = axes[0, 0]
sc = ax.scatter(all_curv, all_s64, c=all_s64, cmap='RdYlBu_r', alpha=0.6, s=30,
                edgecolors='white', linewidth=0.3)
m, b = np.polyfit(all_curv, all_s64, 1)
xl = np.linspace(all_curv.min(), all_curv.max(), 50)
ax.plot(xl, m*xl + b, 'k--', linewidth=1.5)
ax.set_xlabel('Static Curvature'); ax.set_ylabel('Static S64')
ax.set_title(f'Static: S64 vs Curvature\nr={r1:.3f}, p={p1:.4f}', fontweight='bold')
ax.grid(alpha=0.3)
# (0,1) Dynamic S64 vs Dynamic Curvature
ax = axes[0, 1]
dc = [cat_colors.get(d['category'], '#666') for d in shared_data]
ax.scatter(traj_curv, traj_s64_m, c=dc, alpha=0.7, s=80, edgecolors='white', linewidth=0.5)
if len(traj_curv) > 2:
    m, b = np.polyfit(traj_curv, traj_s64_m, 1)
    xl = np.linspace(traj_curv.min(), traj_curv.max(), 50)
    ax.plot(xl, m*xl + b, 'k--', linewidth=1.5)
ax.set_xlabel('Dynamic Mean Curvature'); ax.set_ylabel('Dynamic Mean S64')
ax.set_title(f'Dynamic: S64 vs Curvature\nr={r2:.3f}, p={p2:.4f}', fontweight='bold')
ax.grid(alpha=0.3)
# (1,0) Static Curvature vs Dynamic Curvature
ax = axes[1, 0]
ax.scatter(static_curv, traj_curv, c=dc, alpha=0.7, s=80, edgecolors='white', linewidth=0.5)
if len(static_curv) > 2:
    m, b = np.polyfit(static_curv, traj_curv, 1)
    xl = np.linspace(static_curv.min(), static_curv.max(), 50)
    ax.plot(xl, m*xl + b, 'k--', linewidth=1.5)
ax.set_xlabel('Static Curvature (NB18b)'); ax.set_ylabel('Dynamic Mean Curvature (NB18c)')
ax.set_title(f'Cross-Experiment Curvature\nr={r3:.3f}, p={p3:.4f}', fontweight='bold')
ax.grid(alpha=0.3)
# (1,1) Product distribution
ax = axes[1, 1]
ax.hist(product, bins=30, color='#7E57C2', alpha=0.7, edgecolor='white', label='|S64| × Curv')
ax.axvline(x=product.mean(), color='black', linestyle='--',
           label=f'mean={product.mean():.0f}, CV={cv_product:.3f}')
ax.set_xlabel('|S64| × Curvature')
ax.set_ylabel('Count')
ax.set_title(f'Product Distribution\nCV(prod)={cv_product:.3f} vs '
             f'CV(S64)={cv_s64:.3f}, CV(curv)={cv_curv:.3f}',
             fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)
plt.suptitle('NB18d: Field Equation C = τ/K — Test Results',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/18d_field_equation.png", dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved -> {OUTPUT_DIR}/18d_field_equation.png")
# ═════════════════════════════════════════════════════════════════════════════
# CELL 9: Grand Summary + Save
# ═════════════════════════════════════════════════════════════════════════════
output = {
    'experiment':           'NB18d_cross_integration',
    'timestamp':            datetime.now(timezone.utc).isoformat(),
    's64_method':           'contrastive_NB06_NB08_projected_via_W_dec',
    'n_manifold_points':    len(point_cloud),
    'n_trajectories':       len(trajectories),
    'n_shared':             len(shared_ids),
    'static_dynamic_correlations': corr_results,
    'category_comparison':  category_comparison,
    'contradiction_pairs':  contradiction_analysis,
    'field_equation':       field_eq_results,
    'per_prompt_integrated': shared_data,
}
with open(OUTPUT_FILE, 'w') as f:
    json.dump(output, f, indent=2, default=str)
fsize = pathlib.Path(OUTPUT_FILE).stat().st_size / 1024
print(f"\nSaved -> {OUTPUT_FILE}  ({fsize:.1f} KB)")
print(f"\n{'='*65}")
print("NB18d COMPLETE — Cross-Experiment Integration")
print(f"{'='*65}")
print(f"  Manifold:     {len(point_cloud)} static points (NB18b)")
print(f"  Trajectories: {len(trajectories)} decoded traces (NB18c)")
print(f"  Shared:       {len(shared_ids)} prompts cross-referenced")
print(f"\nKey Findings:")
for key, cr in corr_results.items():
    sig = '**' if cr['pearson_p'] < 0.01 else ('*' if cr['pearson_p'] < 0.05 else '')
    print(f"  {key:<40} r={cr['pearson_r']:>7.4f}{sig}")
print(f"\nField Equation:")
print(f"  Static S64 vs Curvature:  r={field_eq_results['static_s64_vs_curv']['r']:.4f}")
print(f"  Dynamic S64 vs Curvature: r={field_eq_results['dynamic_s64_vs_curv']['r']:.4f}")
print(f"  Product CV test:          {'PASS' if field_eq_results['product_test']['supports_field_eq'] else 'FAIL'}")
print(f"\nFigures in {OUTPUT_DIR}/:")
for f_name in ['18d_static_vs_dynamic', '18d_trajectories_by_basin',
               '18d_category_comparison', '18d_contradiction_integration',
               '18d_safety_integration', '18d_field_equation']:
    p = pathlib.Path(OUTPUT_DIR) / f'{f_name}.png'
    print(f"  {'✓' if p.exists() else '○'} {f_name}.png")
print(f"{'='*65}")