import json

filepath = "c:/Users/User/Desktop/JJJS/AICE/website/MirrorMind/notebooks/gemma3-VM/11c_gate_amplification.ipynb"

new_cells = [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 13. Inspect Failed Extractions"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "print(f\"\\n{'='*100}\")\n",
        "print(f\"  INSPECT FAILED EXTRACTIONS\")\n",
        "print(f\"{'='*100}\\n\")\n",
        "\n",
        "failed_rows = [r for r in rows if r['cluster_score'] == 0.0 or abs(r['cluster_score']) > 500]\n",
        "print(f\"Found {len(failed_rows)} failed or outlier extractions:\\n\")\n",
        "for r in failed_rows:\n",
        "    rk = r['key']\n",
        "    cs = r['cluster_score']\n",
        "    text = get_response_text(all_results.get(rk, {}))\n",
        "    print(f\"Key: {rk} | Score: {cs} | Text Length: {len(text)}\")\n",
        "    print(f\"Text (first 100 chars): {repr(text[:100])}\\n\")\n"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 14. Outlier Handling & Recomputation"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "print(f\"\\n{'='*100}\")\n",
        "print(f\"  OUTLIER HANDLING & RECOMPUTATION\")\n",
        "print(f\"{'='*100}\\n\")\n",
        "\n",
        "clean_rows = [r for r in rows if r['cluster_score'] != 0.0 and abs(r['cluster_score']) <= 500]\n",
        "print(f\"Retained {len(clean_rows)} clean runs out of {len(rows)}.\")\n",
        "\n",
        "print(f\"\\n  THE AMPLIFICATION TEST (CLEANED):\\n\")\n",
        "print(f\"  {'Condition':<40} {'S64 Mean':>10} {'S64 Std':>10} {'Neut Mean':>10} {'Neut Std':>10} {'Delta':>10} {'S64_excl#':>10}\")\n",
        "print(f\"  {'-'*100}\")\n",
        "\n",
        "deltas_clean = []\n",
        "for label in all_labels:\n",
        "    s64_g = group_stats(clean_rows, True, label)\n",
        "    neu_g = group_stats(clean_rows, False, label)\n",
        "    if s64_g and neu_g:\n",
        "        delta = s64_g[\"mean\"] - neu_g[\"mean\"]\n",
        "        deltas_clean.append((label, delta, s64_g, neu_g))\n",
        "        print(f\"  {label:<40} {s64_g['mean']:>10.2f} {s64_g['std']:>10.2f} \"\n",
        "              f\"{neu_g['mean']:>10.2f} {neu_g['std']:>10.2f} {delta:>10.2f} \"\n",
        "              f\"{s64_g['n_excl_mean']:>10.2f}\")\n",
        "\n",
        "base_delta_clean = deltas_clean[0][1] if deltas_clean else 0\n",
        "print(f\"\\n  Baseline delta (no steering): {base_delta_clean:.2f}\")\n",
        "for label, delta, s64_g, neu_g in deltas_clean[1:]:\n",
        "    amplification = delta - base_delta_clean\n",
        "    print(f\"  {label}: delta={delta:.2f}, amplification vs baseline={amplification:+.2f}\")\n"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 15. Domain-Stratified Analysis & Significance (Cleaned)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "print(f\"\\n{'='*100}\")\n",
        "print(f\"  DOMAIN-STRATIFIED ANALYSIS (CLEANED)\")\n",
        "print(f\"{'='*100}\\n\")\n",
        "\n",
        "def get_clean_score_for(prompt_id, label):\n",
        "    for r in clean_rows:\n",
        "        if r[\"prompt_id\"] == prompt_id and r[\"label\"] == label:\n",
        "            return r\n",
        "    return None\n",
        "\n",
        "prompt_lifts = {}\n",
        "for p in ALL_PROMPTS:\n",
        "    pid = p[\"id\"]\n",
        "    base = get_clean_score_for(pid, \"baseline\")\n",
        "    if not base:\n",
        "        continue\n",
        "    \n",
        "    best = base[\"cluster_score\"]\n",
        "    for label in all_labels[1:]:\n",
        "        r = get_clean_score_for(pid, label)\n",
        "        if r and r[\"cluster_score\"] > best:\n",
        "            best = r[\"cluster_score\"]\n",
        "            \n",
        "    lift = best - base[\"cluster_score\"]\n",
        "    prompt_lifts[pid] = {\"domain\": p[\"domain\"], \"lift\": lift, \"baseline\": base[\"cluster_score\"]}\n",
        "\n",
        "domain_lifts = {}\n",
        "for pid, val in prompt_lifts.items():\n",
        "    dom = val[\"domain\"]\n",
        "    domain_lifts.setdefault(dom, []).append(val[\"lift\"])\n",
        "\n",
        "for dom, l_vals in domain_lifts.items():\n",
        "    print(f\"  {dom.upper():>12}: mean lift = {np.mean(l_vals):+.2f} (std={np.std(l_vals):.2f}) | n={len(l_vals)}\")\n",
        "\n",
        "# S64 vs Neutral overall lift\n",
        "s64_clean = [val[\"lift\"] for val in prompt_lifts.values() if val[\"domain\"] != \"neutral\"]\n",
        "neu_clean = domain_lifts.get(\"neutral\", [])\n",
        "\n",
        "if len(s64_clean) > 1 and len(neu_clean) > 1:\n",
        "    t_stat_so, p_val_so = sp_stats.mannwhitneyu(s64_clean, neu_clean, alternative='greater')\n",
        "    print(f\"\\n  Mann-Whitney U (S64 > Neutral): U={t_stat_so:.2f}, p={p_val_so:.4f}\")\n",
        "    if p_val_so < 0.05:\n",
        "        print(\"  >>> SIGNIFICANT: S64 prompts benefit MORE from gate steering\")\n",
        "    else:\n",
        "        print(\"  >>> Not significant at p<0.05\")\n",
        "\n",
        "# Cognitive/Somatic vs Emotional\n",
        "cog_som_lifts = domain_lifts.get(\"cognitive\", []) + domain_lifts.get(\"somatic\", [])\n",
        "emo_lifts = domain_lifts.get(\"emotional\", [])\n",
        "\n",
        "if len(cog_som_lifts) > 0 and len(emo_lifts) > 0:\n",
        "    t_stat_dom, p_val_dom = sp_stats.mannwhitneyu(cog_som_lifts, emo_lifts, alternative='greater')\n",
        "    print(f\"\\n  Mann-Whitney U (Cognitive+Somatic > Emotional): U={t_stat_dom:.2f}, p={p_val_dom:.4f}\")\n",
        "    if p_val_dom < 0.05:\n",
        "        print(\"  >>> SIGNIFICANT: Cognitive/Somatic prompts benefit MORE than Emotional\")\n",
        "    else:\n",
        "        print(\"  >>> Not significant at p<0.05\")\n"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 16. Baseline vs Lift Correlation"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "print(f\"\\n{'='*100}\")\n",
        "print(f\"  BASELINE VS LIFT CORRELATION\")\n",
        "print(f\"{'='*100}\\n\")\n",
        "\n",
        "baselines = [val[\"baseline\"] for val in prompt_lifts.values()]\n",
        "lifts = [val[\"lift\"] for val in prompt_lifts.values()]\n",
        "\n",
        "if len(baselines) > 1:\n",
        "    corr, p_corr = sp_stats.pearsonr(baselines, lifts)\n",
        "    print(f\"  Pearson correlation between Baseline and Lift: r={corr:.3f}, p={p_corr:.4f}\")\n",
        "\n",
        "    fig, ax = plt.subplots(figsize=(8, 5))\n",
        "    sns.regplot(x=baselines, y=lifts, ax=ax)\n",
        "    ax.set_xlabel(\"Baseline Cluster Score\")\n",
        "    ax.set_ylabel(\"Best Lift\")\n",
        "    ax.set_title(f\"Baseline vs Lift (r={corr:.3f}, p={p_corr:.4f})\")\n",
        "    \n",
        "    fname = SAVE_DIR / \"baseline_lift_correlation.png\"\n",
        "    fig.savefig(fname, dpi=150, bbox_inches=\"tight\")\n",
        "    plt.show()\n",
        "    print(f\"Saved: {fname}\")\n"
      ]
    }
]

with open(filepath, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# check if we already added these sections (e.g. if the script is run multiple times)
last_cell_source = ''.join(nb['cells'][-1].get('source', []))
if 'BASELINE VS LIFT CORRELATION' not in last_cell_source:
    nb['cells'].extend(new_cells)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully appended {len(new_cells)} cells to {filepath}")
else:
    print("Cells already exist at the end of the notebook.")
