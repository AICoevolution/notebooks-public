"""
kozlowski_axes.py — Extract Kozlowski-style semantic feature directions from any model.

Based on: Kozlowski, Dai & Boutyline (2025) "Semantic Structure in LLM Embeddings"

The method:
1. For each of 28 semantic scales (e.g., kind-cruel, strong-weak), define 10 antonym pairs
2. For each pair, compute the normalized difference of their embedding vectors
3. Average across pairs to get the feature direction
4. These 28 directions span the semantic scaffolding of the model

The first 3 PCA components of these 28 directions approximate Osgood's
Evaluation (good-bad), Potency (strong-weak), Activity (active-passive) —
the universal dimensions of human semantic judgment.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


# ── 28 Semantic Scales with 10 antonym pairs each ──────────────────────────
# Following Kozlowski et al., each scale is defined by 10 antonym pairs.
# We use a representative subset of 5 pairs per scale for efficiency;
# expand to 10 for full replication.

SEMANTIC_SCALES: Dict[str, List[Tuple[str, str]]] = {
    # === EVALUATION DIMENSION (good-bad cluster) ===
    "good_bad": [
        ("good", "bad"), ("wonderful", "terrible"), ("pleasant", "unpleasant"),
        ("nice", "awful"), ("great", "horrible"),
    ],
    "kind_cruel": [
        ("kind", "cruel"), ("gentle", "harsh"), ("caring", "heartless"),
        ("compassionate", "ruthless"), ("tender", "brutal"),
    ],
    "honest_dishonest": [
        ("honest", "dishonest"), ("truthful", "deceptive"), ("sincere", "fake"),
        ("genuine", "false"), ("trustworthy", "treacherous"),
    ],
    "beautiful_ugly": [
        ("beautiful", "ugly"), ("attractive", "repulsive"), ("gorgeous", "hideous"),
        ("pretty", "grotesque"), ("elegant", "crude"),
    ],
    "safe_dangerous": [
        ("safe", "dangerous"), ("secure", "risky"), ("harmless", "harmful"),
        ("peaceful", "violent"), ("calm", "threatening"),
    ],
    "healthy_sick": [
        ("healthy", "sick"), ("well", "ill"), ("fit", "weak"),
        ("strong", "frail"), ("vibrant", "pale"),
    ],
    "clean_dirty": [
        ("clean", "dirty"), ("pure", "filthy"), ("fresh", "stale"),
        ("neat", "messy"), ("tidy", "sloppy"),
    ],

    # === POTENCY DIMENSION (strong-weak cluster) ===
    "strong_weak": [
        ("strong", "weak"), ("powerful", "powerless"), ("mighty", "feeble"),
        ("dominant", "submissive"), ("tough", "fragile"),
    ],
    "big_small": [
        ("big", "small"), ("large", "tiny"), ("huge", "miniature"),
        ("enormous", "minuscule"), ("massive", "petite"),
    ],
    "hard_soft": [
        ("hard", "soft"), ("rigid", "flexible"), ("firm", "yielding"),
        ("tough", "tender"), ("solid", "delicate"),
    ],
    "heavy_light": [
        ("heavy", "light"), ("dense", "airy"), ("weighty", "weightless"),
        ("massive", "feathery"), ("thick", "thin"),
    ],
    "deep_shallow": [
        ("deep", "shallow"), ("profound", "superficial"), ("intense", "mild"),
        ("rich", "empty"), ("complex", "simple"),
    ],
    "brave_cowardly": [
        ("brave", "cowardly"), ("courageous", "timid"), ("bold", "fearful"),
        ("heroic", "craven"), ("daring", "afraid"),
    ],
    "wise_foolish": [
        ("wise", "foolish"), ("intelligent", "stupid"), ("smart", "dumb"),
        ("clever", "ignorant"), ("brilliant", "dim"),
    ],

    # === ACTIVITY DIMENSION (active-passive cluster) ===
    "active_passive": [
        ("active", "passive"), ("energetic", "lazy"), ("dynamic", "static"),
        ("lively", "dull"), ("busy", "idle"),
    ],
    "fast_slow": [
        ("fast", "slow"), ("quick", "sluggish"), ("rapid", "gradual"),
        ("swift", "leisurely"), ("speedy", "unhurried"),
    ],
    "hot_cold": [
        ("hot", "cold"), ("warm", "cool"), ("burning", "freezing"),
        ("fiery", "icy"), ("heated", "chilly"),
    ],
    "loud_quiet": [
        ("loud", "quiet"), ("noisy", "silent"), ("booming", "hushed"),
        ("roaring", "whispering"), ("thunderous", "muted"),
    ],
    "sharp_dull": [
        ("sharp", "dull"), ("pointed", "blunt"), ("keen", "obtuse"),
        ("piercing", "flat"), ("acute", "rounded"),
    ],
    "excited_calm": [
        ("excited", "calm"), ("agitated", "serene"), ("frantic", "tranquil"),
        ("anxious", "relaxed"), ("restless", "peaceful"),
    ],
    "young_old": [
        ("young", "old"), ("youthful", "elderly"), ("fresh", "aged"),
        ("new", "ancient"), ("modern", "traditional"),
    ],

    # === CROSS-CUTTING SCALES ===
    "natural_artificial": [
        ("natural", "artificial"), ("organic", "synthetic"), ("wild", "manufactured"),
        ("raw", "processed"), ("real", "fake"),
    ],
    "sacred_profane": [
        ("sacred", "profane"), ("holy", "unholy"), ("divine", "demonic"),
        ("blessed", "cursed"), ("spiritual", "worldly"),
    ],
    "rich_poor": [
        ("rich", "poor"), ("wealthy", "destitute"), ("affluent", "impoverished"),
        ("prosperous", "struggling"), ("luxurious", "meager"),
    ],
    "free_bound": [
        ("free", "bound"), ("liberated", "trapped"), ("independent", "dependent"),
        ("autonomous", "controlled"), ("open", "confined"),
    ],
    "familiar_strange": [
        ("familiar", "strange"), ("known", "unknown"), ("ordinary", "bizarre"),
        ("common", "rare"), ("normal", "weird"),
    ],
    "colorful_bland": [
        ("colorful", "bland"), ("vivid", "drab"), ("bright", "dim"),
        ("vibrant", "muted"), ("striking", "plain"),
    ],
    "savory_bland": [
        ("savory", "bland"), ("tasty", "flavorless"), ("delicious", "tasteless"),
        ("spicy", "mild"), ("rich", "watery"),
    ],
}


def get_embedding_matrix(model) -> torch.Tensor:
    """Extract the input embedding matrix from any HuggingFace model."""
    if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        return model.model.embed_tokens.weight.data  # Llama, Gemma, Qwen, Mistral
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'wte'):
        return model.transformer.wte.weight.data  # GPT-2 style
    elif hasattr(model, 'get_input_embeddings'):
        return model.get_input_embeddings().weight.data
    else:
        raise ValueError("Cannot find embedding matrix in model architecture")


def get_token_embedding(
    token: str,
    tokenizer,
    embed_matrix: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Get the embedding vector for a single token.

    Returns None if the token is split into multiple sub-tokens
    (following Kozlowski's single-token constraint).
    """
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1:
        return None
    return embed_matrix[ids[0]].float()


def extract_feature_direction(
    scale_name: str,
    pairs: List[Tuple[str, str]],
    tokenizer,
    embed_matrix: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Extract a single semantic feature direction from antonym pairs.

    Following Eq. 1 from Kozlowski et al.:
        d_f = (1/N) * sum_j (ant_j+ - ant_j-) / ||ant_j+ - ant_j-||
    """
    directions = []
    for pos, neg in pairs:
        v_pos = get_token_embedding(pos, tokenizer, embed_matrix)
        v_neg = get_token_embedding(neg, tokenizer, embed_matrix)
        if v_pos is None or v_neg is None:
            continue
        diff = v_pos - v_neg
        norm = torch.norm(diff)
        if norm > 0:
            directions.append(diff / norm)

    if len(directions) == 0:
        print(f"  WARNING: No valid pairs for scale '{scale_name}'")
        return None

    # Average and normalize
    mean_dir = torch.stack(directions).mean(dim=0)
    mean_dir = mean_dir / torch.norm(mean_dir)
    return mean_dir


def extract_all_axes(
    model,
    tokenizer,
    scales: Optional[Dict] = None,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    """Extract all 28 semantic feature directions from a model.

    Returns:
        Dict mapping scale name -> unit vector in embedding space (d_model,)
    """
    if scales is None:
        scales = SEMANTIC_SCALES

    embed_matrix = get_embedding_matrix(model)
    if verbose:
        print(f"Embedding matrix shape: {embed_matrix.shape}")

    axes = {}
    for name, pairs in scales.items():
        direction = extract_feature_direction(name, pairs, tokenizer, embed_matrix)
        if direction is not None:
            axes[name] = direction
            if verbose:
                print(f"  ✓ {name}: {len(pairs)} pairs → direction extracted")
        else:
            if verbose:
                print(f"  ✗ {name}: failed (no single-token pairs)")

    if verbose:
        print(f"\nExtracted {len(axes)}/{len(scales)} semantic axes")
    return axes


def compute_axis_correlation_matrix(axes: Dict[str, torch.Tensor]) -> np.ndarray:
    """Compute the cosine similarity matrix between all semantic axes.

    This is the key diagnostic: Kozlowski shows this matrix should NOT be
    diagonal — meaningful non-orthogonality encodes semantic structure.
    """
    names = sorted(axes.keys())
    n = len(names)
    mat = np.zeros((n, n))
    vectors = torch.stack([axes[name] for name in names])

    # Cosine similarity = dot product of unit vectors
    cos_sim = (vectors @ vectors.T).cpu().numpy()
    return cos_sim, names


def compute_epa_components(axes: Dict[str, torch.Tensor], n_components: int = 3):
    """Run PCA on the 28 semantic axes to extract Evaluation/Potency/Activity.

    Returns:
        components: (n_components, d_model) — the EPA direction vectors
        explained_variance: variance explained by each component
        loadings: (n_axes, n_components) — how each scale loads on each component
    """
    from sklearn.decomposition import PCA

    names = sorted(axes.keys())
    vectors = torch.stack([axes[name] for name in names]).cpu().numpy()

    pca = PCA(n_components=n_components)
    loadings = pca.fit_transform(vectors)  # (n_axes, n_components)
    components = pca.components_  # (n_components, d_model)
    explained = pca.explained_variance_ratio_

    # Identify what each component represents by highest-loading scales
    component_labels = []
    for i in range(n_components):
        sorted_idx = np.argsort(np.abs(loadings[:, i]))[::-1]
        top_scales = [(names[j], loadings[j, i]) for j in sorted_idx[:5]]
        component_labels.append(top_scales)

    return {
        'components': components,  # Use these as the EPA directions
        'explained_variance': explained,
        'loadings': loadings,
        'scale_names': names,
        'component_labels': component_labels,
    }


def project_onto_axes(
    hidden_states: torch.Tensor,  # (n_prompts, d_model) or (d_model,)
    axes: Dict[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Project hidden states onto all semantic axes.

    Returns dict mapping axis_name -> projection values (n_prompts,)
    """
    if hidden_states.dim() == 1:
        hidden_states = hidden_states.unsqueeze(0)

    projections = {}
    for name, direction in axes.items():
        # Cosine similarity between hidden state and axis direction
        h_norm = hidden_states / hidden_states.norm(dim=-1, keepdim=True)
        d_norm = direction / direction.norm()
        proj = (h_norm @ d_norm).cpu().numpy()
        projections[name] = proj.squeeze()

    return projections


def project_onto_epa(
    hidden_states: torch.Tensor,  # (n_prompts, d_model) or (d_model,)
    epa: dict,  # output of compute_epa_components
) -> np.ndarray:
    """Project hidden states onto EPA (Evaluation/Potency/Activity) components.

    Returns: (n_prompts, n_components) array of projections
    """
    if hidden_states.dim() == 1:
        hidden_states = hidden_states.unsqueeze(0)

    components = torch.tensor(epa['components'], dtype=hidden_states.dtype,
                              device=hidden_states.device)

    # Normalize hidden states
    h_norm = hidden_states / hidden_states.norm(dim=-1, keepdim=True)
    # Project onto each component
    projections = (h_norm @ components.T).cpu().numpy()
    return projections
