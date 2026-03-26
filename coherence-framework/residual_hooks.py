"""
residual_hooks.py — Extract residual stream activations at all layers during inference.

Compatible with: Gemma, Llama, Qwen, Mistral, OLMo (any HuggingFace causal LM).

Design:
- Uses forward hooks (no model modification needed)
- Captures the residual stream AFTER each transformer block
- Returns the last-token hidden state at each layer (the "decision point")
- Batched extraction to manage GPU memory
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager


class ResidualExtractor:
    """Extract residual stream hidden states from any HuggingFace causal LM."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._hooks = []
        self._activations = {}

        # Detect model architecture
        self.n_layers, self.layer_modules = self._detect_architecture()
        print(f"Detected {self.n_layers} layers, d_model={self._get_d_model()}")

    def _detect_architecture(self) -> Tuple[int, list]:
        """Find the transformer layers in the model."""
        # Try common architectures
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers = list(self.model.model.layers)  # Llama, Gemma, Qwen, Mistral
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = list(self.model.transformer.h)  # GPT-2, OLMo
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'decoder'):
            layers = list(self.model.model.decoder.layers)  # Some architectures
        else:
            raise ValueError(
                "Cannot detect model architecture. "
                "Supported: Llama, Gemma, Qwen, Mistral, GPT-2, OLMo"
            )
        return len(layers), layers

    def _get_d_model(self) -> int:
        """Get the hidden dimension (handles Gemma 3's nested text_config)."""
        if hasattr(self.model.config, 'text_config') and hasattr(self.model.config.text_config, 'hidden_size'):
            return self.model.config.text_config.hidden_size
        return self.model.config.hidden_size

    def _make_hook(self, layer_idx: int):
        """Create a forward hook that captures the output of a transformer block."""
        def hook_fn(module, input, output):
            # output is typically a tuple; first element is the hidden state
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            # Store last-token hidden state
            self._activations[layer_idx] = hidden[:, -1, :].detach().cpu()
        return hook_fn

    @contextmanager
    def _register_hooks(self, layer_indices: Optional[List[int]] = None):
        """Context manager to register and clean up hooks."""
        if layer_indices is None:
            layer_indices = list(range(self.n_layers))

        self._activations = {}
        self._hooks = []

        for idx in layer_indices:
            hook = self.layer_modules[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(hook)

        try:
            yield
        finally:
            for hook in self._hooks:
                hook.remove()
            self._hooks = []

    @torch.no_grad()
    def extract_single(
        self,
        prompt: str,
        layer_indices: Optional[List[int]] = None,
    ) -> Dict[int, torch.Tensor]:
        """Extract residual streams for a single prompt.

        Returns:
            Dict mapping layer_index -> hidden state tensor (d_model,)
        """
        if layer_indices is None:
            layer_indices = list(range(self.n_layers))

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with self._register_hooks(layer_indices):
            self.model(**inputs)

        return {k: v.squeeze(0) for k, v in self._activations.items()}

    @torch.no_grad()
    def extract_batch(
        self,
        prompts: List[str],
        layer_indices: Optional[List[int]] = None,
        batch_size: int = 4,
    ) -> Dict[int, torch.Tensor]:
        """Extract residual streams for multiple prompts.

        Returns:
            Dict mapping layer_index -> tensor of shape (n_prompts, d_model)
        """
        if layer_indices is None:
            layer_indices = list(range(self.n_layers))

        all_activations = {idx: [] for idx in layer_indices}

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]

            # Tokenize with padding
            inputs = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True,
                max_length=512
            ).to(self.device)

            # Get attention mask to find last real token per sequence
            attention_mask = inputs['attention_mask']
            last_token_idx = attention_mask.sum(dim=1) - 1  # (batch,)

            # Use custom hooks that respect padding
            self._activations = {}
            hooks = []
            for idx in layer_indices:
                def make_padded_hook(layer_idx, last_idx):
                    def hook_fn(module, input, output):
                        hidden = output[0] if isinstance(output, tuple) else output
                        # Gather last real token for each sequence
                        batch_indices = torch.arange(hidden.size(0))
                        last_hidden = hidden[batch_indices, last_idx].detach().cpu()
                        self._activations[layer_idx] = last_hidden
                    return hook_fn
                hook = self.layer_modules[idx].register_forward_hook(
                    make_padded_hook(idx, last_token_idx)
                )
                hooks.append(hook)

            try:
                self.model(**inputs)
            finally:
                for hook in hooks:
                    hook.remove()

            for idx in layer_indices:
                all_activations[idx].append(self._activations[idx])

        # Concatenate batches
        return {idx: torch.cat(tensors, dim=0) for idx, tensors in all_activations.items()}

    @torch.no_grad()
    def extract_all_layers_batched(
        self,
        prompts: List[str],
        layers_per_pass: int = 20,
        batch_size: int = 4,
    ) -> Dict[int, torch.Tensor]:
        """Extract all layers, processing in chunks to manage memory.

        For a model with 80 layers and layers_per_pass=20, this does 4 forward
        passes per batch, each hooking 20 layers.
        """
        all_layers = list(range(self.n_layers))
        all_results = {}

        for chunk_start in range(0, self.n_layers, layers_per_pass):
            chunk_layers = all_layers[chunk_start:chunk_start + layers_per_pass]
            print(f"  Extracting layers {chunk_layers[0]}-{chunk_layers[-1]}...")
            chunk_results = self.extract_batch(prompts, chunk_layers, batch_size)
            all_results.update(chunk_results)

        return all_results


def residuals_to_numpy(residuals: Dict[int, torch.Tensor]) -> np.ndarray:
    """Convert layer-indexed residuals to a single array.

    Returns: (n_layers, n_prompts, d_model) numpy array
    """
    layers = sorted(residuals.keys())
    return np.stack([residuals[l].numpy() for l in layers], axis=0)
