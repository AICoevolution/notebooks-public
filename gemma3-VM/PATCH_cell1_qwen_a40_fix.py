"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  A40 FIX — Replace Cell 1 in NB_s64_clustering_qwen25_72b.ipynb            ║
║                                                                            ║
║  Copy everything below the "# ── Cell 1" line into Cell 1 of the notebook ║
║  (replacing the entire existing Cell 1 contents).                          ║
║                                                                            ║
║  CHANGES vs original:                                                      ║
║  1. HF cache → /workspace/.cache/huggingface (same as Llama notebook)      ║
║  2. numpy fix cell (Cell -2) added — see NUMPY_FIX block below             ║
║  3. BitsAndBytesConfig gets llm_int8_enable_fp32_cpu_offload=True          ║
║  4. max_memory={0: '44GiB', 'cpu': '40GiB'} for A40 headroom              ║
║  5. Device map summary printed after loading                               ║
║                                                                            ║
║  NOTE: Qwen/Qwen2.5-72B-Instruct is NOT a pre-quantized repo like unsloth,║
║  so we DO need to pass our own BitsAndBytesConfig — but still need the     ║
║  CPU offload flag + max_memory for A40.                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════════════════
# NUMPY_FIX — Add as Cell -2 (before Cell -1 installs) if running on RunPod
# ═══════════════════════════════════════════════════════════════════════════════
# %pip install "numpy>=1.26.4" "scipy>=1.14.1" scikit-learn --upgrade --quiet
# print()
# print("=" * 65)
# print("  numpy/scipy upgraded.")
# print()
# print("  ⚠️  RESTART THE KERNEL NOW before continuing.")
# print("  Kernel → Restart  (or Kernel → Restart & Run All)")
# print()
# print("  numpy cannot be reloaded in an already-running process.")
# print("=" * 65)


# ═══════════════════════════════════════════════════════════════════════════════
# Cell -1: Install all dependencies (add torch/torchvision together)
# ═══════════════════════════════════════════════════════════════════════════════
# %pip install torch torchvision --upgrade --quiet
# %pip install transformers bitsandbytes accelerate \
#              "numpy>=1.26.4" "scipy>=1.14.1" scikit-learn \
#              matplotlib tqdm --quiet


# ═══════════════════════════════════════════════════════════════════════════════
# Cell 0 additions — add HF cache redirect at top of Cell 0, before imports
# ═══════════════════════════════════════════════════════════════════════════════
# import os
# os.environ['HF_HOME'] = '/workspace/.cache/huggingface'
# os.environ['TRANSFORMERS_CACHE'] = '/workspace/.cache/huggingface'
# os.makedirs('/workspace/.cache/huggingface', exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Cell 1: Load Model — FULL REPLACEMENT (copy this entire block)
# ═══════════════════════════════════════════════════════════════════════════════

# ── Cell 1: Load Model ────────────────────────────────────────────────────────
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from huggingface_hub import login

login(token=os.environ.get('HF_TOKEN'))  # set HF_TOKEN in RunPod env vars

# ── VRAM check ────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    gpu_name  = torch.cuda.get_device_name(0)
    total_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    free_gb   = (torch.cuda.get_device_properties(0).total_memory
                 - torch.cuda.memory_allocated(0)) / 1e9
    print(f'GPU: {gpu_name}  |  Total: {total_gb:.1f}GB  |  Free: {free_gb:.1f}GB')
    print(f'Model needs ~36GB (4-bit). {"✓ Should fit" if free_gb > 35 else "⚠ May spill to CPU"}')

# ── BitsAndBytesConfig with CPU offload ───────────────────────────────────────
# Unlike unsloth repos, Qwen2.5-72B-Instruct does NOT ship with a pre-baked
# quantization_config, so our BitsAndBytesConfig IS used.
# llm_int8_enable_fp32_cpu_offload=True prevents the ValueError if any modules
# spill to CPU on the A40 (48GB).
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_enable_fp32_cpu_offload=True,
)

print(f'\nLoading {MODEL_ID}...')
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map='auto',
    max_memory={0: '44GiB', 'cpu': '40GiB'},  # leave ~4GB GPU headroom for activations
)
model.eval()

# Find layer list
layer_list = None
for attr_path in [('model', 'layers'), ('language_model', 'layers'),
                  ('transformer', 'h'), ('layers',)]:
    obj = model
    for attr in attr_path:
        if hasattr(obj, attr):
            obj = getattr(obj, attr)
        else:
            obj = None; break
    if obj is not None and hasattr(obj, '__getitem__'):
        layer_list = obj; break
assert layer_list is not None, 'Cannot find model layer list'

actual_n_layers = len(layer_list)
actual_d_model  = model.config.hidden_size
print(f'Model ready in {time.time()-t0:.1f}s')
print(f'Layers: {actual_n_layers}, hidden_size: {actual_d_model}')

# Show device map summary
if hasattr(model, 'hf_device_map'):
    devices_used = set(str(v) for v in model.hf_device_map.values())
    n_cpu = sum(1 for v in model.hf_device_map.values() if str(v) == 'cpu')
    n_gpu = sum(1 for v in model.hf_device_map.values() if str(v) != 'cpu')
    print(f'Device map: {n_gpu} modules on GPU, {n_cpu} on CPU')
    if n_cpu > 0:
        cpu_modules = [k for k, v in model.hf_device_map.items() if str(v) == 'cpu']
        print(f'  CPU modules: {cpu_modules[:10]}{"..." if len(cpu_modules) > 10 else ""}')

print(f'Device: {next(p for p in model.parameters() if p.device.type == "cuda").device}')

if actual_n_layers != N_LAYERS:
    print(f'WARNING: Expected {N_LAYERS} layers, got {actual_n_layers}. Adjusting.')
    TEST_LAYERS = [L for L in TEST_LAYERS if L < actual_n_layers]
    N_LAYERS = actual_n_layers
if actual_d_model != D_MODEL:
    print(f'WARNING: Expected d_model={D_MODEL}, got {actual_d_model}')
    D_MODEL = actual_d_model

print('Cell 1 complete.')
