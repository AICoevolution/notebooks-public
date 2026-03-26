"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  A40 FIX — Replace Cell 1 in NB_s64_clustering_llama33_70b.ipynb           ║
║                                                                            ║
║  Copy everything below the "# ── Cell 1" line into Cell 1 of the notebook ║
║  (replacing the entire existing Cell 1 contents).                          ║
║                                                                            ║
║  WHY: The unsloth repo ships its own quantization_config in config.json,   ║
║  so any BitsAndBytesConfig passed to from_pretrained is silently ignored.  ║
║  This patch loads the config first, enables CPU offload directly in it,    ║
║  and sets max_memory to leave GPU headroom for activations.                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ── Cell 1: Load Model ────────────────────────────────────────────────────────
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from huggingface_hub import login

login(token=os.environ.get('HF_TOKEN'))  # set HF_TOKEN in RunPod env vars

# ── VRAM check ────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    gpu_name  = torch.cuda.get_device_name(0)
    total_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    free_gb   = (torch.cuda.get_device_properties(0).total_memory
                 - torch.cuda.memory_allocated(0)) / 1e9
    print(f'GPU: {gpu_name}  |  Total: {total_gb:.1f}GB  |  Free: {free_gb:.1f}GB')
    print(f'Model needs ~35GB (4-bit). {"✓ Should fit" if free_gb > 34 else "⚠ May spill to CPU"}')

# ── Patch quantization_config to allow CPU offload ────────────────────────────
# The unsloth repo ships its own quantization_config inside config.json, so any
# BitsAndBytesConfig we pass to from_pretrained is SILENTLY IGNORED (transformers
# prints a warning and uses the model's built-in config instead).
# Fix: load the config first, patch llm_int8_enable_fp32_cpu_offload directly,
# then pass the patched config. This lets layers safely spill to CPU on A40.
config = AutoConfig.from_pretrained(MODEL_ID)
if hasattr(config, 'quantization_config'):
    config.quantization_config['llm_int8_enable_fp32_cpu_offload'] = True
    print('Patched quantization_config: llm_int8_enable_fp32_cpu_offload=True')
else:
    print('WARNING: No quantization_config found in model config')

print(f'\nLoading {MODEL_ID}...')
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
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
