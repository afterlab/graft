"""Single-file component loading: open once, split by prefix, convert names with diffusers' converters,
build modules from vendored configs on the meta device and assign the file's tensors.

Modules: `state_dict` (headers, one read, prefix split, streaming safetensors writer), `gguf` (GGUF
tensor tables and quantised tensors), `meta` (meta init + assign with a strict report), `quant`
(fp8 / GGUF linears that keep their storage format), `keymap` (LDM -> diffusers names traced from
diffusers' own converter), `vae` (layout inference for SD and FLUX autoencoders, both kinds of
decoder-only files, decode), `sdxl` (SDXL single-file checkpoints).

Importing this package switches the Hugging Face hub libraries to offline mode and the hub-fetched kernels of
diffusers (GGUF) and transformers off unless the caller set the variables explicitly: loading never fetches configs,
tokenizers or kernels from a hub.
"""

import os as _os

for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    _os.environ.setdefault(_var, "1")
# diffusers' optional GGUF CUDA kernels and transformers' hub kernels are fetched from a hub and executed; keep them off by default.
_os.environ.setdefault("DIFFUSERS_GGUF_CUDA_KERNELS", "false")
_os.environ.setdefault("USE_HUB_KERNELS", "NO")
