"""Single-file component loading: open once, split by prefix, convert names with diffusers' converters,
build modules from vendored configs on the meta device and assign the file's tensors.

Modules: `state_dict` (headers, one read, prefix split), `meta` (meta init + assign with a strict
report), `keymap` (LDM -> diffusers names traced from diffusers' own converter), `vae` (layout
inference, both kinds of decoder-only files, decode), `sdxl` (SDXL single-file checkpoints).

Importing this package switches the Hugging Face hub libraries to offline mode unless the caller
set the variables explicitly: loading never fetches configs, tokenizers or kernels from a hub.
"""

import os as _os

for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    _os.environ.setdefault(_var, "1")
