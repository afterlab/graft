"""Single-file component loading: open once, split by prefix, convert names with diffusers' converters,
build modules from vendored configs on the meta device and assign the file's tensors.

Modules: `state_dict` (headers, one read, prefix split), `meta` (meta init + assign with a strict
report), `keymap` (LDM -> diffusers names traced from diffusers' own converter), `vae` (layout
inference, both kinds of decoder-only files, decode), `sdxl` (SDXL single-file checkpoints).
"""
