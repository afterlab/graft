# Example graphs

Reference graphs for the node library. Model names are placeholders: pick your own files in the model pickers.

| file | shows |
|---|---|
| `sdxl-vpred-basic` | smallest complete v-prediction SDXL graph, recipe interface |
| `sdxl-vpred-full` | LoRAs, wildcards, hires fix, face detailer, tiled upscale, LUT (contract example) |
| `retry-single-face` | `Retry`: accept an attempt only when the detector finds exactly one face |
| `flux-schnell-fp8-offload` | FLUX schnell, fp8, sequential offload, T5 on the CPU, 4 steps |
| `flux-dev-gguf-q4ks` | FLUX dev with a Q4_K_S GGUF transformer, dynamic shift, distilled guidance |
| `flux-dev-gguf-sdxl-detail` | FLUX base pass, SDXL face detail, model upscale (contract example) |
| `flux-free-vram-sdxl` | FLUX base pass, Free VRAM, SDXL img2img refine (explicit VRAM control between families) |
| `flux-inpaint` | FLUX masked inpaint: grown and feathered mask, noise mask, composite over the original |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in `docs/contracts/graph-format.md`.

Checks (no model files needed):

```
cargo xtask check-graph examples/<file>.graft.json     # parses with the Rust document types
python3 examples/check_ports.py                          # every node, port, constant and link against the generated manifests
```

`check_ports.py` reads `python/plugins/*/graft-plugin.json` (regenerate them first after changing nodes). The Rust `graft.std`
and `graft.flow` nodes have no generated manifest yet, so their ports come from `docs/contracts/std-nodes.md`.
