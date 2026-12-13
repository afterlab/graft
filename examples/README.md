# Example workflows

Reference workflows for the built-in nodes. Model names are placeholders: pick your own files in the loader
nodes, or set them with `graft run --set` ([docs/workflows.md](../docs/workflows.md#the-examples) describes each
file and the options).

| file | shows |
|---|---|
| `sdxl-basic` | the smallest SDXL text-to-image graph |
| `sdxl-hires-fix` | SDXL with a latent upscale and a second pass |
| `sdxl-vpred-basic` | smallest complete v-prediction SDXL graph, recipe interface |
| `sdxl-vpred-ztsnr` | v-prediction with zero-terminal SNR |
| `sdxl-vpred-full` | LoRAs, wildcards, hires fix, face detailer, tiled upscale, LUT (contract example) |
| `retry-single-face` | `Retry`: accept an attempt only when the detector finds exactly one face |
| `flux-schnell-fp8-offload` | FLUX schnell, fp8, sequential offload, T5 on the CPU, 4 steps |
| `flux-dev-gguf-q4ks` | FLUX dev with a Q4_K_S GGUF transformer, dynamic shift, distilled guidance |
| `flux-dev-gguf-sdxl-detail` | FLUX base pass, SDXL face detail, model upscale (contract example) |
| `flux-free-vram-sdxl` | FLUX base pass, Free VRAM, SDXL img2img refine (explicit VRAM control between families) |
| `flux-inpaint` | FLUX masked inpaint: grown and feathered mask, noise mask, composite over the original |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in
[docs/contracts/graph-format.md](../docs/contracts/graph-format.md). Checks that need no model files:

```sh
graft validate examples/sdxl-basic.graft
cargo xtask check-graph examples/sdxl-basic.graft
```

`plugins/` holds the example plugins of [docs/plugins.md](../docs/plugins.md).
