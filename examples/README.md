# Example workflows

Reference workflows for the built-in nodes. The loaders ask for a kind of model, not a file: opening, validating or
running an example fills each one with an installed file of that kind (pick another in the node, or set it with
`graft run --set`; [docs/workflows.md](../docs/workflows.md#the-examples) describes each file and the options).
`flux-inpaint` reads its small input pictures from `input/`.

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
| `flux-krea-dev` | FLUX.1 Krea dev at 1024x1024, 28 steps, guidance 4.5 |
| `flux-kontext-edit` | FLUX.1 Kontext dev edits `input/source.png` from an instruction (reference tokens, guidance 2.5) |
| `flux-speed-lora` | FLUX.1 dev with a published speed LoRA at 8 steps |
| `zimage-turbo` | Z-Image Turbo at 1024x1024, 9 steps, CFG 0, Qwen3-4B text encoder and the FLUX.1 autoencoder |
| `zimage-turbo-lora` | Z-Image Turbo with a Z-Image LoRA at strength 0.8, 9 steps |
| `sdxl-lora-stack` | two LoRAs as chained Load LoRA nodes, as one LoRA stack and as `<lora:name:w>` prompt tags (Prompt LoRAs): the same picture |
| `image-scale-letterbox` | Scale image `fit_inside` with `divisible_by` 16 and an edge-pixel letterbox to the exact size |
| `image-scale-megapixels` | Scale image to one megapixel, sides rounded down to a multiple of 64, read back with Image info |
| `sdxl-pick` | four SDXL candidates stop at `Pick`; pick by number and run again, the upstream comes from the cache |
| `folder-batch` | Load images from a folder, then SDXL image to image over every picture with `Map` |
| `qwen-image-vae-round-trip` | Encode and decode a picture with the Wan 2.1 / Qwen-Image VAE; the run log times both |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text to image at 1024x1024, 8 saved sigmas, decoded with alpha and saved as a transparent PNG |
| `qwen-image-21-turbo-lora` | the Qwen-Image 2.1 base model with a Turbo (step-distillation) LoRA on the Turbo schedule |
| `krea-2-turbo` | Krea 2 Turbo text to image at 1024x1024, 8 steps on its fixed shift, no guidance |
| `krea-2-raw-turbo-lora` | the Krea 2 Raw model with the Turbo (step-distillation) LoRA, sampled as Turbo |
| `qwen-image-21-vae-alpha` | VAE encode / decode with alpha through the RGBA Qwen-Image 2.1 VAE, alpha shown over a grey copy |
| `wan22-vae-round-trip` | Encode a picture with the Wan 2.2 VAE and decode it whole and in tiles; the run log gives each plan and time |
| `wan21-video-vae-tiling` | Encode 49 frames with the Wan 2.1 VAE, decode with the default plan and one latent frame per chunk in tiles (needs graft.media) |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in
[docs/contracts/graph-format.md](../docs/contracts/graph-format.md). Checks that run no model:

```sh
graft validate examples/sdxl-basic.graft
cargo xtask check-graph examples/sdxl-basic.graft
```

`plugins/` holds the example plugins of [docs/plugins.md](../docs/plugins.md).
