# Example workflows

Reference workflows for the built-in nodes. The loaders ask for a kind of model, not a file: opening, validating or
running an example fills each one with an installed file of that kind (pick another in the node, or set it with
`graft run --set`; [docs/workflows.md](../docs/workflows.md#the-examples) describes each file and the options).
`flux-inpaint` reads its small input pictures from `input/`.

| file | shows |
|---|---|
| `sdxl-basic` | the smallest SDXL text-to-image graph |
| `sdxl-detail-pass` | SDXL group image, SAM 3 finds the people, Detail Pass redraws each at denoise 0.4, then a 2x upscale colour matched back (needs a SAM 3 file) |
| `sdxl-detail-daemon` | SDXL with a Detail Daemon (amount 0.3) on the model and its schedule curve saved; set the amount to 0 for the plain render |
| `sdxl-prompt-schedule` | SDXL with a scheduled prompt (`[cabin:castle:0.4]`) and a Variation seed at strength 0.15 |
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
| `anima` | Anima base text to image at 1024x1024: Qwen3 0.6B prompt and negative, 30 er_sde steps, CFG 4.5 |
| `anima-turbo` | An Anima turbo model or a turbo-style merge: 12 Euler steps at CFG 1 |
| `krea-2-turbo` | Krea 2 Turbo at 1024x1024, 8 steps, no guidance |
| `krea-2-raw-turbo-lora` | Krea 2 Raw with the Turbo LoRA, sampled as Turbo (8 steps, no guidance) |
| `krea-2-edit` | Krea 2 Turbo with a Krea 2 edit LoRA edits `input/source.png` from an instruction (grounded prompt, reference fitted to the output) |
| `flux2-klein-4b` | FLUX.2 klein 4B: Qwen3-4B text encoder, 1024x1024, 4 steps at CFG 1 |
| `flux2-klein-edit` | FLUX.2 klein two-reference edit: two pictures as references 1 and 2 (`input/source.png` and a crop of it) |
| `flux2-klein-9b-gguf` | FLUX.2 klein 9B from a Q4_K_M GGUF with the Qwen3-8B text encoder, 4 steps |
| `flux2-dev` | FLUX.2 dev from a Q3 GGUF with the Mistral-Small-3 text encoder (4-bit), guidance 4, 20 steps |
| `flux2-vae-roundtrip` | A picture through the FLUX.2 VAE and its small-decoder variant (encode, decode, save both) |
| `flux3-klein` | FLUX 3 Image Klein (distilled, Q4_K_M GGUF): Qwen3-VL-4B text encoder, FLUX.2 VAE, 1024x1024, 16 steps at CFG 1 |
| `flux3-klein-base` | FLUX 3 Image Klein base (Q4_K_M GGUF): 50 steps at CFG 3.5 with an empty negative prompt |
| `flux3-klein-edit` | FLUX 3 two-reference edit (`input/source.png` and a crop of it) with a layout box that adds an element |
| `flux3-upsampler` | The FLUX 3 prompt upsampler expands a request and an edit instruction (from the first picture, kept whole and cropped back), both rendered |
| `sdxl-lora-stack` | two LoRAs as chained Load LoRA nodes, as one LoRA stack and as `<lora:name:w>` prompt tags (Prompt LoRAs): the same picture |
| `image-scale-letterbox` | Scale image `fit_inside` with `divisible_by` 16 and an edge-pixel letterbox to the exact size |
| `image-scale-megapixels` | Scale image to one megapixel, sides rounded down to a multiple of 64, read back with Image info |
| `folder-batch` | Load images from a folder, then SDXL image to image over every picture with `Map` |
| `sam3-segment` | SAM 3: every instance of a text prompt, and an exemplar box with a negative point, previewed as mask overlays |
| `sam3-track-video` | SAM 3: find an object on one frame of `input/pan.mp4` and follow it both ways |
| `qwen-image` | Qwen-Image 2512 (Q4_K_M GGUF) at 1024x1024, 30 steps, true CFG 4, the transformer at a 12 GB VRAM budget |
| `qwen-image-lightning` | Qwen-Image with the Lightning 8-step LoRA: 8 steps, CFG 1, fixed shift mu = ln 3 (set the LoRA file) |
| `qwen-image-edit` | Qwen-Image-Edit 2511 (Q4_K_M GGUF) edits a picture by instruction at about 1 MP in its aspect, 20 steps, true CFG 4 |
| `qwen-image-edit-two-images` | Qwen-Image-Edit 2511 combines two pictures (Picture 1, Picture 2) by instruction |
| `qwen-image-layered` | Qwen-Image-Layered splits a picture into 4 RGBA layers at the 640 bucket, 30 steps; one transparent PNG per layer |
| `qwen-image-vae-round-trip` | Encode and decode a picture with the Qwen-Image VAE (Wan 2.1 architecture, its own weights); the run log times both |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text to image at 1024x1024, 8 saved sigmas, decoded with alpha and saved as a transparent PNG |
| `qwen-image-21-edit` | Qwen-Image 2.1 Turbo edit with three condition images: two generated transparent product pictures and the example picture, 8 saved sigmas |
| `qwen-image-21-turbo-lora` | the Qwen-Image 2.1 base model with a Turbo (step-distillation) LoRA on the Turbo schedule |
| `qwen-image-21-vae-alpha` | VAE encode / decode with alpha through the RGBA Qwen-Image 2.1 VAE, alpha shown over a grey copy |
| `image-captions` | Describe (Qwen3-VL), Caption (Florence-2) and Tag image (WD tagger) of one picture, saved as a `.txt` beside the saved picture and as numbered text files |
| `prompt-enhancer-qwen-image-21` | the Qwen-Image 2.1 prompt enhancer rewrites a short prompt (greedy), saved with Save text |
| `birefnet-remove-background` | BiRefNet: a hard mask and a soft matte with cleaned edge colours, previewed over the picture |
| `zimage-turbo-fun-controlnet` | Z-Image Turbo following the canny edges of `input/source.png` through the Fun ControlNet Union 2.1 lite patch (Apply control patch, strength 0.75) |
| `qwen-image-fun-controlnet` | Qwen-Image 2512 (Q4_K_M GGUF) following a canny map through the 2512 Fun ControlNet Union patch on both prompts, true CFG 4 |
| `qwen-image-21-fun-controlnet` | Qwen-Image 2.1 Turbo following a Depth Anything 3 depth map through the Qwen-Image 2.1 Fun ControlNet Union patch |
| `anima-lllite` | Anima following a Depth Anything 3 depth map through an Anima ControlNet-LLLite depth patch, CFG 4.5 |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in
[docs/contracts/graph-format.md](../docs/contracts/graph-format.md). Checks that run no model:

```sh
graft validate examples/sdxl-basic.graft
cargo xtask check-graph examples/sdxl-basic.graft
```

`plugins/` holds the example plugins of [docs/plugins.md](../docs/plugins.md).
