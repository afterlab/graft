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
| `flux2-klein-4b` | FLUX.2 klein 4B: Qwen3-4B text encoder, 1024x1024, 4 steps at CFG 1 |
| `flux2-klein-edit` | FLUX.2 klein two-reference edit: two pictures as references 1 and 2 (`input/source.png` and a crop of it) |
| `flux2-klein-9b-gguf` | FLUX.2 klein 9B from a Q4_K_M GGUF with the Qwen3-8B text encoder, 4 steps |
| `flux2-dev` | FLUX.2 dev from a Q3 GGUF with the Mistral-Small-3 text encoder (4-bit), guidance 4, 20 steps |
| `flux2-vae-roundtrip` | A picture through the FLUX.2 VAE and its small-decoder variant (encode, decode, save both) |
| `sdxl-lora-stack` | two LoRAs as chained Load LoRA nodes, as one LoRA stack and as `<lora:name:w>` prompt tags (Prompt LoRAs): the same picture |
| `image-scale-letterbox` | Scale image `fit_inside` with `divisible_by` 16 and an edge-pixel letterbox to the exact size |
| `image-scale-megapixels` | Scale image to one megapixel, sides rounded down to a multiple of 64, read back with Image info |
| `sdxl-pick` | four SDXL candidates stop at `Pick`; pick by number and run again, the upstream comes from the cache |
| `folder-batch` | Load images from a folder, then SDXL image to image over every picture with `Map` |
| `sam3-segment` | SAM 3: every instance of a text prompt, and an exemplar box with a negative point, previewed as mask overlays |
| `sam3-track-video` | SAM 3: find an object on one frame of `input/pan.mp4` and follow it both ways |
| `qwen-image` | Qwen-Image 2512 (Q4_K_M GGUF) at 1024x1024, 30 steps, true CFG 4, the transformer at a 12 GB VRAM budget |
| `qwen-image-lightning` | Qwen-Image with the Lightning 8-step LoRA: 8 steps, CFG 1, fixed shift mu = ln 3 (set the LoRA file) |
| `qwen-image-vae-round-trip` | Encode and decode a picture with the Wan 2.1 / Qwen-Image VAE; the run log times both |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text to image at 1024x1024, 8 saved sigmas, decoded with alpha and saved as a transparent PNG |
| `qwen-image-21-turbo-lora` | the Qwen-Image 2.1 base model with a Turbo (step-distillation) LoRA on the Turbo schedule |
| `h3-image` | MiniMax H3-Image (step-distilled) at 2048x2048: Qwen3-VL-32B text encoder, its own 6-step grid with one output head per step, no guidance |
| `h3-t2va` | MiniMax H3 text to video with sound: 448x256, 90 frames at 24 fps with stereo 32 kHz audio, 8 steps at CFG 1 (video shift 12, sound shift 3), one MP4 |
| `h3-fl2va` | MiniMax H3 first/last frame to video with sound: two crops of `input/source.png` as keyframes (Frame guide at 0 and -1), a 4-step FL2V turbo LoRA, 448x256, 90 frames, 4 steps |
| `h3-ref2va` | MiniMax H3 reference to video with sound (Ref2VA file): `input/source.png` as Picture 1 and 3 s of `input/speech.wav` as Audio 1, 640x384, 124 frames, 8 steps |
| `h3-ref2va-turbo` | The same with the 4-step Ref2V turbo LoRA at 4 steps |
| `h3-continue` | Continue the `h3-text-to-video` clip (`input/h3-t2va.mp4`) by FL2VA from its last frame, joined after it |
| `h3-image-edit` | MiniMax H3-Image edit: `input/source.png` as Picture 1 (a vision block in the prompt and a reference latent at its own size), 6 steps |
| `qwen-image-21-vae-alpha` | VAE encode / decode with alpha through the RGBA Qwen-Image 2.1 VAE, alpha shown over a grey copy |
| `wan22-vae-round-trip` | Encode a picture with the Wan 2.2 VAE and decode it whole and in tiles; the run log gives each plan and time |
| `wan21-video-vae-tiling` | Encode 49 frames with the Wan 2.1 VAE, decode with the default plan and one latent frame per chunk in tiles (needs graft.media) |
| `wan21-t2v-1.3b` | Wan 2.1 T2V 1.3B text to video: 33 frames at 832x480, 20 UniPC steps, CFG 6 (shift 8), saved as mp4 (needs graft.media) |
| `wan22-ti2v-5b-image-to-video` | Wan 2.2 TI2V 5B: `input/source.png` as the first frame of a 41-frame 1280x704 clip, 20 steps, CFG 5 (needs graft.media) |
| `wan21-i2v-14b-streamed` | Wan 2.1 I2V 14B with a 10 GB VRAM budget (the rest streams): `input/source.png` as the first frame of 33 frames at 832x480, 20 steps, CFG 5 (needs graft.media) |
| `wan21-flf2v-14b` | Wan 2.1 FLF2V 14B: from `input/source.png` to its centre crop in 33 frames at 832x480, 20 steps, CFG 5 (needs graft.media) |
| `wan22-i2v-a14b-4-step` | Wan 2.2 I2V A14B with a 4-step LoRA per expert: 33 frames at 832x480, 4 Euler steps at CFG 1, 2 per expert (needs graft.media) |
| `wan22-fun-control-5b` | Wan 2.2 Fun Control 5B: a depth video made from `input/source.png` (Depth Anything 3 + parallax) drives a 33-frame 832x480 clip, the still as reference (needs graft.control, graft.utils, graft.media) |
| `wan21-scail2-animate` | SCAIL-2: the person of `input/character.png` moves as a DWPose pose video of `input/driving.mp4` shows, 33 frames at 832x480 (needs graft.control, graft.detect, graft.media) |
| `wan21-magref-references` | Wan MAGREF: `input/source.png` as the subject on the reference canvas, 33 frames at 832x480, 20 steps, CFG 5, shift 3 (needs graft.media) |
| `wan-humo-17b` | HuMo 17B: a reference picture and a speech clip (`input/speech.wav`, bring your own) to a 97-frame 832x480 clip at 25 fps with the speech muxed in (needs graft.media) |
| `wan-humo-1.7b` | HuMo 1.7B: the same graph on the 1.3B-sized model with its scales (text 7, audio 7.5, image 4) (needs graft.media) |
| `birefnet-remove-background` | BiRefNet: a hard mask and a soft matte with cleaned edge colours, previewed over the picture |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in
[docs/contracts/graph-format.md](../docs/contracts/graph-format.md). Checks that run no model:

```sh
graft validate examples/sdxl-basic.graft
cargo xtask check-graph examples/sdxl-basic.graft
```

`plugins/` holds the example plugins of [docs/plugins.md](../docs/plugins.md).
