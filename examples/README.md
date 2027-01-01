# Example workflows

Reference workflows for the built-in nodes. The loaders ask for a kind of model, not a file: opening, validating or
running an example fills each one with an installed file of that kind (pick another in the node, or set it with
`graft run --set`; [docs/workflows.md](../docs/workflows.md#the-examples) describes each file and the options).
The examples read their pictures and clips from `input/`: a drawn fox (`source.png`), a photo-like fox (`fox.jpg`), a
hiking boot on a plain background (`boot.jpg`, generated), a
person in full view (`character.jpg`), a person at a desk (`speaker.jpg`) and a short dance (`driving.mp4`). The people do
not exist: the last four were generated with Graft (Z-Image Turbo, and Wan 2.2 I2V A14B for the dance, both Apache-2.0).
`character-close.jpg` and `driving-close.mp4` are their upper halves, enlarged. `speaker-low-res.jpg` and `speaker-degraded.jpg` are `speaker.jpg`
made small, and made soft and blocky, for the restoration templates.
`fox-walk.mp4`, a fox in the snow, and `dog-bark.mp4`, a small dog barking (5 s, no sound), come from Wan 2.2 TI2V 5B (Apache-2.0), and `depth.mp4` is the depth map of the dance
(Depth Anything 3 Small, Apache-2.0). The speech (`speech.wav`, 6 s, and `speech-two-lines.flac`, 7.5 s) is a generated voice: Kokoro-82M (Apache-2.0); the
drum beat (`drums.flac`, 5 s) is computed from sine waves and noise. `turntable.mp4` (3 s, 72 frames at 512 x 768) is a
turntable of a toy figure made of coloured shapes on a floor of random colours, drawn with Graft's mesh renderer, for the splat training templates.
The folder `library` holds the artwork of the model library with the workflow of each shot; `index.json` there says which model, template,
prompt and seed made each file, and under which licence. Everything in it is AI-generated and nobody in it exists.
`dance-drums.mp4` in graft-media is the dance with that beat, and `song.flac` in graft-stems is the Kokoro voice over computed music.

| file | shows |
|---|---|
| `sdxl-basic` | the smallest SDXL text-to-image graph |
| `sdxl-detail-pass` | SDXL group image, SAM 3 finds the people, Detail Pass redraws each at denoise 0.4, then a 2x upscale colour matched back (needs a SAM 3 file) |
| `sdxl-detail-daemon` | SDXL with a Detail daemon (amount 0.3) on the model and its schedule curve saved; set the amount to 0 for the plain render |
| `sdxl-prompt-schedule` | SDXL with a scheduled prompt (`[cabin:castle:0.4]`) and a Variation seed at strength 0.15 |
| `sdxl-hires-fix` | SDXL with a latent upscale and a second pass |
| `sdxl-vpred-basic` | smallest complete v-prediction SDXL graph, recipe interface |
| `sdxl-vpred-ztsnr` | v-prediction with zero-terminal SNR |
| `sdxl-vpred-full` | LoRAs, wildcards, hires fix, face detailer, tiled upscale, LUT (contract example) |
| `retry-single-face` | `Retry`: accept an attempt only when the detector finds exactly one face |
| `flux-schnell-fp8-offload` | FLUX.1 schnell, fp8, sequential offload, T5 on the CPU, 4 steps |
| `flux-dev-gguf-q4ks` | FLUX.1 dev with a Q4_K_S GGUF transformer, dynamic shift, distilled guidance |
| `flux-dev-gguf-sdxl-detail` | FLUX base pass, SDXL face detail, model upscale (contract example) |
| `flux-free-vram-sdxl` | FLUX base pass, Free VRAM, SDXL img2img refine (explicit VRAM control between families) |
| `flux-inpaint` | FLUX masked inpaint: grown and feathered mask, noise mask, composite over the original |
| `flux-krea-dev` | FLUX.1 Krea dev at 1024x1024, 28 steps, guidance 4.5 |
| `flux-kontext-edit` | FLUX.1 Kontext dev edits `input/source.png` from an instruction (reference tokens, guidance 2.5) |
| `flux-speed-lora` | FLUX.1 dev with a published speed LoRA at 8 steps |
| `anima` | Anima base text to image at 1024x1024: Qwen3 0.6B prompt and negative, 30 er_sde steps, CFG 4.5 |
| `anima-turbo` | An Anima turbo model or a turbo-style merge: 12 Euler steps at CFG 1 |
| `krea-2-turbo` | Krea 2 Turbo at 1024x1024, 8 steps at CFG 1 |
| `krea-2-raw-turbo-lora` | Krea 2 Raw with the Turbo LoRA, sampled as Turbo (8 steps at CFG 1) |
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
| `sdxl-pick` | four SDXL candidates stop at `Pick`; pick by number and run again, the upstream comes from the cache |
| `folder-batch` | Load images from a folder, then SDXL image to image over every picture with `Map` |
| `model-merge` | two SDXL checkpoints merged half and half, and a LoRA baked into the first one; both new files land in `merges` in the outputs folder |
| `sam3-segment` | SAM 3: every instance of a text prompt, and an exemplar box with a negative point, previewed as mask overlays |
| `sam3-track-video` | SAM 3: find an object on one frame of `input/pan.mp4` and follow it both ways |
| `qwen-image` | Qwen-Image 2512 (Q4_K_M GGUF) at 1024x1024, 30 steps, true CFG 4, the transformer at a 12 GB VRAM budget |
| `qwen-image-lightning` | Qwen-Image text to image with the Lightning LoRA, 8 steps: 8 steps, CFG 1, fixed shift mu = ln 3 |
| `qwen-image-edit` | Qwen-Image-Edit 2511 (Q4_K_M GGUF) edits a picture by instruction at about 1 MP in its aspect, 20 steps, true CFG 4 |
| `qwen-image-edit-two-images` | Qwen-Image-Edit 2511 combines two pictures (Picture 1, Picture 2) by instruction |
| `qwen-image-layered` | Qwen-Image-Layered splits a picture into 4 RGBA layers at the 640 bucket, 30 steps; one transparent PNG per layer |
| `qwen-image-vae-round-trip` | Encode and decode a picture with the Qwen-Image VAE (Wan 2.1 architecture, its own weights); the run log times both |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text to image at 1024x1024, 8 saved sigmas, decoded with alpha and saved as a transparent PNG |
| `qwen-image-21-edit` | Qwen-Image 2.1 Turbo edit with three condition images: two generated transparent product pictures and the example picture, 8 saved sigmas |
| `qwen-image-21-turbo-lora` | the Qwen-Image 2.1 base model with a Turbo (step-distillation) LoRA on the Turbo schedule |
| `h3-image` | MiniMax H3-Image (step-distilled) at 2048x2048: Qwen3-VL-32B text encoder, its own 6-step grid with one output head per step, no guidance |
| `h3-t2va` | MiniMax H3 text to video with sound, small and short: 448x256, 90 frames at 24 fps with stereo 32 kHz audio, 20 steps at CFG 1 (video shift 12, sound shift 3), one MP4 |
| `h3-fl2va` | MiniMax H3 first and last frame to video with sound, 4 steps: two crops of `input/source.png` as keyframes (Frame guide at 0 and -1), a 4-step FL2V turbo LoRA, 448x256, 90 frames, 4 steps |
| `h3-ref2va` | MiniMax H3 reference to video with sound (Ref2VA file): `input/source.png` as Picture 1 and 3 s of `input/speech.wav` as Audio 1, 640x384, 124 frames, 20 steps |
| `h3-ref2va-turbo` | The same with the 4-step Ref2V turbo LoRA at 4 steps |
| `h3-continue` | Continue a clip (`input/fox-walk.mp4`, or the output of `h3-t2va`) by FL2VA from its last frame, joined after it |
| `h3-image-edit` | MiniMax H3-Image edit a picture: `input/source.png` as Picture 1 (a vision block in the prompt and a reference latent at its own size), 6 steps |
| `qwen-image-21-vae-alpha` | VAE encode / decode with alpha through the RGBA Qwen-Image 2.1 VAE, alpha shown over a grey copy |
| `wan22-vae-round-trip` | Encode a picture with the Wan 2.2 VAE and decode it whole and in tiles; the run log gives each plan and time |
| `wan21-video-vae-tiling` | Encode 49 frames with the Wan 2.1 VAE, decode with the default plan and one latent frame per chunk in tiles (needs graft.media) |
| `wan21-t2v-1.3b` | Wan 2.1 text to video, fixed seed: 33 frames at 832x480, 20 UniPC steps, CFG 6 (shift 8), saved as mp4 (needs graft.media) |
| `wan22-s2v-14b` | Wan 2.2 S2V 14B: `input/speaker.jpg` speaks `input/speech.wav`, 48 frames at 832x480, 20 UniPC steps, CFG 4.5 (needs graft.media) |
| `wan21-infinitetalk-14b` | InfiniteTalk on Wan 2.1 I2V 14B: `input/speaker.jpg` speaks `input/speech.wav`, two 81-frame clips at 832x480 and 25 fps (the second continues from the first's last 9 frames), 20 Euler steps, text guidance 5 and audio guidance 4 (needs graft.media) |
| `wan22-animate-14b` | Wan 2.2 Animate 14B: `input/character-close.jpg` performs the motion of `input/driving-close.mp4` (a short dance), pose and face from ONNX YOLOv10m + ViTPose-H, one 77-frame segment at 832x480, 20 steps, CFG 1 (needs graft.media) |
| `wan22-ti2v-5b-image-to-video` | Wan 2.2 TI2V 5B: `input/fox.jpg` as the first frame of a 41-frame 1280x704 clip, 20 steps, CFG 5 (needs graft.media) |
| `wan21-i2v-14b-streamed` | Wan 2.1 I2V 14B with a 10 GB VRAM budget (the rest streams): `input/fox.jpg` as the first frame of 33 frames at 832x480, 20 steps, CFG 5 (needs graft.media) |
| `wan21-flf2v-14b` | Wan 2.1 first and last frame to video, 832x480: from `input/source.png` to its centre crop in 33 frames at 832x480, 20 steps, CFG 5 (needs graft.media) |
| `wan22-i2v-a14b-4-step` | Wan 2.2 I2V A14B with a 4-step LoRA per expert: 33 frames at 832x480, 4 Euler steps at CFG 1, 2 per expert (needs graft.media) |
| `wan22-fun-control-5b` | Wan 2.2 Fun Control 5B: a depth video made from `input/fox.jpg` (Depth Anything 3 + parallax) drives a 33-frame 832x480 clip, the still as reference (needs graft.control, graft.utils, graft.media) |
| `wan21-scail2-animate` | SCAIL-2: the person of `input/character.jpg` moves as the dancer of `input/driving.mp4` does, 33 frames at 704x704 (needs graft.detect, graft.media) |
| `wan21-scail2-long` | SCAIL-2 long clip: 61 frames of `input/driving.mp4` in two 33-frame segments, the second continuing from the first's last 5 frames, trimmed and joined (needs graft.detect, graft.media) |
| `wan21-vace-1.3b` | Wan 2.1 VACE 1.3B: `input/fox.jpg` as the reference picture and its depth video (Depth Anything 3 + parallax) as control, 33 frames at 832x480, 20 UniPC steps, CFG 5 (needs graft.control, graft.utils, graft.media) |
| `wan22-fun-vace-a14b` | Wan 2.2 VACE Fun A14B (two experts): the person of `input/character.jpg` moves as a DWPose pose video of `input/driving.mp4` shows, 33 frames at 832x480, 20 Euler steps, CFG 5 (needs graft.control, graft.media) |
| `wan21-magref-references` | Wan MAGREF: `input/speaker.jpg` as the subject on the reference canvas, in a close shot, 33 frames at 832x480, 20 steps, CFG 5, shift 3 (needs graft.media) |
| `wan-humo-17b` | HuMo 17B: a reference picture and a speech clip (`input/speech.wav`) to a 97-frame 832x480 clip at 25 fps with the speech muxed in (needs graft.media) |
| `wan-humo-1.7b` | HuMo 1.7B: the same graph on the 1.3B-sized model with its scales (text 7, audio 7.5, image 4) (needs graft.media) |
| `image-captions` | Describe (Qwen3-VL), Caption (Florence-2) and Tag image (WD tagger) of one picture, saved as a `.txt` beside the saved picture and as numbered text files |
| `prompt-enhancer-qwen-image-21` | the Qwen-Image 2.1 prompt enhancer rewrites a short prompt (greedy), saved with Save text |
| `birefnet-remove-background` | BiRefNet: a hard mask and a soft matte with cleaned edge colours, previewed over the picture |
| `zimage-turbo-fun-controlnet` | Z-Image Turbo following the canny edges of `input/source.png` through the Fun ControlNet Union 2.1 lite patch (Apply control patch, strength 0.75) |
| `qwen-image-fun-controlnet` | Qwen-Image 2512 (Q4_K_M GGUF) following a canny map through the 2512 Fun ControlNet Union patch on both prompts, true CFG 4 |
| `qwen-image-21-fun-controlnet` | Qwen-Image 2.1 Turbo following a Depth Anything 3 depth map through the Qwen-Image 2.1 Fun ControlNet Union patch |
| `flux2-dev-fun-controlnet` | FLUX.2 dev (Q3 GGUF, memory mode auto) following a Depth Anything 3 depth map through the FLUX.2 dev Fun ControlNet Union patch, 1024x1024, 20 steps, guidance 4 |
| `h3-fun-controlnet` | MiniMax H3 following a depth video (the depth map of `input/source.png` in a parallax dolly-in) through the H3 Fun ControlNet Union 2.0 patch: 640x384, 124 frames with sound, 20 steps (needs graft.control, graft.utils, graft.media) |
| `anima-lllite` | Anima following a Depth Anything 3 depth map through an Anima ControlNet-LLLite depth patch, CFG 4.5 |
| `flux-dev-attention-backends` | FLUX.1 dev with a chosen attention backend: FLUX.1 dev fp8, 1024x1024, 20 Euler steps, with Model attention between the loader and the sampler |
| `flux-dev-compile-blocks` | FLUX.1 dev with compiled blocks: FLUX.1 dev fp8, 1024x1024, 20 Euler steps, with Compile model (blocks) between the loader and the sampler: one compiled function serves every double and single block, so only the first run pays the compile time |
| `flux-dev-step-cache` | FLUX.1 dev with a step cache: FLUX.1 dev fp8, 1024x1024, 28 Euler steps, fixed seed, with Step cache (First Block Cache, threshold 0.12) between the loader and the sampler: on steps where the first double block changes little the remaining blocks are skipped and their cached residual is added |
| `flux-pulid` | FLUX.1 dev PuLID, keep a face: A reference face is rendered first (FLUX.1 dev, fixed seed); Apply PuLID (v0.9 for FLUX, weight 1.0) keeps that face in a new scene, without CFG |
| `flux-redux-variation` | FLUX.1 dev Redux, variations of a picture: FLUX.1 dev with the Redux style model: a picture goes through SigLIP and Redux and its 729 tokens join the (empty) prompt, so FLUX draws a variation of it. 20 Euler steps, distilled guidance 3.5, strength 1.0 (try 0.5 for a looser variation, or attn_bias) |
| `krea-2-raw-apg` | Krea 2 Raw text to image with APG at a high CFG: Krea 2 Raw, 28 steps at a high CFG of 8 with APG (adaptive projected guidance: eta 0, norm cap 5, momentum -0.5) on the model, which keeps colours and contrast from burning; fixed seed 42 |
| `moss` | MOSS-Image text to image, 28 steps: MOSS-Image SFT text to image at 1024x1024: Qwen3.5-9B prompt and negative, 28 Euler steps on the simple schedule (sigma shift 5), CFG 3 with the negative side skipping block 22, the FLUX.2 small-decoder VAE, fixed seed |
| `moss-edit` | MOSS-Image edit a picture, fixed seed: Edit one picture with the MOSS edit LoRA on MOSS-Image SFT: the source scaled to one megapixel and encoded, added as the reference of both the prompt and the negative (reference tokens at t = 0, attending only to themselves), the output the size of the source (its latent at denoise 1), 30 Euler steps at CFG 4 with the negative side skipping block 22 |
| `ideogram-4.6-2-step-lora` | Ideogram 4.6 dev with the 2-step DMD2 LoRA: its own schedule at 2 steps, no guidance, 1024x1024 (licence with a revenue limit) |
| `ideogram-4.6-3-step-lora` | Ideogram 4.6 dev with the 3-step eDMD LoRA: 3 steps, no guidance, 1824x1024 (licence with a revenue limit) |
| `ideogram-4.6-magic-prompt` | the Ideogram 4.6 magic prompt (its LoRA on the Qwen3-VL-8B) writes the JSON caption of a short prompt, drawn at 2048x2048 in 12 steps and saved beside the picture (licence with a revenue limit) |
| `ideogram-4.6-outpaint-lora` | Ideogram 4.6 dev with the outpaint LoRA at 0.5: `input/fox.jpg` on a gray 1600x736 canvas as the reference, the gray filled with more of the scene, snapback puts the picture's pixels back (licence with a revenue limit) |
| `ideogram-4.6-upscale-lora` | Ideogram 4.6 dev with the restore LoRA: `input/speaker-low-res.jpg` at one megapixel as the reference, redrawn sharp at 2656x1488 (licence with a revenue limit) |
| `regional-flux-schnell` | FLUX.1 schnell regional prompts, two characters: FLUX.1 schnell fp8 (4 euler steps, one pass) with regional conditioning: a scene prompt and one prompt per half, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the scene prompt fills what the masks leave. 1024x1024, fixed seed |
| `regional-sdxl` | SDXL regional prompts, two characters: sdxl-basic with regional conditioning: a background prompt for the scene and one prompt per half of the picture, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the background fills what the masks leave. 1024x1024, 30 dpmpp_2m karras steps, CFG 6, fixed seed |
| `regional-zimage-area` | Z-Image Turbo regional prompts, one area: Z-Image Turbo (9 euler steps, CFG 1) with an area entry: the scene prompt covers the picture and a second prompt is limited to the right 40% (Conditioning set area (percent)); the model runs that prompt on the cropped latent and pastes it back with a soft edge. 1024x1024, fixed seed |
| `sd15-basic` | SD 1.5 text to image, then image to image: One checkpoint, positive and negative prompts, 512x512, euler_ancestral 20 steps CFG 7, fixed seed, decode, save |
| `sdxl-instantid` | SDXL InstantID, keep a face: A reference face is rendered first (SDXL, fixed seed); Apply InstantID then keeps that face in a new scene (IP-Adapter identity tokens at 0.8 and the IdentityNet on the face keypoints at 0.8) |
| `sdxl-lora` | SDXL text to image with a LoRA, fixed seed: sdxl-basic with one LoRA on the model and the text encoders |
| `sdxl-named-wires` | SDXL text to image with named wires: sdxl-basic with the checkpoint's model, clip and vae carried by Set and Get (named wires) instead of long links: it compiles to the same plan as the wired graph |
| `sdxl-pulid` | SDXL PuLID, keep a face: A reference face is rendered first (SDXL, fixed seed); Apply PuLID (v1.1, fidelity, weight 0.8) keeps that face in a new scene |
| `sdxl-step-cache` | SDXL with a step cache: sdxl-basic, 30 dpmpp_2m karras steps at CFG 6 and a fixed seed, with Step cache (TeaCache, threshold 0.1) on the model: while the accumulated change of the UNet input stays under the threshold the call is skipped and the last output residual is reused |
| `sensenova-u1.6-4-step-lora` | SenseNova U1.6 with the release's 4-step LoRA (ComfyUI names) at strength 1: 4 steps at CFG 1, the model card's quick-start prompt at 4 megapixels, 4:3 |
| `sensenova-u1.6-8-step-lora` | SenseNova U1.6 with the 8-step LoRA (Comfy-Org) at strength 1: 8 steps at CFG 1, the model card's quick-start prompt at 4 megapixels, 4:3 |
| `sensenova-u1.6-self-correct` | SenseNova U1.6 self-correction: a concert poster titled MIDNIGHT JAZZ, the model's critique of it (shown on the node) and the revised poster, both saved; 50 steps, CFG 4, 9:16 |
| `zimage-turbo` | Z-Image Turbo text to image, fixed seed: Z-Image Turbo text to image at 1024x1024: 9 Euler steps on the simple schedule with the release sigma shift 3, CFG 1 (one pass per step), fixed seed; Qwen3-4B text encoder and the FLUX.1 autoencoder |
| `zimage-turbo-dype-2048` | Z-Image Turbo text to image at 2048x2048 with DyPE: Z-Image Turbo text to image at 2048x2048 (four times its native area), twice from the same seed: once plain and once through DyPE (YaRN, base 1024, kappa = t^2), so the two pictures show what the position extrapolation changes: one composition instead of repeated or stretched subjects. 9 Euler steps, simple schedule, CFG 1; Qwen3-4B text encoder and the FLUX.1 autoencoder |
| `zimage-turbo-lora` | Z-Image Turbo text to image with a LoRA: Z-Image Turbo at 1024x1024 with a Z-Image LoRA (PEFT split q/k/v names land in the fused attention) at strength 0.8, 9 steps, CFG 1, fixed seed |
| `zimage-turbo-nag` | Z-Image Turbo text to image with a negative prompt (NAG): The Z-Image Turbo example with a negative prompt through NAG (normalized attention guidance), which works at the turbo's one-pass CFG: scale 5, tau 2.5, alpha 0.25 |
| `h3-image-vae-roundtrip` | Encode a picture with the MiniMax H3-Image VAE and decode it again at 2048x2048 (spatial tiling on, as upstream), next to the scaled input: a check of the VAE alone, no diffusion model. |
| `ltx-2.5-audio-to-video` | Video made for a given sound: the audio clip is encoded by the LTX audio VAE and joined with the video part of an empty LTX-2.5 latent; Audio-video part sampling (part audio, denoise 0) keeps the audio as it is while the video is generated to follow it. 768x512, 121 frames at 24 fps (5.04 s of audio), 8 distilled steps at CFG 1; the saved MP4 carries the original sound. The sound is input/drums.flac, a drum beat; pick your own on Load audio. |
| `ltx-2.5-dfr` | DFR text to video with sound: stage 1 at 384x256 generates the clip (49 frames at 24 fps) with one extra keyframe at every segment border; the spatial upscaler doubles the canvas and its keyframes and stage 2 refines it at 768x512; one temporal round doubles the frames (97 at 48 fps) in tiles cut on the keyframe seams, the stage-1 sound frozen; the canvas is doubled again with the keyframes rebuilt as pictures, and the spatial epilogue refines 1536x1024 in 2 x 2 x 2 tiles with the keyframes pinned. LTX DFR trim cuts the padded canvas before decoding. |
| `ltx-2.5-i2v-two-stage` | Image to video with sound: the picture is the first frame (strength 1, re-compressed at H.264 CRF 18 as LTX was trained). Stage 1 samples 768x512, 49 frames, 8 distilled steps; the spatial latent upscaler doubles it to 1536x1024 and stage 2 refines on the last three distilled sigmas (0.909375, 0.725, 0.421875) with the picture placed again at the new size. The picture is input/fox.jpg; pick your own on Load image. |
| `ltx-2.5-ic-lora-control` | Video with sound that follows a control video: an LTX-2.5 IC-LoRA (canny, depth or pose; pick the file on Load LoRA) is applied to the model, and the control video (already a canny, depth or pose video that matches the LoRA) goes in as a Frame guide with role control, shown to the model beside the clip by LTX frame guides (at 1/downscale of the clip's size, which the LoRA's reference_downscale_factor sets when it records one). 768x512, 49 frames at 24 fps, 8 distilled steps at CFG 1. The control video is input/depth.mp4, the depth map of the dance in input/driving.mp4; pick your own on Load video. |
| `ltx-2.5-t2v-distilled` | LTX-2.5 22B distilled (GGUF) with the Gemma 4 12B text encoder: 768x512, 49 frames at 24 fps with matching audio, 8 steps at CFG 1 on the saved distilled schedule, decoded by the LTX video VAE and the audio VAE (48 kHz stereo) into one MP4. The negative prompt is not used at CFG 1. |
| `ltx-2.5-video-to-audio` | Sound made for a given video: the clip (121 frames at 768x512, 24 fps) is encoded by the LTX video VAE and joined with the audio part of an empty LTX-2.5 latent; Audio-video part sampling (part video, denoise 0) keeps the video as it is while the audio is generated to follow it. 8 distilled steps at CFG 1; the saved MP4 is the original frames with the new sound. The video is input/driving.mp4; pick your own on Load video. |
| `sana-video-2.5-4-step` | SANA-Video 2.5 few-step model on its saved 4-step sigmas without guidance: 1344x768, 5 s at 24 fps with stereo 32 kHz sound and speech, decoded by the LTX-2.5 video VAE and the MiniMax H3 audio VAE into one MP4 |
| `sana-video-2.5-base` | SANA-Video 2.5 base model as released: 30 stochastic steps (eta 0.6), shifts 12 / 3, video guidance 3 then 6 with rescale 0.7, sound guidance 7, one unconditional pass on the empty prompt per step while it applies |
| `sana-video-2.5-dialogue` | SANA-Video 2.5, two shots and two speakers in 10 s: the release card's restaurant kitchen prompt, few-step model, 8 steps at 1344x768 |
| `parallax-from-depth` | Turns one still into a short camera move: Depth Anything 3 makes the depth map and Parallax (video) renders a slow dolly in with real parallax; the background that the move uncovers is continued from what is around it. The picture is input/source.png; pick your own on the Load image node. Needs a Depth Anything 3 model.safetensors. |
| `reframe-follow-person` | Finds the person in every frame of a clip (a segmentation detector run once per frame through Map), turns the per-frame masks into a batch and crops the clip to 9:16 with a smoothed window that follows them; also saves the clip cropped to 1:1 for comparison. The clip is input/driving.mp4; pick your own on the Load video node. Needs a detector model with a person class. |

`sdxl-vpred-full` and `flux-dev-gguf-sdxl-detail` are the files described in
[docs/contracts/graph-format.md](../docs/contracts/graph-format.md). Checks that run no model:

```sh
graft validate examples/sdxl-basic.graft
cargo xtask check-graph examples/sdxl-basic.graft
```

`plugins/` holds the example plugins of [docs/plugins.md](../docs/plugins.md).
