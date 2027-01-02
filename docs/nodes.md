# Nodes

Graft ships 560 nodes in 17 built-in packs: `graft.control` (25), `graft.core` (192), `graft.detect` (7), `graft.flow` (4), `graft.flux2` (15), `graft.hunyuan_video` (8), `graft.ltx` (18), `graft.media` (73), `graft.mesh3d` (49), `graft.mmaudio` (1), `graft.music` (36), `graft.restore` (25), `graft.sand3d` (3), `graft.std` (46), `graft.stems` (3), `graft.tts` (9), `graft.utils` (46). `graft.std` and `graft.flow` are written in Rust and run inside the engine; the others are Python plugins that run in a worker.

This page is generated from the node catalog (`graft nodes list --json`), with titles as the app shows them, and follows the categories of the Add Node menu. For the ports, types and defaults of a node, run `graft nodes describe <type>`, for example:

```sh
graft nodes describe graft.core@1.0/LoadCheckpoint
```

The full reference, with implementation notes, is [contracts/node-catalog.md](contracts/node-catalog.md) for the Python packs and [contracts/std-nodes.md](contracts/std-nodes.md) for the Rust ones.

- [Loaders](#loaders)
- [Sampling](#sampling)
- [Conditioning](#conditioning)
- [Latent](#latent)
- [Image](#image)
- [Mask](#mask)
- [Detail and Restore](#detail-and-restore)
- [Control](#control)
- [Video](#video)
- [Audio](#audio)
- [Music](#music)
- [Text and Prompts](#text-and-prompts)
- [Preview and Compare](#preview-and-compare)
- [Sweep](#sweep)
- [Publish and Web](#publish-and-web)
- [Utilities](#utilities)
- [Models](#models)
- [3D](#3d)
- [Restoration](#restoration)
- [Utils](#utils)

## Loaders

### Checkpoint

| Node | Type | What it does |
|---|---|---|
| Load checkpoint (SD 1.x, SDXL) | `graft.core@1.0/LoadCheckpoint` | Load an SDXL or SD 1.x single-file checkpoint as UNet, text encoder(s) and VAE; the family comes from the file. The prediction type (eps, v, or v with zero-terminal SNR) is detected from the file's markers (SD 1.x: or its sidecar YAML) unless set. |

### CLIP Vision

| Node | Type | What it does |
|---|---|---|
| Load CLIP vision | `graft.control@1.1/LoadClipVision` | Read an image encoder: SigLIP so400m-patch14-384 (FLUX.1 Redux), or a CLIP / SigLIP2 vision tower in the Hugging Face layout. |

### Diffusion Model

| Node | Type | What it does |
|---|---|---|
| Load Anima model | `graft.core@1.0/LoadAnimaModel` | Load an Anima diffusion model (base, aesthetic, turbo or a Civitai merge; bf16 or fp8 safetensors): the Cosmos-Predict2 2B DiT with its LLM adapter. Pair it with Load text encoder (family anima, Qwen3 0.6B) and the Qwen-Image VAE through Qwen-Image VAE for Anima. Turbo files sample at CFG 1 with 8-12 steps. |
| Load FLUX 3 model | `graft.flux2@1.0/LoadFlux3Model` | Load a FLUX 3 Image Klein transformer from a single file (bf16 safetensors or GGUF, kept in the file's format). The distilled file (a flow map) samples in 16 Euler steps at CFG 1; the base file in 50 steps at CFG 3.5 with a negative prompt. Use the simple scheduler: on a full schedule it is exactly the release's. |
| Load FLUX.2 model | `graft.flux2@1.0/LoadFlux2Model` | Load a FLUX.2 transformer (klein 4B / 9B, distilled or base, or dev) from a single file: bf16 / fp8 safetensors or GGUF, kept in the file's format. The size is read from the file. Distilled klein samples in 4 steps at CFG 1, the base files in about 50 steps at CFG 4 with a negative prompt; dev takes the Mistral text encoder (Load FLUX.2 text encoder), a guidance value (FLUX.2 guidance) and about 50 steps. |
| Load HunyuanVideo 1.5 model | `graft.hunyuan_video@1.0/LoadHunyuanVideo15Model` | Load a HunyuanVideo 1.5 transformer (480p or 720p, text or image to video, cfg- or step-distilled, or the 720p / 1080p super-resolution one) from a single file: bf16 / fp16 / scaled fp8 safetensors, kept in the file's format. The variant (and so the flow shift, step count and CFG the release uses) is read from the file; set it when the file does not say. 480p: shift 5, CFG 6, 50 steps; 720p T2V shift 9, I2V shift 7; cfg-distilled files CFG 1; the step-distilled 480p I2V file 8 to 12 steps at CFG 1; super-resolution shift 2, CFG 1, 6 steps (720p) or 8 (1080p). |
| Load LTX-2.5 model | `graft.ltx@1.0/LoadLTXModel` | Load an LTX-2.5 audio-video transformer (22B, distilled or dev) from a single file: GGUF, fp8 or bf16 safetensors, kept in the file's format. The text connectors in the file run with it. The distilled file samples 8 steps at CFG 1 on its saved schedule; dev about 30 steps at CFG 3 with LTX guidance and a negative prompt. variant auto reads 'distilled' in the file name. |
| Load MOSS-Image model | `graft.core@1.0/LoadMossModel` | Load a MOSS-Image diffusion model (Base, SFT or a fine-tune such as Kromoss; bf16, fp8 or int8 / ConvRot safetensors), kept in its storage format. Pair it with Load text encoder (family moss, Qwen3.5-9B) and Load VAE (family moss, the FLUX.2 VAE). Defaults: Euler, 50 steps, CFG 3, sigma shift 5, the negative side skipping block 22; a DMD speed LoRA samples in 8 steps at CFG 1. |
| Load Z-Image model | `graft.core@2.0/LoadZImageModel` | Load a Z-Image Turbo or Base diffusion model from a single file (bf16, fp8, int8 / ConvRot, nvfp4 safetensors or GGUF), kept in its storage format. variant auto reads the file name (base -> Base, else Turbo): Turbo samples in about 9 steps with CFG 1 (one pass), Base in 28-50 steps with CFG 4-6. Use LoadTextEncoder (family zimage, Qwen3-4B) and LoadVAE (family zimage, the FLUX.1 autoencoder) with it. |
| Load FLUX.1 model | `graft.core@1.1/LoadFluxModel` | Load a FLUX.1 dev, schnell, Krea dev or Kontext dev transformer from a single file (bf16 / fp8 safetensors or GGUF). weight_dtype re-stores plain weights, quantize nf4 stores the block linears as 4-bit NF4, memory_mode overrides the worker's mode for this model. |
| Load Krea 2 model | `graft.core@2.0/LoadKrea2Model` | Load a Krea 2 transformer (Turbo or Raw) from a single file: bf16, scaled fp8, int8 / ConvRot int8 and the other quantised formats stay as stored. variant picks the schedule (Raw: the resolution-aware shift, 52 steps with CFG 4.5 in the templates; Turbo: a fixed shift, 8 steps at CFG 1, one pass each); auto reads it from the file name. Use with Load text encoder (a Qwen3-VL-4B file) and Load VAE (the Qwen-Image VAE, family krea2). |
| Load MiniMax H3 model | `graft.core@1.1/LoadMiniMaxH3Model` | Load a MiniMax H3 transformer (video with sound) from a single file: the T2VA / FL2VA checkpoint, or the Ref2VA one (its own file, named ref2va) for Text encode with references. bf16, int8 / fp8 and the other quantised formats stay as stored, GGUF stays GGUF. It is guidance-distilled: one pass per step, CFG 1, no negative prompt; the video samples on a sigma shift of 12 and the sound on 3 in the same run (scheduler simple, euler; 20 steps, 8 for a draft, 4 or 8 with a turbo LoRA; lcm gives the re-noising update some few-step LoRAs were trained with). Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B file), Load VAE (the H3 video VAE and the H3 audio VAE) and Empty MiniMax H3 latent. 768p x 15 s is about 108k rows in one attention sequence: minutes per step on one card; try 448x256 or 640x384 and 5 s first. |
| Load MiniMax H3-Image model | `graft.core@1.1/LoadMiniMaxH3ImageModel` | Load a MiniMax H3-Image transformer from a single file: bf16, w4a8 / int8 / fp8 and the other quantised formats stay as stored, GGUF stays GGUF. The model is step-distilled: it samples its own 6-step grid (one output head per step) without guidance, so steps 6 and no negative prompt. Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B file) and Load VAE (the H3-Image VAE). |
| Load Qwen-Image 2.1 model | `graft.core@1.1/LoadQwenImage21Model` | Load a Qwen-Image 2.1 transformer (base or Turbo) from a single file: bf16, fp8, int8 / ConvRot int8 and the other quantised formats stay as stored, GGUF stays GGUF. variant picks the schedule (base: 40 steps with the release's shift; Turbo: its 8 saved sigmas); auto reads it from the file name. Use with Load text encoder (a Qwen3-VL-8B file) and Load VAE (the Qwen-Image 2.1 VAE). |
| Load Qwen-Image model | `graft.core@1.1/LoadQwenImageModel` | Load a Qwen-Image transformer (20B) from a single file: Qwen-Image, 2512, Qwen-Image-Edit 2509 / 2511 or Qwen-Image-Layered. bf16, fp8 and mixed fp8 stay as stored, GGUF stays GGUF. Samples with true CFG (4 by default) and the release's shift. Use with Load text encoder (a Qwen2.5-VL-7B file) and Load VAE (the Qwen-Image VAE, or the Layered RGBA VAE for Layered). A Q4 GGUF with CFG does not fit 24 GB whole: set a VRAM budget to keep part of it on the card and stream the rest. |
| Load SCAIL-2 model | `graft.core@1.1/LoadScail2Model` | Load SCAIL-2 (character animation and replacement on Wan 2.1 14B) from a single file: fp16, scaled fp8, int8 / ConvRot int8, nvfp4 / mxfp8 mixes and GGUF stay as stored. Its DPO and relight LoRAs load with Load LoRA. Condition it with SCAIL-2 animate. |
| Load Wan Animate model | `graft.core@1.1/LoadWanAnimateModel` | Load the Wan 2.2 Animate 14B DiT from a single file (bf16, fp16, scaled fp8, int8 and the other quantised formats and GGUF stay as stored). Its defaults: shift 5, 20 steps, CFG 1 (above 1 only for expression control), 30 fps. The relight LoRA (replacement lighting) loads with Load LoRA. |
| Load Wan Animate-2 model | `graft.core@1.1/LoadWanAnimate2Model` | Load the Wan 2.2 Animate-2 14B DiT from a single file (blocks.N.block.* names). Animate-2 copies the motion of a driving clip in context (no pose or face videos). Its defaults: shift 5, 40 steps, CFG 3, 81-frame segments at 24 fps. Its reference keys and values are large (about 27 GB in bf16 for 81 frames at 832x480): kv_cache_device cpu keeps them in RAM. |
| Load Wan Fun model | `graft.core@1.1/LoadWanFunModel` | Load a Wan 2.2 Fun network from a single file: Fun Control (a control video such as depth, pose, canny or lines, plus an optional reference picture) or Fun Control-Camera (a camera trajectory), for 5B (Wan 2.2 VAE) or A14B (Wan 2.1 VAE, a high-noise and a low-noise expert: wire the high-noise one to the Sampler's model and the low-noise one to model_2). Quantised files and GGUF stay as stored. Condition it with Wan Fun control. |
| Load Wan HuMo model | `graft.core@1.1/LoadWanHuMoModel` | Load a HuMo video DiT (text + reference pictures + audio to human video) from a single file: HuMo 17B (the Wan 2.1 14B layout with the conditioning channels) or HuMo 1.7B (the 1.3B layout), each with its audio projection and per-block audio cross-attention; bf16, fp16, fp8, scaled fp8, the other quantised formats and GGUF stay as stored. Wire it to the Sampler with the conditioning of Wan HuMo to video. |
| Load Wan InfiniteTalk model | `graft.core@1.1/LoadWanInfiniteTalkModel` | Load InfiniteTalk or MultiTalk (audio-driven talking video) on Wan 2.1 I2V 14B: the Wan 2.1 I2V 14B DiT (480p or 720p; bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored) and the InfiniteTalk or MultiTalk file from model_patches (single or multi; fp32, fp16 or fp8 as stored), or one Wan file with the audio branch merged in. Defaults: shift 7 (11 suits 720p), 40 steps, text guidance 5 (the Sampler's CFG) and audio guidance 4, 25 fps, 81-frame clips. A model larger than the card streams block by block; a VRAM budget keeps that much on the card. |
| Load Wan model | `graft.core@1.2/LoadWanModel` | Load a Wan 2.1 or Wan 2.2 video DiT from a single file (bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored): T2V 1.3B / 14B, I2V 14B, FLF2V 14B, the Wan 2.2 A14B high- and low-noise experts (T2V and I2V) and TI2V 5B. The variant and its schedule (sigma shift, steps, guidance) come from the file's shapes; expert tells Wan 2.1 14B from a Wan 2.2 A14B expert when the file name does not. Wire the high-noise expert to the Sampler's model and the low-noise one to model_2. A 14B model larger than the card streams block by block; a VRAM budget keeps that much of it on the card and streams the rest. |
| Load Wan S2V model | `graft.core@1.1/LoadWanS2VModel` | Load the Wan 2.2 S2V 14B speech-to-video DiT from a single file (bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored). Its defaults: shift 3, 40 steps, CFG 4.5, 16 fps. |
| Load Wan VACE model | `graft.core@1.1/LoadWanVaceModel` | Load a Wan VACE file: Wan 2.1 VACE 1.3B or 14B, or a Wan 2.2 VACE Fun A14B expert (wire the high-noise one to the Sampler's model and the low-noise one to model_2). The Wan network and its VACE branch come from the same file. Quantised files and GGUF stay as stored. Condition it with Wan VACE (reference pictures, a control video). |
| Load Ideogram 4.6 model | `graft.core@1.0/LoadIdeogram46Model` | Load the Ideogram 4.6 dev transformer from its single file: the int8 ConvRot file stays int8, the bf16 file bf16 (or fp8 by weight_dtype). variant sets the Sampler: dev 12 steps, 2step / 3step for the step LoRAs (the same schedule at 2 or 3 steps). Use with Load text encoder (a Qwen3-VL-8B file, family ideogram46) and Load VAE (the FLUX.2 VAE, family ideogram46). Ideogram 4.6 dev is under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue; above it you need a licence from Ideogram. |
| Load SANA-Video 2.5 model | `graft.ltx@1.0/LoadSanaVideo25Model` | Load the SANA-Video 2.5 transformer (14.3B video and 2.6B audio towers) from its single file, as stored: NVIDIA's bf16 base and few-step files, and the ComfyUI repacks (int8, fp8 and the other quantised layouts Graft reads). The few-step model is told by its tensors and samples 8 or 4 steps without guidance; the base model 30 steps with its two-part guidance (Sampler cfg 6 for the video, audio 7). The node says which in its variant output. The few-step files (NVIDIA's and the ComfyUI repacks) are labelled with the MiniMax H3 Community License, which NVIDIA's docs name for the few-step model (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue); the base file with Apache-2.0: docs/families/sana-video-2.5.md says why. |
| Load SenseNova U1.6 | `graft.core@1.0/LoadSenseNovaU16` | Load SenseNova U1.6 8B-MoT, one model for text and pictures (no VAE, no separate text encoder), as stored: the ComfyUI single files (int8 ConvRot, bf16), the release's Hugging Face folder (bf16 shards with its config and tokenizer) or its GGUF files, which stay GGUF. The tokenizer comes from the folder, or for a single file from the 'SenseNova U1.6 tokenizer' download beside it. Apache-2.0. |
| Load Loxi-Edit model | `graft.core@1.0/LoadLoxiEditModel` | Read the Loxi-Edit folder as released: high_noise_model/ and low_noise_model/ (one weights file each: bf16 as released, or fp16, fp8, int8 or GGUF copies) and replace.npz (its fixed text context). Each expert is a Wan 2.1 1.3B text-to-video network; the two together run the four steps of every chunk. Use it with Loxi-Edit replace character. |

### LLM

| Node | Type | What it does |
|---|---|---|
| Load FLUX 3 prompt upsampler | `graft.flux2@1.1/LoadFlux3Upsampler` | Load the FLUX 3 prompt upsampler (a Qwen3.5-9B fine-tune: the GGUF or safetensors file) for the FLUX 3 prompt upsampler node; mmproj is its GGUF vision file, needed to upsample edits from reference pictures. The release's system_prompts.json must be beside the model or the mmproj file. |
| Load LLM (Qwen) | `graft.core@1.1/LoadLLM` | Load a decoder LLM (Qwen3, Qwen3.5, and the language models of Qwen3-VL and Qwen2.5-VL; bf16, fp16 or fp8 safetensors) for text generation. All layers and lm_head are loaded (a file without lm_head uses the input embeddings, as the small releases tie them); sampling defaults and end tokens come from a generation_config.json beside the file. Text encoder files of the same models load here too. |

### LoRA

| Node | Type | What it does |
|---|---|---|
| Load LoRA | `graft.core@1.1/LoadLoRA` | Patch a model (and its text encoders) with a LoRA: kohya (also dynamic rank), LyCORIS LoCon (with Tucker), LoHa, LoKr, OFT, BOFT, GLoRA, full diff, bias-only distillation files and DoRA, on every family with LoRA support (kohya, musubi-tuner, XLabs, diffusers / ai-toolkit, PEFT and DiffSynth layouts). Separate model and text encoder strengths; chain several to stack them. Base weights stay loaded: fp16 / bf16 weights are merged (the originals kept by reference), streamed models are patched block by block as they arrive, fp8 / GGUF / NF4 / int8 weights get a side path or, with bake, are requantised with the LoRA in. Every key must map: anything that does not fails with a report. |
| LoRA stack | `graft.core@1.0/LoraStack` | Several LoRAs on one node: add, remove and reorder rows, each with an on switch and its own model and text encoder strengths. Applied in row order exactly like a chain of Load LoRA nodes (every family and LoRA format Load LoRA takes); a row that is off, or has both strengths at 0, changes nothing. Trigger words lists the trigger words of the LoRAs applied (from their sidecar files and file metadata). In a hand-written graph, list the files in loras (in row order) and give rows as a JSON list of {lora, on, model_strength, clip_strength} objects. |
| LoRA strength schedule | `graft.core@1.0/LoraStrengthSchedule` | Change LoRA strengths during sampling. Keyframes are when: multiplier pairs; when is a step number, or a fraction of the steps when written with a point (0.5); a keyframe applies after that step, and before the first one the multiplier is 1. "0: 1, 0.5: 0" uses the LoRAs for the first half only, "0: 0, 0.3: 1" leaves them out of the first 30%. lora names one LoRA file (empty: every LoRA on the model). Each change of multiplier re-applies the LoRAs once, so a few keyframes cost little. |
| Prompt LoRAs | `graft.core@1.0/PromptLoras` | Applies the <lora:name:weight> tags of a prompt (also <lora:name:model_weight:clip_weight>) and outputs the prompt without them, for the text encoder. A tag names a file of LoRA files by its file name without the extension; Graft adds the files of the tags you type to that list. Each LoRA is applied like a Load LoRA node, in tag order. |

### Patches

| Node | Type | What it does |
|---|---|---|
| Apply model patch | `graft.core@1.0/ApplyModelPatch` | Attach a model patch file (from the model_patches folder: control-union patches, VACE, LLLite and other patch networks a plugin supports) to the model's patch points. The patch runs inside the network during sampling and is detached afterwards; chain several to stack them. The file's kind is detected unless given. |

### Style Model

| Node | Type | What it does |
|---|---|---|
| Load style model (FLUX.1 Redux) | `graft.control@1.1/LoadStyleModel` | Read a FLUX.1 Redux style model (flux1-redux-dev). It turns the tokens of a picture into extra text tokens for FLUX.1 dev, schnell, Krea dev and Kontext dev; see Apply style model. |

### Text Encoders

| Node | Type | What it does |
|---|---|---|
| Load FLUX 3 text encoder | `graft.flux2@1.1/LoadFlux3TextEncoder` | Load the Qwen3-VL-4B text encoder of FLUX 3 (bf16, fp8 or int8 safetensors, or GGUF). Only the 32 layers the conditioning reads are built; the vision tower and lm_head are never loaded. |
| Load FLUX.1 text encoders | `graft.core@1.0/LoadFluxTextEncoders` | Load CLIP-L and T5-XXL (fp16, fp8 or GGUF, kept in the file's format) as the FLUX text encoders. t5_dtype re-stores plain weights; device auto runs the encoders on the CPU when they do not fit the card's free memory. |
| Load FLUX.2 klein text encoder | `graft.flux2@1.1/LoadFlux2KleinTextEncoder` | Load the Qwen3 text encoder of FLUX.2 klein: Qwen3-4B for klein 4B, Qwen3-8B for klein 9B (bf16, fp8 or fp8 mixed safetensors, or GGUF). Only the 27 layers the conditioning reads are built; lm_head is never loaded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer. |
| Load FLUX.2 text encoder | `graft.flux2@1.1/LoadFlux2TextEncoder` | Load the Mistral-Small-3 24B text encoder of FLUX.2 dev (bf16, fp8 or nvfp4 comfy_quant safetensors, or GGUF). Only the 30 blocks the conditioning reads are built; the vision tower and lm_head are never loaded. The 4-bit file is about 12 GB and runs resident in its own phase before the transformer loads. klein uses Load FLUX.2 klein text encoder. |
| Load HunyuanVideo 1.5 glyph encoder | `graft.hunyuan_video@1.0/LoadHunyuanVideo15GlyphEncoder` | Load the byT5-small glyph encoder of HunyuanVideo 1.5 (Glyph-SDXL-v2). It encodes the text a prompt quotes ("..." or curly quotes) so the video can show it written; prompts without quotes do not use it. |
| Load HunyuanVideo 1.5 text encoder | `graft.hunyuan_video@1.1/LoadHunyuanVideo15TextEncoder` | Load the Qwen2.5-VL-7B text encoder of HunyuanVideo 1.5 (bf16, fp16 or fp8 safetensors; the same file as Qwen-Image's). Only the 26 layers the conditioning reads are built; the vision tower and lm_head are never loaded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer. |
| Load LTX-2.5 text encoder | `graft.ltx@1.1/LoadLTXTextEncoder` | Load the Gemma 4 12B text encoder of LTX-2.5 (the single file with LTX's text projection; bf16, fp8 or int8 layouts). All 48 blocks are built (the conditioning reads every hidden state); the vision and audio towers are never loaded. device stream runs it block by block from the memory-mapped file (no RAM copy of the 26 GB file), gpu casts it to the storage asked. |
| Load text encoder (Qwen3, Qwen-VL) | `graft.core@1.2/LoadTextEncoder` | Load a decoder-LLM text encoder (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5; bf16, fp16 or fp8 safetensors, or GGUF) for a model family. Only the layers the family's conditioning reads are built; lm_head is never loaded, a VL file's vision tower only when pictures are encoded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer. |
| Load Wan text encoder | `graft.core@1.1/LoadWanTextEncoder` | Load the umT5-XXL text encoder of Wan 2.1 / 2.2 (bf16, fp16, scaled fp8 or GGUF; the file's embedded tokenizer or the bundled one). family auto follows the model it is wired with: wan21 for Wan 2.1 and Wan 2.2 A14B, wan22 for Wan 2.2 TI2V 5B. |
| Set CLIP last layer | `graft.core@1.0/ClipSetLastLayer` | Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, -2 the penultimate (the SDXL default; SD 1.5 defaults to -1, clip skip 2 is -2). Changes the descriptor only; the weights stay shared. |
| Load SANA-Video 2.5 text encoder | `graft.ltx@1.0/LoadSanaVideo25TextEncoder` | Load SANA's Qwen3-VL-4B-Instruct as released: its Hugging Face folder (two safetensors shards, tokenizer and config). The language model only; six of its layers condition the video. A single-file Qwen3-VL-4B goes through Load text encoder with family sana_video25. weight_dtype fp8 halves its memory; residency unload_after_use frees it before the transformer loads. |

### Upscale Model

| Node | Type | What it does |
|---|---|---|
| Load upscale model | `graft.core@1.0/LoadUpscaleModel` | Read an image upscaling model (ESRGAN family, SwinIR, and the other architectures spandrel supports). Safetensors files load, and pickle files (.pth, .pt) that hold only weights. |

### VAE

| Node | Type | What it does |
|---|---|---|
| Qwen-Image VAE for Anima | `graft.core@1.0/AnimaVAE` | Use the Qwen-Image VAE (the Wan 2.1 VAE file, from Load VAE) with Anima: the same weights, typed for Anima latents so VAE encode / decode connect to Anima's sampler. |
| FLUX.2 VAE for FLUX 3 | `graft.flux2@1.0/Flux3VAE` | Use the FLUX.2 VAE (flux2-vae, from Load VAE) with FLUX 3: the same weights and latent space, typed for FLUX 3 latents so VAE encode / decode connect to FLUX 3's sampler and references. |
| Load VAE | `graft.core@1.1/LoadVAE` | Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the FLUX autoencoder (16 channels). A file without a usable encoder decodes but cannot encode. SD 1.x and SDXL autoencoders look alike: auto reads the file's registry architecture (SDXL for a 4-channel file); choose sd15 for an SD 1.x VAE so its latent scale (0.18215) is used. |

### 3D models

| Node | Type | What it does |
|---|---|---|
| Load DINOv3 encoder | `graft.mesh3d@1.1/LoadDINOv3` | Read a DINOv3 ViT image encoder folder (Hugging Face layout: config.json and one safetensors file), the image conditioner of TRELLIS.2 (ViT-L/16). |
| Load Hunyuan3D 2.1 | `graft.mesh3d@1.0/LoadHunyuan3D` | Read a Hunyuan3D 2.1 shape model file: the flow-matching DiT, the ShapeVAE and the DINOv2 image encoder are all in it (single-file safetensors, or the release's .ckpt read weights-only). auto computes in fp16 on a GPU and fp32 on a CPU-only machine. The weights carry the Tencent Hunyuan community licence. |
| Load Hunyuan3D 2.1 paint | `graft.mesh3d@1.0/LoadHunyuan3DPaint` | Read the Hunyuan3D 2.1 paint folder (hunyuan3d-paintpbr-v2-1: the multi-view PBR UNet with its reference UNet, and the VAE; its text and image encoder folders are not used) and the DINOv2 ViT-g/14 folder the paint model reads the image prompt with. auto computes in fp16 on a GPU and fp32 on a CPU-only machine. The paint weights carry the Tencent Hunyuan community licence. |
| Load Pixal3D encoder | `graft.mesh3d@1.1/LoadPixal3DEncoder` | Read the Pixal3D image encoder: DINOv3 ViT-L/16 with the NAF feature upsampler in one safetensors file (dino_v3_L_naf). A DINOv3 file without NAF only serves the sparse-structure stage. |
| Load Pixal3D model | `graft.mesh3d@1.0/LoadPixal3DModel` | Read one Pixal3D stage: the sparse-structure flow, the shape flow (512 or 1024) or the texture flow (1024). A repackaged file holds all four stages; choose one. Multi-view checkpoints load the same way. `auto` computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine. |
| Load TRELLIS.2 model | `graft.mesh3d@1.0/LoadTrellis2Model` | Read one TRELLIS.2 checkpoint: the sparse-structure flow or its decoder, a shape or texture flow (512 or 1024), or the shape or texture decoder (SC-VAE). The stage and network size come from the file. `auto` keeps the release's compute precision (bf16 flows, fp16 decoders) on a GPU and uses fp32 on a CPU-only machine. |
| Load Direct3D-V3 | `graft.mesh3d@1.0/LoadDirect3DV3` | Read the Direct3D-V3 stages (one file each for 512, 1024 and 1536 cells per side; 1.1 or 1.0, bf16, fp16 or the release's fp32, told apart by their shapes) and its image encoder, DINOv3 ViT-H+/16. The cascade runs the stages up to the resolution asked for, so only the 512 stage is required. auto computes in bf16 (1.0: fp16) on a GPU and fp32 on a CPU-only machine. Code and weights MIT; DINOv3 under Meta's DINOv3 licence. |
| Load Apple Sharp | `graft.mesh3d@1.0/LoadSharp` | Read Apple Sharp from the release's checkpoint (sharp_2572gikvuh.pt, 2.8 GB). The file is a PyTorch pickle and is opened only with the weights-only reader: tensors alone, no code runs; anything else, or another model's file, is refused with the reason. Sharp computes in fp32, as the release does. The weights are under Apple's Machine Learning Research Model licence: research only, not for commercial use. |
| Load Apple FLiTo | `graft.mesh3d@1.0/LoadFLiTo` | Read Apple FLiTo from its diffusers folder (flito_1step_diffusers, 5.5 GB of safetensors: the DINOv2 encoder, the image adapter, the transformer and LiTo's decoders); every part is checked against its config. Apple's own release is Lightning checkpoints (.ckpt pickles) and is refused with the reason. auto computes in bf16 on a GPU, as the published examples were made, and in fp32 on the CPU. The weights are under Apple's Machine Learning Research Model licence: research only, not for commercial use. |

### Restoration models

| Node | Type | What it does |
|---|---|---|
| Load RelayVSR decoder | `graft.restore@1.0/LoadRelayVSRDecoder` | Read the RelayVSR decoder (the small streaming network, x4 or x2 as its file says). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine. |
| Load RelayVSR model | `graft.restore@1.0/LoadRelayVSRModel` | Read the RelayVSR reference model (Wan 2.2 TI2V-5B adapted for super-resolution, x4 or x2) from a single file that carries its prompt embedding. int8 files keep their storage; auto computes in bf16 on a GPU and fp32 on a CPU-only machine. |
| Load SeedVR2 model | `graft.restore@1.0/LoadSeedVR2Model` | Read a SeedVR2 transformer (3B, 7B or 7B sharp) from a single-file checkpoint that carries the release's text embeddings. fp8, int8 and fp4 files keep their storage; auto computes in bf16 on a GPU and fp32 on a CPU-only machine. |
| Load SeedVR2 VAE | `graft.restore@1.0/LoadSeedVR2VAE` | Read the SeedVR2 causal video VAE (8x spatial, 4x temporal, 16 channels). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine. |
| Load Kandinsky ImageSR | `graft.restore@1.0/LoadKandinskyImageSR` | Read a Kandinsky ImageSR bundle folder (model_index.json and transformer/): 2.0 (4B) or 2.0 Flash (2B), told apart by the transformer's tensors. auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine. |
| Load Kandinsky VSR | `graft.restore@1.0/LoadKandinskyVSR` | Read the Kandinsky 6.0 VSR bundle folder (transformer/, latent_upscaler/, scheduler/) and its video VAE (the KVAE folder; empty: the bundle's own vae/). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine. |
| Load TaoMate RefVSR | `graft.restore@1.0/LoadTaoMateRefVSR` | Read the TaoMate-RefVSR folder (adapter.safetensors, upsampler.safetensors, config.json; both weight files must come from one release) and put its generator adapter on a MiniMax H3 Ref2VA model (Load MiniMax H3 model with the Ref2VA file; the T2VA / FL2VA file is refused). The adapter runs as a side path on quantised and GGUF weights. Weights: MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue) and the release's notice: for academic research and demonstration, no commercial use. |
| Load Overtone model | `graft.restore@1.0/LoadOvertoneModel` | Read an Overtone model: base (30.8M) or small (18.7M), told apart by the file. The release's JSON beside the file (overtone-base.json) is read when it is there and must belong to it. auto computes in float32, as the release does. |
| Load ObsSplat model | `graft.restore@1.0/LoadObsSplatModel` | Read the ObsSplat file (obssplat.safetensors: format obssplat v1, the model's configuration in its metadata). The weights are float32; on a GPU the encoder, heads, fusion and decoder compute in bf16 and the geometry and the splat in strict float32, as the release does. |

## Sampling

### General

| Node | Type | What it does |
|---|---|---|
| Sampler | `graft.core@1.5/Sampler` | Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX and other flow models; two-expert models with a second model). |

### Advanced

| Node | Type | What it does |
|---|---|---|
| Audio-video part sampling | `graft.core@1.0/AVPartSampling` | Sampling settings for one part of a joint audio-video model: its denoise (times the Sampler's; 0 keeps the part as it is while the other part is generated) and, when above 0, its sigma shift. Changes the descriptor only. |
| Compile model | `graft.core@1.0/CompileModel` | Compile the repeated blocks of this model with torch.compile for faster steps: blocks compiles one function per block class and reuses it, off leaves the model alone. The first run pays the compile time (cached on disk afterwards); a block that does not compile, or a machine without Triton, runs eager and says so in the log. Pictures can differ slightly from uncompiled ones at the same seed: each step rounds a little differently, and few-step (turbo) models turn that into visible changes in small and background details. Compiled runs repeat exactly. Wins over the worker setting. Changes the descriptor only; the weights stay shared. |
| Context windows | `graft.core@1.0/ContextWindows` | Sample a clip longer than the model's length in overlapping windows whose predictions are blended every step. Window and overlap are in pixel frames, rounded to the family's frames rule. Looped windows wrap around so the clip loops. Changes the model's descriptor only. |
| Model attention | `graft.core@1.0/ModelAttention` | Choose the attention backend for this model: auto (SageAttention when installed and the call suits it, else PyTorch sdpa), sdpa, sage or flash. A call the backend cannot take (mask, fp32, head size, CPU) runs on sdpa. Wins over the worker setting. Changes the descriptor only; the weights stay shared. |
| Sampler (advanced) | `graft.core@1.5/SamplerAdvanced` | Sampler over a slice of the step schedule: start and end step, optional initial noise, and the latent at the end step with its leftover noise for chaining samplers. |
| Step cache | `graft.core@1.0/StepCache` | Faster sampling by reusing the network's recent work on steps where its input barely changed. fbcache (First Block Cache) runs the first transformer block every step and skips the rest when that block's change is under the threshold; teacache skips the whole network call while the estimated change of the network's output (its input change times the rate measured between computed calls) stays under it and also works for the SD 1.5 and SDXL UNets; auto picks fbcache for transformer models and teacache otherwise. Higher thresholds skip more and change the picture more (fbcache about 0.08 to 0.15, teacache on a UNet about 0.1 to 0.2); 0 never skips and gives the same picture as without this node. The first step, the last step and steps outside start to end percent (progress 0 to 1) always run: the defaults keep the first 20 % (where the composition forms) and the last 10 % (fine detail) uncached; max consecutive skips (0: no limit) forces a full step after that many skips. The log says how many network calls were skipped. |
| Variation seed | `graft.core@1.0/VariationSeed` | Small changes to a picture you like: the sampler's starting noise is blended (spherical interpolation) from its own seed towards the noise of the variation seed. Strength 0 gives exactly the sampler's seed, 1 the variation seed's noise; about 0.05 to 0.3 keeps the composition. Noise added during sampling by ancestral and SDE samplers still comes from the sampler's seed. |
| Seamless tiling | `graft.core@1.0/SeamlessTiling` | Make a model's pictures tile: the left and right edges, the top and bottom edges, or both join without a seam. For Qwen-Image (also Edit and Layered) and MiniMax H3-Image. Use Seamless tiling (VAE) on the VAE too. A picture given as a reference wraps when it has the size of the result. A ControlNet patch beside the model does not wrap. |

### Guidance

| Node | Type | What it does |
|---|---|---|
| APG (adaptive projected guidance) | `graft.core@1.0/AdaptiveProjectedGuidance` | Replace the CFG difference by its part orthogonal to the conditional prediction (plus eta times the parallel part), with momentum and a norm cap: high CFG without the over-saturation. Needs a negative prompt and CFG above 1. |
| CFG-Zero* | `graft.core@1.0/CFGZeroStar` | Scale the unconditional prediction by its least-squares fit to the conditional one before CFG, and give the first steps a zero prediction (flow models). Needs a negative prompt and CFG above 1. |
| FreeU (SD 1.x, SDXL) | `graft.core@1.0/FreeU` | UNet models: scale the up-stage backbone features (b1, b2) and damp the low frequencies of their skip features (s1, s2). SDXL 1.3 / 1.4 / 0.9 / 0.2; SD 1.5 1.5 / 1.6 / 0.9 / 0.2. |
| FreSca (frequency-scaled guidance) | `graft.core@1.0/FreSca` | Scale the CFG difference separately in low and high spatial frequencies. Needs a negative prompt and CFG above 1. |
| LTX guidance | `graft.ltx@1.0/LTXGuidance` | LTX-2 guidance for the dev model (the Sampler's CFG is the video's): spatio-temporal guidance (one more pass with the self-attention of the listed blocks perturbed), modality guidance (one more pass with the audio and video streams cut apart) and the audio's own CFG. The release defaults: CFG 3, STG 1 at block 28, modality 3, audio CFG 7. |
| Mahiro guidance | `graft.core@1.0/MahiroGuidance` | Pull the CFG result toward the scaled conditional prediction by how much the scaled unconditional prediction agrees with it. Needs a negative prompt and CFG above 1. |
| NAG (normalized attention guidance) | `graft.core@1.0/NormalizedAttentionGuidance` | A negative prompt that works at CFG 1 (distilled and turbo models): inside every attention layer the result is pushed away from the negative prompt's, with its size capped. Wire the result as the Sampler's positive. |
| PAG (perturbed-attention guidance) | `graft.core@1.0/PerturbedAttentionGuidance` | One more conditional pass per step with the self-attention of some layers replaced by identity; the result is pushed away from it. Works with or without CFG. |
| Perp-Neg | `graft.core@1.0/PerpNegGuidance` | Use only the part of the negative prompt that does not overlap the positive one (relative to the empty prompt). Wire the result as the Sampler's positive, keep the negative; needs CFG above 1. |
| SAG (self-attention guidance, SD 1.x and SDXL) | `graft.core@1.0/SelfAttentionGuidance` | UNet models: blur the regions the mid-block self-attention looks at, predict again there and push the result away from that blurred prediction. |
| SLG (skip layer guidance) | `graft.core@1.1/SkipLayerGuidance` | Within a window of the schedule, one more conditional pass without some layers; the result is pushed away from it. Layers are skipped whole on networks that take a skip list, else their attention is skipped. |
| TCFG (tangential damping CFG) | `graft.core@1.0/TangentialDampingCFG` | Keep only the unconditional prediction's component along the main direction shared with the conditional one before CFG. Needs a negative prompt and CFG above 1. |

### Resolution

| Node | Type | What it does |
|---|---|---|
| Deep shrink (SD 1.x, SDXL) | `graft.core@1.1/DeepShrink` | Render an SD UNet (SD 1.5, SDXL) above its native size in one pass: for the first part of the run the features after one input block are downscaled, so the deep blocks lay out one subject at the size they know, and are scaled back up on the way out. A factor of 1 leaves the model unchanged. |
| DyPE (beyond-native resolution) | `graft.core@1.0/DyPE` | Render a rotary DiT (FLUX.1, FLUX.2, Krea 2, Qwen-Image, Z-Image) above the size it was trained at: the position embedding is extrapolated (YaRN, NTK or position interpolation) for each axis larger than the base size, strongly at the noisy start and back to native for the last steps (kappa = lambda_s * t^lambda_t), so the layout stays one picture and the detail stays sharp. At or below the base size on both sides the model runs unchanged. |
| HyperTile (SD 1.x, SDXL) | `graft.core@1.1/HyperTile` | Run the self-attention of an SD UNet (SD 1.5, SDXL) on tiles of about tile_size pixels at the top UNet levels: much faster at large sizes, with the local detail kept. SDXL's first level has no attention, so it needs max_depth 1 or more. A tile size as large as the picture leaves the model unchanged. |

### Schedulers and Sigmas

| Node | Type | What it does |
|---|---|---|
| Custom sigmas | `graft.core@1.0/CustomSigmas` | A sigma list from text: numbers separated by commas, spaces or new lines, falling and ending in 0 (for a flow model, t values from 1 down to 0). |
| Detail daemon | `graft.core@1.1/DetailDaemon` | Adds or removes fine detail: for the sampling progress between start_percent and end_percent the network is told a lower sigma than the step really has (positive amount), so it keeps detail instead of smoothing it. The adjustment rises to the amount at the bias point and falls again; offsets set its value outside the window ends, exponent shapes the ramps, smooth eases them, fade scales it down. Works for discrete and flow families. An amount of 0 leaves the model unchanged. The image shows the curve over the run. |
| Model sampling override | `graft.core@1.1/ModelSamplingOverride` | Override how a model is sampled: its prediction (eps, v, v with zero terminal SNR, flow) and, for flow models, the time shift (none, fixed mu, dynamic by image size, or the SD3 / Wan sigma shift). auto keeps the model's own. Changes the descriptor only. |
| Multiply sigmas | `graft.core@1.0/MultiplySigmas` | Scale every sigma by a factor (the final 0 stays 0): above 1 starts from more noise, below 1 from less. |
| Scheduler sigmas | `graft.core@1.2/SchedulerSigmas` | The sigma list a Sampler would build for this model, scheduler, step count and denoise, as a list to edit (split, multiply) and wire into the Sampler's sigmas input. Flow models give t in [0, 1]. Resolution-dependent flow shifts use the width and height given here. |
| Set flow shift | `graft.core@1.2/SetFlowShift` | Override a flow model's time shift: dynamic (mu linear in image tokens from base_shift at 256 to max_shift at 4096), fixed (mu = shift at every size) or sigma_shift (Wan / SD3 style: sigma = s t / (1 + (s - 1) t) with s = shift). Changes the descriptor only. |
| Split sigmas | `graft.core@1.0/SplitSigmas` | Cut a sigma list at a step: `high` holds the first steps up to and including the split value, `low` the rest from that value on (both share it), so two samplers can run the two halves. |

## Conditioning

### General

| Node | Type | What it does |
|---|---|---|
| Conditioning set area | `graft.core@1.0/ConditioningSetArea` | Limit a conditioning to a rectangle in pixels (x, y from the top left), with a soft edge. On SD 1.x, SDXL, FLUX.1 and Z-Image that part of the one picture reads this prompt in attention; on other models the model runs on that part and the result is pasted back. Combine it with an unmasked prompt (Combine conditioning) for the rest of the picture. |
| Conditioning set area (percent) | `graft.core@1.0/ConditioningSetAreaPercent` | Limit a conditioning to a rectangle given as fractions of the picture (0..1; x, y from the top left), so it fits any size, with a soft edge. On SD 1.x, SDXL, FLUX.1 and Z-Image that part of the one picture reads this prompt in attention; on other models the model runs on that part and the result is pasted back. Combine it with an unmasked prompt (Combine conditioning) for the rest of the picture. |
| Conditioning set mask | `graft.core@1.0/ConditioningSetMask` | Limit a conditioning to a mask: at sampling its prediction counts only where the mask is (soft edges blend), with the given strength. Combine it with other masked prompts and one unmasked prompt (Combine conditioning): the unmasked one fills what the masks leave. On SD 1.x, SDXL, FLUX.1 and Z-Image the regions share one picture (each region's part reads its own prompt in attention). mask_bounds runs the model on the mask's bounding box only on other models (more detail for small regions); default lets it see the whole picture. |
| Load conditioning | `graft.core@1.0/LoadConditioning` | Load an encoded prompt from a safetensors file that holds one tensor named `conditioning` (1 x tokens x width), such as the Marigold v2 prompts for Qwen-Image-Edit 2509. The width says which model family it is for. |

### Combine and Concat

| Node | Type | What it does |
|---|---|---|
| Combine conditioning | `graft.core@1.0/ConditioningCombine` | Several conditionings as one: every entry is evaluated at sampling and the predictions are averaged by their strengths. |
| Concat conditioning | `graft.core@1.0/ConditioningConcat` | Append the tokens of `from` (its first entry) to every entry of `to` along the token axis, with what the family keeps per token (the sound's text of LTX, masks); pooled output and everything else stay those of `to`. |

### ControlNet

| Node | Type | What it does |
|---|---|---|
| Apply control patch | `graft.core@1.0/ApplyControlPatch` | Guide sampling with a control patch and a control map (canny, depth, pose, line art, ... from a preprocessor): Fun ControlNet Union for Z-Image, Qwen-Image, Qwen-Image 2.1 and FLUX.2 dev (the map is encoded with the model's VAE), Fun ControlNet Union for MiniMax H3 with a control video (the frames of the image batch, encoded with the H3 video VAE; text to video only), or an Anima ControlNet-LLLite. The patch runs inside the network while sampling and is removed afterwards; chain the node to stack controls. The same conditioning works in hires passes and tiled upscales. |
| Apply ControlNet | `graft.control@1.1/ApplyControlNet` | Guide sampling with a ControlNet (or an SD 1.x T2I-Adapter) and a control map. Chain the node to stack controls; the same conditioning works in hires passes, tiled upscales and detailers (the map is cut to each tile or crop). |

### Guidance

| Node | Type | What it does |
|---|---|---|
| FLUX 3 layout box | `graft.flux2@1.0/Flux3LayoutBox` | Place one element of a FLUX 3 picture: a box (x0, y0, x1, y1 in 0..1) and what goes there. Chain several; the layout goes to the FLUX 3 prompt upsampler (which writes the caption around the boxes and keeps them exactly) or to Text encode (FLUX 3) (cite each box in the prompt as <id>). source target adds a new element; reference N moves or keeps an element of reference picture N (its box in that picture is source_box). |
| FLUX.1 guidance | `graft.core@1.0/FluxGuidance` | Set the distilled guidance value of every entry of a FLUX conditioning (FLUX dev; schnell ignores it). |
| FLUX.2 guidance | `graft.flux2@1.0/Flux2Guidance` | Set the distilled guidance value of every entry of a FLUX.2 conditioning (dev embeds it in the transformer; the default is 4; klein ignores it). Leave the sampler's CFG at 1. |
| FLUX.1 Kontext reference | `graft.core@1.0/FluxKontextReference` | Attach the VAE-encoded image a FLUX.1 Kontext dev edit starts from. Its tokens join the sequence the transformer attends to; the output keeps the target's size. Use guidance 2.5. Other edit models take Reference latent. |
| Krea 2 edit reference | `graft.core@1.0/Krea2EditReference` | Fit a picture to the output size (the edit LoRAs' trained protocol), encode it with the VAE and attach it as a reference to the positive prompt of a Krea 2 edit. Chain two for two-picture edits (scene first, then subject). The negative needs none: it shares the positive's references. |
| Reference latent | `graft.core@1.0/ReferenceLatent` | Add an encoded image (VAE Encode) as one more reference to every entry of a conditioning, for families that edit from references (several in a row make a multi-reference list, in order). Optional boxes (x0, y0, x1, y1 in 0..1) and a description place it in a layout for families that read one. FLUX.2, FLUX 3, Krea 2, Qwen-Image Edit, MOSS-Image and MiniMax H3-Image read them. FLUX.1 Kontext has its own node, FLUX.1 Kontext reference. The prompt calls them image 1, image 2 ... in this order (FLUX 3: the first image, the second image). |

### Identity

| Node | Type | What it does |
|---|---|---|
| Apply InstantID (SDXL) | `graft.control@1.1/ApplyInstantID` | Keep a person's face in an SDXL render: the reference face's identity drives the UNet (IP-Adapter cross attention, ip_weight) and the IdentityNet ControlNet follows the face keypoints (cn_strength). Wire keypoint_image to place the face like another image; lower both weights for more prompt freedom. |
| Apply PuLID (SDXL, FLUX.1) | `graft.control@1.0/ApplyPuLID` | Keep a person's face in an SDXL or FLUX.1 render with PuLID: the reference face (ArcFace and EVA02-CLIP features) becomes id tokens the network attends to. The PuLID file decides the family. SDXL: fidelity keeps the face closer, style leaves the prompt more room; the release suggests weight 0.8 there, 1.0 on FLUX. |
| Face similarity | `graft.control@1.1/FaceSimilarity` | How alike two faces are: the cosine of their ArcFace embeddings (1 = same embedding; different people are usually below 0.3, the same person above 0.5). The largest face of the reference is compared with the largest face of every image of the batch: similarity is the mean over the images with a face (0 when none has one), scores_text a JSON list with one score per image (null where no face was found). |

### Image

| Node | Type | What it does |
|---|---|---|
| Qwen-Image-Layered input | `graft.core@1.0/QwenImageLayeredInput` | Prepare a picture for Qwen-Image-Layered: it is resized to the release's bucket (about 640x640 or 1024x1024 in its aspect), encoded with the Layered RGBA VAE and attached to both prompts as the picture to split; the latent holds the recomposed picture and the layers to sample (one batch row each). Caption the picture in the positive prompt (the release captions it itself when the prompt is empty; here write the caption, or generate one with a describe node). |
| Fit Ideogram 4.6 reference | `graft.core@1.0/FitIdeogram46Reference` | Size a reference picture as the release does (at most 4096 x 4096 pixels, sides down to multiples of 32, bicubic) and give the output latent its size, or width x height when they are set. Encode the picture with VAE encode and add it with Reference latent; the first reference sets the output size. Sides of 256 to 8192 pixels and an aspect ratio of at most 6:1. |

### IP-Adapter

| Node | Type | What it does |
|---|---|---|
| Apply IP-Adapter | `graft.control@1.0/ApplyIPAdapter` | Prompt with reference images through an IP-Adapter: the positive side gets the image tokens, the negative the uncond tokens. Weight types steer where the reference acts (style_transfer, composition, ...). Chain to stack. |

### Style

| Node | Type | What it does |
|---|---|---|
| Apply style model (FLUX.1 Redux) | `graft.control@1.0/ApplyStyleModel` | Add the style of a picture to a FLUX.1 conditioning: Redux turns the encoder's 729 SigLIP tokens into 729 text-width tokens appended to every entry's T5 tokens. multiply scales the tokens by strength; attn_bias adds log(strength) to how strongly the image tokens are attended to. Chain to add more pictures. |
| CLIP vision encode | `graft.control@1.0/ClipVisionEncode` | Run pictures through an image encoder. crop center takes the largest centred square first; none gives the whole picture to the encoder's own resize (a non-square picture is stretched to the square input). |

### Text Encode

| Node | Type | What it does |
|---|---|---|
| Text encode (Anima) | `graft.core@1.0/TextEncodeAnima` | Encode a prompt for Anima: Qwen3 0.6B hidden states plus the T5 token ids the model's LLM adapter reads. Danbooru tags and natural language both work; (tag:1.5) weights scale the tag's tokens (use larger weights than for SDXL) and \( \) write literal parentheses. A negative prompt is a second encode. |
| Text encode (FLUX 3) | `graft.flux2@1.0/TextEncodeFlux3` | Encode a prompt for FLUX 3 with its Qwen3-VL-4B text encoder: the chat template, padded to a multiple of 80 tokens, the hidden states of layers 4, 8, ..., 32. The text is used as written (no weight markup; FLUX 3 reads long, detailed captions: see the FLUX 3 prompt upsampler). A layout (FLUX 3 layout box) is appended as the caption's box table; cite each box in the text as <id>. A negative prompt (base model) is a second encode. |
| Text encode (FLUX.2) | `graft.flux2@1.0/TextEncodeFlux2` | Encode a prompt for FLUX.2. klein: its Qwen3 text encoder (Load FLUX.2 klein text encoder), the chat template with thinking off, padded to max_length tokens, the hidden states of layers 9, 18 and 27 (Qwen3-4B serves klein 4B, Qwen3-8B klein 9B). dev: the Mistral-Small-3 encoder (Load FLUX.2 text encoder), its system + user format, layers 10, 20 and 30. A negative prompt (base models) is a second encode. |
| Text encode (FLUX.1) | `graft.core@1.0/TextEncodeFlux` | Encode a prompt for FLUX: CLIP-L pooled output plus the T5-XXL sequence padded to max_length tokens (512 for dev, 256 for schnell; auto picks it from the sampler's model). guidance is the distilled guidance value for dev and is ignored by schnell. |
| Text encode (HunyuanVideo 1.5) | `graft.hunyuan_video@1.0/TextEncodeHunyuanVideo15` | Encode a prompt for HunyuanVideo 1.5: Qwen2.5-VL-7B with the release's system turn (layer 26 states), plus the byT5 glyph tokens of any quoted text when the glyph encoder is wired. Use a second encode (often empty) as the negative prompt; cfg-distilled models sample at CFG 1 without one. |
| Text encode (Krea 2 edit) | `graft.core@1.1/TextEncodeKrea2Edit` | Encode an edit instruction for Krea 2 reference editing with Qwen3-VL-4B looking at the reference pictures (one or two: the scene, then the subject), as the Krea 2 edit LoRAs were trained. Use with Krea 2 edit reference (same pictures, same order) and an edit LoRA. With CFG above 1 (Raw) wire a second one with an empty instruction and the same pictures as the negative. The text encoder needs its vision tower (Load text encoder, vision auto). |
| Text encode (Krea 2) | `graft.core@1.0/TextEncodeKrea2` | Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, up to 507 prompt tokens). Plain text: weight markup is removed. Turbo samples at CFG 1, without a negative prompt; Raw reads one at a CFG above 1. |
| Text encode (LTX-2.5) | `graft.ltx@1.1/TextEncodeLTX` | Encode a prompt for LTX-2.5 with its Gemma text encoder: the prompt after the BOS token, left-padded to 1024 tokens, all 49 hidden states normalised per token and projected once for the video and once for the audio stream (the projection in the text-encoder file). Describe the picture and the sound together; fps is the clip's (the model times its positions in seconds). A negative prompt (dev) is a second encode. |
| Text encode (MiniMax H3-Image) | `graft.core@1.0/TextEncodeMiniMaxH3Image` | Encode a prompt for MiniMax H3-Image with its Qwen3-VL-32B encoder (the H3 one): the text as written, no chat template, read at layer 50. H3-Image is guidance-distilled: there is no negative prompt. |
| Text encode (MiniMax H3) | `graft.core@1.0/TextEncodeMiniMaxH3` | Encode a prompt for MiniMax H3 (video with sound) with its Qwen3-VL-32B encoder: the text as written, no chat template, read at layer 50. H3 is guidance-distilled: there is no negative prompt. Describe the sound in the prompt too. |
| Text encode (MOSS-Image) | `graft.core@1.0/TextEncodeMoss` | Encode a prompt for MOSS-Image with its Qwen3.5-9B text encoder (Load text encoder, family moss): the chat template with thinking on, the final hidden states, up to 4096 tokens, no padding. Natural language, tag lists and the model's JSON layout prompts (boxes in pixels from the image centre) are passed through unchanged; English works best, Chinese works. A negative prompt is a second encode. |
| Text encode (Qwen-Image 2.1) | `graft.core@1.0/TextEncodeQwenImage21` | Encode a prompt for Qwen-Image 2.1 with its Qwen3-VL-8B text encoder (the release's template and layer). Plain text: weight markup is removed. The model samples without guidance; a negative prompt is only read with CFG above 1. |
| Text encode (Qwen-Image-Edit) | `graft.core@1.0/TextEncodeQwenImageEdit` | Encode an edit instruction for Qwen-Image-Edit 2509 / 2511 with up to three pictures: the text encoder reads each picture (at about 384x384) as "Picture 1", "Picture 2" ... before the instruction, and with a VAE connected each picture is also encoded (at about 1024x1024) as a reference the model edits from. Encode the negative prompt with this node and the same pictures too (an empty negative is the release's single space). Set the output size with Empty latent (about 1024x1024 in the last picture's aspect is the release's default). |
| Text encode (Qwen-Image) | `graft.core@1.0/TextEncodeQwenImage` | Encode a prompt for Qwen-Image with its Qwen2.5-VL-7B text encoder (the release's template and layer, up to 1024 tokens). Plain text: weight markup is removed. Qwen-Image samples with true CFG, so the negative prompt is read (an empty one is the release's single space). |
| Text encode (SD 1.5) | `graft.core@1.0/TextEncodeSD15` | Encode a prompt with the SD 1.x text encoder (CLIP-L): (word:1.2) and [word] weights, BREAK, 75-token chunks. Clip skip comes from the text encoder input (Set CLIP last layer: -2 is clip skip 2). A negative prompt is a second encode. |
| Text encode (SDXL) | `graft.core@1.0/TextEncodeSDXL` | Encode a prompt with both SDXL text encoders: (word:1.2) and [word] weights, BREAK, 75-token chunks, and the size / crop / target micro-conditioning. A negative prompt is a second encode. |
| Text encode (Wan) | `graft.core@1.0/TextEncodeWan` | Encode a prompt for Wan with umT5-XXL (the release recipe: HTML entities decoded, whitespace collapsed, at most 512 tokens, padding zeroed). Plain text: weight markup is removed. The Wan templates use the release's negative prompt. |
| Text encode (Z-Image) | `graft.core@1.0/TextEncodeZImage` | Encode a prompt for Z-Image with the Qwen3-4B text encoder (LoadTextEncoder, family zimage): the chat template with thinking on, the second-to-last layer, up to 512 tokens. Chinese and English prompts both work; text to render goes in quotes. A negative prompt (Base with CFG) is a second encode. |
| Text encode with images (Qwen-Image 2.1) | `graft.core@1.1/TextEncodeQwenImage21Edit` | Encode an instruction with one or more condition images for Qwen-Image 2.1 (edit, combine, restyle). Each picture is resized to about resolution x resolution pixels at its own aspect ratio (sides multiples of 32); that one picture goes to the Qwen3-VL-8B text encoder (alpha composited over white) and through the VAE (with alpha) into the latent tokens the transformer sees. Every picture of a batch is its own condition image, in input order. latent is an empty target sized like the last picture; encode a negative prompt with the same pictures when CFG is above 1. |
| Text encode with keyframes (MiniMax H3 FL2VA) | `graft.core@1.0/TextEncodeMiniMaxH3Keyframes` | Encode a MiniMax H3 first/last-frame request (FL2VA): the keyframes come from Frame guide nodes with role keyframe at frame 0 (first) and/or -1 (last). Each keyframe is put on the latent's canvas (cover-cropped when its shape differs), read by the Qwen3-VL encoder (a vision block after its label '<Picture i>: ', before the prompt) and by the video VAE as one latent frame the whole run is anchored to. Refer to them as Picture 1 / Picture 2 in the prompt if you like; describe the motion and the sound. |
| Text encode with pictures (MiniMax H3-Image edit) | `graft.core@1.2/TextEncodeMiniMaxH3ImageEdit` | Encode an edit for MiniMax H3-Image: up to four pictures and a prompt that refers to them as Picture 1, Picture 2 ... Picture 4. Every picture is read twice: by the Qwen3-VL encoder (a vision block after its label 'Picture i:', short edge 1024) and by the VAE as a reference latent that keeps the picture's own size (short edge 1024-2048, sides a multiple of 32). The output size is the canvas's, not the pictures'. |
| Text encode with references (MiniMax H3 Ref2VA) | `graft.core@1.1/TextEncodeMiniMaxH3References` | Encode a MiniMax H3 Ref2VA request (use the Ref2VA transformer file): the prompt and an ordered list of references from MiniMax H3 reference nodes. The Qwen3-VL encoder reads each reference's label and vision blocks before the prompt (a video at 2 frames per second); the video VAE encodes the pictures and videos and the audio VAE the sound, all held as anchors of the whole run. Refer to the references as <Picture 1>, <Video 1>, <Audio 1> in the prompt. The latent sets the canvas and length (references never do). Frame guides (role keyframe, at frame 0 and/or -1) pin the clip's first and last frame besides: each is put on the canvas (cover-cropped), encoded by the video VAE and held at its frame, as MiniMax H3 guides are; the prompt does not see them. |
| Text encode (Ideogram 4.6) | `graft.core@1.0/TextEncodeIdeogram46` | Encode a prompt for Ideogram 4.6 with its Qwen3-VL-8B text encoder (the release's template, 13 layers). The model was trained on JSON captions (Ideogram 4.6 magic prompt or Ideogram 4.6 caption write them); plain text works too. At most 2048 tokens. It samples without guidance: a negative prompt is only read with CFG above 1. |
| Text encode (SANA-Video 2.5) | `graft.ltx@1.0/TextEncodeSanaVideo25` | Encode a prompt for SANA-Video 2.5 with SANA's Qwen3-VL-4B (the release's template; six layers, 15360 features a token). The model reads three sections (integrated_multimodal_description, overall_soundscape, non_diegetic_music: SANA-Video prompt writes them); plain text becomes the description. At most 1024 tokens. The base model's negative is the empty prompt; the few-step model reads none. |
| Text encode (MOSS-SoundEffect) | `graft.music@1.0/TextEncodeMossSfx` | Encode a sound description (English or Chinese) for MOSS-SoundEffect: Qwen3-1.7B's last hidden state, at most 512 tokens, the padding rows zeroed. seconds above 0 appends `duration: X.Xs` as the model was trained (wire it from Empty MOSS-SoundEffect latent); 0 leaves the text as written (the negative prompt). An empty text is the unconditional prompt. |

### Video

| Node | Type | What it does |
|---|---|---|
| Image to video (HunyuanVideo 1.5) | `graft.hunyuan_video@1.1/HunyuanVideo15ImageToVideo` | Condition a HunyuanVideo 1.5 I2V model on a start image: the image is scaled to cover width x height and centre cropped, encoded with the VAE into the first latent frame of the condition the transformer reads, and through the SigLIP image encoder into 729 tokens next to the prompt's. Both conditionings get it; the latent is empty (frames 4n+1, 24 fps). Use an I2V model file. |
| LTX duration from the prompt | `graft.ltx@1.1/LTXDuration` | Predict how long the shot a prompt describes should last, with the LTX-2.5 duration head (a small file of its own): the prompt's text features go through the model's text connectors, the head gives seconds, and frames is that length at fps, kept within min / max seconds and on the 8n+1 frame grid. Wire frames into Empty LTX-2.5 latent. |
| LTX frame guides | `graft.ltx@1.1/LTXApplyGuides` | Condition an LTX-2.5 video on frame guides (Frame guide nodes): a keyframe guide at frame 0 replaces the first frames (image to video), one at a later frame (or -1, the last) is added as a keyframe at that time, each with its strength; control and reference guides are the in-context (IC-LoRA) videos shown beside the clip, at 1/downscale of its size (wire the model with its IC-LoRA to take the factor the LoRA records). Single pictures are re-compressed at H.264 CRF 18 first, as the model was trained (0 skips it). Wire the latent the sampler will take. |
| MiniMax H3 reference (Ref2VA) | `graft.core@1.0/MiniMaxH3Reference` | Add one reference to a MiniMax H3 Ref2VA list: a picture (subject, style or scene; a batch adds one reference per picture), a video (motion and camera, with its own sound unless video sound is off) or an audio clip (voice or music; never alone). The order is the meaning: references are labelled <Picture 1>, <Video 1>, <Audio 1> (numbered per kind, a video's sound labelled just before it) in the order they are added, and the prompt refers to them by those names. At most 9 pictures, 3 videos, 3 audio clips and 12 references in all; videos and sound are cut to the generated clip's length. |
| SCAIL-2 animate | `graft.core@1.1/ScailAnimate` | Conditioning for SCAIL-2 on both prompts: the character of reference_image moves as pose_frames shows (frames of the driving clip itself with driving_person, SCAIL-2's recommended way, or a pose render such as OpenPose (DWPose)). Masks tie the character to the motion: character_mask marks the character on the reference picture and driving_person the person on every driving frame (both from Remove background). Or wire colour-coded pictures, one colour per character: reference_mask and driving_mask (white background shows, black does not). Without a driving mask the drawn pose is used. replace: put the character into the driving clip instead of the driving clip's motion into the picture (pose_frames is the driving clip and driving_person the person to replace). Sides are multiples of 32. |
| Super-resolution (HunyuanVideo 1.5) | `graft.hunyuan_video@1.1/HunyuanVideo15SuperResolution` | Condition a HunyuanVideo 1.5 super-resolution model (720p or 1080p sr_distilled) on an upsampled latent from Latent upsample (HunyuanVideo 1.5): noise is added to it (noise_augmentation) and the transformer reads it next to a fresh noise latent, which this node outputs empty at the same size. Sample at CFG 1, 6 steps (720p) or 8 (1080p), denoise 1. For an image-to-video clip, wire the start image and the VAE so the first frame stays the picture; the prompt conditionings may be the ones the first pass used. |
| Wan Animate preprocess | `graft.core@1.0/WanAnimatePreprocess` | The Wan 2.2 Animate inputs from a driving clip, as the release makes them: the clip at no more than fps, the person found with the YOLOv10m detector, whole-body keypoints with ViTPose-H (both ONNX graphs, run by onnxruntime), the pose video (the release's skeleton and hands on black) and the 512 x 512 face video. With a SAM2 checkpoint also the replacement inputs: the person's mask per frame (SAM2 tracking from body keypoints, grown) and the background video with the person cut out. |
| Wan Animate to video | `graft.core@1.1/WanAnimateToVideo` | Wan 2.2 Animate conditioning for one segment, frames long: the reference character (fitted to the size), its CLIP vision features, the segment's frames of the pose video and the 512 x 512 face video (Wan Animate preprocess makes both from a driving clip); the clip plays at the pose video's frame rate. Replace mode: with a background video and a person mask the character is put into the driving clip (the relight LoRA helps it match the light). To continue a longer clip, give the video so far: its last overlap frames start this segment. Decode with Wan Animate decode. |
| Wan Animate-2 to video | `graft.core@1.1/WanAnimate2ToVideo` | Wan 2.2 Animate-2 conditioning for one segment, frames long: the reference character (letterboxed to the size) and its CLIP vision features, the segment's frames of the driving clip (its motion is copied in context, with the reference prompt and the CLIP features of the clip's first frame), and to continue a longer clip the video so far (its last overlap frames start this segment). Decode with Wan Animate decode. |
| Wan Fun camera | `graft.core@1.0/WanFunCamera` | A camera trajectory for Wan Fun Control-Camera: one preset move, or two at once (their rotations and translations add), reached at the end of the clip at speed 1. Wire it to camera on Wan Fun control. The trajectory text can also be written by hand: JSON rows of fx fy cx cy 0 0 and a 3 x 4 world-to-camera matrix. |
| Wan Fun control | `graft.core@1.1/WanFunControl` | Conditioning for the Wan 2.2 Fun networks (Load Wan Fun model), on both prompts. control_frames: the control frames (depth, pose, canny, lines ... from the preprocessors, one picture per frame) for Fun Control. start_image / end_image: pictures the clip starts / ends on. reference_image: a picture whose look the clip takes (Fun Control). camera: a trajectory from Wan Fun camera (Control-Camera). What the loaded network does not read is ignored. The latent is the clip to sample; frames counts its pictures (4n+1). |
| Wan HuMo to video | `graft.core@1.1/WanHuMoToVideo` | Conditioning for HuMo: up to four reference pictures of the person (or props) and an audio track (speech or singing, encoded with Whisper-large-v3) on the positive prompt, and HuMo's guidance mix of text, picture and audio passes (the Sampler's cfg is the text scale; audio_scale and image_scale are the others). Without pictures the clip follows text and audio; without audio, text and pictures. The latent holds the clip and one latent frame per picture after it: sample it, then Wan HuMo trim references before VAE decode video. HuMo was trained on 97-frame clips at 25 fps (480p and 720p). |
| Wan image to video | `graft.core@1.2/WanImageToVideo` | Image-to-video conditioning for Wan. With the Wan 2.1 VAE (I2V 14B, FLF2V 14B, Wan 2.2 I2V A14B): the start picture (and the end picture for first/last frame) is encoded with gray frames between into the conditioning channels, with its frame mask, on both prompts; the CLIP vision file (clip_vision_h) adds the pictures' CLIP features, which Wan 2.1 I2V and FLF2V need (Wan 2.2 A14B does not read them). Keyframe guides (Frame guide nodes) place pictures at any frame the same way: frame 0 is the start picture, -1 the end picture. With the Wan 2.2 VAE (TI2V 5B): the start picture becomes latent frame 0, kept clean while the rest is generated. Without pictures the latent is empty (text to video). The latent is the clip to sample; frames counts its pictures (4n+1). |
| Wan InfiniteTalk to video | `graft.core@1.1/WanInfiniteTalkToVideo` | Talking-video conditioning for InfiniteTalk / MultiTalk, one segment, frames long at 25 fps: the reference picture (or, for video dubbing, the reference video's frame at the clip's start) as the start frame and CLIP features, the speech's wav2vec2 features (chinese-wav2vec2-base) for the clip's frames, a second speaker with an InfiniteTalk multi or MultiTalk file, and, to continue a longer video, the video so far (its last motion frames start the clip). The negative side gets silence; the Sampler's CFG is the text guidance, audio guidance mixes in one more pass (the prompt's negative with the speech). Decode with Wan InfiniteTalk decode; segments tells how many segments the speech fills. |
| Wan MAGREF reference to video | `graft.core@1.1/WanMagrefToVideo` | Reference-to-video conditioning for Wan MAGREF (a Wan 2.1 I2V 14B model: load it with Load Wan model). Up to eight subject pictures (people, objects, a background) are laid out on one white canvas at the video size, in the order given, each scaled to fit its block with white padding; the canvas is encoded as the first frame with the region mask of the pictures, and its CLIP ViT-H features feed the image branch, on both prompts. Describe how the subjects appear and move in the prompt. The latent is the clip to sample. |
| Wan sound to video | `graft.core@1.1/WanSoundToVideo` | Speech-to-video conditioning for Wan 2.2 S2V, one segment, frames long at 16 fps: the reference picture (the person, kept at model time 0), the speech's wav2vec2 features for this clip's time window, an optional pose video (16 fps) and, to continue a longer video, the video so far (its last 73 frames are the motion frames). The negative side gets the same inputs with silent audio. Decode with Wan S2V decode. segments tells how many segments the speech fills. |
| Wan VACE | `graft.core@1.1/WanVace` | The VACE context for a Wan VACE model (Load Wan VACE model), on both prompts. reference_image: pictures whose subject, character or style the clip takes (every picture of the batch is one reference, up to 4). control_frames: control frames (pose, depth, lines, gray scale, a layout ... one picture per frame) the clip follows. Either, both or neither. The latent is the clip to sample with one latent frame per reference before it: after sampling, Wan VACE trim references drops them. Chain the node to stack contexts. |
| MiniMax H3 references of an asset | `graft.core@1.0/MiniMaxH3AssetReference` | Add a whole asset to a MiniMax H3 Ref2VA list: wire the Asset output of an Asset node, and every picture, video and sound of it becomes a reference, in its order. In the prompt, @name calls them by their numbers. Before a run Graft puts one MiniMax H3 reference node for each file in its place. At most 9 pictures, 3 videos, 3 audio clips and 12 references in all. |

## Latent

### Batch

| Node | Type | What it does |
|---|---|---|
| Batch latents | `graft.core@1.0/LatentBatch` | Concatenate latents into one batch; later items are resized to the first one's size (bilinear). A clip's frame rate is the first one's. |

### Empty Latent

| Node | Type | What it does |
|---|---|---|
| Canvas (MiniMax H3-Image) | `graft.core@1.0/MiniMaxH3ImageCanvas` | The empty latent MiniMax H3-Image generates on. An image smaller than min_megapixels is generated on a larger canvas of the same aspect (the release renders at 4 MP and more) and resized back: scale the decoded image to width x height (the outputs) with Scale image. Canvas sides are multiples of 32. |
| Empty audio-video latent | `graft.core@1.0/EmptyAVLatent` | A zero latent for a joint audio-video family (video of `frames` at `fps`, with audio of the same length) or for an audio family (`seconds`). The family's latent layout sets the sizes. |
| Empty latent | `graft.core@1.1/EmptyLatent` | A zero latent of the given size for text-to-image (or text-to-video for a video family: `frames`). A preset sets the size; `custom` uses width and height. Any size comes out exactly: one the family cannot sample directly (its sides are multiples of 8, 16 or 32) is sampled at the next valid size and the decoder crops it back. |
| Empty latent (FLUX 3) | `graft.flux2@1.0/EmptyFlux3Latent` | A zero FLUX 3 latent for text to image: 128 channels at 1/16 of the image size (sides multiples of 16). |
| Empty latent (FLUX.2) | `graft.flux2@1.0/EmptyFlux2Latent` | A zero FLUX.2 latent for text to image: 128 channels at 1/16 of the image size (sides multiples of 16). |
| Empty latent (HunyuanVideo 1.5) | `graft.hunyuan_video@1.1/EmptyHunyuanVideo15Latent` | A zero HunyuanVideo 1.5 video latent for text to video: 32 channels at 1/16 of the frame size, (frames - 1) / 4 + 1 latent frames (frames 4n+1), 24 fps. 480p is 848x480, 720p 1280x720. |
| Empty LTX-2.5 latent | `graft.ltx@1.0/EmptyLTXLatent` | A zero audio-video latent for LTX-2.5: video of `frames` (8n+1, rounded down) at width x height (multiples of 32), with audio of the same length (25 audio latents per second). Give the Sampler this latent; Split audio-video latent separates the parts for the two VAE decodes. |
| Empty MiniMax H3 latent | `graft.core@1.0/EmptyMiniMaxH3Latent` | The joint latent MiniMax H3 generates: video at 24 fps (frames rounded up to 17n+5, 5n+2 latent frames) and stereo 32 kHz sound of the same length (40 audio latents per second). The release generates 5 to 15 s with a short edge of 768 and at most 768x1344 (1344x768 is its 16:9 canvas); shorter clips run too (unconfirmed quality). 768p x 15 s is about 108k rows in one attention sequence: minutes per step on one card; try 448x256 or 640x384 and 5 s first. |
| Empty SANA-Video latent | `graft.ltx@1.0/EmptySanaVideo25Latent` | A zero joint latent for SANA-Video 2.5: video of width x height (multiples of 32; 1344x768 or 768x1344 as released) for seconds x 24 + 1 frames (8n+1; the decoder drops the last), and 40 audio latents a second (stereo, 64 values). The release makes 5, 10 and 15 s. |

### Info

| Node | Type | What it does |
|---|---|---|
| Latent info | `graft.core@1.0/LatentInfo` | The size of a latent in pixels, its batch size, channel count and architecture. Video and audio latents also report their frame count and length in seconds, read from the architecture's latent layout (frames and seconds are 0 for a still-image latent; seconds is reported for audio latents, which have a rate). |

### Inpaint

| Node | Type | What it does |
|---|---|---|
| Set latent noise mask | `graft.core@1.0/SetLatentNoiseMask` | Attach an inpaint mask (1 = repaint, 0 = keep) to a latent; samplers keep the unmasked region on the original. On a joint audio-video latent it is the picture's mask; the sound stays as it is. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Latent upsample (HunyuanVideo 1.5) | `graft.hunyuan_video@1.1/HunyuanVideo15LatentUpsample` | Bring a finished HunyuanVideo 1.5 latent (480p, or 720p for 1080p) to a larger frame size with the release's latent upsampler: each frame is resized to width x height / 16 and refined by the upsampler file (the 720p one for 1280x720, the 1080p one for 1920x1088). Feed the result to Super-resolution (HunyuanVideo 1.5); decoding it directly gives a soft preview of the upscale. |
| Upscale latent | `graft.core@1.0/LatentUpscale` | Resize a latent by a factor or to a pixel size (the hires-fix building block). The noise mask is resized with it. A joint audio-video latent keeps its sound. |
| Relay hires (MiniMax H3) | `graft.core@1.0/MiniMaxH3RelayHires` | Redraw a MiniMax H3 take at a larger size: its frames are upscaled to width x height (with an upscale model at its own scale, then resized; Lanczos without one), encoded by the video VAE, and the transformer redraws their detail in a few euler steps from sigma_start down to 0 on the take's conditioning (one pass), its sound kept as it is. 0.60 keeps a 0.5 MP take, higher redraws more. A window over 0 lets each video frame see only the latent frames near it and every anchor_stride-th one (faster at 2 MP; keep the anchors, or still lines boil). Keyframes made for the take's size are dropped: the frames already show them. Decode the result with Split audio-video latent and VAE decode. |

### VAE Encode and Decode

| Node | Type | What it does |
|---|---|---|
| Qwen-Image-Layered decode | `graft.core@1.0/QwenImageLayeredDecode` | Decode a sampled Qwen-Image-Layered latent into its RGBA layers, top layer first (the release decodes the background first; the list is reversed so it stacks like Save layers as PSD and Load PSD): a list of images and a list of their alphas (1 = opaque). The latent's first row (the recomposed picture) is not part of the output; VAE decode shows every row in RGB. |
| VAE decode | `graft.core@1.1/VAEDecode` | Decode a latent into an image. Tiled decoding bounds memory for large images (diffusers' tiled VAE). |
| VAE decode video | `graft.core@1.1/VAEDecodeVideo` | Decode a video latent into a clip at the latent's fps (or the one given), with optional audio fitted to the clip's length. Long latents run in time chunks; tiled (or short of memory) in spatial tiles. |
| VAE decode with alpha | `graft.core@1.1/VAEDecodeAlpha` | Decode a latent with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1) into an image and its alpha (a mask with 1 = opaque). |
| VAE encode | `graft.core@1.0/VAEEncode` | Encode an image into a latent (the distribution mean, so it is deterministic). Sides are cropped to the VAE's multiple. A decoder-only VAE is a compile-time error (vae.no_encoder). |
| VAE encode video | `graft.core@1.0/VAEEncodeVideo` | Encode a clip with a video VAE into one video latent [1, C, T, h, w] that keeps the clip's fps. Frames are cut to the VAE's frame rule (e.g. 4n+1) and sides to its multiple. Long clips run in time chunks and, when tiled or short of memory, in spatial tiles. |
| VAE encode with alpha | `graft.core@1.0/VAEEncodeAlpha` | Encode an image and its alpha with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1). Alpha is a mask with 1 = opaque; without one the image is opaque. Sides are cropped to the VAE's multiple. |
| Video to video latent | `graft.core@1.0/VideoToVideoLatent` | Prepare a clip for video to video and encode it with a video VAE: set its frame rate, take a range of frames, fit it to a size (centre crop or stretch), cut it to the family's frames rule, then encode. Feed the latent to the Sampler at a denoise below 1 (about 0.5 to 0.7): the clip's motion and layout stay, the prompt changes the look. A joint audio-video family (LTX) gets a zero audio part to generate; set the video part's denoise with Audio-video part sampling and leave the Sampler's at 1. Outputs the prepared clip too. |
| Wan Animate decode | `graft.core@1.0/WanAnimateDecode` | Decode a Wan Animate or Animate-2 segment: the reference latent frame is dropped, a continuing segment drops its overlap frames, and the result is appended to the video so far. max_frames (0 = all) cuts the video to the driving clip's length; optional audio is fitted to it. |
| Wan InfiniteTalk decode | `graft.core@1.0/WanInfiniteTalkDecode` | Decode an InfiniteTalk / MultiTalk clip: a clip that continues the video drops its motion frames, the rest is appended to the video so far. With the speech wired the video is cut to the speech's length (the last clip runs past it) and the speech is muxed in. |
| Wan S2V decode | `graft.core@1.0/WanS2VDecode` | Decode a Wan S2V clip the way the release does: behind its motion frames (or, for the first clip, its reference latent, then the first 3 frames dropped), and append it to the previous video. Optional audio is fitted to the whole video. |
| Seamless tiling (VAE) | `graft.core@1.0/SeamlessTilingVAE` | Make a VAE treat pictures as tiles: at each edge it sees what lies on the other side, so a picture encoded or decoded with it joins without a seam. For the picture and video VAEs. The picture's sides should be multiples of the model's step: what is cropped off is missing at the join. |

### Audio-Video

| Node | Type | What it does |
|---|---|---|
| Join audio-video latent | `graft.core@1.1/JoinAVLatent` | One joint latent from a video latent and an audio latent of the same model family (their noise masks become the parts' masks). A part whose mask is all 0 is kept as it is while the other is generated. |
| Split audio-video latent | `graft.core@1.0/SplitAVLatent` | The video part and the audio part of a joint audio-video latent, each with its noise mask (for the VAE decoders, or to edit one part and join them again). |

### Video

| Node | Type | What it does |
|---|---|---|
| Wan HuMo trim references | `graft.core@1.0/WanHuMoTrimLatent` | Drop the reference pictures' latent frames that Wan HuMo to video appends after the clip, so VAE decode video gives only the generated frames. Takes the positive conditioning of the same Wan HuMo node. |
| Wan VACE trim references | `graft.core@1.0/WanVaceTrimLatent` | Drop the reference pictures' latent frames that Wan VACE puts before the clip, so VAE decode video gives only the generated frames. Takes the positive conditioning of the same Wan VACE node (no references: unchanged). |

## Image

### Adjust

| Node | Type | What it does |
|---|---|---|
| Adjust colors | `graft.core@1.0/ColorAdjust` | Basic colour correction. Exposure is in stops, hue in degrees; temperature (warm +) and tint (magenta +) scale red/blue and green; contrast pivots on mid grey; saturation works on Rec. 709 luma; sharpness mixes with a 3x3 smoothed copy (0 soft, 1 unchanged, 2 sharper). The optional curve is a master tone curve (control points, evaluated as a monotone cubic). |
| Apply LUT | `graft.core@1.0/ApplyLUT` | Apply a .cube colour lookup table (3-D with trilinear interpolation, or 1-D) and blend it in by strength. |
| Color match | `graft.core@1.0/ColorMatch` | Give the image the colour statistics of a reference: `mean_std` (per RGB channel mean and deviation), `reinhard_lab` (the same in Lab, Reinhard 2001), `mkl` (Monge-Kantorovich linear transport of the colour covariance, Pitie and Kokaram 2007) or `histogram` (per channel quantile matching). A batch of frames is matched frame by frame; one reference serves every frame, or the reference batch pairs with the frames. `strength` mixes with the original. |
| Color ramp | `graft.utils@1.0/ColorRamp` | Map the brightness (mean of R, G and B) of the image onto a two-colour ramp. Intensity mixes the mapped result with the original. |
| Curves | `graft.core@1.0/Curves` | Tone curves. The curve is a list of [x, y] control points in 0..1 (the master curve), or an object with any of master, r, g and b; the master curve runs first, then each colour channel's own curve. Points are joined by a monotone cubic, so a curve never overshoots. `strength` mixes with the original. |
| Dodge and burn | `graft.core@1.0/DodgeBurn` | Lighten (dodge) or darken (burn) the image, optionally only where a mask is set and only in the shadows, midtones or highlights. Dodge is a colour dodge and burn a colour burn, so both keep hue and never clip abruptly; `amount` 1 is a strong move. |
| Levels | `graft.utils@1.0/SimpleLevels` | Input black point, white point and gamma: (x - black) / (white - black), clipped to 0..1, then x ** (1 / gamma). For a free tone curve, use Curves. |
| Split toning | `graft.utils@1.0/SplitToning` | Tint the highlights and the shadows with different colours. Pixels whose luminance is above the balance are highlights, the rest are shadows; intensity is how far each pixel moves to its tint. |

### Batch and List

| Node | Type | What it does |
|---|---|---|
| Batch to list | `graft.core@1.0/BatchToList` | Turn a batch (images, masks or latents) into a list with one item per batch entry, so downstream nodes run once per entry. |
| Image batch | `graft.core@1.0/ImageBatch` | Join images and batches into one batch, in input order. Images of another size are resized to the first. |
| List to batch | `graft.core@1.0/ListToBatch` | Join a list of images, masks or latents into one batch, in list order (sizes follow the first item). |

### Blend and Composite

| Node | Type | What it does |
|---|---|---|
| Blend images | `graft.utils@1.1/Blend` | Blend the whole of image B over image A with a blend mode and an opacity, in float. B is resized to A with Lanczos when the sizes differ; a batch of one repeats against a longer batch. To place a smaller image at a position or through a mask, use Paste image. |
| Join image and alpha | `graft.core@1.1/JoinImageAlpha` | Combine an image with an alpha mask (1 = opaque). With background 'none' the pair is kept (the image is resized-free, the mask is resampled to its size); 'colour' or 'image' composes the cut-out onto that background and returns an opaque result. Decontaminate removes the old background colour from soft edges. |
| Paste image | `graft.core@1.0/ImageComposite` | Paste a source image onto a destination at (x, y) with a blend mode, an opacity and an optional mask (the mask has the source's size; other sizes are resampled). The source may reach past the edges. To mix two whole images, use Blend images. |
| Premultiply alpha | `graft.core@1.0/Premultiply` | Multiply the colour by the alpha mask. Images in Graft are straight (not premultiplied) by default; use this before an operation that expects premultiplied colour. |
| Unpremultiply alpha | `graft.core@1.0/Unpremultiply` | Divide the colour by the alpha mask where alpha is above zero (the inverse of Premultiply). |
| Ideogram 4.6 snapback | `graft.core@1.0/Ideogram46Snapback` | Bring an edit back to the reference picture's size (bicubic) and, where the edit changed nothing, back to the reference's own pixels: the change against the reference (blurred) above threshold, or the mask, marks what changed; feather blends it in, after the edit's colours are matched to the reference around it. As the release's pipeline does for an edit. Off: only the resize. |

### Effects

| Node | Type | What it does |
|---|---|---|
| Blur | `graft.utils@1.0/Blur` | Gaussian or box blur with a radius in pixels (0 leaves the image unchanged). |
| Chromatic aberration | `graft.utils@1.0/ChromaticAberration` | Shift the red channel by (strength, angle) and the blue channel the opposite way. Offsets are whole pixels and the channels wrap around the edge. GLSL shader has a radial one. |
| Color filter | `graft.utils@1.0/ColorFilter` | Sepia, grayscale or hard black-and-white (threshold 128), mixed with the original by intensity. For a correction, use Adjust colors. |
| Edge enhance | `graft.utils@1.0/EdgeEnhance` | Edge enhance, edge enhance more, or find edges (an edge map). |
| Glare | `graft.utils@1.0/Glare` | Glow: keep the pixels brighter than the threshold (mean of R, G, B), blur them with a Gaussian of blur_radius and add the result to the image scaled by intensity. |
| GLSL shader | `graft.utils@1.1/GLSLShader` | Run a GLSL fragment shader over every image of the batch: a bundled look (VHS, film grain, chromatic aberration) or your own code, with time, frame, resolution and four parameters as uniforms. Runs headless on OpenGL 3.3; a shader that does not compile passes the image through and shows the compile log on the node. The alpha the shader writes comes out as the mask. |
| Grain | `graft.utils@1.0/Grain` | Add film grain: Gaussian (sigma = intensity x 255) or uniform noise, grey or per channel. The noise comes from the seed, so a run is reproducible. GLSL shader has film grain with size and colour. |
| Invert | `graft.utils@1.0/Invert` | Invert the colours (negative). |
| Pixelate | `graft.utils@1.0/Pixelate` | Shrink to 1/pixel_size of the size with nearest sampling and scale back up (nearest: hard blocks, bilinear: soft blocks). |
| Posterize | `graft.utils@1.0/Posterize` | Keep only the top N bits of every channel (1 to 8). |
| Sharpen | `graft.utils@1.0/Sharpen` | A fixed sharpen kernel, or an unsharp mask with radius, percent and threshold. |
| Vignette | `graft.utils@1.0/Vignette` | Darken towards the corners. Distance from the centre is normalised to the corner; the darkening starts at radius and reaches full intensity softness later. |

### Info

| Node | Type | What it does |
|---|---|---|
| Image info | `graft.core@1.0/ImageInfo` | The width, height, batch size and channel count of an image, as numbers to wire into other nodes. |

### Load and Save

| Node | Type | What it does |
|---|---|---|
| Compress and save | `graft.utils@1.1/CompressAndSave` | Save every image of the batch to the output folder as `<filename_prefix>_NNNNN.<ext>` in JPEG, PNG or WebP. Quality is 1-100: JPEG and WebP quality (WebP is lossless from 95), for PNG it sets the compression effort (100 = fastest and largest, the pixels are never changed). PNG files embed the run manifest and graph like Save image. Reports every file with its size. |
| Load image | `graft.core@1.1/LoadImage` | Read an image file. The mask comes from the painted mask file when there is one (painted or white = selected). Otherwise mask_from decides: 'alpha' returns the file's alpha (1 = opaque, 1 everywhere when the file has none), so a saved transparent PNG loads back as the same image and mask pair; 'selection' returns transparent = selected, empty when there is no transparency. AVIF, TIFF and 16-bit grayscale files load too (16-bit colour PNG and TIFF are read at 8 bits). |
| Load image sequence | `graft.media@1.0/LoadImageSequence` | Read frame-numbered image files (shot.0101.png, shot_0101.tif, ...) as a batch of frames and a Video value at the given fps. Give one frame of the sequence in file (the rest of the set is found next to it), or a pattern path with #### or %04d where the number goes. first_frame and last_frame are frame numbers, not positions (0 = from the first / to the last file); step keeps every n-th number. A missing frame number stops the load with the numbers named, unless gaps is skip (the frame is left out) or hold (the previous frame repeats). All frames must have the same size. The mask is the files' alpha (1 = opaque, 1 where a file has none). first_number and timecode say where the loaded range starts, so a Save image sequence after the edit can keep the numbering. For pictures that are no sequence, use Load images from folder. |
| Load images from folder | `graft.core@1.0/LoadImagesFromFolder` | Read the images of a folder (PNG, JPEG, WebP, BMP, GIF, TIFF) as lists, one item per file, so downstream nodes run once per image. Images of different sizes stay a list. The masks mark transparent pixels as selected (the 'selection' mode of Load Image). Sort by name, natural order (img2 before img10), modified time or a seeded shuffle; start skips files and limit caps the count (0 = all). For the numbered frames of a clip, use Load image sequence. |
| Load PSD | `graft.utils@1.0/LoadPSD` | Read a .psd file into its pixel layers, top layer first: the RGB image of each layer, its alpha (1 = opaque), its name and its position on the canvas. Groups and adjustment layers are skipped. A file without layers gives its flattened image as one layer. 8 and 16 bit RGB or grayscale files load; layer sizes can differ, so use the offsets to place them. |
| Save image | `graft.core@1.2/SaveImage` | Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. The prefix may use tokens: %date% or %date:yyyy-MM-dd%, %time%, %seed%, %model%, %lora%, %width%, %height%, %node:<title>.<input>% and %counter% (where the number goes; without it the number follows an underscore). PNG files embed the run manifest and the graph (iTXt chunks graft.manifest and graft.graph); with metadata graft+a1111 the settings also go into the A1111 'parameters' text (png chunk; EXIF comment in webp and jpeg, which carry no workflow). An alpha mask (1 = opaque) makes png and webp files transparent; jpeg cannot hold it and ignores it. png and tiff can be written with 16 bits per channel (bit_depth 16); dpi sets the print resolution (not webp or avif); icc_profile srgb tags the file with an sRGB profile; tiff and avif are also available (avif needs a Pillow build with AVIF). |
| Save image sequence | `graft.media@1.0/SaveImageSequence` | Write the frames as frame-numbered files <prefix>.<number>.<ext> in the output folder (the prefix may name sub-folders), numbered from start_number with padding digits. Unlike Save image the numbers are exactly the ones asked for, so a sequence loaded with Load image sequence can be written back with the same numbers (give first_number as start_number). Existing files are never replaced unless overwrite is on (in a folder set here, only files Graft wrote). png and tiff can hold 16 bits per channel; an alpha mask (1 = opaque) makes png, tiff and webp files transparent (jpeg ignores it). Give a Video instead of images to write its frames. |
| Save layers as PSD | `graft.utils@1.1/SaveLayersPSD` | Write a list of RGBA layers (for example from Qwen-Image-Layered decode) to a .psd file, one pixel layer each, top layer first, with the names you give. Pass the layers' alphas when the images carry only RGB. Offsets place layers of different sizes on the canvas; without them every layer sits at the top left. The canvas is the largest extent unless you set a size. Opens in Photoshop, Krita, GIMP, Affinity and Photopea. |
| Load SVG | `graft.media@1.0/LoadSVG` | Open an SVG file. It is checked to be well-formed SVG (entity declarations are refused); scripts are never run and nothing outside the file is loaded. |
| Save SVG | `graft.media@1.0/SaveSVG` | Write an SVG to `<prefix>_NNNNN.svg` in the output folder; a file that is not valid SVG is refused. |
| SVG from text | `graft.media@1.0/SVGFromText` | Make an SVG file of the first <svg>…</svg> in a text, as a language model writes it (code fences and prose around it are left out; the SVG namespace is added when it is missing). |
| SVG to PNG | `graft.std@1.0/SvgToPng` | Draws an SVG file into a PNG picture for the picture nodes. Width and height 0 take the drawing's size; give one and the other keeps its shape; give both and the drawing is centred in the picture. The background fills what the drawing leaves; empty keeps it transparent. Scripts are not run and nothing outside the file is loaded. |
| Load material | `graft.media@1.0/LoadMaterial` | Open a saved material: its `material.json`, with the maps beside it. |
| Make material | `graft.media@1.0/MakeMaterial` | Put a PBR material together from its maps. Only the base colour is needed: a map that is not given is flat, half rough (0.5), unoccluded, at the middle height and not metal. The other maps are resized to the base colour's size; a grey map is the mean of the picture's channels. |
| Save material | `graft.media@1.0/SaveMaterial` | Write a material to a folder `<prefix>_NNNNN` in the output folder: `_basecolor.png`, `_normal.png`, `_height.png` (16-bit), `_roughness.png`, `_ao.png`, `_metallic.png` when it has one, and `material.json` naming them and their conventions. |
| Split material | `graft.media@1.0/SplitMaterial` | The maps of a material as pictures (grey maps in all three channels; metallic is black where the material has none), its normal convention and its tiling. |
| Image to material (Tatami) | `graft.core@1.0/ImageToMaterialTatami` | Make the five maps of a PBR material from one picture of a surface, seen straight from above: base colour (without light and shadow), normal, height, roughness and ambient occlusion. Comfy Tatami's five LoRAs run on Qwen-Image-Edit 2509, one step each, at the picture's own size (made for 1024 to 2048 pixels). Tile keeps the maps seamless when the picture is; turn it off for a picture whose edges do not join. Put the maps together with Make material: the normal map is OpenGL (green points up). |

### Size

| Node | Type | What it does |
|---|---|---|
| Resolution preset | `graft.utils@1.0/ResolutionPreset` | Width and height for a model family from an aspect ratio and a size in megapixels (1 = 1024x1024 pixels), both sides rounded to the family's pixel multiple (8 for SD 1.5 and SDXL, 16 for the transformer families). Megapixels 0 uses the family's own size. Connect an image to `match input` to take its aspect ratio instead. `custom` family uses the multiple below. Feed the outputs to Empty latent's width and height. |

### Stylize

| Node | Type | What it does |
|---|---|---|
| ASCII art | `graft.core@1.0/AsciiArt` | Redraw the image in text characters: each cell takes the character whose weight matches the cell's brightness, drawn in the cell's own colour (`source`) or in white, green or amber on black. The character ramp runs from dark to bright; the image keeps its size. |
| Dissolve | `graft.core@1.0/Dissolve` | Transition from the first image to the second through random pixels (or blocks of `grain` pixels): at amount 0 the result is the first image, at 1 the second. `softness` widens the fade of each pixel. A second image of another size is resized to the first. |
| VHS | `graft.core@1.0/VHS` | A worn video-tape look: colour bleeding and a small colour offset (chroma runs in YIQ), softened luma, wobbling lines, a dragged tracking band at the bottom, scanlines, noise and bright dropout streaks. Every frame of a batch draws its own noise from the seed. GLSL shader has a lighter VHS look. |

### Transform

| Node | Type | What it does |
|---|---|---|
| Crop image | `graft.core@1.0/ImageCrop` | Cut a rectangle out of an image, losslessly. A box that runs past the edge is trimmed to the image; from center treats x and y as the centre of the box. A box with no pixels inside the image is an error. The optional mask is cut with the image; with no mask the mask output is all ones. |
| Flip | `graft.utils@1.0/Flip` | Mirror the image horizontally, vertically or both. |
| FLUX 3 reference image | `graft.flux2@1.0/Flux3ReferenceImage` | Size a picture as FLUX 3 takes a reference (diffusers' Flux3ImageProcessor, from BFL's pipeline). one: the only reference of an edit is kept whole: downscaled so its canvas fits under 4 megapixels, then reflect-padded to the 16-pixel grid; generate at the canvas size (width, height) and crop the decoded picture back with the crop outputs. several: each reference of a multi-reference edit is fitted under 1 megapixel and centre-cropped to the grid. Then VAE encode (FLUX.2 VAE for FLUX 3) and Reference latent. |
| Image concat | `graft.utils@1.0/ImageConcat` | Join a list of images into one, side by side (right) or stacked (down). `resize` scales every image to the first one's height (right) or width (down); `pad` keeps sizes and centres each image on the background. Spacing is the gap in pixels. |
| Image grid | `graft.utils@1.0/ImageGrid` | Lay a list of images out in rows of `columns`, left to right then top to bottom. Every cell has the size of the largest image; smaller ones are centred. The last row may be short (the rest is background). |
| Rotate | `graft.utils@1.0/Rotate` | Rotate counter-clockwise by an angle in degrees around the centre. The corners are filled black; expand grows the canvas so nothing is cut off. |
| Scale image | `graft.core@1.0/ImageScale` | Resize an image. Modes: to_size (width x height; a zero side keeps the aspect ratio), by_factor, fit_inside (largest size inside the box, aspect kept), fill_crop (covers the box and trims the overflow), longest_side and shortest_side (to size pixels) and megapixels. divisible_by rounds the result to a multiple (nearest, up or down). pad keeps the aspect ratio and letterboxes the picture to the exact size with a colour, the edge pixels or a mirror; pad_mask is 1 over the padding and x, y, content_width and content_height give the picture's box. Lanczos is exact (Pillow, in float); the other methods run on the device. The optional mask follows the same transform (padding is 0); with no mask the mask output is all ones. |
| Scale image for FLUX.1 Kontext | `graft.core@1.0/FluxKontextImageScale` | Scale an image to the Kontext training resolution closest to its aspect ratio (Lanczos), so the reference encodes at a size the model knows. |
| Sweep values | `graft.utils@1.0/SweepValues` | Turn two comma-separated lists of numbers (the x and y axis of a sweep) into the lists a Map node needs: one entry per grid cell, row by row (every y with every x). `x`/`y` are the values as decimals, `x int`/`y int` as whole numbers, and the labels (one per axis value) and the column count go to XY grid. Leave y empty for a single row. |
| Transform | `graft.utils@1.0/Transform` | Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) and translate on a same-size black canvas, in that order. |
| Move image | `graft.utils@1.0/Translate` | Move the image by (x_offset, y_offset) pixels on a same-size black canvas; what moves off the edge is cut. |
| XY grid | `graft.utils@1.1/XYGrid` | An image grid with a label above every column and beside every row, for comparing a sweep. `images` are read row by row; the column count is `columns`, or the number of x labels when `columns` is 0. With no y labels there is one label row only. An optional title sits on top. |
| Offset image | `graft.core@1.0/ImageOffset` | Move a picture sideways and down; what leaves at one edge comes back at the other. At 50 % the edges meet in the middle, where a seam of a texture that should tile is easy to see. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Tiled upscale | `graft.core@1.2/TiledUpscale` | Upscale an image and re-render it tile by tile at a low denoise (Ultimate-SD-Upscale style): each tile with its context goes through VAE encode, the sampler and VAE decode and is pasted back with a feathered mask. Seam fix modes re-render the tile boundaries afterwards: band (a strip along each seam), half_tile (tiles centred on the seams), half_tile_intersections (plus tiles on the crossings). Tile k uses seed + k. |
| Upscale with model | `graft.core@1.1/UpscaleWithModel` | Upscale an image with an upscaling model, in overlapping tiles blended across the overlap. A tile_size of 0 runs the whole image at once; an out-of-memory error halves the tile and retries. |

### SenseNova U1.6

| Node | Type | What it does |
|---|---|---|
| SenseNova edit | `graft.core@1.0/SenseNovaEdit` | Edit one picture, or make one from several, with an instruction, as the release does: each picture to at most 2048 x 2048 pixels (more than two share twice that), read through the model's vision embedding; the instruction may place them with <image> (else they come first, labelled Image-1:, Image-2:, ... when there are several). Guidance as released: cfg on the instruction and image_cfg on the pictures (4 and 1). The output keeps the first picture's aspect ratio at 2048 x 2048 pixels unless width and height are set. |
| SenseNova self-correct | `graft.core@1.0/SenseNovaSelfCorrect` | The release's self-correction: the model makes a first picture from the prompt (or takes the one given), writes a critique of it with its language head (thinking off, greedy), then makes the revision from the prompt and the first picture. Returns both pictures and the critique. Without a picture the size comes from the bucket and the aspect ratio (4m at 9:16 as released); with one, from that picture (about 2 megapixels). |
| SenseNova text to image | `graft.core@1.0/SenseNovaTextToImage` | A picture from a prompt with SenseNova U1.6, as the release makes it: its chat template and generation system message, thinking off, CFG against the empty prompt, the timestep shift and the noise scale of the picture's size, euler on the model's clean-picture prediction. Size by a pixel budget and an aspect ratio (4m at 9:16 as released) or exactly, 256x256 to 4096x4096 pixels in sides of 32. With a step LoRA (Load LoRA): its steps (8 or 4) and CFG 1. |

### Unlimited-SVG

| Node | Type | What it does |
|---|---|---|
| Image to SVG (Unlimited-SVG) | `graft.core@1.0/UnlimitedSVGImageToSVG` | Redraw a picture as an editable SVG with Unlimited-SVG. The picture is padded to a 2048 x 2048 square on grey (transparent parts, from the mask, become white) and the model writes the SVG, shown on the node as it grows; the first <svg>…</svg> comes out as text and as a file. Temperature 0 (the default) always writes the same SVG; the authors advise 0 to 0.3 for diagrams, charts and drawings that need exact detail, 0.5 to 0.8 for photos (it avoids repeating loops). An answer without a complete SVG (max_new_tokens reached) is an error; its text is saved in the outputs folder. |
| Load Unlimited-SVG | `graft.core@1.0/LoadUnlimitedSVG` | Load Baidu's Unlimited-SVG (MIT): the release's folder, its bf16 file with the index, config.json and tokenizer. The GGUF, MLX and fp8 copies made for other programs are refused. On a GPU it runs in bf16 (about 7 GB of card memory), on the processor in float32. |

## Mask

### General

| Node | Type | What it does |
|---|---|---|
| Feather mask | `graft.core@1.0/MaskFeather` | Soften the edge of a mask with a Gaussian blur; the radius is in pixels (sigma = radius / 2). |
| Filter masks | `graft.core@1.0/FilterMasks` | Keep some of a list of masks and put them in order. `min_area` and `max_area` are fractions of the image (a mask's pixels above 0.5); with labels, `keep_labels` keeps only the listed names and `drop_labels` removes them (comma separated, case-insensitive). `order` sorts by area (largest first), left to right, top to bottom or by score (highest first); `limit` keeps the first N (0 keeps all). Labels and scores are filtered with the masks. |
| Grow mask | `graft.core@1.0/MaskGrow` | Grow a mask by a number of pixels, or shrink it with a negative number. Tapered rounds the corners (an octagonal footprint); otherwise the footprint is a square. |
| Rectangle mask | `graft.core@1.0/RectangleMask` | A mask of the given size that is 1 inside a rectangle (fractions of the size, x, y from the top left) and 0 outside, with an optional soft edge in pixels: for regional prompts (Conditioning set mask) without painting a mask. |
| Split detections | `graft.detect@1.1/SplitDetections` | One mask per detected instance, as a list: ordered left to right, by area (largest first) or by score, keeping at most `limit` (0 keeps all). The list feeds per-item processing and counting. |

### Info

| Node | Type | What it does |
|---|---|---|
| Mask info | `graft.core@1.0/MaskInfo` | The width, height and batch size of a mask, as numbers to wire into other nodes. |

## Detail and Restore

### General

| Node | Type | What it does |
|---|---|---|
| Detail pass | `graft.core@1.2/DetailPass` | Redraw each region of a mask list at a higher resolution and paste it back: filter and order the masks, cut a padded crop around each, re-render it with the given model, conditioning and denoise (image to image, no masked denoise), then blend it back with a feathered mask. Takes the masks of Split detections, SAM and SAM 3. |
| Face detailer | `graft.detect@1.3/FaceDetailer` | Find every face, redraw each one at a higher resolution with an inpainting pass and paste it back. Ships with the detect plugin as the FaceDetailer node. |

### Crop and Stitch

| Node | Type | What it does |
|---|---|---|
| Crop to mask | `graft.core@1.0/CropToMask` | Cut the part of the image around a mask (its bounding box plus padding, widened to a square where the image allows) and resize it so its long side is the target side, each side a multiple of `multiple_of`. Returns the crop, the mask cut the same way and the crop region for StitchCrops. An empty mask is an error. |
| Stitch crops | `graft.core@1.0/StitchCrops` | Paste processed crops back into the base image, each resized to the region it was cut from and blended with its mask softened by `feather` pixels. The three lists pair up by position; an empty list leaves the base unchanged. |

### Detect and Segment

| Node | Type | What it does |
|---|---|---|
| Detect objects (YOLO) | `graft.detect@1.1/Detect` | Find objects with an ultralytics detector (box or segmentation model). Returns every instance above the score threshold as detections and the union of their masks (filled boxes for a box detector). `labels` keeps only the listed classes (comma separated names). A .pt file may hold weights and ultralytics network layers; one that holds anything else is refused. |
| Remove background | `graft.detect@1.0/RemoveBackground` | Cut the subject out of a picture with BiRefNet. `mask` mode gives a hard mask (probability above `threshold`); `matte` mode keeps the soft alpha, with hair-level detail from the matting and high-resolution files. The Mask is the alpha channel: feed it to Save Image's alpha input for a transparent PNG. With `refine_foreground` the Image output has the colours of the old background taken out of the edges (straight, not premultiplied); otherwise it is the input picture. Use `resolution` 1024 for the general and matting files and 2048 for the high-resolution file. |
| SAM 3 segment | `graft.detect@1.0/Sam3Segment` | Segment Anything 3: find every instance that matches a text prompt, exemplar boxes, or both, with one mask each. Points keep or drop instances (a positive point keeps the instances it lands on, a negative point drops them); with points alone the detector looks for objects and the points choose. `exemplar` takes detections (from Detect or an earlier SAM 3 run) as positive boxes. Scores are the box score times the model's presence score. |
| SAM 3 track video | `graft.detect@1.1/Sam3TrackVideo` | Follow objects through a clip. The objects are found on `prompt_frame` from a text prompt, exemplar boxes, points or given masks; the clip is then walked forward to the last frame and backward to the first, matching each object to the detection that overlaps its previous mask most. An object with no match on a frame has an empty mask there. Detections per frame carry the object number as their class. Tracking is by detection, so it needs SAM 3 to see the object on every frame. |
| SAM segment | `graft.detect@1.0/SamSegment` | Refine detections with Segment Anything: every box (plus a point at its centre) becomes the prompt of one mask. Without a SAM file the detections pass through unchanged. `mask_threshold` is the logit above which a pixel belongs to the mask. |

## Control

### Pose

| Node | Type | What it does |
|---|---|---|
| Pose editor | `graft.control@1.0/PoseEditor` | Body poses as OpenPose keypoints, edited in the pose editor: drag joints over the background image, add, remove and mirror people, or load OpenPose JSON. While the pose is empty the linked keypoints (for example from OpenPose (DWPose)) pass through, and after a run the editor opens on them. |
| Render pose | `graft.control@1.0/RenderPose` | Draw OpenPose keypoints as a control map for OpenPose ControlNets: coloured body limbs, hands and face points on black. A batch of keypoints gives a batch of maps. |

### Preprocessors

| Node | Type | What it does |
|---|---|---|
| Canny edges | `graft.control@1.0/Canny` | Canny edge map for ControlNets: white edges on black, same size as the input. Resolution is the short side the detector runs at (0 = input size); the map is resized back to the input size. Runs on the CPU. |
| Depth map (Depth Anything V2) | `graft.control@1.0/DepthMap` | Depth Anything V2 depth map for ControlNets: relative inverse depth normalised to 0..1 per image, near = white. Takes the annotator in Hugging Face layout. |
| Depth map (Depth Anything 3) | `graft.control@1.1/DepthMapDA3` | Depth Anything 3 depth map for ControlNets and depth-aware nodes: true depth turned into a map normalised to 0..1 per image (near = white by default), plus a confidence map. Takes the model.safetensors of DA3-SMALL, DA3-LARGE or DA3MONO-LARGE; sky in the mono variants is drawn as the farthest depth. For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is not settled. |
| Line art | `graft.control@1.0/Lineart` | Line art map for ControlNets from a line-art generator (realistic or coarse weights). White lines on black unless invert is off. The weights are a safetensors file or a pickle that holds only weights. |
| Line art (anime) | `graft.control@1.0/LineartAnime` | Clean line art from an illustration or anime picture for line-art ControlNets, white lines on black unless invert is off. Uses the Anime2Sketch generator; the weights are a safetensors file or a pickle that holds only weights. |
| Line segments (M-LSD) | `graft.control@1.0/MLSD` | Straight line segment map for the MLSD ControlNet (rooms, buildings, furniture): white lines on black, from the M-LSD large network. Raise score_thr or dist_thr to keep fewer, longer lines. |
| Normal map | `graft.control@1.0/NormalMap` | Normal map from a depth map (the output of a depth preprocessor, near = white): Sobel slopes of the depth drawn as colours, by default those the normal-map ControlNets read. Strength scales the relief. Runs on the CPU. |
| OpenPose (DWPose) | `graft.control@1.0/OpenPose` | Whole-body pose map for ControlNets: DWPose keypoints drawn in the OpenPose colours (body, hands, face). Also returns the keypoints as OpenPose JSON. Runs on onnxruntime: the CPU unless its CUDA provider is installed. |
| Preprocessor | `graft.control@1.0/Preprocessor` | Every control preprocessor behind one mode switch: canny, depth, lineart, lineart_anime, openpose, softedge, tile, normal, scribble, mlsd, seg. Each mode runs with its node's defaults; weights go in model (openpose also pose_model). Use the single nodes for their other settings. |
| Scribble | `graft.control@1.0/Scribble` | Scribble map for ControlNets: white strokes on black. hed and pidinet use soft-edge weights (HED or PiDiNet) and the reference non-maximum suppression; xdog needs no weights. Thin keeps one-pixel lines. |
| Segmentation (ADE20K) | `graft.control@1.0/Segmentation` | Semantic segmentation map for segmentation ControlNets: each pixel drawn in the colour of its ADE20K class. Needs UperNet ConvNeXt weights in Hugging Face layout (config.json next to the weights). |
| Soft edges (HED) | `graft.control@1.0/SoftEdge` | HED soft edge map for ControlNets, white edges on black. Safe mode quantises and blurs the edges like the reference preprocessor. The weights are a safetensors file or a pickle that holds only weights. |
| Tile resample | `graft.control@1.0/TileResample` | The control image of a tile ControlNet: the image scaled down by `downscale` and back up, then blurred by `blur` (sigma in pixels at the working resolution). With the defaults the map is the image itself. Runs on the CPU. |

## Video

### Effects

| Node | Type | What it does |
|---|---|---|
| GLSL shader (video) | `graft.utils@1.1/GLSLShaderVideo` | Run a GLSL fragment shader over each frame of a Video value: a bundled look (VHS, film grain, chromatic aberration) or your own code; time and frame follow the video's frame rate. The audio and frame rate are kept. Runs headless on OpenGL 3.3; a shader that does not compile passes the video through and shows the compile log on the node. |

### General

| Node | Type | What it does |
|---|---|---|
| Change video speed | `graft.media@1.0/ChangeVideoSpeed` | Play a video faster (above 1) or slower (below 1) at the same frame rate: frames are dropped or repeated, or blended with smooth_slow for slow motion. Audio is resampled with the picture (its pitch follows) or dropped. |
| Concat videos | `graft.media@1.0/ConcatVideos` | Join clips one after another at the first clip's size and frame rate (other clips are resampled to that rate and fitted to the size: contain letterboxes, cover crops, stretch distorts). crossfade_frames dissolves each join over that many frames (the clips overlap, so the result is shorter by that much per join); the audio cross-fades with it and a clip without audio counts as silence. |
| Crop and pad video | `graft.media@1.0/CropPadVideo` | Cut pixels off the sides of every frame (crop), then add a border of a colour (pad). Both are in pixels per side. |
| Export timeline | `graft.media@1.0/ExportTimeline` | Write the clips, in order, as an editing timeline for an editor: OpenTimelineIO (.otio, JSON) and/or a CMX 3600 EDL (.edl). One video track; a clip loaded from a file points at that file by name (put the files next to the timeline), other clips are listed without media. transition_frames adds a dissolve at each cut (centred on the cut in OTIO, starting at it in the EDL). Timecode is non-drop, at the first clip's frame rate (29.97 counts as 30); the EDL starts at 01:00:00:00. |
| Frame guide | `graft.core@1.0/FrameGuide` | Add a guide to a list for a video model: a picture (or several consecutive frames) at a frame of the clip. Keyframe: the clip passes through it there (frame 0 = first frame, -1 = last frame). Reference: an identity or style picture, not a frame of the clip. Control: a control frame (pose, depth) at that frame. |
| Interpolate frames | `graft.media@1.0/InterpolateFrames` | Add in-between frames to a video with RIFE (4.25, 4.26, heavy and lite files) or FILM; the network is read from the file. The multiplier (2 = one new frame between each pair) or a target frame rate sets the new rate, which Save video writes. A cut between two shots (a large change between neighbours, see scene_change_threshold) repeats the nearer frame instead of blending. Audio passes through unchanged. |
| Join video chunks | `graft.media@1.0/JoinVideoChunks` | Concatenate every chunk of a job, in order and without re-encoding, into <prefix>_NNNNN in the output folder, with the source video's sound for the same time range (or the audio file given, or none). Wire the Map's file list into chunks so it runs after them. A chunk that is not finished (it failed, or the run was stopped) is named in the error; run the graph again and only the missing chunks are made. |
| Load video | `graft.media@1.1/LoadVideoClip` | Open a video file as a Video value: frames [frames, height, width, 3] in 0..1, the frame rate, and the matching audio when the file has any. Range, every nth frame and resize are applied while decoding. Mode lazy (the default) keeps the frames in the file until a node reads them, so a clip of any length loads at once: Save video and Preview video stream it with bounded memory, and Split video into chunks cuts it for a Map. Mode memory decodes the range here (it must fit the memory budget). |
| Overlay video | `graft.media@1.0/OverlayVideo` | Lay a video or an image over a base video at a pixel position (from the top-left), optionally scaled, with an opacity, a blend mode and an optional mask (1 = opaque). start_frame sets the base frame it appears on; a still overlay stays on to the end, a video overlay plays once (or loops). The base audio is kept. Give the overlay as a video or as an image. For single pictures, use Paste image. |
| Read video timecode | `graft.media@1.0/ReadVideoTimecode` | Read the start timecode and the reel name stored in a video file (QuickTime timecode track or timecode / reel_name tags). Both are empty when the file has none; start_frame is the timecode as a frame count at the file's frame rate. |
| Remux video | `graft.media@1.0/RemuxVideo` | Copy a video file into another container (mp4, mov, mkv, webm) without re-encoding the picture: no quality loss and fast. The source sound is copied, dropped, or replaced by an audio file (encoded to AAC, Opus for webm). A start or duration cuts at the keyframe before it. A codec the container cannot hold is refused; use Save video to re-encode. |
| Resample frame rate | `graft.core@1.0/ResampleFps` | Change a clip's frame rate by dropping or repeating frames (no interpolation; Interpolate frames makes new ones). The duration stays the same; the audio is kept and fitted to the new frame count. |
| Reverse video | `graft.media@1.0/ReverseVideo` | Play a video backwards; the audio is reversed with it. |
| Save video chunk | `graft.media@1.0/SaveVideoChunk` | Write one processed chunk of Split video into chunks into its job folder (inside the Map): the overlap frames are dropped (scaled when the processing changed the frame count), the segment is encoded without sound and marked finished once it is complete, so a later run skips it. All chunks of a job must use one format and codec, because Join video chunks copies them without re-encoding. |
| Save video | `graft.media@1.0/SaveVideoClip` | Encode a Video value to `<prefix>_NNNNN` as mp4, webm, gif, webp, apng or ProRes in the output folder, with its audio track when the format carries one. fps 0 writes the clip's own rate. A video still in its file (Load video in mode lazy) is streamed: decoded and encoded block by block, so its length is not limited by memory (ping_pong needs every frame in memory). |
| Set video timecode | `graft.media@1.0/SetVideoTimecode` | Write a start timecode and a reel name into a copy of a video file without re-encoding (the streams are copied). mp4 and mov get a QuickTime timecode track that editors and EDL tools read (a reel name needs QuickTime, so an mp4 with a reel name is written as .mov); other containers get the tags. An empty field keeps what the file already has. Output: <prefix>_NNNNN.<same extension>. |
| Split scenes | `graft.media@1.0/SplitScenes` | Cut a video into its shots. A cut is a jump between neighbouring frames (mean difference of 64x64 thumbnails, 0..1) above the threshold; scenes shorter than min_scene_frames are not split off. Gives the scenes as a list (feed it to Concat videos or Export timeline), the first frame of each scene and the count. Audio is cut with the picture. |
| Split video into chunks | `graft.media@1.0/SplitVideoChunks` | Cut a video into chunks of chunk_frames frames for a Map: each chunk is a Video of its own whose frames are read from the file only when the chunk is processed, so a clip of any length goes through the graph with the memory of one chunk. Overlap leads each chunk in with that many frames of the one before (context for temporal models; Save video chunk drops them). The job folder <outputs>/<job>-chunks keeps the plan and the finished chunks; with resume on, the chunks already saved are left out of the lists, so a stopped run carries on where it ended. Change the processing and the finished chunks stay as they were: turn resume off once (or use another job name) to redo them. |
| Timecode | `graft.media@1.0/Timecode` | Convert between a frame count and an SMPTE timecode at a frame rate. mode frame_to_timecode writes the timecode of `frame` (offset adds a start timecode, for example 01:00:00:00); timecode_to_frame reads `timecode` back into a frame count. Drop-frame (hh:mm:ss;ff) is for 29.97 and 59.94 fps and is chosen with drop_frame, or by a ';' in the text when reading. |
| Trim video | `graft.media@1.0/TrimVideo` | Keep a part of a video: from start to end, in frames or in seconds (end 0 = to the end of the clip). Audio is cut to the same span. |
| Video frames | `graft.core@1.0/VideoFrames` | The frames of a Video value as an image batch, with its frame rate, frame count and audio. A clip without audio gives silence of the clip's length (has audio is then off). |
| Video from frames | `graft.core@1.0/VideoFromFrames` | Make a Video value from an image batch (one frame per image) at the given frame rate, with optional audio. The audio is cut or padded with silence to the clip's length by sample count (its own sample rate is kept). |
| Video length | `graft.core@1.0/VideoLength` | Frame count for a duration (or a frame count) rounded to a video family's frames rule (Wan 4n+1, LTX 8n+1, H3 17n+5), with the latent frames it makes and its length in seconds. |

### Loxi-Edit

| Node | Type | What it does |
|---|---|---|
| Loxi-Edit replace character | `graft.core@1.0/LoxiEditReplaceCharacter` | Replace the performer of a driving video with the character of a reference picture (a person, an anime character or an animal), keeping the motion, the expressions and the scene. The video goes through in chunks of four frames (the first five), each in four steps of the two experts; the frames are scaled to cover width x height and cut in the middle, the picture is scaled to fit and padded with white. The result has the driving video's frame rate and its sound, and 1 + 4 k of its frames. Takes the Wan 2.1 VAE (Load VAE, family wan21); no prompt. |

### LTX

| Node | Type | What it does |
|---|---|---|
| LTX DFR pass | `graft.ltx@1.0/LTXDFRSample` | One DFR pass of LTX-2.5 distilled (the keyframe canvas): the clip is padded to whole segments of 3 or 4 latent frames and the model generates one extra single-frame keyframe at every segment border along with the video (mode slots), or re-denoises a canvas with the keyframes of the previous pass pinned at keyframe_strength (mode pinned, the spatial epilogue). Without keyframes it starts the canvas (stage 1, usually at half size); with the keyframes of a pass it continues it (stage 2 after LTX DFR upscale, seeded from the latent). frame_tiles > 0 tiles the network call (height and width in two, time in frame_tiles cut on the keyframe seams) and blends the predictions every step. freeze_audio keeps the audio as it is while the video still listens to it. Frame guides in the prompt (LTX frame guides at this size) are honoured; reference is an IC-LoRA reference video (the stage-1 latent at a fraction of this size). The output keeps the padded canvas: LTX DFR trim before decoding. |
| LTX DFR temporal refine | `graft.ltx@1.0/LTXDFRTemporalRefine` | One temporal round of DFR: the temporal latent upscaler doubles the canvas in time (and the frame rate), then the canvas is denoised in tiles cut on the keyframe seams (2, 4, ... tiles in rounds 1, 2, ...): each tile holds its seam keyframes at 0.95, generates a new keyframe in the middle of every segment and listens to its window of the stage-1 audio, which stays as it is; ancestral Euler with eta 0.5 on 0.975, 0.909375, 0.725, 0.421875. The tiles are stitched on the seams and the keyframes merged. Run it once per doubling. |
| LTX DFR trim | `graft.ltx@1.0/LTXDFRTrim` | Cut a DFR canvas back to the requested length (the canvas is padded to whole keyframe segments, and doubles with every temporal round): the video to the frames asked for, the audio to the same duration. Then Split audio-video latent and decode. |
| LTX DFR upscale | `graft.ltx@1.0/LTXDFRUpscale` | Double a DFR canvas in space with the spatial latent upscaler, keyframes included: upscale passes every keyframe through the upscaler on its own (before stage 2); rebuild decodes each keyframe to a picture, enlarges it 2x (Lanczos) and encodes it again (before the spatial epilogue, whose keyframes are finished frames pinned clean). The audio is kept. |
| LTX latent upscale | `graft.ltx@1.1/LTXLatentUpscale` | Double an LTX-2.5 video latent with a latent upscaler: the spatial upscaler doubles height and width (run the second sampling stage at 2x), the temporal one doubles the frames. The latent is denormalised with the VAE's statistics, upscaled and normalised again, so give the VAE the latent came from. A joint audio-video latent keeps its audio part. |

### Parallax

| Node | Type | What it does |
|---|---|---|
| Parallax | `graft.utils@1.0/Parallax` | Turns a still and its depth map into a camera move (dolly, truck, pedestal or orbit) with real parallax: near things shift more than far ones. The background that a move uncovers is continued from what is around it. A move larger than the picture and its depth support is made smaller, and the log says so. The camera path comes out as JSON. Gives an image batch. |
| Parallax (video) | `graft.utils@1.0/ParallaxVideo` | Turns a still and its depth map into a camera move (dolly, truck, pedestal or orbit) with real parallax: near things shift more than far ones. The background that a move uncovers is continued from what is around it. A move larger than the picture and its depth support is made smaller, and the log says so. The camera path comes out as JSON. Gives a Video. |

### Reframe

| Node | Type | What it does |
|---|---|---|
| Reframe | `graft.utils@1.0/Reframe` | Crop a batch of frames to 9:16, 4:5, 1:1 (or 16:9, 3:4) with a window that follows a subject: pass the SAM 3 or person-detection masks, one per frame. The window path is smoothed over time (and can be speed-limited) and stays inside the frame. The crop windows come out as JSON. |
| Reframe (video) | `graft.utils@1.0/ReframeVideo` | Crop a Video to 9:16, 4:5, 1:1 (or 16:9, 3:4) with a window that follows a subject: pass the SAM 3 or person-detection masks, one per frame. The window path is smoothed over time (and can be speed-limited) and stays inside the frame. The frame rate and audio are kept. The crop windows come out as JSON. |

### Subtitles

| Node | Type | What it does |
|---|---|---|
| Add soft subtitles | `graft.media@1.0/MuxSubtitles` | Add the cues to a video file as a selectable subtitle track (soft subtitles). Picture and sound are copied without re-encoding. mp4 stores them as mov_text, mkv as SRT, webm as WebVTT; auto keeps the source's container (mp4/mov -> mp4, webm -> webm, anything else -> mkv). Subtitle tracks the source already has are dropped. Use the burn-in node for subtitles drawn into the picture. |
| Load subtitles | `graft.media@1.0/LoadSubtitles` | Read an SRT or WebVTT file into cues. The cues output is the JSON string subtitle nodes pass around; text is every cue one after another; segments, starts and ends hold one entry per cue, so a Map node can run a subgraph on each cue. offset moves every time by that many seconds. |
| Save subtitles | `graft.media@1.0/SaveSubtitles` | Write cues to <prefix>_NNNNN.srt or .vtt in the output folder. |

### Text and Titles

| Node | Type | What it does |
|---|---|---|
| Add lower third | `graft.media@1.0/AddLowerThird` | Burn a name plate into a video: a name line over a smaller role line on a translucent panel with an accent bar, sliding in from the left over slide seconds and out again at the end of its time. Shown from start for duration seconds (0 = to the end). |
| Add title | `graft.media@1.0/AddTitle` | Burn a title into a video from start to end (seconds; end 0 = to the end) with fade in and out. The text is drawn at the anchor with the chosen font, colour, outline, shadow and optional box. Size and margin are percentages of the frame height, so a style works at any resolution. Audio and frame rate are kept. |
| Burn subtitles | `graft.media@1.0/BurnSubtitles` | Draw subtitles into the frames. Give an SRT or WebVTT file, or paste SRT / WebVTT text or a JSON list of {start, end, text} cues (seconds); offset shifts every cue (seconds, negative = earlier). Cues are drawn at the anchor with the chosen font, outline and box; size and margin are percentages of the frame height. Audio is kept. |
| List fonts | `graft.media@1.0/ListFonts` | The font names the text nodes accept: the bundled Inter faces and every font file in fonts_folder. |
| Text image | `graft.media@1.0/TextImage` | Draw text onto a canvas of the given size: a transparent one (the mask is the text's alpha) or on a background colour. Connect the image and mask to Overlay video to place a title yourself. |

## Audio

### Edit

| Node | Type | What it does |
|---|---|---|
| Concat audio | `graft.media@1.0/Concat` | Play the clips one after another, optionally overlapping each junction with a crossfade (the total is shorter by the overlaps). Clips are brought to the first one's sample rate. |
| Crossfade audio | `graft.media@1.0/Crossfade` | A, then B, with the end of A fading into the start of B over the given seconds (clamped to the shorter clip). |
| Fade audio | `graft.media@1.0/Fade` | Fade the start in and the end out (seconds; clamped to the clip length). |
| Fit audio length | `graft.media@1.0/FitLength` | Make the clip exactly this long: cut what is over and pad silence where it is short. The align choice says which side is cut or padded. |
| Audio gain | `graft.media@1.0/Gain` | Change the level by a number of decibels. |
| Join audio channels | `graft.media@1.0/JoinChannels` | Two clips become the left and right channel of one stereo clip (each is averaged to mono first; the shorter is padded with silence). |
| Measure loudness | `graft.media@1.0/MeasureLoudness` | Integrated loudness (LUFS), sample peak and true peak (dB) of audio. Needs at least 0.4 s. |
| Mix audio | `graft.media@1.0/Mix` | Play A and B together: B starts at its offset and each has its own gain in dB. The result is as long as the later end; with prevent clip, a sum above full scale is scaled down. |
| Mix audio list | `graft.media@1.0/MixList` | Play a list of clips together. Every clip gets the same gain; clip n starts n times the stagger after the first. |
| Normalize audio | `graft.media@1.0/Normalize` | Scale to a peak level (dBFS) or an integrated loudness (LUFS, ITU-R BS.1770-4). In LUFS mode the gain is lowered when the true peak would pass the ceiling. Silence is passed on unchanged. |
| Pad audio | `graft.media@1.0/Pad` | Add silence before and after. |
| Place audio at | `graft.media@1.0/PlaceAt` | Put the clip on a silent track at the offset (seconds). Length 0 makes the track just long enough; a set length cuts whatever falls past it. |
| Resample audio | `graft.media@1.0/Resample` | Change the sample rate (polyphase Kaiser filter); the length in seconds stays the same. |
| Split audio channels | `graft.media@1.0/SplitChannels` | The left and right channel of a stereo clip as two mono clips (a mono clip gives the same clip twice). |
| Audio to mono | `graft.media@1.0/ToMono` | Average all channels into one. |
| Audio to stereo | `graft.media@1.0/ToStereo` | Copy a mono clip to left and right; a clip with more than two channels keeps its first two. |
| Trim audio | `graft.media@1.1/TrimAudio` | Keep the part between start and end (seconds); end 0 = to the end. |

### General

| Node | Type | What it does |
|---|---|---|
| Audio from file | `graft.media@1.0/AudioFromFile` | Load audio for a path that arrives as text or a file: an optional time range, a target sample rate and a mono or stereo layout, with the rate, channels and length as outputs. To pick a file by hand, use Load audio. |
| Audio info | `graft.media@1.0/AudioInfo` | Sample rate, channels, length and the peak level of audio. |
| Encode audio | `graft.media@1.0/EncodeAudio` | Encode an Audio value to FLAC, WAV, MP3, Opus or Ogg Vorbis in the temp folder, with the prompt, lyrics and workflow written as tags (Vorbis comments, or ID3 in MP3). The file goes on to a node that takes an audio file, such as Remux video. |
| Load audio | `graft.media@1.0/LoadAudioClip` | Decode an audio file (or the sound of a video file) into an Audio value: float32 samples [1, channels, samples] in -1..1 at the file's sample rate, or at the rate given. The time range is applied while decoding. |
| Save audio | `graft.media@1.1/SaveAudioClip` | Encode an Audio value to `<prefix>_NNNNN.<ext>` in the output folder (FLAC and WAV lossless, MP3 and Opus by quality). |

### Latent

| Node | Type | What it does |
|---|---|---|
| Audio latent mask | `graft.media@1.1/AudioLatentMask` | Mark a time range of an audio latent to be regenerated (1) and keep the rest (0): sets the latent's noise mask from start and end seconds (end 0 = to the end). Needs the latent's frame rate: the sample rate of its family, or the custom rate. |
| Empty audio latent | `graft.media@1.1/EmptyAudioLatent` | A zero audio latent of a model family for this many seconds (the sampler adds the noise). Frames per second and the latent layout come from the family. |
| Latent frames to seconds | `graft.media@1.0/LatentFramesToSeconds` | The seconds of audio that a number of latent frames of a model family cover. |
| Seconds to latent frames | `graft.media@1.0/SecondsToLatentFrames` | How many latent frames a model family uses for this many seconds of audio (a family's latent rate is fixed by its autoencoder). |
| VAE decode audio | `graft.media@1.0/VAEDecodeAudio` | Decode an audio latent into audio with an audio VAE (the family's decoder and vocoder, picked by the VAE). |
| VAE encode audio | `graft.media@1.0/VAEEncodeAudio` | Encode audio into a latent with an audio VAE. The audio is resampled to the VAE's sample rate and, where the VAE needs it, made mono or stereo. |

### Speech

| Node | Type | What it does |
|---|---|---|
| Chatterbox speak | `graft.tts@1.0/ChatterboxSpeak` | Speak text with Chatterbox (24 kHz), cloning the voice of a short reference clip. The folder decides the model: English (exaggeration and cfg_weight steer emotion and pacing), Turbo (350M, fast, paralinguistic tags in the text: [laugh], [chuckle], [cough] ...; needs a reference over 5 s; ignores exaggeration, cfg_weight and min_p) and multilingual V3 (23 languages, pick language). Without a reference the model's built-in voice is used. Long text is spoken in pieces at sentence ends. Every clip carries Perth's inaudible watermark, as upstream does; turn watermark off to leave it out. Runs offline. |
| Kokoro speak | `graft.tts@1.0/KokoroSpeak` | Speak text with Kokoro-82M (24 kHz, English voices). `voice` is one preset (af_heart, bm_george, ...) or a blend (af_heart:0.7,af_bella:0.3; American and British voices are not mixed). `speed` stretches speech; a new line starts a new piece, `pause` seconds of silence go between pieces. Markup [word](/phonemes/) sets a pronunciation. The phonemes that were spoken come out as text. Runs offline. |
| Perth watermark detect | `graft.tts@1.0/PerthDetect` | Read Perth's watermark score of a clip (the detector Chatterbox's watermark is made for): about 1 when the clip carries the watermark, about 0 when it does not. Speech only; heavy re-encoding or editing lowers the score. |
| Qwen3-TTS speak | `graft.tts@1.0/Qwen3TTSSpeak` | Speak text with Qwen3-TTS (24 kHz, 12.5 Hz speech tokens, 10 languages). The folder decides the mode: Base clones the voice of a reference clip (3 s or more; with reference_text the model continues the clip, with x_vector_only it keeps only the speaker's timbre), CustomVoice speaks as one of 9 built-in speakers (the 1.7B model also takes an instruct line for style and emotion), VoiceDesign invents a voice from the description in instruct. The speech appears in the Audio preview as it is made (stream). Runs offline. |
| Whisper speech to text | `graft.tts@1.0/WhisperTranscribe` | Transcribe speech with Whisper (large-v3-turbo files). Timestamps: segment gives Whisper's own segments, word times every word and groups the words into cues (a cue ends at a sentence end, at a pause over one second or at max_chars). cues is the JSON string the subtitle nodes read (Save subtitles, Add soft subtitles); segments, starts and ends hold one entry per cue for a Map node. Language auto detects it per 30 s window; translate renders speech in another language as English (the turbo model was not trained for it; use the full large-v3 files for translation). Runs offline. |
| Cohere align text | `graft.tts@1.0/CohereAlignText` | Time a text you already have against its audio with Cohere Transcribe's alignment heads: every word gets a start and an end (10 ms steps), grouped into cues like the speech to text node. Words the audio does not reach, or that cannot be timed, are listed in unaligned (the text may not match the audio). Works on long audio. Language auto guesses Chinese and Japanese by script (their text is timed piece by piece, not word by word). Runs offline. |
| Cohere speech to text | `graft.tts@1.0/CohereTranscribe` | Transcribe speech with Cohere Transcribe 2.0 or its Nano (14 languages: Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese, Chinese). Language auto detects it per piece of audio (under 4 s of audio, name the language instead). Mode verbatim keeps fillers and repetitions, clean removes them. Timestamps word times every word with the model's own alignment heads and groups the words into cues (a cue ends at a sentence end, at a pause over one second or at max_chars); none gives one cue per piece of audio of 14 to 30 s. Outputs are the Whisper node's: cues is the JSON string the subtitle nodes read; segments, starts and ends hold one entry per cue for a Map node. Runs offline. |
| VoxCPM2 speak | `graft.tts@1.0/VoxCPM2Speak` | Speak text with VoxCPM2 (48 kHz, 30 languages and Chinese dialects, no language setting needed). With nothing else wired it speaks in a voice of its own; a voice description ("a young woman, gentle and sweet voice") designs one. A reference clip clones its voice, and the description then steers the style ("slightly faster, cheerful tone"). With the clip's transcript in reference_text the model continues the clip: the closest clone. The speech appears in the Audio preview as it is made (stream). Runs offline. |
| OmniVoice speak | `graft.tts@1.0/OmniVoiceSpeak` | Speak text with OmniVoice, which knows more than 600 languages. With nothing else wired it picks a voice that fits; voice attributes ("female, young adult, british accent") design one. A reference clip with its transcript clones its voice. Marks such as [laughter] or [sigh] in the text are spoken as sounds; pinyin with tone digits (ZHE2 SHI4) and CMU phonemes in brackets ([B EY1 S]) fix a pronunciation. The weights are for non-commercial use (CC-BY-NC). Runs offline. |

### Stems

| Node | Type | What it does |
|---|---|---|
| Recombine stems | `graft.stems@1.0/Recombine` | Mix separated stems back together, each with its own gain in dB (-96 mutes it). Stems that are not connected are left out. With prevent clip a sum above full scale is scaled down as a whole. |
| Separate stems (Demucs) | `graft.stems@1.0/DemucsStems` | Split a track into drums, bass, other and vocals with Demucs v4 (htdemucs; htdemucs_ft when its four files sit in one folder), or into six with htdemucs_6s, which also fills guitar and piano. With a four-source model guitar and piano are silent. Outputs are 44.1 kHz stereo. Checkpoints are read without importing the demucs package. Runs offline. |
| Separate stems (RoFormer) | `graft.stems@1.1/SeparateStems` | Split a track into one stem and the rest with a BS-RoFormer or Mel-Band RoFormer checkpoint (architecture read from the file; a vocals model gives vocals and the instrumental). Works at 44.1 kHz in overlapping chunks; the outputs are 44.1 kHz stereo (a mono checkpoint runs on each channel by itself). Settings the file cannot tell (STFT hop, chunk length) come from the architecture's defaults or a YAML with the same name next to the weights. Runs offline. |

### Sound for video

| Node | Type | What it does |
|---|---|---|
| MMAudio (sound for video) | `graft.mmaudio@1.1/MMAudio` | Make a soundtrack for a video clip that follows what happens on screen, guided by a text prompt. The clip is read at 8 frames per second by CLIP (what is shown) and at 25 by a Synchformer (when things happen); the model writes up to 8 seconds of mono audio (16 kHz or 44.1 kHz, as the chosen model is). The video output is the input clip with the new audio under it, replacing any audio it had; the audio output is the sound alone. The model file needs its four companion files in the same folder (audio VAE, vocoder, Synchformer, DFN5B CLIP). Runs offline; every file is read without running pickled code. |

## Music

### General

| Node | Type | What it does |
|---|---|---|
| Format lyrics | `graft.music@1.0/FormatLyrics` | Lyrics with section tags ([Verse], [Chorus], ...) on their own lines, rewritten for a music model: blank lines between sections, line breaks kept, tags in the model's form; empty lyrics become [Instrumental] for ACE-Step. |
| Build music caption | `graft.music@1.0/MusicCaption` | A structured music caption (genre, BPM, key, vocals, mood, ...) in the layout a music model reads, plus its BPM, key, time signature, language and duration as separate values for the model's metas inputs. |

### ACE Flash

| Node | Type | What it does |
|---|---|---|
| ACE Flash check score | `graft.music@1.0/AceFlashCheckScore` | Check an ABC score the way ACE Flash reads it: a K: header, complete bars (an unfinished last bar is cut), balanced chord quotes; outputs the score as the model will follow it and its key, metre and tempo. |
| ACE Flash generate | `graft.music@1.0/AceFlashGenerate` | A whole song with ACE Music V1 Flash (up to 10 minutes of 48 kHz stereo). The language model writes a plan (tempo, key, metre, length), an optional ABC score, then 25 music tokens per second; the DiT and the decoder render 30.72 s windows as soon as their tokens exist and the preview plays them while the rest is written. A score on the score input is followed instead of writing one (an edited score, or a cover's). |
| ACE Flash render | `graft.music@1.0/AceFlashRender` | Render a song's music tokens again with the DiT and the decoder (another seed, sampler or number of steps), without the language model. |
| Load ACE Flash audio decoder | `graft.music@1.1/LoadAceFlashDecoder` | Load the ACE Music V1 Flash audio decoder (decoder/weights.safetensors): latents to 48 kHz stereo through a predicted spectrum and an inverse STFT. |
| Load ACE Flash language model | `graft.music@1.1/LoadAceFlashLM` | Load an ACE Music V1 Flash language-model folder: lm (bf16), lm-int8, lm-int4 (group 32), lm-fp8 or lm-mxfp8, with its tokenizer and loop weights. Loop depth: how many times the 8 core layers run per token (2 as upstream; the model was trained at 1, 2 and 3). |

### ACE-Step

| Node | Type | What it does |
|---|---|---|
| ACE-Step audio to codes | `graft.music@1.0/AceStepAudioToCodes` | The 5 Hz audio codes of a clip (VAE latents through the DiT's FSQ tokenizer), for covers driven by codes or editing them. |
| ACE-Step generate | `graft.music@1.1/AceStepGenerate` | Generate music with ACE-Step 1.5. text2music from caption and lyrics (with the LM's audio codes when wired); cover re-sings the source's structure (strength: how long the source steers); repaint regenerates start..end of the source; lego writes one track over the source, extract pulls one track out, complete adds tracks (base / sft models). A reference audio sets the timbre. |
| ACE-Step plan and audio codes | `graft.music@1.1/AceStepPlan` | The 5 Hz language model plans the song (BPM, key, time signature, duration, language and a rewritten caption, for what is not set) and writes its 5 Hz audio codes (5 per second). Feed the codes and the plan into ACE-Step generate. |
| Load ACE-Step language model | `graft.music@1.1/LoadAceStepLM` | Load an ACE-Step 5 Hz language model folder (0.6B, 1.7B or 4B; Qwen3 with the audio-code vocabulary). |
| Load ACE-Step text encoder | `graft.music@1.1/LoadAceStepTextEncoder` | Load the Qwen3-Embedding-0.6B folder ACE-Step 1.5 encodes captions and lyrics with (weights and tokenizer.json). |
| Load ACE-Step VAE | `graft.music@1.1/LoadAceStepVAE` | Load the ACE-Step 1.5 audio VAE (Oobleck, 48 kHz stereo, 64 channels at 25 frames per second; the diffusers and the stable-audio-tools layouts). The core Load VAE node loads the same files. |
| Load ACE-Step 1.5 model | `graft.music@1.1/LoadAceStepModel` | Load an ACE-Step 1.5 DiT file (turbo, base, sft or XL; the ACE-Music and the Comfy-Org files share the layout). The variant comes from the config.json beside the file or its name unless set; a silence_latent.pt beside it is used, else the silence latent is made with the VAE. |

### MiniMax Music 3

| Node | Type | What it does |
|---|---|---|
| Load MiniMax Music 3 | `graft.music@1.0/LoadMiniMaxMusic3` | Load the MiniMax Music 3 text encoder (global + local language models and the tokenizer), its DiT (flow transformer + condition encoder) and its Flow-VAE decoder. bf16, fp16, fp32 and int8 files load as they are. |
| MiniMax Music 3 decode | `graft.music@1.0/MiniMaxMusic3Decode` | Decode MiniMax Music 3 latents to 44.1 kHz stereo audio with the Flow-VAE decoder (in exact tiles, so long songs fit). |
| MiniMax Music 3 generate | `graft.music@1.0/MiniMaxMusic3Generate` | Generate a song's frames (25 per second) from a music description and lyrics: the global language model writes one semantic code per frame, the local one the seven residual codes; the song ends where the model ends it or at max seconds. |
| MiniMax Music 3 synthesize | `graft.music@1.0/MiniMaxMusic3Synthesize` | Turn the frames into Flow-VAE latents by flow matching, in 8 s windows blended into each other; decode them with MiniMax Music 3 decode or VAE decode audio. |

### Stable Audio 3

| Node | Type | What it does |
|---|---|---|
| Load Stable Audio 3 text encoder | `graft.music@1.0/LoadStableAudio3TextEncoder` | Load the T5Gemma b-b-ul2 encoder (one safetensors file with the tokenizer inside) that Stable Audio 3 reads prompts with. |
| Load Stable Audio 3 VAE | `graft.music@1.1/LoadStableAudio3VAE` | Load the SAME autoencoder of Stable Audio 3 (44.1 kHz stereo, 256 channels, 4096x), from its own file or from the checkpoint that holds it (pretransform.model.*). The core Load VAE node loads the same files. |
| Stable Audio 3 generate | `graft.music@1.0/StableAudio3Generate` | Generate audio with Stable Audio 3 from a prompt (T5Gemma). text2audio makes duration seconds from noise. audio2audio varies the source (init_noise_level: 1 = from scratch, small = close to the source). inpaint regenerates region_start..region_end of the source and keeps the rest; continue keeps the source and writes on to duration seconds. Distilled models: 8 steps, no guidance. Base models: about 50 steps with guidance (negative prompt optional). |
| Load Stable Audio 3 model | `graft.music@1.1/LoadStableAudio3Model` | Load a Stable Audio 3 checkpoint (small music, small sfx or medium; the file also holds the SAME autoencoder, which Load Stable Audio 3 VAE reads). variant auto takes 'base' from the file name: distilled models sample in 8 ping-pong steps without guidance, base models in about 50 steps with guidance. |

### Tools

| Node | Type | What it does |
|---|---|---|
| Detect BPM | `graft.music@1.0/DetectBPM` | Estimate the tempo of a clip and track its beats: BPM, the first beat's time, the beat times (seconds, comma separated) and a 0..1 confidence. Half and double tempo are the usual ambiguities; the range limits them. |
| Join on beats | `graft.music@1.0/BeatConcat` | Join two clips at a beat or bar of the first: the first is cut at the last whole bar (or beat) before its end, the second starts there, with a crossfade of a number of beats. The tempo comes from Detect BPM or is typed. |
| Time stretch | `graft.music@1.0/TimeStretch` | Change a clip's speed without changing its pitch (WSOLA). Give a speed factor, or a source and target BPM (target / source is the factor). |

### YuE2

| Node | Type | What it does |
|---|---|---|
| Load YuE2 | `graft.music@1.0/LoadYuE2` | Load the YuE2 music model folder (config.json, model.safetensors, qwen.tiktoken) and the YuE2 VAE. |
| YuE2 decode | `graft.music@1.0/YuE2Decode` | Decode YuE2 latents to 48 kHz stereo audio with the YuE2 VAE (in exact tiles, so long songs fit). |
| YuE2 plan | `graft.music@1.0/YuE2Plan` | Plan a song: from style tags and lyrics, write its ABC score (cot full: melody with chords; melody: melody only), or take the score given on the abc input. cot off plans no score. |
| YuE2 semantic tokens | `graft.music@1.0/YuE2Semantic` | Generate the song's semantic codec tokens (25 per second) from a plan; the song ends where the model ends it or at max seconds. |
| YuE2 synthesize | `graft.music@1.0/YuE2Synthesize` | Turn semantic tokens into VAE latents (one 64-channel frame per token) by flow matching; decode them with YuE2 decode or VAE decode audio. |

### ACE Music Flash

| Node | Type | What it does |
|---|---|---|
| Load ACE Flash model | `graft.music@1.1/LoadAceFlashModel` | Load the ACE Music V1 Flash DiT folder (dit: config.json, weights.safetensors, tokenizer/): the 2B flow transformer and the caption and lyrics encoders. |

### MOSS-SoundEffect

| Node | Type | What it does |
|---|---|---|
| Empty MOSS-SoundEffect latent | `graft.music@1.0/EmptyMossSfxLatent` | A zero audio latent for MOSS-SoundEffect. The model always works on 30 s of sound: the latent is that long whatever `seconds` is. Wire `seconds` to Text encode (MOSS-SoundEffect) and to the end of Trim audio, which cuts the decoded sound to the asked length. |
| Load MOSS-SoundEffect model | `graft.music@1.0/LoadMossSfxModel` | Load the MOSS-SoundEffect v2.0 audio DiT (1.4B, one safetensors file, fp32 in the release; bf16 on the card). Wire it to the Sampler with Text encode (MOSS-SoundEffect) prompts and an Empty MOSS-SoundEffect latent. |
| Load MOSS-SoundEffect text encoder | `graft.music@1.0/LoadMossSfxTextEncoder` | Load the Qwen3-1.7B text encoder of MOSS-SoundEffect (the first of the release's two safetensors files holds every tensor the encoder uses; lm_head is never loaded). |
| Load MOSS-SoundEffect VAE | `graft.music@1.0/LoadMossSfxVAE` | Load the DAC decoder of MOSS-SoundEffect (the release's vae_128d_48k.pth: 128 latent channels to 48 kHz mono). The file is a pickle and is read weights-only: one that holds anything but tensors and plain numbers is refused. |

## Text and Prompts

### Combine

| Node | Type | What it does |
|---|---|---|
| String concat | `graft.std@1.0/StringConcat` | Joins the parts with a separator. |
| String template | `graft.std@1.0/StringTemplate` | Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces. |
| Ideogram 4.6 caption | `graft.core@1.0/Ideogram46Caption` | Write the JSON caption Ideogram 4.6 reads from fields, in the release's key order. Elements: one per line, 'text: <the words> \| <how they look> \| #RRGGBB, ...' for lettering, '<description> \| #RRGGBB, ...' for anything else (colours optional, at most 5 an element and 16 for the style). |
| SANA-Video prompt | `graft.ltx@1.0/SanaVideoPrompt` | Write SANA-Video 2.5's three sections from parts: shots (one paragraph each: style, framing, subjects, action, camera; cuts at even times over the clip), the speakers' voices (one a line: S1, S2, ...), the spoken lines ('[shot] S<n>[ (Language)]: words'), the soundscape and the music (empty: N/A). Wire it into Text encode (SANA-Video 2.5). |

### LLM

| Node | Type | What it does |
|---|---|---|
| Caption (Florence-2) | `graft.core@1.1/Caption` | Caption, detect objects or read text with Microsoft's Florence-2 (MIT). Pick the model.safetensors of a Florence-2 release; its config.json and tokenizer files must sit beside it. Tasks without input: caption, detailed and more detailed captions, object detection, dense region caption, region proposal, OCR, OCR with regions. Tasks with a text input: phrase grounding (a caption), open-vocabulary detection (what to find). Region tasks take a box as x1,y1,x2,y2 pixels. Boxes come out as text lines and as JSON (pixels). |
| Describe image | `graft.core@1.0/Describe` | Write a description of every picture with a VL model (Qwen3-VL, Qwen2.5-VL, Qwen3.5 file with its vision tower), one run per picture. The default preset captions in one paragraph; the prompt can say what to look at. Use Save Text to write the descriptions next to the saved images. |
| FLUX 3 prompt upsampler | `graft.flux2@1.0/Flux3PromptUpsample` | Expand a short request into the detailed caption FLUX 3 is trained on, with the FLUX 3 upsampler model (one greedy run). With reference pictures it writes the edit instruction from them (the same pictures, in the same order, as the edit's references); with a layout it writes the layout caption, every box cited as <id> and the box table appended, the given boxes kept exactly. Wire the result into Text encode (FLUX 3). |
| LLM generate | `graft.core@1.0/LLMGenerate` | Generate text with a loaded LLM: write or rewrite a prompt, caption pictures. Pick a preset for a known recipe (prompt enhancers read their system text from a file beside the model: <model name>.<preset>.txt), or give your own system text and prompt. The text shows on the node while it is written. Pictures need a VL model file. |
| Tag image (WD tagger) | `graft.core@1.1/TagImage` | Booru-style tags of a picture with the WD EVA02 large tagger v3 (Apache-2.0). Pick its model.safetensors; selected_tags.csv must sit beside it. Tags above the general threshold, and character tags above the character threshold, come out most likely first as a comma-separated line (a training caption), with the rating. |

### Load

| Node | Type | What it does |
|---|---|---|
| Load text | `graft.media@1.0/LoadText` | Read a text file (txt, md, json, csv) and/or pasted text. The text output is the file's text, then the pasted text after a newline; at least one of the two must be given. The lines output splits it into lines, dropping comment lines (starting with the comment prefix) and, when skip_empty is on, blank lines. |

### Save

| Node | Type | What it does |
|---|---|---|
| Save text | `graft.core@1.0/SaveText` | Write text to .txt files. With the saved files of Save image connected, each text goes beside its image with the same name (image_00001.png -> image_00001.txt), the caption sidecar training tools read; the first text is used for every image when there is only one; with a folder set they go there, under the images' names. Without files, the texts are written to the output folder as <prefix>_NNNNN.txt. overwrite replaces an existing file (in a folder set here, only one Graft wrote); append adds the text as a new line. |

### Select and Random

| Node | Type | What it does |
|---|---|---|
| Dynamic string | `graft.utils@1.0/DynamicString` | Pick one line of a multi-line list. The seed decides which: the same seed gives the same line, so the run is cached and reproducible. Use the seed widget's modes: fixed (always the same line), random (a new line each run) or increment (a different line on each run of the graph). Blank lines are ignored. Random line from file reads the lines from a file; Wildcard expands choices inside a prompt. |
| Random choice | `graft.std@1.0/RandomChoice` | Picks entries from a bank given as text and/or as a file (one entry per line; entries separated by --- may span lines). |
| Random line from file | `graft.utils@1.0/RandomLineFromFile` | Pick one non-blank line of a text file. The same seed always gives the same line of the same file (Python's random.Random(seed).choice over the stripped, non-empty lines). Dynamic string takes the lines as text. |
| Round robin | `graft.utils@1.0/RoundRobin` | Walk through a list, giving every item the same number of runs before moving to the next. Graft runs are cached and deterministic, so the position is not kept in a hidden counter: it is the seed's value. Set the seed to increment mode starting at 0 and the item advances with every run of the graph (run n gives item (n // images_per_item) mod item count, and wraps around after the last item); fixed mode pins one position. batch_count_needed is items x images_per_item, the number of runs for one full pass. |
| Style preset | `graft.utils@1.0/StylePreset` | Wrap a prompt in a named style (a template with a negative prompt). The styles are the JSON files in the pack's data/styles folder. Your own negative prompt, if given, is placed before the style's. |
| Tag selector | `graft.utils@1.0/TagSelector` | Look a key up in a table of sections. Presets are written as `[Key]` followed by its text (the lines of a section are joined with commas), or as `Key: text` lines when there are no sections. Matching ignores case and surrounding spaces; a key that is not found gives the default value. |
| Wildcard | `graft.std@1.0/Wildcard` | Expands {a\|b\|c} alternatives and __bank__ references with a seeded random stream. |

### Transform

| Node | Type | What it does |
|---|---|---|
| Case | `graft.std@1.0/Case` | Changes the case: lower, upper, title (each word) or sentence (each sentence). |
| Join | `graft.std@1.0/Join` | Joins a list of strings with a separator. |
| Regex extract | `graft.std@1.0/RegexExtract` | Pulls `group` (0 = the whole match) out of the first match (`first`) and out of every match (`matches`). |
| Regex match | `graft.std@1.0/RegexMatch` | Tests the text against a regular expression. `groups` holds the whole first match, then its capture groups (empty for a group that did not take part); it is empty when nothing matches. |
| Split | `graft.std@1.0/Split` | Splits the text at every separator into a list of strings. |
| String replace | `graft.std@1.0/StringReplace` | Replaces `pattern` in the text. Literal by default; with `regex` on, the pattern is a regular expression and the replacement may use $1 or ${name} for captures ($$ writes a dollar sign). `count` limits the replacements (0 = all). |
| Trim | `graft.std@1.0/Trim` | Removes whitespace (or the characters listed in `chars`) from both ends, the start or the end. |

### Character

| Node | Type | What it does |
|---|---|---|
| Character | `graft.utils@1.0/Character` | Read a character card: pick its character.json (a card is a folder with that file and its reference images). Gives the name, description, trigger words, the reference images (a list, and the first one on its own) and the card's LoRA file name with its strength. `prompt` is your own prompt (optional) with the trigger words and the description put in front, ready for a text encoder. Make cards with Save Character or by hand. |
| Save character | `graft.utils@1.0/SaveCharacter` | Write a character card: a folder named after the character inside `folder`, holding character.json and the reference images as PNG files. Saving again under the same name replaces its card and images (in a folder set here, only those Graft wrote). Pick the resulting character.json in a Character node. |

### Language Model

| Node | Type | What it does |
|---|---|---|
| Ideogram 4.6 magic prompt | `graft.core@1.0/Ideogram46MagicPrompt` | Rewrite a short prompt into the JSON caption Ideogram 4.6 was trained on, as the release does: its LoRA on the Qwen3-VL-8B (Load LLM of the text encoder file), applied only while the text is written. Without pictures two calls (a brief, then the caption) for the width x height aspect ratio; with pictures one call that writes the edit instruction. The system prompts come with the release: system_prompts.json beside the LoRA file. Ideogram 4.6 dev is under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue; above it you need a licence from Ideogram. |
| Write SANA-Video prompt | `graft.ltx@1.0/WriteSanaVideoPrompt` | Turn a short idea into SANA-Video 2.5's three sections with an instruct model, as the release's rewriter does (its instruction and example, greedy, at most 1024 new tokens). The release uses Qwen3-4B-Instruct-2507: load an instruct Qwen with Load LLM and wire it in. A prompt already in the three sections is only tidied. |

## Preview and Compare

### General

| Node | Type | What it does |
|---|---|---|
| Preview audio | `graft.media@1.0/PreviewAudioClip` | Show an Audio value in the viewer: it is written as a FLAC in the temp folder, not in the output folder. |
| Preview image | `graft.core@1.0/PreviewImage` | Show images in the viewer without saving them to the output folder (temporary PNG files, no embedded graph). |
| Preview latent | `graft.media@1.0/PreviewLatent` | A fast approximate picture of a latent, with no VAE: the architecture's latent-to-RGB map (the core pack's fitted preview maps), enlarged 8x with bilinear filtering. Colours and detail are approximate; use a VAE decode for the real image. An architecture without a map shows structure only. |
| Preview mask | `graft.media@1.0/PreviewMask` | Show a mask as an 8-bit grayscale PNG (white = 1), or, in overlay mode, as the image with the mask tinted on top (the colour's alpha scales the tint). Masks of a different size than the image are resized to it; a batch of one repeats. |
| Preview text | `graft.std@1.0/PreviewText` | Shows the text inline and in Outputs (a session-temp text file). |
| Preview value | `graft.std@1.0/PreviewAny` | Shows any value inline and in Outputs: constants as JSON, worker values (images, models, …) by their metadata, never their bytes. |
| Preview video | `graft.media@1.0/PreviewVideoClip` | Encode a Video value to a temporary mp4 (or webm) with its audio and a poster frame so the viewer can play it, without saving it. |
| Preview SVG | `graft.media@1.0/PreviewSVG` | Show an SVG in the viewer: zoom, pan, its source, and Save as SVG or PNG. Nothing is written to the output folder. |
| Preview material | `graft.media@1.0/PreviewMaterial` | Show a material in the viewer: on a sphere, a plane or a cube, with the light and the object turned, tiled 1 to 3 times, or one map alone, and save its maps. Nothing is written to the output folder. |
| Preview splat | `graft.mesh3d@1.0/PreviewSplat` | Show the Gaussians in the splat viewer (the node's picture and the Outputs panel, where it orbits, pans and zooms) without saving them: a temporary PLY. |

### Compare

| Node | Type | What it does |
|---|---|---|
| Compare audio | `graft.media@1.0/CompareAudio` | Put two audio clips in the viewer for A/B listening. With match loudness on, B is scaled to A's integrated loudness so the comparison is not decided by volume. Both are shown at the shorter one's channel layout. |
| Compare images | `graft.media@1.0/CompareImages` | Show image batch A against image batch B in a compare viewer (wipe, side by side, difference or onion skin). The batches are paired by index and the shorter one repeats its last image. B is not resized: the viewer aligns both at the top left and reports a size difference. |
| Compare videos | `graft.media@1.0/CompareVideos` | Encode two frame batches as preview videos (as Preview video does) and show them in a compare viewer (wipe or side by side), played in sync by time. fps_b of 0 uses fps for B; each side may carry its own audio. |

## Sweep

| Node | Type | What it does |
|---|---|---|
| XY sweep: CFG and steps | `graft.utils@1.0/XYCfg` | One image per CFG scale (x) and step count (y) in a labelled grid. Sweep values are numbers separated by commas. |
| XY sweep: LoRA strength | `graft.utils@1.0/XYLora` | One image per LoRA strength (x) and CFG scale (y) in a labelled grid. SDXL-family checkpoints. Sweep values are numbers separated by commas. |
| XY sweep: seed | `graft.utils@1.0/XYSeed` | One image per seed (x) and CFG scale (y) in a labelled grid. Sweep values are numbers separated by commas. |
| XY sweep: steps | `graft.utils@1.0/XYSteps` | One image per step count (x) and CFG scale (y) in a labelled grid. Sweep values are numbers separated by commas. |

## Publish and Web

| Node | Type | What it does |
|---|---|---|
| HTTP request | `graft.std@1.0/HttpRequest` | Sends one request to a web API: a file as a form (one request per file, in order), JSON or text. Sign-in with a Bearer key, a key in a header of your choice, or a user and password; the key is a Secret from a Variable. Redirects are not followed. Pictures go without their metadata (the workflow and prompt Graft writes into them) unless Strip metadata is off. Retried only when no connection was made or the server says too many requests (429, waiting as long as it asks); never after a timeout. |
| JSON value | `graft.std@1.0/JsonValue` | Reads one value out of JSON text by its path: data.0.url is the url of the first item of data. Text comes out as it is, anything else as JSON; found is false when the path leads nowhere. |
| Upload to object storage | `graft.std@1.0/UploadObjectStorage` | Puts a file into an S3-compatible bucket (Cloudflare R2, AWS S3, SeaweedFS, MinIO …) with one signed PUT (AWS Signature V4, path-style address, up to 5 GB, streamed). No ACL header is sent. An object of the same name is kept and the new one gets -2, -3 … unless Replace is on. Pictures go without their metadata unless Strip metadata is off. |
| Variable | `graft.std@1.0/Variable` | A value from Preferences > Variables, by its NAME. A plain variable gives its text on Text; a secret gives a Secret on Secret, which fits only the Secret inputs of HTTP request and Upload to object storage. Only the name is kept in the workflow, its files and its records; a secret's value is read from the system keychain at the moment a request is sent, and only to the sites its "Only send to" names. |

## Utilities

### Flow

| Node | Type | What it does |
|---|---|---|
| Get | `graft.std@1.0/Get` | Reads the value the Set of the same name holds, with its type. Resolved by the compiler into a direct link: nothing runs. |
| If | `graft.flow@1.0/If` | Evaluates only the chosen body (`then` or `else`) and what only it reads. |
| Loop | `graft.flow@1.0/Loop` | Runs the body `count` times in sequence; state_* outputs feed the next iteration, collect_* outputs are gathered into lists. |
| Map | `graft.flow@1.0/Map` | Runs the body once per element of the `over` inputs (lists zip; a one-element list broadcasts). |
| Pick | `graft.std@1.0/Pick` | Stops the run at a batch so you can choose. The candidates show on the node; with nothing picked, Pick and the nodes after it do not run. Pick one or more (their numbers, 1 = the first) and run again: everything before Pick comes from the cache and the picked images go on as a batch. |
| Retry | `graft.flow@1.0/Retry` | Runs the body with seed + attempt until it accepts; effect nodes run only for the accepted attempt. |
| Set | `graft.std@1.0/Set` | Gives the value on its input a name; every Get of that name in this graph (not across subgraph boundaries) reads it, as if wired. Resolved by the compiler into direct links: nothing runs. |

### Lists

| Node | Type | What it does |
|---|---|---|
| List index | `graft.std@1.0/ListIndex` | The item at index; a negative index counts from the end. |
| List length | `graft.std@1.0/ListLength` | The number of items. |
| Make list | `graft.std@1.0/MakeList` | Collects the items into a list. |

### Logic

| Node | Type | What it does |
|---|---|---|
| And | `graft.std@1.0/And` | True when every value is true. |
| Compare | `graft.std@1.0/Compare` | Compares two Int, Float or String values (strings by Unicode code points). |
| Not | `graft.std@1.0/Not` | Flips a Bool. |
| Or | `graft.std@1.0/Or` | True when at least one value is true. |
| Switch | `graft.std@1.0/Switch` | Passes on the value that index picks, counted from 0; only that input is evaluated. |
| Xor | `graft.std@1.0/Xor` | True when exactly one of a and b is true. |

### Math

| Node | Type | What it does |
|---|---|---|
| Clamp | `graft.std@1.0/Clamp` | Limits value to the range min to max (min above max is an error). |
| Math | `graft.std@1.0/Math` | Arithmetic and trigonometry on a and b. abs, floor, ceil, round, sign, sin, cos, tan (radians), sqrt, log (natural), log2 and log10 read only a; atan2 is atan2(a, b). `int` is the result truncated toward zero; mod takes the sign of b. |

### Memory

| Node | Type | What it does |
|---|---|---|
| Free VRAM | `graft.std@1.0/FreeVRAM` | Passes its value on after freeing VRAM: models not in use (and not kept loaded) leave the GPU, then the GPU cache is emptied. Wire it between stages (decode the FLUX image, Free VRAM, then the SDXL stage). Freed and remaining VRAM go to the log and the node's run info. |
| Unload model | `graft.std@1.0/UnloadModel` | Unloads exactly the models wired in (VRAM and RAM) once every other node that uses them has finished, then passes the trigger on. Models kept loaded are unloaded too: this is an explicit request. |

### Path

| Node | Type | What it does |
|---|---|---|
| Path extension | `graft.std@1.0/PathExtension` | The last extension without the dot (empty when there is none). |
| Path join | `graft.std@1.0/PathJoin` | Joins path parts with /; \ is read as /, and an absolute part (/x or C:/x) starts over. Paths are plain text, so graphs give the same result on every system. |
| Path name | `graft.std@1.0/PathName` | The file name with its extension. |
| Path parent | `graft.std@1.0/PathParent` | The folder part of a path (empty when there is none). |
| Path stem | `graft.std@1.0/PathStem` | The file name without its last extension. |

### Primitives

| Node | Type | What it does |
|---|---|---|
| Bool | `graft.std@1.0/Bool` | A constant Bool. |
| Float | `graft.std@1.0/Float` | A constant Float. |
| Int | `graft.std@1.0/Int` | A constant Int. |
| Seed | `graft.std@1.0/Seed` | A seed: fixed, random for every run, or incrementing; the compiler fixes it and records the value. |
| String | `graft.std@1.0/String` | A constant String. |

## Models

### Merge

| Node | Type | What it does |
|---|---|---|
| Bake LoRAs into checkpoint | `graft.utils@1.1/BakeLoRA` | Add up to three LoRAs permanently to a checkpoint and save the result in `merges` inside the output folder, a model folder of Graft's own (or in the folder set on the node) (LoRA, LoCon, LoHa, LoKr, full diff and DoRA). The LoRA must use the checkpoint's own module names (kohya names of the LDM layout, or the file's native layout); adapters that do not apply stop the bake unless skip_unmapped is set. Other layouts go through Load LoRA. Baking runs in float32 and the result is stored as chosen. The new file keeps the checkpoint's prediction type (eps or v-pred). |
| Merge checkpoints | `graft.utils@1.1/MergeCheckpoints` | Merge two checkpoints of the same family into a new safetensors file in `merges` inside the output folder (or the folder set on the node); `merges` is a model folder of Graft's own, so the file is in the loaders' pickers when the run ends. weighted: A * (1 - ratio) + B * ratio. add_difference: A + (B - C) * ratio, where C is the base B was trained from. Tensors are streamed one at a time, so large checkpoints need little memory. Checkpoints of other families (different keys or shapes) and of another prediction type (eps and v-pred; read from the v_pred marker, the metadata or a YAML beside the file, else SD 1.x and SDXL files count as eps) are refused. When the type cannot be read, the log says so. Quantised and pickled files are not merged. |

## 3D

### Mesh

| Node | Type | What it does |
|---|---|---|
| Clean up mesh | `graft.mesh3d@1.0/CleanMesh` | Repair and lighten a generated mesh: drop degenerate and duplicate faces, take sheets that share an edge with more than two faces apart, wind every face the same way and outwards, close small holes, remove small floating parts, and simplify to a face budget (quadric error edge collapses). Vertex colours and attributes follow the surface; normals are recomputed. Clean a mesh before it is UV-mapped and textured: one with UVs or textures is refused. |
| Render mesh preview | `graft.mesh3d@1.0/RenderMesh` | Render a quick preview of a mesh: one poster (`frames` 1) or a turntable of `frames` views around the up axis, as an image batch plus the coverage mask. Two-sided Lambert shading over the base colour texture, vertex colours or material colour; a preview, not a physically based render. |
| Save mesh | `graft.mesh3d@1.0/SaveMesh` | Write a mesh to `<prefix>_NNNNN.glb` (glTF binary with embedded PNG textures and a PBR material) or `.obj` (with a .mtl and one PNG per texture) in the output folder. With `poster`, a PNG preview of the mesh is written beside it. A z-up mesh (TRELLIS) is turned to y-up, as glTF expects. |
| Voxels to mesh | `graft.mesh3d@1.0/VoxelsToMesh` | The blocky surface of a voxel set: one quad per exposed cell face, flat normals, cell colours when the voxels carry them. Useful to look at a sparse structure before decoding a full mesh. |
| Remesh (Instant Meshes) | `graft.std@1.0/Remesh` | Makes a new mesh of even quads or triangles that follow the shape of the old one. Meshes made by models work as they are: doubled vertices are welded, broken faces dropped, and every separate piece is remeshed. Wire a mesh, or pick a GLB, glTF, OBJ or PLY file. The new mesh has no UVs or textures; Carry colours puts the old colours on its vertices. Runs on the processor. |
| Image to mesh (FLiTo) | `graft.mesh3d@1.0/ImageToMeshFLiTo` | Turn a picture of one object into a triangle mesh with Apple FLiTo in one step: as Image to splat (FLiTo), then LiTo's mesh decoder gives an SDF on a 256^3 grid around the occupied cells and FlexiCubes makes its surface; each vertex takes the colour of its nearest Gaussians. The mesh is dense (about a million faces for an object; Clean up mesh can simplify it), y up with the picture's camera in front, the object inside [-1, 1]^3, so it stands upright in a GLB. Needs a folder with the mesh decoders. |

### Hunyuan3D

| Node | Type | What it does |
|---|---|---|
| Hunyuan3D bake texture | `graft.mesh3d@1.0/Hunyuan3DBakeTexture` | Bake painted views into UV textures on the mesh they were rendered from: xatlas unwrap, depth-tested back-projection of every view (views facing the surface weigh more), unseen texels filled from the surface around them, seams padded. Put Clean up mesh before the views and this node: a generated mesh of 100 000 faces unwraps in seconds and into far fewer charts than the raw one. The views may be upscaled first. The result carries a base-colour texture and, when given, a metallic-roughness texture (glTF PBR). |
| Hunyuan3D decode shape | `graft.mesh3d@1.0/Hunyuan3DDecodeShape` | Decode a Hunyuan3D shape latent to a triangle mesh: the ShapeVAE evaluates the shape's field on a cubic grid over [-1.01, 1.01]^3 and marching cubes extracts the surface at the iso level. 256 cells per side is the default; 384 or 512 give finer detail for more time and memory. |
| Hunyuan3D encode image | `graft.mesh3d@1.0/Hunyuan3DEncodeImage` | The image prompt of Hunyuan3D 2.1: DINOv2 tokens of the object. With a mask the object is cropped, centred on white with a border and resized, as the release prepares it; without one the whole image is the object, so remove the background first (a background-removal node gives the mask). |
| Hunyuan3D paint | `graft.mesh3d@1.1/Hunyuan3DPaint` | Paint the views of a mesh from an image prompt with the Hunyuan3D 2.1 multi-view PBR model: albedo and metallic-roughness (glTF packing: G roughness, B metallic) per view, in the views' order. With a mask the object is cropped and centred on white, as for the shape model; without one the whole image is the object. |
| Hunyuan3D paint views | `graft.mesh3d@1.0/Hunyuan3DPaintViews` | Render the views the paint model textures: orthographic cameras around the mesh (fitted to [-1, 1]^3), with its normal and position maps. Views are azimuth:elevation pairs in degrees; azimuth 0 looks at the side named by front (the side the image prompt shows). The default is front, right, back, left, top and bottom. |
| Hunyuan3D shape latent | `graft.mesh3d@1.1/Hunyuan3DShapeLatent` | Sample the shape latent (4096 tokens) from the image conditioning with the Hunyuan3D 2.1 DiT: flow-matching Euler steps with classifier-free guidance against an all-zero negative. |

### Pixal3D

| Node | Type | What it does |
|---|---|---|
| Pixal3D image prompt | `graft.mesh3d@1.0/Pixal3DImagePrompt` | One object image as the Pixal3D prompt: cropped square around the object (1.1 x its box), composited on black, with the camera Pixal3D projects through. The field of view is that of the cropped square, not of the whole photo, and it is not estimated: 20 degrees is a good start, and the template uses it. Remove the background first (a background-removal node gives the mask). |
| Pixal3D multi-view prompt | `graft.mesh3d@1.0/Pixal3DMultiViewPrompt` | Several posed views of one object as the Pixal3D prompt, for the multi-view checkpoints. The first view is the main (front) one; each view sits on an orbit around the object at its azimuth (degrees about the up axis; 90 = seen from the object's right) and elevation, all with the same field of view and distance. The views are used as framed (square images, the object centred), premultiplied by their mask. |
| Pixal3D shape latent | `graft.mesh3d@1.1/Pixal3DShapeLatent` | Sample the TRELLIS.2 shape latent on the occupied cells with a Pixal3D shape flow: 512 on the 32^3 sparse structure, 1024 on the upsampled cells of a 512 shape (64^3 to 96^3). The result is denormalised, ready for the TRELLIS.2 shape decoder. |
| Pixal3D sparse structure | `graft.mesh3d@1.1/Pixal3DSparseStructure` | Sample the coarse occupancy of the object, aligned with the prompt's pixels: the sparse-structure flow denoises a 16^3 latent conditioned on the back-projected features, TRELLIS's decoder turns it into 64^3 occupancy, max-pooled to `resolution` (32, as the release). |
| Pixal3D texture latent | `graft.mesh3d@1.1/Pixal3DTextureLatent` | Sample the TRELLIS.2 texture (PBR) latent from a shape latent with the Pixal3D texture flow (trained for the 1024 cascade's cells). The result is denormalised, ready for the TRELLIS.2 texture decoder. |

### TRELLIS.2

| Node | Type | What it does |
|---|---|---|
| TRELLIS.2 decode shape | `graft.mesh3d@1.0/Trellis2DecodeShape` | Decode a shape latent with the shape decoder (SC-VAE) into an O-Voxel on a grid 16 times finer (512 or 1024): which cells the surface passes through, a dual vertex per cell and the quads joining them. The mesh output is that surface, untextured and not yet cleaned (no hole filling or simplification). The O-Voxel feeds the texture decoder. |
| TRELLIS.2 decode texture | `graft.mesh3d@1.0/Trellis2DecodeTexture` | Decode a texture latent with the texture decoder (SC-VAE) into PBR attributes (base colour, metallic, roughness, alpha) on the cells of the shape's O-Voxel; the decoder follows the shape decoder's subdivisions, so the texture latent must come from this shape latent. The mesh output is the shape's surface with the base colour and alpha as vertex colours and metallic / roughness as vertex attributes. |
| TRELLIS.2 encode image | `graft.mesh3d@1.0/Trellis2EncodeImage` | The image prompt of TRELLIS.2: DINOv3 tokens of the object. With a mask (alpha, 1 = object) the image is cropped to the object, square, and premultiplied, as the release does; without one it is used whole, so remove the background first (a background-removal node gives the mask). 512 px feeds the 512 stages, 1024 the 1024 ones. |
| TRELLIS.2 shape latent | `graft.mesh3d@1.1/Trellis2ShapeLatent` | Sample the shape latent on the occupied cells with the shape flow (512 for a 32^3 structure, 1024 for 64^3). The result is denormalised, ready for the shape decoder. |
| TRELLIS.2 sparse structure | `graft.mesh3d@1.1/Trellis2SparseStructure` | Sample the coarse occupancy of the object: the sparse-structure flow denoises a 16^3 latent, the decoder turns it into 64^3 occupancy, max-pooled to `resolution` (32 for the 512 stages, 64 for 1024). |
| TRELLIS.2 texture latent | `graft.mesh3d@1.1/Trellis2TextureLatent` | Sample the texture (PBR) latent from the shape latent with the texture flow of the same resolution. The result is denormalised, ready for the texture decoder. |
| TRELLIS.2 textured mesh | `graft.mesh3d@1.0/Trellis2TexturedMesh` | The release's GLB export of an O-Voxel: the dual-grid surface is cleaned (degenerate and duplicate faces, floating parts), taken apart where more than two faces share an edge, wound consistently and outwards, small holes are filled, and it is simplified to the target face count; then it is UV-unwrapped into one atlas (xatlas; surfaces of many loose sheets, such as fur, by box projection) and the O-Voxel's PBR attributes are baked into a base colour + alpha texture and a metallic-roughness texture. Save it with Save mesh (GLB). Without PBR attributes (the O-Voxel of decode shape) the cleaned, simplified surface comes out untextured. |
| TRELLIS.2 upsample structure | `graft.mesh3d@1.0/Trellis2UpsampleStructure` | The first step of the release's 1024 / 1536 cascade: the shape decoder grows the cells of a 512 shape latent and they are pooled to the grid of the target resolution (64 for 1024, 96 for 1536). Sample the shape latent again on them with the 1024 shape flow and 1024 conditioning. For 1536, the resolution steps down by 128 while the cells exceed max_tokens (never below 1024). |

### Direct3D-V3

| Node | Type | What it does |
|---|---|---|
| Direct3D-V3 refine mesh | `graft.mesh3d@1.0/Direct3DV3Refine` | Resample a coarse mesh at high detail, guided by a picture of the same object from the same view: the mesh is voxelised into occupied 8^3 patches, the sparse DiT predicts their SDF from noise in a few steps (x0 prediction with guidance), sparse marching cubes and hole filling give the surface, and each stage of the cascade (512, 1024, 1536 cells per side) refines the last one's surface. The coarse mesh (TRELLIS.2's, or any mesh aligned with the picture: y up, its front towards the viewer) sets the shape; the picture sets the detail, and a white clay render or a normal map of it gives more relief than the photo. The mesh comes out y-up in the unit cube. |

### Sand3D

| Node | Type | What it does |
|---|---|---|
| Run Sand3D program | `graft.sand3d@1.0/RunSand3DProgram` | Run a Sand3D program (Sandflow's 3D modelling in Python over Blender's bpy) and get its object as a GLB, for the mesh viewer, with its named parts, colours, materials and joints, and as the OpenUSD layer (.usda) Sand3D writes, with the same part tree and joints, for other 3D tools. A 'parts' program defines its object in a function: the first function is called (Dust's programs end without the call). A 'flat' program builds at the top. The program runs in a throwaway process of its own: no network, a time and a memory limit, only sand3d, math, random, numpy and a few other computing modules may be imported, files and processes are refused, and it writes only into its job folder. A refusal or a failure names the line of the program. |
| Save Sand3D model | `graft.sand3d@1.0/SaveSand3DModel` | Write what Run Sand3D program made to the output folder under one name: `<prefix>_NNNNN.glb`, the OpenUSD layer beside it as `.usda` and, when it is connected, the program as `.py`, so the model can be edited and run again. |
| Check Sand3D program | `graft.sand3d@1.0/CheckSand3DProgram` | Run a Sand3D program as Run Sand3D program does (the same confined process and limits) and say whether it builds its object, without failing the run when it does not: 'runs' is true for a program that builds and exports, false otherwise, and 'message' says what it built or why it failed (its line first). Wire 'runs' into a Retry node's accept to try another program until one runs, as the Dust templates do. |

### Dust

| Node | Type | What it does |
|---|---|---|
| Dust prompt | `graft.core@1.0/DustPrompt` | Lay out a prompt for Sandflow's Dust as its model card does: a one-line header (form, joints, and the size as a bounding box or the largest dimension, in millimetres, z up), then up to four pictures of one object or a text. Pictures are flattened on white (their alpha, when connected) and fitted to at most 512 x 512 pixels, sides multiples of 32. One photo: the whole object on a plain light background, seen from three-quarters above. Four views of a mesh: views A to D at azimuth 45, 225, 135 and 315 degrees, elevation +35.26, +35.26, -35.26 and -35.26. Text: what the object is, then what it looks like. Pictures or a text, not both. |
| Write Sand3D program | `graft.core@1.0/WriteSand3DProgram` | Let Sandflow's Dust (loaded with Load LLM) write the Sand3D program for a Dust prompt; it shows on the node while it is written. The first attempt is greedy (the same program every run); attempt 1, 2 and 3 sample at temperature 0.2, 0.4 and 0.6 with the seed, as the card advises when a program does not run, and later ones stay at 0.6. In the templates a Retry node passes the attempt and keeps the first program that runs (Check Sand3D program); each attempt is in the run's log. Run the program with Run Sand3D program (graft.sand3d, confined). |

### Splats

| Node | Type | What it does |
|---|---|---|
| Load splat | `graft.mesh3d@1.0/LoadSplat` | Read 3D Gaussians from a standard 3DGS binary PLY (the INRIA layout) or an SPZ file. A PLY is read in OpenCV axes (as 3DGS training writes them) unless Graft's own comment in it says otherwise; an SPZ is read in OpenGL axes, as the format stores them. A mesh or point-cloud PLY, or a damaged file, is refused with the reason. |
| Render splat | `graft.mesh3d@1.0/RenderSplat` | Pictures of the Gaussians from orbit cameras around their centre: one (`frames` 1) or an orbit of `frames` views turning `turn` degrees about the up axis, as an image batch, the coverage mask and a video. A pure PyTorch rasteriser (CPU or CUDA) that draws by the splat viewer's rules. |
| Save splat | `graft.mesh3d@1.0/SaveSplat` | Write the Gaussians to `<prefix>_NNNNN.ply` (the standard 3DGS binary PLY that splat viewers and editors read) or `.spz` (Niantic's compressed format, about a tenth of the size, in OpenGL axes) in the output folder. With `poster`, a PNG preview is written beside it. |
| Image to splat (Sharp) | `graft.mesh3d@1.0/ImageToSplatSharp` | Turn one photo into about 1.2 million 3D Gaussians in one pass of Apple Sharp: the photo is stretched to 1536 x 1536 as the release does, Sharp predicts a two-layer metric depth and two layers of Gaussians on a 768 x 768 grid, and they are placed in metres through the photo's own camera. The splat is in OpenCV axes (x right, y down, z forward) with the photo's camera at the origin looking along +z, so a camera can move from there by real distances (Render splat camera move; fov, width and height are the photo's camera for it). The camera comes from focal_mm (35 mm equivalent, as Load photo and focal length reads it from the photo) or, when above 0, fov. Views near the photo's look best: what the photo does not show is guessed. |
| Load photo and focal length | `graft.mesh3d@1.0/LoadPhotoFocalLength` | Read a photo and the focal length its camera wrote in it (EXIF), for nodes that need the camera, such as Image to splat (Sharp). The focal length is the 35 mm equivalent: FocalLengthIn35mmFilm, else FocalLength (a value below 10 mm is a phone's real focal length and is multiplied by 8.4), else 30 mm, as Apple's Sharp reads it; from_exif says whether the photo had one. fov is the matching angle across the photo's width. The picture is read as Load image reads it (turned upright by its EXIF orientation). |
| Render splat camera move | `graft.mesh3d@1.0/RenderSplatCameraMove` | Move a camera by real distances from where a photo was taken and film the Gaussians, as Apple Sharp's release renders its videos: rotate forward (side to side while moving in and out), rotate (a circle facing the scene), swipe (left to right) or shake (side to side, then up and down). The camera starts at the origin looking along +z (OpenCV axes, as Image to splat (Sharp) gives the splat) and keeps looking at a point at the scene's near depth (its 10th percentile, at least 2 m). How far it moves follows the nearest part of the scene: sideways disparity times the view's diagonal times that depth, forward zoom times that depth. Pictures, coverage mask and video; CPU or CUDA. |
| Image to splat (FLiTo) | `graft.mesh3d@1.0/ImageToSplatFLiTo` | Turn a picture of one object into 3D Gaussians with Apple FLiTo in one step: the object (cut out by the mask) is centred in a 518 x 518 square, FLiTo generates LiTo's latent tokens from noise of the seed, and LiTo's decoders place 64 Gaussians with view-dependent colour (spherical harmonics of degree 3) in every occupied cell of a 64^3 grid, about 870,000 for an object. The splat is in OpenGL axes: y up, the picture's camera in front (+z), the object inside [-1, 1]^3. The back is guessed. |
| Fine-tune splat | `graft.mesh3d@1.0/FinetuneSplat` | Go on training a splat on new frames with their cameras, such as camera rings redrawn sharper and re-matted (the second stage of the H3 splat workflow): every frame is used, MCMC grows the Gaussians up to the cap, the centres start at 0.35 of the first run's rate, and the cameras stay as given unless pose_refine is on. |
| Render splat camera guides | `graft.mesh3d@1.0/RenderSplatGuides` | Guide videos of a (coarse) splat for orbits a video model cannot find by itself: high (45 degrees), overhead (65 up to 84 and back) and low (-42, under a floorless subject), in depth clay (shape without colour, so unseen sides do not bleed) or colour, 480 px high, and each orbit's first frame as a colour still 1152 px high to anchor it. |
| Render splat camera rings | `graft.mesh3d@1.0/RenderSplatRings` | Pictures of a trained splat along its cameras: one ring per video the cameras came from (resampled to ring_length frames), and a close orbit of the head and upper body that waves from -15 to +25 degrees, for redrawing sharper and fine-tuning on. Rings past the last are its first frame. The rings' cameras come out for Fine-tune splat. |
| Solve cameras (Depth Anything 3) | `graft.control@1.0/SolveCamerasDA3` | The cameras and depth of every frame of one or more videos of one scene (an orbit around an object, takes at other heights), in one frame of reference, with the multi-view Depth Anything 3 checkpoints (DA3-LARGE-1.1 recommended). Gives the cameras Train splat needs, the frames and mattes joined in order, a seed point cloud from the depth inside the mattes, and a depth picture per frame. Frames that are not solved get cameras between the solved ones. For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is not settled. |
| Splat reference views | `graft.mesh3d@1.0/SplatReferenceViews` | From the first video of solved or trained cameras: the frames nearest the front, right, back and left, the face of a clean picture cut where the front frame's head is, a grid of six head crops (front, front-right, right, back, left, front-left) and a sheet of the picture with the right, back and left frames, on neutral grey. |
| Train splat | `graft.mesh3d@1.0/TrainSplat` | 3D Gaussians fitted to frames with known cameras: MCMC 3DGS (Gaussians relocated and added up to a cap, positions nudged by noise) with antialiasing, a silhouette loss against the mattes, opacity and scale regularisation and pose refinement, started from Solve cameras' seed points; every 12th frame is held out for a PSNR. The result stands upright with the first camera in front, and the refined cameras come out in the same frame. A pure-PyTorch rasteriser; the frames are read from disk one at a time. |
| Load cameras | `graft.mesh3d@1.0/LoadCameras` | Read cameras written by Save cameras (a .cameras.safetensors file). |
| Save cameras | `graft.mesh3d@1.0/SaveCameras` | Write cameras (Solve cameras, Train splat's refined cameras) to `<prefix>_NNNNN.cameras.safetensors` in the output folder: every frame's pose and intrinsics, the frame size, the videos they came from and the solved frames, so that a later workflow can render and fine-tune the splat they belong to (Load cameras). A solve's depth and seed points are not kept. |

## Restoration

### Video pre-pass

| Node | Type | What it does |
|---|---|---|
| Deflicker | `graft.restore@1.0/Deflicker` | Even out frame-to-frame brightness flicker. Each frame's mean brightness is pulled to the average over the `window` frames around it (the frame itself in the middle; fewer at the ends, and a batch shorter than the window uses all of it) by multiplying the frame. Random flicker shrinks with the square root of the window; a window longer than the brightness changes the footage really has (a fade, a light going on) smooths those too. |
| Deinterlace | `graft.restore@1.0/Deinterlace` | Remove interlacing combs from frames (ffmpeg yadif or bwdif). `double_rate` outputs one frame per field (twice the frames and twice the fps, smoother motion); otherwise one frame per input frame. `parity` is the field order; auto reads it from the frame, which on decoded images means top field first. |
| Denoise (video) | `graft.restore@1.0/TemporalDenoise` | Reduce grain and sensor noise before restoration (ffmpeg). hqdn3d is fast spatio-temporal, atadenoise averages neighbouring frames and keeps still areas clean, nlmeans is the slow, best-preserving choice. `strength` 0..1 scales each filter's own parameters; 0 returns the frames unchanged. Temporal methods work on a batch of consecutive frames. |
| Detect crop bars | `graft.restore@1.0/DetectCropBars` | Find black bars (letterbox or pillarbox) around the footage (ffmpeg cropdetect) and crop them off. The box is the union of what every frame needs, so bars that vary never cut picture. Also outputs the box, so it can be reused. With crop off, frames pass through unchanged. |
| Stabilize | `graft.restore@1.0/Stabilize` | Remove camera shake from a batch of consecutive frames. Uses ffmpeg's two-pass vidstab when the build has it (best), otherwise the simpler deshake filter. `smoothing` is how many frames each side the camera path is averaged over; `zoom` crops in by that percent to hide the moving borders (negative zooms out and leaves them as black). Needs at least a few frames to do anything. |

### Perspective

| Node | Type | What it does |
|---|---|---|
| Keystone | `graft.restore@1.0/Keystone` | Straighten converging lines in a photo. `vertical` above 0 stretches the top (a building shot looking up, whose top leans in); below 0 stretches the bottom. `horizontal` above 0 stretches the right edge likewise; below 0 the left edge. The size is kept; the picture is cropped in by the amount corrected. |
| Perspective correct | `graft.restore@1.0/PerspectiveCorrect` | Flatten a tilted rectangle (a document, a screen, a building face) to a straight-on view. Give its four corners as fractions of the image (0,0 is the top-left of the picture, 1,1 the bottom-right), clockwise from the top-left corner. The result is the rectangle only. With `auto` size the width is the longer of the top and bottom edges and the height follows from the true shape of the rectangle, which the four corners reveal when the picture was taken by an ordinary camera (a page photographed at an angle comes out with the page's own proportions); where they do not, the longer of the left and right edges. custom takes width and height. The mask is 1 where the source existed (corners outside the picture leave 0). |

### RelayVSR

| Node | Type | What it does |
|---|---|---|
| RelayVSR upscale video | `graft.restore@1.2/RelayVSRUpscaleVideo` | Upscale a video clip 4x or 2x (as the model files are) with RelayVSR in one streaming pass: the reference model makes one reference frame every window - 1 frames and at the last frame, the decoder reconstructs every frame between two references from the frame and its predecessor. scale resizes the result below the native factor. Frame rate and audio are kept. |

### Faces

| Node | Type | What it does |
|---|---|---|
| Restore faces | `graft.restore@1.0/RestoreFaces` | Find the faces in an image and restore each one with GFPGAN v1.4 or RestoreFormer++ (a single forward pass, no sampling), then paste it back with a feathered edge. Faces are found with the YuNet detector, aligned to the FFHQ 512 template and put back through the inverse of the same transform. Fidelity keeps that much of the original face (0 = the network's result, 1 = the original). Upscale resizes the whole image and pastes the faces at the new size. Paste blend is the strength of the pasted face (1 = full). Images without a face pass through (resized when upscale is not 1). |

### SeedVR2

| Node | Type | What it does |
|---|---|---|
| SeedVR2 upscale image | `graft.restore@1.1/SeedVR2Upscale` | Restore and upscale images with SeedVR2 in one step: each image is resized to the target size (scale, or the short side in px), encoded, cleaned by the transformer and decoded, then its colours are fixed against the resized input. Each image of a batch is a separate one-frame clip. |
| SeedVR2 upscale video | `graft.restore@1.1/SeedVR2UpscaleVideo` | Restore and upscale a video clip with SeedVR2 in one step per batch of frames: frames are processed in batches of batch_frames (the transformer's temporal windows span 4 latent frames, about 16 frames), consecutive batches overlap by overlap frames and are cross-faded there. Frame rate and audio are kept. |

### Kandinsky ImageSR

| Node | Type | What it does |
|---|---|---|
| Kandinsky ImageSR upscale | `graft.restore@1.0/KandinskyImageSRUpscale` | Clean up (x1) or upscale (x2, x4) pictures in one step with Kandinsky ImageSR 2.0 or 2.0 Flash and the FLUX.1 VAE. creativity 0-8 picks how much new detail the model may invent (4 = the release's default). 2.0 works in overlapping 1024 px tiles; Flash corrects the whole picture at once and keeps the input's colours. |

### Kandinsky VSR

| Node | Type | What it does |
|---|---|---|
| Kandinsky VSR upscale video | `graft.restore@1.0/KandinskyVSRUpscaleVideo` | Upscale a video clip x2, x2.25 or x4 with Kandinsky 6.0 VSR 2.0: the frame's latent is cut into overlapping tiles, each enlarged by the latent upscaler, refined by the transformer in two steps, decoded and blended back. Long clips run in windows of frames cross-faded into each other. Frame rate and sound are kept. |

### TaoMate-RefVSR

| Node | Type | What it does |
|---|---|---|
| TaoMate RefVSR upscale video | `graft.restore@1.0/TaoMateRefVSRUpscaleVideo` | Upscale a clip x2, x3 or x4 with TaoMate-RefVSR: the clip goes to 24 fps, its H3 latent is enlarged by the paired upsampler, noised to sigma 0.5 and denoised in two Euler steps on the Ref2VA model with the prompt, up to four reference pictures (Picture 1 to 4, in the prompt's order) and an optional HD opening frame (a sharp version of the first frame, with the same framing). Describe the clip and what each picture shows; the clip's sound is kept. A clip the card cannot take at once runs in overlapping windows (the release denoises the whole clip). Weights: MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue) and the release's notice: for academic research and demonstration, no commercial use. |

### Audio

| Node | Type | What it does |
|---|---|---|
| Overtone restore audio | `graft.restore@1.0/OvertoneRestoreAudio` | Restore compressed or band-limited audio (MP3, AAC, Ogg Vorbis, Opus, low-passed) to 48 kHz stereo of the same length: mono is copied to both sides, other rates are resampled first. Steps 1 to 8 (the release's 2 is the default; more is not better by itself). Audio longer than 2.7 s goes through in overlapping chunks. Experimental: the authors warn of audible artefacts. |

### ObsSplat

| Node | Type | What it does |
|---|---|---|
| ObsSplat upscale video | `graft.restore@1.0/ObsSplatUpscaleVideo` | Upscale a video x2, x4, x6 or x8 and, with time above 1, add frames between its frames (T frames give (T - 1) x time + 1 at the frame rate x time) with ObsSplat. The core grid is x4: x2 is its bicubic reduction, x6 and x8 its learned refinement. Long clips go through in windows of 20 frames, large frames in overlapping tiles sized from the free card memory. A hard cut between shots (auto: when time is above 1) holds the frames on both sides instead of blending them. The sound is kept. Upscaled text and faces are a reconstruction, not a recording. |

## Utils

### Assets

| Node | Type | What it does |
|---|---|---|
| Asset | `graft.std@1.0/Asset` | Files of an asset from the Assets tab: a picture, a video, a sound, a text or any file, or the whole asset for a node that takes one. The workflow keeps the version it was made with. Writing @name in a prompt does the same without a node. |
