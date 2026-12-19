# ComfyUI to Graft

A cheat sheet for people who know ComfyUI. A Graft workflow is the same idea, a graph of nodes that make an
image, with typed wires, per-node caching and a canvas, so most of what you know carries over. This page lists
what is named differently and what works differently. Node details are in [Nodes](nodes.md), the file format in
[Workflows](workflows.md).

Graft converts ComfyUI workflows: open a ComfyUI `.json` (UI or API format) with File > Open, drop a ComfyUI PNG
on the canvas, or paste a copied workflow. Each node becomes the Graft node in the table below that fits the model
family of the workflow; reroutes and primitive nodes become wires and values, notes and groups become sticky notes
and frames. A node Graft has no counterpart for becomes a sticky note with its values, and the note at the top of
the converted graph lists everything that was not carried over (missing models, values Graft does not offer).
Add Node (Space) also finds a node by its ComfyUI class name, so typing `KSampler` or `VAEDecode` leads to the
Graft node.

## Your model folders work as they are

Add the `ComfyUI/models` folder in Edit > Preferences… > Models > Model folders (see
[Getting started](getting-started.md#tell-graft-where-your-models-are)). Graft reads files where they are and
never copies or moves them. The folder names (`checkpoints`, `loras`, `vae`, `diffusion_models`,
`text_encoders`, `upscale_models`, `controlnet`, ...) tell Graft the kind of a file; the file header tells it
the architecture.

## Node names

| ComfyUI | Graft | Notes |
|---|---|---|
| CheckpointLoaderSimple | Load Checkpoint | SDXL and SD 1.5 single files |
| UNETLoader | Load Diffusion Model | FLUX.1 dev and schnell, bf16, fp8 or GGUF |
| DualCLIPLoader | Load FLUX Text Encoders | CLIP-L and T5-XXL |
| VAELoader | Load VAE | |
| LoraLoader | Load LoRA | patches the model and the text encoders in one node |
| CLIPSetLastLayer | Set CLIP Last Layer | |
| CLIPTextEncode | Text Encode (SDXL) | `(word:1.2)`, `[word]`, `BREAK` and 75-token chunks are handled by the node |
| CLIPTextEncodeFlux | Text Encode (FLUX) | |
| FluxGuidance | FLUX Guidance | |
| ConditioningCombine, ConditioningConcat | Combine Conditioning, Concat Conditioning | |
| ControlNetApplyAdvanced | Apply ControlNet | |
| EmptyLatentImage | Empty Latent | |
| KSampler | Sampler | seed, steps, cfg, sampler, scheduler and denoise are inputs of the node |
| KSamplerAdvanced | Sampler (Advanced) | start step, end step, leftover noise |
| VAEDecode, VAEEncode | VAE Decode, VAE Encode | |
| SetLatentNoiseMask | Set Latent Noise Mask | |
| LatentUpscale | Upscale Latent | |
| LoadImage | Load Image | |
| SaveImage | Save Image | `filename_prefix` and `format` are inputs |
| PreviewImage | Preview Image | |
| ImageScale | Scale Image | |
| ImageCrop | Crop Image | |
| ImageBatch | Image Batch | |
| ImageCompositeMasked | Paste Image | |
| GrowMask, FeatherMask | Grow Mask, Feather Mask | |
| UpscaleModelLoader, ImageUpscaleWithModel | Load Upscale Model, Upscale with Model | tiled, blended across the overlap |
| Ultimate SD Upscale | Tiled Upscale | |
| FaceDetailer (Impact pack) | Face Detailer | a subgraph node of the `graft.detect` pack |
## What works differently

- **Widgets are inputs.** A value you type on a node (steps, cfg, a prompt) is a constant on an input port. Wire
  a node's output into the same port and the constant gives way to the wire. There is no separate "convert
  widget to input" step.
- **Seeds are a node.** Wire a Seed node into a Sampler: fixed, random for every run, or incrementing. The value
  a run used is recorded in the file it wrote, so a result can be repeated.
- **Wires are typed by model family.** `Model<sdxl>` cannot be linked to a node that wants `Model<flux1>`; the
  wire is refused while you edit instead of failing in the middle of a run.
- **Lists run a node once per item.** A list reaching an input that wants one item runs the node once for each.
  Map, Loop, If and Retry (the `graft.flow` pack) take the place of custom loop and switch nodes.
- **Caching is per node.** Change one input and only the nodes downstream of it run again.
- **Models stay loaded** between runs, and Graft picks a memory mode from the free VRAM. Run > Free VRAM and Run >
  Unload All Models give memory back without quitting, and Run > Clear Results does it for the cached results.
- **The workflow travels with the image.** Every PNG from Save Image carries the graph and a run manifest (models
  with hashes, seeds, timings). Drop the PNG on the window to get the graph back.
- **Several workflows, one window.** Each workflow is a tab; File > Open, the Workflows and Templates tabs and the
  start screen open more.
- **Any size.** Width and height need not be multiples of 8 or 16. Ask for 1920x1080 and the picture is 1920x1080
  ([exact sizes](workflows.md#exact-sizes)).
- **Missing models are named on the node.** It says which file it needs, and for many models its list has the download.
- **Merging is one node.** Merge Checkpoints does what ModelMergeSimple or ModelMergeAdd and CheckpointSave do together, and Bake LoRAs
  Into Checkpoint writes LoRAs into a file. The new checkpoint is in the pickers when the run ends.
- **Run count.** The number between minus and plus in the Run widget queues that many runs, each with its own seeds.

## Where things are in the window

| You want | In Graft |
|---|---|
| Add a node | Space, Shift+A or double-click the canvas; dropping a wire on an empty spot opens it and connects the pick |
| Find a node already in the graph | Ctrl+F |
| Queue a run | Ctrl+Enter or the play button of the Run widget |
| Cancel | Ctrl+. or Esc on the canvas |
| A starter graph | the Templates tab (Ctrl+8), grouped by model family, or the start screen |
| Your own workflows | the Workflows tab (Ctrl+6): recent ones, your workflows folder and the folders you opened |
| Past results | the Outputs panel (Ctrl+3) |
| Installed models | Window > Models (Ctrl+5) |
| Check a graph without running it | Graph > Validate |
