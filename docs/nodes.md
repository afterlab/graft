# Nodes

Graft ships 154 nodes in 7 built-in packs: `graft.control` (8), `graft.core` (74), `graft.detect` (4), `graft.flow` (4), `graft.media` (11), `graft.std` (19), `graft.utils` (34). `graft.std` and `graft.flow` are written in Rust and run inside the engine; the others are Python plugins that run in a worker.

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
- [Text and Prompts](#text-and-prompts)
- [Preview and Compare](#preview-and-compare)
- [Sweep](#sweep)
- [Utilities](#utilities)

## Loaders

### Checkpoint

| Node | Type | What it does |
|---|---|---|
| Load Checkpoint | `graft.core@1.0/LoadCheckpoint` | Load an SDXL single-file checkpoint as UNet, both text encoders and VAE. |

### Diffusion Model

| Node | Type | What it does |
|---|---|---|
| Load Diffusion Model | `graft.core@1.0/LoadDiffusionModel` | Load a FLUX.1 dev or schnell transformer from a single file (bf16 / fp8 safetensors or GGUF). |
| Load Krea 2 model | `graft.core@1.0/LoadKrea2` | Load a Krea 2 transformer (Turbo or Raw) from a single file: bf16, scaled fp8, int8 / ConvRot int8 and the other quantised formats stay as stored. |
| Load Qwen-Image 2.1 model | `graft.core@1.0/LoadQwenImage21` | Load a Qwen-Image 2.1 transformer (base or Turbo) from a single file: bf16, fp8, int8 / ConvRot int8 and the other quantised formats stay as stored, GGUF stays GGUF. |
| Load Z-Image model | `graft.core@1.0/LoadZImageModel` | Load a Z-Image Turbo or Base diffusion model from a single file (bf16, fp8, int8 / ConvRot, nvfp4 safetensors or GGUF), kept in its storage format. |

### LoRA

| Node | Type | What it does |
|---|---|---|
| Load LoRA | `graft.core@1.1/LoadLoRA` | Patch a model (and its text encoders) with a LoRA: kohya, LyCORIS LoCon (with Tucker), LoHa, LoKr, full diff and DoRA, on SDXL and FLUX (kohya, XLabs and diffusers / ai-toolkit layouts). |
| LoRA stack | `graft.core@1.0/LoraStack` | Several LoRAs on one node: add, remove and reorder rows, each with an on switch and its own model and CLIP strengths. |
| Prompt LoRAs | `graft.core@1.0/PromptLoras` | Applies the <lora:name:weight> tags of a prompt (also <lora:name:model_weight:clip_weight>) and outputs the prompt without them, for the text encoder. |

### Patches

| Node | Type | What it does |
|---|---|---|
| Apply Model Patch | `graft.core@1.0/ApplyModelPatch` | Attach a model patch file (from the model_patches folder: control-union patches, VACE, LLLite and other patch networks a plugin supports) to the model's patch points. |

### Text Encoders

| Node | Type | What it does |
|---|---|---|
| Load FLUX Text Encoders | `graft.core@1.0/LoadFluxTextEncoders` | Load CLIP-L and T5-XXL (fp16, fp8 or GGUF, kept in the file's format) as the FLUX text encoders. |
| Load text encoder | `graft.core@1.0/LoadTextEncoder` | Load a decoder-LLM text encoder (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5; bf16, fp16 or fp8 safetensors) for a model family. |
| Set CLIP Last Layer | `graft.core@1.0/ClipSetLastLayer` | Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, -2 the penultimate (the SDXL default). |

### Upscale Model

| Node | Type | What it does |
|---|---|---|
| Load Upscale Model | `graft.core@1.0/LoadUpscaleModel` | Read an image upscaling model (ESRGAN family, SwinIR, and the other architectures spandrel supports). |

### VAE

| Node | Type | What it does |
|---|---|---|
| Load VAE | `graft.core@1.0/LoadVAE` | Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the FLUX autoencoder (16 channels). |

## Sampling

### General

| Node | Type | What it does |
|---|---|---|
| Sampler | `graft.core@1.3/Sampler` | Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX flow). |

### Advanced

| Node | Type | What it does |
|---|---|---|
| Sampler (Advanced) | `graft.core@1.3/SamplerAdvanced` | Sampler over a slice of the step schedule: start and end step, optional initial noise, and the latent at the end step with its leftover noise for chaining samplers. |

### Guidance

| Node | Type | What it does |
|---|---|---|
| APG (adaptive projected guidance) | `graft.core@1.0/AdaptiveProjectedGuidance` | Replace the CFG difference by its part orthogonal to the conditional prediction (plus eta times the parallel part), with momentum and a norm cap: high CFG without the over-saturation. |
| CFG-Zero* | `graft.core@1.0/CFGZeroStar` | Scale the unconditional prediction by its least-squares fit to the conditional one before CFG, and give the first steps a zero prediction (flow models). |
| FreeU | `graft.core@1.0/FreeU` | UNet models: scale the up-stage backbone features (b1, b2) and damp the low frequencies of their skip features (s1, s2). |
| FreSca (frequency-scaled guidance) | `graft.core@1.0/FreSca` | Scale the CFG difference separately in low and high spatial frequencies. |
| Mahiro guidance | `graft.core@1.0/MahiroGuidance` | Pull the CFG result toward the scaled conditional prediction by how much the scaled unconditional prediction agrees with it. |
| NAG (normalized attention guidance) | `graft.core@1.0/NormalizedAttentionGuidance` | A negative prompt that works at CFG 1 (distilled and turbo models): inside every attention layer the result is pushed away from the negative prompt's, with its size capped. |
| PAG (perturbed-attention guidance) | `graft.core@1.0/PerturbedAttentionGuidance` | One more conditional pass per step with the self-attention of some layers replaced by identity; the result is pushed away from it. |
| Perp-Neg | `graft.core@1.0/PerpNegGuidance` | Use only the part of the negative prompt that does not overlap the positive one (relative to the empty prompt). |
| SAG (self-attention guidance) | `graft.core@1.0/SelfAttentionGuidance` | UNet models: blur the regions the mid-block self-attention looks at, predict again there and push the result away from that blurred prediction. |
| SLG (skip layer guidance) | `graft.core@1.0/SkipLayerGuidance` | Within a window of the schedule, one more conditional pass without some layers; the result is pushed away from it. |
| TCFG (tangential damping CFG) | `graft.core@1.0/TangentialDampingCFG` | Keep only the unconditional prediction's component along the main direction shared with the conditional one before CFG. |

### Schedulers and Sigmas

| Node | Type | What it does |
|---|---|---|
| Model sampling override | `graft.core@1.0/ModelSamplingOverride` | Override how a model is sampled: its prediction (eps, v, v with zero terminal SNR, flow) and, for flow models, the time shift (none, fixed mu, dynamic by image size, or the SD3 / Wan sigma shift). |
| Set Flow Shift | `graft.core@1.1/SetFlowShift` | Override a FLUX model's time shift: dynamic (mu linear in image tokens from base_shift at 256 to max_shift at 4096) or fixed (mu = shift at every size). |

## Conditioning

### Combine and Concat

| Node | Type | What it does |
|---|---|---|
| Combine Conditioning | `graft.core@1.0/ConditioningCombine` | Several conditionings as one: every entry is evaluated at sampling and the predictions are averaged by their strengths. |
| Concat Conditioning | `graft.core@1.0/ConditioningConcat` | Append the tokens of `from` (its first entry) to every entry of `to` along the token axis; pooled output and extras stay those of `to`. |

### ControlNet

| Node | Type | What it does |
|---|---|---|
| Apply ControlNet | `graft.control@1.0/ApplyControlNet` | Guide sampling with a ControlNet and a control map. |

### Guidance

| Node | Type | What it does |
|---|---|---|
| FLUX Guidance | `graft.core@1.0/FluxGuidance` | Set the distilled guidance value of every entry of a FLUX conditioning (FLUX dev; schnell ignores it). |
| Kontext reference | `graft.core@1.0/FluxKontextReference` | Attach the VAE-encoded image a FLUX.1 Kontext dev edit starts from. |
| Reference latent | `graft.core@1.0/ReferenceLatent` | Add an encoded image (VAE Encode) as one more reference to every entry of a conditioning, for families that edit from references (several in a row make a multi-reference list, in order). |

### IP-Adapter

| Node | Type | What it does |
|---|---|---|
| Apply IP-Adapter | `graft.control@1.0/ApplyIPAdapter` | Prompt with reference images through an IP-Adapter: the positive side gets the image tokens, the negative the uncond tokens. |

### Text Encode

| Node | Type | What it does |
|---|---|---|
| Text Encode (FLUX) | `graft.core@1.0/TextEncodeFlux` | Encode a prompt for FLUX: CLIP-L pooled output plus the T5-XXL sequence padded to max_length tokens (512 for dev, 256 for schnell; auto picks it from the sampler's model). |
| Text encode (Krea 2) | `graft.core@1.0/TextEncodeKrea2` | Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, up to 507 prompt tokens). |
| Text encode (Qwen-Image 2.1) | `graft.core@1.0/TextEncodeQwenImage21` | Encode a prompt for Qwen-Image 2.1 with its Qwen3-VL-8B text encoder (the release's template and layer). |
| Text encode (SD 1.5) | `graft.core@1.0/TextEncodeSD15` | Encode a prompt with the SD 1.x text encoder (CLIP-L): (word:1.2) and [word] weights, BREAK, 75-token chunks. |
| Text Encode (SDXL) | `graft.core@1.0/TextEncodeSDXL` | Encode a prompt with both SDXL text encoders: (word:1.2) and [word] weights, BREAK, 75-token chunks, and the size / crop / target micro-conditioning. |
| Text encode (Z-Image) | `graft.core@1.0/TextEncodeZImage` | Encode a prompt for Z-Image with the Qwen3-4B text encoder (LoadTextEncoder, family zimage): the chat template with thinking on, the second-to-last layer, up to 512 tokens. |
| Text encode with images (Qwen-Image 2.1) | `graft.core@1.0/TextEncodeQwenImage21Edit` | Encode an instruction with one or more condition images for Qwen-Image 2.1 (edit, combine, restyle). |

## Latent

### Batch

| Node | Type | What it does |
|---|---|---|
| Batch Latents | `graft.core@1.0/LatentBatch` | Concatenate latents into one batch; later items are resized to the first one's size (bilinear). |

### Empty Latent

| Node | Type | What it does |
|---|---|---|
| Empty Latent | `graft.core@1.0/EmptyLatent` | A zero latent of the given size for text-to-image. |

### Info

| Node | Type | What it does |
|---|---|---|
| Latent info | `graft.core@1.0/LatentInfo` | The size of a latent in pixels, its batch size, channel count and architecture. |

### Inpaint

| Node | Type | What it does |
|---|---|---|
| Set Latent Noise Mask | `graft.core@1.0/SetLatentNoiseMask` | Attach an inpaint mask (1 = repaint, 0 = keep) to a latent; samplers keep the unmasked region on the original. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Upscale Latent | `graft.core@1.0/LatentUpscale` | Resize a latent by a factor or to a pixel size (the hires-fix building block). |

### VAE Encode and Decode

| Node | Type | What it does |
|---|---|---|
| VAE Decode | `graft.core@1.0/VAEDecode` | Decode a latent into an image. |
| VAE decode with alpha | `graft.core@1.0/VAEDecodeAlpha` | Decode a latent with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1) into an image and its alpha (a mask with 1 = opaque). |
| VAE Encode | `graft.core@1.0/VAEEncode` | Encode an image into a latent (the distribution mean, so it is deterministic). |
| VAE encode with alpha | `graft.core@1.0/VAEEncodeAlpha` | Encode an image and its alpha with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1). |

## Image

### Adjust

| Node | Type | What it does |
|---|---|---|
| Adjust Colors | `graft.core@1.0/ColorAdjust` | Basic colour correction, including sharpness. |
| Apply LUT | `graft.core@1.0/ApplyLUT` | Apply a .cube colour lookup table (3-D with trilinear interpolation, or 1-D) and blend it in by strength. |
| Color Ramp | `graft.utils@1.0/ColorRamp` | Map the brightness (mean of R, G and B) of the image onto a two-colour ramp. |
| Levels | `graft.utils@1.0/SimpleLevels` | Input black point, white point and gamma: (x - black) / (white - black), clipped to 0..1, then x ** (1 / gamma). |
| Split Toning | `graft.utils@1.0/SplitToning` | Tint the highlights and the shadows with different colours. |

### Batch and List

| Node | Type | What it does |
|---|---|---|
| Batch to List | `graft.core@1.0/BatchToList` | Turn a batch (images, masks or latents) into a list with one item per batch entry, so downstream nodes run once per entry. |
| Image Batch | `graft.core@1.0/ImageBatch` | Join images and batches into one batch, in input order. |
| List to Batch | `graft.core@1.0/ListToBatch` | Join a list of images, masks or latents into one batch, in list order (sizes follow the first item). |

### Blend and Composite

| Node | Type | What it does |
|---|---|---|
| Blend Images | `graft.utils@1.0/Blend` | Blend the whole of image B over image A with a blend mode and an opacity, in float. |
| Join image and alpha | `graft.core@1.0/JoinImageAlpha` | Combine an image with an alpha mask (1 = opaque). |
| Paste Image | `graft.core@1.0/ImageComposite` | Paste a source image onto a destination at (x, y) with a blend mode, an opacity and an optional mask (the mask has the source's size; other sizes are resampled). |
| Premultiply alpha | `graft.core@1.0/Premultiply` | Multiply the colour by the alpha mask. |
| Unpremultiply alpha | `graft.core@1.0/Unpremultiply` | Divide the colour by the alpha mask where alpha is above zero (the inverse of Premultiply). |

### Effects

| Node | Type | What it does |
|---|---|---|
| Blur | `graft.utils@1.0/Blur` | Gaussian or box blur with a radius in pixels (0 leaves the image unchanged). |
| Chromatic Aberration | `graft.utils@1.0/ChromaticAberration` | Shift the red channel by (strength, angle) and the blue channel the opposite way. |
| Color Filter | `graft.utils@1.0/ColorFilter` | Sepia, grayscale or hard black-and-white (threshold 128), mixed with the original by intensity. |
| Edge Enhance | `graft.utils@1.0/EdgeEnhance` | Edge enhance, edge enhance more, or find edges (an edge map). |
| Glare | `graft.utils@1.0/Glare` | Glow: keep the pixels brighter than the threshold (mean of R, G, B), blur them with a Gaussian of blur_radius and add the result to the image scaled by intensity. |
| Grain | `graft.utils@1.0/Grain` | Add film grain: Gaussian (sigma = intensity x 255) or uniform noise, grey or per channel. |
| Invert | `graft.utils@1.0/Invert` | Invert the colours (negative). |
| Pixelate | `graft.utils@1.0/Pixelate` | Shrink to 1/pixel_size of the size with nearest sampling and scale back up (nearest: hard blocks, bilinear: soft blocks). |
| Posterize | `graft.utils@1.0/Posterize` | Keep only the top N bits of every channel (1 to 8). |
| Sharpen | `graft.utils@1.0/Sharpen` | A fixed sharpen kernel, or an unsharp mask with radius, percent and threshold. |
| Vignette | `graft.utils@1.0/Vignette` | Darken towards the corners. |

### Info

| Node | Type | What it does |
|---|---|---|
| Image info | `graft.core@1.0/ImageInfo` | The width, height, batch size and channel count of an image, as numbers to wire into other nodes. |

### Load and Save

| Node | Type | What it does |
|---|---|---|
| Compress and Save | `graft.utils@1.0/CompressAndSave` | Save every image of the batch to the output folder as `<filename>_NNNNN.<ext>` in JPEG, PNG or WebP. |
| Load Image | `graft.core@1.1/LoadImage` | Read an image file. |
| Load images from folder | `graft.core@1.0/LoadImagesFromFolder` | Read the images of a folder (PNG, JPEG, WebP, BMP, GIF, TIFF) as lists, one item per file, so downstream nodes run once per image. |
| Save Image | `graft.core@1.2/SaveImage` | Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. |

### Size

| Node | Type | What it does |
|---|---|---|
| Resolution preset | `graft.utils@1.0/ResolutionPreset` | Width and height for a model family from an aspect ratio and a size in megapixels (1 = 1024x1024 pixels), both sides rounded to the family's pixel multiple (8 for SD 1.5 and SDXL, 16 for the transformer families). |

### Transform

| Node | Type | What it does |
|---|---|---|
| Crop Image | `graft.core@1.0/ImageCrop` | Cut a rectangle out of an image, losslessly, with an optional mask cut the same way. |
| Flip | `graft.utils@1.0/Flip` | Mirror the image horizontally, vertically or both. |
| Image concat | `graft.utils@1.0/ImageConcat` | Join a list of images into one, side by side (right) or stacked (down). |
| Image grid | `graft.utils@1.0/ImageGrid` | Lay a list of images out in rows of `columns`, left to right then top to bottom. |
| Rotate | `graft.utils@1.0/Rotate` | Rotate counter-clockwise by an angle in degrees around the centre. |
| Scale Image | `graft.core@1.0/ImageScale` | Resize an image to a size or by a factor, with an optional mask scaled the same way. |
| Scale image for Kontext | `graft.core@1.0/FluxKontextImageScale` | Scale an image to the Kontext training resolution closest to its aspect ratio (Lanczos), so the reference encodes at a size the model knows. |
| Sweep values | `graft.utils@1.0/SweepValues` | Turn two comma-separated lists of numbers (the x and y axis of a sweep) into the lists a Map node needs: one entry per grid cell, row by row (every y with every x). |
| Transform | `graft.utils@1.0/Transform` | Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) and translate on a same-size black canvas, in that order. |
| Translate | `graft.utils@1.0/Translate` | Move the image by (x_offset, y_offset) pixels on a same-size black canvas; what moves off the edge is cut. |
| XY grid | `graft.utils@1.0/XYGrid` | An image grid with a label above every column and beside every row, for comparing a sweep. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Tiled Upscale | `graft.core@1.0/TiledUpscale` | Upscale an image and re-render it tile by tile at a low denoise (Ultimate-SD-Upscale style): each tile with its context goes through VAE encode, the sampler and VAE decode and is pasted back with a feathered mask. |
| Upscale with Model | `graft.core@1.0/UpscaleWithModel` | Upscale an image with an upscaling model, in overlapping tiles blended across the overlap. |

## Mask

### General

| Node | Type | What it does |
|---|---|---|
| Feather Mask | `graft.core@1.0/MaskFeather` | Soften the edge of a mask with a Gaussian blur; the radius is in pixels (sigma = radius / 2). |
| Grow Mask | `graft.core@1.0/MaskGrow` | Grow a mask by a number of pixels, or shrink it with a negative number. |
| Split Detections | `graft.detect@1.0/SplitDetections` | One mask per detected instance, as a list: ordered left to right, by area (largest first) or by confidence, keeping at most `limit` (0 keeps all). |

### Info

| Node | Type | What it does |
|---|---|---|
| Mask info | `graft.core@1.0/MaskInfo` | The width, height and batch size of a mask, as numbers to wire into other nodes. |

## Detail and Restore

### General

| Node | Type | What it does |
|---|---|---|
| Face Detailer | `graft.detect@1.1/FaceDetailer` | Find every face, redraw each one at a higher resolution with an inpainting pass and paste it back. |

### Crop and Stitch

| Node | Type | What it does |
|---|---|---|
| Crop to Mask | `graft.core@1.0/CropToMask` | Cut the part of the image around a mask (its bounding box plus padding, widened to a square where the image allows) and resize it so its long side is the target side, each side a multiple of `multiple_of`. |
| Stitch Crops | `graft.core@1.0/StitchCrops` | Paste processed crops back into the base image, each resized to the region it was cut from and blended with its mask softened by `feather` pixels. |

### Detect and Segment

| Node | Type | What it does |
|---|---|---|
| Detect | `graft.detect@1.0/Detect` | Find objects with an ultralytics detector (box or segmentation model). |
| SAM Segment | `graft.detect@1.0/SamSegment` | Refine detections with Segment Anything: every box (plus a point at its centre) becomes the prompt of one mask. |

## Control

### Preprocessors

| Node | Type | What it does |
|---|---|---|
| Canny Edges | `graft.control@1.0/Canny` | Canny edge map for ControlNets: white edges on black, same size as the input. |
| Depth Map | `graft.control@1.0/DepthMap` | Depth Anything V2 depth map for ControlNets: relative inverse depth normalised to 0..1 per image, near = white. |
| Line Art | `graft.control@1.0/Lineart` | Line art map for ControlNets from a line-art generator (realistic or coarse weights). |
| OpenPose (DWPose) | `graft.control@1.0/OpenPose` | Whole-body pose map for ControlNets: DWPose keypoints drawn in the OpenPose colours (body, hands, face). |
| Soft Edges (HED) | `graft.control@1.0/SoftEdge` | HED soft edge map for ControlNets, white edges on black. |
| Tile Resample | `graft.control@1.0/TileResample` | The control image of a tile ControlNet: the image scaled down by `downscale` and back up, then blurred by `blur` (sigma in pixels at the working resolution). |

## Video

| Node | Type | What it does |
|---|---|---|
| Load Video | `graft.media@1.0/LoadVideo` | Decode a video file (ffmpeg) into a batch of frames. |
| Save Video | `graft.media@1.0/SaveVideo` | Encode the frames to `<prefix>_NNNNN.mp4` or `.webm` in the output folder (ffmpeg: H.264 yuv420p with fast start, or VP9; H.265 and AV1 when the build has them). |

## Audio

| Node | Type | What it does |
|---|---|---|
| Load Audio | `graft.media@1.0/LoadAudio` | Read an audio file, optionally trimmed to a time range. |
| Save Audio | `graft.media@1.0/SaveAudio` | Write audio to `<prefix>_NNNNN.<format>` in the output folder: flac and wav are lossless, mp3 and opus follow the quality (0-100). |

## Text and Prompts

### Combine

| Node | Type | What it does |
|---|---|---|
| String Concat | `graft.std@1.0/StringConcat` | Joins the parts with a separator. |
| String Template | `graft.std@1.0/StringTemplate` | Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces. |

### Load

| Node | Type | What it does |
|---|---|---|
| Load Text | `graft.media@1.0/LoadText` | Read a text file (txt, md, json, csv) and/or pasted text. |

### Select and Random

| Node | Type | What it does |
|---|---|---|
| Dynamic String | `graft.utils@1.0/DynamicString` | Pick one line of a multi-line list. |
| Random Choice | `graft.std@1.0/RandomChoice` | Picks entries from a bank given as text and/or as a file (one entry per line; entries separated by --- may span lines). |
| Random Line from File | `graft.utils@1.0/RandomLineFromFile` | Pick one non-blank line of a text file. |
| Round Robin | `graft.utils@1.0/RoundRobin` | Walk through a list, giving every item the same number of runs before moving to the next. |
| Style preset | `graft.utils@1.0/StylePreset` | Wrap a prompt in a named style (a template with a negative prompt). |
| Tag Selector | `graft.utils@1.0/TagSelector` | Look a key up in a table of sections. |
| Wildcard | `graft.std@1.0/Wildcard` | Expands {a\|b\|c} alternatives and __bank__ references with a seeded random stream. |

## Preview and Compare

### General

| Node | Type | What it does |
|---|---|---|
| Preview Audio | `graft.media@1.0/PreviewAudio` | Show audio in the viewer: wav, flac, mp3 and ogg vorbis are copied to the temp folder as they are, anything else is transcoded to FLAC so the app can decode it. |
| Preview Image | `graft.core@1.0/PreviewImage` | Show images in the viewer without saving them to the output folder (temporary PNG files, no embedded graph). |
| Preview Latent | `graft.media@1.0/PreviewLatent` | A fast approximate picture of a latent, with no VAE: the architecture's latent-to-RGB map (the core pack's fitted preview maps), enlarged 8x with bilinear filtering. |
| Preview Mask | `graft.media@1.0/PreviewMask` | Show a mask as an 8-bit grayscale PNG (white = 1), or, in overlay mode, as the image with the mask tinted on top (the colour's alpha scales the tint). |
| Preview Text | `graft.std@1.0/PreviewText` | Shows the text inline and in Outputs (a session-temp text file). |
| Preview Value | `graft.std@1.0/PreviewAny` | Shows any value inline and in Outputs: constants as JSON, worker values (images, models, …) by their metadata, never their bytes. |
| Preview Video | `graft.media@1.0/PreviewVideo` | Encode the frames to a temporary mp4 (H.264, or webm VP9 when the build has no libx264) with an optional audio track and a poster frame, so the viewer can play them without saving to the output folder. |

### Compare

| Node | Type | What it does |
|---|---|---|
| Compare Images | `graft.media@1.0/CompareImages` | Show image batch A against image batch B in a compare viewer (wipe, side by side, difference or onion skin). |
| Compare Videos | `graft.media@1.0/CompareVideos` | Encode two frame batches as preview videos (as Preview video does) and show them in a compare viewer (wipe or side by side), played in sync by time. |

## Sweep

| Node | Type | What it does |
|---|---|---|
| XY sweep: CFG and steps | `graft.utils@1.0/XYCfg` | One image per CFG scale (x) and step count (y) in a labelled grid. |
| XY sweep: LoRA strength | `graft.utils@1.0/XYLora` | One image per LoRA strength (x) and CFG scale (y) in a labelled grid. |
| XY sweep: seed | `graft.utils@1.0/XYSeed` | One image per seed (x) and CFG scale (y) in a labelled grid. |
| XY sweep: steps | `graft.utils@1.0/XYSteps` | One image per step count (x) and CFG scale (y) in a labelled grid. |

## Utilities

### Flow

| Node | Type | What it does |
|---|---|---|
| If | `graft.flow@1.0/If` | Evaluates only the chosen body (`then` or `else`) and what only it reads. |
| Loop | `graft.flow@1.0/Loop` | Runs the body `count` times in sequence; state_* outputs feed the next iteration, collect_* outputs are gathered into lists. |
| Map | `graft.flow@1.0/Map` | Runs the body once per element of the `over` inputs (lists zip; a one-element list broadcasts). |
| Retry | `graft.flow@1.0/Retry` | Runs the body with seed + attempt until it accepts; effect nodes run only for the accepted attempt. |

### Lists

| Node | Type | What it does |
|---|---|---|
| List Index | `graft.std@1.0/ListIndex` | The item at index; a negative index counts from the end. |
| List Length | `graft.std@1.0/ListLength` | The number of items. |
| Make List | `graft.std@1.0/MakeList` | Collects the items into a list. |

### Logic

| Node | Type | What it does |
|---|---|---|
| Compare | `graft.std@1.0/Compare` | Compares two Int, Float or String values (strings by Unicode code points). |
| Switch | `graft.std@1.0/Switch` | Passes on values.<index>; only that input is evaluated. |

### Math

| Node | Type | What it does |
|---|---|---|
| Math | `graft.std@1.0/Math` | Arithmetic on a and b (abs, floor, ceil and round read only a). |

### Memory

| Node | Type | What it does |
|---|---|---|
| Free VRAM | `graft.std@1.0/FreeVRAM` | Passes its value on after freeing VRAM: models not in use (and not kept loaded) leave the GPU, then the GPU cache is emptied. |
| Unload Model | `graft.std@1.0/UnloadModel` | Unloads exactly the models wired in (VRAM and RAM) once every other node that uses them has finished, then passes the trigger on. |

### Primitives

| Node | Type | What it does |
|---|---|---|
| Bool | `graft.std@1.0/Bool` | A constant Bool. |
| Float | `graft.std@1.0/Float` | A constant Float. |
| Int | `graft.std@1.0/Int` | A constant Int. |
| Seed | `graft.std@1.0/Seed` | A seed: fixed, random for every run, or incrementing; the compiler fixes it and records the value. |
| String | `graft.std@1.0/String` | A constant String. |
