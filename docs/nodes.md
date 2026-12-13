# Nodes

Graft ships 113 nodes in 7 built-in packs: `graft.control` (8), `graft.core` (38), `graft.detect` (4), `graft.flow` (4), `graft.media` (11), `graft.std` (19), `graft.utils` (29). `graft.std` and `graft.flow` are written in Rust and run inside the engine; the others are Python plugins that run in a worker.

This page is generated from the node catalog (`graft nodes list --json`) and follows the categories of the Add Node menu. For the ports, types and defaults of a node, run `graft nodes describe <type>`, for example:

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
- [Utilities](#utilities)

## Loaders

### Checkpoint

| Node | Type | What it does |
|---|---|---|
| Load checkpoint | `graft.core@1.0/LoadCheckpoint` | Load an SDXL single-file checkpoint as UNet, both text encoders and VAE. |

### Diffusion Model

| Node | Type | What it does |
|---|---|---|
| Load diffusion model | `graft.core@1.0/LoadDiffusionModel` | Load a FLUX.1 dev or schnell transformer from a single file (bf16 / fp8 safetensors or GGUF). |

### LoRA

| Node | Type | What it does |
|---|---|---|
| Load LoRA | `graft.core@1.0/LoadLoRA` | Patch a model (and its text encoders) with a LoRA: kohya, LyCORIS LoCon (with Tucker), LoHa, LoKr, full diff and DoRA, on SDXL and FLUX (kohya, XLabs and diffusers / ai-toolkit layouts). |

### Text Encoders

| Node | Type | What it does |
|---|---|---|
| Load FLUX text encoders | `graft.core@1.0/LoadFluxTextEncoders` | Load CLIP-L and T5-XXL (fp16, fp8 or GGUF, kept in the file's format) as the FLUX text encoders. |
| Set CLIP last layer | `graft.core@1.0/ClipSetLastLayer` | Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, -2 the penultimate (the SDXL default). |

### Upscale Model

| Node | Type | What it does |
|---|---|---|
| Load upscale model | `graft.core@1.0/LoadUpscaleModel` | Read an image upscaling model (ESRGAN family, SwinIR, and the other architectures spandrel supports). |

### VAE

| Node | Type | What it does |
|---|---|---|
| Load VAE | `graft.core@1.0/LoadVAE` | Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the FLUX autoencoder (16 channels). |

## Sampling

### General

| Node | Type | What it does |
|---|---|---|
| Sampler | `graft.core@1.1/Sampler` | Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX flow). |

### Advanced

| Node | Type | What it does |
|---|---|---|
| Sampler (advanced) | `graft.core@1.1/SamplerAdvanced` | Sampler over a slice of the step schedule: start and end step, optional initial noise, and the latent at the end step with its leftover noise for chaining samplers. |

### Schedulers and Sigmas

| Node | Type | What it does |
|---|---|---|
| Set flow shift | `graft.core@1.0/SetFlowShift` | Override a FLUX model's time shift: dynamic (mu linear in image tokens from base_shift at 256 to max_shift at 4096) or fixed (mu = shift at every size). |

## Conditioning

### Combine and Concat

| Node | Type | What it does |
|---|---|---|
| Combine conditioning | `graft.core@1.0/ConditioningCombine` | Several conditionings as one: every entry is evaluated at sampling and the predictions are averaged by their strengths. |
| Concat conditioning | `graft.core@1.0/ConditioningConcat` | Append the tokens of `from` (its first entry) to every entry of `to` along the token axis; pooled output and extras stay those of `to`. |

### ControlNet

| Node | Type | What it does |
|---|---|---|
| Apply ControlNet | `graft.control@1.0/ApplyControlNet` | Guide sampling with a ControlNet and a control map. |

### Guidance

| Node | Type | What it does |
|---|---|---|
| FLUX guidance | `graft.core@1.0/FluxGuidance` | Set the distilled guidance value of every entry of a FLUX conditioning (FLUX dev; schnell ignores it). |

### IP-Adapter

| Node | Type | What it does |
|---|---|---|
| Apply IP-Adapter | `graft.control@1.0/ApplyIPAdapter` | Prompt with reference images through an IP-Adapter: the positive side gets the image tokens, the negative the uncond tokens. |

### Text Encode

| Node | Type | What it does |
|---|---|---|
| Text encode (FLUX) | `graft.core@1.0/TextEncodeFlux` | Encode a prompt for FLUX: CLIP-L pooled output plus the T5-XXL sequence padded to max_length tokens (512 for dev, 256 for schnell; auto picks it from the sampler's model). |
| Text encode (SDXL) | `graft.core@1.0/TextEncodeSDXL` | Encode a prompt with both SDXL text encoders: (word:1.2) and [word] weights, BREAK, 75-token chunks, and the size / crop / target micro-conditioning. |

## Latent

### Batch

| Node | Type | What it does |
|---|---|---|
| Batch latents | `graft.core@1.0/LatentBatch` | Concatenate latents into one batch; later items are resized to the first one's size (bilinear). |

### Empty Latent

| Node | Type | What it does |
|---|---|---|
| Empty latent | `graft.core@1.0/EmptyLatent` | A zero latent of the given size for text-to-image. |

### Inpaint

| Node | Type | What it does |
|---|---|---|
| Set latent noise mask | `graft.core@1.0/SetLatentNoiseMask` | Attach an inpaint mask (1 = repaint, 0 = keep) to a latent; samplers keep the unmasked region on the original. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Upscale latent | `graft.core@1.0/LatentUpscale` | Resize a latent by a factor or to a pixel size (the hires-fix building block). |

### VAE Encode and Decode

| Node | Type | What it does |
|---|---|---|
| VAE decode | `graft.core@1.0/VAEDecode` | Decode a latent into an image. |
| VAE encode | `graft.core@1.0/VAEEncode` | Encode an image into a latent (the distribution mean, so it is deterministic). |

## Image

### Adjust

| Node | Type | What it does |
|---|---|---|
| Adjust colors | `graft.core@1.0/ColorAdjust` | Basic colour correction. |
| Apply LUT | `graft.core@1.0/ApplyLUT` | Apply a .cube colour lookup table (3-D with trilinear interpolation, or 1-D) and blend it in by strength. |
| Color adjust | `graft.utils@1.0/SimpleColorAdjust` | Brightness, contrast, saturation and sharpness as Pillow enhancement factors: 1.0 leaves the image unchanged, 0 is black / grey / flat / blurred, 2 doubles the effect. |
| Color ramp | `graft.utils@1.0/ColorRamp` | Map the brightness (mean of R, G and B) of the image onto a two-colour ramp. |
| Levels | `graft.utils@1.0/SimpleLevels` | Input black point, white point and gamma: (x - black) / (white - black), clipped to 0..1, then x ** (1 / gamma). |
| Split toning | `graft.utils@1.0/SplitToning` | Tint the highlights and the shadows with different colours. |

### Batch and List

| Node | Type | What it does |
|---|---|---|
| Batch to list | `graft.core@1.0/BatchToList` | Turn a batch (images, masks or latents) into a list with one item per batch entry, so downstream nodes run once per entry. |
| Image batch | `graft.core@1.0/ImageBatch` | Join images and batches into one batch, in input order. |
| List to batch | `graft.core@1.0/ListToBatch` | Join a list of images, masks or latents into one batch, in list order (sizes follow the first item). |

### Blend and Composite

| Node | Type | What it does |
|---|---|---|
| Blend images | `graft.utils@1.0/Blend` | Blend image B over image A with a blend mode and an opacity (8-bit Pillow blend modes). |
| Composite images | `graft.core@1.0/ImageComposite` | Place a source image on a destination at (x, y) with a blend mode, an opacity and an optional mask (the mask has the source's size; other sizes are resampled). |

### Effects

| Node | Type | What it does |
|---|---|---|
| Blur | `graft.utils@1.0/Blur` | Gaussian or box blur with a radius in pixels (0 leaves the image unchanged). |
| Chromatic aberration | `graft.utils@1.0/ChromaticAberration` | Shift the red channel by (strength, angle) and the blue channel the opposite way. |
| Color filter | `graft.utils@1.0/ColorFilter` | Sepia, grayscale or hard black-and-white (threshold 128), mixed with the original by intensity. |
| Edge enhance | `graft.utils@1.0/EdgeEnhance` | Edge enhance, edge enhance more, or find edges (an edge map). |
| Glare | `graft.utils@1.0/Glare` | Glow: keep the pixels brighter than the threshold (mean of R, G, B), blur them with a Gaussian of blur_radius and add the result to the image scaled by intensity. |
| Grain | `graft.utils@1.0/Grain` | Add film grain: Gaussian (sigma = intensity x 255) or uniform noise, grey or per channel. |
| Invert | `graft.utils@1.0/Invert` | Invert the colours (negative). |
| Pixelate | `graft.utils@1.0/Pixelate` | Shrink to 1/pixel_size of the size with nearest sampling and scale back up (nearest: hard blocks, bilinear: soft blocks). |
| Posterize | `graft.utils@1.0/Posterize` | Keep only the top N bits of every channel (1 to 8). |
| Sharpen | `graft.utils@1.0/Sharpen` | A fixed sharpen kernel, or an unsharp mask with radius, percent and threshold. |
| Vignette | `graft.utils@1.0/Vignette` | Darken towards the corners. |

### Load and Save

| Node | Type | What it does |
|---|---|---|
| Compress and save | `graft.utils@1.0/CompressAndSave` | Save every image of the batch to the output folder as `<filename>_NNNNN.<ext>` in JPEG, PNG or WebP. |
| Load image | `graft.core@1.0/LoadImage` | Read an image file. |
| Save image | `graft.core@1.0/SaveImage` | Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. |

### Transform

| Node | Type | What it does |
|---|---|---|
| Crop | `graft.utils@1.0/Crop` | Cut a rectangle out of the image. |
| Crop image | `graft.core@1.0/ImageCrop` | Cut a rectangle out of an image. |
| Flip | `graft.utils@1.0/Flip` | Mirror the image horizontally, vertically or both. |
| Rotate | `graft.utils@1.0/Rotate` | Rotate counter-clockwise by an angle in degrees around the centre. |
| Scale | `graft.utils@1.0/Scale` | Resize by a factor (scale_x, scale_y), by a percentage (scale_x and scale_y are percent) or to exact dimensions. |
| Scale image | `graft.core@1.0/ImageScale` | Resize an image to a size or by a factor. |
| Transform | `graft.utils@1.0/Transform` | Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) and translate on a same-size black canvas, in that order. |
| Translate | `graft.utils@1.0/Translate` | Move the image by (x_offset, y_offset) pixels on a same-size black canvas; what moves off the edge is cut. |

### Upscale

| Node | Type | What it does |
|---|---|---|
| Tiled upscale | `graft.core@1.0/TiledUpscale` | Upscale an image and re-render it tile by tile at a low denoise (Ultimate-SD-Upscale style): each tile with its context goes through VAE encode, the sampler and VAE decode and is pasted back with a feathered mask. |
| Upscale with model | `graft.core@1.0/UpscaleWithModel` | Upscale an image with an upscaling model, in overlapping tiles blended across the overlap. |

## Mask

| Node | Type | What it does |
|---|---|---|
| Feather mask | `graft.core@1.0/MaskFeather` | Soften the edge of a mask with a Gaussian blur; the radius is in pixels (sigma = radius / 2). |
| Grow mask | `graft.core@1.0/MaskGrow` | Grow a mask by a number of pixels, or shrink it with a negative number. |
| Split detections | `graft.detect@1.0/SplitDetections` | One mask per detected instance, as a list: ordered left to right, by area (largest first) or by confidence, keeping at most `limit` (0 keeps all). |

## Detail and Restore

| Node | Type | What it does |
|---|---|---|
| Face detailer | `graft.detect@1.1/FaceDetailer` | Find every face, redraw each one at a higher resolution with an inpainting pass and paste it back. |

### Crop and Stitch

| Node | Type | What it does |
|---|---|---|
| Crop to mask | `graft.core@1.0/CropToMask` | Cut the part of the image around a mask (its bounding box plus padding, widened to a square where the image allows) and resize it so its long side is the target side, each side a multiple of `multiple_of`. |
| Stitch crops | `graft.core@1.0/StitchCrops` | Paste processed crops back into the base image, each resized to the region it was cut from and blended with its mask softened by `feather` pixels. |

### Detect and Segment

| Node | Type | What it does |
|---|---|---|
| Detect | `graft.detect@1.0/Detect` | Find objects with an ultralytics detector (box or segmentation model). |
| SAM segment | `graft.detect@1.0/SamSegment` | Refine detections with Segment Anything: every box (plus a point at its centre) becomes the prompt of one mask. |

## Control

### Preprocessors

| Node | Type | What it does |
|---|---|---|
| Canny edges | `graft.control@1.0/Canny` | Canny edge map for ControlNets: white edges on black, same size as the input. |
| Depth map | `graft.control@1.0/DepthMap` | Depth Anything V2 depth map for ControlNets: relative inverse depth normalised to 0..1 per image, near = white. |
| Line art | `graft.control@1.0/Lineart` | Line art map for ControlNets from a line-art generator (realistic or coarse weights). |
| OpenPose (DWPose) | `graft.control@1.0/OpenPose` | Whole-body pose map for ControlNets: DWPose keypoints drawn in the OpenPose colours (body, hands, face). |
| Soft edges (HED) | `graft.control@1.0/SoftEdge` | HED soft edge map for ControlNets, white edges on black. |
| Tile resample | `graft.control@1.0/TileResample` | The control image of a tile ControlNet: the image scaled down by `downscale` and back up, then blurred by `blur` (sigma in pixels at the working resolution). |

## Video

| Node | Type | What it does |
|---|---|---|
| Load video | `graft.media@1.0/LoadVideo` | Decode a video file (ffmpeg) into a batch of frames. |
| Save video | `graft.media@1.0/SaveVideo` | Encode the frames to `<prefix>_NNNNN.mp4` or `.webm` in the output folder (ffmpeg: H.264 yuv420p with fast start, or VP9; H.265 and AV1 when the build has them). |

## Audio

| Node | Type | What it does |
|---|---|---|
| Load audio | `graft.media@1.0/LoadAudio` | Read an audio file, optionally trimmed to a time range. |
| Save audio | `graft.media@1.0/SaveAudio` | Write audio to `<prefix>_NNNNN.<format>` in the output folder: flac and wav are lossless, mp3 and opus follow the quality (0-100). |

## Text and Prompts

### Combine

| Node | Type | What it does |
|---|---|---|
| Concatenate string | `graft.utils@1.0/ConcatenateString` | Join the connected strings with a delimiter. |
| String concat | `graft.std@1.0/StringConcat` | Joins the parts with a separator. |
| String template | `graft.std@1.0/StringTemplate` | Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces. |

### Load

| Node | Type | What it does |
|---|---|---|
| Load text | `graft.media@1.0/LoadText` | Read a text file (txt, md, json, csv) and/or pasted text. |
| Load text | `graft.utils@1.0/LoadTextFile` | Read a text file (txt, md, csv, json) and output its contents as one string. |

### Select and Random

| Node | Type | What it does |
|---|---|---|
| Dynamic string | `graft.utils@1.0/DynamicString` | Pick one line of a multi-line list. |
| Random choice | `graft.std@1.0/RandomChoice` | Picks entries from a bank given as text and/or as a file (one entry per line; entries separated by --- may span lines). |
| Random line from file | `graft.utils@1.0/RandomLineFromFile` | Pick one non-blank line of a text file. |
| Round robin | `graft.utils@1.0/RoundRobin` | Walk through a list, giving every item the same number of runs before moving to the next. |
| Tag selector | `graft.utils@1.0/TagSelector` | Look a key up in a table of sections. |
| Wildcard | `graft.std@1.0/Wildcard` | Expands {a\|b\|c} alternatives and __bank__ references with a seeded random stream. |

## Preview and Compare

### General

| Node | Type | What it does |
|---|---|---|
| Preview audio | `graft.media@1.0/PreviewAudio` | Show audio in the viewer: wav, flac, mp3 and ogg vorbis are copied to the temp folder as they are, anything else is transcoded to FLAC so the app can decode it. |
| Preview image | `graft.core@1.0/PreviewImage` | Show images in the viewer without saving them to the output folder (temporary PNG files, no embedded graph). |
| Preview latent | `graft.media@1.0/PreviewLatent` | A fast approximate picture of a latent, with no VAE: the architecture's latent-to-RGB map (the core pack's fitted preview maps), enlarged 8x with bilinear filtering. |
| Preview mask | `graft.media@1.0/PreviewMask` | Show a mask as an 8-bit grayscale PNG (white = 1), or, in overlay mode, as the image with the mask tinted on top (the colour's alpha scales the tint). |
| Preview text | `graft.std@1.0/PreviewText` | Shows the text inline and in Outputs (a session-temp text file). |
| Preview value | `graft.std@1.0/PreviewAny` | Shows any value inline and in Outputs: constants as JSON, worker values (images, models, …) by their metadata, never their bytes. |
| Preview video | `graft.media@1.0/PreviewVideo` | Encode the frames to a temporary mp4 (H.264, or webm VP9 when the build has no libx264) with an optional audio track and a poster frame, so the viewer can play them without saving to the output folder. |

### Compare

| Node | Type | What it does |
|---|---|---|
| Compare images | `graft.media@1.0/CompareImages` | Show image batch A against image batch B in a compare viewer (wipe, side by side, difference or onion skin). |
| Compare videos | `graft.media@1.0/CompareVideos` | Encode two frame batches as preview videos (as Preview video does) and show them in a compare viewer (wipe or side by side), played in sync by time. |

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
| List index | `graft.std@1.0/ListIndex` | The item at index; a negative index counts from the end. |
| List length | `graft.std@1.0/ListLength` | The number of items. |
| Make list | `graft.std@1.0/MakeList` | Collects the items into a list. |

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
