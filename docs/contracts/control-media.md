# Contract: control and media (ControlNet, IP-Adapter, media nodes, previews, compare)

Code: `python/plugins/graft-control`, `python/plugins/graft-media`, `crates/graft-ui/src/media/`.
Scope: ControlNet and IP-Adapter for SDXL and FLUX.1,
preview nodes for every media kind, image and video compare nodes, and the video/audio basics they need.

## 1. Plugins and placement

| Plugin | Runs in | Contents | Requires |
|---|---|---|---|
| `graft.control` | Python worker, environment group `torch` | preprocessors, ApplyControlNet, ApplyIPAdapter, the sampling extensions that run them | `graft.core ^0.1` |
| `graft.media` | Python worker, group `torch` | video/audio/text load and save, SVG and material nodes, media previews, compare nodes, ffmpeg layer | `graft.core ^0.1` (preview matrices, image helpers) |
| `graft.std` | Rust, in-process | `PreviewText`, `PreviewAny` (§4.4) | — |
| app (`graft-ui::media`) | UI process | viewers by mime (video player, audio waveform + playback, mesh, splat, SVG, material, text/JSON/value), compare elements, node-body media slot API | — |

Both Python plugins share the core pack's environment group so `Image`, `Latent` and `Conditioning`
values never cross environments. Removing `graft.control` or `graft.media` removes only their own
nodes; no core node depends on them.

## 2. Types these packs use

- **A clip in a graph is a `Video`**: frames with their rate and, when there is one, the sound, in memory or as a file and a frame range that
  is read on demand ([types.md §1](types.md#1-types)). `LoadVideoClip` gives one, and the nodes that trim, crop, join, title, preview and save
  take one. Nodes that work on pictures take the frames as an `Image` batch: `VideoFrames` and `VideoFromFrames` of the core pack go
  between the two, the rate and the sound beside the frames.
- **Sound in a graph is an `Audio`**: samples at a sample rate. `LoadAudioClip` gives one; `AudioFromFile` and `EncodeAudio` go between an
  `Audio` and a file.
- **A file on disk is a `File<…>`**: what a loader reads, what a saved or previewed clip is, and what a node takes that copies streams or
  works on the container without decoding it (`RemuxVideo`, `MuxSubtitles`, `SetVideoTimecode`, `JoinVideoChunks`). The value has its concrete mime and media
  metadata in `FileValue.meta` (§5.1), so a port declared `File<video/*>` still records `video/mp4` in outputs.
- **The six older nodes** `LoadVideo`, `SaveVideo`, `PreviewVideo`, `LoadAudio`, `SaveAudio` and `PreviewAudio` pass frames or files instead of
  clips. They are deprecated: saved workflows run them as before, and new graphs use the nodes with `Clip` in their id (§4.4).
- **Opaque types** of `graft.control`: `graft.control.style_model`, `graft.control.clip_vision` and `graft.control.clip_vision_output`, for the FLUX
  Redux chain (`LoadStyleModel`, `LoadClipVision`, `ClipVisionEncode`, `ApplyStyleModel`). `graft.media` has none. ControlNet, IP-Adapter, identity and annotator files
  are `ModelFile<kind>` inputs of the nodes that use them (§3); the worker's model manager loads and keeps them by file hash.
- **A file of another family is refused while editing.** `type_params: {A: arch(from_model_file = "<port>")}` binds `A` to the file's detected
  arch, and the node's `Conditioning<A>` inputs then refuse the other family.
- **Constants.** `File<video/*>`, `File<audio/*>` and `File<text/*>` constants are `{"path", "sha256"?}` as for every `File` (types.md §5), so
  a loader's file input can be an interface input.

## 3. Model kinds and detection

Header-only, like types.md §6; every entry names its rule. Folder hints (ComfyUI layout): `controlnet`
and `controlnet/*` → `controlnet`, `ipadapter` → `ipadapter`, `clip_vision` → `clip_vision`,
`annotators` → `annotator`. Diffusers-layout folders (a `config.json` next to the weights) are indexed
by their weights file; the loader reads the sibling `config.json` as JSON (never code).

| kind / subtype | arch | Rule (key prefixes optional: `control_model.`, `controlnet.`) |
|---|---|---|
| `controlnet` / `sdxl` | `sdxl` | diffusers: `controlnet_cond_embedding.conv_in.weight` + `add_embedding.linear_1.weight` (2816 in); LDM: `input_hint_block.0.weight` + `zero_convs.0.0.weight` + `label_emb.0.0.weight` |
| `controlnet` / `sdxl_union` | `sdxl` | the sdxl rule + `task_embedding` or `control_type_proj.linear_1.weight` (diffusers `ControlNetUnionModel`) |
| `controlnet` / `sd15` | `sd15` | plugin rules (the built-in rules list SD 1.x as another family): diffusers `controlnet_cond_embedding.conv_in.weight` or LDM `input_hint_block.0.weight` + `zero_convs.0.0.weight`, with the first cross-attention key projection (`down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight` / `input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight`) 768 wide and no SDXL embedding; SD 2.x (1024) is listed as "SD 2.x ControlNet (not supported ...)" and refused by name |
| `controlnet` / `t2i_adapter` | `sd15` | plugin rules: full T2I-Adapter, original (`conv_in.weight` + `body.N.block1/block2/in_conv`) or diffusers (`adapter.conv_in.weight` + `adapter.body.N.resnets...`); the map has 1 or 3 channels (`conv_in` 64 x channels wide); light, SDXL and style adapters are refused |
| `controlnet` / `flux_xlabs` | `flux1` | `input_hint_block.0.weight` + `double_blocks.0.img_attn.qkv.weight` + `controlnet_blocks.0.weight` |
| `controlnet` / `flux_diffusers` | `flux1` | `controlnet_x_embedder.weight` + `transformer_blocks.0.attn.to_q.weight`; union when `controlnet_mode_embedder.weight` exists (recorded as capability `modes`) |
| `ipadapter` / `sdxl_base` | `sdxl` | `image_proj.proj.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs |
| `ipadapter` / `sdxl_plus` | `sdxl` | `image_proj.latents` + `image_proj.proj_in.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs (plus and plus-face share this layout) |
| `ipadapter` / `sd15_base` | `sd15` | plugin rule: `image_proj.proj.weight` + `image_proj.norm.weight` + `ip_adapter.1.to_k_ip.weight` with 768 inputs (base, light and vit-G releases) |
| `ipadapter` / `sd15_plus` | `sd15` | plugin rule: `image_proj.latents` + `image_proj.proj_in.weight` + `ip_adapter.1.to_k_ip.weight` with 768 inputs (plus and plus-face; the full-face MLP release is not loaded) |
| `ipadapter` / `flux_xlabs` | `flux1` | `double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight` + `ip_adapter_proj_model.proj.weight` (or `ip_adapter_proj_model.*`) |
| `clip_vision` / `vit_h`, `vit_l`, `vit_g`, `vit_b` | — | `vision_model.encoder.layers.0.self_attn.q_proj.weight` (hidden 1280 / 1024 / 1664 / 768) + `visual_projection.weight` |
| `clip_vision` / `eva02_clip` | — | a pickle in `clip_vision` whose name starts with `EVA02_CLIP` (never parsed here; PuLID's face encoder, read weights-only by the node) |
| `annotator` / `depth_anything_v2` | — | `backbone.embeddings.patch_embeddings.projection.weight` + `neck.` / `head.` keys (Hugging Face layout) or `pretrained.blocks.0.attn.qkv.weight` + `depth_head.` keys (original layout) |
| `annotator` / `dwpose_det`, `dwpose_pose` | — | `.onnx` files under `annotators` (never parsed; subtype from the file stem pattern `det` / `pose`, else unset) |
| `annotator` / `scrfd`, `yunet`, `arcface` | — | `.onnx` face models under `annotators`, subtype from the file stem |
| `annotator` / `lineart`, `lineart_coarse`, `lineart_anime`, `hed`, `pidinet`, `mlsd`, `upernet`, `bisenet` | — | pickles under `annotators`: kind from the folder; read weights-only (`graft_core.loading.pickled`), refused when they hold anything else |

Annotator files that are never parsed (pickles, ONNX) take their subtype from the name: `dwpose_det` for a `det` or `yolo*` stem, `dwpose_pose` for a `pose` stem or a pose model in a folder named `*pose*`, `scrfd` for `scrfd*` and InsightFace's `det_<digits>*`, `arcface` for `arcface`, `glintr*` and `w600k*`, `yunet`; `hed`, `pidinet`, `mlsd`, `upernet`, `bisenet`, `lineart_anime` (also `netG`), `lineart_coarse` (also `sk_model2`) and `lineart` (also `sk_model`) by stem, or by the folder of a `model` / `pytorch_model` file. Any other name gets no subtype (kind `annotator`). A node's file list leaves out only files whose subtype says they are something else; the node accepts any `annotator` file and validates the content when it builds the network.

`.onnx` is a new never-parsed format (ONNX graphs do not execute arbitrary code; onnxruntime runs them).

## 4. Nodes

Type ids `graft.control@1.0/…`, `graft.media@1.0/…`, `graft.std@1.x/…`. `A` is an arch variable.
Generated manifests are the final word on defaults and constraints; this table fixes ports and types.

### 4.1 Preprocessors (`graft.control`, category `control/preprocessors`)

Every preprocessor: `image: Image` in, `map: Image` out (RGB, same batch), `resolution: Int` (short side
the annotator runs at, default 1024, 0 = input size; the map is resized back to the input size), CPU or
GPU per `device: auto|gpu|cpu` (advanced). A pre-made map needs no node: wire any `Image` to
`ApplyControlNet.image`.

| node | extra inputs | notes |
|---|---|---|
| control/Canny | `low: Int = 100`, `high: Int = 200` (0–255) | OpenCV Canny on 8-bit luminance, white edges on black |
| control/DepthMap | `model: ModelFile<annotator>` (`depth_anything_v2`) | relative inverse depth normalised to 0..1 per image, near = white |
| control/Lineart | `model: ModelFile<annotator>` (`lineart` or `lineart_coarse`), `invert: Bool = true` | white lines on black |
| control/OpenPose | `detector, pose: ModelFile<annotator>` (`dwpose_det`, `dwpose_pose`), `body, hands, face: Bool` | DWPose whole-body keypoints drawn in the OpenPose colour convention; extra output `keypoints: String` (OpenPose-format JSON) |
| control/SoftEdge | `model: ModelFile<annotator>` (`hed`), `safe: Bool = true` | HED edges; safe = quantised + blurred as the reference preprocessor |
| control/TileResample | `downscale: Float = 1.0`, `blur: Float = 0.0` | down/up-sampled (and optionally blurred) copy for tile ControlNets |

### 4.2 ApplyControlNet (`graft.control`, category `control`)

| port | type | notes |
|---|---|---|
| `positive` | `Conditioning<A>` | |
| `negative` | `Conditioning<A>` (optional) | receives the same control (reference behaviour); leave unwired for FLUX without CFG |
| `control_net` | `ModelFile<controlnet>` | binds `A` (`from_model_file`) |
| `image` | `Image` | the control map (from a preprocessor or a pre-made map) in frame space |
| `strength` | `Float = 1.0` (0–2) | residual scale |
| `start_percent`, `end_percent` | `Float = 0.0 / 1.0` | active while the step's sigma lies in `[sigma(end), sigma(start)]` (`ModelSampling.percent_to_sigma`) |
| `control_type` | `String = auto` | union models only: `auto` (error when the model needs a type), `openpose`, `depth`, `hed`/`softedge`, `canny`, `lineart`, `normal`, `segment`, `tile`, `repaint`; ignored (with an Info log) for single-type models |
| `vae` | `Vae<A>` (optional) | required by `flux_diffusers` ControlNets (the hint is VAE-encoded at sampling size); error naming the port otherwise |
| `mask` | `Mask` (optional, advanced) | spatial weight on the residuals, frame space |
| `resize` | `String = crop` (`crop`, `fit`, `stretch`; advanced) | how the hint meets a latent of another aspect |
| `weight_dtype` | `String = auto` (`auto`, `fp16`, `bf16`, `fp32`, `fp8_e4m3fn`; advanced) | auto = fp16 for SDXL, bf16 for FLUX; fp8 = linear weights stored in fp8, cast per call to the compute dtype (fp16 SDXL, bf16 FLUX; `loading.quant.CastLinear`) |
| out `positive`, `negative` | `Conditioning<A>` | the inputs with one more control appended to every entry |

As built: the node runs on the CPU and loads nothing (it reads the file header into the descriptor); it
declares `models: [control_net]`; with `negative` unwired its `negative` output is empty (null). It refuses to run
when the core sampler has no extension hook, since the control would be ignored.

As built (FLUX.1): `control_net` may be an XLabs-layout or a diffusers-layout FLUX ControlNet (`describe_controlnet`
dispatches on the header). XLabs files are rebuilt as diffusers' `FluxControlNetModel` with a pixel `input_hint_block`
and 2x2 hint patches, through a key map checked against the module (a file tensor that maps nowhere, a module tensor
left unfilled or a shape mismatch is a load error listing them); config from the shapes. Diffusers-layout files read the
sibling `config.json` when it fits, else the shapes. `control_type`: XLabs files are single-type (ignored with an Info
line); diffusers-layout union files without `controlnet_mode_embedder` read the map as it is (type ignored with an Info
line); with the embedder, `control_type` is required and maps to the mode rows canny 0, tile 1, depth 2, openpose 4
(other names are refused with the list). `vae` missing on a diffusers-layout file is a `UserError` naming `vae`; on other
families it is ignored with an Info line.

Chaining ApplyControlNet stacks controls (residuals summed, each with its own strength and window). The
same conditioning works in a hires pass (hint resized to the new latent), in `TiledUpscale` (hint
cropped per tile) and in `FaceDetailer` (hint cropped to each detection) through the sampler's
`region` (§8). Typed `Conditioning<A>`, so an SDXL ControlNet can never meet FLUX conditioning.

### 4.3 ApplyIPAdapter (`graft.control`, category `control`)

| port | type | notes |
|---|---|---|
| `positive`, `negative` (optional) | `Conditioning<A>` | positive receives the image tokens, negative the uncond tokens; a negative that bypasses this node runs without image attention (documented, stronger effect) |
| `ipadapter` | `ModelFile<ipadapter>` | binds `A`; `sdxl_base` (ViT-H), `sdxl_plus` (plus, plus-face), `flux_xlabs` |
| `clip_vision` | `ModelFile<clip_vision>` | ViT-H for SDXL adapters, ViT-L/14 for the FLUX adapter; a mismatch is a clear error |
| `images` | `Image` | one or more reference images (a batch; `ImageBatch` to join) |
| `image_weights` | `String = ""` (advanced) | comma-separated per-image weights, empty = all 1 |
| `combine` | `String = concat` (`concat`, `average`, `norm_average`) | how several references merge |
| `weight` | `Float = 1.0` (−1–3) | |
| `weight_type` | `String = linear` | `linear`, `ease_in`, `ease_out`, `ease_in_out`, `reverse_in_out`, `weak_input`, `weak_output`, `weak_middle`, `strong_middle`, `style_transfer`, `composition`, `strong_style_transfer`, `style_and_composition` (SDXL; FLUX supports `linear`, `ease_*`, `reverse_in_out`) |
| `weight_composition` | `Float = 1.0` (advanced) | the composition weight of `style_and_composition` |
| `start_percent`, `end_percent` | `Float = 0.0 / 1.0` | as ApplyControlNet |
| `attn_mask` | `Mask` (optional) | where the reference applies, frame space |
| `crop` | `String = center` (`center`, `pad`, `stretch`; advanced) | preparation of the reference for the vision encoder (224 or 336 px per encoder config) |
| `noise` | `Float = 0.0` (advanced) | noise in the uncond image instead of zeros |
| out `positive`, `negative` | `Conditioning<A>` | |

Image encoding and projection run in this node (cached with it); the per-layer key/value projections run
in the sampler extension. Chaining stacks adapters (several references with different weights/types).

As built (SDXL): one adapter file gives two model-manager entries with their own loaders: the image projection
(`graft_control.ip_adapter_proj`: base `ImageProj`, image embeds -> 4 tokens; plus / plus-face `Resampler`, penultimate
hidden states -> 16 tokens; sizes from the shapes, the release key layout loaded as it is) runs in this node with the vision
encoder (`graft_control.clip_vision`: Hugging Face `CLIPVisionModelWithProjection`, or a full CLIP file whose text tower is
skipped; config from the sibling `config.json` when its shapes fit, else from the shapes) in fp16 on a GPU, fp32 on the CPU;
the per-layer projections (`graft_control.ip_adapter_layers`, fp16) are the descriptor on the `ip_adapter` record and load
with the UNet. `crop`: `center` sizes the short side to the encoder's `image_size` with the long side truncated (as the
reference CLIP image processor does) and crops the middle; `pad` pads to a square with the CLIP mean colour (zero after
normalisation); `stretch` resizes; bicubic with antialiasing, CLIP normalisation. Uncond: plus adapters encode an all-zero
encoder input (the reference implementation's zero image), base adapters use zero embeddings; `noise` > 0 replaces the zero
input by `noise` x a fixed-seed Gaussian image in normalised space (both kinds encode it). Several references: each is
projected, scaled by its `image_weights` entry, then `concat` joins the tokens (the uncond side repeats per reference),
`average` divides the weighted sum by the count, `norm_average` by the weight sum. `attn_mask` keeps its first mask when given
a batch. An encoder whose width does not fit the adapter (e.g. ViT-L for an SDXL adapter) is a `UserError` naming
`clip_vision`. The node runs on the GPU (`device: gpu`), declares `models: [ipadapter, clip_vision]`, and refuses to run
without the sampler hook.

As built (FLUX.1): `flux_xlabs` files (XLabs v2 layout, verified from the release's shapes) give the same two entries: the
projection is the base `ImageProj` read from `ip_adapter_proj_model.*` (ViT-L/14 `image_embeds` 768 -> 16 tokens x 4096, the T5
width), the layers are `double_blocks.<n>.processor.ip_adapter_double_stream_{k,v}_proj` (4096 -> 3072 with biases, one per double
block, bf16, the transformer's compute dtype). The release has no single-stream projections; a file with
`single_blocks.*.processor.*` tensors is refused as `Unsupported`. Encoding, crop, uncond (zero image embeds, or the noise input),
`image_weights` and `combine` are the SDXL base path's. `weight_type` takes `linear`, `ease_in`, `ease_out`, `ease_in_out` and
`reverse_in_out` along the 19 double blocks (the SDXL block selections are a `UserError` naming `weight_type`); a ViT-H encoder is
a `UserError` naming `clip_vision` (image embedding width 768 needed); an SDXL adapter on FLUX conditioning, or the reverse, is
refused by the arch check.

### 4.4 Previews and loaders (`graft.media`, `graft.std`)

Preview nodes are output nodes that write session-temp files (`ctx.temp_path`: `<session>/<job>/t<task>-<n>.<ext>`), so they appear as
`OutputKind::Preview` records inline on the node and in the Outputs tab. Save nodes write to the outputs
directory (`ctx.sink()`) with the usual sidecar manifest. The six video and audio nodes that pass frames and files ("deprecated") run as before in saved
workflows and are hidden from Add Node.

| node | inputs | outputs | notes |
|---|---|---|---|
| core/PreviewImage (exists) | `images: Image` | `files: List<File<image/png>>` | unchanged |
| media/LoadVideoClip (Load video), LoadAudioClip (Load audio) | `file`, the range; video also `resize`, `width`, `height`, `force_fps`, `mode: lazy\|memory` | `video: Video`; `audio: Audio` | typed values, the ones new graphs use; Video frames and Video from frames go between a Video and an image batch |
| media/SaveVideoClip (Save video), SaveAudioClip (Save audio) | `video: Video` / `audio: Audio`, and the options of SaveVideo and SaveAudio below (tags `title`, `prompt`, `lyrics`, `workflow` on audio); `fps: Float = 0` = the clip's | `file` | output nodes; what dropping a wire and "save this output" create |
| media/PreviewVideoClip (Preview video), PreviewAudioClip (Preview audio) | `video: Video` / `audio: Audio` | `file` | temp encode §5.2 |
| media/LoadVideo, deprecated | `file: File<video/*>` (widget `video`), `start_frame: Int = 0`, `frame_count: Int = 0` (0 = to the end), `every_nth: Int = 1`, `resize: none\|to_width\|to_height\|to_size`, `width, height: Int`, `force_fps: Float = 0` (0 = source), `load_frames: Bool = true` | `frames: Image`, `fps: Float`, `frame_count: Int`, `width, height: Int`, `duration: Float`, `audio: File<audio/*>`, `has_audio: Bool`, `source: File<video/*>`, `video: Video` | frames decoded by ffmpeg (rgb24); fps = source fps / every_nth (or forced); audio = the matching time range extracted losslessly to FLAC (a silent track of the clip's length when the source has none, `has_audio = false`); refuses a frame batch above a memory budget with a message naming `every_nth`, `frame_count`, `resize` and the lazy path; `video` = the same range as a lazy Video (below; it shares the decoded frames when `load_frames` is on); `load_frames` off decodes only the first frame into `frames`, so a clip of any length loads |
| media/SaveVideo (images to video), deprecated | `frames: Image`, `fps: Float = 24`, `audio: File<audio/*>` (optional), `filename_prefix: String`, `format: mp4\|webm\|gif\|webp\|apng\|prores`, `quality: Int = 80` (0–100), `codec: auto\|h264\|h265\|vp9\|av1` (advanced), `pixel_format: yuv420p\|yuv444p` (advanced), `preset: custom\|web_h264\|web_small\|web_vp9\|high_quality_h264\|archive_h265\|master_prores_hq\|master_prores_4444\|share_gif\|share_webp` (a preset overrides format, codec, quality and pixel format), `prores_profile: proxy\|lt\|standard\|hq\|4444` (advanced), `alpha: Mask` (optional; 1 = opaque; ProRes 4444, webp, apng), `loop: Int = 0` (plays of gif/webp/apng, 0 = forever), `ping_pong: Bool` (n frames become 2n−2), `dither: bayer\|floyd_steinberg\|sierra2_4a\|none` (gif), `lossless: Bool` (webp) | `file: File<video/*>` | output node; frames piped as rgb24 (rgba with an alpha mask) to ffmpeg; quality → CRF per codec; odd sizes padded to even; mp4 gets `+faststart`; gif uses palettegen/paletteuse (centisecond frame delays, so 24 fps reads back as 25); prores is `prores_ks` in a mov (4444 = yuva444p10le); `fps` only sets the written rate (no resampling); audio muxed (AAC in mp4, Opus in webm, PCM in prores, cut to the video length) and left out with a log note for gif/webp/apng |
| media/RemuxVideo | `file: File<video/*>`, `filename_prefix: String`, `format: mp4\|mov\|mkv\|webm`, `start: Float = 0`, `duration: Float = 0` (0 = to the end), `drop_audio: Bool`, `audio: File<audio/*>` (optional, replaces the sound) | `file: File<video/*>` | output node; stream copy of the picture (and of the source sound unless dropped or replaced; a replacement is encoded to AAC, Opus for webm); a start or duration cuts at the keyframe before it; a codec the container cannot hold is refused with ffmpeg's message |
| media/PreviewVideo, deprecated | `frames: Image`, `fps: Float = 24`, `audio: File<audio/*>` (optional) | `file: File<video/*>` | temp encode §5.2 |
| media/SplitVideoChunks | `video: Video`, `chunk_frames: Int = 120`, `overlap: Int = 0`, `job: String` (empty = the file's name), `resume: Bool = true` | `chunks: List<Video>`, `indexes: List<Int>`, `job: String`, `total: Int`, `remaining: Int` | `cache: none`; job folder `<outputs>/<job>-chunks/` with `plan.json` (source identity: path, size, mtime, range, size and fps; chunk ranges); a lazy video gives lazy chunks (nothing decoded); each chunk but the first starts `overlap` frames early; with `resume` the chunks whose marker and segment exist are left out of the lists; another plan, or `resume` off, empties the folder first |
| media/SaveVideoChunk | `video: Video`, `job: String`, `index: Int`, `format: mp4\|webm\|prores`, `quality: Int = 80`, `codec`, `pixel_format` (advanced) | `file: File<video/*>` | inside the Map body; drops the lead-in (`overlap` scaled by frames out / frames in), encodes without sound to `chunk_NNNNN.<ext>.part`, renames it, then writes the marker `chunk_NNNNN.json`; a lazy chunk is streamed |
| media/JoinVideoChunks | `job: String`, `chunks: List<File<video/*>>` (the Map's files: ordering only), `filename_prefix: String` (empty = job name), `sound: source\|none`, `audio: File<audio/*>` (optional, replaces the sound), `keep_chunks: Bool = true` | `file: File<video/*>` | output node; ffmpeg concat demuxer, picture stream-copied; a missing or unfinished chunk is a user error naming it; chunks of different format, codec, size or fps are refused; the source sound of the chunked range is cut from the source file (or from `audio.flac` in the job folder for an in-memory video) |
| media/LoadAudio, deprecated | `file: File<audio/*>` (widget `audio`), `start: Float = 0`, `duration: Float = 0` (0 = to the end) | `audio: File<audio/*>`, `sample_rate: Int`, `channels: Int`, `duration: Float` | untrimmed = the source path; trimmed = a FLAC in temp |
| media/SaveAudio, deprecated | `audio: File<audio/*>`, `filename_prefix: String`, `format: flac\|wav\|mp3\|opus`, `quality: Int = 80` | `file: File<audio/*>` | output node |
| media/PreviewAudio, deprecated | `audio: File<audio/*>` | `file: File<audio/*>` | temp copy (wav, flac, mp3, ogg vorbis kept; anything else to FLAC so the app can decode it) |
| media/LoadText | `file: File<text/*>` (optional, widget `text_file`, extensions txt md json csv), `text: String` (optional, multiline: pasted text), `skip_empty: Bool = true`, `comment_prefix: String = "#"`, `encoding: auto\|utf-8\|utf-16\|latin-1` (advanced) | `text: String`, `lines: List<String>` | file text, then pasted text after a newline; at least one must be set (`input.required` names both); `lines` drops empty lines and comment lines per the options |
| media/LoadSVG (Load SVG) | `file: File<image/svg+xml>` | `file` | checked to be well-formed SVG; entity declarations, over 16 MB or 100,000 elements are refused |
| media/SVGFromText (SVG from text) | `text: String` | `file` | the first `<svg>…</svg>` of the text (as a model writes it), with the SVG namespaces added when missing |
| media/PreviewSVG (Preview SVG) | `file` | `file` | output node: a copy in the session folder |
| media/SaveSVG (Save SVG) | `file`, `filename_prefix`, `folder` | `file` | output node: `<prefix>_NNNNN.svg`; an invalid file is refused |
| std/SvgToPng (SVG to PNG) | `file`, `width: Int`, `height: Int` (0 = from the drawing), `background: String` | `image: File<image/png>` | Rust, resvg; [std-nodes.md](std-nodes.md) |
| media/MakeMaterial (Make material) | `base_color: Image`, `normal`, `height`, `roughness`, `ao`, `metallic: Image` (optional), `normal_convention: opengl\|directx`, `tiling: Int = 1` (1-16) | `material: Opaque<graft.media.material>` | a map not given is flat, roughness 0.5, AO 1, height 0.5, no metal; maps are resized to the base colour's size; grey maps are the mean of the channels |
| media/SplitMaterial (Split material) | `material` | `base_color`, `normal`, `height`, `roughness`, `ao`, `metallic: Image`, `normal_convention: String`, `tiling: Int` | metallic is black where the material has none |
| media/SaveMaterial (Save material) | `material`, `filename_prefix`, `folder` | `file: File<application/vnd.graft.material+json>` | output node: a folder `<prefix>_NNNNN/` with the maps and `material.json` |
| media/LoadMaterial (Load material) | `file: File<application/vnd.graft.material+json>` | `material` | the `material.json` and the maps beside it (plain file names only) |
| media/PreviewMaterial (Preview material) | `material` | `file` | output node: the folder in the session folder |
| media/PreviewMask | `mask: Mask`, `image: Image` (optional), `mode: mask\|overlay`, `color: String = "#FF3B30AA"` (color widget) | `files: List<File<image/png>>` | mask = 8-bit grayscale (white = 1); overlay = the image with the mask tinted on top |
| media/PreviewLatent | `latent: Latent<A>` | `files: List<File<image/png>>` | fast approximate decode: the core pack's per-arch preview map (`preview_matrices.json`: linear, or the convolution map for SDXL), bilinear ×8 to pixel size; no VAE |
| std/PreviewText | `text: String` | `file: File<text/plain>` | Rust, in-process: graphs of primitives never start Python |
| std/PreviewAny | `value: T` (any type) | `file: File<application/vnd.graft.value+json>` | Rust, in-process; summary from the constant or the value's `ValueMeta` (§5.3); a worker value is never pulled to the host for it |

**Lazy videos and long clips.** `media/LoadVideoClip` (`mode: lazy\|memory`, default lazy) and `LoadVideo`'s `video` output give a
`graft.VideoValue` whose `source` names the file and frame range (types.md: lazy source); `frames` is decoded the first time a node
reads it (under the same memory budget, which names Split video into chunks when it refuses) and held only while a value still
references the tensor, and the sound stays in the file until read. `ValueMeta` describes a lazy value without decoding it; a
tensor bundle (another environment) decodes it. Save and Preview video stream a lazy value (decode and encode block by block,
bounded memory; `ping_pong` needs it in memory). A long clip goes `LoadVideoClip → SplitVideoChunks → Map (body: VideoFrames →
… → VideoFromFrames → SaveVideoChunk) → JoinVideoChunks`: the run queue prefers deeper tasks, so a chunk is normally finished before the
next one is decoded; every chunk is written as it finishes, and a stopped run resumes at the first unfinished chunk. Resume trusts the job
folder: changing the processing keeps the finished chunks until `resume` is turned off once or another job name is used. Seeks
are exact for constant-frame-rate files (time seek half a frame early, then counted); a variable-rate file decodes from its start
for every chunk.

### 4.5 Compare (`graft.media`, category `media/compare`)

| node | inputs | outputs | notes |
|---|---|---|---|
| media/CompareImages | `a: Image`, `b: Image`, `mode: wipe\|side_by_side\|difference\|onion` | `a: List<File<image/png>>`, `b: List<File<image/png>>` | output node, `view: compare {a, b, media: image, mode_input: mode}`; pairs by batch index (the shorter batch repeats its last item); B is not resized: the viewer aligns top-left and reports the size difference |
| media/CompareVideos | `a: Image`, `b: Image` (frame batches), `fps: Float = 24`, `fps_b: Float = 0` (0 = same), `audio_a, audio_b: File<audio/*>` (optional), `mode: wipe\|side_by_side` | `a: File<video/*>`, `b: File<video/*>` | output node, `view: compare {a, b, media: video, mode_input: mode}`; both encoded as PreviewVideo; playback synchronised by time |

`mode` is the initial mode; switching modes in a viewer is a `SetInput` on `mode` (one undo entry). Wipe
position, onion opacity, zoom and the playback position are view state, not document state.

### 4.6 Control node catalog as built

From the generated `graft.control` manifest (manifest_hash 13237fce9b98); where it differs from the tables above, the
manifest is right. Add Node shows two sections:

| section | node (title) | runs on | declared models |
|---|---|---|---|
| `control` | ApplyControlNet (Apply ControlNet) | CPU (reads the file header; the weights load with the sampler) | `control_net` |
| `control` | ApplyIPAdapter (Apply IP-Adapter) | GPU (vision encoder and projection) | `ipadapter`, `clip_vision` |
| `control/preprocessors` | Canny (Canny edges) | CPU always | — |
| `control/preprocessors` | DepthMap (Depth map (Depth Anything V2)) | GPU when there is one | annotator (`model`) |
| `control/preprocessors` | Lineart (Line art) | GPU when there is one | annotator (`model`) |
| `control/preprocessors` | OpenPose (OpenPose (DWPose)) | onnxruntime: CPU unless its CUDA provider is installed | annotators (`detector`, `pose`) |
| `control/preprocessors` | SoftEdge (Soft edges (HED)) | GPU when there is one | annotator (`model`) |
| `control/preprocessors` | TileResample (Tile resample) | CPU always | — |

- Every node is cached in memory and none is an output node: the maps are shown by wiring a `PreviewImage` (the example
  graphs do).
- Every preprocessor has `resolution: Int = 1024` (0–16384, step 8; 0 = input size) and an advanced `device`
  (`auto|gpu|cpu`), also Canny and TileResample, which ignore it. TileResample: `downscale` 1–16 (step 0.1), `blur` 0–64
  (Gaussian sigma in pixels). Canny `low` / `high` 0–255.
- The annotator pickers leave out files the registry knows to be something else; a file it does not know is still listed (kind `annotator`). One without the layout
  the node needs (checked on its tensors or folder, not on the registry subtype) is a `UserError` naming the file when the node runs.
- ApplyControlNet: `strength` is a 0–2 slider; `mask`, `resize` and `weight_dtype` are advanced; `vae` is an ordinary optional
  input. It carries an import mapping from the reference `ControlNetApplyAdvanced` (strength, start, end).
- ApplyIPAdapter: `weight` is a −1–3 slider; `image_weights`, `weight_composition` (−1–3), `crop` and `noise` (0–1) are
  advanced; `combine`, `weight_type` and `attn_mask` are not. No import mapping.
- Both apply nodes take `A` from their model file (`from_model_file`), so `graft validate` refuses a ControlNet or
  IP-Adapter of another family than the conditioning (`type.arch`, exit 2), before any worker starts.

## 5. Value formats

### 5.1 File metadata (`FileValue.meta`, carried as `ValueRepr::File.meta`)

`mime` (concrete, e.g. `video/mp4`), `width`, `height`, `fps`, `frames`, `duration_ms`,
`sample_rate`, `channels`, `has_audio`, `codec`, `role` (`preview`, `mask`, `overlay`,
`latent_preview`, `compare_a`, `compare_b`), `poster` (path of a PNG poster frame, videos). All
optional; viewers probe the file when a key is missing. The engine copies `mime`, `width`, `height`
and `duration_ms` into `OutputRecord` and the whole object into `OutputRecord.meta` (§9 core).

### 5.2 Preview and save encodings

- Preview video: mp4, H.264 (libx264, CRF 20, preset `veryfast`, yuv420p, `+faststart`), AAC 192 kb/s;
  when the ffmpeg build lacks libx264, webm with VP9 (CRF 32, `-b:v 0`) and Opus. A poster PNG (first
  frame, ≤ 512 px) is written next to it and named in `meta.poster`.
- Quality → CRF: h264/h265 `51 − quality × 0.33` rounded (80 → 25), vp9/av1 `63 − quality × 0.45`
  (80 → 27); 100 = visually lossless (h264 CRF 17 / vp9 CRF 15).
- Audio for viewers: wav, flac, mp3 or ogg vorbis (decodable by the app's pure-Rust decoder); other
  codecs are transcoded to FLAC by the preview node.
- Text: UTF-8 `text/plain`. Masks and latents: PNG (`role` says which).

### 5.3 Value summary (`application/vnd.graft.value+json`)

```json
{ "format": "graft.value", "version": 1, "type": "List<Int>", "summary": "List<Int> (3 items): 1, 2, 3",
  "value": [1, 2, 3], "meta": null, "truncated": false }
```

`value` is present for constant-capable types up to 64 KiB (longer: `truncated: true`, first items);
`meta` is the `ValueMeta` JSON for worker values (shapes, arch, model name/hash/patch count/prediction,
conditioning entries/tokens, VAE encoder capability, opaque summary). Model descriptors are summarised
by `ValueMeta::Model`; file paths inside descriptors are never written (manifests stay private).

### 5.4 Control and IP-Adapter data on conditioning entries

`CondEntry.extras` holds only top-level tensors or JSON (the worker's bundle codec), so each list is a
JSON key plus flat tensor keys. Entries keep their own lists through `ConditioningCombine` / `Concat`.

| key | value |
|---|---|
| `control` | JSON list, application order: `{"model": <descriptor>, "family": "sdxl"\|"sdxl_union"\|"flux_xlabs"\|"flux_diffusers", "strength", "start_percent", "end_percent", "control_type": <int>\|null, "resize", "vae": <Vae descriptor>\|null}` |
| `control.<i>.hint` | tensor `[B or 1, H, W, 3]` float32 0..1, CPU, frame space |
| `control.<i>.mask` | optional tensor `[B or 1, H, W]` float32 |
| `ip_adapter` | JSON list: `{"model": <descriptor>, "family": "sdxl_base"\|"sdxl_plus"\|"flux_xlabs", "weight", "weight_type", "weight_composition", "start_percent", "end_percent"}` |
| `ip_adapter.<i>.tokens` | tensor `[1, n, dim]`: image tokens for this side (uncond tokens on the negative) |
| `ip_adapter.<i>.mask` | optional tensor `[1, H, W]` float32, frame space |

`<descriptor>` follows node-catalog.md §4.3: `{"loader": "graft_control.loaders:<name>", "file":
{"sha256", "path"}, "dtype", "config": {…}}`, key = blake3(loader, file hash, dtype). Descriptors carry
host-resolved paths only inside worker values and caches, never in documents or manifests.

## 6. Widget kinds and node views

Added to the closed widget set (plugin-manifest.md §4), drawn by `graft-ui::media`:

| widget | on | shows |
|---|---|---|
| `video {}` | `File<video/*>` | pick / drop, poster, inline player (play, pause, scrub, loop, mute), frame-range overlay from sibling `start_frame` / `frame_count` / `every_nth` inputs when present |
| `audio {}` | `File<audio/*>` | pick / drop, waveform, play / pause / scrub, duration |
| `text_file {extensions}` | `File<text/*>` | pick / drop, scrollable monospace preview of the first 200 lines |
| `abc_score {}` | `String` (ABC notation) | lead sheet drawn as the text is typed (staff, notes, chord symbols, section labels), click a note to select its text, structure check (bar lengths, voice bar counts, ties), sine audition from the cursor's bar |
| `time_range {audio_port, start, end}` | `Float` (seconds) | a number row; the waveform of the audio file input `audio_port` shows the region and dragging on its ruler or edges writes `start` and `end` in one edit (one undo entry), snapped to the beat of a `bpm` input (Shift: free) |
| `lyrics {max_chars?, max_tokens?}` | `String` (song lyrics) | section tags (`[Verse]`, `[Chorus 2]`) on their own lines highlighted and listed as an outline (click: cursor on the tag), warnings for unknown tags, tags sharing a line with words and unclosed brackets, an insert-section strip, line breaks kept exactly, counts of sections, lines, characters and estimated tokens against the limits given (e.g. 4,096 characters for ACE-Step, 5,000 tokens for MiniMax Music) |
| `structured_caption {}` | `String` (music caption) | a form of genre, subgenre, BPM, key, scale, time signature, vocals, timbre, instruments, arrangement, mood, language and duration; the value is the composed caption below, shown under the form as it will be sent |

**Structured caption text.** One `Label: value` line per filled field, in this order: `Genre`, `Subgenre`,
`BPM`, `Key` (note and scale on one line: `Key: A minor`; a scale alone: `Key: minor`), `Time signature`,
`Vocals`, `Timbre`, `Instruments`, `Arrangement`, `Mood`, `Language`, `Duration` (`Duration: 30 s` when a
number of seconds). Lines the form does not know are kept, after its own. Nodes that feed a model with its own
caption layout (`MusicCaption`) read these labels; a caption typed by hand in this layout reads back into
the form (labels case-insensitive).

Defaults by type: `File<video/*>` → `video`, `File<audio/*>` → `audio`, `File<text/*>` → `text_file`.

New optional `NodeSpec.view` (closed set): `{"compare": {"a": <output port>, "b": <output port>,
"media": "image"|"video"|"audio", "mode_input": <input port>?}}` (audio: both waveforms stacked on one clock, A/B switches
at the same position, optional loudness matching), or `{"audio_range": {"source": <output port>, "start": <input port>,
"end": <input port>}}` (the sound of `source` with the region of two `Float` seconds inputs, written back in one edit when
dragged), or `{"stems": {"sources": [<output port>, ...]}}` (the audio outputs of the node as stacked lanes on one clock, one per
port that has a file, each with solo, mute and gain; the audio output sums the lanes, so the changes are heard at once; "Apply" writes the heard
lanes as nodes: a Gain per lane whose gain is not 0 dB, a Make list and a Mix audio list; a `PlaceAt` node fed straight from a lane's port
shows as a read-only bar on a "placed clips" lane). Output nodes without `view` show their latest output files inline, one viewer per mime (lists: a strip with the
selected item large).

The audio viewer (`graft-ui::media::audio`): a peak/RMS pyramid built off the UI thread (any zoom, one column per device
pixel; it grows in place for a streamed preview), Ctrl+wheel and buttons to zoom, Shift+wheel to pan, a time ruler (drag to
select a region, drag its edges, beat snap), the region loops while looping is on, a spectrogram toggle, and a readout of
the region (or the whole sound): timecodes, integrated loudness (BS.1770, gated) and peak and RMS in dBFS.

## 7. ffmpeg (Python and Rust, Windows-aware)

- Discovery order, same in the worker (`graft_media.ffmpeg`) and the app (`graft-ui::media::ffmpeg`):
  config `[media] ffmpeg = "<path>"` (and `ffprobe`), environment `GRAFT_FFMPEG` / `GRAFT_FFPROBE`,
  `PATH` (`ffmpeg.exe` on Windows), then the binary of the optional `imageio-ffmpeg` package in the
  plugin environment (worker only). The resolved path and version are logged once; a missing binary is a
  `UserError` naming the config key.
- Processes start with an argument vector, never a shell string; user paths are passed after `--`-safe
  options or as `file:` URLs so a name starting with `-` is never an option; `-nostdin`,
  `-hide_banner`, `-loglevel error`; stderr is captured and reported; on Windows
  `CREATE_NO_WINDOW`, paths through the long-path helper. Frames move through pipes (rgb24), not temp
  image files. A cancelled task kills its ffmpeg child.
- Licensing: builds with libx264 are GPL; Graft never links ffmpeg, it runs a user-installed or
  separately downloaded binary (open question for packaging, PLAN §8 style).

## 8. Sampling extension seam and how control uses it

The core pack's `graft_core/sampling/extensions.py` lets a pack act inside every sampling run; `sample()` calls it. A plugin gets the same names from
`graft_core.toolkit.sampling`, where they are **provisional**: a later 0.1.x may change them ([the promise](README.md#compatibility-in-01x)). The key or id it
registers starts with its own name (`acme_style.look`): names without a prefix are those of Graft's packs, and a name that another package has is refused.

```python
@dataclass(frozen=True)
class Region:                      # where the sampled latent sits in a larger frame, pixels
    x: int; y: int; width: int; height: int; frame_width: int; frame_height: int

@dataclass
class SampleInfo:                  # made by Graft; a later version can have more fields
    ctx: g.Context; model: g.ModelHandle; kind: str; arch: str     # kind: "discrete" | "flow"
    ms: ModelSampling                                              # incl. percent_to_sigma(p)
    sigmas: torch.Tensor; latent_shape: tuple[int, ...]            # of a joint latent: the picture part
    device: torch.device; dtype: torch.dtype; network: torch.nn.Module
    region: Region | None

class Extension(Protocol):                             # every method is optional; step values are tensors, or a PartState per part
    def sigmas(self, sigmas, ms) -> torch.Tensor: ...  # the schedule, before the first step
    def noise(self, noise, draw) -> torch.Tensor: ...  # the starting noise; draw(seed) gives another seed's
    def entries(self) -> list[ModelEntry]: ...         # joined into the sampler's ctx.models.use(...)
    def install(self) -> None: ...                     # e.g. attention processors; restore() always runs
    def restore(self) -> None: ...
    def kwargs(self, x_in, t, sigma, rows) -> dict[str, Any]: ...             # batch-aligned, per network call
    def model_call(self, call, x_in, t, sigma, rows, extra) -> Any: ...       # wraps the network call
    def entry_weights(self, entries, like, sigma) -> list | None: ...         # how the prompts of one side blend
    def mix(self, step: GuideStep) -> Any: ...         # replaces the CFG formula; one acts in a run
    def guide(self, step: GuideStep) -> Any: ...       # changes the guided estimate
    def idle(self) -> str | None: ...                  # after the run: why it had no effect

def register_extension(extras_key: str, factory: Callable[[SampleInfo, list[g.CondEntry]], Extension | None], *, title: str | None = None) -> None
def register_hook(hook_id: str, factory: Callable[[SampleInfo, dict[str, Any]], Extension | None], *, title: str | None = None) -> None
```

- `sample(..., region=None)` builds one extension per registered key present in any entry, keeps their
  entries resident with the network (same `use` scope as the LoRA patch set), calls `install` before the
  first step and `restore` in `finally`.
- Adapters pass `sigma` and merge `kwargs`: UNet `down_block_additional_residuals` and
  `mid_block_additional_residual` summed across extensions, `cross_attention_kwargs` merged; FLUX
  `controlnet_block_samples` / `controlnet_single_block_samples` expanded by each extension to the full
  block count (zeros where untouched), summed, passed with `controlnet_blocks_repeat=False`,
  (as built: XLabs residuals repeat in turn, block i gets residual `i % n`; diffusers-layout residual j covers blocks
  from `j * ceil(19 / n)`, block i gets `i // ceil(19 / n)`, as the reference applies each layout; dev guidance from the entry),
  `joint_attention_kwargs` merged. Rows without the extension's data get zeros.
- `Sampler` and `SamplerAdvanced` gain an optional `region: Opaque<graft.core.crop>` input (minor 1.1);
  `TiledUpscale` passes each tile's rectangle; the `FaceDetailer` subgraph wires `CropToMask.crop` to it.
- Control extension (`graft_control.sampling`): hint cropped to `region` (scaled from frame space),
  resized per `resize` to latent×8, cached per (control, size) for the run; window by
  `percent_to_sigma`; residuals × strength × mask (resized per resolution); stacked controls summed.
  IP-Adapter extension: decoupled cross attention `out = attn(q, k, v) + w_block · attn(q, k_ip, v_ip) ⊙
  mask` on every cross-attention layer (SDXL) or the image stream of double/single blocks (FLUX), weight
  per block from `weight_type`, window by sigma; processors swapped in `install`, restored in `restore`.
  (as built, SDXL: every `attn2` processor is wrapped, the layer's own processor runs unchanged and the image attention
  is added through `to_out` without its bias; adapter layers map to the UNet's cross-attention processors in registration
  order (down, up, mid, as the reference releases number them; checked against diffusers' converter on the whole UNet). Block
  identities come from the processor names: the 11 SDXL spatial transformers numbered in forward order (down, mid, up);
  `ease_*` / `reverse_in_out` scale 1.0 to 0.05 along that index, `weak_*` / `strong_middle` x0.2 per block kind, the
  InstantStyle types use `up_blocks.0.attentions.1` (style) and `down_blocks.2.attentions.1` (layout). Per call, rows sharing
  an adapter slot (same file, same position in the entry's list) run in one attention; rows without it get nothing. The mask
  is cut to `region` and resized (stretch, bilinear with antialiasing) to each layer's token grid. `kwargs` returns `{}`, so it
  merges with ControlNet residuals; a run whose adapters all have weight 0 builds no extension.)
  (as built, FLUX.1: the processor of every double block (`transformer_blocks.<i>.attn`) is wrapped; the block's own processor
  runs unchanged, then `w_block * attn(norm_q(to_q(x)), k_ip, v_ip) * mask` on the image stream (query after its RMS norm, before
  RoPE; no output projection) is returned as the block's third attention output, which diffusers' `FluxTransformerBlock` adds to
  the image stream after the feed-forward. This is the XLabs formula and diffusers 0.43's `FluxIPAdapterAttnProcessor` (bit-identical
  in a differential check); that class is not used as it is because it keeps the adapter weights inside the transformer, recomputes
  the joint attention and has no per-row batching, per-block weights or masks. Adapter layer i = double block i; single blocks are
  untouched. Per-block weights are applied in float32 as the references do. The mask is cut to `region` and resized to the packed
  token grid (`h/2 x w/2`, row-major as `pack`) and bounds where the image attention is injected. Works with fp8 and GGUF bases
  (the block's own `to_q` / `norm_q` are called), every memory mode, and a FLUX ControlNet in the same run.)
  (as built, FLUX.1 masks: injection masking alone does not confine a reference on FLUX, because the joint attention of later
  blocks lets the unmasked tokens read the changed masked ones. Calls with masked adapter slots are therefore composited on the
  packed tokens (`ipadapter/flux_regional.py`, forward hooks on the transformer installed and removed with the processors): one
  pass per masked slot on the sampler's latent (unmasked slots plus that slot), one adapter-free context pass whose input is the
  sampler's latent outside the masks and a per-row shadow latent inside them (the masked region as it would be without the masked
  adapters: it starts as the sampler's latent and follows the context prediction by an Euler step in sigma between calls), and
  `v = (1 - U) * v_ctx + sum_k U * m_k / sum_j m_j * v_k` (`m_k` per batch item, `U` the union clamped to 1). Outside the masks the
  prediction is that of a picture that never saw the reference (exact for euler without CFG; other samplers drift by their
  difference to an Euler step); inside, the reference applies with the rest as context. Cost: one extra transformer pass per masked
  slot and call; rows that the sampler puts in another batch chunk than the masked rows are not composited. Unmasked adapters run
  once as before. SDXL is unchanged: its cross attention keeps a mask local.)
- Low VRAM: control and adapter weights are model-manager entries (fp16/bf16, fp8 cast-on-call option)
  that follow the sampler's memory mode (`model_offload` moves them with the network; sequential offload
  applies the same block-level group offloading); annotators and the vision encoder run before sampling
  and are offloadable LRU entries; preprocessors at `device: cpu` never touch the GPU.

- (as built: `sample()` takes the model entry before the use, builds the extensions with `SampleInfo.network` set to
  it, joins every `entries()` to `use_model(..., joined=...)` (one `ctx.models.use` with the network, the LoRA patch set synced inside),
  refreshes `info.network` once the use is entered, installs in order and restores in `finally` in reverse; `Guided` calls every
  extension's `kwargs(x_in, t, sigma, rows)` before every network call and hands the merged dict to the adapter, which spreads it into
  the UNet / transformer call (FLUX adds `controlnet_blocks_repeat=False` when ControlNet lists are present); two extensions passing the
  same non-residual, non-dict argument is an error. `SampleInfo.sigmas` are on the sampling device; `dtype` is the UNet's parameter
  dtype (fp16 for fp8 storage) or FLUX's descriptor `compute_dtype`. A run without registered extras keys builds nothing and makes the
  same call as before (plain renders bit-identical). `percent_to_sigma` is `ModelSampling.percent_to_sigma`; `graft_control.window`
  uses it.)

## 9. UI media module (`crates/graft-ui/src/media/`)

```rust
pub enum MediaKind { Image, Mask, LatentPreview, Video, Audio, Mesh, Svg, Material, Splat, Text, Json, Value, Unknown }
pub fn kind_for(mime: &str, meta: &serde_json::Value) -> MediaKind;
pub struct MediaSource { pub path: PathBuf, pub mime: String, pub meta: serde_json::Value }
pub enum CompareMedia { Image, Video }
pub enum CompareMode { Wipe, SideBySide, Difference, Onion }
pub enum MediaEvent { ModeChanged(CompareMode), FileChosen(PathBuf), Error(String) }
/// Node-body slot: one entity per node, created by the canvas.
pub struct NodeMedia;   // Entity<NodeMedia>: set_sources, set_compare(a, b, media, mode), set_input_file
                        // (loader widgets), set_lod(Lod), set_visible(bool), emits MediaEvent
impl NodeMedia { pub fn preferred_height(&self, width: f32) -> f32 }  // design px, from tokens + aspect
/// Dock-size viewer for the Outputs tab, same sources and compare API.
pub struct MediaViewer;
pub fn ffmpeg() -> Result<FfmpegPaths, MediaError>;   // §7
```

Rules: geometry from tokens and file metadata only (the canvas never reads layout back); a full player
only at full LOD, a cached poster at compact LOD, nothing at silhouette; players pause when culled or
hidden, but for the sound of a running node with live inputs, whose player the canvas holds and feeds as the pieces come (provisional); a streamed sound
that runs dry is held by the output itself (20 ms fades, on again when a second is there), whether or not anything is drawn; at most four decoders run at once (others show posters); frames are decoded at display size,
shown as `RenderImage`s and released with `drop_image`; audio output goes to the default device, or
to a null sink when `GRAFT_AUDIO_OUT=null` (evidence runs never play sound); no raw design values
(`cargo xtask check-tokens`).

Mesh (`model/gltf-binary`, `model/gltf+json`, `model/obj`, `media/mesh/`): one triangle list (scene transforms applied), drawn on
the CPU. Parts are the glTF nodes that hold a mesh (named by the node, else the mesh, else "Part N") and the OBJ `o` / `g` groups;
an OBJ face of more than three corners keeps its own edges, so the wireframe draws polygons, not their triangulation. The dock draws
in a display mode (textured, solid, wireframe, solid + wireframe, colours, normals in the model's space as a normal map stores them,
parts, UV checker) with toggles (flat shading; back faces shown, culled or tinted; ground grid; axes; bounding box and its size, metres
for glTF; studio or flat lights; dark, light or checker background), picked from its toolbar or by keys while it has the keyboard, and
kept in `<data dir>/ui/mesh-view.json` (unknown or damaged: the defaults). The wireframe draws at most 2,000,000 edges (400,000 while
dragging) and says when it shows an even share. Node-body stills stay textured; textured pictures are those of 0.1.3, byte for byte.

SVG (`image/svg+xml`, dropped `.svg` files, `media/svg/`): its own viewer (`graft_std::svg`, resvg), never the picture decoder. It
renders at the screen's resolution at every zoom (wheel, drag, fit, 1:1), over a checkerboard, white or black, shows the source and
the size, element count and file size, and saves as SVG or as PNG (the drawing's size, 2×, 4×, 2048 or 4096 wide; over white or
black when that background is chosen, else transparent). A node body shows the whole drawing as a still. Scripts never run; only
raster data inside the file is drawn (no file or URL is read, nested SVG data is not drawn) and the viewer says when a file names
something outside it. Limits: 16 MB, 100,000 elements, 128 levels, 64 megapixels for an embedded or saved picture.

Material (`application/vnd.graft.material+json`, `media/material/`): a saved material's `material.json` (also a dropped or opened
`.json` file whose start says `"format": "graft.material"`; other JSON stays a text file). Its viewer draws the material on a
sphere, a plane or a cube with the mesh viewer's rasteriser and two lights plus a GGX highlight: the normal map (its green read by
the recorded convention), roughness, ambient occlusion and metallic; a flat, fully rough, non-metal material looks as the same
texture does in the mesh viewer. Drag turns the object, right-drag or Shift+drag the key light, the wheel zooms; 1×, 2× or 3×
tiling; one map alone; **Save…** copies all maps with a new `material.json`, or one map, byte for byte. A node body shows the
material on the sphere as a still. Outputs lists a material's folder once, under Images, and deleting it deletes its maps.

**A material on disk** (`material.json`, version 1): `format: "graft.material"` (first in the file), `version`, `name`,
`normal_convention: "opengl" | "directx"`, `tiling` (how often it repeats across a surface), `color_space: {"basecolor": "srgb"}`
and `maps`: `basecolor`, `normal`, `height` (16-bit grey), `roughness`, `ao` and, optionally, `metallic`, each a PNG file name
beside it (`<name>_<map>.png`); the grey maps and the normal map are linear.

## 10. Which viewer a file gets

`media::kind::kind_for` (node bodies, the Outputs dock's media slot) and `viewer::route::MediaKind::for_mime` (the Outputs list) read
the concrete mime of a record, parameters and case ignored; a dropped or opened file gets its mime from its extension
(`MediaSource::from_path`, `viewer::item::mime_for`), except that a `.ply` or `.spz` is read for its header first, and a `.json` for a material's format line.

| mime | viewer | notes |
|---|---|---|
| `image/*` | picture viewer (PNG drawn by the Outputs viewer itself) | `meta.role` `mask` or `latent_preview` picks the mask or latent look |
| `video/*`, `audio/*` | video player, audio player | |
| `model/gltf-binary`, `model/gltf+json`, `model/obj` | mesh viewer (`media/mesh`) | |
| `model/x-gaussian-splat` | splat viewer (`media/splat`) | 3DGS binary PLY or SPZ; also a dropped or opened `.ply`/`.spz` whose header is a splat's. A mesh or point-cloud PLY stays a plain file |
| `image/svg+xml` | SVG viewer (`media/svg`) | |
| `application/vnd.graft.material+json` | material viewer (`media/material`) | also a `.json` file that says `graft.material` |
| `application/vnd.graft.value+json` | value summary | §5.3 |
| `application/json`, `*+json`, `text/*` | text view | first lines |
| anything else | the file's name and "Open with system app" | |

The splat viewer draws on the CPU by the rules of `graft_3d.splat.rasterize` (gsplat's projection and compositing; a pixel takes a
Gaussian only inside its 3-sigma box), off the UI thread; while the pointer drags it draws a smaller picture, and from a splat of more
than 1,000,000 Gaussians every n-th of them (the row says "1 in n while moving"); at rest the whole picture. Its row shows the count,
the SH degree and the file size, the up axis (+Y, −Y, +Z, −Z; the file's own at the start), and Save as PLY / SPZ. Meshes and splats
saved by Save Mesh and Save splat have a poster beside them (`<file>.png`), the Outputs list's thumbnail.

## 11. Security

Safetensors, ONNX through onnxruntime, and annotator pickles read with `torch.load(weights_only=True)`:
a pickle that holds more than weights is refused with a message that names what it holds. No network access at load (no hub calls; configs vendored or read from the sibling `config.json`).
ffmpeg runs without a shell (§7). Dropped and picked media files are untrusted: probes are bounded
(duration, frame count, dimensions ≤ 16384), and the app's decoders run off the UI thread.

## 12. Example graphs and engine runs

Three example graphs ship with the plugin (`python/plugins/graft-control/examples/`, placeholder model names, `PreviewImage`
nodes on the control maps). Each one opens with `cargo xtask check-graph` and validates in `graft validate`; the model pickers
resolve through the registry rules of §3 and run through `graft run` headless with the real files.

| file | shows |
|---|---|
| `sdxl-canny-depth-hires-face` | Canny and DepthMap maps of one photo, two stacked ApplyControlNet (a union ControlNet set to `canny` at 0.7 until 80 %, and to `depth` at 0.5 until 70 %), a 1.5x hires pass and FaceDetailer, all on the same conditioning; the detailer's face crop cuts the maps to its region |
| `sdxl-ip-adapter-control` | union ControlNet set to `canny` for the layout of one photo, IP-Adapter plus (ViT-H) for the look of another image, one sampler; needs an epsilon-prediction checkpoint to look clean (see below) |
| `flux-union-ip-adapter-offload` | FLUX.1 dev fp8 with a diffusers-layout union ControlNet (canny map, VAE-encoded hint) and the XLabs IP-Adapter (ViT-L/14), transformer under `sequential_offload` |

As built:

- **One environment, one set of versions.** `graft.control` requires `graft.core`, so it always runs in the core environment, where
  the core sampler sees its extensions. The built-in packs are still locked to the same versions (`uv lock -P <package>==<core
  version>`), so that each is tested with what it runs with: whoever bumps a pin in core or detect re-locks control the same way.
- **Emulated cards.** The worker setting `vram_budget_mb` only steers model placement; activations could still use the whole card.
  For the 8 / 12 / 16 GB runs the PyTorch allocator was also capped at the same size (`set_per_process_memory_fraction`),
  so an attempt that would not fit such a card fails with an out-of-memory error as it would there (the CUDA context is not counted).
- **Engine runs.** Each example runs headless through `graft run --cache off` with the model pickers set (`--set`) to names
  relative to the model roots; the registry resolves them and its rules give the kinds, subtypes and archs of §3. Memory mode
  `auto` everywhere; the FLUX transformer is fixed to `sequential_offload` by the graph. Peak PyTorch allocation of the sampler attempts that completed (largest call of the graph):

  | example | 8 GB | 12 GB | 16 GB | no cap |
  |---|---|---|---|---|
  | `sdxl-canny-depth-hires-face` | 4.9 GiB (each of the three sampler calls retried once) | 11.5 GiB (hires call retried once) | 12.3 GiB | 12.3 GiB |
  | `sdxl-ip-adapter-control` | 4.7 GiB (retried once) | 11.0 GiB | 11.0 GiB | 11.0 GiB |
  | `flux-union-ip-adapter-offload` | 2.6 GiB | 7.4 GiB | 7.4 GiB | 7.4 GiB |

  Every run completes and the pictures agree across caps to rounding (SDXL at most 2/255 per pixel; FLUX at 8 GB 1.7/255 on
  average, same picture). The retries are the host's one out-of-memory retry (it then moved `auto` to `model_offload`; it now runs the call in `sequential_offload`):
  at 8 GB the manager places the UNet and the first ControlNet on the GPU and then cannot fit the second ("cannot fit ... every
  resident model is in use"); at 12 GB the 1.5x hires latent with both ControlNets resident exceeds the allocator. Planning all
  models of one sampler call together (the workers' joined-entries rule) removes these retries; until then they cost one failed
  attempt each (3 to 5 s).
- **Family check.** Pointing the ControlNet and IP-Adapter pickers of the SDXL IP-Adapter graph at FLUX files is refused by
  `graft validate` and by `graft run` before any worker starts (`type.arch` on the first apply node and on the sampler, exit 2).
- **Checkpoint and IP-Adapter.** The IP-Adapter (plus and base) on the v-prediction SDXL checkpoint tried gives streaky, over-textured
  images from weight 0.5 on, with or without a ControlNet; on an epsilon-prediction checkpoint the same graph is clean. The IP-Adapter
  example therefore names an epsilon checkpoint. ControlNet alone works on both.
