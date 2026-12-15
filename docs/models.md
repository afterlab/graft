# Models

Graft runs models from files you already have. It reads every file header to tell what a file is (kind,
architecture, storage type) instead of trusting file names, keeps an index of what it found, and never moves,
renames or writes model files.

## What runs today

| Family | Files Graft loads |
|---|---|
| Z-Image (Turbo, Base) | diffusion models as bf16, fp8, int8, NVFP4 or GGUF, the Qwen3-4B text encoder and the FLUX autoencoder; [family page](families/zimage.md) |
| Qwen-Image 2.1 (and Turbo) | transformers in the quantised formats or GGUF, the Qwen3-VL-8B text encoder, the RGBA VAE; edit and multi-reference input; [family page](families/qwen-image-21.md) |
| Krea 2 (Turbo, Raw) | transformers and the Qwen3-VL-4B text encoder, with reference editing; [family page](families/krea-2.md) |
| Qwen-Image (20B, 2512) | transformers in the quantised formats or GGUF, the Qwen2.5-VL-7B text encoder and the Wan 2.1 / Qwen-Image VAE; Edit 2509 and 2511 (pictures as references) and Layered (RGBA layers, with PSD export and import); [family page](families/qwen-image.md) |
| Anima | the Cosmos-Predict2 2B anime model (its LLM adapter is inside the file), the Qwen3 0.6B text encoder and the Qwen-Image VAE; [family page](families/anima.md) |
| MOSS-Image | the 5B DiT (Base, SFT and fine-tunes), the Qwen3.5-9B text encoder and the FLUX.2 VAE, with edit LoRAs; [family page](families/moss.md) |
| FLUX.2 (klein 4B and 9B, dev) | transformers as bf16, fp8 or GGUF, the Qwen3 or Mistral-Small-3 text encoder and the FLUX.2 VAE (and its small decoder), with reference editing; [family page](families/flux2.md) |
| FLUX 3 Image Klein | distilled and base transformers (GGUF), the Qwen3-VL-4B text encoder, the FLUX.2 VAE, layout boxes and the prompt upsampler; [family page](families/flux3.md) |
| FLUX.1 Krea dev and Kontext dev | the FLUX.1 files below, with reference editing for Kontext; [family page](families/flux1-krea-kontext.md) |
| Stable Diffusion 1.5 | single-file checkpoints and textual-inversion embeddings; [family page](families/sd15.md) |
| Wan 2.1 and Wan 2.2 | video DiTs (T2V, I2V, first/last frame, TI2V 5B, the A14B experts) as bf16, fp8, quantised formats or GGUF, the umT5-XXL text encoder, the Wan 2.1 or 2.2 VAE and CLIP ViT-H for image conditioning; Fun Control and Camera, SCAIL-2, VACE, S2V, Animate, MAGREF, HuMo and InfiniteTalk on the same network; [Wan](families/wan.md), [control](families/wan-control.md), [S2V and Animate](families/wan-s2v-animate.md), [MAGREF and HuMo](families/wan-magref-humo.md), [InfiniteTalk](families/wan-infinitetalk.md) |
| LTX-2.5 | the 22B audio-video transformer (distilled or dev, GGUF, fp8 or bf16), the Gemma 4 text encoder, the video and audio VAEs and the latent upscalers; pack `graft-ltx`; [family page](families/ltx-2.5.md) |
| HunyuanVideo 1.5 | 480p and 720p T2V and I2V transformers, the 720p and 1080p super-resolution stage, the Qwen2.5-VL-7B and byT5 text encoders and its VAE; pack `graft-hunyuan-video`; [family page](families/hunyuan-video-15.md) |
| MiniMax H3 and H3-Image | the video-with-sound DiT and the image DiT, their text encoder and the video, audio and image VAEs; [family page](families/minimax-h3.md) |
| Frame interpolation | RIFE and FILM files; [family page](families/frame-interpolation.md) |
| ACE-Step 1.5 | the DiT, the 5 Hz language model, the VAE and the text encoder; text to music, repaint and extract; pack `graft-music`; [family page](families/ace-step.md) |
| ACE Music V1 Flash | the DiT, the looped language model and the audio decoder, with streamed playback; [family page](families/ace-flash.md) |
| YuE2 | lyrics and style tags to a song through an ABC score you can edit; [family page](families/yue2.md) |
| MiniMax Music 3 | a structured music caption and lyrics to a song of up to 6 minutes; [family page](families/minimax-music3.md) |
| Stable Audio 3 | small music, small sfx and medium models, the VAE and the text encoder; text, variation, inpaint and continuation; [family page](families/stable-audio-3.md) |
| Stem separation | BS-RoFormer, Mel-Band RoFormer and Demucs files; pack `graft-stems`; [family page](families/stems.md) |
| MMAudio | the 16 kHz and 44 kHz models for sound made to fit a video; pack `graft-mmaudio`; [family page](families/mmaudio.md) |
| Speech (Kokoro, Chatterbox, Qwen3-TTS) | model folders for text to speech and voice cloning; pack `graft-tts`; family pages [Kokoro](families/kokoro-tts.md), [Chatterbox](families/chatterbox-tts.md), [Qwen3-TTS](families/qwen3-tts.md) |
| Whisper | the transformers folder of a Whisper model for transcription with word timestamps, SRT and WebVTT output; pack `graft-tts`; [family page](families/whisper.md) |
| Hunyuan3D 2.1 | the shape DiT (ShapeVAE and DINOv2 inside the file) and the paint model for PBR textures; image to a textured 3D mesh; pack `graft-3d`; [family page](families/hunyuan3d.md) |
| TRELLIS.2 | the sparse-structure, shape and texture flows (512 and 1024 cascade), the SC-VAE decoders and the DINOv3 image encoder; image to a game-ready GLB; pack `graft-3d`; [family page](families/trellis2.md) |
| Pixal3D | pixel-aligned image to 3D, single and multi-view, through the 1024 cascade; pack `graft-3d` |
| SeedVR2 | the 3B and 7B one-step restoration transformers (fp8 or fp16) and the video VAE, for image and video upscaling; pack `graft-restore`; [family page](families/seedvr2.md) |
| RelayVSR | the reference model and the streaming decoder for 4x and 2x video super-resolution; pack `graft-restore`; [family page](families/relayvsr.md) |
| Face restoration | GFPGAN v1.4 and RestoreFormer++ networks (detection with YuNet, feathered paste-back); pack `graft-restore` |
| SDXL | single-file checkpoints with eps, v-prediction or v-prediction with zero-terminal SNR (detected from the file), SD-family VAEs including decoder-only files |
| FLUX.1 dev and schnell | transformers as bf16 or fp8 safetensors or GGUF; CLIP-L and T5-XXL text encoders as fp16, fp8 or GGUF; the FLUX autoencoder |
| LoRA | kohya, LyCORIS LoCon (with Tucker), LoHa, LoKr, full diff, DoRA, OFT, BOFT and GLoRA, for every family above (kohya, XLabs, diffusers, ai-toolkit and musubi layouts), streamed or baked |
| ControlNet | SDXL ControlNets (including union models) and FLUX ControlNets, Fun ControlNet Union patches (Z-Image, Qwen-Image) and the Anima LLLite depth patch, with Canny, depth (Depth Anything V2 and 3), normal, line art, soft edge (HED), scribble, M-LSD, segmentation, pose (DWPose, with a 2D pose editor) and tile preprocessors |
| IP-Adapter and identity | SDXL IP-Adapters with a CLIP vision encoder, the XLabs FLUX IP-Adapter, InstantID and PuLID (SDXL and FLUX, with ArcFace face similarity), and FLUX Redux style models |
| Upscalers | ESRGAN, SwinIR and the other architectures [spandrel](https://github.com/chaiNNer-org/spandrel) reads |
| Detection | ultralytics box and segmentation detectors, Segment Anything, SAM 3 (text prompts, exemplars, video tracking) and BiRefNet background removal |
| Language and caption models | GGUF or safetensors LLM and vision-language models for prompt enhancing, Describe, Florence-2 captions and the WD tagger; see [Captions and prompt enhancers](captioning.md) |
| Colour | `.cube` LUTs |

Other families (for example other diffusion transformers saved as checkpoints) are indexed and listed as
`unsupported` with the reason, so a picker never offers a file that would fail. New families come as plugins;
see [Porting a model](porting-a-model.md).

## Model folders

Add your folders in Edit > Preferences… > Models > Model folders (Add Folder; Up, Down and Remove reorder and
drop them), or in `~/.config/graft/config.toml` (on Windows `%APPDATA%\graft\config\config.toml`):

```toml
[[models.roots]]
path = "/path/to/ComfyUI/models"

[[models.roots]]
path = "/mnt/models/flux"
layout = "flat"
```

| Key | Meaning |
|---|---|
| `path` | the folder; everything below it is indexed |
| `layout` | `comfy` (default): the first folder name hints the kind (`checkpoints`, `loras`, `vae`, `diffusion_models` or `unet`, `text_encoders` or `clip`, `upscale_models`, `controlnet`, `ipadapter`, `clip_vision`, `sams`, `ultralytics/bbox`, `ultralytics/segm`, `annotators`, `luts`). `flat`: the header alone decides |
| `read_only` | `true` (default); Graft never writes to a model folder either way |

The header decides the architecture in both layouts; the folder only decides the kind of files whose format is
never parsed (pickles, `.cube` files) and of files no rule recognises.

Graft also has a folder of its own, `~/.local/share/graft/models`, which is always indexed and is where
downloaded models go. In the app, an empty Window > Models or model picker shows that folder with Open folder (the
subfolder for the kind a picker wants, such as `checkpoints`) and Add model folder…, which opens Preferences > Models
where the folders are listed. Instead of the config file you can set `GRAFT_MODEL_DIRS` to a list of folders
separated by `:` (`;` on Windows); it replaces the configured list for that process.

A text encoder node (Load text encoder) lists only the files its family takes (Qwen3-VL-8B for Qwen-Image 2.1, and
so on). When a template's encoder is not installed, the node says which one it needs and offers it for download
(`graft models download graft.core qwen3vl-8b-int8` on the command line); a CLIP or T5 file loaded there fails with
what the file is and which encoder the family needs.

The app keeps the index current while it runs, and every command brings it up to date when it starts.
`graft models scan` also prints what it found:

```sh
graft models scan
graft models list
graft models list --kind checkpoint
graft models list --kind lora --json
```

A model is named by its path inside its folder, as `graft models list` prints it
(`checkpoints/my-sdxl-model.safetensors`). `--json` adds the detected prediction type, storage type,
capabilities and the rule that matched. Files are hashed (SHA-256) when a run first needs them; workflows
record the hash, so a renamed or moved file is still found.

## Pickle files

Some model formats (`.pt`, `.pth`, `.ckpt`) are Python pickles, which can run code when loaded. Graft loads
them with weights-only unpickling where the format allows. A file that needs full unpickling (some
ultralytics detectors) loads like any other model file: no approval is asked, and the log names what the file
needed. Only load pickle files you trust.

## Models that plugins declare

A plugin can declare the weights its nodes need (source, licence, size and SHA-256 of every file). Graft
shows them as "Available to download" in the model picker and in Window > Models, each with its size, source and
licence; Download there (and Retry on the downloads card) starts it without a second question. A download a
plugin or an agent asks for shows the approval dialog, with Download as the default button. From the command line:

```sh
graft models declared
```

`graft models download <plugin> <model>` asks first (size, source, licence), then downloads resumably with
hash checks into `~/.local/share/graft/models/<kind>/<plugin>/` (another folder: Preferences > Models > Download
location, or `download_dir` under `[models]`). For gated Hugging Face repositories,
`graft models token set` stores your token in the OS keychain; it is sent to huggingface.co only. None of the
built-in packs declares a model, so this matters only with plugins that do.

## Memory

`[workers]` in the config file controls how models use GPU memory:

```toml
[workers]
memory_mode = "auto"      # auto | gpu | model_offload | sequential_offload
idle_timeout = 600        # seconds before an idle worker exits and frees its memory
```

`auto` picks a mode from the free VRAM. Loaded models stay resident between runs, so a second run with the
same models starts at once. Run > Free VRAM (Ctrl+Shift+M: idle models move to RAM) and Run > Unload All
Models (idle models leave VRAM and RAM) give memory back without quitting, and the `Free VRAM` node does it
between two stages of one workflow (see `examples/flux-free-vram-sdxl.graft`).
