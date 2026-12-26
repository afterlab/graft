<p align="center">
  <img src="assets/banner.svg" alt="Graft: local generative media in a fast, native node graph" width="100%">
</p>

<p align="center">
  <a href="#download"><b>Download</b></a>
  &nbsp;·&nbsp;
  <a href="docs/getting-started.md">Getting started</a>
  &nbsp;·&nbsp;
  <a href="#models">Models</a>
  &nbsp;·&nbsp;
  <a href="docs/README.md">Documentation</a>
</p>

Graft makes images, video, music, speech and 3D models with AI on your own computer, and repairs and enlarges the pictures
and clips you already have. You open a ready workflow, press Run, and change any step of it on a canvas of connected nodes.

It is one native app: no browser tab, no server to start, no Python to install, no account. It is free and open source.

**0.1.0 is the first release that promises to stay compatible:** your workflows, plugins and scripts keep working in every 0.1.x
([the promise](#what-you-can-build-on)).

**New in 0.1.4:** 3D Gaussian splats (Apple Sharp, Apple FLiTo, splat training and H3 Image to Splat) with their own viewer, PBR materials
with Comfy Tatami, an SVG viewer and Unlimited-SVG, editable 3D models with Sand3D and Dust, remeshing to quads, display modes in the 3D
viewer, and in the window chat threads, dockable panels and a tool that tidies a workflow ([changelog](CHANGELOG.md)).

**New in 0.1.3:** video with sound and speech from SANA-Video 2.5, pictures made, edited and self-corrected by SenseNova U1.6, video
upscaling with TaoMate-RefVSR and ObsSplat, replacing the person in a video with Loxi-Edit, sound effects from text with MOSS-SoundEffect,
and repair of compressed audio with Overtone ([changelog](CHANGELOG.md)).

**New in 0.1.2:** picture and video upscaling with Kandinsky ImageSR and Kandinsky VSR, Direct3D-V3 for detailed 3D models from a photo,
speech to text with word timestamps (Cohere Transcribe 2.0), text to speech in 30 languages at 48 kHz (VoxCPM2) and in more than 600
languages (OmniVoice), Ideogram 4.6 for text to image and picture editing, and Qwen4 35B-A3B in the Assistant's model list ([changelog](CHANGELOG.md)).

**New in 0.1.1: the Assistant.** Describe what you want in a chat beside the canvas. It builds, changes, repairs, explains and runs the
workflow on screen, and every answer is one Undo. It runs on your own graphics card and sends nothing anywhere, or it can use the Claude
Code or Codex you already have. Ask it to install what a workflow needs, and it fetches the missing models after one question
([The Assistant](docs/assistant.md)).

| In the box | |
|---|---|
| **150 templates** | ready workflows, grouped by 55 model families; with the examples there are 348 |
| **[558 nodes](docs/nodes.md)** in 17 packs | from loading a model to cutting a clip, and [plugins](#plugins) add more from any git repository |
| **[32 tools for AI agents](docs/mcp.md)** | an agent builds and runs workflows with you, over MCP |
| **[34 commands](docs/ui-coverage.md#command-line)** | run, check, convert and share workflows without the window |

<p align="center">
  <img src="docs/images/hero.jpg" alt="The Graft window after a text-to-image run. The workflow reads from left to right: model, text encoder, prompt, sampler, decode and save. The result, a ramen bar on a rainy night with a red neon sign that says GRAFT, is large in its node and in Outputs, above thumbnails of other pictures, two clips and a 3D model" width="100%">
  <br><sub><b>Write a prompt, press Run.</b> The <a href="docs/families/zimage.md">Z-Image Turbo</a> template made this picture in about 11 seconds on a 24 GB card.
  The thumbnails on the right came out of Graft too.</sub>
</p>

## What else it makes

<p align="center">
  <img src="docs/images/edit.jpg" alt="An image editing workflow after a run: on the left the photo of a red cabin by a lake in summer and the prompt that asks for winter, on the right the same cabin and boat in deep snow under northern lights" width="100%">
  <br><sub><b>Change a picture by saying what to change.</b> Same cabin, same boat, another season, with <a href="docs/families/moss.md">MOSS-Image</a>.</sub>
</p>

<p align="center">
  <img src="docs/images/video.webp" alt="An image-to-video workflow: a photo of a steam train on a viaduct, and the clip made from it playing in its node and in Outputs, with the train moving and the steam rolling over the carriages" width="100%">
  <br><sub><b>Bring a photo to life.</b> Three seconds at 1280x704 with <a href="docs/families/wan.md">Wan 2.2 TI2V 5B</a>.</sub>
</p>

<p align="center">
  <img src="docs/images/photo-to-3d.jpg" alt="A photo-to-3D workflow after a run: a photo of a mint green scooter on the left, and on the right its textured 3D model, turned to show the front, in its node and large in Outputs with its triangle count" width="100%">
  <br><sub><b>One photo, a textured 3D model</b> to turn in the window and save as GLB, with <a href="docs/families/trellis2.md">TRELLIS.2</a>.
  The photo shows the scooter from the side only. The steps of the template are folded into one node here.</sub>
</p>

<p align="center">
  <img src="docs/images/speech.jpg" alt="A text-to-speech workflow after a run: the text on the left, the sound as a waveform in its Save node and in Outputs, each with its own player" width="100%">
  <br><sub><b>Speech, music and sound effects</b> have their own player. This voice is <a href="docs/families/kokoro-tts.md">Kokoro</a>.</sub>
</p>

<p align="center">
  <img src="docs/images/canvas.jpg" alt="The window with everything open: the list of workflows on the left, a text-to-image workflow with its result, a paper village at night, in the middle, Outputs on the right, and the Queue with earlier runs and their times below" width="100%">
  <br><sub><b>Everything in one window:</b> your workflows, what you made, and every run with its time. <a href="docs/window.md">How the window works</a>.</sub>
</p>

## Why try it

- **One app for all of it.** Draw a picture, turn it into a clip, give the clip a sound and a voice, or turn the picture
  into a 3D model. Pictures, clips, sounds, meshes, splats, SVG drawings and materials all open in the same window, with players
  and viewers made for them.
- **No setup by hand.** Graft installs its own Python and PyTorch and leaves the ones on your system alone.
- **It finds the models for you.** A workflow says which files it still needs, right on the node, and for many models
  offers the download there, with its size and licence.
- **Use what you have.** Point Graft at your ComfyUI `models` folder, or any other, and it reads the files where they
  are. It also [opens ComfyUI workflows](docs/comfyui-to-graft.md) and lists what it could not convert.
- **Large models on smaller cards.** A model bigger than your graphics card streams from system memory
  ([with numbers](#large-models-on-smaller-cards)).
- **Mistakes show early.** A wire that does not fit, such as an SDXL model into a FLUX node, is refused while you draw
  it and not halfway through a run.
- **Nothing is ignored in silence.** A setting that had no effect in a run marks its node, and says why and what to do.
- **Quick changes.** Change one setting and only the steps after it run again.
- **A crash does not cost your work.** After a crash or a power cut the next start opens your unsaved workflows again.
- **Every PNG remembers its workflow.** Drop a saved PNG on the window to get the whole graph back.
- **Scripts and AI agents.** The same workflows run from the [command line](docs/workflows.md#running-from-the-command-line),
  and an agent can [build and run them with you](#for-ai-agents).
- **Recipes.** Give a workflow named inputs, such as prompt, seed and size, and it runs like a small tool: from the command line, or as a
  [tool of its own](docs/mcp.md#recipes) for an agent. A right click on a result starts one from it: upscale, vary, refine, fix faces.
- **Publishing.** Nodes send a finished result to a web service or to object storage (S3, R2 and the like). Keys stay in the system keychain,
  never in the workflow, and go only to the sites you name ([variables and secrets](docs/variables.md)).
- **Yours.** No account, no telemetry. Pictures, models and prompts stay on your computer.

## Models

These work out of the box: each one was run with a workflow that ships with Graft, and the result was looked at.
[Times and memory](docs/models.md#times-and-memory) has what we measured.
<sup>NC</sup> and <sup>R</sup> mark licences with limits; they are explained under the lists.

| Makes | Models |
|---|---|
| **Images** | Stable Diffusion 1.5 · SDXL 1.0 and checkpoints built on it · FLUX.1 schnell · FLUX.1 dev<sup>NC</sup> · FLUX.1 Krea dev<sup>NC</sup> · FLUX.2 klein 4B · FLUX.2 klein 9B<sup>NC</sup> · FLUX.2 dev<sup>NC</sup> · FLUX 3 Image Klein and Klein Base<sup>NC</sup> · Z-Image Turbo · Qwen-Image 2512 · Qwen-Image 2.1 and 2.1 Turbo<sup>NC</sup> · Krea 2 Turbo and Raw<sup>R</sup> · Anima<sup>NC</sup> · Ideogram 4.6 dev<sup>R</sup> · MOSS-Image SFT · SenseNova U1.6 · MiniMax H3-Image<sup>R</sup> |
| **Image editing** | FLUX.1 Kontext dev<sup>NC</sup> · Qwen-Image-Edit 2511 · Qwen-Image-Layered · and from the row above Ideogram 4.6 dev, FLUX.2 klein 4B, FLUX 3 Image Klein, Qwen-Image 2.1 Turbo, Krea 2 Turbo, MOSS-Image SFT, SenseNova U1.6, MiniMax H3-Image |
| **Video** | Wan 2.1 T2V 1.3B, I2V 14B and FLF2V 14B · Wan 2.2 TI2V 5B and I2V A14B · HunyuanVideo 1.5<sup>R</sup> |
| **Video with sound** | LTX-2.5<sup>R</sup> · MiniMax H3<sup>R</sup> · SANA-Video 2.5 few-step<sup>R</sup> |
| **Guided video** | Wan 2.1 VACE 1.3B · Wan 2.2 VACE Fun A14B · Wan 2.2 Fun Control 5B · Wan 2.2 Animate 14B · SCAIL-2 · MAGREF 14B · Loxi-Edit (replace a person) |
| **Talking people** | Wan 2.2 S2V 14B · HuMo 1.7B and 17B · InfiniteTalk |
| **Speech** | Kokoro v1.0 · Chatterbox, Chatterbox Turbo and Chatterbox Multilingual (23 languages) · Qwen3-TTS 12Hz 0.6B Base, 1.7B CustomVoice and 1.7B VoiceDesign · VoxCPM2 (30 languages, 48 kHz, voice design and cloning) · OmniVoice (600+ languages, 24 kHz, voice design and cloning)<sup>NC</sup> |
| **Speech to text** | Whisper large-v3 turbo, with subtitles · Cohere Transcribe 2.0 and Nano (14 languages, word timestamps, timing of a known text) |
| **Music** | ACE-Step 1.5 (turbo and base) · ACE Music V1 Flash<sup>R</sup> · Stable Audio 3 (small music, small sfx, medium)<sup>R</sup> · MiniMax Music 3<sup>R</sup> · YuE2<sup>NC</sup> |
| **Stems** | BS-RoFormer · Mel-Band RoFormer · Demucs htdemucs, htdemucs_ft and htdemucs_6s |
| **Sound effects and sound for video** | MOSS-SoundEffect v2.0 (from text, up to 30 s at 48 kHz) · MMAudio small 16 kHz and large 44.1 kHz<sup>NC</sup> |
| **3D from a picture** | TRELLIS.2 · Pixal3D, from one picture or several views · Direct3D-V3, fine detail on a coarse mesh · Hunyuan3D 2.1, shape and textures<sup>R</sup> |
| **3D Gaussian splats** | Apple Sharp<sup>NC</sup> and Apple FLiTo<sup>NC</sup> (from a photo) · splat training from an orbit video · H3 Image to Splat<sup>R</sup> (from one picture, hours per run) |
| **Editable 3D** | Sand3D programs · Dust, from a photo, four views or a text<sup>NC</sup> · FLiTo also gives a mesh |
| **Materials and SVG** | Comfy Tatami (picture or text to a PBR material) · Unlimited-SVG (picture to SVG) |
| **Restoration** | Pictures and video: SeedVR2 3B and 7B · Pictures: Kandinsky ImageSR 2.0 and 2.0 Flash (x1, x2, x4) · Video: RelayVSR (2x, 4x) and Kandinsky VSR (2x, 2.25x, 4x), ObsSplat (2x to 8x, more frames) and TaoMate-RefVSR (2x, 3x; guided by reference pictures)<sup>NC R</sup> · Audio: Overtone · Faces: GFPGAN v1.4 and RestoreFormer++ |

And around them:

- **LoRA** in the common file formats, one or several at once.
- **ControlNet** for SD 1.5, SDXL, Z-Image Turbo, Qwen-Image, Qwen-Image 2.1, FLUX.2 dev, Anima and MiniMax H3.
- **Keep a face:** InstantID (SDXL) and PuLID (SDXL and FLUX.1 dev)<sup>NC</sup>.
- **Sound tools:** waveforms with zoom and regions, A/B compare, a stems player, and a lyrics and ABC score editor.
- **3D tools:** a mesh viewer for GLB, glTF and OBJ with wireframe and other display modes, a splat viewer for PLY and SPZ, mesh
  clean-up, remeshing to quads or triangles, and export as GLB or OBJ.
- **SVG and materials:** viewers for SVG drawings and PBR materials, and SVG to PNG.
- **Select and cut out:** SAM 3, face and person detectors, BiRefNet background removal.
- **Clean up old footage:** take out interlacing, grain, flicker, camera shake and black bars, and straighten a photographed
  page or a leaning building. These need no model.
- **Finish:** upscaling, face repair, and smoother video with RIFE or FILM.
- **Exact sizes:** ask for 1920x1080 and you get 1920x1080, also from a model that only works in other steps
  ([four exceptions](docs/models.md#known-limits)).
- **Your own checkpoints:** merge two, or bake LoRAs into one. The new file is in the model list as soon as the run ends.

<sub><b>NC</b>: the model's licence is for non-commercial use. <b>R</b>: the licence has limits by region or company
revenue, or other conditions; those of MiniMax H3 and H3-Image, and so of the SANA-Video 2.5 few-step files and TaoMate-RefVSR, do not
cover the EU, the UK, South Korea or the US, and that of
Hunyuan3D 2.1 does not cover the EU, the UK or South Korea.
[Models](docs/models.md) has the licence, the link and a first workflow for each.</sub>

## Large models on smaller cards

Graft plans every run on the memory your graphics card really has free. What does not fit waits in system memory and moves
to the card block by block, only for as long as it is needed. When a run still runs out of memory, Graft tries again by itself with less of
the model on the card.

We tested this on a 24 GB card limited to 8 GB and to 12 GB, with the templates as they ship:

| Limited to 8 GB | | Limited to 12 GB | |
|---|---|---|---|
| Z-Image Turbo, 1024x1024 | 8 s | Wan 2.2 I2V A14B, 5 seconds of 832x480 | 76 s |
| Qwen-Image 2.1 Turbo, 1024x1024 | 12 s | LTX-2.5, 5 seconds of 768x512 with sound | 31 s |
| Krea 2 Turbo, 1024x1024 | 11 s | HunyuanVideo 1.5, 2 seconds of 848x480 | 158 s |
| SDXL with hires fix, 1536x1536 | 12 s | Wan 2.2 TI2V 5B, 3 seconds of 1280x704 | 143 s |
| FLUX.1 dev, 1024x1024 | 23 s | FLUX.2 dev, 1024x1024 | 200 s |
| Wan 2.1 1.3B, 33 frames of 832x480 | 39 s | Qwen-Image 2512, 1328x1328 | 153 s |
| TRELLIS.2, photo to 3D model | 19 s | Hunyuan3D 2.1, photo to 3D model | 62 s |

Of the twelve pictures and clips here, nine came out the same as on the whole card, bit for bit (three frames of each clip were compared);
the other three differ slightly. It was not a real 8 or 12 GB card: one of those can be slower, and the desktop takes a part of its memory.
Most prompts came from Graft's cache, so a first run takes longer, and how a large text encoder behaves on a small card was not measured.
[Times and memory](docs/models.md#times-and-memory) has every figure and how it was measured.

- **A 26 GB text encoder that never has to fit.** The full-size encoder of [LTX-2.5](docs/families/ltx-2.5.md) streams block by
  block from its file.
- **Music needs less than you think.** Measured peaks: 7.2 GB for [Stable Audio 3](docs/families/stable-audio-3.md), 7.8 GB for a
  song with [YuE2](docs/families/yue2.md), 12.1 GB for a 60 second song with [ACE Music V1 Flash](docs/families/ace-flash.md).
- **Small files welcome.** GGUF, fp8, int8 and 4-bit versions of a model load as they are.

Set a limit for one model with its VRAM budget, or for everything in [Preferences](docs/models.md#memory).

## What you can build on

From 0.1.0 on, through every 0.1.x release:

- **Your workflows open and mean the same**, also those saved by any of the alphas. A node or an input that gets a better name keeps the
  old one as an alias.
- **Your plugins keep loading**, when they use only the promised names of `graft` and `graft_core.toolkit`. A few more, such as sampler hooks, are
  marked provisional and may still change; `python -m graft check` tells which of them a plugin uses.
- **Your scripts and agents keep working:** commands and MCP tools keep their names and meaning. New ones are added beside them.
- **Updates keep your things:** models, outputs, settings, plugins and workflows stay where they are.

Tests hold us to it. Every change to Graft is compared with a snapshot of 0.1.0, and has to open workflows of every alpha and plugins built
with an earlier SDK. Updates to 0.1.0 were run on Linux from alpha.5, 5.1, 6 and 7, each with more than 200 saved workflows, and on
Windows from alpha.7 by an automated test.

Not promised: the same pixels from one release, PyTorch version or card to the next, and opening a newer workflow in an older Graft.
[The promise](docs/contracts/README.md#compatibility-in-01x) has the exact words.

## For AI agents

Graft has a built-in [MCP server](docs/mcp.md), so Claude Code, Codex or any other MCP client can work in it. Help > Connect
an AI Agent shows the configuration to paste.

- **It explains itself.** We gave an agent nothing but Graft's MCP tools: no documentation, no source code, no hints. From an
  empty document it built an SDXL text-to-image workflow that passed validation at the first try, in seven calls and
  without one error.
- **You see what it does.** With the app open, its edits appear live on your canvas and can be undone like your own. Its runs
  go through your queue, and it gets the pictures back to look at.
- **You decide.** Downloads, plugin installs and runs that act outside Graft wait for your approval.
- **Your workflows as tools.** Publish one, and an agent sees a tool with your inputs, such as prompt, seed and size.

## Plugins

New nodes install from any git repository: `graft plugin add github.com/owner/repo`, or paste the address in Window > Plugins. Graft
shows what the plugin can do and asks before it installs an exact commit.

- **A frozen SDK.** A plugin that uses only the promised names of `graft` and `graft_core.toolkit` loads and runs in every 0.1.x release. A node, input, output
  or choice that a plugin renames keeps its old name as an alias, and any other change comes with a migration
  ([the promise](docs/contracts/README.md#compatibility-in-01x)). Graft's own packs are built on the same two parts, and a few helpers that ship with them. One plugin that fails to load is
  turned off with the reason, and the rest runs.
- **Write your own.** [Plugins](docs/plugins.md) goes from `graft plugin new` to a published plugin, with tests that need no window;
  [porting a model](docs/porting-a-model.md) is the checklist for a whole model family. `python -m graft check` finds problems before
  a user does. Two sample plugins are in [examples/plugins](examples/plugins).
- **Separate plugins.** [graft-heic](https://github.com/afterlab/graft-heic) loads HEIC photos and
  [graft-diarize](https://github.com/afterlab/graft-diarize) tells speakers apart. They live in repositories of their own, because of
  their licence terms (graft-heic) and a model you accept and download yourself (graft-diarize); see
  [Separate plugins](docs/plugins.md#separate-plugins).

## Download

| System | File |
|---|---|
| **Windows 10 or 11** | [graft-app-win-Setup.exe](https://github.com/afterlab/graft/releases/latest/download/graft-app-win-Setup.exe) |
| **Linux** | [graft-app.AppImage](https://github.com/afterlab/graft/releases/latest/download/graft-app.AppImage) |

You need a 64-bit system, an **NVIDIA graphics card** with a current driver, and free disk space: PyTorch and the
models take many gigabytes. The video workflows are sized for a card with 24 GB; smaller cards run the smaller models and
[many of the large ones](#large-models-on-smaller-cards). Video and sound also need ffmpeg: on Windows the setup offers it, on Linux it
comes from your package manager. Graft keeps itself up to date.

- **Windows:** the app is not code-signed yet, so SmartScreen says "Windows protected your PC". Choose **More
  info**, then **Run anyway**.
- **Linux:** make the file executable (`chmod +x graft-app.AppImage`) and start it. It needs FUSE 2 and a Vulkan
  driver.

## Your first picture

1. **Set up Python.** Graft shows what it will download and how large it is. Choose **Set up**. This happens once.
2. **Get a model.** Open **Models** on the right and download a starter model, or add the folder your models are in. Stable Diffusion 1.5 is the
   smallest (2.1 GB).
3. **Open a template.** Open **Templates** on the left and pick one for your model, such as "SD 1.5 text to image".
4. **Press Run**, or Ctrl+Enter. The picture appears in its node and in **Outputs**: about
   2 seconds with SD 1.5 and 5 with SDXL on a 24 GB card, once the model has been read from the disk.

[Getting started](docs/getting-started.md) goes through the same steps with more detail.

## Good to know

- **NVIDIA only** for making pictures, video, sound and 3D models. Nodes that work on pictures, text and media files also run without such a card.
- **No macOS version.**
- **Windows** was tested by automated tests only, a first start and an update among them. Nobody has used this release there by hand.
- **The 8 and 12 GB figures** come from a 24 GB card with a limit, not from real small cards.
- **Licences:** the models have their own, and some do not allow commercial use or leave out some countries.
- What the models do less well is under [known limits](docs/models.md#known-limits).

Found a problem? [Tell us](https://github.com/afterlab/graft/issues).

[Documentation](docs/README.md) · [Plugins](docs/plugins.md) · [AI agents](docs/mcp.md) ·
[Build from source](docs/building.md) · [Changelog](CHANGELOG.md)

## License and credits

Graft is licensed under the [Apache License 2.0](LICENSE). Models keep their own licences.

Parts of the `graft.utils` nodes come from [isekai-comfy-node](https://github.com/isekai-sh/isekai-comfy-node) (MIT,
[notice](python/plugins/graft-utils/NOTICE)), and the sampler rules follow
[k-diffusion](https://github.com/crowsonkb/k-diffusion) (MIT). Remesh is adapted from
[Instant Meshes](https://github.com/wjakob/instant-meshes) (BSD-style, [notice](crates/graft-mesh/src/instant/SOURCE.md)). The window is built with GPUI through
[gpui-kit](https://crates.io/crates/gpui-kit), and upscalers load through
[spandrel](https://github.com/chaiNNer-org/spandrel). Fonts and icons: [Inter](https://rsms.me/inter/),
[Geist Mono](https://github.com/vercel/geist-font), [Phosphor](https://phosphoricons.com) and, in the banner,
[BBH Bartle](https://github.com/google/fonts/tree/main/ofl/bbhbartle); see [assets](assets/README.md).
