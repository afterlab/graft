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
and clips you already have, all in one native app. There is no browser tab, no server to start and no Python to install:
download it, let it set itself up, open a ready workflow and press Run. It is free and open source.

**119 ready workflows for 33 model families** come with it. Each is a graph of nodes you can open, change and make
your own.

<p align="center">
  <img src="docs/images/hero.jpg" alt="The Graft window: a finished workflow that grades a photo of a mountain lake, with the result in its Save node and in the Outputs panel, above thumbnails of earlier pictures and a clip" width="100%">
</p>

<p align="center">
  <img src="docs/images/photo-to-3d.jpg" alt="A photo of a leather hiking boot, and beside it the 3D model made from it, seen from the side in the photo and from the other side" width="100%">
  <br><sub><b>A photo becomes a textured 3D model</b> in 11 seconds on an RTX 4090 (15 on the first run) with the
  <a href="docs/families/trellis2.md">TRELLIS.2</a> template. Left the photo, then the model from two sides; the photo never showed the last one.</sub>
</p>

<p align="center">
  <img src="docs/images/face-restored.jpg" alt="Before and after: a blurred, blocky photo of a woman in front of a bookshelf, and the same photo with her face sharp again" width="75%">
  <br><sub><b>A blurred face made sharp again</b> with the <a href="docs/families/face-restore.md">face restoration</a> template and its example
  photo, which was made this bad on purpose. The step takes about half a second. For a whole picture or a clip there are
  <a href="docs/families/seedvr2.md">SeedVR2</a> and <a href="docs/families/relayvsr.md">RelayVSR</a>.</sub>
</p>

## Why try it

- **One app for all of it.** Draw a picture, turn it into a clip, give the clip a sound and a voice, or turn the picture
  into a 3D model. Pictures, clips, sounds and meshes all open in the same window, with players and viewers made for them.
- **No setup by hand.** Graft installs its own Python and PyTorch and leaves the ones on your system alone.
- **It finds the models for you.** A workflow says which files it still needs, right on the node, and for many models
  offers the download there, with its size and licence.
- **Use what you have.** Point Graft at your ComfyUI `models` folder, or any other, and it reads the files where they
  are. It also [opens ComfyUI workflows](docs/comfyui-to-graft.md) and lists what it could not convert.
- **Large models on smaller cards.** A model bigger than your graphics card streams from system memory
  ([with numbers](#large-models-on-smaller-cards)).
- **Mistakes show early.** A wire that does not fit, such as an SDXL model into a FLUX node, is refused while you draw
  it and not halfway through a run.
- **Quick changes.** Change one setting and only the steps after it run again.
- **Every PNG remembers its workflow.** Drop a saved PNG on the window to get the whole graph back.
- **Scripts and AI agents.** The same workflows run from the [command line](docs/workflows.md#running-from-the-command-line),
  and an agent can [build and run them with you](#for-ai-agents).
- **Yours.** No account, no telemetry, and new nodes install from any git repository ([plugins](docs/plugins.md)).

## Models

These work out of the box: each one was run with a workflow that ships with Graft, and the result was looked at.
<sup>NC</sup> and <sup>R</sup> mark licences with limits; they are explained under the lists.

| Makes | Models |
|---|---|
| **Images** | Stable Diffusion 1.5 · SDXL 1.0 and checkpoints built on it · FLUX.1 schnell · FLUX.1 dev<sup>NC</sup> · FLUX.1 Krea dev<sup>NC</sup> · FLUX.2 klein 4B · FLUX.2 klein 9B<sup>NC</sup> · FLUX.2 dev<sup>NC</sup> · FLUX 3 Image Klein and Klein Base<sup>NC</sup> · Z-Image Turbo · Qwen-Image 2512 · Qwen-Image 2.1 and 2.1 Turbo<sup>NC</sup> · Krea 2 Turbo and Raw<sup>R</sup> · Anima<sup>NC</sup> · MOSS-Image SFT · MiniMax H3-Image<sup>R</sup> |
| **Image editing** | FLUX.1 Kontext dev<sup>NC</sup> · Qwen-Image-Edit 2511 · Qwen-Image-Layered · and from the row above FLUX.2 klein 4B, FLUX 3 Image Klein, Qwen-Image 2.1 Turbo, Krea 2 Turbo, MOSS-Image SFT, MiniMax H3-Image |
| **Video** | Wan 2.1 T2V 1.3B, I2V 14B and FLF2V 14B · Wan 2.2 TI2V 5B and I2V A14B · HunyuanVideo 1.5<sup>R</sup> |
| **Video with sound** | LTX-2.5<sup>R</sup> · MiniMax H3<sup>R</sup> |
| **Guided video** | Wan 2.1 VACE 1.3B · Wan 2.2 VACE Fun A14B · Wan 2.2 Fun Control 5B · Wan 2.2 Animate 14B · SCAIL-2 · MAGREF 14B |
| **Talking people** | Wan 2.2 S2V 14B · HuMo 1.7B and 17B · InfiniteTalk |
| **Speech** | Kokoro v1.0 · Chatterbox, Chatterbox Turbo and Chatterbox Multilingual (23 languages) · Qwen3-TTS 12Hz 0.6B Base, 1.7B CustomVoice and 1.7B VoiceDesign |
| **Speech to text** | Whisper large-v3 turbo, with subtitles |
| **Music** | ACE-Step 1.5 (turbo and base) · ACE Music V1 Flash<sup>R</sup> · Stable Audio 3 (small music, small sfx, medium)<sup>R</sup> · MiniMax Music 3<sup>R</sup> · YuE2<sup>NC</sup> |
| **Stems** | BS-RoFormer · Mel-Band RoFormer · Demucs htdemucs, htdemucs_ft and htdemucs_6s |
| **Sound for video** | MMAudio small 16 kHz and large 44.1 kHz<sup>NC</sup> |
| **3D from a picture** | TRELLIS.2 · Pixal3D, from one picture or several views · Hunyuan3D 2.1, shape and textures<sup>R</sup> |
| **Restoration** | Pictures and video: SeedVR2 3B and 7B · Video, 2x and 4x: RelayVSR · Faces: GFPGAN v1.4 and RestoreFormer++ |

And around them:

- **LoRA** in the common file formats, one or several at once.
- **ControlNet** for SD 1.5, SDXL, Z-Image Turbo, Qwen-Image, Qwen-Image 2.1, FLUX.2 dev, Anima and MiniMax H3.
- **Keep a face:** InstantID (SDXL) and PuLID (SDXL and FLUX.1 dev)<sup>NC</sup>.
- **Sound tools:** waveforms with zoom and regions, A/B compare, a stems player, and a lyrics and ABC score editor.
- **3D tools:** a mesh viewer for GLB, glTF and OBJ, mesh clean-up, and export as GLB or OBJ.
- **Select and cut out:** SAM 3, face and person detectors, BiRefNet background removal.
- **Clean up old footage:** take out interlacing, grain, flicker, camera shake and black bars, and straighten a photographed
  page or a leaning building. These need no model.
- **Finish:** upscaling, face repair, and smoother video with RIFE or FILM.
- **Exact sizes:** ask for 1920x1080 and you get 1920x1080, also from a model that only works in other steps
  ([four exceptions](docs/models.md#known-limits)).
- **Your own checkpoints:** merge two, or bake LoRAs into one. The new file is in the model list as soon as the run ends.

<sub><b>NC</b>: the model's licence is for non-commercial use. <b>R</b>: the licence has limits by region or company
revenue, or other conditions; those of MiniMax H3 and H3-Image do not cover the EU, the UK, South Korea or the US, and that of
Hunyuan3D 2.1 does not cover the EU, the UK or South Korea.
[Models](docs/models.md) has the licence, the link and a first workflow for each.</sub>

## Large models on smaller cards

Graft plans every run on the memory your graphics card really has free. What does not fit waits in system memory and moves
to the card block by block, only for as long as it is needed. That is slower than a bigger card, but it runs.

- **A 16 GB video model with 10 GB on the card.** Wan 2.1 image to video 14B has a
  [ready workflow](examples/wan21-i2v-14b-streamed.graft) that keeps 10 GB of the model there and streams the rest.
- **A 26 GB text encoder that never has to fit.** The full-size encoder of [LTX-2.5](docs/families/ltx-2.5.md) streams block by
  block from its file.
- **3D and restoration fit too.** Held to 12 GB, [TRELLIS.2](docs/families/trellis2.md) makes a textured 3D model in 15 seconds and peaks at
  9.7 GB. [SeedVR2](docs/families/seedvr2.md) 7B, an 8.2 GB file, restores a picture held to 6 GB, and the result is the same bit for bit.
- **Music needs less than you think.** Measured peaks: 7.2 GB for [Stable Audio 3](docs/families/stable-audio-3.md), 7.8 GB for a
  song with [YuE2](docs/families/yue2.md), 12.1 GB for a 60 second song with [ACE Music V1 Flash](docs/families/ace-flash.md).
- **Small files welcome.** GGUF, fp8, int8 and 4-bit versions of a model load as they are.

Set a limit for one model with its VRAM budget, or for everything in [Preferences](docs/models.md#memory).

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

- **A stable SDK.** Graft promises that a plugin that imports only `graft` and `graft_core.toolkit` loads and runs in every 0.1.x
  release, and that workflows saved with it keep opening: a node, input, output or choice that a plugin renames keeps its old name as an alias, and
  any other change comes with a migration. [The promise](docs/contracts/README.md#compatibility-in-01x) says what is covered and
  what is not.
- **Write your own.** [Plugins](docs/plugins.md) goes from `graft plugin new` to a published plugin, with tests that need no window;
  [porting a model](docs/porting-a-model.md) is the checklist for a whole model family. `python -m graft check` finds problems before
  a user does. Two sample plugins are in [examples/plugins](examples/plugins).
- **Separate plugins.** [graft-heic](https://github.com/afterlab/graft-heic) loads HEIC photos and
  [graft-diarize](https://github.com/afterlab/graft-diarize) tells speakers apart. They live in repositories of their own, because of
  their licence terms (graft-heic) and a model you accept and download yourself (graft-diarize); see
  [Separate plugins](docs/plugins.md#separate-plugins).

## A look inside

<p align="center">
  <img src="docs/images/outputs.jpg" alt="The Outputs panel: a selected clip of a fox in the snow with its controls and details, and thumbnails of earlier pictures" width="60%">
  <br><sub><b>Outputs</b> keeps every picture, clip and sound you made.</sub>
</p>

<p align="center">
  <img src="docs/images/models.jpg" alt="The Models panel: the installed models by kind with their size, and starter models to download with their size and licence" width="60%">
  <br><sub><b>Models</b> shows what is loaded and installed, and downloads starter models.</sub>
</p>

<p align="center">
  <img src="docs/images/mesh-viewer.jpg" alt="The Outputs panel with a 3D model of a spotted cow, its triangle count, and the controls to turn, move and zoom it" width="60%">
  <br><sub><b>3D models</b> open in Outputs too: turn, move and zoom them. A mesh of a million triangles still turns at about 30 pictures a second.</sub>
</p>

<p align="center">
  <img src="docs/images/model-offer.jpg" alt="A text encoder node without a file: its list says that no Qwen3-VL 8B file is there yet and offers the download with its size and licence" width="60%">
  <br><sub><b>A missing model</b> is named on its node, with the download next to it.</sub>
</p>

## Download

| System | File |
|---|---|
| **Windows 10 or 11** | [graft-app-win-Setup.exe](https://github.com/afterlab/graft/releases/latest/download/graft-app-win-Setup.exe) |
| **Linux** | [graft-app.AppImage](https://github.com/afterlab/graft/releases/latest/download/graft-app.AppImage) |

You need a 64-bit system, an **NVIDIA graphics card** with a current driver, and free disk space: PyTorch and the
models take many gigabytes. The video workflows are sized for a card with 24 GB; smaller cards run the smaller models, and some of the
large ones [more slowly](#large-models-on-smaller-cards). Video and sound also need ffmpeg: on Windows the setup offers it, on Linux it
comes from your package manager. Graft keeps itself up to date.

- **Windows:** this alpha is not code-signed yet, so SmartScreen says "Windows protected your PC". Choose **More
  info**, then **Run anyway**.
- **Linux:** make the file executable (`chmod +x graft-app.AppImage`) and start it. It needs FUSE 2 and a Vulkan
  driver.

## First run

1. **Set up Python.** Graft shows what it will download and how large it is. Choose **Set up**.
2. **Get a model.** Open **Models** on the right and download a starter model, or add the folder your models are in.
3. **Open a template.** Open **Templates** on the left and pick one for your model, such as "SDXL text to image".
4. **Press Run**, or Ctrl+Enter. The picture appears in its node and in **Outputs**.

[Getting started](docs/getting-started.md) goes through the same steps with more detail.

## Good to know

Graft is an **alpha**. What stays the same in 0.1.x, and what does not, is in the [compatibility promise](docs/contracts/README.md#compatibility-in-01x).
On Windows this release was tested by automated tests only. What the models do less well is listed under [known limits](docs/models.md#known-limits). Found a problem?
[Tell us](https://github.com/afterlab/graft/issues).

[Documentation](docs/README.md) · [Plugins](docs/plugins.md) · [AI agents](docs/mcp.md) ·
[Build from source](docs/building.md) · [Changelog](CHANGELOG.md)

## License and credits

Graft is licensed under the [Apache License 2.0](LICENSE). Models keep their own licences.

Parts of the `graft.utils` nodes come from [isekai-comfy-node](https://github.com/isekai-sh/isekai-comfy-node) (MIT,
[notice](python/plugins/graft-utils/NOTICE)), and the sampler rules follow
[k-diffusion](https://github.com/crowsonkb/k-diffusion) (MIT). The window is built with GPUI through
[gpui-kit](https://crates.io/crates/gpui-kit), and upscalers load through
[spandrel](https://github.com/chaiNNer-org/spandrel). Fonts and icons: [Inter](https://rsms.me/inter/),
[Geist Mono](https://github.com/vercel/geist-font), [Phosphor](https://phosphoricons.com) and, in the banner,
[BBH Bartle](https://github.com/google/fonts/tree/main/ofl/bbhbartle); see [assets](assets/README.md).
