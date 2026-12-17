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

Graft is a free desktop app for making images, video, music and speech with AI models on your own computer. You connect
nodes into a workflow, press Run, and the result appears on the canvas.

<p align="center">
  <img src="docs/images/hero.jpg" alt="The Graft window: a finished workflow that grades a photo of a mountain lake, with the result in its Save node and in the Outputs panel, above thumbnails of earlier pictures and a clip" width="100%">
</p>

## Why try it

- **No setup by hand.** Graft installs its own Python and PyTorch and leaves the ones on your system alone. It can
  download a first model for you, and every model below comes with a ready workflow.
- **Use what you have.** Point Graft at your ComfyUI `models` folder, or any other, and it reads the files where they
  are. It also [opens ComfyUI workflows](docs/comfyui-to-graft.md) and lists what it could not convert.
- **Mistakes show early.** A wire that does not fit, such as an SDXL model into a FLUX node, is refused while you draw
  it and not halfway through a run.
- **Quick changes.** Change one setting and only the steps after it run again.
- **Large models on smaller cards.** A model that does not fit on the graphics card can be streamed from system memory:
  slower, but it runs.
- **Every PNG remembers its workflow.** Drop a saved PNG on the window to get the whole graph back.
- **Scripts and AI agents.** The same workflows run from the [command line](docs/workflows.md#running-from-the-command-line),
  and an agent such as Claude Code or Codex can [build and run them with you](docs/mcp.md).
- **Yours.** Open source, no account, no telemetry.

## Models

These work out of the box: each one was run with a workflow that ships with Graft.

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

And around them:

- **LoRA** in the common file formats, one or several at once.
- **ControlNet** for SD 1.5, SDXL, Z-Image Turbo, Qwen-Image, Qwen-Image 2.1, FLUX.2 dev, Anima and MiniMax H3.
- **Keep a face:** InstantID (SDXL) and PuLID (SDXL and FLUX.1 dev)<sup>NC</sup>.
- **Sound tools:** waveforms with zoom and regions, A/B compare, a stems player, and a lyrics and ABC score editor.
- **Select and cut out:** SAM 3, face and person detectors, BiRefNet background removal.
- **Finish:** upscaling, face repair, and smoother video with RIFE or FILM.

<sub><b>NC</b>: the model's licence is for non-commercial use. <b>R</b>: the licence has limits by region or company
revenue, or other conditions; those of MiniMax H3 and H3-Image do not cover the EU, the UK, South Korea or the US.
[Models](docs/models.md) has the licence, the link and a first workflow for each.</sub>

## A look inside

<p align="center">
  <img src="docs/images/outputs.jpg" alt="The Outputs panel: a selected clip of a fox in the snow with its controls and details, and thumbnails of earlier pictures" width="60%">
  <br><sub><b>Outputs</b> keeps every picture, clip and sound you made.</sub>
</p>

<p align="center">
  <img src="docs/images/models.jpg" alt="The Models panel: the installed models by kind with their size, and starter models to download with their size and licence" width="60%">
  <br><sub><b>Models</b> shows what is loaded and installed, and downloads starter models.</sub>
</p>

## Download

| System | File |
|---|---|
| **Windows 10 or 11** | [graft-app-win-Setup.exe](https://github.com/afterlab/graft/releases/latest/download/graft-app-win-Setup.exe) |
| **Linux** | [graft-app.AppImage](https://github.com/afterlab/graft/releases/latest/download/graft-app.AppImage) |

You need a 64-bit system, an **NVIDIA graphics card** with a current driver, and free disk space: PyTorch and the
models take many gigabytes. Graft keeps itself up to date.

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

Graft is an **alpha**. Files and the plugin interface may still change, and Windows is less tested than Linux. What
the video models do less well is listed under [known limits](docs/models.md#known-limits). Found a problem?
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
