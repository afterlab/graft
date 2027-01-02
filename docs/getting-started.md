# Getting started

From the download to a first picture: install Graft, let it set up Python, get a model, open a template, press Run.

## What you need

- **Windows 10 or 11, or Linux**, 64-bit. On Linux: Wayland or X11, and a Vulkan driver.
- **An NVIDIA graphics card** with driver 580 or newer; [older drivers and cards](#which-drivers-and-cards-work) work too. Nodes that only work on pictures, text or media files also run without
  one, and small models such as SD 1.5 and Kokoro do, slowly.
- **Disk space** for PyTorch and the models. Graft shows the sizes before it downloads anything.
- **ffmpeg**, only for video and sound. On Windows the Python setup offers to download it; on Linux install it with your
  package manager.

You do not need Python. Graft keeps its own and never touches the one on your system.

## Install

**Windows.** Run [graft-app-win-Setup.exe](https://github.com/afterlab/graft/releases/latest/download/graft-app-win-Setup.exe).
It needs no administrator rights, adds a Start menu entry and opens `.graft` files. The app is not code-signed yet: when
SmartScreen says "Windows protected your PC", choose **More info**, then **Run anyway**. Remove it under Settings > Apps >
Installed apps; your data folder and [your files](#what-an-update-replaces) stay.

**Linux.** Download [graft-app.AppImage](https://github.com/afterlab/graft/releases/latest/download/graft-app.AppImage),
then:

```sh
chmod +x graft-app.AppImage
./graft-app.AppImage
```

It runs on Ubuntu 22.04 and newer, and on other distributions of that age or newer. It needs FUSE 2: `libfuse2` on Debian
and Ubuntu, `fuse2` on Arch, `fuse-libs` on Fedora.

## First run

Graft opens on the **Start page**. The card **Make your first picture** gets you to one in three steps:

1. **Get it ready** downloads Python for Graft and the model that fits your graphics card. The button says how much that is. It works in the
   background, goes on after a restart, and the card shows how far it is.
2. The workflow opens. Write what you want to see.
3. Press **Run**.

<p align="center">
  <img src="images/start.jpg" alt="The Start page at the first start: a card that gets the first picture ready in three steps, and templates to begin with below it">
</p>

To set up only Python, use Window > Python Setup (Ctrl+Shift+P). It lists every download (Python, the PyTorch build for your driver and the
packages of the built-in nodes), with sizes and the free disk space. **Later** puts it off: a run that needs Python offers it again.

The rest of this page is the same by hand, with a model of your choice.

### Which drivers and cards work

The setup looks at your NVIDIA driver and card and picks the PyTorch build for them. It says which one and why.

| Card | Driver | PyTorch build |
| --- | --- | --- |
| GTX 16, RTX 20, 30 and 40 | 580 or newer | CUDA 13.0 |
| GTX 16, RTX 20, 30 and 40 | 560 to 579 | CUDA 12.6 |
| RTX 50 | 580 or newer | CUDA 13.0 |
| RTX 50 | 570 to 579 | CUDA 12.8, with an older PyTorch (2.11) |
| GTX 900 and 10, TITAN V | 560 or newer | CUDA 12.6 |
| Any | older than that, or none | the CPU build, which is many times slower |

After a driver update, run Window > Python Setup again to get the newer build.

## Get a model

Open the **Models** tab on the right of the window (Ctrl+5). There are two ways:

- **Download a model.** **Model library** shows each one with a picture, its size and its licence. Stable Diffusion 1.5 is
  the smallest for pictures (2.1 GB); SDXL (6.9 GB) makes larger ones.
- **Use files you already have**, as the next section says.

[Models](models.md) lists everything that works out of the box.

### Tell Graft where your models are

Open Edit > Preferences… > Models (Ctrl+,) and choose Add Folder…. The folders are searched from top to bottom, and you can reorder or remove them. A ComfyUI `models` folder works as it is,
with its `checkpoints`, `loras`, `vae`, `diffusion_models` and `text_encoders` folders. Graft reads the files where they are
and never moves or copies them. A file it cannot run is listed with the reason.

<p align="center">
  <img src="images/preferences-models.jpg" alt="The Models page of Preferences: the download folder, and the list of model folders with Up, Down, Remove… and Add Folder…">
</p>

## Make your first picture

1. Open the Start page (Help > Start Page). Its list on the left shows the templates by kind, and the search finds them by model.
2. Pick one for the model you have, for example **SDXL text to image**. Graft fills in the installed model by itself.
3. Change the prompt if you like.
4. Press **Run** on the canvas, or Ctrl+Enter.

The nodes show their progress. The picture appears in the Save Image node and in the **Outputs** tab on the right, and the
file is in Graft's outputs folder (the folder button in Outputs opens it).

<p align="center">
  <img src="images/sdxl-basic.jpg" alt="The window after a run of an SDXL workflow: Templates on the left, the workflow in the middle with its result in the save node, an oil painting of people dancing in the first rain, and the same picture in Outputs on the right">
</p>

The same steps make a sound: the Templates list also has speech, music, stem separation and sound for a video (for example
**Kokoro text to speech** or **ACE-Step 1.5 song**). The result appears in the Save node and in **Outputs** with a waveform, and play, time and
loop are on the bottom row of the viewer.

A 3D model works the same way: pick an image-to-3D template, such as **TRELLIS.2 photo to textured 3D model**, and turn the result in
**Outputs** with the mouse.

When a workflow needs a model you do not have, the node says which one in its field, the Models button in the status bar shows how
many are missing, and the Models tab lists them. For many models the node's list and the Models tab have the download.

## Build your own

Press **Space** on the canvas, or double-click it, and type what you need. Drag from an output to an input to connect two
nodes. Drop a wire on an empty spot and Graft offers the nodes that fit. Press F to see the whole graph.

<p align="center">
  <img src="images/add-node-search.jpg" alt="The Add Node menu over a workflow, with the word upscale typed and the nodes that match it">
</p>

Ctrl+S saves the workflow. Work you did not save is not lost with a crash or a power cut: the next start opens it again
([how](workflows.md#after-a-crash)). To get an earlier result's workflow back, drop its PNG on the window.
[The window](window.md) explains the rest.

## From the command line

`graft run` runs a workflow without the window, and `graft validate` checks one without running it. In an installed copy the
program is:

- **Windows:** `%LOCALAPPDATA%\graft-app\current\graft.exe`
- **Linux:** the AppImage itself, as in `./graft-app.AppImage run workflow.graft`

```sh
graft env sync
graft models list
graft run my-workflow.graft
```

The first line sets up Python, the second lists the models Graft found, the third prints the files it saved. When the app is
open, the run goes to its queue. [Workflows](workflows.md#running-from-the-command-line) has the options, for example how to
set a prompt or a model for one run.

## Updates

An installed copy looks for a newer version after it starts and every 12 hours, and downloads it in the background. The status
bar then shows **Update … · Restart**. Click it, or use Help > Check for Updates, which looks for a still newer version and then asks
whether to restart. Graft waits for running jobs and asks about
unsaved work first, and it never deletes your models, outputs, plugins, settings or workflows. Updates can be turned off in Preferences >
General. If an update does not go through, the version you had starts again and says so. A copy built from source does not update itself. The new version says once that it is there; **What's New** (also in the Help menu)
shows what it brings.

The Python packages are checked after an update. When up to 50 MB of new ones are needed, Graft fetches them by itself and the
status bar says so. Without internet it says that they were not updated, and Graft goes on. For more it offers
**Update Python parts** there, and a run that needs them asks.

### What an update replaces

**Windows.** An installed Graft is in `%LOCALAPPDATA%\graft-app`, a portable one where you unpacked the zip. In there:

| Folder | What it is | An update |
|---|---|---|
| `current` | the program, the examples, the built-in nodes | replaces it as a whole |
| `My files` | what you had put or saved in `current` | leaves it alone |
| `data`, `workflows`, `config.toml`, `graft.portable` | portable mode, when you use it | leaves them alone |

Better keep nothing in `current`. When there is something of yours in it, Graft moves it to `My files` before it updates, in the same folders as before,
and says so once. The outputs, model and workflow folders in Preferences, recent files, open tabs and linked plugins then lead to the new
place. A file of the same name is never replaced: the new one gets a number. A node pack you had put into `current\python\plugins` has to be added
again from there (Window > Plugins > Link folder). When a file cannot be moved because a program has it open, Graft does not update and says which file it is.

Running a newer `Setup.exe` over an installed Graft keeps these folders as well. The uninstaller removes the program and leaves your files in
`graft-app - My files`, beside where `graft-app` was; Graft takes them back when you install it again, or delete the folder when you do not need it.
The `Setup.exe` of an alpha does not do this: uninstall 0.1.0 before you run one.

**Linux.** An update replaces the AppImage file and nothing beside it. Graft copies its examples and nodes to
`~/.local/share/graft-app`, each build in a folder of its own (`<version>-<letters and digits>`). Copies no open Graft uses are removed at the next
start; what you saved in there moves to `~/.local/share/graft/My files` first. Two versions can be open at the same time, and files missing from a copy are
put back by themselves.

Everything else is where [Troubleshooting](troubleshooting.md#where-things-are) lists it, away from the program, and no update touches it.

### Going back to an older version

Download the older version from the [releases](https://github.com/afterlab/graft/releases) and start it; on Windows remove the newer
one first (Settings > Apps), which keeps your data. Turn updates off in Preferences > General, or it updates itself again.

- Your settings, projects, history, outputs, models and plugins stay.
- The Python packages are renewed for that version, as after an update.
- A workflow you saved with the newer version opens too. A node or an input the older version does not have is reported as unknown and
  stays in the file, also when you save it. A file in a format the older version cannot read is refused with a message and not changed.

## Next

- [The window](window.md): what is where.
- [Models](models.md): what works, licences, where files go.
- [Variables and secrets](variables.md): addresses and keys for the nodes that send a result to a web service or a bucket.
- [Coming from ComfyUI](comfyui-to-graft.md): open your ComfyUI workflows.
- [Workflows](workflows.md): batches, sharing, scripts.
- [AI agents](mcp.md) and [plugins](plugins.md).
