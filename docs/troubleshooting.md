# Troubleshooting

## Where things are

Edit > Preferences… > General shows the folders this copy of Graft uses (workflows, outputs, wildcards, its own data), each with
Open. The model folders are on the Models page, and Open Logs is under Python and Media.

| What | Linux | Windows |
|---|---|---|
| The program (installed) | the AppImage, where you keep it | `%LOCALAPPDATA%\graft-app` |
| Files of yours that were in the program's folder ([why](getting-started.md#what-an-update-replaces)) | `~/.local/share/graft/My files` | `%LOCALAPPDATA%\graft-app\My files` |
| Downloaded updates | `/var/tmp/velopack/graft-app` | `%LOCALAPPDATA%\graft-app\packages` |
| Config file | `~/.config/graft/config.toml` | `%APPDATA%\graft\config\config.toml` |
| Data folder (environments, index, caches, plugins) | `~/.local/share/graft` | `%LOCALAPPDATA%\graft\data` |
| Outputs | `~/.local/share/graft/outputs` | `%LOCALAPPDATA%\graft\data\outputs` |
| Your [assets](assets.md) | `~/.local/share/graft/assets` | `%LOCALAPPDATA%\graft\data\assets` |
| Graft's own model folder | `~/.local/share/graft/models` | `%LOCALAPPDATA%\graft\data\models` |
| Wildcard bank files | `~/.local/share/graft/wildcards` | `%LOCALAPPDATA%\graft\data\wildcards` |
| Logs (`graft.log`; the part before it in a long session is `graft.earlier.log`, at most 5 MB each; the session before is `graft.previous.log`) | `~/.local/share/graft/logs` | `%LOCALAPPDATA%\graft\data\logs` |

## Environment variables

| Variable | Effect |
|---|---|
| `GRAFT_DATA_DIR` | use another data folder (a separate engine, index, environments and plugins) |
| `GRAFT_OUTPUT_DIR` | write outputs here |
| `GRAFT_MODEL_DIRS` | model folders, separated by `:` (`;` on Windows); replaces the configured list |
| `GRAFT_PLUGIN_DIRS` | folders with plugins to load instead of the built-in packs |
| `GRAFT_PYTHON_ROOT` | the `python/` folder of a checkout (the SDK, the worker and the built-in packs) |
| `GRAFT_LOG` | log filter, for example `info` or `graft_workers=debug` (default `warn`) |
| `GRAFT_UV`, `GRAFT_UV_CACHE_DIR` | use this uv binary; keep uv's download cache here |
| `GRAFT_TORCH_INDEX` | force a PyTorch package index instead of the one matched to your driver |
| `GRAFT_FFMPEG`, `GRAFT_FFPROBE` | ffmpeg and ffprobe binaries for the video and audio nodes |
| `GRAFT_REDUCED_MOTION` | set to anything, nothing in the window moves by itself |
| `GRAFT_FRAME_LOG` | write the frame times of the window to this file, one line a second (`-` for the terminal), with the pace at which things move and why it is that (`free`, `run`: a run uses the graphics card, `late`: frames came late); `tools/frame_times.py` reads it |
| `GRAFT_GIT_TIMEOUT` | seconds before a git operation of a plugin install gives up |

## Common problems

**Add Node shows only a few utility nodes, or a command fails with "no built-in plugin packs found".** The binary did not
find the built-in node packs. It looks for `python/` next to itself, in a folder above it and in the checkout it
was built from, so a copied binary works while that checkout exists. The error lists the folders it searched; set
`GRAFT_PYTHON_ROOT=<checkout>/python`.

**"Graft's own parts are missing".** Files that came with Graft are gone or broken and could not be put back by themselves. Press **Repair**. When that does not
help, install Graft again: your workflows, models and settings stay as they are.

**"Python could not start", and the queue is paused.** Every run would fail the same way, so the others wait. **Repair** puts Graft's own files back,
tries Python once more and goes on with the runs; if it still does not start, it offers to set Python up again. **Show Details** opens the run that failed, with the
whole error. "Same error twice" is the same pause for two runs in a row with one error: put right what it says and press **Resume**.

**An example says `model.missing`.** Model names in the examples are placeholders. Pick your own file in the
loader node, or pass it with `--set`. A model is named by its path inside its model folder, as
`graft models list` shows it (`checkpoints/my-sdxl-model.safetensors`), not by the bare file name.

**A gated download is refused.** The message says "HTTP 401" or "HTTP 403" and either "the source needs a Hugging Face token" or
"the source refused the Hugging Face token". Three causes: you have not accepted the terms on the model's Hugging Face page
(open it with the account the token belongs to and accept), no token is saved (Preferences > Models, or `graft models token set`),
or the token has no access (make a read token on the account that accepted the terms). Then download again; the part already fetched is kept. See [Gated models](models.md#gated-models).

**My model is listed as `unsupported`.** The reason follows on the same line: it is a family Graft does not run
yet, or a file it cannot read. `graft models list --json` shows what the header check found.

**A new file does not show up.** The app watches the model folders while it runs, and every command started
without the app brings the index up to date (new, changed and removed files, a plugin's new rules) before it
reads it. If a file is still missing, `graft models scan` prints what it found, and `graft models list --json`
why a file is unsupported. A model drive that is connected while the app runs is found within half a minute, and its files
are not read again if they are as they were.

**Python setup fails or wants to download too much.** `graft env plan` shows what a sync would download, with
sizes and the disk check, without downloading. `graft env sync -v` prints uv's own output. Environments live
under `~/.local/share/graft/e/`; deleting that folder and syncing again rebuilds them.

**Old Python environments take room.** A new version of Graft, or another set of plugins, can get a new environment beside the
one before. `graft env gc` (Preferences > Python and Media > Old environments > Remove…) lists those nothing uses and
deletes them after asking; going back to the older version builds its environment again. The size is "up to" because the files
an environment shares with Graft's package cache (`~/.local/share/graft/uvc/`) stay there.

**`graft env sync` or `graft env gc` refuses to run.** The app (or another `graft run` or `graft mcp`) is serving the same data
folder and holds its lock. Use Window > Python Setup in the app, or close the app first. Only one engine serves a
data folder at a time; `GRAFT_DATA_DIR` gives a command a separate one.

**A plugin's nodes are missing or marked broken.** `graft plugin list` shows every plugin with its environment
state and its number of errors; Window > Plugins shows the messages. A plugin that is turned off says why, for example that it
needs a package version Graft does not have: look for an update of it. After editing a plugin's code or
`pyproject.toml`, `graft plugin reload` rebuilds its manifest.

<a id="a-text-lost-its-line-breaks"></a>
**A text lost its line breaks, or a number its last decimals.** Up to 0.1.0-alpha.4, showing a node at full detail
(opening a subgraph, zooming in) could join the lines of a String input and round a number to its step; saving the
workflow then kept it. Newer versions do not do this, but a file saved that way stays as it is. To find the damage, look
at text inputs that hold lists, such as the Presets of Tag Selector: several entries on one line, with no space
where one ends and the next begins (`[Ada]Ada - red[Bo]Bo - green`). The prompt fields that highlight weights were not
affected. To restore the values:

- The workflow is still open in the old version: first leave the subgraph the node is in (for a node at the top level,
  open a subgraph), since a node on screen changes its values again at once. Then undo the "Edit ..." steps you did not
  make (Ctrl+H lists them) and save before you go back to the node.
- You have a PNG saved before the damage: it carries the workflow as it ran. Drop it on the app, or run
  `graft graph from-png old.png -o earlier.graft`, and copy the text from there. Open Workflow on a finished run in the Queue
  does the same from the pictures that run saved. Graft also keeps the
  workflow of each run itself: select any output in Outputs and open its workflow. A `.graft-manifest.json` beside an output holds it
  under `graph`.
- Otherwise use a copy from a backup, an exported bundle or version control, or type the line breaks in again. Files in
  the `recovery` folder do not help: they hold the workflow as it was last open, with the damage.

**Out of GPU memory.** Graft runs the node again by itself with less of the model on the card, at the end with one block at a time
([how](models.md#memory)). If it still fails, make the picture or clip smaller, use a smaller file of the model (GGUF, fp8), close other programs
that use the card, and use Run > Free VRAM between large jobs. Did you set a `memory_mode` yourself, in the config or on a loader? Put it back
to `auto`: Graft only tries again in that mode.

**Graft uses a lot of system memory.** Click the RAM reading in the status bar: the card shows the RAM in use over the last ten
minutes and the models held. Run > Unload All Models and Run > Clear Results give it back, and the limits are in the config
file ([Models](models.md#memory)). Releases before 0.1.0-alpha.5 did not limit the cached results by size; there, lower
`memory_entries` under `[cache]`.

**The disk fills up, or the queue says "Paused: disk space".** Graft keeps two things that can grow. The previews of this
session (`~/.local/share/graft/tmp/`, `%LOCALAPPDATA%\graft\data\tmp` on Windows) go when Graft closes, and while it runs the
oldest go once they take more than 5 GB. The disk cache (`cache` in the data folder) holds up to 20 GB of results for later
sessions. When less than 10 GB is free on the disk, whatever filled it, Graft deletes old previews first, then the oldest
results of the cache. If that is not enough the queue pauses: the run on the way finishes, the others wait and go on by themselves once
there is room. What the open workflows show and your saved outputs are never deleted. `graft storage status` shows the sizes,
`graft storage clear previews` and `graft storage clear cache` empty them now.
Preferences > Storage shows the same sizes, sets the limits and has Clear. The limits in the config file:

```toml
[storage]
temp_gb = 5        # previews and other temporary files of a session; 0 = only what is in use
keep_free_gb = 10  # free space Graft leaves on the disk; 0 = not looked at, the queue never pauses

[cache]
disk_gb = 20       # results kept for later sessions; 0 = none
```

**`.graft-manifest.json` files beside the outputs.** Up to 0.1.5 Graft wrote one beside every output. Now it keeps what made an output in
its own data folder, and the outputs folder holds only outputs. Preferences > General > **Tidy Up…** moves the old ones to the trash
([What made an output](workflows.md#what-made-an-output)).

**"Preview no longer kept".** The preview of an older run made room for newer ones. Run the workflow again to make it, or use a
Save node for pictures you want to keep.

**"@mira is not on this PC", or a file of an asset is gone.** The workflow names an asset your library does not have, or the file it points to was moved.
Press the chip under the prompt: **Import…** takes an `.assets.zip`, **Choose another…** puts one of yours in its place, and **Write as plain words** leaves the
word as it is. For a file that was moved, **Find file…** is on the asset's page ([Assets](assets.md#another-pc-and-sharing)).

**The model does not look at my asset.** Look at the chip under the prompt. "Reads words only" means that this model takes no pictures, so it gets the
description; a LoRA of the asset, or a model with references, does more ([what each model does](assets.md#what-each-model-does-with-it)).

**Video or audio nodes say ffmpeg is missing.** Install ffmpeg, or set its path in Edit > Preferences… > Python and Media (or
`[media] ffmpeg = "/path/to/ffmpeg"` in the config, or `GRAFT_FFMPEG`).

**The window does not open on Linux.** GPUI needs a working Vulkan driver and a Wayland or X11 session. Run
`GRAFT_LOG=info graft` from a terminal to see the error. The command-line commands work without a window.

## Reporting a bug

Open an issue on [GitHub](https://github.com/afterlab/graft/issues) with the Graft version (`graft --version`),
your OS and GPU, what you did, and the output of the failing command with `GRAFT_LOG=info`. For a failed run,
`graft run <workflow> --logs` includes the worker logs. Leave out file names and paths you do not want to share.
