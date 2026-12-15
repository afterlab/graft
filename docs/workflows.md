# Workflows

A workflow is a graph of nodes saved as a `.graft` file: plain JSON that the app, the command line and the
MCP server all read and write. This page covers how workflows are put together, how to run them without the
app, and how to share them. The exact format is specified in [contracts/graph-format.md](contracts/graph-format.md).

## Nodes, ports and types

Every node has typed input and output ports. An input holds either a constant (shown as a widget on the node)
or a link from an output; there is no separate "widget" and "input" kind. Types carry the model family:
`Model<sdxl>` cannot be linked into a node that wants `Model<flux1>`, so a wrong link is refused while
you edit instead of failing in the middle of a run. A list reaching an input that wants one item runs the
node once per item.

Other parts of a graph:

- **Subgraphs** (Graph > Convert to Subgraph, Ctrl+G) fold a group of nodes into one node with its own inputs
  and outputs. Plugins ship node types made this way (the face detailer of `graft.detect` is one).
- **Control flow**: `graft.flow` has Map, Loop, If and Retry, for example "run the detailer again until the
  detector finds exactly one face" (`examples/retry-single-face.graft`).
- **Frames** group nodes visually; **reroutes** shape long wires. Frames are structure: a new, resized, fitted
  or grown frame lands on the canvas's dot grid, rounding outward, so frames around similar nodes line up. With
  Snap to Grid on (the default; View menu, or the dots button beside the zoom percentage) nodes, frames and
  reroutes also move by whole grid cells while you drag them (Alt held bypasses it). Graph > Align to Grid puts the
  selection, or everything when nothing is selected, back on the grid in one undoable step; opening a file never
  moves anything.
- **Interface**: named inputs and outputs of the whole workflow (Graph > Interface and Recipe, Ctrl+Alt+I),
  bound to node ports. They are what `graft run --input` sets and what an agent sees when the workflow is
  published as a recipe ([MCP and agents](mcp.md#recipes)).

Results are cached per node: change one input and only the nodes downstream of it run again. Expensive
results (text encodings, decoded images) can also be cached on disk across sessions.

## Batch runs in the app

The Run widget floats in the canvas (bottom centre at first; drag it to any edge or corner, or pick a place in
View > Run Widget Position). Its play button runs the workflow on screen; the number beside it ("×4") is the
Run count, 1 to 100: click it to pick one (also Run > Run Count), or scroll over it. Run and Ctrl+Enter queue
that many runs at once, each with its own seeds by the same rule as `--count`. Each workflow keeps its own
count, saved in the file with the view (`layout.root.run_count`). Run > Run Until Cancelled (also in the
widget's menu) queues one run, then the next whenever the last one finishes, for an overnight batch; it
stops at Stop or when a run fails. The Queue groups a batch under one row ("portrait: 3 of 10") with a row
per run (a `--count` from the command line or an agent's `count` is grouped the same way), the status bar reads "Run 3 of 10", and every run saves its own outputs, each with its manifest and
seed, in Outputs.

While runs go, the play button becomes Stop (a red square). Stop, Run > Cancel Run (Ctrl+.), Cancel in the
Queue, and Esc on the canvas (when nothing else there takes Esc) all do the same: they stop the running job
mid-node (between sampler steps, upscale tiles or VAE decode tiles, within about a second), drop the rest of the batch and end
Run Until Cancelled. A node that does not stop within 5 seconds has its worker stopped and restarted. Queue
Another Run (and Queue N More Runs) is in the widget's menu.

## Running from the command line

```sh
graft validate examples/sdxl-vpred-basic.graft
graft run examples/sdxl-vpred-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-vpred-model.safetensors", "kind": "checkpoint"}' --input prompt="a red bicycle leaning on a brick wall" --input steps=20
```

| Option | Meaning |
|---|---|
| `--input name=value` | set an interface input of the workflow |
| `--set node:port=value` | set any input of any node; the value is JSON when it parses as JSON, else text |
| `--targets n1,n2` | run only what these nodes need (`interface`: the interface outputs; images and audio are saved into the outputs folder, text is printed) |
| `--count N` | queue the workflow N times, 1 to 100: a random seed is new every run, an increment seed goes up by one per run, a fixed seed stays |
| `--out DIR` | write the outputs to this folder |
| `--cache use\|refresh\|off` | use the cache (default), recompute everything, or neither read nor write it |
| `--json` | print one JSON event per line on stdout instead of progress lines |
| `--logs` | also print worker logs and the memory picture |
| `--attach` / `--headless` | send the job to the running app, or always run in this process |
| `--approve sync_environment[=env]` | let this run build a Python environment it needs (`graft env sync` does it ahead) |

Exit codes: 0 done, 1 the run failed, 2 the workflow is invalid, 3 cancelled (Ctrl+C), 4 usage error (also
`graft <name>` when the name is neither a command nor a file). A relative file path given with `--set` or
`--input` (`{"path": "photo.png"}`) is read from the current directory; input files named inside a workflow
(`inputs/photo.png`) are read relative to the workflow file. A `Seed` input takes a plain number
(`--input seed=7`: that seed, fixed). Side-effect nodes run on your own runs without a question; a run an
agent starts over MCP asks first (Preferences > Approvals, "Agent actions").

`graft validate` prints every problem with its node and port (`error[model.missing] n_ckpt.ckpt: ...`) and
exits 2 when there is an error; `--json` prints the same as a list. It makes the checks `graft run` makes
before it starts, so a workflow that validates is not refused; `graft run` prints the same warnings (a
changed bank file, `bank.hash_changed`) before it runs.

## Workflows inside images

Every PNG that Save Image writes carries the workflow that made it and a run manifest (models with their
hashes, seeds, timings). Drop such a PNG on the app to open its workflow, or extract it:

```sh
graft graph from-png ~/.local/share/graft/outputs/sdxl-basic_00001.png -o ~/restored.graft
graft validate ~/restored.graft
```

`graft run` and `graft validate` also take the PNG itself.

## Sharing a workflow

A workflow records the plugins its nodes come from (`requires.plugins`: source, version and commit for git
plugins). Opening it where a plugin is missing offers to install exactly that version; from the command line,
`graft plugin sync <workflow>` does the same.

To hand a workflow to someone together with the files it reads (input images, masks, wildcard banks), export
a bundle, a zip file or a new folder:

```sh
graft graph export examples/sdxl-basic.graft ~/sdxl-basic.zip
graft graph import ~/sdxl-basic.zip
```

`import` unpacks next to the zip (or `--into DIR`) and prints the path of the workflow inside. In the app
these are File > Export Workflow and File > Open. File > Export Workflow with Plugin Sources (and
`graft graph export --vendor-plugins`) also packs the source of every git plugin the workflow uses, so the
bundle opens offline. Model files are never put in a bundle; the workflow names them by name and hash.

## The examples

The `examples/` folder holds reference workflows. Their model inputs name a kind, an architecture and a file-name
pattern, not a file: opening, validating or running one fills each loader with an installed file of that kind
([types.md](contracts/types.md)). Pick another file in the loader, or use `--set`, as above.

| File | Shows |
|---|---|
| `sdxl-basic` | the smallest SDXL text-to-image graph |
| `sdxl-hires-fix` | SDXL with a latent upscale and a second pass |
| `sdxl-vpred-basic` | a v-prediction SDXL graph with an interface (prompt, seed, steps, CFG) |
| `sdxl-vpred-ztsnr` | v-prediction with zero-terminal SNR |
| `sdxl-vpred-full` | LoRAs, wildcards, hires fix, face detailer, tiled upscale and a LUT |
| `retry-single-face` | Retry: accept an attempt only when the detector finds exactly one face |
| `flux-schnell-fp8-offload` | FLUX schnell in fp8, sequential offload, T5 on the CPU, 4 steps |
| `flux-dev-gguf-q4ks` | FLUX dev from a Q4_K_S GGUF transformer |
| `flux-dev-gguf-sdxl-detail` | a FLUX base pass, an SDXL face detail pass and a model upscale |
| `flux-free-vram-sdxl` | a FLUX base pass, Free VRAM, then an SDXL img2img refine |
| `flux-inpaint` | FLUX masked inpainting with a grown, feathered mask |
| `flux-krea-dev` | FLUX.1 Krea dev at 1024x1024, 28 steps, guidance 4.5 |
| `flux-kontext-edit` | FLUX.1 Kontext dev edits a picture from an instruction |
| `flux-speed-lora` | FLUX.1 dev with a published speed LoRA at 8 steps |
| `zimage-turbo` | Z-Image Turbo at 1024x1024, 9 steps, CFG 0 |
| `zimage-turbo-lora` | Z-Image Turbo with a Z-Image LoRA at strength 0.8 |
| `sdxl-lora` | SDXL with one LoRA |
| `sdxl-lora-stack` | SDXL with a LoRA Stack node |
| `sd15-basic` | the smallest Stable Diffusion 1.5 text-to-image graph |
| `zimage-turbo-nag` | Z-Image Turbo with NAG guidance, giving a negative prompt at CFG 0 |
| `krea-2-turbo` | Krea 2 Turbo, few steps |
| `krea-2-raw-turbo-lora` | Krea 2 Raw with the Turbo LoRA |
| `krea-2-raw-apg` | Krea 2 Raw with APG guidance |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text-to-image |
| `qwen-image-21-turbo-lora` | Qwen-Image 2.1 with a step LoRA |
| `qwen-image-21-edit` | Qwen-Image 2.1 edit with condition images |
| `qwen-image-21-vae-alpha` | an image with alpha through the Qwen-Image 2.1 RGBA VAE |
| `qwen-image-vae-round-trip` | a Qwen-Image VAE (Wan 2.1 architecture) encode and decode round trip |
| `folder-batch` | Load Images from Folder: one run per image of a folder |
| `image-scale-letterbox` | Scale Image to a size with letterbox bars |
| `image-scale-megapixels` | Scale Image to a megapixel count |

Each image family also ships text to image, image to image, hires fix and tiled upscale templates (Library sidebar >
Templates, or the start screen). Image to image and tiled upscale start from your picture: pick it in Load Image. Family pages with files, nodes, defaults and limits are in [families](families/).

The built-in packs ship more under `python/plugins/*/examples/` (ControlNet, IP-Adapter, video and audio).
