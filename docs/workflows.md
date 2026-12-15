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
| `anima` | Anima base text to image at 1024x1024: Qwen3 0.6B prompt and negative, 30 er_sde steps, CFG 4.5 |
| `anima-lllite` | Anima following a Depth Anything 3 depth map through an Anima ControlNet-LLLite depth patch, CFG 4.5 |
| `anima-turbo` | An Anima turbo model or a turbo-style merge: 12 Euler steps at CFG 1 |
| `birefnet-remove-background` | BiRefNet: a hard mask and a soft matte with cleaned edge colours, previewed over the picture |
| `flux-dev-attention-backends` | FLUX.1-dev fp8 with a chosen attention backend: FLUX.1-dev fp8, 1024x1024, 20 Euler steps, with Model attention between the loader and the sampler |
| `flux-dev-compile-blocks` | FLUX.1-dev fp8 with regional torch.compile: FLUX.1-dev fp8, 1024x1024, 20 Euler steps, with Compile model (blocks) between the loader and the sampler: one compiled function serves every double and single block, so only the first run pays the compile time |
| `flux-dev-step-cache` | FLUX.1-dev fp8 with a step cache: FLUX.1-dev fp8, 1024x1024, 28 Euler steps, fixed seed, with Step cache (First Block Cache, threshold 0.12) between the loader and the sampler: on steps where the first double block changes little the remaining blocks are skipped and their cached residual is added |
| `flux-pulid` | FLUX.1 dev PuLID: A reference face is rendered first (FLUX.1 dev, fixed seed); Apply PuLID (v0.9 for FLUX, weight 1.0) keeps that face in a new scene, without CFG |
| `flux-redux-variation` | FLUX.1 Redux image variation: FLUX.1 dev with the Redux style model: a picture goes through SigLIP and Redux and its 729 tokens join the (empty) prompt, so FLUX draws a variation of it. 20 Euler steps, distilled guidance 3.5, strength 1.0 (try 0.5 for a looser variation, or attn_bias) |
| `flux2-dev` | FLUX.2 dev from a Q3 GGUF with the Mistral-Small-3 text encoder (4-bit), guidance 4, 20 steps |
| `flux2-klein-4b` | FLUX.2 klein 4B: Qwen3-4B text encoder, 1024x1024, 4 steps at CFG 1 |
| `flux2-klein-9b-gguf` | FLUX.2 klein 9B from a Q4_K_M GGUF with the Qwen3-8B text encoder, 4 steps |
| `flux2-klein-edit` | FLUX.2 klein two-reference edit: two pictures as references 1 and 2 (`input/source.png` and a crop of it) |
| `flux2-vae-roundtrip` | A picture through the FLUX.2 VAE and its small-decoder variant (encode, decode, save both) |
| `flux3-klein` | FLUX 3 Image Klein (distilled, Q4_K_M GGUF): Qwen3-VL-4B text encoder, FLUX.2 VAE, 1024x1024, 16 steps at CFG 1 |
| `flux3-klein-base` | FLUX 3 Image Klein base (Q4_K_M GGUF): 50 steps at CFG 3.5 with an empty negative prompt |
| `flux3-klein-edit` | FLUX 3 two-reference edit (`input/source.png` and a crop of it) with a layout box that adds an element |
| `flux3-upsampler` | The FLUX 3 prompt upsampler expands a request and an edit instruction (from the first picture, kept whole and cropped back), both rendered |
| `image-captions` | Describe (Qwen3-VL), Caption (Florence-2) and Tag image (WD tagger) of one picture, saved as a `.txt` beside the saved picture and as numbered text files |
| `krea-2-edit` | Krea 2 Turbo with a Krea 2 edit LoRA edits `input/source.png` from an instruction (grounded prompt, reference fitted to the output) |
| `moss` | MOSS-Image 1024: MOSS-Image SFT text to image at 1024x1024: Qwen3.5-9B prompt and negative, 28 Euler steps on the simple schedule (sigma shift 5), CFG 3 with the negative side skipping block 22, the FLUX.2 small-decoder VAE, fixed seed |
| `moss-edit` | MOSS-Image edit with the edit LoRA: Edit one picture with the MOSS edit LoRA on MOSS-Image SFT: the source scaled to one megapixel and encoded, added as the reference of both the prompt and the negative (reference tokens at t = 0, attending only to themselves), the output the size of the source (its latent at denoise 1), 30 Euler steps at CFG 4 with the negative side skipping block 22 |
| `prompt-enhancer-qwen-image-21` | the Qwen-Image 2.1 prompt enhancer rewrites a short prompt (greedy), saved with Save text |
| `qwen-image` | Qwen-Image 2512 (Q4_K_M GGUF) at 1024x1024, 30 steps, true CFG 4, the transformer at a 12 GB VRAM budget |
| `qwen-image-21-fun-controlnet` | Qwen-Image 2.1 Turbo following a Depth Anything 3 depth map through the Qwen-Image 2.1 Fun ControlNet Union patch |
| `qwen-image-edit` | Qwen-Image-Edit 2511 (Q4_K_M GGUF) edits a picture by instruction at about 1 MP in its aspect, 20 steps, true CFG 4 |
| `qwen-image-edit-two-images` | Qwen-Image-Edit 2511 combines two pictures (Picture 1, Picture 2) by instruction |
| `qwen-image-fun-controlnet` | Qwen-Image 2512 (Q4_K_M GGUF) following a canny map through the 2512 Fun ControlNet Union patch on both prompts, true CFG 4 |
| `qwen-image-layered` | Qwen-Image-Layered splits a picture into 4 RGBA layers at the 640 bucket, 30 steps; one transparent PNG per layer |
| `qwen-image-lightning` | Qwen-Image with the Lightning 8-step LoRA: 8 steps, CFG 1, fixed shift mu = ln 3 (set the LoRA file) |
| `regional-flux-schnell` | FLUX.1 schnell regional prompts: two characters: FLUX.1 schnell fp8 (4 euler steps, one pass) with regional conditioning: a scene prompt and one prompt per half, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the scene prompt fills what the masks leave. 1024x1024, fixed seed |
| `regional-sdxl` | SDXL regional prompts: two characters: sdxl-basic with regional conditioning: a background prompt for the scene and one prompt per half of the picture, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the background fills what the masks leave. 1024x1024, 30 dpmpp_2m karras steps, CFG 6, fixed seed |
| `regional-zimage-area` | Z-Image Turbo regional area: Z-Image Turbo (9 euler steps, CFG 0) with an area entry: the scene prompt covers the picture and a second prompt is limited to the right 40% (Conditioning set area (percent)); the model runs that prompt on the cropped latent and pastes it back with a soft edge. 1024x1024, fixed seed |
| `sam3-segment` | SAM 3: every instance of a text prompt, and an exemplar box with a negative point, previewed as mask overlays |
| `sam3-track-video` | SAM 3: find an object on one frame of `input/pan.mp4` and follow it both ways |
| `sdxl-detail-daemon` | SDXL with a Detail Daemon (amount 0.3) on the model and its schedule curve saved; set the amount to 0 for the plain render |
| `sdxl-detail-pass` | SDXL group image, SAM 3 finds the people, Detail Pass redraws each at denoise 0.4, then a 2x upscale colour matched back (needs a SAM 3 file) |
| `sdxl-instantid` | SDXL InstantID: A reference face is rendered first (SDXL, fixed seed); Apply InstantID then keeps that face in a new scene (IP-Adapter identity tokens at 0.8 and the IdentityNet on the face keypoints at 0.8) |
| `sdxl-named-wires` | SDXL with named wires: sdxl-basic with the checkpoint's model, clip and vae carried by Set and Get (named wires) instead of long links: it compiles to the same plan as the wired graph |
| `sdxl-prompt-schedule` | SDXL with a scheduled prompt (`[cabin:castle:0.4]`) and a Variation seed at strength 0.15 |
| `sdxl-pulid` | SDXL PuLID: A reference face is rendered first (SDXL, fixed seed); Apply PuLID (v1.1, fidelity, weight 1.0) keeps that face in a new scene |
| `sdxl-step-cache` | SDXL with a step cache: sdxl-basic, 30 dpmpp_2m karras steps at CFG 6 and a fixed seed, with Step cache (TeaCache, threshold 0.1) on the model: while the estimated change of the UNet output (its input change times the rate measured between computed calls) stays under the threshold the call is skipped and the last denoised estimate is reused |
| `zimage-turbo-dype-2048` | Z-Image Turbo at 2048 with DyPE: Z-Image Turbo text to image at 2048x2048 (four times its native area), twice from the same seed: once plain and once through DyPE (YaRN, base 1024, kappa = t^2), so the two pictures show what the position extrapolation changes: one composition instead of repeated or stretched subjects. 9 Euler steps, simple schedule, CFG 0; Qwen3-4B text encoder and the FLUX.1 autoencoder |
| `zimage-turbo-fun-controlnet` | Z-Image Turbo following the canny edges of `input/source.png` through the Fun ControlNet Union 2.1 lite patch (Apply control patch, strength 0.75) |

Each image family also ships text to image, image to image, hires fix and tiled upscale templates (Library sidebar >
Templates, or the start screen). Image to image and tiled upscale start from your picture: pick it in Load Image. Family pages with files, nodes, defaults and limits are in [families](families/).

The built-in packs ship more under `python/plugins/*/examples/` (ControlNet, IP-Adapter, video and audio).
