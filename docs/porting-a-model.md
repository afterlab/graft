# Porting a model to Graft: the checklist

A step-by-step checklist for turning a model (an official repository, a research release, a file already on
disk) into a native Graft plugin. It is written so an agent can follow it unattended: every step says what to
do and how to check it, and every step ends ticked or marked N/A with the reason. The plugin guide
([plugins.md](plugins.md)) explains the pieces; this file is the order to do them in.

Copy the [checklist block](#checklist-block) into the plugin's `PORTING.md` and tick it as you go. The agent
skill [`docs/skills/port-a-model/SKILL.md`](skills/port-a-model/SKILL.md) wraps this file (copy or link the folder into an
agent's skills folder).

Ground rules for the whole port:

- **Nothing is downloaded behind the user's back.** Use files already on disk. When the port needs weights,
  configs or packages that are not there, stop and ask; Graft's own environment builds go through approvals.
- **Model code stays Python, behind the SDK.** No changes to the engine, no Python bindings. Node code imports only
  `graft` and `graft_core.toolkit` from Graft ([What a plugin may import](plugins.md#what-a-plugin-may-import)): that is
  what keeps working in every 0.1.x release. Never `graft_worker`, never another module of `graft_core`. A plugin that uses
  the toolkit sets `requires = { "graft.core" = "^0.1" }` and the `torch` environment group.
- **Respect licences.** Read the reference implementation; copy code only when its licence allows it in your
  plugin, and keep its notice. Vendored configs and tokenizers carry their licence files.
- **Run the real thing.** Each check below is a real command or a real run whose output you look at, not a
  test suite.

## 0. Scope the port

- [ ] Name the model, its licence, the files on disk (weights, config, tokenizer) and their formats
      (safetensors, GGUF, pickle). Check each with `graft models list --json`: kind, arch, dtype, and
      `unsupported` with the reason.
- [ ] Read the reference inference code and write down the pipeline as stages (load, encode text, encode
      image, sample, decode, post-process) with the tensors that flow between them.
- [ ] List what Graft already has for each stage: `graft nodes list`, `search_nodes` over MCP, and the toolkit
      (`weights` for safetensors / GGUF / fp8 loading, `text` for text and image encoders, `family`, `sampling`, `lora`,
      `video` for tiled VAE runs, ...). Reuse beats re-implementing.
- [ ] Decide the node split (step 9) before writing code, and the names (step 9, "Names").

Check: a short plan in `PORTING.md`: files, stages, reused pieces, nodes.

## 1. Scaffold

```sh
graft plugin new <publisher>.<name> --dir <dev folder> --no-build --toolkit
cd <dev folder>/<publisher>.<name> && git init && git add -A && git commit -m "chore: scaffold"
```

- [ ] `--toolkit` writes a project that uses `graft_core.toolkit`: it requires `graft.core` and shares its environment. Leave it out for a plugin
      that keeps to `graft` and wants an environment of its own (step 2).
- [ ] Plugin name: dotted lower case, publisher first (`acme.depth`). It prefixes every node type id.
- [ ] `[tool.graft] modules` lists every module that declares nodes.

Check: `graft plugin add --link --yes .` then `graft run example.graft` runs the scaffold's Greeting node and exits
with code 0.

## 2. Dependencies and environment

- [ ] List what the nodes import in `[project].dependencies` (torch, transformers, ...), without `graft-sdk` and
      `graft-worker`: Graft's environment brings them. Give each the range of versions that works
      (`"torch>=2.9"`), never one exact version: a later Graft has newer packages.
- [ ] Keep `requires = { "graft.core" = "^0.1" }`, which `--toolkit` wrote, when the plugin imports `graft_core.toolkit` (a model family always does). It
      then runs in the built-in packs' environment and worker (no second torch, GPU tensors stay in one process), with Graft's
      package versions. If a range excludes one of them, the plugin is turned off with the reason.
- [ ] A package that must have another version than Graft's rules the toolkit out: such a plugin requires no other plugin, has an
      environment group of its own and imports only `graft`.
- [ ] Lock with the core pack's lock as the preference, so that you test with Graft's versions:
      `cp <graft>/python/plugins/graft-core-nodes/uv.lock uv.lock && uv lock` (it asks the package index for what Graft does not have). The project
      that `plugin new` wrote has the core pack's PyTorch index.
- [ ] Commit `uv.lock`. Without it Graft warns that the environment cannot be built reproducibly.
- [ ] After changing `requires`, the environment group (or any `[tool.graft]` key), `graft plugin reload` builds the environment that the new
      `pyproject.toml` asks for and rebuilds the manifest in it.

Check: `graft env status` lists the plugin on the same line as `graft.core`. A line `turned off:` names the package whose version
your range excludes. A line of its own means `requires` is missing and the locks differ. `graft env sync <plugin>` ends `Ready`.
Joining the environment changes the shared environment's id, so the next sync rebuilds it once (mostly from
the uv cache).

## 3. Architecture id and types

- [ ] A new family gets an arch in `[tool.graft] archs` (`{ id, title, latent = { channels, downscale } }`,
      with `size_step` when the sides must be a multiple of more than `downscale`, and `max_pixels`, the largest size it is made for;
      dotted children for variants: `myfam.v2`), or `g.arch_spec(...)` in its own module. Reuse an existing id when
      the model really is that family. With it the family is among the choices of **Empty latent** (an image or a video latent); add
      `text_encoder = "qwen3_4b"` (the encoder its text slot reads) for **Load text encoder** and `vae = true` for **Load VAE**.
- [ ] The Sampler settings that fit it: `g.arch_spec(..., sampling=toolkit.family.fitting(_sampling(ARCH), variants))`, with a
      `fitting_variant` for each variant a loader's `variant` input or the file name picks (the same words the loader reads); a model
      wired into a new Sampler then gives it these steps, CFG, sampler and scheduler.
- [ ] A family the shared latent, sampling, LoRA and VAE nodes serve registers a `FamilySpec`
      (docs/contracts/families.md) from its own folder: `family.py` (spec + `toolkit.family.register_family`), `inspect.py` (header-only
      variant, storage, config from shapes), `network.py` (build on meta, key conversion, quantised load), `text.py`,
      `adapter.py`, `lora_keys.py`, `nodes.py`, `configs/<id>/{config.json, LICENSE.md, SOURCE.md}`,
      `preview_matrices.json`, and, in Graft's own repository, `dev/graft_core_dev/families/<family>.py` for the checks.
      **Config from shapes:** the loader infers hidden size, heads and block counts from the tensors and takes from the
      vendored config only what shapes cannot give, so tiny files run the real code path. Networks call
      `graft_core.toolkit.attention.attention()` and wrap their block loop in `graft_core.toolkit.sampling.run_blocks`.
- [ ] Every name the plugin registers starts with its own name or its package's (`acme_tinynet`, `acme_tinynet.weights`): architectures, model kinds, loaders, opaque
      kinds, caches, the ids of its VAE, its text recipes and its sampler hooks. They are in workflows for good, `python -m graft check` refuses others, and a name
      another package has turns the plugin off.
- [ ] **Promised or provisional.** The adapter, the latent, the sampling defaults, the text slots, the VAE and the text recipes of a family stay as they are in 0.1.x.
      The LoRA fields, references, `preview`, `patch_points`, `tiny`, `activation` and `token_extras` of `FamilySpec`, and sampler hooks, are provisional: use them when the
      model needs them, and try the plugin with each new Graft ([the table](plugins.md#what-a-plugin-may-import)). `python -m graft check` names the ones you use.
- [ ] Model-carrying ports are typed `Model<A>`, `Clip<A>`, `Vae<A>`, `Latent<A>`, `Conditioning<A>`, so a
      wrong-family link is refused while editing. Bind `A` from the file (`g.arch(from_model_file=...)`) in
      loaders and bound it (`g.arch(bound="myfam")`) in nodes that only serve that family.
- [ ] Latent previews: ship `preview_matrices.json` (`{"<arch>": {"factors": [[r, g, b] per channel], "bias"}}`; an optional
      `layers` convolution map, worker-protocol.md §2, when a per-pixel map cannot reach the decode's colours).

**The family in code.** The least a family needs is an adapter and a `FamilySpec`. With them the shared Sampler runs the network:

<!-- from python/plugins/graft-core-nodes/tests/test_guide_family.py -->
```python
class TinyNetAdapter:
    """One call of the network for the shared Sampler."""

    reads = ()  # no input of another node: the Sampler then names a node whose input does nothing here

    def __init__(self, module, device, descriptor):
        self.module, self.device = module, device
        self.dtype = torch.bfloat16 if descriptor.get("compute_dtype") == "bf16" else torch.float32

    def __call__(self, x_in, t, entries, extra=None):
        b = x_in.shape[0] // len(entries)  # x_in holds the latent once per entry: [entries * b, C, h, w]
        text = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(self.device, self.dtype)
        ones = torch.ones(1, text.shape[1])
        mask = torch.cat([expand_batch(e.extras.get("attention_mask", ones), b) for e in entries]).to(self.device, self.dtype)
        time = t.reshape(1).expand(x_in.shape[0]).to(self.device, self.dtype)  # flow: sigma, 1 = noise, 0 = picture
        return self.module(x_in.to(self.dtype), time, text, mask).float()  # velocity = noise - picture


register_family(FamilySpec(
    arch="acme_tinynet",
    title="TinyNet",
    latent=LatentLayout(kind="image", channels=4, spatial=8, pixel_multiple=8),
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "fixed", "mu": 1.0}, steps=20, cfg=4.0),
    adapter=TinyNetAdapter,
))
```

`FamilySpec`, `LatentLayout`, `SamplingDefaults` and `register_family` come from `graft_core.toolkit.family`, `expand_batch` from `graft_core.toolkit.sampling`.
Put this in `family.py` and import it from the module with your nodes (`from acme_tinynet import family`). What goes in and out of the adapter:

| Argument | Is |
|---|---|
| `module`, `device`, `descriptor` | what your loader built, where its inputs go, and the dict your loader node put into the handle |
| `x_in` | `[entries * B, C, h, w]`: the noisy latent, scaled as the kind of model wants it, once per entry |
| `t` | the model time, a tensor with one number. `kind="flow"`: sigma, from 1 (noise) to 0 (multiply by 1000 if your network was trained on that). `kind="discrete"`: the training timestep, 999 to 0 |
| `entries` | the prompts of this call, as `g.CondEntry`: `cross_attn` `[1, L, D]`, `pooled` `[1, P]` or None, `extras`. Prompts whose tokens have another shape come in another call, so one `torch.cat` is enough |
| `extra` | keyword arguments that extensions add to the call (a ControlNet's residuals), or None. A network without such arguments ignores it; name the ones yours takes in `reads`, with the extras it uses that other nodes put on the prompts |
| the answer | `[entries * B, C, h, w]` in float32: noise minus picture for `prediction="flow"`, the noise for `"eps"`, v for `"v"` |

The text comes from an encode node of yours, which returns a `g.ConditioningValue` of the family's arch. A mask of the tokens that count travels in the
entry's `extras["attention_mask"]` (`[1, L]`, 1 = counts), and only your adapter reads it:

<!-- from python/plugins/graft-core-nodes/tests/test_guide_family.py -->
```python
def conditioning(tokens: torch.Tensor, mask: torch.Tensor) -> g.ConditioningValue:
    """What the family's encode node returns: the text as [1, L, D], and which tokens count as [1, L]."""
    return g.ConditioningValue("acme_tinynet", entries=[g.CondEntry(cross_attn=tokens, pooled=None, extras={"attention_mask": mask})])
```

Check: `describe_node` shows the type parameters; linking an SDXL model into the new nodes is rejected.

## 4. Registry rule

- [ ] `graft models list --json`: if the file is listed with a supported kind and arch that fit, reuse them
      and mark this step N/A (say which built-in rule matched).
- [ ] Otherwise add `[[tool.graft.model_rules]]` to `pyproject.toml`: `kind` (the `ModelFile<kind>` it
      becomes), `arch`, optional `subtype` / `capabilities` / `prefixes`, and `tensors` with names and
      shapes that only this family has (`-1` = any size; a name ending in `*` is a prefix). GGUF shapes are
      in torch order. The more specific of two rules goes first.
- [ ] Run `graft plugin reload` (it rebuilds the manifest); the registry detects the files again with the
      new rules (`graft models list --kind <kind>` shows them).

- [ ] A model that ships as a repo (config.json, sharded safetensors, tokenizer, sub-models) is a
      `ModelDir<kind>`: add a folder rule (`folder = true`, `config = { model_type = ... }`, `files = [...]`,
      `tensors` across the shards; a sub-model folder's tensors carry its path, `unet/...`).

Check: `graft models list --kind <kind>` shows the files (`--folders`: the folders) with `arch` set, and
`graft models list --kind <kind> --json` names the rule "plugin <name>: ..." in `detected.rule`.

## 5. Loader

- [ ] A loader node with a `ModelFile<kind>` input (`widget=g.w.model(kind)`), `g.residency_input()` and a
      `Model<A>` output. Inspect the header only (safetensors `safe_open`, GGUF reader); refuse wrong files
      with `g.ModelLoadError` and valid-but-unsupported ones with `g.Unsupported`.
- [ ] A descriptor (plain JSON): `loader`, `key` (from `ref.sha256` plus anything that changes the weights,
      such as dtype), `arch`, `name`, `bytes`, `path`, and what the loader needs; then
      `g.with_residency(descriptor, residency)`.
- [ ] `@g.model_loader("<package>.<what>")` registers `descriptor -> module`: memory-mapped reads, build on
      the meta device and assign weights when the module is large, CPU only (the manager places it).
- [ ] The loader function builds the module without memory and fills it from the file; on the toolkit that is
      `weights.empty_module` (parameters on the meta device) and `weights.assign_weights`, with `weights.open_state_dict` reading
      the file (safetensors, GGUF):

      ```python
      @g.model_loader("acme_tinynet.net")
      def build(descriptor: dict) -> TinyNet:
          dim, depth = dims(Path(descriptor["path"]))                   # from the header: see below
          module = weights.empty_module(lambda: TinyNet(dim, depth))     # no memory yet
          weights.assign_weights(module, weights.open_state_dict(descriptor["path"], dtype=torch.float32), device="cpu")
          return module.eval()
      ```

      A missing or unexpected key is a `weights.LoadError` that names them.
- [ ] The node registers the entry lazily: `ctx.models.get(key, load=lambda: build(descriptor),
      bytes_hint=..., label=..., arch=..., residency=residency)` and returns `g.ModelHandle(descriptor, key, arch)`.

- [ ] For a folder model the input is `ModelDir<kind>`: the node gets `g.ModelDirRef` (`ref.path` is the
      folder; `ref.config()`, `ref.file("tokenizer.json")`, `ref.shards()`), keyed by `ref.sha256` (the
      content hash over the folder's files). Load from the folder only: workers run with `HF_HUB_OFFLINE=1`,
      so `from_pretrained(ref.path)` works and a hub id never does.
- [ ] Declare the weights the port needs in `[[tool.graft.models]]` (id, title, kind, arch, `folder`,
      `required`, licence, `gated`, a `huggingface = {repo, revision = <commit>, patterns}` source or per-file
      `url`s, and every file with size and sha256: `python -m graft resolve-models <plugin>` lists them).
      Never a gated model in examples or tests.

Example (a sentence encoder folder):

```toml
[[tool.graft.models]]
id = "all-minilm-l6-v2"
title = "all-MiniLM-L6-v2 sentence encoder"
kind = "acme_text.encoder"
folder = true
required = true
license = { name = "apache-2.0" }
huggingface = { repo = "sentence-transformers/all-MiniLM-L6-v2", revision = "<commit>", patterns = ["*.json", "model.safetensors", "vocab.txt"] }
files = [{ path = "config.json", size = 612, sha256 = "953f9c0d..." }, { path = "model.safetensors", size = 90868376, sha256 = "53aa5117..." }]
```

Check: the loader node runs in a graph and its log names the file, the format and the storage dtype; for a
declared model, `graft models download <plugin> <id>` installs it, `graft models list --folders` shows it with the
declared kind and arch, and a workflow that names it runs on a machine that downloaded it the same way.

## 6. Model manager integration and offload

- [ ] Compute nodes take the handle: `entry = ctx.models.materialize(handle)` then `with
      ctx.models.use(entry, workspace=<activation bytes>):` around the forward pass; `g.module_device(module)` inside the
      block says where the inputs go (not a parameter's device: a streamed model's blocks wait on the CPU). Never move modules
      yourself, change their dtype or keep them past the block.
- [ ] With little memory a block (an entry of a `ModuleList` or `Sequential`) is on the card during its own call only. Call the block, not a
      part of it: no `block.attn.kv(x)` or `block.proj.weight` from outside. What the network needs of a block, the block's `forward` makes.
- [ ] Several models in one call: `use(a, b)`. Large activations: pass `workspace`, and when
      `ctx.models.fits(workspace, entry)` is false switch to a tiled path.
- [ ] Declare `models=[...]` (the ports that carry models), `device`, `chain=True` for GPU chains, `cache`.

Check: run with `[workers] memory_mode` `gpu`, `model_offload` and `sequential_offload` (or `auto` with an
emulated `vram_budget_mb`): same images, and `graft run --logs` shows the memory picture each time.

## 7. Quantised variants (fp8, GGUF)

- [ ] When fp8 or GGUF files of the model exist: keep the storage format (cast or dequantise per call, never
      expand the whole model). On the core environment reuse `graft_core.toolkit.weights.load_quantized` (fp8 and GGUF linear
      layers) and `open_state_dict`, which reads GGUF too; GGUF dimensions are reversed against torch.
- [ ] The registry shows the dtype (`fp8_e4m3fn`, `Q8_0`, `Q4_K_S`); the loader logs what it kept.
- [ ] N/A when no quantised file exists or the model is small enough that it would not help (say which).

Check: the same seed through each variant gives the same composition; print the mean difference against the
full-precision file and look at the images side by side.

## 8. LoRA hooks

- [ ] When LoRAs for the family exist: a LoRA node derives a new descriptor (`patches` / `loras` list with
      file, hash and strength) and keeps the base `key`, so the base weights stay shared and cached. The
      compute node applies the patch set for its own call (side path, or merge with CPU backups) and restores
      the base afterwards. For a family the core LoRA engine serves, `graft_core.toolkit.lora.use_model` does this.
- [ ] A registry rule gives the LoRA files `kind = "lora"` and the arch (step 4).
- [ ] Families the core LoRA engine maps (SDXL, FLUX) use `graft.core` LoadLoRA as is.
- [ ] N/A when no LoRA format exists for the model.

Check: the same seed with and without the LoRA, side by side; strength 0 equals no LoRA.

## 9. Split into reusable nodes

- [ ] One node per stage with typed ports (loader, encoders, sampler, decoder, post-process), named the way the
      built-in nodes are, so graphs can mix them with core nodes (Image in and out at the edges).
- [ ] Loaders return handles; expensive pure stages use `cache="disk"`; side effects only in output nodes.
- [ ] A sampler node of your own names what it does not read: `unread_settings(ctx, model, positive, negative)` from
      `graft_core.toolkit.sampling` ([Settings on a model or a prompt](plugins.md#settings-on-a-model-or-a-prompt)). With Graft's
      Sampler there is nothing to do.
- [ ] Categories from [Graft's tree](contracts/plugin-manifest.md#31-category-tree) (`category="sampling"`), `label=` on acronym ports, `description` on every
      non-obvious input, `advanced=True` for rarely changed ones.
- [ ] **Names.** The names a plugin picks are in saved workflows for good (changing one later needs `was=`, see
      [Changing a node](plugins.md#changing-a-node-without-breaking-workflows)), so pick the ones Graft's own nodes use:

| One thing | Name it | Not |
|---|---|---|
| how the weights are stored (fp8 is offered) | `weight_dtype` | `storage`, `dtype` |
| the type the model is loaded and computed in (bf16, fp16, fp32, auto) | `dtype` | `precision` |
| a loader's one model file, or its one model folder | `file`, `folder` | `ckpt`, `model_path` |
| a count of frames; the frame rate | `frames`, `fps` | `length`, `frame_rate` |
| numbered pictures | `image_1`, `image_2`, ... | `image1`, `picture_1` |
| a reference picture | `reference_image` | `ref_image` |
| classifier-free guidance; the embedded guidance of a distilled model | `cfg`; `guidance` | `guidance` for the first |
| a random seed | an input of type `Seed` named `seed` | an `Int` named `noise_seed` |
| a share of the schedule, 0 to 1 | `start_percent`, `end_percent` | `start`, `end` (those are seconds elsewhere) |
| spelling | American (`color`, `normalize`) | `colour`, `normalise` |
| choices | snake_case (`left_right`) | spaces, hyphens |

  A model loader has a node of its own that returns a handle (so several nodes share one load and `residency` is
  set once); a node that takes a model file and uses it only once may skip the loader and have a `residency` input itself.

Check: `search_nodes` finds each node by what it does; every input has a sensible default.

## 10. Previews and cancel

- [ ] Sampling loops: `step = ctx.step_callback(total, arch=handle.arch)` and `step(i, x0)` after every step
      (progress, throttled preview, cancel check). Other loops: `ctx.progress(i, total, activity)` and
      `ctx.check_cancelled()` per item, tile or weight shard. Never catch `graft.Cancelled`.
- [ ] N/A for previews when no intermediate image exists (say so); cancel checks still apply to any loop.

Check: run a graph with the node in the app and watch the live preview update; cancel it (Run > Cancel All Runs,
Ctrl+.) and the node stops within one step. Headless, Ctrl+C during `graft run` cancels the job and exits with
code 3.

## 11. Manifest and checks

```sh
<env python> -m graft build-manifest .      # writes graft-plugin.json (commit it)
<env python> -m graft check .               # imports, stale manifest, ports, entries, undeclared archs
```

- [ ] In a Graft checkout, `cargo xtask check-manifest <plugin>/graft-plugin.json` parses it with the engine's
      types.
- [ ] Tests: one per node as in [Testing a plugin](plugins.md#testing-a-plugin-without-grafts-window), and the import test
      (`examples/plugins/*/tests/test_imports.py`) that fails on `graft_worker` or on `graft_core` outside `toolkit`. `<env python>` is the environment's interpreter: the `python` of its entry in
      `graft env status --json` ([how to take it out](plugins.md#the-manifest)).

Check: both commands print ok (what `check` refuses: [plugins.md](plugins.md#what-graft-check-refuses-and-why)); `graft plugin reload` reports no manifest errors.

- [ ] Family checks, for a family that lives in Graft's own repository (a plugin outside it has no `graft_core_dev`):
      `python -m graft_core_dev.check_family <family>` with the family's harness file
      (`dev/graft_core_dev/families/<family>.py`, the toy one is the reference): tiny writers, chains (finite, shapes,
      same seed -> same output, LoRA 0 = none), one worker-process run, the scan of the tiny files and of sparse files
      from captured headers (`$GRAFT_SCRATCH_DIR/headers/<family>/*.header.json`), dry loads, the cross-family
      `checks/*.py`, and `graft validate` on the examples (`GRAFT_BIN`). A change to the shared nodes that must keep
      SDXL and FLUX.1 outputs identical: `python -m graft_core_dev.tiny.legacy --save` before, `--compare` after.

## 12. Install from git

The steps to publish (version, tag, push) are in [Publishing a plugin](plugins.md#publishing-a-plugin-step-by-step).

```sh
git add -A && git commit -m "feat: <model> nodes"
graft plugin add --yes <git URL or repository path>   # into the plugin store, at the exact commit
graft plugin list                                  # version, source, environment ready, node count, 0 errors
```

- [ ] Prefer safetensors. Read pickled weights with `torch.load(path, weights_only=True)` and never with the full
      unpickler: a file that holds more than weights is refused with a message that says so.

Check: the plugin is listed from its git source with its environment ready and no errors.

## 13. Verify end to end over MCP

Start `graft mcp` (attached to the app, or headless) and drive it as an agent would:

- [ ] `search_nodes` finds the new nodes; `describe_node` shows ports, defaults and types.
- [ ] `open_graph {new_title}`, then `edit_graph` with `add_node`, `connect` and `set_input` ops to build a
      real graph that mixes the new nodes with core nodes; `validate_graph` has no errors.
- [ ] `run`, then `job_status {wait: true}` until it finishes; per-node states and timings are listed.
- [ ] `get_outputs {thumbnails: true}`: open every image and check it shows what the model should produce.
- [ ] `save_graph` into the plugin as an example graph.

Check: a transcript of the session and the output images, looked at, in the port notes.

## 14. Done

- [ ] Every step above ticked or N/A with the reason.
- [ ] README: what the nodes do, which files they need (placeholders, never local names), licence notes.
- [ ] Example graph(s) in the plugin; `graft plugin reload` after the last edit shows no errors.

## Checklist block

```md
- [ ] 0 scope: files, licence, stages, reused pieces, node split
- [ ] 1 scaffold: plugin new, git, Greeting runs
- [ ] 2 environment: dependencies, group, uv.lock, env sync ready offline
- [ ] 3 arch and types: arch id, typed ports, preview matrix
- [ ] 4 registry rule: models list shows kind + arch (or N/A: built-in rule ...); folder rule for a ModelDir
- [ ] 5 loader: header check, descriptor, model_loader, lazy get, residency; declared models download and run
- [ ] 6 model manager: materialize + use(workspace), memory modes checked
- [ ] 7 quantised variants: fp8 / GGUF kept in storage (or N/A: ...)
- [ ] 8 LoRA hooks: descriptor patches, base key shared (or N/A: ...)
- [ ] 9 reusable nodes: one node per stage, categories, labels
- [ ] 10 previews and cancel: step_callback / progress, cancel within a step
- [ ] 11 manifest and tests: build-manifest, check, check-manifest, a test per node, the import test
- [ ] 12 install: plugin add from git, list shows ready, 0 errors
- [ ] 13 MCP: search_nodes, edit_graph, validate, run, job_status, get_outputs, images looked at
- [ ] 14 done: README, example graph, reload clean
```
