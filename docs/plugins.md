# Writing Graft plugins

A Graft plugin is a folder with a Python package and a generated manifest. The manifest lists the plugin's nodes
(ports, types, defaults, widgets), so the app, the CLI and MCP can list, search, type-check and draw them without
starting Python. The node bodies run in a worker process Graft starts in the plugin's environment. Plugins never
ship UI code: they choose from the app's widget kinds and viewers. The built-in node packs
(`python/plugins/graft-core-nodes`, `graft-flux2`, `graft-utils`, `graft-detect`, `graft-control`, `graft-media`, `graft-ltx`, `graft-hunyuan-video`, `graft-music`, `graft-stems`, `graft-mmaudio`, `graft-tts`, `graft-3d`, `graft-sand3d`, `graft-restore`) are ordinary plugins written
with the same SDK and are the best reference.

**The plugin SDK is stable in 0.1.x.** A plugin that uses only the promised names of `graft` and `graft_core.toolkit` (see
[What a plugin may import](#what-a-plugin-may-import)) loads and runs in every 0.1.x release, and the workflows its users
save keep opening when the plugin changes, if you follow [Changing a node](#changing-a-node-without-breaking-workflows).
The whole promise is in [contracts/README.md](contracts/README.md#compatibility-in-01x).

This guide covers the layout, what a plugin may import, the SDK (decorators, types, widgets, errors), changing nodes,
environments, the manifest, `python -m graft check`, testing and publishing, then four worked examples you can run from
`examples/plugins/`. To bring a whole model to Graft, follow the checklist in [porting-a-model.md](porting-a-model.md).
The exact contracts are in [contracts/python-sdk.md](contracts/python-sdk.md) and
[contracts/plugin-manifest.md](contracts/plugin-manifest.md).

## Quick start

```sh
graft plugin new acme.hello
graft plugin add --link --yes acme.hello
graft run acme.hello/example.graft
graft plugin reload
```

Give `plugin new` the option `--toolkit` when the nodes work on pictures, sound or models: the plugin then runs beside Graft's own packs and
shares their PyTorch ([Environments](#environments)). Without it the plugin gets a small environment of its own, with nothing in it but what you list.

`plugin new` (with `--no-build` it only writes the files and builds nothing, so nothing is downloaded; build the manifest
with `<env python> -m graft build-manifest <folder>` later) writes `pyproject.toml`, `src/acme_hello/nodes.py` (one example node), its tests, an example graph, a README and
the manifest, and builds the plugin's environment, its manifest and its `uv.lock`. `plugin add --link` installs the folder where it is, for
development (without `--link` it copies the folder; for git repositories see [Sharing](#sharing-a-plugin-git-go-style));
`--yes` answers the confirmation prompt. Edit `src/acme_hello/nodes.py`, then `plugin reload` rebuilds the
manifest when the code or `pyproject.toml` (the `[tool.graft]` table, model rules, declared models) changed and
restarts the plugin's worker.

Reload also exists as an app action (Window > Reload Plugins) and as the MCP tool `reload_plugins`; open graphs see
the new node specs at once, with no restart: the app reads the engine's new registry, so a node you added shows in Add
Node and a node whose manifest broke shows its problem. `graft plugin list` shows every plugin with its version,
source, environment, node count and problems.

In the app, Window > Plugins is the same list: one card per plugin with its version, where it comes from (git URL and
commit, copied folder, linked folder or built-in), its Python environment and state, its node count and every problem
the manifest reader found (a folder whose manifest cannot be read is listed with the error). The field above the list
installs from a git URL or a folder (`Link folder` uses the folder where it is, for development; `Choose folder…`
opens the file dialog). A plugin you installed has Update (pull or copy again) and Remove (asks once more); plugins
that ship with the app or come from a plugin folder are managed outside the window. The plugin's Python environment is
still built through the usual approval at its first run (or `graft env sync`).

## Layout

```
acme.hello/
  pyproject.toml          package metadata, dependencies, [tool.graft] plugin metadata
  uv.lock                 the plugin's locked dependencies (commit it)
  graft-plugin.json       the manifest, generated from the declarations (commit it)
  src/acme_hello/...      node code, loaded by path (the plugin is not pip-installed)
  preview_matrices.json   optional: latent -> RGB maps for live previews of new architectures
  subgraphs/*.graft  optional: node types implemented by a graph
  docs/nodes/<id>.md optional: the help page of node <id> (see Node help pages)
  tests/             a test per node, `python -m graft check` as a test, and one for what the code may import (see Testing a plugin without Graft's window)
  example.graft      example graphs (graft run them)
```

`[tool.graft]` in `pyproject.toml`:

| Key | Meaning |
|---|---|
| `name` | plugin name, dotted lower case with the publisher first (`acme.hello`); prefixes every node type id (`acme.hello@1.0/Greeting`) |
| `title` | display name |
| `sdk` | leave it out: the manifest then asks for the SDK it was built with or a later 0.1.x, so a Graft that is too old for something you use turns the plugin off and says why. Give a range (`">=0.1.0, <0.2"`) when you know that it runs on an older one |
| `modules` | modules imported to collect the node declarations |
| `requires` | other plugins it needs, `{ "graft.core" = "^0.1" }`; without them it is disabled, never half-working. For a pack of Graft, `^0.1` becomes the version you build beside (`^0.1.3`), as with `sdk`; write the patch version yourself (`^0.1.0`) to say that an older one will do |
| `environment` | `{ group, python, torch_indexes }`: see [Environments](#environments) |
| `archs` | new architectures: `[{ id, parent?, title, latent? = { channels, downscale } }]` |
| `opaque_types` | plugin value kinds that cross processes: `[{ kind, title, description }]` |
| `subgraph_nodes` | `[{ id, version, file }]`: node types whose body is a bundled graph |
| `unprefixed` | names without your prefix that the plugin had before 0.1.0 and keeps: see below |
| `models` | models Graft offers to download: see [Model folders and declared downloads](#model-folders-and-declared-downloads) |
| `cards` | those models as people look for them in the model library: see [Cards for the model library](#cards-for-the-model-library) |
| `license` | the licence as people read it, for the code and for weights the plugin brings |
| `category_labels` | display labels where title-casing is wrong: `{ "io" = "I/O" }` |
| `model_rules` | how the model registry recognises the plugin's weight files: see [Registry rules](#registry-rules) |

Every name your plugin registers starts with its name or its package name (`acme_hello`, `acme_hello.weights`), so that two plugins never mean different things by one name:
architectures, latent previews, model kinds, model loaders, opaque kinds, caches, model families, VAEs, text recipes, sampler hooks and the extras keys of sampler
extensions. What belongs to a known architecture may start with that (`sdxl.acme_hello`). Names without an owner in front are Graft's. `python -m graft check` refuses another name, unless
`unprefixed` lists it: a name that saved workflows hold must not change. In the app, the first plugin that registers a name in its code keeps it (Graft's packs come
before all others), and a second one is turned off with a reason that names both. Name your own keys in a model's descriptor, and capabilities and
sub-types in your model rules, the same way; no check sees those.

## What a plugin may import

Your code imports two things from Graft, and nothing else:

- `graft`: the SDK. Declarations (`node`, `In`, `Out`, `w`), values (`ImageValue`, `LatentValue`, ...), the context, errors, the
  model loader and residency helpers. It has no dependencies. Its modules (`graft.memory`, `graft.loaders`) are private: write
  `g.hold_cache`, not `g.memory.hold_cache`.
- `graft_core.toolkit`: the part of the core pack that plugins may build on. It needs torch and lives in the core pack, so
  a plugin that imports it asks for the core pack and the shared environment (below).

`graft_worker`, every other module of `graft_core` and the modules of the other packs are Graft's own. They can change in any
release, 0.1.x included, so a plugin must not import them. (The packs that ship with Graft have a module of their own for the few things they need
beyond the toolkit, `graft_core.packs`; it is theirs alone.)

**Promised and provisional.** `graft` and each module of the toolkit have two lists of names. Those in `__all__` are promised: they stay as they are in all of
0.1.x. Those in `PROVISIONAL` work as well and are there to be used, but they follow the models that come out, so a later 0.1.x may change them or
take them away, and the changelog then says so. If your plugin uses one, try it with each new Graft; `python -m graft check` names those it uses. A name in neither list is private.

Provisional in `graft` itself: `hold_cache`, `lookup_loader`, `model_folders`, `comfy`, `refs`, `ctx.audio_chunk`, `ctx.stream`, `Out(when=...)`, `In(plugin_choices=...)` and, of `node`, `references=`, `text_through=` and `names_in=`. The values of Graft's own opaque types (`Opaque<graft.core.crop>`) are provisional too: pass
them on, and do not count on what is in them.

One module of the toolkit per subject. Importing one does not import the others.

| Module | For | Provisional in it |
|---|---|---|
| `weights` | model files: what they hold (`read_header`), reading them (`read_state_dict`, `open_state_dict`), filling a module built without memory (`empty_module`, `assign_weights`), fp8 and GGUF layers (`load_quantized`), writing safetensors | `detect_prediction` and `Prediction`, `quantize_fp8_scaled`, `read_quant_state` |
| `descriptors` | the descriptor a loader node returns in its handle (`handle`, `file_identity`, `component`, `derive`) | |
| `attention` | one attention call that picks the fastest kernel the machine has (`attention(q, k, v)`, each `[batch, heads, tokens, dim]`) | |
| `images` | images and masks as tensors, pictures and file bytes (`rgb_of`, `mask_of`, `to_pil`, `load_frames`, `resize_image`, `composite`) | |
| `saving` | where an output node saves its files and what it writes into them (`next_path`, `safe_prefix`, `png_info`) | |
| `audio` | levels, lengths, channels, rates and spectra of audio tensors (`resample`, `mix`, `trim`, `normalize`, `mel_spectrogram`) | |
| `family` | registering a model family and its VAE, so the shared latent, sampling and LoRA nodes serve it (`register_family`, `FamilySpec`, `NetworkAdapter`, `register_vae`) | the fields `lora`, `lora_component`, `references`, `reference_nodes`, `token_extras`, `preview`, `patch_points`, `tiny` and `activation` of `FamilySpec` |
| `text` | text encoders, image encoders and language models (`load_text_encoder`, `register_recipe`, `encode_with`, `generate_text`) | `detect_image_encoder`, `encoder_refused`, `schedulable` |
| `lora` | running a model with its LoRAs (`use_model`) | which module each name of a LoRA file means: `classify`, `direct_index`, `cached_index`, `weight_shapes`, `group_keys`, `dora_weight`, `side_inputs`, `register_lora_inputs`, `Adapter`, `ComponentIndex`, `Source`, `Target` |
| `sampling` | what a network adapter is written with (`run_blocks`, `PatchContext`, `expand_batch`, `compute_dtype`), and naming settings your sampler does not read (`unread_settings`, [below](#settings-on-a-model-or-a-prompt)) | a sampler of your own in the Sampler's list: `register_sampler` ([below](#a-sampler-of-your-own)); acting inside a run: `register_hook`, `with_hook`, `with_inputs`, `register_extension`, `Extension`, `SampleInfo`, `GuideStep`, `ModelSampling`, `PartState`, `Region`, `main_of`, `point`, `size_ids`; the Sampler's update rules and CFG formula for a node that samples by itself: `SAMPLERS`, `FLOW`, `cfg_mix` |
| `video` | a latent made from another (`with_samples`), tiles (`tiles`, `spans`), the ffmpeg program (`find_ffmpeg`) | reading a video of any length piece by piece (`open_video`, `VideoReader`, [example](#worked-example-4-a-video-of-any-length)), frame guides (`FrameGuides`, `map_guides`, `register_guide_mapper`, `GuideMap`, `MappedGuide`, `FRAME_GUIDES`) and blending tiles and chunks (`Canvas`, `tile_weight`, `temporal_run`) |
| `references` | reference images and videos a conditioning carries | all of it: `sequence`, `latents`, `box` |
| `svg` | SVG text as a model writes it | all of it: `extract_svg` (the first `<svg>…</svg>` of a text), `check_svg` (well-formed, no entity declarations, within limits), `svg_document` (the drawing as a file of its own, namespaces declared) |
| `onnx` | ONNX graphs as models of the model manager | all of it: `OnnxModel`, `nbytes`, `provider_for` |

To use it, require the core pack in the plugin's `[tool.graft]`. The plugin then always runs in the core pack's environment
([Environments](#environments)):

```toml
requires = { "graft.core" = "^0.1" }
environment = { group = "torch", python = "3.13", torch_indexes = ["cu130", "cu126", "cu128", "cpu"] }
```

A plugin that does not require `graft.core` cannot count on `graft_core` being there. It imports only `graft`.

**Functions you hand to Graft** (a loader, a family's `adapter`, a VAE's `encode`) are called with the arguments of Graft 0.1.0. One that a later
0.1.x adds goes by keyword, and only to a function that names it or takes `**kwargs`, so yours runs on as you wrote it.

Every name has a docstring and types. In the plugin's environment, `python -m pydoc graft_core.toolkit.weights`
shows the promised names of a module; in a Graft checkout `python tools/public_api.py` prints every name of `graft` and the toolkit with
its signature and marks the provisional ones.

0.1.x only adds promised names and optional arguments. A promised name that gets a better one keeps working in all of
0.1.x, and the SDK logs once per plugin which name to use instead (`graft.deprecated(old, new)`); it can go in 0.2.0. Graft
does not promise the same pixels or samples between releases, torch versions or GPUs.

## Node help pages

A plugin can ship one Markdown page per node as `docs/nodes/<id>.md` (`<id>` is the node's id, for a subgraph node its
`subgraph_nodes` id). The app shows it in a dialog: select the node and press F1, choose Help > Node Help, or use Node
Help in the node's context menu (the row appears only when a page exists). The page can use headings (`#` to `###`),
bullets, quotes, code fences and `**bold**`, `*italic*` and `code` marks; keep it short (at most 256 KiB). The folder
is part of the plugin's source tree, so editing a page changes its implementation hash.
Pages of `hello-image` and your own plugins show the same way.

## Publishing a subgraph

Convert nodes to a subgraph, then right-click the subgraph node > Publish to My Nodes (or Workflow > Publish Subgraph to My
Nodes while a subgraph tab is open). The subgraph becomes a node of your own pack `user.pack` in the data folder's
`plugins/user.pack`: its inputs and outputs become the node's ports, and a starter help page is written to
`docs/nodes/<Id>.md`. Window > Reload Plugins adds it to Add Node under "My nodes". Publishing a subgraph with the
same title again replaces the node: it then has the sockets the subgraph has now, and the message names those that are gone,
because other workflows that use the node lose what they have there (a renamed socket counts as a new one). The help page
follows unless you edited it. The pack is a plain plugin folder: copy it, or put it in git and install it from there.

## Declaring nodes

```python
import graft as g
from graft import In, Out

@g.node(
    id="Vignette", version="1.0", title="Vignette", category="examples/image",
    description="Darken (or tint) the corners of an image.",
    inputs=[
        In("image", "Image"),
        In("strength", "Float", default=0.6, min=0.0, max=1.0, step=0.05, widget=g.w.slider()),
        In("color", "String", default="#000000", widget=g.w.color()),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def vignette(ctx: g.Context, *, image: g.ImageValue, strength: float, color: str) -> dict:
    ...
    return {"image": g.ImageValue(result)}
```

The decorator only records a declaration; importing a plugin has no other effect. The function receives the
context and every input as a keyword argument and returns a dict keyed by output name.

`@g.node(...)` arguments:

| Argument | Meaning |
|---|---|
| `id`, `version` | node id and `major.minor` version: see [Changing a node](#changing-a-node-without-breaking-workflows) for when each part goes up |
| `title`, `category`, `description` | shown in the palette, the inspector and MCP. `category` is a path of [Graft's tree](contracts/plugin-manifest.md#31-category-tree) (`image/effects`); a path of your own (`acme/tools`) works too, as a group of its own |
| `inputs`, `outputs` | `In(...)` and `Out(...)` lists |
| `type_params` | `{"A": g.arch(...)}` or `{"T": g.tvar(...)}`: see [Types](#types) |
| `device` | `gpu`, `cpu` or `any` |
| `models` | the input ports that carry models (the scheduler groups nodes by the models they use) |
| `chain` | `True` for GPU chain members the scheduler keeps in one worker |
| `cache` | `memory` (default), `disk` (expensive results reused across sessions), `none`, `passthrough` |
| `output_node`, `effect` | output nodes are default run targets; side-effect nodes declare `{kind, requires_approval}` and read `ctx.effect` |
| `writes` | `"session"` for an output node that writes only temporary files (`ctx.temp_path`), or none: a preview. A test run that holds files (an agent can ask for one) still performs it; every other output node counts as one that saves and is left out |
| `view` | `g.views.compare(a, b, media="image")`: show two outputs against each other |
| `was` | the ids this node had before: a workflow that holds one opens with the current node |
| `deprecated`, `migrations`, `comfy` | deprecation note; declarative migrations between majors; ComfyUI import alias (`g.comfy(...)`, provisional) |
| `keywords`, `require_any` | extra search words; groups of optional inputs of which at least one must be set |
| `vram_hint_mb`, `category_labels` | rough VRAM need; per-node category labels |

`In(name, type, ...)`: `default`, `optional`, `label` (give acronyms their spelling: `label="VAE"`), `description`,
`min` / `max` / `step`, `choices` (a select widget by default), `multiline`, `extensions`, `widget`, `advanced`
(collapsed under Advanced), `lazy`, `link_only`, `const_only`, `variadic=(min, max)` (instances `name.0`, `name.1`,
... arrive as a list), `requires` (registry capabilities such as `["encoder"]`), `arch_defaults` (values for `"auto"`
per architecture), `regex` (what a String must match), `was` (names the input had before), `choices_were` (choices it had
before), `arch_choices` (the choices are model families, and those of installed plugins join them: `"latent"`, `"text_encoder"` or `"vae"`,
by what `g.arch_spec` says of a family), `plugin_choices` (`"samplers"`: the samplers of installed plugins join the choices; provisional). Everything after `default` is passed by keyword. Any input is a constant or a link; there is no widget-versus-input split.

`Out(name, type, *, label=None, description=None, caps_from=None, when=None, was=None)`: everything after `type` is passed by keyword.
`caps_from` carries the capabilities of a model-file input to a model output (a VAE that cannot encode refuses an encode node
at compile time).

### Outputs by a setting

An output that only makes sense with some choices of an input says so with `when` (provisional):

<!-- from examples/plugins/hello-image/src/example_image/tones.py -->
```python
        Out("shadows", "Image", when={"keep": ["both", "shadows"]}),
        Out("highlights", "Image", when={"keep": ["both", "highlights"]}),
```

- `when` names inputs that have `choices`, each with one value or a list. With several inputs, all of them must fit.
- With another choice the output is not on the node, is not offered, and cannot be connected. The function leaves it out of the dict it returns.
- A link that was there before the choice changed stays in the workflow. Graft says which setting it needs, offers to set it, and the link works again
  once it is set.
- When the input is linked, its value is known only in a run, so every output shows. A node that reads one the value does not give fails with a message
  that names the output.
- Adding `when` to an output of a released node breaks the workflows that use it with the other choices. Give it to new outputs, or name every choice
  the node had.

## Types

| Type | Python value |
|---|---|
| `Int`, `Float`, `String`, `Bool` | `int`, `float`, `str`, `bool` |
| `Seed` | `int`, resolved by the engine (fixed, random or increment) and recorded in the output manifest |
| `Image` | `g.ImageValue(tensor)`; read it as `value.tensor`: `[B, H, W, 3]` float32, RGB, sRGB-encoded, 0..1, any device. Transparency is a separate `Mask`, so a node that has it gives both. Another number of channels gets the node a warning, and other nodes may drop or refuse it. Clamp where you need the range: a VAE gives values a little outside it |
| `Mask` | `g.MaskValue(tensor)` (`value.tensor`), `[B, H, W]` float32 0..1 |
| `Latent<A>` | `g.LatentValue(samples, arch, noise_mask=None, batch_index=None)` (`value.samples`), `[B, C, h, w]` in model space |
| `Conditioning<A>` | `g.ConditioningValue(arch, entries=[g.CondEntry(cross_attn, pooled, extras)])` |
| `Model<A>`, `Clip<A>`, `Vae<A>` | `g.ModelHandle(descriptor, key, arch)`: a description the model manager can (re)build, never a live module |
| `ModelFile<kind>` | `g.ModelFileRef(path, sha256, name, kind, arch)`; call `ctx.resolve_model(ref)` for the path |
| `ModelDir<kind>` | `g.ModelDirRef(path, sha256, name, kind, arch)`: a model folder (a Hugging Face or diffusers-style repo); `ref.file("tokenizer.json")`, `ref.config()`, `ref.shards()` |
| `File<mime>` | `g.FileValue(path, mime, meta)` (`File<image/*>`, `File<video/*>`, ...) |
| `List<T>` | `list`; a list reaching an input that wants one item maps the node over it |
| `Opaque<pkg.kind>` (no quotes) | any class registered with `@g.opaque("pkg.kind")` and `to_bundle()` / `from_bundle()` (tensors plus JSON, never pickle) |

Architectures make wrong links impossible: `Model<A>` with `type_params={"A": g.arch()}` is generic (one Sampler
serves every family), `g.arch(bound="sdxl")` limits a node to a family and its children, and
`g.arch(from_model_file="ckpt")` takes `A` from the architecture the registry detected for a file input.
`g.tvar("Int", "Float")` is a whole-type parameter. A type variable is one capital letter, with digits when you need more (`A`, `T2`): every longer
name belongs to Graft, now or in a later 0.1.x, so `python -m graft check` refuses `Mesh` as a variable. `Opaque<graft.secret>` is Graft's own as well: there is no
way yet for a plugin to be given a secret, so do not take a key as an input (it would be saved in the workflow and its pictures). Architecture ids are dotted by family (`flux1.dev` is within
`flux1`); a plugin declares new ones in `archs`.

## Widgets

Plugins choose from a closed set (`g.w.*`); without one, the type decides (number for Int / Float, text for
String, toggle for Bool, seed for Seed, model picker for ModelFile, select when there are choices, and the
`File` widget by mime).

| Widget | For |
|---|---|
| `slider(log=False)`, `number()` | Int, Float (with `min` / `max` / `step`) |
| `text()`, `prompt()` | String; `text` is one line, or several when the input is `multiline` or its text has line breaks or tabs; `prompt` is multiline with weight-syntax highlighting |
| `select()`, `toggle()`, `seed()` | choices, Bool, Seed (value plus fixed / random / increment) |
| `color(alpha=False)`, `curve(channels)` | String |
| `folder()` | String, with a button for the folder dialog. On an output node's `folder` input: where it saves; Graft makes the folder and gives it to the node as `ctx.sink().output_dir`; empty is the outputs folder. On any other node: a folder the node reads; a relative one reaches the node as the full path inside the workflow's folder, like relative input files |
| `image()`, `mask_painter(image_port)` | `File<image/*>`, `File<image/png>` |
| `file(*extensions)`, `text_file(*extensions)`, `video()`, `audio()` | `File<...>` pick / drop with previews |
| `model(kind, arch=None)` | `ModelFile<kind>`: the registry's files of that kind (and arch), with badges |

## The context

Every node gets `ctx` (`g.Context`):

| Member | Use |
|---|---|
| `ctx.log` | a logger; lines reach the run log and `graft run --logs`. `ctx.log.warning` also marks the node in the window and is printed by `graft run`: use it, in plain words, for what the user should change |
| `ctx.progress(step, total, activity="sample", message=None)` | progress for any loop (throttled) |
| `ctx.preview(value, arch=None)` | a live preview of a latent, an image or a `[B, C, h, w]` tensor (throttled) |
| `ctx.stream(port, part)` | show a finished piece of an output on the node while it still runs ([below](#showing-results-while-a-node-runs); provisional) |
| `ctx.step_callback(total, arch=...)` | for samplers: `cb(step, x0)` after each step = progress + preview of `x0` + cancel check |
| `ctx.check_cancelled()`, `ctx.cancelled` | raises `g.Cancelled`; call per step, tile, item or weight shard |
| `ctx.noise(seed, shape)`, `ctx.generator(seed)` | CPU-generated noise, so a seed gives the same result on any GPU |
| `ctx.models` | the model manager (below) |
| `ctx.device`, `ctx.memory_mode`, `ctx.oom_retry` | the worker's device, memory mode, and whether this is the retry after running out of memory |
| `ctx.resolve_model(ref)` | model file paths. Read a pickle (`.pt`, `.pth`, `.ckpt`, `.bin`) weights-only: `torch.load(path, weights_only=True)` |
| `ctx.temp_path(suffix)`, `ctx.sink()`, `ctx.emit_file(path, mime)` | temp files; output nodes get the manifest and output folder through `sink()` |
| `ctx.cache_dir` | a folder of your plugin's own that stays between runs, for small files it can make again |
| `ctx.effect` | side-effect nodes: `approved` and the idempotency key |

### Showing results while a node runs

`ctx.stream(port, part)` (provisional) shows a piece of output `port` on the node's card at once. The whole value still goes into the dict the node
returns: that is what the next nodes get and what the cache keeps, so a run from the cache shows no pieces.

<!-- from examples/plugins/hello-video/src/example_video/nodes.py -->
```python
                ctx.stream("pictures", g.ImageValue(pictures[-1]))
                ctx.stream("times", times[-1])
                if give != "pictures":
                    sounds.append(clip.audio(at, at + round(clip.fps)))
                    ctx.stream("sound", sounds[-1])
```

| `part` | Shows |
|---|---|
| `str` | text that adds to what came before; give whole characters |
| `g.AudioValue` | sound that follows what came before, at the same rate, in a player that can play while more arrives; also in the save or preview node it goes to |
| `g.ImageValue` | finished pictures, one after another: the card shows the newest one (small) and how many there were |

Call it as often as you like: text and pictures are sent at most 30 times a second, and of pictures that come faster only the newest. For a picture that is not finished
(a step of a sampler) use `ctx.preview` or `ctx.step_callback`. `ctx.audio_chunk(port, tensor, rate)` is the older form for sound and works as before. The pieces stay
on the card until the next run. A node that runs out of memory starts over, and so does what it streams.

## Errors

Raise the SDK's exceptions; the app shows them on the node with the message first:

| Exception | When |
|---|---|
| `g.UserError` | the inputs are wrong (a bad colour string, an empty prompt): the user can fix it on the node |
| `g.Dependency` | an optional package or tool is missing |
| `g.ModelLoadError` | a model file is unreadable or does not match the loader |
| `g.Unsupported` | a valid request this implementation cannot serve (an architecture variant, a storage format) |
| `g.Cancelled` | raised by the context; never catch it |

The first four are all `g.GraftError`, so `except g.GraftError` catches them and not a cancel. A plugin may subclass one of them.

Out-of-memory errors are caught by the worker, which frees the accelerator. The node then runs again with less of its models on the card
(`ctx.oom_retry` is true), and once more with every block streamed if that was not enough either, so a node must be able to start over. Any other exception becomes a failed node with its traceback in the log.

## Changing a node without breaking workflows

A workflow stores the id of every node, the name of every input and output, and the choices picked. Users of your plugin have
saved workflows with them, so a name you change must still be understood. The SDK has one line for each case, and a rule for the
version.

| You change | You write | Version |
|---|---|---|
| add an optional input or output, add a choice, make a type wider | the new port, choice or type | minor (`1.0` to `1.1`) |
| rename a node | `@g.node(id="TrimAudio", was=["Trim"], version="1.1", ...)` | minor |
| rename an input or an output | `In("frames", "Int", default=81, was=["length"])`, `Out(..., was=[...])` | minor |
| rename a choice | `In("order", "String", choices=["left_right"], choices_were={"left_to_right": "left_right"})` | minor |
| anything else: remove an input, narrow a type, change what a port means, **change a default** | a new major (`2.0`) with `migrations` | major |

A default counts: a workflow that does not store the value means whatever the default was when it was saved, so changing it
changes what saved workflows do. A migration for it writes the old default into the old workflows.

What `was` does: wherever the old name appears, the current name is meant. Saved workflows (the node, its inputs and links,
recipe fields, reroutes, row heights, choices), edit commands, paste, `graft run --set` and MCP calls all accept it. Opening a
workflow with an old name upgrades it to the current names and says so (`migration.applied`). If a file stores both the old and
the new name of an input, the new one wins. `was` does not apply to a plugin's own name: renaming a plugin is a new plugin.

A new major declares what changed in terms the engine runs without Python:

```python
@g.node(id="Duotone", version="2.0", ..., migrations=[
    {"from": 1, "ops": [
        {"op": "rename_input", "from": "shadows", "to": "shadow_color"},
        {"op": "add_input", "name": "strength", "value": 1.0},  # the default was 1.0 in 1.x and is 0.8 now
        {"op": "map_value", "input": "mode", "map": {"luma": "luminance", "average": "mean"}},
    ]},
])
```

The ops are `rename_input`, `rename_output`, `remove_input`, `add_input`, `map_value` (constants only) and `retype` (the
workflow's node becomes another node, `{"op": "retype", "to": "acme.hello@2.0/Other"}`). `add_input` writes the value only where the
workflow stores none, which is how a migration keeps the old default. A migration runs when a workflow holding major 1 is
opened or run, and when `graft graph migrate <file> --output <new file>` writes the migrated file, and only if major 1 is no longer
installed.

Retiring a node: `@g.node(..., deprecated="Use Sharpen")`. It stays in saved workflows and still runs, with the warning
`node.deprecated`; search and the node catalogue no longer offer it. In 0.1.x it is kept; Graft's own deprecated names can go in 0.2.0.

`python -m graft check` refuses a former name that is still the name of something else in the node, and a former name claimed twice
([below](#what-graft-check-refuses-and-why)). It cannot know whether you also bumped the version: do that by hand.

## The model manager

Models live in the worker's model manager, not in node code. A loader node registers an entry and returns a
handle; compute nodes borrow the module for the duration of a call.

```python
@g.model_loader("acme_depth.net")            # descriptor -> module; used to rebuild after eviction or restart
def build(descriptor):
    return load_weights(descriptor["path"])  # memory-mapped reads, on the CPU

# loader node
descriptor = g.with_residency({"loader": "acme_depth.net", "key": f"acme_depth.net:{ref.sha256}",
                                "arch": "acme_depth", "name": ref.name, "bytes": nbytes, "path": str(path)}, residency)
ctx.models.get(descriptor["key"], load=lambda: build(descriptor), bytes_hint=nbytes, label=ref.name,
               arch="acme_depth", residency=residency)
return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch="acme_depth")}

# compute node
entry = ctx.models.materialize(handle)       # rebuilt through the loader if it is not resident
with ctx.models.use(entry, workspace=activation_bytes):   # pinned and placed for this call
    module = entry.module
    out = module(x.to(g.module_device(module)))
```

- `get` loads the module now (into RAM) unless the key is already resident, so a cached loader costs nothing.
  The key names the weights: derive new descriptors (a different clip layer, LoRA patches) with the same key and
  the module stays shared.
- `use(*entries, device=None, workspace=0)` pins the entries, makes room by moving idle models off the
  accelerator, places them per the memory mode (`gpu`, `model_offload`, `sequential_offload`, or `auto` which
  picks from the free memory) and unpins on exit. `ctx.models.fits(workspace, *entries)` says whether a call fits;
  switch to a tiled path when it does not.
- Every loader declares `g.residency_input()` (auto, keep loaded, unload after use) and passes it on.
- Host memory you keep between calls outside any model (parsed files and the like) is declared with
  `g.hold_cache(key, label, size, release)` (provisional; the key starts with your plugin's name): the worker lists it with its models while `size()` is not zero, so the
  memory card counts it, and calls `release()` on Unload All Models, Unload model for that key and Free VRAM.
- Never move modules yourself or keep a reference to one after the `use` block.

### Settings on a model or a prompt

Nodes such as Step cache, APG or a prompt's area put a setting on the model or the conditioning, and the Sampler applies it. Anybody can
wire such a node in front of yours, so a setting is never ignored in silence:

- **Your node samples by itself:** call `unread_settings(ctx, model, positive, negative)` (`graft_core.toolkit.sampling`) first. It names every setting
  on them in one warning. Give the ones you do read: `reads=["attention"]`.
- **Your node adds a setting** (hooks and extensions are provisional): return the model with `{**model.descriptor}` changed by `with_hook(descriptor, "my_plugin.my_setting", strength=0.5)`, and
  register what it does: `register_hook("my_plugin.my_setting", factory, title="My setting")`. `factory(info, params)` returns an object with the
  methods of `Extension` it needs, for example `guide(step)`. When a run had no use for it, the Sampler says so on the node with your title;
  add `idle()` to give a better reason. For a setting on a prompt, add an extra to its entries (`"my_plugin.my_extra"`) and use `register_extension` with that key.
- **Your node gives the network an input of its own** (provisional): put it on the prompts with `with_inputs(entry, "Title of my node", {"my_plugin.ref": tensor})`.
  With a model whose adapter does not read it, the Sampler says so on the node.
- **Your family runs on the Sampler:** name the inputs of other nodes your network reads in the adapter, `reads = ("my_plugin.ref",)` or `reads = ()`
  for none, and the Sampler names the nodes whose inputs it does not read. Without `reads` nothing is said about them. A joint audio-video latent gives your methods a `PartState` (one tensor per part) instead of a
  tensor; `step.each(fn)` runs a function part by part.

### A sampler of your own

A plugin adds an update rule to the sampler list of Graft's own nodes (Sampler and the tiled samplers) with `register_sampler` (provisional). It is a
function, called like those in `SAMPLERS`:

<!-- from examples/plugins/toy-diffusion/src/example_toy/sampler.py -->
```python
def midpoint(denoise, x, sigmas, *, noise=None, callback=None, space=None):
    ...
    for i in range(len(sigmas) - 1):
        here, there = sigmas[i], sigmas[i + 1]
        x0 = denoise(x, here)
        if callback:
            callback(i, x, x0)  # preview, progress and cancel
    ...
    return x


register_sampler("example.toy/midpoint", midpoint)
```

- The name is the plugin's name, a slash and a word of small letters, digits and `_`. It is the choice a workflow saves, so keep it. Register it while one
  of the plugin's `modules` is imported; `build-manifest` writes it to the manifest, and the app lists it without starting Python.
- `denoise(x, sigma)` gives the model's estimate of the finished latent, guidance and extensions included. `sigmas` goes from the noisy end to 0 as a rule; a part of
  a schedule can end higher. `space` says whether the model is a flow model (`FLOW`) or not, and `noise` draws the seed's noise for a rule that adds some
  (`noise.ancestral()`). Call `callback(i, x, x0)` once a step: it shows the progress and the preview, and cancels.
- For a latent of several parts (the picture and the sound of MiniMax H3 and LTX-2) `x` is a `PartState` and each entry of `sigmas` holds a number per part.
  Plain arithmetic works on both, so write `x + (x - x0) / sigma * step` with the tensors and do not turn a sigma into a float; `sigmas.tolist()` gives one number
  a step, 0 only where every part has arrived.
- The sampler runs in the core pack's environment, so the plugin requires `graft.core`.
- A result depends on your code: after a change of the plugin, the Sampler computes again. A workflow that names a sampler of a plugin that is not installed
  opens, and Graft says which plugin it needs.

### The Sampler settings that fit your family

When a model is wired into a new Sampler, the app writes the steps, CFG, sampler and scheduler that fit the model's architecture into the Sampler's
inputs that are unset (or still hold what fitted the model wired before); a value typed by hand is never touched, and the Sampler's menu has "Use the
Model's Settings" for the rest. A family says them in its architecture (provisional):

```python
from graft_core.toolkit.family import fitting, fitting_variant

g.arch_spec("my_family", "My family", latent={"channels": 16, "downscale": 8},
            sampling=fitting(_sampling("my_family"), [fitting_variant("turbo", turbo_defaults, words=["turbo"])]))
```

- `fitting(defaults, variants)` takes the four values of the family's `SamplingDefaults`; without the toolkit, `sampling={"steps": 28, "cfg": 5.0,
  "sampler": "euler", "scheduler": "simple"}` (also in `[tool.graft] archs`).
- A variant is chosen by the loader's `variant` input when it names one (a choice other than `auto`), else by the file name: the first variant one of whose
  `words` entries has all its words in the name (read in lower case, `-` as `_`, without the extension), or whose `pattern` (a regular expression) is found
  in it. Use the words your loader reads, so that the Sampler and the loader agree. A dotted child architecture (`my_family.fast`) may have a block of its own;
  without one it has its parent's.
- `sampler` may name a plugin's sampler; it is written only while that plugin is installed.

## Environments

Graft builds Python environments with uv from the plugins' `pyproject.toml` and `uv.lock`; system Python is
never used. Each environment has one worker. `graft env status` lists them with id, state, interpreter and the plugins in
each, and below them the plugins that are turned off, with the reason.

**A plugin that requires another one runs beside it, always.** With `requires = { "graft.core" = "^0.1" }`, or a plugin that
requires it in turn, yours joins the core pack's environment and takes its Python; its own `group` does not count. The package
versions there are not only yours to choose:

- **`uv.lock` is what you tested with.** Graft's versions win over it. After them come those of the other plugins, in the order
  of their names; your lock decides the packages nobody else locks.
- **`[project].dependencies` is what the plugin needs.** When a version that is there lies outside your range, the plugin is
  turned off, with the plugins that need it. The rest of Graft runs on. The plugin list says, for example:
  `it needs torch >=2.7,<2.9, and Graft has torch 2.9.1.`
- So declare ranges that are as wide as what you know to work: `"torch>=2.9"`, not `"torch==2.9.1"` and not `"torch"`. A later
  0.1.x ships newer packages, and an exact version then turns your plugin off. `python -m graft check` warns about both.
- When two plugins lock a package differently, the version that suits both ranges is taken. When a locked version does not go
  with the others for a reason of its own (it needs an older numpy), uv picks another one within your ranges.
- A package that Graft locks always comes from where Graft takes it: a fork of it (git, a URL, a folder) cannot run there.

**A plugin that requires no other plugin** shares an environment with those of the same `environment.group` and Python when all
their locked versions agree. If not, it gets an environment of its own; `graft env status` names the package that differs.

- `group = "torch"` without `requires` joins the built-in packs as long as the versions agree: no second copy of torch, and GPU
  tensors stay in one process (tensors cannot be shared across processes on Windows). graft-heic does this; it
  needs no graphics card. If the versions stop agreeing it still runs, in its own environment.
- A group of its own (the default of `graft plugin new`; with `--toolkit` the new plugin requires `graft.core` instead) keeps a small plugin's environment small. Choose it when the plugin's
  packages would clash with the core pack's, or when it should not pull in torch at all. graft-diarize needs another torch
  than Graft has and gets an environment of about 3 GB. Such a plugin imports only `graft`.

For both:

- With torch, mirror the core pack's PyTorch index (its `[tool.uv.sources]` entry for `torch`, and `torch_indexes`), and lock with
  the core pack's `uv.lock` as the starting point, so that you test with Graft's versions:
  `cp <graft>/python/plugins/graft-core-nodes/uv.lock uv.lock && uv lock`.
- An environment's id comes from the plugins in it, so adding or removing one, or changing `requires` or the group, makes another
  environment. Going back finds the one before, if its versions are still the same. A change in `pyproject.toml` counts as soon as it is saved:
  `graft plugin reload` builds the new environment and rebuilds the manifest in it.
- List what your nodes import, without `graft-sdk` and `graft-worker`: the environment brings them.
- Builds run offline unless the user approved downloads; `graft env sync <plugin>` builds one environment.
- Plugin code is loaded by path, so editing it never rebuilds the environment; changing dependencies or the
  lock does (`graft env status` shows `Outdated`).

## The manifest

- `<env python> -m graft build-manifest <plugin>` writes `graft-plugin.json` (same declarations, same bytes).
- `<env python> -m graft check <plugin>` reports a stale manifest, duplicate ids, bad entries, ports, opaque types and architecture ids no plugin declares.
- `cargo xtask check-manifest <plugin>/graft-plugin.json`, in a Graft checkout, parses it with the engine's types.

For the toy example below:

```sh
PY=$(graft env status --json | jq -r '.environments[] | select(any(.plugins[]; .name == "example.toy")) | .python')
"$PY" -m graft build-manifest examples/plugins/toy-diffusion
"$PY" -m graft check examples/plugins/toy-diffusion
```

`<env python>` is the interpreter of the plugin's environment, the `python` of the entry that `graft env status --json` has for it (`jq` takes it out above).
Without `--json` the command prints one line per environment for people to read; the form of that may change.

### What graft check refuses, and why

`<env python> -m graft check <plugin dir>` imports the plugin, builds its manifest in memory and compares it with the written
one. It takes a few seconds (it imports your plugin and so torch), needs no GPU and no model, and runs on every pack and sample plugin of Graft in CI. It exits 1
on a problem and prints one line each, a plugin that cannot be imported included (the file and line, and the reason); a warning does not change the exit code.

| It refuses | Why |
|---|---|
| a missing or stale `graft-plugin.json` | the app reads the manifest without starting Python, so a stale one shows ports the code no longer has; the worker leaves out a plugin whose nodes, ports or types no longer match it |
| a node or a port named twice | a workflow could not say which it means |
| an entry that does not resolve, or does not accept every input as a keyword | the node would fail when it runs |
| `models=`, `caps_from` or `require_any` naming something that is not an input; a bad `regex` | the same, found early |
| a type with a variable that `type_params` does not list, or an unbalanced type | the app turns that node off |
| a type Graft does not know, and a type variable that is more than a capital letter with digits | a later 0.1.x may have a type of that name, and your node would then mean that one; quotes in `Opaque<...>` would be part of the name |
| `Opaque<graft.secret>` | the node would get the name of the secret and not its value |
| a default that its own input refuses: of another type, below `min`, above `max`, none of the choices | a node that was just added could not run |
| a version that is not `1.0` (a node) or `1.0.0` (the plugin), a range that is none | the app cannot read it |
| a key in `[tool.graft]`, in `environment` or in an entry of its lists that Graft does not know, and an entry without its `id` or `title` | it would do nothing, and nobody would say so; the check names the key you may have meant |
| a card without one of its texts, with a summary of more than 72 characters, an unknown section, or a model the plugin does not declare | the model library could not show it |
| a former name (`was`, `choices_were`) that is still a current name, or claimed by two | an old workflow could not tell what it meant |
| a name you declare or register (an architecture, a latent preview, a model kind, loader, opaque kind, cache, family, VAE, text recipe, sampler hook or extension, guide mapper or LoRA reader) without your plugin's name or package name in front, or a plugin name starting with `graft.` | two plugins would mean different things by one name; list names saved workflows already hold in `unprefixed` |
| an opaque class that `opaque_types` does not list, or `handle = true` on a kind that has a class | the type could not cross between processes |
| an import of `graft_worker`, of `graft_core` outside `graft_core.toolkit`, of a module of the SDK (`graft.memory`, `g.memory.x`), or of a name that a toolkit module only imported for itself | they may change in any release |
| an architecture id that no plugin declares | the type check could not tell its models apart (a warning when the plugin `requires` others, because the check cannot see them all) |

Warnings: the provisional names of `graft` and the toolkit that your plugin uses, with their places (a later 0.1.x may change them), a GPU node with a model input that `models=` does not name (Graft then plans its memory without that model; leave it
out only when the node keeps the model on the CPU), an opaque type that is declared but has no class yet, and a category outside [Graft's tree](contracts/plugin-manifest.md#31-category-tree) or another label for a path in it (Add Node then shows your nodes
in a group of their own), a dependency with one exact version or without a range, and an import of `graft_core.toolkit` without
`requires = { "graft.core" = ... }` (both decide where the plugin can run, see [Environments](#environments)), and a node id that is not in PascalCase or a port that is not in
snake_case. The check is stricter than the app: what it refuses in a plugin that is installed and ran, the app goes on running. The check does not
run your nodes and cannot know whether a rename also raised the version.

`graft plugin reload` and `graft plugin add` rebuild the manifest for you when the Python code or
`pyproject.toml` changed (a `pyproject.toml` saved after the manifest was built). Graft writes the rebuilt
manifest into the plugin folder only for plugins you installed (`graft plugin add`, copied or linked); for the
built-in packs and configured plugin folders (a Graft checkout or install, `GRAFT_PLUGIN_DIRS`) it writes it to
`manifests/` in the data folder and uses that copy while the folder's own manifest is out of date, so it never
changes files in a checkout or an install. Nodes are written ordered
by id and hashed (`manifest_hash`); a worker leaves out a plugin whose nodes, inputs or outputs no longer match its
manifest, so commit the manifest with the code. Migrations between majors are declarative (`rename_input`, `map_value`,
`retype`, ...) and run in the engine without Python.

### Registry rules

The model registry reads only file headers (safetensors, GGUF) to tell what a file is: kind, architecture,
dtype. A plugin that loads a new architecture adds rules so its files get a kind and an arch, which is what
`ModelFile<kind>` pickers and `g.arch(from_model_file=...)` use:

```toml
[[tool.graft.model_rules]]
kind = "toy_denoiser"                 # ModelFile<toy_denoiser>
arch = "toydiff"                      # one of [tool.graft] archs
description = "toy denoiser: smooth.weight [3, 1, k, k] + mix.out.weight [3, hidden]"
tensors = [{ name = "smooth.weight", shape = [3, 1, -1, -1] }, { name = "mix.out.weight", shape = [3, -1] }]
# optional: subtype, capabilities = ["encoder"], prefixes = ["model."]; a tensor name ending in * is a prefix
```

Every tensor must be present (under one of the prefixes), with the shape when one is given (`-1` is any size;
GGUF shapes are in torch order). Put the more specific of two rules first: your first match
names the file. When Graft or another plugin knows the same file as something else, it is listed as both. A workflow keeps the
architecture it was saved with, and your loader gets what your rule says
([the order](contracts/types.md#6-model-detection-registry-header-only)). After
installing a plugin or changing its rules, the registry detects the files again by itself (the app at once, a
command when it starts); `graft models list --kind <kind>` then shows them, and `--json` adds the rule that matched.

A model that ships as a repo (`config.json`, sharded safetensors, tokenizer files, sub-model folders) is a
`ModelDir<kind>`, and a folder rule tells the registry which folders are yours. It sees the folder's
`config.json`, its files, and the tensors of every shard together (a sub-model folder's tensors carry its path,
`text_encoder/...`):

```toml
[[tool.graft.model_rules]]
kind = "acme_text.encoder"            # ModelDir<acme_text.encoder>
folder = true
config = { model_type = "bert", architectures = "BertModel" }     # config.json fields (arrays: contains)
files = ["tokenizer.json", "*.safetensors"]                         # must exist (* within one path part)
tensors = [{ name = "embeddings.word_embeddings.weight", shape = [-1, -1] }]
description = "BERT sentence encoder folder"
```

`graft models list --folders` lists model folders with their file count and content hash (SHA-256 over the
`sha256sum` listing of the folder).

## Model folders and declared downloads

A node takes a model folder with a `ModelDir<kind>` input; the picker on it lists model folders only, and the
node receives the folder path (host-translated, long-path safe on Windows). Graphs store the reference as a
registry name plus the content hash, never a path, so a workflow opens on another machine:

```python
@g.node(
    id="SentenceSimilarity", version="1.0", title="Sentence similarity", category="text",
    inputs=[In("encoder", "ModelDir<acme_text.encoder>"), In("a", "String"), In("b", "String")],
    outputs=[Out("similarity", "Float")],
    device="cpu",
)
def sentence_similarity(ctx, *, encoder: g.ModelDirRef, a, b):
    cfg = encoder.config()                                   # config.json, parsed
    tok = Tokenizer.from_file(str(encoder.file("tokenizer.json")))
    weights = {}
    for shard in encoder.shards():                           # model-00001-of-00002.safetensors, ...
        weights.update(safetensors.numpy.load_file(str(shard)))
    ...
```

The plugin can also declare the models it needs or recommends, so users get them with one click instead of a
download page. Graft asks first (size, source, licence and its page; gated sources say so), checks the free
space, downloads resumably with hash checks into its own model folder (`<data>/models/<kind>/<plugin>/<id>`), and
the picker shows the model right after:

```toml
[[tool.graft.models]]
id = "all-minilm-l6-v2"
title = "all-MiniLM-L6-v2 sentence encoder"
kind = "acme_text.encoder"              # a kind of your own starts with the plugin's or the package's name
folder = true                          # a ModelDir; false (default) for one file
required = true                        # needed by the nodes; false: recommended
license = { name = "apache-2.0", url = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" }
huggingface = { repo = "sentence-transformers/all-MiniLM-L6-v2", revision = "<commit sha>", patterns = ["*.json", "model.safetensors", "vocab.txt", "1_Pooling/config.json"] }
files = [
    { path = "config.json", size = 612, sha256 = "953f9c0d..." },
    { path = "model.safetensors", size = 90868376, sha256 = "53aa5117..." },
    # every file of the folder, with its size and sha256
]
```

Declare each size you support (fp8, GGUF Q4, ...) as a model of its own with the same `kind` and `arch`: Graft offers the
largest that fits the user's card, and the others beside it. Two more keys help it choose: `also = ["clip_vision"]` names
further kinds the same file serves as, and `needs = ["<model id>"]` the models of your plugin it does not run without.

`python -m graft resolve-models <plugin>` prints the `files` list (and the revision pinned to a commit) for every
declaration with a `huggingface` source, ready to paste. Plain URLs work too: leave out `huggingface` and give
each file a `url`. Set `gated = true` for sources that need accepted terms; Graft then uses the user's Hugging
Face token from the OS keychain (`graft models token set`), sends it to huggingface.co only, and never writes
it to a workflow or a log.

Users get declared models from the picker ("Available to download"), from a node whose model is missing
("Download" in its hover card), from the Models panel, or from the command line and MCP:

- `graft models declared`: what the installed plugins declare, with size, source, licence and whether it is installed.
- `graft models download <plugin> <model>`: asks, then downloads with progress; Ctrl+C keeps what arrived and the
  same command resumes where it stopped. Without `<model>` it downloads every missing model of the plugin.

A run of a workflow whose declared model is missing fails with the exact `graft models download` command;
MCP agents see `download: {plugin, model}` on the `model.missing` diagnostic and call `download_models`, or
`prepare_workflow` for everything the workflow is missing (the user still approves it in the app).

### Cards for the model library

A declared model is a file. A card is a model as people look for it: one name, who made it, one line that says what it is good
for, and its files as versions. Without cards your models are listed one by one under "Other", by their titles. With a card:

```toml
[[tool.graft.cards]]
id = "tiny-depth"
title = "Tiny Depth"
maker = "Example Lab"
section = "control"
summary = "Shows how far away each part of a picture is"
tags = ["depth map"]
versions = [
    { label = "large", models = ["tiny-depth-large"] },
    { label = "small", models = ["tiny-depth-small"] },
    { label = "in metres", models = ["tiny-depth-metric"], by_hand = true },
]
extras = ["tiny-depth-lora"]
```

| Key | What it holds |
|---|---|
| `id` | lower-case letters, digits, `.`, `_` and `-`, unique in the plugin |
| `title`, `maker` | the name of the model and who made it (not who converted the files) |
| `section` | `pictures`, `video`, `music`, `speech`, `language`, `upscale`, `control` or `3d` |
| `summary` | one line of at most 72 characters: what it is good for, in plain words |
| `tags` | more words people search for (optional) |
| `versions` | what can be downloaded, at least one: a `label` that says how they differ and `models`, ids of declared models. Two files that only work together (a high-noise and a low-noise expert) are one version, in the same order in every version. Graft recommends the largest that fits the user's graphics card. `by_hand = true`: never recommended, for an older release or one that does another job |
| `extras` | ids of declared models that add to it, such as LoRAs (optional) |
| `template` | the file name, without `.graft`, of a template of Graft that runs it: "Try it" opens it (optional; for Graft's own packs) |
| `pick` | `true` for the few that Graft shows first (optional; for Graft's own packs) |

A model is a version of one card only. `"graft.core/clip-l"` names a declared model of another plugin. Do not write down what else
the model needs: Graft reads the text encoder, the VAE and the like from the template, and what a model declares under `needs` comes
along by itself.

The licence line comes from the `license` of the declared models. For well-known licences Graft has a sentence
("Free to use, also commercially"). For another one write your own, and how far it goes:
`license = { name = "acme-1.0", url = "https://...", plain = "Commercial use only with a licence from Acme", terms = "limits" }`.
`terms` is `free`, `limits` (commercial use with conditions) or `non_commercial`. Without a sentence Graft says "Read the licence before commercial use".

In code, `g.declare_card(id=..., title=..., ...)` takes the same keys. A pack with several families keeps its calls in a module of
their own, named in `modules`; Graft's packs have them in `cards.py`. To add a model to one of Graft's packs: declare its files in
the pack's `downloads.py`, add a `g.declare_card` to its `cards.py` with the `template` that runs it, and run
`python -m graft build-manifest` on the pack. `cargo test -p graft-core cards` then checks that the template takes every version and
that everything it needs has a source.

Graft before 0.1.5 reads past the cards and lists the models. `g.declare_card` itself is new in the SDK of 0.1.5; the table in
`pyproject.toml` is only text, so a plugin that has to work with an older Graft writes its cards there and sets `sdk` by hand.

## Worked example 1: an image node

`examples/plugins/hello-image` is the `example.image` plugin with one node, `Vignette`
(`src/example_image/nodes.py`). It shows the basics: typed inputs with ranges and widgets, a `UserError` for a
bad colour, batch-aware tensor code that runs on whatever device the image is on, and a log line. Its `tests/` folder
is the one [Testing a plugin](#testing-a-plugin-without-grafts-window) quotes. From the
checkout, with a picture named `photo.png` in the current folder:

```sh
graft plugin add --link --yes examples/plugins/hello-image
graft env sync example.image
graft run examples/plugins/hello-image/vignette.graft --set 'n_load:file={"path": "photo.png"}'
```

The graph is LoadImage (core) -> Vignette -> SaveImage (core): plugin nodes and built-in nodes mix freely
because they share types. The plugin asks for the `torch` environment group and its `uv.lock` was made from
the core pack's lock, so it joins the core environment (`graft env status` lists it beside the built-in packs) and the image
stays in one worker between the nodes. It imports only `graft` and requires no other plugin, so with another lock it would run in an
environment of its own ([Environments](#environments)).

## Worked example 2: a new model architecture

`examples/plugins/toy-diffusion` (`example.toy`) brings a new architecture end to end. The model is a toy (a
pixel-space denoiser with fixed, untrained weights) so the example runs anywhere in seconds, on the CPU too, but
every piece is what a real port needs. Install it, then make its weight files with the plugin's own Python
(nothing is downloaded) in Graft's model folder, and index them:

```sh
graft plugin add --link --yes examples/plugins/toy-diffusion
graft env sync example.toy
PY=$(graft env status --json | jq -r '.environments[] | select(any(.plugins[]; .name == "example.toy")) | .python')
"$PY" examples/plugins/toy-diffusion/tools/make_weights.py "${GRAFT_DATA_DIR:-$HOME/.local/share/graft}"/models/toy
graft models scan
graft models list --kind toy_denoiser
graft run examples/plugins/toy-diffusion/toy-basic.graft
```

The weights go to `models/toy` in Graft's data folder (`GRAFT_DATA_DIR` when it is set, else `~/.local/share/graft`;
see [Troubleshooting](troubleshooting.md#where-things-are)), a model folder Graft always indexes. `models list` shows
three files of kind `toy_denoiser` with arch `toydiff`.

1. **Architecture id.** (A new plugin would call it `example_toy`; this name is older than the rule.) `archs = [{ id = "toydiff", title = "Toy denoiser", latent = { channels = 3, downscale = 1 } }]`.
   Its nodes type models as `Model<A>`, so a toy model can never reach an SDXL sampler and vice versa.
2. **Registry rule.** The `[[tool.graft.model_rules]]` above gives the files `kind = "toy_denoiser"` and
   `arch = "toydiff"`; a second rule marks the LoRA files `kind = "lora"` for `toydiff`.
3. **Loader** (`LoadToyModel`). A `ModelFile<toy_denoiser>` input with `type_params={"A":
   g.arch(from_model_file="file")}`, the residency input, and a `Model<A>` output. It reads the header only
   (`files.inspect` calls the toolkit's `weights.read_header`: format, storage dtype, hidden size; a wrong file is a
   `ModelLoadError`), builds the descriptor with `descriptors.component`, registers `@g.model_loader("example_toy.denoiser")` and
   the manager entry, and returns the handle (`descriptors.handle`):

   <!-- from examples/plugins/toy-diffusion/src/example_toy/nodes.py -->
   ```python
   def load_toy_model(ctx: g.Context, *, file: g.ModelFileRef, residency: str = "auto") -> dict:
       path = ctx.resolve_model(file)
       info = files.inspect(path)  # header only: cheap, and a wrong file fails here with ModelLoadError
       # The descriptor is plain JSON the worker can rebuild the module from; its key names the weights (file and storage).
       descriptor = g.with_residency(descriptors.component(
           LOADER, "denoiser", ref=file, path=path, identity=descriptors.file_identity(file, path), dtype=info.storage,
           arch=file.arch or "toydiff", nbytes=info.nbytes, storage=info.storage), residency)
       ...
       ctx.models.get(descriptor["key"], load=lambda: build(descriptor), bytes_hint=info.nbytes,
                      label=descriptor["name"], arch=descriptor["arch"], residency=residency)
       ...
       return {"model": descriptors.handle(descriptor)}
   ```

   `weights.read_header(path)` returns the tensors of a safetensors or GGUF file as `{name: TensorInfo(dtype, shape)}`, and the file's
   metadata, without reading any weights. `files.inspect` uses it to tell the storage of the model and to refuse a file that is not a
   toy denoiser:

   <!-- from examples/plugins/toy-diffusion/src/example_toy/files.py -->
   ```python
   tensors, _ = weights.read_header(path)  # a file that is not safetensors or GGUF is a g.ModelLoadError
   missing = [k for k in REQUIRED if k not in tensors]
   if missing:
       raise g.ModelLoadError(f"{path.name}: not a toy denoiser file (missing {', '.join(missing)})")
   raw = tensors["mix.mid.weight"].dtype.lower()
   ```

   Its tests run the loader on the CPU (`tests/test_nodes.py`; see [Testing](#testing-a-plugin-without-grafts-window)).
4. **Model manager** (`ToySample`). `ctx.models.materialize(model)`, then `with ctx.models.use(entry):` around the
   sampling loop; `g.module_device(module)` inside the block says where the inputs go.
5. **Progress, preview and cancel.** `step = ctx.step_callback(steps, arch=model.arch)` and `step(i, x0)` after
   every step: the app shows progress, the x0 estimate as a live preview (through `preview_matrices.json`, an
   identity map for this RGB-space model), and the run stops within one step when cancelled. `toy-cancel.graft`
   slows each step to 200 ms so you can watch the preview and cancel it: Run > Stop (Ctrl+.) in the app, or
   Ctrl+C in `graft run` (exit code 3).

## Worked example 3: LoRA hooks and quantised variants

The same plugin shows both, with the real families' code as the reference:

- **LoRA** (`LoadToyLoRA`, `toy-lora.graft`). The node checks the LoRA file against the model's hidden
  size and returns a handle whose descriptor lists the patch (`loras: [{path, sha256, strength}]`) with the
  **same key**: the base weights stay loaded once and shared by every handle. `ToySample` installs the patches
  as side paths on the target layer for its own call (`example_toy.model.loras`, removed in `finally`), so a sampler
  without the LoRA next to it gets the base weights. The core pack does the same for SDXL and FLUX
  (`graft_core.toolkit.lora.use_model` runs a handle with its patch set applied), merging into fp16 / bf16 weights with
  CPU backups and using side paths on quantised ones.
- **Quantised variants** (`toy-quant.graft`). `make_weights.py` writes the same weights as bf16, fp8 e4m3fn
  and GGUF Q8_0. The loader keeps each storage format: `StoredLinear` casts fp8 per call and dequantises Q8_0
  blocks per call (scale + int8, 34 bytes per 32 values), so nothing is expanded in memory. The registry shows the
  dtype (`bf16`, `fp8_e4m3fn`, `Q8_0`). The three images from one seed share palette and structure; Q8_0
  stays closer to bf16 than fp8 e4m3fn (3 mantissa bits), which a mean pixel difference shows (about 4 and 10 of 255,
  since the toy sampler amplifies small weight differences). For real models on the core environment reuse
  `graft_core.toolkit.weights.load_quantized` (fp8 and GGUF linear layers) and `open_state_dict`, which reads GGUF files too.

```sh
graft run examples/plugins/toy-diffusion/toy-lora.graft
graft run examples/plugins/toy-diffusion/toy-quant.graft
```

## Worked example 4: a video of any length

`examples/plugins/hello-video` (`example.video`) has one node, `SceneCuts`: the first picture of every scene of a video. `video.frames` of a
`Video` is the whole clip as one batch, which a long clip does not fit into memory as, so the node reads it with `open_video` of
`graft_core.toolkit.video` (provisional):

<!-- from examples/plugins/hello-video/src/example_video/nodes.py -->
```python
    with open_video(video, ctx) as clip:
        ...
        for start in range(0, clip.frame_count, PIECE):
            frames = clip.frames(start, start + PIECE)
            ...
                    sounds.append(clip.audio(at, at + round(clip.fps)))
```

- `open_video` takes a `Video` value, a `File<video/*>` value or a path, and `ctx`, so that a cancel ends a read at once. A `Video` from Load video stays in
  its file, with the frame range, the size and the rate chosen there; one that another node made is read from memory the same way.
- The reader has `frame_count`, `fps`, `width`, `height` and `has_audio`.
- `frames(start, end)` gives `[frames, height, width, 3]` (float32, 0 to 1, on the CPU), and fewer past the end. Read forward for speed: a piece that does not
  follow the last one starts the decoder again.
- `audio(start, end)` gives the sound that belongs to those frames, so the sounds of pieces in a row join without a gap. It is `None` for a video without sound.
- Only what you keep stays in memory. Copy a part you keep (`frames[i : i + 1].clone()`), or the whole piece stays with it.
- The node streams what it finds ([above](#showing-results-while-a-node-runs)), so the first scenes show long before a long video is read.
- It needs ffmpeg and ffprobe, like the media nodes ([what Graft looks for](troubleshooting.md)).

```sh
graft plugin add --link --yes examples/plugins/hello-video
graft env sync example.video
graft run examples/plugins/hello-video/scenes.graft --set 'n_load:file={"path": "clip.mp4"}'
```

## Testing a plugin without Graft's window

Nothing here opens the app, uses a GPU or loads a model. Run the commands with the plugin's Python (`<env python>`,
[how to find it](#the-manifest); any Python with torch and the SDK on its path works too).

1. **`<env python> -m graft check <plugin>`** says whether the declarations, the manifest and the names agree
   ([what it refuses](#what-graft-check-refuses-and-why)).
2. **A unit test per node.** `@g.node` returns your function unchanged, so a test calls it with a small stand-in for the
   context and looks at what comes back. A stand-in needs only what the node uses; `Vignette` uses `ctx.log`. From
   `examples/plugins/hello-image/tests/test_vignette.py`:

   <!-- from examples/plugins/hello-image/tests/test_vignette.py -->
   ```python
   class Ctx:
       """The part of the context that Vignette uses: a logger."""

       log = logging.getLogger("test")


   def run(image: torch.Tensor, **inputs) -> torch.Tensor:
       inputs = {"strength": 1.0, "radius": 0.5, "color": "#000000", **inputs}
       return vignette(Ctx(), image=g.ImageValue(image), **inputs)["image"].tensor


   class VignetteTests(unittest.TestCase):
       def test_the_centre_stays_and_the_corners_go_dark(self):
           out = run(torch.ones(1, 64, 64, 3))
           self.assertTrue(torch.allclose(out[0, 32, 32], torch.ones(3)))
           self.assertLess(out[0, 0, 0].max().item(), 0.05)
   ```

   Run all of a plugin's tests from its folder: `PYTHONPATH=src <env python> -m unittest discover -s tests`. The plugin's
   code is loaded by path, not installed, so `src` goes on the path.

   A node that uses the model manager (a loader, a sampler) needs a stand-in for `ctx.models` too: it keeps what the loader
   registered and hands it back. The toy plugin's `tests/test_nodes.py` runs its loader, LoRA and sampler like this (its weights
   are made by its own script into a temporary folder):

   <!-- from examples/plugins/toy-diffusion/tests/test_nodes.py -->
   ```python
   class Models:
       """A model manager for tests: keeps what a loader registered and hands the module back. The real one also places it."""

       def __init__(self):
           self.loads = {}

       def get(self, key, *, load, **_):
           self.loads.setdefault(key, SimpleNamespace(key=key, module=load()))
           return self.loads[key]

       def materialize(self, handle):
           return self.loads[handle.key]

       @contextlib.contextmanager
       def use(self, *entries, **_):
           yield
   ```

   The `Ctx` beside it gives `log`, `models`, `resolve_model` (the identity: the tests hand over paths), `noise` and
   `step_callback`, which is all these nodes touch. A model file reaches a node as `g.ModelFileRef(path=..., sha256=..., name=...,
   kind=..., arch=...)`, so a test builds one.
3. **A test that you import only what stays the same.** It reads your source and fails on an import of `graft_worker` or of
   `graft_core` outside `toolkit`. Both sample plugins and every new plugin carry it as `tests/test_imports.py`. A test that
   runs `python -m graft check` on the plugin (`tests/test_check.py`) keeps the manifest from going stale unnoticed.
4. **One node in Graft's own worker**, with no app: `<env python> -m graft_worker.run_node <plugin> <NodeId> --inputs
   inputs.json --out <folder>` starts the real worker, loads the plugin from its manifest, runs the node and writes its results
   as JSON and its previews as PNG ([contracts/python-sdk.md](contracts/python-sdk.md), entry points). It needs a current
   manifest. A result stays in the worker (the JSON only names it): to see a picture, end a chain with core's `SaveImage`, which
   writes the file under `<folder>/files`. The worker runs isolated, so `graft_worker` and your plugin's package must be installed in that
   environment; with `--pythonpath` it reads `PYTHONPATH` instead, for a checkout whose packages are not installed. A chain (`--chain chain.json` and `--with <core pack folder>`, to load the core
   pack's nodes in the same worker) that loads a picture, runs a plugin's node and saves it:

   ```json
   [{"id": "load", "node": "LoadImage", "inputs": {"file": {"$type": "File<image/*>", "value": {"path": "photo.png"}}}},
    {"id": "duo", "node": "Duotone", "inputs": {"image": {"$from": "load.image"}, "shadows": "#1b1464", "highlights": "#fbb03b"}},
    {"id": "save", "node": "SaveImage", "inputs": {"images": {"$from": "duo.image"}, "filename_prefix": "duotone"}}]
   ```

   A model file is written as `{"path": ..., "name": ..., "kind": ..., "arch": ...}`. This tool is for your tests; it is not
   part of what 0.1.x promises.
5. **A workflow, headless.** `graft plugin add --link --yes <plugin>`, then `graft validate <graph>` type-checks a graph that
   uses your nodes without running it, and `graft run <graph> --logs` runs it, printing node states, worker logs and the
   memory picture (`--json` prints events).
6. **As an agent would.** Over MCP (`graft mcp`): `search_nodes`, `describe_node`, `edit_graph`, `run`, `job_status`,
   `get_outputs` ([MCP and agents](mcp.md)).

## Sharing a plugin: git, Go style

There is no registry. A plugin is published by pushing its repository anywhere git can reach and tagging
releases `vX.Y.Z`; it is named by its git path, and every install is an exact commit. A source is written as:

| Source | Means |
|---|---|
| `github.com/acme/graft-hello` | the newest release tag, else the default branch |
| `acme/graft-hello@v1.2` | GitHub shorthand; the newest `v1.2.x` tag |
| `https://git.example.com/acme/hello.git@v1.2.3` | any git URL (https, ssh, git, file), an exact tag |
| `github.com/acme/tools//plugins/hello` | a plugin in a folder of a bigger repository |
| `./hello.git@main` | a local repository, a branch |
| `github.com/acme/graft-hello@5d12b26` | a commit |

The example plugins of this repository install this way, as a folder of a bigger repository (if you linked
`example.image` for worked example 1, run `graft plugin remove example.image` first: a plugin name comes from one
place at a time):

```sh
graft plugin versions afterlab/graft
graft plugin add github.com/afterlab/graft//examples/plugins/hello-image
graft plugin list
graft plugin update example.image
graft plugin pin example.image main
graft plugin remove example.image
```

`update` moves to the newest version the request allows (`v1.2` -> the newest `v1.2.x`); `pin` installs one
version and keeps it there.

Every command shows the repository, the version and the exact commit, then what the plugin can do, and asks before
anything is installed (`--yes` answers for scripts). The capability review reads the plugin's files without running
any of them and lists: nodes that act outside Graft (`effect`), pickle model loading, network use, starting other
programs and native libraries (these four are marked "unsafe"), plus its Python environment and the models it offers
to download. The review is information for the one question; it cannot prove what code does, and an installed plugin
runs with your permissions. `graft plugin add --yes` is the consent for exactly what it printed. A path (starting
with `/`, `.`, `~` or a drive letter) is always a folder on this computer, never a git path; a local repository
with `//subdir` installs that folder from git at a commit. `add` refuses a plugin installed from the same source
before it asks (use `update` or `pin`), and a cancelled `add` leaves nothing in the store. `update` leaves a
pinned plugin and one installed at an exact tag or commit where they are, with a note (exit 0); `--to` moves them. In the app, Window >
Plugins (Ctrl+Alt+P) does the same: paste a URL or git path and press Install for its newest tagged version (the
default branch when it has no tags; Other version… lists the tags and branches to pick from), check the repository,
version, commit and capabilities, then "Approve and install" (a plugin with no unsafe capability just says Install;
the result says so when models were unloaded to load the new plugin); installed git plugins have Update (reviewed again, so a new unsafe capability in the
newer version is shown), Pin… and Remove, and the list shows each plugin's source, version and commit, its
environment state (a failed build shows its error) and node count. MCP: `plugin_capabilities` returns the review; an
`install_plugin` request shows the same review in the approval the user answers (Preferences > Agents and Approvals,
"Agent actions").

<p align="center">
  <img src="images/plugins-window.jpg" alt="The Plugins window listing the built-in packs with their environments and node counts">
</p>

`graft plugin gc` (Window > Plugins > "Remove unused versions…", MCP `plugin_gc`) lists the store versions that
`plugins.lock` does not name and no open workflow records, with their size, asks, and deletes them. MCP `plugin_gc`
without `apply` only lists; with `apply` it deletes them (unused copies: a workflow that records one fetches it
again).

Installs live in an immutable store, one folder per repository and commit
(`<data>/plugins/store/<host>/<path>@<commit>/`, read-only, several versions side by side), named by the address it was
fetched from, with a note beside it (`<path>@<commit>.origin`) that says so; an entry without that note, from a Graft before
0.1.7, is fetched anew when it is installed next;
`<data>/plugins/plugins.lock` names the active one per plugin (source, requested version, tag, commit, content
hash). Switching between versions already in the store needs no network.

The question always names the address the code is fetched from. A workflow can record an address that is not the one its
source implies (a mirror, another server): then that address stands in the question, the approval and the store.

Workflows remember their plugins. Saving a workflow records each plugin its nodes use in `requires.plugins`
(source, version, commit; built-in packs as `builtin`). Opening it where a plugin is missing or installed at
another commit shows one prompt listing repository, version and commit, with Install. `graft run` on such a
workflow stops with the exact `graft plugin add <source>@<commit>` lines, and `graft plugin sync <workflow>`
installs everything it records; MCP has `check_plugins` and `sync_plugins` (always asked in the app). A
requirement Graft cannot install (no recorded source, a local folder) is listed with what to do. An exported
bundle keeps the commits the workflow records, whatever is installed; "Export Workflow with Plugin Sources"
(`graft graph export --vendor-plugins`) also carries those commits' files from the store (a recorded commit missing from the
store refuses the export: `graft plugin sync` fetches it).

Opening a bundle installs nothing and puts nothing into the store. Install fetches the recorded commit from the plugin's
repository, and that is what is installed. Only when the repository cannot be reached (no network, or it is closed) does
Graft offer the copy in the bundle, in a question of its own: "This code comes from the bundle nice, not from
github.com/acme/graft-hello". Whoever made the bundle could have changed that copy. The question comes every time, no setting
and no remembered answer gives the yes, and without the app it is refused. Such code lies apart from the store
(`<data>/plugins/from-bundles/<content hash>/`), the list of plugins names the bundle, and an ordinary install of the same
plugin never takes it.

### Separate plugins

Two plugins of the Graft project live in repositories of their own, because they bring something that should not be in every copy of
Graft: a library with other licence terms, or a model you have to ask for.

| Plugin | What it does | What to know |
|---|---|---|
| [graft-heic](https://github.com/afterlab/graft-heic) | **Load image (HEIC)**: HEIC and HEIF photos, as phones save them, with their colour profile converted to sRGB | its libraries are LGPL, and HEVC is covered by patents; it joins the shared Python environment and needs no graphics card |
| [graft-diarize](https://github.com/afterlab/graft-diarize) | **Speaker diarization (pyannote)**: who speaks when, and the speaker's name before each subtitle of Whisper | its model is free (CC-BY-4.0), but you accept its terms on Hugging Face and download it yourself; it has a Python environment of its own (about 3 GB with CUDA) |

```sh
graft plugin add https://github.com/afterlab/graft-heic
graft plugin add https://github.com/afterlab/graft-diarize
```

Or paste the address in Window > Plugins. Each repository has an example workflow with its input files.

### Publishing a plugin, step by step

1. Set `version` in `[project]` of `pyproject.toml`. Raise the version of every node you changed by the
   [rule above](#changing-a-node-without-breaking-workflows).
2. Rebuild and check: `<env python> -m graft build-manifest .`, `<env python> -m graft check .`, and your tests.
3. Commit the code, `graft-plugin.json` and `uv.lock`.
4. Tag it with the version and push: `git tag v0.2.0 && git push origin main v0.2.0`.
5. Anyone installs it from its address: `graft plugin add github.com/you/graft-hello` (the newest release tag),
   `graft plugin add you/graft-hello@v0.2` or a commit. `graft plugin versions you/graft-hello` lists the tags. Graft shows the
   repository, version, commit and what the plugin can do, asks, and installs exactly that commit.

Workflows that use your nodes record the plugin's source and commit, so a user who opens one without the plugin gets one prompt
with the install command.

### What an author commits

For the author: commit `graft-plugin.json` (and `uv.lock` when the manifest names one) so an installed copy works
as it is; Graft never rebuilds the manifest of a store copy. Git runs without prompts and with timeouts, and
nothing in a repository runs while Graft resolves or fetches it; the plugin's code runs only in its worker, once
the user installed it. Building its environment may need downloads, which the user approves; pickle-based model
files are read weights-only and refused when they hold more ([Pickle files](models.md#pickle-files)). A plain folder is still
installed with `graft plugin add <folder>` (a copy; `--link` while developing).
