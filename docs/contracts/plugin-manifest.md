# Contract: plugin manifest

**In 0.1.x:** manifest version 1 stays readable, and a node, input, output or choice that is renamed keeps its old name as an alias. ([the promise](README.md#compatibility-in-01x))

The Python SDK's generator (`manifest.py`) follows this contract. Code: `crates/graft-types/src/spec.rs` (`PluginManifest`,
`NodeSpec`, …); schema
`protocol/plugin-manifest.schema.json`; Python generator `python/graft-sdk/src/graft/manifest.py`.

## 1. Plugin layout

```
<plugin>/
  graft-plugin.json   manifest, generated from the Python declarations, committed
  pyproject.toml       package metadata, pinned dependencies, [tool.graft] plugin metadata
  uv.lock              lockfile for the plugin's dependencies
  src/<package>/…      node code (loaded by path; the plugin itself is not pip-installed)
  subgraphs/*.graft   subgraph-implemented node types
  src/<package>/configs/…   vendored model configs and tokenizers (core pack), with licences
```

`python -m graft build-manifest <plugin>` writes the manifest; `python -m graft check <plugin>` verifies it
matches the code; `cargo xtask check-manifest <file>` parses it with the Rust types. The app reads
manifests without starting Python, so listing, searching, type checking, compiling and drawing need
no worker. Rust plugins (`graft.std`, `graft.flow`) are described by the same structs, compiled in.

## 2. Manifest fields

| Field | Meaning |
|---|---|
| `manifest_version` | `1` |
| `name` | plugin name, the prefix of node type ids (`graft.core`) |
| `version`, `title`, `license`, `sdk` | semver version; the range of SDK versions the plugin works with. Without a range in `[tool.graft]`, `build-manifest` writes `>=<the SDK it runs with>, <0.2`, so an older Graft turns the plugin off with the reason instead of failing inside it |
| `requires` | other plugins this one needs, `{plugin name: semver range}` (`graft.detect` → `{"graft.core": "^0.1"}`; for a plugin outside Graft, `build-manifest` writes the version of a `graft.*` pack it is built beside into a range without a patch number, `^0.1` → `^0.1.3`); the registry disables a plugin whose requirements are missing or out of range (diagnostic in the UI), so unbundling a plugin never leaves a dependent node half-working. A plugin runs in the environment of the Python plugins it requires (python-sdk.md §6) |
| `environment` | `{kind, python, group, lock, torch: {indexes}, launch, on_demand?}` (`on_demand: {package, license, why}`, added in 0.1.4: the environment is built only for a user who wants it, never by the first-run setup, and always after a question that names this package, its size and its licence); plugins that require no other plugin share one environment by `group` when their locked versions agree, else the conflicting plugin gets its own (reported in the UI); for the others `requires` decides; one worker per environment |
| `archs` | `{id, parent?, title, latent?: {channels, downscale, size_step?, max_pixels?}, text_encoder?, vae?, sampling?}`; `text_encoder` and `vae` offer the family in Load text encoder (the detected sub-type its text slot reads) and in Load VAE. `sampling` (provisional): `{steps, cfg, sampler, scheduler, variants?: [{name, words?, pattern?, steps, cfg, sampler, scheduler}]}`, what a Sampler fed by a model of the architecture is set to when the model is wired in (an architecture without one has its parent's); the variants are tried in order: the one the loader's `variant` input names, else the first whose `words` (each entry: space-separated words that must all be in the file name, read in lower case with `-` as `_` and without its extension) or `pattern` (a regular expression searched in that name) the file has |
| `opaque_types` | `{kind, title, description, handle?}`. `handle: true`: the value is a `ModelHandle`, which needs no class; a GPU node that takes one lists that input under `resources.models` like any model |
| `nodes` | `NodeSpec`s (§3) |
| `subgraph_nodes` | `{id, version, file}`: node types implemented by a bundled graph whose `interface` becomes the ports; inlined by the compiler (no Python cost). The graph's `meta` places the node like a manifest node: `category` (a path), `category_labels`, and its `tags` are the search keywords; the node appears in Add Node and the palette |
| `category_labels` | optional `{category path or segment: display label}` (`"image/io": "Image I/O"`, `"io": "I/O"`) for categories the app's title-casing and terms table would not label right; categories stay lowercase ids. The SDK reads it from `[tool.graft].category_labels` and also copies the entries that apply to each node into its `category_labels` |
| `model_rules` | optional header rules for the model registry, `[{kind, arch?, subtype?, capabilities?, prefixes?, tensors: [{name, shape?}], description?, folder?, config?, files?}]`: a file whose header has every listed tensor (under one of the prefixes, `""` always tried; a name ending in `*` is a prefix; `shape` entries `null` = any size, GGUF in torch order) gets that kind, arch, subtype and capabilities, beside what other rules call it ([types.md §6](types.md), "More than one answer"). A rule with `folder: true` matches model folders instead (`ModelDir<kind>`, [types.md §6a](types.md)): its `tensors` are looked up across every shard of the folder (names in a sub-model folder carry its path), `config` maps dotted `config.json` fields to the values they must have (an array field matches when it contains the value) and `files` lists path patterns that must exist (`*` within one path part); a folder rule needs at least one of the three. The SDK reads `[[tool.graft.model_rules]]` (TOML has no null: `-1` in a shape is written as `null`) |
| `models` | optional models Graft downloads for the user, `[{id, title, description?, kind, arch?, also?, needs?, folder?, required?, source, files: [{path, size, sha256, url?}], license?: {name, url?, note?, plain?, terms?}, gated?}]`. `source` is `{type: "hugging_face", repo, revision, patterns?}` (`https://huggingface.co/<repo>/resolve/<revision>/<path>`; pin `revision` to a commit so the hashes stay true; every file must match a pattern when patterns are given) or `{type: "url"}` (every file has an https `url`). `also` lists other kinds the same file is (a checkpoint that holds its VAE: `["vae"]`), so one download fills their inputs too; `needs` names models of the same plugin this one does not run without (a vocoder read from the same folder), which are fetched with it when a workflow is prepared. A folder model (`folder: true`) lists every file of the folder; a single-file model exactly one. Graft installs it under its own model folder as `<kind>/<plugin>/<id>` (a file: `<kind>/<plugin>/<file>`), the registry name graphs refer to; the content hash of the installed model is known from the declared sha256s. A declaration with a problem (bad id, path, hash or URL) is left out. The SDK reads `[[tool.graft.models]]` (`huggingface = {repo, revision, patterns}` or per-file `url`); `python -m graft resolve-models` lists a repo's files with sizes and sha256. `license.plain` (since 0.1.5) is what the licence allows in one sentence and `license.terms` its class, `free`, `limits` or `non_commercial` (a reader takes an unknown one as `limits`); the SDK fills both from its table of licences |
| `cards` | optional, since 0.1.5: the declared models as the model library shows them, `[{id, title, maker, section, summary, tags?, versions: [{label, models, by_hand?}], extras?, template?, pick?}]`. `section` is `pictures`, `video`, `music`, `speech`, `language`, `upscale`, `control` or `3d` (a reader puts an unknown one under Other); `summary` has at most 72 characters; `models` and `extras` hold ids of `models` of this plugin or `<plugin>/<id>`; a pair of files is in the same order in every version; `by_hand` versions are never recommended; `template` is a template of Graft. A card that does not parse is left out with a note, a version with an unknown model is left out, and a declared model no card names is listed by its own title. Graft before 0.1.5 ignores the key. The SDK reads `[[tool.graft.cards]]` or `g.declare_card` |
| `samplers` | optional, provisional: `[{name}]`, the samplers the plugin registers with `register_sampler` of the toolkit, each `<plugin>/<word>` (another name is ignored). The registry adds them to the choices of every input with `constraints.plugin_choices: "samplers"` whose node is in the same environment group. The cache key of a node that has such a choice counts the code of the plugin it comes from, and of every plugin that offers one when the input is linked |
| `manifest_hash` | sha256 of the canonical JSON of `nodes` (ordered by `id`, sorted keys, no whitespace), computed by the SDK at build time; the registry and the worker check it, and a mismatch means a stale manifest (a warning). What the worker refuses is another interface: node ids, versions, entries, port names and types ([worker protocol](worker-protocol.md)). Ordering by id makes it independent of the order in which modules declared the nodes or a process imported them; the SDK also writes `nodes` in that order |
| `code_hash` | sha256 over the source files at build time (informational; the host computes its own source-tree hash for cache keys) |

Both hashes are sha256 and `code_hash` never enters a cache key; the doc comments on
`PluginManifest` in `spec.rs` say the same (they once said blake3 and "part of every cache key", which
was wrong).

## 3. Node spec

| Field | Meaning |
|---|---|
| `id`, `version` | `Sampler`, `"1.0"`; full id `<plugin>@<major>.<minor>/<id>` |
| `title`, `category`, `description` | palette, inspector, MCP |
| `inputs[]` | `PortSpec`: `name`, `ty` (type expression), `label`, `description`, `default`, `optional`, `variadic {min, max}` (instances `name.0`, `name.1`…), `lazy` (evaluated only when asked: Switch/If), `link_only`, `const_only`, `advanced` (collapsed under "Advanced"), `constraints {min, max, step, choices, choice_aliases, arch_choices, plugin_choices, regex, multiline, extensions}`, `widget`, `requires` (capabilities, e.g. `["encoder"]`), `aliases` (former names of this input, §5) |
| `outputs[]` | `{name, ty, label, description?, caps_from?, when?, aliases?}` (`caps_from`: carry the registry capabilities of that model-file input; `when` (provisional): `{input: [choices]}`, the output is there only when each of these inputs has one of its values: an unset input counts with its default, a linked one fits always, a value the input does not offer hides nothing; a `when` that names no such input or choice is dropped with a registry warning; `aliases`: former names, §5) |
| `aliases` | optional: ids this node had before (§5). A subgraph node entry (`subgraph_nodes`) has `aliases` and `migrations` too, and the ports of its graph take `aliases` in the graph's `interface` |
| `type_params[]` | `{name, kind: {arch: {bound?}} \| {type: {}}, bind?: {from_input: port} \| {from_model_file: port} \| {from_input_or_model_file: {input, file}}}` |
| `require_any[]` | groups of inputs that are individually optional but of which at least one must be set (constant or link): `[["bank", "bank_file"]]`; an unmet group is one `input.required` naming the ports |
| `references` | how the node takes reference files, so that a name of an asset in its prompt ("@mira") brings them (3.2). Provisional, since 0.1.5 |
| `text_through` | `{input: output}`: a text input that is handed on unchanged (Prompt LoRAs); names in it count for the node that reads the output. Provisional |
| `names_in[]` | the text inputs in which "@name" means an asset; absent: every `String` input with the prompt widget; empty: none (a structured caption). Provisional |
| `ports_from` | flow nodes: `{subgraph: {props: ["body"]}}` |
| `implementations[]` | `{worker: rust\|python\|native\|wsl2\|comfy_compat, entry, priority, platforms}`, `priority`, `platforms` and the workers other than `python` for Graft's own nodes only: `native`, `wsl2` and `comfy_compat` are names without a worker yet, and provisional; the scheduler picks the highest-priority available one (e.g. a native upscaler where the Python env is absent) |
| `resources` | `{device: gpu\|cpu\|any, models: [ports carrying models], vram_hint_mb, chain}`; `chain` marks GPU chain members to co-locate |
| `cache` | `memory` (default) \| `disk` \| `none` \| `passthrough` (never cached and runs whenever it is reached, but its outputs are its inputs passed on, so the nodes downstream keep their cache keys: Free VRAM, Unload model) |
| `category_labels` | optional `{category path or segment: display label}` for this node's category (the app uses the whole path first, then the last segment, then title-casing) |
| `keywords` | optional search words: synonyms and the names other tools use for the node ("KSampler" for Sampler). Search (palette, `search_nodes`) matches them like a title; `comfy.class_type` is searched too |
| `pure` | Rust only: may be constant-folded |
| `effect` | `{kind, requires_approval}`: side-effect node |
| `output_node` | default compile target (save, preview) |
| `writes` | of an output node, since 0.1.6: `session` says that it writes only the session's temporary files, or none. A run that holds files still performs it ([core-api.md §8](core-api.md)). Without it, and with a word this Graft does not know, the node counts as one that saves |
| `deprecated`, `migrations` | §5 |
| `comfy` | ComfyUI import alias (product scope, declared now): `{class_type, inputs: {comfy name: port}, outputs, widgets (widgets_values order; `~name` skips a ComfyUI-only value)}` |
| `view` | optional, closed set: `{"compare": {"a": <output>, "b": <output>, "media": "image"\|"video"\|"audio", "mode_input"?: <input>}}` draws two outputs against each other (wipe, side by side, difference, onion; audio: stacked waveforms with an A/B toggle at the same position), or `{"audio_range": {"source": <output>, "start": <input>, "end": <input>}}` the sound of `source` with a region dragged on its waveform written to the two `Float` seconds inputs in one edit, or `{"stems": {"sources": [<output>, ...]}}` the node's audio outputs as lanes with solo, mute and gain on one clock (Apply writes the mix as Gain, Make list and Mix audio list nodes); without it an output node shows its latest files inline, one viewer per mime. A view naming ports the node lacks is dropped with a registry warning; an unknown view kind reads as absent |

### 3.1 Category tree

Categories are lowercase paths, shared by every plugin so Add Node reads the same whichever plugin a node comes
from. Each plugin writes the display labels of the paths it uses in `[tool.graft.category_labels]` (the same label for the
same path everywhere). The tree is `graft.categories.CATEGORIES`; `python -m graft check` warns about a path outside it and about
another label for a path in it. `diagnostics` is in development builds only, `examples` holds the sample plugins:

| Path and label | Below it |
|---|---|
| `3d` 3D | `direct3d` Direct3D-V3, `dust` Dust, `hunyuan3d` Hunyuan3D, `mesh` Mesh, `pixal3d` Pixal3D, `sand3d` Sand3D, `splat` Splats, `trellis2` TRELLIS.2 |
| `audio` Audio | `edit` Edit, `latent` Latent time, `speech` Speech, `stems` Stems, `video` Sound for video |
| `conditioning` Conditioning | `combine` Combine and Concat, `controlnet` ControlNet, `guidance` Guidance, `identity` Identity, `image` Image, `ip-adapter` IP-Adapter, `style` Style, `text-encode` Text Encode, `video` Video |
| `control` Control | `pose` Pose, `preprocessors` Preprocessors |
| `detail` Detail and Restore | `crop-stitch` Crop and Stitch, `detect` Detect and Segment |
| `diagnostics` Diagnostics | `faults` Faults and Timing, `models` Fake Models, `probes` Probes |
| `examples` Examples | `image` Image, `toy` Toy denoiser, `video` Video |
| `image` Image | `adjust` Adjust, `batch` Batch and List, `blend` Blend and Composite, `effects` Effects, `info` Info, `io` Load and Save, `sensenova` SenseNova U1.6, `size` Size, `transform` Transform, `unlimited-svg` Unlimited-SVG, `upscale` Upscale |
| `latent` Latent | `av` Audio and Video, `batch` Batch, `empty` Empty Latent, `info` Info, `inpaint` Inpaint, `upscale` Upscale, `vae` VAE Encode and Decode, `video` Video |
| `loaders` Loaders | `3d` 3D models, `checkpoint` Checkpoint, `clip-vision` CLIP Vision, `diffusion-model` Diffusion Model, `llm` Language Model, `lora` LoRA, `patches` Patches, `restore` Restoration models, `style-model` Style Model, `text-encoders` Text Encoders, `upscale-model` Upscale Model, `vae` VAE |
| `mask` Mask | `info` Info |
| `models` Models | `merge` Merge |
| `music` Music | `ace-flash` ACE Music Flash, `ace-step` ACE-Step, `minimax-music3` MiniMax Music 3, `moss-sfx` MOSS-SoundEffect, `stable-audio3` Stable Audio 3, `tools` Tools, `yue2` YuE2 |
| `preview` Preview and Compare | `compare` Compare |
| `publish` Publish and Web |  |
| `restore` Restoration | `audio` Audio, `faces` Faces, `kandinsky-imagesr` Kandinsky ImageSR, `kandinsky-vsr` Kandinsky VSR, `obssplat` ObsSplat, `perspective` Perspective, `prepass` Video pre-pass, `relayvsr` RelayVSR, `seedvr2` SeedVR2, `taomate` TaoMate-RefVSR |
| `sampling` Sampling | `advanced` Advanced, `guidance` Guidance, `resolution` Resolution, `schedulers` Schedulers and Sigmas, `sigmas` Sigmas |
| `text` Text and Prompts | `character` Character, `combine` Combine, `io` Load and Save, `llm` Language Model, `select` Select and Random, `transform` Transform |
| `utils` Utilities | `assets` Assets, `flow` Flow, `lists` Lists, `logic` Logic, `math` Math, `memory` Memory, `path` Paths, `primitives` Primitives |
| `video` Video | `effects` Effects, `loxi-edit` Loxi-Edit, `ltx` LTX, `parallax` Parallax, `reframe` Reframe, `subtitles` Subtitles, `text` Titles |

No category holds more than about 15 nodes directly. Every model loader declares `residency` (`g.residency_input()`).

### 3.2 References (provisional)

`references` (SDK: `g.refs`) has a `shape`; an older Graft ignores the field, and a node without it reads words only:

- `slots`: free sockets, in the order the node numbers them: `picture`, `video`, `sound` (lists of inputs; a variadic one takes any number). It may be a node the conditioning runs into later.
  `more` is a list input for the pictures past the sockets; with `batch` the one picture socket takes all pictures as one batch,
  and with `latent` it takes each picture encoded (VAE encode is added). `size` sizes a picture first, and `take` names
  the inputs of this node that the sizing node gets as they are.
- `list`: one socket, `input`, for a chain of small nodes of type `node`.
- `link`: the small node of a list: the list comes in at `input`, one file at `picture`, `video` or `sound`; `video_sound` is the switch for a video's own sound. With `asset` (an `Opaque<graft.asset>` input) and `node` it stands for one `node` for each file of a whole asset.
- `after`: nodes of type `node` behind the encoder, one for each picture: it goes in at `latent` (through VAE Encode) or `picture`, with `vae` and `target` (the sampler's latent) when named, and `size` a node that sizes it first.
  `also` names sockets of the encoder that get the same pictures.
- `spoken`: the text is spoken: a name is said as a word. With `sound`, a name at the very start of the text chooses the voice:
  the asset's sound goes into that socket and its transcript into `said`, and the name is not spoken; with `said_needed` a
  sound without a transcript stops the run.
- `none`: words only; `instead` names the node that takes files.

`most` (per kind) and `all` are the limits, `sound_needs_picture` says that a sound is never alone, and `pairs` that the encoder of the
negative prompt gets the same files. `words` are what the prompt calls a file of each kind: `"<Picture {n}>"`, or `{nth}` for first, second.
`subject` (`"<Subject {n}>"`) names an asset with several files. `python -m graft check` refuses a socket the node does not have.

## 4. Widget kinds (closed set; plugins never ship UI code)

`slider {log}`, `number`, `text` (one line; several when `constraints.multiline` is set or the value has line breaks or
tabs, which are always kept), `prompt` (multiline with weight-syntax highlighting), `select`
(from `constraints.choices`; the default when choices exist), `toggle`, `seed` (value + fixed / random /
increment + dice), `color {alpha}` (on `String`), `image` (on `File<image/*>`: thumbnail + pick/drop),
`mask_painter {image_port}` (on `File<image/png>`), `curve {channels: master|rgb}` (on `String`),
`pose {image_port}` (on `String`: OpenPose keypoint JSON, drag joints over the image `image_port` holds),
`bbox {image_port, single}` and `points {image_port}` (on `String`: boxes or points in 0..1 drawn over the image
`image_port` holds), `crop {image_port}` (on the `x` input of a node with `x`, `y`, `width`, `height` Int inputs),
`variable {}` (on the `String` input `name` of the Variable node: a field with the list of the variables saved in Preferences > Variables and a chip that says whether the name is a secret), `fields {}` (on a `String` of JSON rows `[{"name", "value", "kind"}]`, HTTP request's fields: a summary and a rows editor; the stored text stays that JSON),
`file {extensions}`, `model {kind, arch?, archs?, arch_from?: {input, archs}}` (model picker filtered by kind and arch, or by the list `archs` when the input takes several, with registry
badges; `arch_from` takes the arch from another input's value, `archs` mapping each value to an arch or detected sub-type:
LoadTextEncoder's file list follows its `family`), `video {}` (on `File<video/*>`: pick/drop, poster, inline player, frame-range overlay from sibling
`start_frame` / `frame_count` / `every_nth` inputs), `audio {}` (on `File<audio/*>`: pick/drop, waveform,
playback), `folder {}` (on the `String` input `folder` of an output node: the folder it saves into, a path field with the
folder dialog; empty = the job's outputs folder, which the field shows), `text_file {extensions}` (on `File<text/*>`: pick/drop, monospace preview of the first 200 lines),
`abc_score {}` (on a `String` of ABC notation: lead sheet drawn as it is typed, click a note to select its text, structure
check, sine audition), `lyrics {max_chars?, max_tokens?}` (on a `String` of song lyrics: section tags highlighted and
checked, outline, insert-section, counts against the limits), `structured_caption {}` (on a `String`: a music caption
form whose value is the composed `Label: value` lines, control-media.md §6), `time_range {audio_port, start, end}` (on a `Float` seconds input: a region dragged on the waveform of the
audio file input `audio_port` writes the `start` and `end` inputs in one edit, beat-snapped to a `bpm` input when there is one).
A port without a widget uses the type's default (`WidgetHint::default_for`: select when it has choices,
number for Int/Float, text for String, toggle for Bool, seed for Seed, model picker for ModelFile, and for
`File` by mime: image, video, audio, text_file, else file). New media types are a plugin type + a
container format + one of the app's viewers; any node may output `File<mime>`, previewed when a viewer
exists and otherwise opened with the system default app.

## 5. Versioning, aliases and migrations

- **The rule.** Minor: a new optional input or output, a new alias, a wider type, a new choice. Major, with a migration: anything
  else. A changed default counts as major, because a workflow that does not store the value would change meaning; its migration
  writes the old default.
- **Aliases** (`aliases` on a node, input or output; `constraints.choice_aliases` as `{former choice: current choice}`; the SDK
  words are `was` and `choices_were`) are written only when set, so a manifest without them is unchanged. Wherever a document,
  an edit command, a paste, `--set` or an MCP call holds a former name, the current one is meant. `migrate_document` rewrites
  node ids, input keys (`name.0` too), outputs, links, interface binds, layout routes and rows and choice constants, raises the
  node's version to the installed one and reports `migration.applied`; if both the former and the current input are stored, the
  current one wins. `python -m graft check` refuses an alias equal to a current name of the same node and an alias claimed twice. A plugin
  name has no alias.
- A new major declares `migrations: [{from: <old major>, ops: [...]}]` with declarative ops:
  `rename_input`, `rename_output`, `remove_input`, `add_input {value}`, `map_value {input, map}`,
  `retype {to: "<plugin>@2.0/NewName"}`. Migrations run in Rust on load (no Python), produce an Info
  diagnostic and mark the document dirty.
- The plugin implementation hash participates in cache keys; the node version identifies the contract.

## 6. Registry behaviour (`graft-registry`)

- **Discovery.** A plugin root is either a plugin folder itself or a folder whose immediate (non-hidden)
  subfolders are. Built-in manifests are registered first.
- **Disabled, never half-working.** A plugin is left out, with a diagnostic and an entry in
  `NodeRegistry::disabled()`, when its manifest version or name is invalid, its `sdk` range excludes the
  build's SDK version (`SDK_VERSION`; a pre-release counts as its release), a `requires` entry is missing or out of
  range, its dependency ranges exclude a package version of the environment it has to share, or a worker could not load
  it; disabling cascades to dependents. A bad plugin never fails the load.
- **Type variables.** A node with a port whose type holds a variable that `type_params` does not list is disabled
  with the reason; the other nodes of the plugin stay. An unknown type name (a bare `Latent`, a type of a newer Graft)
  reads as a variable too. `python -m graft check` reports it.
- **One version per plugin name.** The highest version wins, the earliest found on a tie (built-ins first);
  the other is reported as shadowed.
- **Stale manifests.** The host recomputes the sha256 of the canonical JSON of `nodes` and warns when it
  differs from `manifest_hash`.
- **Node versions.** `resolve` takes the highest installed minor of the requested major that is ≥ the
  requested minor; `SpecSource::spec` is exact and `versions` lists every installed version (migration
  input). Search lists each node's newest version and leaves out deprecated nodes.
- **Implementation hash.** A plugin's own hash is `blake3("graft.impl.1" ‖ version ‖ source-tree hash ‖ lock hash)`. The
  `impl_hash` of a Python plugin, which is in its cache keys, also covers the code it calls: `blake3("graft.impl.2" ‖ own hash ‖
  code hash of the SDK ‖ name and own hash of each plugin it requires, directly or through another, in name order)`, each field
  with its length in front. A change of any of them makes its cached results stale and stops its worker at the next reload.
  The source-tree hash covers every file of the plugin folder (relative path and bytes, sorted) except
  hidden entries, `__pycache__`, `*.pyc`, `.venv`, `node_modules`, `target` and `uv.lock`; symlinked folders are not
  followed. The lock hash covers the file named by `environment.lock`, which must stay inside the plugin
  folder. Built-in plugins hash their version and `manifest_hash`.
- **Model rules.** `NodeRegistry::model_rules()` collects every loaded plugin's `model_rules` (plugin name order);
  the engine hands them to the model registry at start and after every plugin reload. When the set changes the
  registry detects every file again on the next scan (hashes kept; the index records a fingerprint of the rules).
- **Subgraph nodes.** The registry checks that each `subgraph_nodes` file exists inside the plugin, parses
  it as a graph document at load (at most 16 MiB; a file that does not parse is an error diagnostic and
  the node is left out) and lists it (`NodeRegistry::subgraph_nodes`). `SpecSource::subgraph_node` resolves
  a reference like `resolve` (same major, highest minor at or above the requested one); the compiler
  inlines the document ([graph-format.md §3](graph-format.md)).

- **Names.** What a plugin registers under a name belongs to whom the name says. Names without a prefix are those of Graft's own packs, as plugin names that
  start with `graft.` are. Another plugin's start with its name or its package name; what belongs to a known architecture may carry it in the
  next part (`sdxl.acme`). This goes for architectures, latent previews, model kinds, model loaders, opaque kinds, caches (`hold_cache`), model families, VAEs, text
  recipes, sampler hooks, the extras keys of sampler extensions, and the architecture a guide mapper or a LoRA reader is for. `python -m graft check` refuses other names
  except those in `[tool.graft].unprefixed`; the app loads them all the same.
  Keys a plugin adds to a model's descriptor, and capabilities and sub-types in its model rules, follow the same rule; no check sees those.
- **Two plugins, one name.** The first one keeps it, and Graft's own packs are always first. Of a name that the code registers, the second plugin is turned
  off with a reason that names both. A second architecture or a second latent preview is left out with a warning, and the plugin loads. A model kind may be named by many.

## 7. Example (as generated)

The generated `python/plugins/graft-core-nodes/graft-plugin.json` contains the reference `Sampler` spec:
`type_params: [{name: "A", kind: {arch: {}}}]`, inputs `model: Model<A>`, `positive: Conditioning<A>`,
optional `negative`, `latent: Latent<A>`, `seed: Seed` (seed widget), `steps` (slider 1–200), `cfg`,
`sampler` and `scheduler` (select), `denoise`, advanced `cfg_rescale`; output `latent: Latent<A>`;
`resources: {device: gpu, models: [model], chain: true}`, `cache: disk`, and a `KSampler` ComfyUI alias.
Because the sampler is generic over `A`, one node serves every family and a FLUX latent can never reach
an SDXL model; mixed graphs cross families through `Image`.
