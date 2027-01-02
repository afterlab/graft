# Contract: graph document format

**In 0.1.x:** a workflow saved by any 0.1 release opens in every later one and means the same, and graph version 1 stays readable. ([the promise](README.md#compatibility-in-01x))

Code: `crates/graft-graph/src/doc.rs`; schema `protocol/graph.schema.json` (generated).

One JSON format for the editor, the engine, the CLI and MCP. Extension `.graft` (the content is JSON; plain `.json`, `.graft.json` from the first releases still open,
and saving one writes `<name>.graft` next to it). Complete examples:

- [examples/sdxl-vpred-full.graft](../../examples/sdxl-vpred-full.graft): v-pred checkpoint,
  decoder-only VAE for the final decode, clip skip 2, a kohya LoRA and a LoCon LoRA stacked, wildcard
  banks + `BREAK` + weighted prompts, hires fix (latent upscale + second pass), face detailer, tiled
  upscale with an upscale model, LUT, save; published as a recipe with three interface inputs.
- [examples/flux-dev-gguf-sdxl-detail.graft](../../examples/flux-dev-gguf-sdxl-detail.graft):
  FLUX.1-dev GGUF Q8_0 base pass at 1024² with dynamic shift and distilled guidance 3.5
  → decode → SDXL face-detail pass → model upscale → save. The scheduler swaps FLUX out for SDXL once.

Both parse with the Rust types (`cargo xtask check-graph <file>`). Their model inputs are open slots
([types.md §5](types.md)): kind, architecture and a file-name pattern, filled with installed files on open.

## 1. Shape

```json
{
  "format": "graft.graph",
  "version": 1,
  "id": "<uuidv7>",
  "meta": { "title": "…", "description": "…", "tags": [],
            "recipe": { "slug": "sdxl_portrait", "description": "…", "publish": true } },
  "requires": { "plugins": {
    "graft.core": { "source": "builtin", "version": "0.1.0" },
    "acme.hello": { "source": "github.com/acme/graft-hello", "version": "v0.2.0",
                    "commit": "5d12b2640cd5883b26d6af76224d9a9a26759e4c", "hash": "sha256:b709…" },
    "graft.std": "^0.1" } },
  "nodes": {
    "n_ckpt": { "type": "graft.core@1.0/LoadCheckpoint",
                "inputs": { "ckpt": { "value": { "name": "sdxl-vpred.safetensors", "kind": "checkpoint", "arch": "sdxl" } } } },
    "n_samp": { "type": "graft.core@1.0/Sampler", "title": "Base pass", "mode": "active",
                "inputs": { "model": { "from": "n_ckpt:model" }, "steps": { "value": 28 } } }
  },
  "subgraphs": {
    "sg_detail": { "title": "Detail pass",
                   "inputs":  [ { "name": "image", "type": "Image" }, { "name": "denoise", "type": "Float", "default": 0.4 } ],
                   "outputs": [ { "name": "image", "type": "Image", "from": "n_dec:image" } ],
                   "nodes": { "n_enc": { "type": "graft.core@1.0/VAEEncode", "inputs": { "image": { "from": "$in:image" } } } } }
  },
  "interface": {
    "inputs":  [ { "name": "prompt", "type": "String", "label": "Prompt", "widget": { "prompt": {} },
                   "group": "Main", "bind": ["n_pos:text"] } ],
    "outputs": [ { "name": "image", "from": "n_save:images" } ]
  },
  "layout": {
    "root": {
      "nodes": { "n_ckpt": { "pos": [-640, 0], "width": 288, "color": "label4", "locked": true } },
      "reroutes": { "r_1": [120, 40] },
      "routes": { "n_samp:model": ["r_1"] },
      "frames": { "f_1": { "rect": [-700, -80, 900, 520], "title": "Load", "color": "label3" } },
      "viewport": { "center": [0, 0], "zoom": 1.0 }
    },
    "sg_detail": { "nodes": {} }
  }
}
```

## 2. Rules

- **Ids.** `NodeId` = `[a-z][a-z0-9_]{1,31}`, unique per scope. Generated ids are `n_` + 6 base32
  characters; agents may choose readable ids (`n_samp`). Reserved: `$in` (a subgraph's inputs).
  Prefixes: reroutes `r_`, frames `f_`, subgraphs `sg_`.
  Generated ids use 6 random characters of the lower-case RFC 4648 base32 alphabet (`a–z`, `2–7`),
  redrawn until unique (`GraphDoc::fresh_node_id`, `fresh_reroute_id`, `fresh_frame_id`,
  `fresh_subgraph_id`); a caller may pass its own entropy for reproducible ids.
- **Loading and saving.** `GraphDoc::load` refuses a different `format` tag and a newer `version`.  Saving leaves out defaulted fields (empty `meta`, `requires`, `subgraphs`, `interface`,
  `layout` sections, `constraints`), so a load → save round trip adds nothing but the plugin
  requirements (below) and a second save is byte-identical while the installed plugins stay the same.
- **Plugin requirements** (`requires.plugins`, plugin name → entry). An entry is either a semver range
  string (`"^0.1"`: hand-written documents and documents saved by older builds; any installed version
  of that plugin satisfies it) or a pin object `{source, version, commit?, url?, hash?}`: `source` is
  `builtin` (a pack shipped with Graft), `local` (a plugin folder or link with no git source) or the git
  identity (`github.com/owner/repo`, any `host/path`, optional `//subdir`, or a `file://` URL);
  `version` is the plugin's version (`builtin`, `local`) or the tag it was installed at (else the
  branch or requested version); `commit` is the exact commit, `url` the fetch URL when the identity
  does not imply it, `hash` the content hash of the repository tree at that commit
  ([core-api.md §7a](core-api.md)). Saving records one entry for every plugin the document's nodes use,
  as installed at that moment (a plugin that is not installed keeps the entry it had); entries for
  plugins no node uses are dropped. Opening a document whose pinned git plugins are missing or
  installed at another commit lists them (app prompt, `graft run` hint, `check_plugins`); nothing is
  installed without the user agreeing. Documents without `requires`, or with range strings only, open
  and run as before.
- **Ports are named** (`[a-z][a-z0-9_]*`), never positional; variadic instances are `name.N`, counted
  from 0 (as `{0}` in a String template and a Switch's `index` count). A node shows every position from 0 to the
  highest one stored, and at least the port's minimum. A part that is there but empty is the constant `null`: it is left
  out when the graph runs, and named in the error when the node needs it. A document whose parts start at 1 is valid and
  means what it meant.
- **Inputs** are `{ "value": <json> }` (constant) or `{ "from": "<node>:<port>" }` (link). An absent
  input takes the spec default. Every input may be either: there is no widget-versus-socket split.
  Constants are interpreted against the port type ([types.md §5](types.md)).
- **Node type reference**: `<plugin>@<major>.<minor>/<Name>`, or `@sub/<subgraph id>` for a local
  subgraph call. Resolution picks the installed version with the same major and ≥ minor; an older
  major runs the spec's declarative migration chain on load (Info diagnostic `migration.applied`,
  document marked dirty, inspector shows "Upgraded from …").
  A node type, input, output or choice that a plugin has renamed (`aliases`, [plugin-manifest.md §5](plugin-manifest.md)) is read as its current name,
  also in recipe fields (`interface` binds), reroutes and row heights; the document then holds the current names and the same diagnostic is
  reported. If a node stores both the former and the current name of an input, the current one is used.
- **`mode`**: `active` (default, omitted) | `bypass` (each output is fed from the first input of an
  assignable type, without a map; error if none and the output is read) | `muted` (the node and
  everything only it feeds are pruned, as is a node that would lose a required input to it; an optional
  input is left out). Both apply to subgraph calls too (the call is then not inlined).
- **`props`**: spec-defined non-port settings (flow node bodies).
- **`interface`** declares the root graph's inputs and outputs for recipes, MCP recipe tools
  and `graft run --input`. Interface input types must have a constant form ([types.md §5](types.md):
  scalars, `Seed`, `ModelFile`, `File`, lists of those); `Image`, `Mask`, `Latent` and model handles
  cannot be interface inputs (`interface.type`), so an image input is a `File<image/*>` bound to
  `LoadImage.file`. An interface input *binds* to one or more node inputs whose constants it
  overrides; the graph stays runnable on its own.
- **`banks`** (optional) carries the wildcard banks a graph references so a recipe is one file:
  `{"<name>": {"entries": ["…", "…"]}}` (embedded) or `{"<name>": {"sha256": "…", "name": "poses.txt",
  "sources": [...]}}` (a reference resolved like a `ModelRef`). `__name__` looks here first, then in the
  wildcard folders (`wildcard_dirs`, then `<data>/wildcards`). Saving a recipe for sharing embeds the banks it uses.
- **`assets`** (optional, since 0.1.5, provisional): what "@name" means in this workflow's texts and Asset nodes:
  `{"mira": {"id": "as_…", "version": 3, "kind": "character", "files": [{"label": "face", "kind": "picture", "sha256": "…"}]}}`. The text itself stays
  as written. **Only a name in this table is an asset**: any other "@word" is text, whatever the library of the computer holds, so a workflow saved before
  0.1.5 means what it meant. A name gets in by the edit that writes it: the engine compares the texts before and after, and a new "@word"
  the library knows is bound in the same undo step (the app, `edit_graph`, a paste; for one run `--set` and `--input`); the same word in a text
  that stood there before is then marked as text (`\@mira`). `bind_asset {name, id, version}` takes another version, `unbind_asset {name}` makes
  it text. One workflow holds one version of an asset. A name nothing uses leaves the table on save. `called`, `description`, `loras` and the
  files' `path` are there only when the workflow brings the asset along (bundles, below). Graft 0.1.4 keeps the table and reads "@mira" as text.
- **`layout`** is per scope (`"root"` or a subgraph id) and is ignored by validation, compile, cache
  keys and graph identity. Coordinates are graph units (logical pixels at zoom 1 with the default rem
  size). Reroutes are layout only: a link is identified by its destination port and `routes` lists the
  reroute dots its wire passes through, so a reroute can never change semantics and agents may ignore
  them. A node's layout may carry `width` and `height` (graph units, positive; a card resized by hand:
  every node keeps a `width`, only nodes that show media in their body (previews, Save Image, compares,
  loaders with an inline preview) keep a `height`, other cards follow their content; a card is never
  smaller than its content, and no size means the default), `collapsed`, `color` (a label-colour token such as `label3`, or
  `#RRGGBB`; tints the card) and `locked` (the node refuses moves and deletes until unlocked,
  [core-api.md §2](core-api.md)); the engine ignores all three. The root scope may carry `run_count` (1 to 9999;
  absent means 1): how many runs the app's Run button queues for this document (`set_run_count`). Locks written by interim builds into
  `meta.locked_nodes` (`{"<scope>": [node ids]}`) move into `locked` when the document is opened
  (`graft_graph::migrate_layout`, document marked dirty). Frames are visual boxes (title, label colour token, rectangle, and `locked`, written only
  when true: a locked frame does not move or resize; membership by containment when dragged) and
  `mode` (`active` | `bypass` | `mute`, written only when not active). A frame's mode applies to the
  nodes it holds: a node belongs to every frame whose rectangle holds its position (the top-left
  corner), innermost (smallest) first, and the innermost frame that is not active sets its mode, overriding
  the node's own (computed by the compiler, the validator and the editor; never stored on the nodes).
  Sticky notes (`notes`: `sn_*` id → `rect`, Markdown `text`, label-colour token `color`; written only when the scope has any)
  are text boxes on the canvas, saved with the workflow and ignored by the engine and the validator; edited by `add_note`,
  `update_note` and `remove_notes`.
  Functional grouping is a subgraph.
- **Portable inputs** (Linux ↔ Windows unchanged). `File` constants in a saved document are relative to
  the document's folder, with `/` separators and their `sha256`; an absolute path exists only in
  memory (a file just picked in an unsaved document). Saving makes every input portable as one
  "Collect input files" edit (origin `system`): a file inside the document's folder is stored by its
  relative path, any other file is copied into the content-addressed store next to the document,
  `inputs/<first 16 hex digits of its sha256>/<file name>` (one copy however often it is used; two
  files of one name never collide). Paths keep their case and are compared as strings, never by OS
  case rules; a `\` written by an older Windows build is read as `/`. The workflow and manifest that
  go into a file a run saves name a file that is not relative by its name and `sha256` only, and a
  folder or a text inside the home folder by its last part. Graft's own records keep the paths:
  opening the picture on the computer that made it, also after moving it, has them again; anywhere
  else the input is `file.missing`. On open, paths resolve against
  the document's folder (documents without a folder: the engine's `<data>/inputs`). A file that cannot
  be found is `file.missing` (warning, hint "Locate the file"; its `fix` points the input at a copy
  found in the input store by hash or by name); a file whose content no longer matches its `sha256` is
  `file.hash_changed`. Locate (`EngineApi::locate_file`) points the input at a picked file, copied
  into the store at once when the document has a folder. Models are never copied: they stay
  `ModelRef` hash references. A folder a node reads (a `folder` widget on a node that is not an output
  node, such as Load images from folder) follows the same rule: a relative one is inside the document's
  folder (without one: `<data>/inputs`), and the engine gives the node the full path; `graft run`
  reads it next to the graph file, and one given with `--set` from where the command runs.
  A workflow that came from elsewhere (core-api.md, "Workflows from elsewhere") reads only inside the
  document's folder, links followed: any other file or folder is `file.missing`, is not looked at on
  the disk, and is neither copied by Save nor packed by Export until Locate or an edit names it. So is a
  file inside the folder that names one outside: the maps of a material, the buffers and pictures of a
  glTF or GLB, the material files of an OBJ and their pictures.
- **Workflow bundles** ("Export workflow", `EngineApi::export_workflow`, CLI `graft graph export`):
  the document plus every input file, as a `.zip` (conventionally `<name>.graft.zip`) or a new folder,
  laid out exactly like a saved document folder: `workflow.graft` and `inputs/<hash>/<name>`. The
  document records its plugins (`requires.plugins`, with commits). With "vendor plugin sources"
  (`ExportOptions.vendor_plugins`, `graft graph export --vendor-plugins`, File > Export Workflow with
  Plugin Sources) the bundle also carries `plugins/<host>/<path>@<commit>/…`, the repository files of
  every pinned git plugin. Opening it leaves them where they are; an install uses one whose content hash matches the pin
  only when the repository cannot be reached and the user says yes (core-api.md §7a, Bundles).
  **Assets** (`ExportOptions.assets`): `true` puts the files of the named versions into `inputs/<hash>/<asset>-<label>.<ending>` and their `path`,
  `called`, `description` and LoRAs (name, hash and source, never the file) into the table, and the workflow runs from those copies on a computer that has
  none of them. `false` leaves name, id, version, type, labels and hashes. Without either a workflow with assets is not exported, and the
  message names both. Saving such a workflow in another folder takes its copies along.
  Export refuses a document with a missing input (`file.missing`); a zip is written under a
  temporary name and renamed. Opening a bundle (`import_workflow`, or `open_document` on a `.zip`)
  unpacks a zip into a new folder next to it (or a chosen one) and opens it; a folder bundle opens in
  place. Unpacking accepts only `workflow.graft`, `inputs/…` and `plugins/…` entries with portable names
  (no absolute paths, no `..`), at most 100,000 entries and 64 GiB, and checks this before writing.
  Model files are never bundled.
- **Unknown fields** are preserved on load and save everywhere in a document, also inside a recipe field (the input, its constraints and its
  widget) and a model's source. A recipe field with a widget this Graft does not know opens with the default control of its type; the
  widget stays in the file until another one is chosen.
- **Recovery.** The engine writes a copy of every document with unsaved changes to
  `<data>/recovery/<doc id>.recovery.json` (format `graft.recovery`: `graft`, the version that wrote it, title, path and the
  `graph`) every `[recovery] interval_secs` and at shutdown, and removes it on save, close or Discard. What is there when the app
  starts is unsaved work: it opens again, migrated like any document. Files without `graft` are from an alpha, which left them behind
  for other reasons too: the ones of a session that crashed open, the others become `<doc id>.recovery.old.json`. Those, and
  files that cannot be read, are removed after 30 days. When the folder cannot be written as the window closes a document, the copy lies beside the workflow as `.<file name>.graft-recovery` until the next start takes it in.

## 3. Subgraphs (functions)

A subgraph has a typed interface (`inputs`: `InterfacePort`, `outputs`: name + type + `from`) and its
own nodes; inside, `$in:<name>` refers to an input. A node of type `@sub/<id>` calls it with ordinary
typed ports. Plugins ship subgraph-implemented node types the same way (`FaceDetailer`); the compiler
inlines both, and "Unpack Subgraph" in the UI copies the body into the document. Recursion is forbidden.

An input of a call may stay unset when it has a `default` or when every inner port it feeds is optional. An output
without `from` is a socket nothing is wired to yet: it is an error (`nothing is connected to the output …`) only when
something reads it. An output may come straight from an input (`$in:<name>`).

A plugin's subgraph node is a whole graph document: its root `interface` inputs are the node's inputs (an
input binds the inner node inputs it overrides; a declared `default` applies when the caller leaves the
input unset, otherwise the inner node keeps its own value), its interface outputs are the node's outputs,
and interface input types may be any type (`Image`, `Model<A>`), since such a document is only called,
never run on its own. An input without a `default` whose bound inner ports are all optional is an optional
port of the node (`FaceDetailer.sam`, `negative`). Inside, `$in` is not used.

## 4. Structured control flow (`graft.flow@1.0`, Rust)

Bodies are subgraphs referenced from `props` (`body`, `then`, `else`). Each node's ports derive from the
body interface (`ports_from` in its spec, derived by `graft_graph::flow_ports`), so the UI and type
checker see ordinary typed ports.

| Node | props | ports | semantics |
|---|---|---|---|
| `Map` | `body`, `over: [port…]` | `continue_on_error: Bool` (default off) + body inputs, `over` ports become `List<T>`; outputs `List<U>` | runs the body per element (zip, length-1 broadcast); elements are independent tasks. With `continue_on_error` a failed element is logged and left out of the result lists and the others finish; cancellation still stops the Map |
| `Loop` | `body` | `count: Int` + body inputs; body ports named `state_*` are carried (output `state_x` feeds input `state_x` of the next iteration); outputs `collect_*` are gathered | sequential fold; outputs the final `state_*` and `List<…>` of each `collect_*` |
| `If` | `then`, `else` | `cond: Bool` + the shared interface of both bodies | only the chosen body and its exclusive upstream are evaluated |
| `Retry` | `body`, `on_exhausted: fail \| last` | `max_attempts: Int`, `seed: Seed` + body inputs; the body has inputs `attempt: Int`, `seed: Seed` and output `accept: Bool` | attempt k runs with seed + k; stops at the first `accept = true`; outputs the accepted attempt's outputs plus `attempts: Int`; side-effect nodes in the body run only for the accepted attempt ([core-api.md §8](core-api.md)) |

Generate → check → retry: body = sampler chain + a scoring chain (e.g. `Detect → SplitDetections →
ListLength → Compare`) feeding `accept`. `Switch` (std) selects between values and evaluates only the
selected input (lazy ports); `If` is for whole sub-computations. A list fed into a single-value port is
mapped implicitly without a `Map` node.

## 5. Output manifests and PNG embedding

Every run that saves something has a manifest (`RunManifest` in `crates/graft-engine`):
resolved graph (interface overrides applied, every seed fixed, one that a call gives to its subgraph at the call), seeds by node path, model references
(name + hash, never absolute paths), plugin versions with manifest and code hashes, worker environment
(Python, torch, device model, lock hash), output file hashes, timings and cache hit counts.

Where it is written (since 0.1.6; before, always beside each output):

- In Graft's data folder, always: `<data>/output-records/`, once per run, compressed, for all outputs of the run and with the
  size, time and sha256 of each file ([core-api.md §9](core-api.md)).
- Beside each saved output as `<file>.graft-manifest.json`, as plain JSON, only when the user turned it on: `[outputs]
  details_file = true` in the config file, Preferences > General > Save a details file beside each output, or `graft storage
  details-files on`. It is off unless they did, also after an update. The change holds from the next run on. A preview has it beside it
  in the session folder either way.
- In the PNG itself, always (below).

Who wants to know what made a file reads the manifest beside it, then Graft's record of the file, then what the PNG holds
(`graft_engine::records::details` does this). `OutputRecord.manifest` names a plain JSON file that is there once the run has ended.
A manifest beside a file that was written again since, with other content, is not about that file.

`SaveImage`
writes two compressed iTXt chunks into PNGs: `graft.manifest` and `graft.graph`; when the job ends the
engine replaces them with the finished manifest (outputs, timings; core-api.md §9). Dropping a PNG on the
app (or `DocSource::Png`, or `graft graph from-png`) opens the embedded graph as a new document that
reproduces the image.
