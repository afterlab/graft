# Contract: Rust node catalog (`graft.std`, `graft.flow`)

Code: `crates/graft-std`, `graft_std::std_manifest()`, `graft_std::flow_manifest()`.
The Python node packs are in [node-catalog.md](node-catalog.md).

The compiled-in manifests are the final word on defaults and constraints; this catalog fixes the node
set, port names and types. Type ids are `graft.std@1.0/…` and `graft.flow@1.0/…`. `T` is a whole-type
variable (`TypeParamKind::Type`), optionally bounded by `one_of` ([types.md §3](types.md)).

| node | inputs | outputs | notes |
|---|---|---|---|
| std/Int, Float, String, Bool | `value` (const, widget per type) | `value` | pure, folded |
| std/Asset | `asset: String` (a name of the workflow's `assets` table), `picture`, `video`, `sound`, `text`, `file: String` (a label; empty: the first one) | `picture: Image`, `video: Video`, `sound: Audio`, `text: String`, `file: File<*/*>`, `asset: Opaque<graft.asset>` | category `utils/assets`; provisional. The compiler puts ordinary loaders in its place ([core-api.md §11](core-api.md)), so it never runs and has no cache key; `asset` goes into a node that takes a whole asset (MiniMax H3 references of an asset) |
| std/Seed | `seed: Seed` (seed widget: fixed/random/increment + value) | `seed: Seed` | resolved by the compiler, recorded |
| std/StringTemplate | `template: String`, `values: String…` (variadic), `names: String` (optional) | `text: String` | `{0}`, `{1}` (the instance `values.N`) or `{label}` placeholders; `names` is a comma-separated list giving `values.0`, `values.1`… their labels (`subject,color`); `{{` and `}}` write braces; an unknown placeholder, or a placeholder whose value is empty, is an error |
| std/StringConcat | `parts: String…` (variadic, at least 1), `separator` | `text` | empty parts are left out |
| std/Wildcard | `text: String` (`{a\|b\|c}` alternatives, `__bank__` references), `seed: Seed` | `text: String` | see "Wildcard engine" |
| std/RandomChoice | `bank: String` (multiline, optional), `bank_file: File<text/plain>` (optional), `seed: Seed`, `count: Int` (1–1024), `unique: Bool` | `choice: String`, `choices: List<String>` | two ports, one type each: entries = `bank` parsed with the bank syntax, followed by the entries of `bank_file`; at least one must be set (`require_any`: one `input.required` naming both); entries are returned as written (not wildcard-expanded); `choice` is the first of `choices`; `unique` draws without replacement and needs `count` ≤ entries; one ChaCha8 stream keyed by (seed, node path) |
| std/Switch | `index: Int`, `values: T…` (variadic, lazy) | `value: T` | selects the instance `values.<index>`; only that input is evaluated (the compiler prunes the rest when `index` is constant); an index that selects no instance, or an empty one, is an error |
| std/Set | `name: String` (constant), `value: T` | — | names the value on `value` for the Gets of the same name in the same scope (the graph, or one subgraph; names never cross a subgraph boundary); virtual: the compiler replaces each Get with a direct link from what feeds the Set, so no node runs and the plan equals the wired graph's. A muted Set mutes its Gets; bypass changes nothing. Errors: `named.name` (empty or linked name), `named.duplicate` (two Sets of one name in a scope), `graph.cycle` (a Set fed by its own Get) |
| std/Get | `name: String` (constant) | `value: T` | the value of the Set with this name in the same scope, with its type; `named.missing` when no Set gives the name |
| std/Math | `op: add sub mul div pow min max mod abs floor ceil round sin cos tan atan2 sqrt log log2 log10 hypot sign`, `a: Float`, `b: Float` | `float: Float`, `int: Int` | `abs`, `floor`, `ceil`, `round`, `sign`, `sin`, `cos`, `tan` (radians), `sqrt`, `log` (natural), `log2`, `log10` read only `a`; `atan2` is atan2(a, b); `sqrt` of a negative number and `log` of a number not above zero are errors; `int` is `float` truncated toward zero; `mod` takes the sign of `b`; `round` rounds halves away from zero; division or `mod` by zero, a non-finite result and an `int` that does not fit are errors |
| std/Clamp | `value: Float`, `min: Float` (0), `max: Float` (1) | `float: Float`, `int: Int` | category `utils/math`; `min` above `max` is an error |
| std/And, Or | `values: Bool…` (variadic, at least 2) | `result: Bool` | empty values are left out |
| std/Not | `value: Bool` | `result: Bool` | |
| std/Xor | `a: Bool`, `b: Bool` | `result: Bool` | |
| std/StringReplace | `text`, `pattern`, `replacement: String`, `regex: Bool` (false), `ignore_case: Bool` (advanced), `count: Int` (0 = all) | `text: String` | category `text/transform`; literal by default; with `regex` the pattern is a Rust `regex` expression and the replacement reads `$1` / `${name}`; an empty pattern or an invalid regular expression is an error naming the problem |
| std/RegexMatch | `text`, `pattern: String`, `ignore_case: Bool` | `matched: Bool`, `groups: List<String>` | `groups`: the whole first match, then each capture group (empty for a group that did not take part); empty when nothing matches |
| std/RegexExtract | `text`, `pattern: String`, `ignore_case: Bool`, `group: Int` (0 = whole match) | `first: String`, `found: Bool`, `matches: List<String>` | `group` beyond the pattern's capture groups is an error |
| std/Trim | `text: String`, `mode: both start end`, `chars: String` (optional) | `text: String` | whitespace, or every character listed in `chars` |
| std/Split | `text`, `separator: String` (","), `trim: Bool`, `skip_empty: Bool` | `list: List<String>` | an empty separator is an error |
| std/Join | `list: List<String>`, `separator: String` | `text: String` | |
| std/Case | `text: String`, `mode: lower upper title sentence` | `text: String` | |
| std/PathJoin | `parts: String…` | `path: String` | category `utils/path`; paths are plain text: `\` reads as `/`, the result uses `/`, an absolute part (`/x`, `C:/x`) starts over |
| std/PathStem, PathName, PathParent, PathExtension | `path: String` | `text: String` | the file name without its last extension, with it, the folder part, the last extension without the dot; empty when there is none |
| std/Compare | `op: eq ne lt le gt ge`, `a: T`, `b: T` | `result: Bool` | `type_params: [{name: "T", kind: {type: {one_of: ["Int", "Float", "String"]}}}]`; both inputs unify on `T` (an `Int` meets a `Float` through `IntToFloat` once `T = Float`); strings compare by Unicode code points; `lt`…`ge` on strings are lexicographic |
| std/MakeList | `items: T…` | `list: List<T>` | |
| std/ListIndex | `list: List<T>`, `index: Int` (negative from end) | `item: T` | an index outside the list is an error |
| std/ListLength | `list: List<T>` | `length: Int` | |
| std/PreviewText | `text: String` | `file: File<text/plain>` | output node (not pure): writes the text as UTF-8 to the job's session folder (`text-<hash>.txt`), shown inline and in Outputs, and carried in the output record (`OutputRecord.text`, up to 64 KiB) for the CLI and MCP; graphs of primitives preview without starting Python |
| std/SvgToPng | `file: File<image/svg+xml>`, `width: Int` (0), `height: Int` (0), `background: String` ("") | `image: File<image/png>` | category `image/io`; draws the file with resvg into the job's session folder, for the picture nodes; width and height 0 take the drawing's size, one of them keeps its shape, both centre it; `background` is `#RGB`, `#RRGGBB` or `#RRGGBBAA`, empty keeps it transparent. Scripts are not run and nothing outside the file is read; a file over 16 MB, 100,000 elements or 128 deep, a drawing whose parts refer to one another more than 512 deep or in a loop, one that would take more than about 2 minutes to draw, or a picture over 16,384 a side or 64 megapixels, is refused (control-media.md §10) |
| std/PreviewAny | `value: T` (any type) | `file: File<application/vnd.graft.value+json>` | output node: a value summary ([control-media.md §5.3](control-media.md)): `{format: "graft.value", version: 1, type, summary, value, meta, truncated}`; `value` for constants up to 64 KiB (longer: first items or the start of a string, `truncated: true`); `meta` is the `ValueMeta` JSON of a worker value (shapes, arch, model summary) read from its descriptor, so the value never comes to the host |
| std/FreeVRAM | `value: T` (link only), `mode: offload unload trim` (default `offload`), `target_free_gb: Float` (default 8, advanced; `trim` only) | `value: T` | category `utils/memory`; cache `passthrough` (runs every time it is reached, never cached, and the nodes downstream keep their cache keys). The engine waits for the GPU lease, sends `free_vram` to every live worker (worker-protocol.md §7: models in use or kept loaded stay; then the CUDA and pinned host caches are emptied) and passes `value` on. The log line names the mode, the VRAM freed (the sizes of the models that moved, in decimal units), VRAM free before and after, and the models that moved; the same goes to `JobSnapshot.info[node]` (`{kind: "free_vram", mode, freed_bytes, vram_free_before, vram_free_bytes, vram_total_bytes, moved}`) for the node's hover card. Wire it between stages ("decode the FLUX image → Free VRAM → SDXL VAE encode") |
| std/UnloadModel | `trigger: T` (link only), `model`, `clip`, `vae`, `other` (optional model handles, link only) | `trigger: T` | category `utils/memory`; output node; cache `passthrough`. Waits until every other node of its body that uses the wired models (directly or through nodes that pass a model on, such as a LoRA loader) has finished, then unloads exactly those models from their workers (kept-loaded ones too: an explicit request) and passes `trigger` on; run info `{kind: "unload_model", unloaded, vram_free_bytes}` |
| std/Pick | `images: Image` (link only), `pick: String` (default empty: candidate numbers, 1 = the first: `3`, `2, 5`, `1-3`) | `image: Image`, `candidates: List<File<image/png>>` | category `utils/flow`; output node. The engine reads the batch on the host (exported from its worker), writes every frame as a preview PNG in the job's session folder (`pick-<node>-NN.png`, shown on the card) and records them. With `pick` empty the run stops there: Pick and the nodes that read it are skipped (not failed), the rest of the graph finishes; run info `{kind: "pick", waiting: true, candidates}`. With numbers, `image` is the picked frames in that order as one batch; running again after picking reuses the cached upstream (no engine suspend). A number outside the batch is `invalid_input` |
| std/Remesh | `mesh: Opaque<graft.mesh3d.mesh>` (optional, link only), `file: File<model/*>` (optional; one of the two), `output: quads quad-dominant triangles` (quads), `target: vertices faces "edge length"` (vertices), `count: Int` (0 = a sixteenth of the input's vertices), `edge_length: Float` (0), `crease_angle: Float` (0 = off), `align_to_boundaries: Bool` (false), `carry_colours: Bool` (false), `save: Bool` (true), `filename_prefix: String` ("remesh"), advanced: `folder`, `smoothness: extrinsic intrinsic`, `smooth_iterations: Int` (2), `min_part_area: Float` (1e-5), `deterministic: Bool` (false), `seed: Int` (0) | `mesh: Opaque<graft.mesh3d.mesh>`, `glb: File<model/gltf-binary>`, `obj: File<model/obj>`, `vertices: Int`, `faces: Int` | category `3d/mesh`; output node. Instant Meshes in Rust (`crates/graft-mesh`), run by the engine on the processor with progress and Cancel; a file needs no worker. The input is welded and cleaned, each piece remeshed on its own. The `mesh` value is a host bundle (`vertices`, `faces` as triangles, `polygons`: the polygon of each triangle, `colors` when carried) in the input's own up axis, without UVs; the files are y-up, `<prefix>_NNNNN.glb` and `.obj` in the outputs folder (`save` off: in the job's session folder), the OBJ with polygon faces, the GLB with `FB_ngon_encoding`. A target above 4,000,000 faces is `invalid_input` |
| std/Variable | `name: String` (constant) | `text: String`, `secret: Opaque<graft.secret>` | category `publish`; not pure, cache `none`; implemented by the app (`graft-publish`, entry `publish.variable`), which installs the variables store (`graft_core::Variables`): a plain variable fills `text` (`secret` null), a secret fills `secret` with its **name** (`text` null); an unknown name is `invalid_input` "NAME is not set. Add it in Preferences > Variables." (`graft_publish::not_set_name` reads the name back). The system environment is never read. `Opaque<graft.secret>` (declared in the manifest's `opaque_types`) fits only an input of that type: no type variable binds it ([types.md §3](types.md)) |
| std/HttpRequest | `url`, `path`, `method: GET POST PUT PATCH DELETE` (POST), `auth: none bearer header basic`, `key: Opaque<graft.secret>` (optional, link only), `auth_header`, `user`, `file: File<*/*>` (optional), `file_field` ("file"), `fields: String` (JSON rows `{name, value, kind: text yes-no list}`), `values: String…` (variadic, the rows' `{N}`), `body: form json text none` (form), `template`, `headers` (advanced, `Name: value` lines), `timeout: Int` (60 s, advanced), `strip_metadata: Bool` (true), `on_error: stop continue` | `ok: Bool`, `status: Int`, `text: String`, `file: File<*/*>` | category `publish`; output node, cache `none`, effect `{kind: network, requires_approval: true}`; app-implemented (`publish.http_request`). Messages name an address by scheme, host, port and path, never with its user, password or query (since 0.1.7). Strip metadata ends a JPEG at its end mark. Before sending: the address parses (http, https), every secret's host is in its "Only send to" (else refused, nothing sent), the body builds. Form: rows in order, then the file part (`Content-Type` by extension), CRLF, Content-Length known (files over 64 MiB go through a temporary file). List rows are compact JSON (`["a","b"]`), yes-no rows `true`/`false`. JSON: the template with `{row}` places replaced by JSON values (a quoted place too), or an object of the rows. No redirects followed (a 3xx is not ok). Retries: no connection (2 more, 2 s and 4 s) and 429 (3 more, Retry-After seconds, at most 15 min, shown as the node's activity, cancellable); never after a timeout. A secret's value (and basic sign-in's Base64 pair) in an answer or error reads `[NAME]`. `ok = false` with `continue` is not recorded in the effects ledger |
| std/JsonValue | `text: String`, `path: String` | `text: String`, `found: Bool` | category `publish`; pure, folded; dotted path of keys and list positions; strings as they are, other values as compact JSON; text that is not JSON is an error |
| std/UploadObjectStorage | `endpoint`, `region` ("auto"), `bucket`, `access_key`, `secret_key: Opaque<graft.secret>` (link only), `file: File<*/*>`, `name` ("{date}/{filename}"; also `{stem}`, `{ext}`), `public_url`, `replace: Bool` (false), `strip_metadata: Bool` (true) | `address: String`, `key: String` | category `publish`; output node, cache `none`, effect `network`; app-implemented (`publish.object_upload`). Both keys' sites must hold the endpoint's host. One PUT `<endpoint>/<bucket>/<key>` (path style, key URI-encoded per segment), AWS Signature V4 (`host;x-amz-content-sha256;x-amz-date;content-type`, the payload's SHA-256), no ACL header, at most 5 GiB, the file streamed (a stripped picture from memory). Without `replace` a HEAD finds a free name: `name-2.ext`, `-3` …; with it, no HEAD. Connection failures, timeouts and 5xx are tried 3 times with the same name and bytes. `address` is the object under `public_url`, or under the endpoint without it; a user, a password and a query of either are left out, and no request names them |
| flow/Map, Loop, If, Retry | [graph-format.md §4](graph-format.md) | same | regions; manifest nodes with `ports_from`, executed by the engine |

Lists, `Switch` and `ListIndex` route values without reading them, so they accept worker handles
(`Model`, `Image`…) at run time; only constants fold. FreeVRAM, UnloadModel, Pick and Remesh have entries in the `graft.std`
manifest (`std.free_vram`, `std.unload_model`, `std.pick`, `std.remesh`) but no `graft_std::node` implementation: the engine runs them itself
because they read values from the worker pool or talk to it.

**Loader residency.** A worker loader with a `residency` input (python-sdk.md §1) set to `unload_after_use` has its
models unloaded by the engine once the last node of the body that uses them has finished, also when the loader itself
was a cache hit.

## Wildcard engine (`Wildcard`, `graft_std::expand_wildcards`)

- `{a|b|c}` picks one alternative; alternatives may be empty and may nest (`{a|{b|c}}`); an unclosed `{` is an error.
- `__name__` picks an entry of the bank `name` (letters, digits, `_`, `-`, `.`, `/`; a name ends at the first
  `__`). A `__` that does not close a valid name stays literal text; a bank that no source has is an error.
- A picked alternative or entry is expanded again, so banks use `{a|b}` and other banks. Nesting is
  limited to 8 levels (braces inside braces, bank inside bank); a self-referencing bank ends in an
  error. At most 4096 draws and 1 MiB of output per node.
- `\{ \} \| \_ \\` write the character itself (`snake\_\_case` keeps its underscores).
- Randomness: draw number *k* of a node (counted in reading order, outer text before the entry it
  picked, left to right) uses its own ChaCha8 stream keyed by SHA-256 of (seed, node path, *k*); the
  index is drawn by rejection sampling, so results do not depend on a library's sampling algorithm. The
  same seed and node path give the same text on every machine; another node path or seed gives another.
- Folding sees resolved seeds: a graph of constants compiles to its final text for the run's seeds, and
  the folded text is what the cache keys of downstream nodes see.

### Banks

Sources, in order: the document's `banks` section ([graph-format.md §2](graph-format.md); embedded
entries as written, or a referenced file looked up by its `name` in the wildcard folders, a changed
content hash being a `bank.hash_changed` warning in `validate` and `run`), then `<folder>/<name>.txt` in the wildcard folders (the configured `wildcard_dirs`, then
`<data>/wildcards`), first folder first (`animals/cats` is `animals/cats.txt`).

Bank syntax (files, `RandomChoice.bank`, `RandomChoice.bank_file`):

- a line starting with `#` is a comment (`\#` starts a line with a literal `#`); text is UTF-8;
- without a line that is exactly `---`, every non-empty line is one entry;
- with one, blocks between `---` lines are the entries and an entry may span lines (inner line breaks and
  indentation are kept, blank lines around it dropped).

Safety: bank names are relative paths without `..` or hidden parts; a file is read only if it stays
inside its folder after symlinks are resolved, is a regular file and is at most 8 MiB; `bank_file`
resolves relative to the document's input folder (absolute paths as given). Errors name the bank, never
the folder.

## Code

- `std_manifest()`, `flow_manifest()`: the manifests (`manifest_hash` is the SHA-256 of the canonical JSON of
  the nodes; built-in plugins have no environment).
- `node(entry)` gives the `RustNode` of a manifest entry id (`std.int`, `std.wildcard`…); `flow.*` entries
  have none (the engine's regions run them). `RustCtx` carries the node path and a `BankSource`.
- `StdFolder::new(BankSource)` implements `graft_compile::Folder` with the same code the engine runs:
  build one per compile from the document's `banks` and the configured wildcard folders
  (`BankSource::new(dirs).with_document(&doc.banks).with_input_dir(..)`).
