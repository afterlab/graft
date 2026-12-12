# Contract: Rust node catalog (`leaxer.std`, `leaxer.flow`)

Owner: core lane (code: `crates/leaxer-std`, `leaxer_std::std_manifest()`, `leaxer_std::flow_manifest()`).
The Python node packs are in [node-catalog.md](node-catalog.md) (nodes lane). Traces to R§4 (primitive
and control nodes run in Rust, in-process, foldable) and R§7 (Rust primitives).

The compiled-in manifests are the final word on defaults and constraints; this catalog fixes the node
set, port names and types. Type ids are `leaxer.std@1.0/…` and `leaxer.flow@1.0/…`. `T` is a whole-type
variable (`TypeParamKind::Type`), optionally bounded by `one_of` ([types.md §3](types.md)).

| node | inputs | outputs | notes |
|---|---|---|---|
| std/Int, Float, String, Bool | `value` (const, widget per type) | `value` | pure, folded |
| std/Seed | `seed: Seed` (seed widget: fixed/random/increment + value) | `seed: Seed` | resolved by the compiler, recorded |
| std/StringTemplate | `template: String`, `values: String…` (variadic), `names: String` (optional) | `text: String` | `{0}`, `{1}` (the instance `values.N`) or `{label}` placeholders; `names` is a comma-separated list giving `values.0`, `values.1`… their labels (`subject,color`); `{{` and `}}` write braces; an unknown placeholder or an unset value is an error |
| std/StringConcat | `parts: String…`, `separator` | `text` | |
| std/Wildcard | `text: String` (`{a\|b\|c}` alternatives, `__bank__` references), `seed: Seed` | `text: String` | see "Wildcard engine" |
| std/RandomChoice | `bank: String` (multiline, optional), `bank_file: File<text/plain>` (optional), `seed: Seed`, `count: Int` (1–1024), `unique: Bool` | `choice: String`, `choices: List<String>` | two ports, one type each: entries = `bank` parsed with the bank syntax, followed by the entries of `bank_file`; at least one must be set (`require_any`: one `input.required` naming both); entries are returned as written (not wildcard-expanded); `choice` is the first of `choices`; `unique` draws without replacement and needs `count` ≤ entries; one ChaCha8 stream keyed by (seed, node path) |
| std/Switch | `index: Int`, `values: T…` (variadic, lazy) | `value: T` | selects the instance `values.<index>`; only that input is evaluated (the compiler prunes the rest when `index` is constant); an index that selects no instance is an error |
| std/Math | `op: add sub mul div pow min max mod abs floor ceil round`, `a: Float`, `b: Float` | `float: Float`, `int: Int` | `abs`, `floor`, `ceil`, `round` read only `a`; `int` is `float` truncated toward zero; `mod` takes the sign of `b`; `round` rounds halves away from zero; division or `mod` by zero, a non-finite result and an `int` that does not fit are errors |
| std/Compare | `op: eq ne lt le gt ge`, `a: T`, `b: T` | `result: Bool` | `type_params: [{name: "T", kind: {type: {one_of: ["Int", "Float", "String"]}}}]`; both inputs unify on `T` (an `Int` meets a `Float` through `IntToFloat` once `T = Float`); strings compare by Unicode code points; `lt`…`ge` on strings are lexicographic |
| std/MakeList | `items: T…` | `list: List<T>` | |
| std/ListIndex | `list: List<T>`, `index: Int` (negative from end) | `item: T` | an index outside the list is an error |
| std/ListLength | `list: List<T>` | `length: Int` | |
| std/PreviewText | `text: String` | `file: File<text/plain>` | output node (not pure): writes the text as UTF-8 to the session temp folder (`std-previews/text-<hash>.txt`), shown inline and in Outputs; graphs of primitives preview without starting Python |
| std/PreviewAny | `value: T` (any type) | `file: File<application/vnd.leaxer.value+json>` | output node: a value summary ([control-media.md §5.3](control-media.md) on lane control): `{format: "leaxer.value", version: 1, type, summary, value, meta, truncated}`; `value` for constants up to 64 KiB (longer: first items or the start of a string, `truncated: true`); `meta` is the `ValueMeta` JSON of a worker value (shapes, arch, model summary) read from its descriptor, so the value never comes to the host |
| flow/Map, Loop, If, Retry | [graph-format.md §4](graph-format.md) | same | regions; manifest nodes with `ports_from`, executed by the engine |

Lists, `Switch` and `ListIndex` route values without reading them, so they accept worker handles
(`Model`, `Image`…) at run time; only constants fold.

## Wildcard engine (`Wildcard`, `leaxer_std::expand_wildcards`)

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
content hash being a warning), then `<folder>/<name>.txt` in the configured wildcard folders, first
folder first (`animals/cats` is `animals/cats.txt`).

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
- `StdFolder::new(BankSource)` implements `leaxer_compile::Folder` with the same code the engine runs:
  build one per compile from the document's `banks` and the configured wildcard folders
  (`BankSource::new(dirs).with_document(&doc.banks).with_input_dir(..)`).
