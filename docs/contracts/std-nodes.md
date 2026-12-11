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
| std/StringTemplate | `template: String`, `values: String…` (variadic) | `text: String` | `{0}`, `{1}` or `{label}` placeholders |
| std/StringConcat | `parts: String…`, `separator` | `text` | |
| std/Wildcard | `text: String` (`{a\|b\|c}` alternatives, `__bank__` references), `seed: Seed` | `text: String` | banks = the document's `banks` section ([graph-format.md §2](graph-format.md)), then `.txt` files (one entry per line, `#` comments, multi-line entries separated by `---`) in configured wildcard folders; choice via ChaCha8 seeded from `(seed, node path, occurrence)`; recursive up to depth 8 |
| std/RandomChoice | `bank: String` (multiline, optional), `bank_file: File<text/plain>` (optional), `seed: Seed`, `count: Int`, `unique: Bool` | `choice: String`, `choices: List<String>` | two ports, one type each: entries = `bank` parsed with the bank syntax, followed by the entries of `bank_file`; at least one must be set (`input.required` names both) |
| std/Switch | `index: Int`, `values: T…` (variadic, lazy) | `value: T` | only the selected input is evaluated |
| std/Math | `op: add sub mul div pow min max mod abs floor ceil round`, `a: Float`, `b: Float` | `float: Float`, `int: Int` | |
| std/Compare | `op: eq ne lt le gt ge`, `a: T`, `b: T` | `result: Bool` | `type_params: [{name: "T", kind: {type: {one_of: ["Int", "Float", "String"]}}}]`; both inputs unify on `T` (an `Int` meets a `Float` through `IntToFloat` once `T = Float`); strings compare by Unicode code points; `lt`…`ge` on strings are lexicographic |
| std/MakeList | `items: T…` | `list: List<T>` | |
| std/ListIndex | `list: List<T>`, `index: Int` (negative from end) | `item: T` | |
| std/ListLength | `list: List<T>` | `length: Int` | |
| flow/Map, Loop, If, Retry | [graph-format.md §4](graph-format.md) | same | regions |
