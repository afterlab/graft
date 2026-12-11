# Lane workers — notes

Owned by the workers lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## W1: protocol codegen and SDK completion

Built
- `cargo xtask python-protocol [check]` (`xtask/src/pyproto.rs` plus the fixed runtime template `pyproto_runtime.py`) generates `python/leaxer-worker/src/leaxer_worker/_protocol.py` from the schema the Rust types emit: 69 dataclasses with `from_wire`/`to_wire`, enum literals, internally tagged unions (`decode_host_msg`, `encode_host_msg`, `decode_worker_msg`, `encode_worker_msg`, `message_type`), `ProtocolError`/`UnknownVariant`. Missing fields, wrong types and unknown tags raise readable errors; unknown fields are ignored; enums with an `unknown` member absorb unrecognised strings. `check` fails when the file is stale. The generated file is long (about 1,900 lines) because it is generated; it is not hand-edited.
- `leaxer-protocol`: `BinaryData` schema marker so `serde_bytes` fields are `{"type":"string","format":"binary"}` in `worker.schema.json` (they were arrays of integers) and `bytes` in Python. `worker.schema.json` regenerated with `cargo xtask schema workers`.
- Example `crates/leaxer-protocol/examples/roundtrip.rs` + `roundtrip.py`: Rust writes one frame per host and worker message variant (every value representation and every metadata kind), Python decodes them with the generated module and re-encodes, Rust decodes both files and compares each message as a JSON tree.
- SDK: new `leaxer.opaque_registry` (registration with kind and method validation, duplicate-kind refusal, `to_bundle`/`from_bundle` with bundle validation: named tensors plus plain JSON, no pickle); `manifest.py` (readable errors for a missing `[tool.leaxer]`, atomic deterministic write, `--out`); new `manifest_check.py` behind `python -m leaxer check` (stale manifest including metadata, duplicate node ids and ports, entry resolution and signature against inputs, `resources.models` and `caps_from` naming real inputs, balanced types, opaque classes against `opaque_types`). `examples/sdk_demo.py` shows each.
- Contracts `python-sdk.md` and `worker-protocol.md` updated in the same change.

Evidence (`$LEAXER_EVIDENCE_DIR/W1/`)
- `roundtrip/transcript.txt`: Python decodes 17 host and 19 worker messages and prints their classes; Rust reports every message "equal" and "round trip OK".
- `roundtrip/*.frames`: the four frame files (Rust-written and Python-re-encoded). They are not byte-identical (map key order differs); the decoded msgpack maps are equal, checked separately with Python.
- `python_protocol_check.txt`: the generated module is up to date.
- `worker.schema.snapshot.json`: copy of the committed schema after regeneration.
- `sdk/sdk_demo.txt`: opaque round trip and refusals; manifest build, check ok, stale manifest, bad entry signature, unlisted opaque kind, non-plugin directory.
- `sdk/core.json`: the core pack manifest rebuilt to a scratch path (identical to the committed one); `sdk/rust_check_manifest.txt`: the Rust types parse it.
- `cargo build --workspace` passes.

Deviations
- `_protocol.py` lives under `python/leaxer-worker` (the path the contract names) although W2 owns that package; only this generated file was touched there. `python -m leaxer check` on both shipped plugins passes with warnings: their declared opaque kinds have no registered class yet (nodes lane).
- `opaque` moved from `leaxer.decl` into `leaxer.opaque_registry`; the public `lx.opaque` and `lx.opaque_classes` are unchanged.

Inbox: no open requests addressed to the workers lane.

Open items: W2 should import `leaxer_worker._protocol` in `loop.py` (and may drop dict handling in `io.py`); W4 uses `leaxer.opaque_registry.to_bundle`/`from_bundle` for opaque Export/Import. Rust decoding of Python frames beyond this round trip is exercised only by the example.
