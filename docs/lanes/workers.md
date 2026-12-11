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

## W2: Python worker runtime

Built
- `leaxer_worker` (python/leaxer-worker): `__main__` claims the protocol streams (private duplicates of fd 0 and fd 1; fd 1 → stderr, fd 0 → null device, `sys.stdout = sys.stderr`, `faulthandler` on stderr); `loop` runs a reader thread (ping, cancel, shutdown, EOF, undecodable frames) beside the executor on the main thread; Hello (unprompted) / Init / Ready | InitFailed / Execute / Cancel / Ping / Shutdown / Release / ModelCmd / Query. `io` frames the generated protocol dataclasses (W1's open item: no dict handling left). `plugins` imports each plugin by path via the SDK's `manifest.collect`, refuses a plugin whose manifest hash or name differs, and builds the node table (ids `<plugin>@<version>/<id>`). `values` is the resident value store plus wire translation (inline scalars, `ModelFile` / `File` refs, lists, bytes, resident ids, meta for images, masks, latents, conditioning, models, VAEs, opaque). `context` is the `Context` (progress throttle 30 ms, preview throttle from the task, cancel, `step_callback`, CPU `noise` / `generator`, `temp_path`, `sink`, `emit_file`). `errors` maps exceptions to error kinds; `preview` (latent matrices from `preview_matrices.json`, image downscale), `noise`, `png`, `logs` (python logging → log frames), `system`, `models` (bookkeeping core: pinning, LRU order, `model_state`).
- `fakehost` + `run_node`: a fake host that starts the real worker as a child process (as the Rust supervisor will), prints a transcript, writes previews as PNG, results as JSON, output-node files under `<out>/files`; single node or `--chain` with resident hand-over, `--cancel-after`, `--cancel-grace` (kills like the host), `--ping-every`, `--repeat`, `--manifest-hash`.
- Built-in `leaxer.diag` plugin (python/leaxer-worker/plugins/leaxer-diag, own manifest + uv.lock): Echo, Sleep, PrintSpam (Python and C), Crash (8 modes), Hang, ProgressPreview, NoiseHash, FakeModelLoad, FakeModelUse, SavePng.
- SDK: `lx.ModelLoadError` and `lx.Unsupported` added (errors the worker maps to `model_load` / `unsupported`).
- `examples/protocol_probe.py`: malformed and out-of-order frames, shutdown mid-task, stdin closing while a node ignores cancel.
- Contracts `worker-protocol.md` (runtime behaviour section) and `python-sdk.md` (errors, `step_callback`, `run_node`, diag plugin) updated in the same change. No Rust or schema change.

Evidence (`$LEAXER_EVIDENCE_DIR/W2/<name>/transcript.txt`; all runs on the CPU with `CUDA_VISIBLE_DEVICES` empty, torch from a scratch virtualenv, no GUI involved)
- `echo/`: Int and String round trip with the type variable resolved (`Int`, `String`).
- `sleep/`, `sleep_cancel/`: 10 progress frames and result; cancel sent at 1.81 s is answered by `cancelled` at 1.91 s (one slice).
- `print_spam/`: 20,000 lines from `print`, `sys.stdout.write` and C `puts` (60,000 stderr lines, all captured) followed by an intact `result` and a second task on the same worker.
- `crash_exception|user_error|dependency|out_of_memory/`: `failed` with kinds internal / invalid_input / dependency / out_of_memory (hint, traceback detail). `crash_exit|abort|segfault|sigkill/`: EOF → fake host reports `worker_crashed` with exit code (17, -6, -11, -9) and the last stderr lines (segfault: the faulthandler trace).
- `hang_kill/`: `Hang` ignores cancel; pongs with `busy=1` keep arriving from the reader thread; the host kills after the 2 s grace.
- `progress_preview/`: 60-step run, throttled previews (5 frames at 150 ms) written as `out/preview-1-00N.png` (looked at: noise sharpening into rings), progress, resident `Image` handed to `SavePng` which writes `out/files/savepng_2.png` (looked at: the final ring pattern).
- `noise_run1/`, `noise_run2/`: `ctx.noise(1234, (4,4,128,128))` SHA-256 `90ef0f05…33a0` on both runs. `noise_item2/`: `start_index=2`, batch 1 gives `ecbcbe60…c8c8`, equal to item 2 of the batch (`item_hashes`).
- `model_chain/`: `FakeModelLoad` with load progress, `model_state` listing the 2048 MiB entry, resident `Model<diag>` (meta: arch, name, patches) consumed by `FakeModelUse` (pinned while used).
- `stale_manifest_edited/`: a copied plugin whose declaration changed after the manifest was built: `python -m leaxer check` reports stale, the worker answers `init_failed` (host 7efe4fd96ff7 vs plugin 0c0d055070be) with the rebuild hint. `stale_manifest/`: same through `--manifest-hash`.
- `protocol_probe/`: undecodable `execute` answered with `failed protocol`, unknown type and typeless frames skipped, `execute` before `init` refused, unknown entry → `unsupported`, wrong scalar type → `invalid_input`, pings answered throughout; shutdown mid-task gives `started, cancelled, model_state, bye`; stdin EOF exits in 0.2 s, and in 2.0 s while a node ignores cancel.
- `cargo build --workspace` passes.

Deviations
- `hello` is sent after torch is imported (so `devices` and `runtime.torch` are real); plugin imports happen at `init` with a stderr line per plugin. W3 should treat a slow torch import as start-up activity, not a handshake timeout.
- `hello.transfer` is `["inline"]` until W4. `export`, `import`, `prefetch` and `query values` answer `req_error unsupported`; `query values` has no reply message in protocol 1.0 (adding one is a protocol change for a later package if the host needs it).
- `ModelManager` (`models.py`) is the bookkeeping core only (entries, pinning, LRU order, `model_state`); tiers, memory modes and `trim` are W4's.
- Replaying a noise item with `start_index > 0` is refused when one item's element count is not a multiple of 16 (PyTorch's CPU normal sampler fills 16 values at a time, so replay would not be bit-exact); every latent and every image with sides divisible by 8 qualifies.
- Latent previews use a neutral fallback (first three channels, normalised) until the node pack ships `preview_matrices.json`; no matrix values are invented here.
- Stale manifest is reported as `dependency` (no better kind exists in the protocol's list).
- The scratch environment for the runs installed the default PyPI torch build (it ran on the CPU because no device was visible); the committed projects are unchanged.

Inbox: no requests addressed to the workers lane; nothing sent.

Open items
- W3: supervise this worker (`-I -X utf8 -m leaxer_worker`), restart on EOF, kill after the cancel grace, surface torch-import time as start-up progress; `PluginLoad.manifest_hash` comes from `leaxer-plugin.json`.
- W4: transfers (`export`/`import`, `hello.transfer`), real tiers in `ModelManager`, rebuilding `resident` values from descriptors after a restart (`ModelManager.materialize` raises `unsupported` for an unknown key today).
- Node pack: ship `preview_matrices.json` per architecture; `leaxer.diag` declares group `torch` so it can share the core environment.
