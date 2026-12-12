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

## W3: supervisor and environments

Built
- `leaxer-workers/src/env` (`EnvManager`): uv discovery (`LEAXER_UV` → next to the executable → PATH); group planning from manifests (kind, group, Python version; a plugin whose locked pins clash gets its own environment with a note; `leaxer.*` plugins claim a group first); generated virtual project per environment at `<data>/e/<8 hex>` (plugins' direct dependencies + `leaxer-sdk` + `leaxer-worker`, the plugins' locked pins as `constraint-dependencies`, one explicit `pytorch` index for the wheel set the driver supports, overridable with `LEAXER_TORCH_INDEX`); managed Python 3.13 into `<data>/py` with `--no-bin --no-registry`; `uv lock` + `uv sync --frozen` under a per-environment file lock; offline unless downloads are approved (`DownloadRequired` otherwise); `leaxer-env.json` makes an unchanged environment a no-op; progress as `EnvEvent`s.
- `leaxer-workers/src/pool` (`WorkerPool`, `WorkerHandle`): spawn from one long-lived spawner thread (Linux `PR_SET_PDEATHSIG`, Unix process group, Windows kill-on-close Job Object and no console window); plain threads for writer, frame reader, stderr ring (200 lines) and waiter (owns the child); handshake with protocol check and no start-up deadline, start-up phases + elapsed time re-sent every second as `WorkerLifecycle::Starting`; routing of task events, request replies and `model_state` (`reply_to`); ping while busy and `Unresponsive` without auto-kill; cancel → kill after grace with the task reported `Cancelled`; crash → in-flight tasks fail with `worker_crashed` + exit/signal + last 20 stderr lines, lazy restart with 1/2/5 s backoff, three crashes in 60 s → `Disabled` until `enable`; idle shutdown; `stop`, `sync_env` (stops the worker before an environment update), `shutdown`; lifecycle and log subscriptions; `Display` for `worker_state`.
- Protocol: `ModelState.reply_to` (set on replies to `model_cmd` / `query`); schema and `_protocol.py` regenerated, worker loop sets it, contract updated, round trip re-run.
- `leaxer.diag`: `LEAXER_DIAG_IMPORT_DELAY_S` simulates a slow first import (manifest rebuilt; manifest hash unchanged).
- Example `crates/leaxer-workers/examples/supervisor` (scenarios env, plan, kill, cancel, hang, idle, spam, slow-import, crash-loop, unresponsive, models).
- Contracts: `worker-protocol.md` (supervisor behaviour section, `reply_to`), `python-sdk.md` §6 (environment implementation) and §5a (import delay).

Evidence (`$LEAXER_EVIDENCE_DIR/W3/`; every run with `CUDA_VISIBLE_DEVICES` empty, hello reports only a `cpu` device; no GUI)
- `env-no-approval.txt`: fresh data dir without download approval: `uv python install` fails offline and `ensure` returns `DownloadRequired (install Python)`.
- `env.txt`: with approval: plan (one `torch` environment for leaxer.core + leaxer.diag), managed Python 3.13.18 installed, wheel set cu130 chosen from the driver, lock (87 packages) and sync (82 installed) in 3.5 s, second `ensure` 0.0 s (reused), the generated pyproject, then a worker from that environment: hello (torch 2.14.1+cu130, devices [cpu]), Echo and NoiseHash results.
- `env-lock-compare.txt`: the environment lock and the core pack lock agree on all 82 shared packages (torch 2.14.1+cu130, diffusers 0.43.0, numpy 2.5.5); the venv's Python is 3.13.18, CUDA unavailable as intended.
- `plan.txt`: a scratch plugin locking another numpy gets its own environment with the clash note; a native-kind plugin is refused at `ensure` ("declared but not supported").
- `kill.txt`: kill -9 during a 10 s Sleep → task `FAILED worker_crashed` with "signal 9 (SIGKILL)" and the stderr tail; next `ensure` waits the 1 s backoff and starts a new pid; Echo succeeds.
- `cancel.txt`: cancel at step 7 of 25 (200 ms steps) acknowledged as `CANCELLED` after 100 ms; the same worker runs the next task.
- `hang.txt`: Hang ignores cancel; after the 2 s grace the worker is killed, the task reports `CANCELLED`, `Stopped` (not a crash); next `ensure` starts a new worker without backoff.
- `idle.txt`: idle timeout 3 s → `stopping` → `stopped` (exit 0); the next task starts a new worker.
- `spam.txt`: PrintSpam 20,000 lines from Python and C → 60,000 log lines received, result intact (`written=20000`), ring holds the last 200, the next task on the same pid succeeds.
- `slow-import.txt`: the diag plugin sleeps 12 s on import: `starting: importing plugin leaxer.diag (1 s … 12 s)` every second, ready after 12.6 s, no timeout.
- `crash-loop.txt`: three `Crash exit` tasks: backoff 1 s, then 2 s, third crash → `disabled after repeated crashes`, `ensure` refused, `workers()` shows disabled; `enable` → new worker runs Echo.
- `unresponsive.txt`: SIGSTOP during a Sleep with 1 s pings → `unresponsive` after 3 s; SIGCONT → `busy`, task completes (never auto-killed).
- `models.txt`: FakeModelLoad → resident model; `query model_state` and `model_cmd unload_all` resolved by their `reply_to` replies; `prefetch` answered with the worker's `req_error`.
- `roundtrip/transcript.txt`: protocol round trip after the `reply_to` change, every message equal.
- `cargo build --workspace` passes.

Deviations
- Protocol: `ModelState.reply_to` added (contract owned by this lane, same commit as schema and Python).
- API shape: `WorkerLifecycle::Starting` carries `StartupProgress`; `EnvInfo.plugins` is `Vec<EnvPlugin>` (name, version, root, lock, manifest hash) and `EnvInfo` gains `kind`, `python_version`, `torch_indexes`, `torch_index`, `notes`; `EnvError` gains `DownloadRequired`, `Unknown`, `Unsupported`; `WorkerError` gains `Spawn`, `Init`, `StartupTimeout`, `Stopped`, `Request`; `WorkersConfig` gains `shutdown_grace`, `startup_timeout`, `log_level`, `extra_env` and `new(dirs)`. `EnvManager::ensure` no longer stops the worker itself (it cannot see the pool); `WorkerPool::sync_env` stops then builds.
- `export` / `import` route requests and handle inline/bytes values only; shm, chunked and file transfer are W4 (the worker still answers `unsupported`). `async-trait` dropped from the crate; `memmap2` stays for W4 (cargo reports it unused until then).
- Evidence used `LEAXER_UV_CACHE_DIR` pointing at the machine's existing uv cache so the torch wheels were not downloaded again; the product default stays `<data>/uvc`. uv warns that it copies instead of hardlinking (cache and data dir on different filesystems).
- The wheel set follows the driver (cu130) even in this CPU-only lane, so the environment matches the core pack lock; torch then runs on the CPU because no device is visible.

Inbox: no requests addressed to the workers lane. Sent: core inbox, an information note for K6/K7 on using `EnvManager::plan` / `env_of` / `WorkerPool`, the lifecycle `Display` string, crash and cancel outcomes and `DownloadRequired` as the approval hook.

Open items
- Windows paths (Job Object, `Scripts\python.exe`, creation flags) are written to the Win32 API but not compiled or run here (no Windows target in this toolchain): H6.
- W4: transfers behind `export`/`import` (host value ids already use a top-bit id space), `hello.transfer` beyond inline.
- The approval prompt for downloads and the UI for disabled environments / `enable` belong to K7 and A7; the engine maps `WorkerLifecycle` to `worker_state` in K6.
- Real antivirus delay is only simulated (`LEAXER_DIAG_IMPORT_DELAY_S`); H6 covers a real first start on Windows.

## W3 follow-up: outdated environments, disabled state

Built
- `EnvState::Outdated`: `EnvManager::plan` regenerates each built environment's project for the wheel set recorded in `leaxer-env.json` and compares hashes; a changed plugin lock, dependency list or source gives `Outdated` with an empty `lock_hash` (the old one is never reported), unchanged inputs `Ready` with the recorded lock hash. `WorkerPool::ensure` now runs `EnvManager::ensure` before every new worker (a hash comparison when nothing changed), so the documented flow plan → `env_of` → `WorkerPool::ensure` rebuilds instead of starting a worker in the stale venv. A worker that is already running keeps its environment until `sync_env` (stops it, rebuilds).
- `EnvState::Disabled` is now set: the third crash within 60 s calls `EnvManager::set_disabled(env, true)` from the connection's exit handling; a re-plan keeps the state; `ensure` (environment side) keeps it through a rebuild; `WorkerPool::enable` → `set_disabled(env, false)` re-checks the environment on disk (`Ready` or `Outdated`); `WorkerPool::ensure` also refuses when the environment manager says `Disabled`.
- uv's offline hint "the network was disabled" is now classified as `DownloadRequired` (it came back as `Conflict` before).
- Supervisor example: scenario `outdated` (scratch copy of the core pack whose lock moves idna 3.22 → 3.20, then back) and the environment state printed in `crash-loop`.
- Contracts: `python-sdk.md` §6 (Ready/Outdated rule), `worker-protocol.md` supervisor behaviour (environment check, `EnvState::Disabled`).

Evidence (`$LEAXER_EVIDENCE_DIR/W3/`; CPU only, `CUDA_VISIBLE_DEVICES` empty, no GUI)
- `outdated.txt`: (1) unchanged inputs: worker starts with no uv phase, `Ready`, lock hash 8925b46c…, idna 3.22; (2) the scratch plugin's lock moves idna to 3.20: re-plan says `Outdated` with no lock hash, the next `WorkerPool::ensure` runs lock ("Updated idna v3.22 -> v3.20") and sync (- idna 3.22, + idna 3.20), the new worker sees lock hash 997bb1c1… and idna 3.20, a re-plan says `Ready` with the new hash; (3) original lock restored while the worker runs: re-plan `Outdated`, `sync_env` stops the worker and rebuilds back to lock hash 8925b46c… and idna 3.22; Echo succeeds after each step. Run with downloads approved (uv needed index metadata it did not have cached).
- `outdated-offline.txt`: the same change without approval: `Outdated` is detected, the rebuild stops at `uv lock` with `DownloadRequired (lock)` and the old environment is not used.
- `crash-loop.txt` (re-run): after the third crash `EnvManager state Some(Disabled)`, still `Disabled` after a re-plan, `Ready` after `enable`, then a new worker runs Echo.
- `build-fe5c1b2.txt`: the intermediate commit fe5c1b2 (environments only, old pool skeleton) exported with `git archive` to a scratch folder and built on its own with `cargo build --workspace`: exit 0 (dead-code warnings for platform helpers the later pool commit uses).
- `build-final.txt`: `cargo build --workspace` on this branch: exit 0.

Deviations
- `EnvState` gains `Outdated` (no other crate matches on it). `plan` compares against the recorded wheel set; a driver change that would select another wheel set is caught by `ensure` (async `nvidia-smi`), which now runs before every worker start.
- Evidence again used `LEAXER_UV_CACHE_DIR` pointing at the machine's existing uv cache; the product default stays `<data>/uvc`.

Inbox: no open requests addressed to the workers lane. Sent: core inbox, an information note for K6/K7 (`Outdated`, take `lock_hash` from `EnvManager::info` after `WorkerPool::ensure`, `sync_env` after a re-plan with a running worker, `EnvState::Disabled`).

Open items (not closable in this lane or on this machine)
- Windows code (Job Object, `Scripts\python.exe`, `CREATE_NO_WINDOW` + new process group) is still neither compiled nor run: no Windows target is installed and adding one would write outside the allowed folders. H6.
- The antivirus-style slow first start is still only simulated (`LEAXER_DIAG_IMPORT_DELAY_S`); a real scan on Windows is H6.
- `WorkerHandle::export` / `import` still handle inline and bytes values only; shared-memory, chunked and file transfer are W4 (the worker answers `unsupported`).
- No approval prompt for downloads (`DownloadRequired` is the hook) and no UI to re-enable a disabled environment (`WorkerPool::enable`): K7 and A7.

## W3 second follow-up: disabled state kept through re-plans and rebuilds

Built
- `EnvManager` keeps disabled environments in their own set, the source of truth for `EnvState::Disabled`. `plan` keeps `Disabled` whatever the disk check finds (`Ready`, `Outdated` or `Missing`; before, only a `Ready` result was kept). Every state update of `ensure` keeps it too: `Syncing`, `Ready` after a successful rebuild and `Failed` after a failed one (the error is still returned and the `failed` phase still sent). Only `set_disabled(env, false)` (`WorkerPool::enable`) removes it and re-checks the disk. `set_disabled(env, true)` now applies from any state, so the pool's crash record and `EnvState` always agree.
- Supervisor example: `crash-loop` moves to its own module on a scratch copy of the core pack. The scratch-copy (`ScratchCore`), `replan`, `short` and environment-event printer helpers move to `common.rs`, and `outdated` and `env` use them.
- Contract: `worker-protocol.md` supervisor behaviour says `Disabled` is kept across re-plans and builds (failed ones included) until `enable`, which re-checks the disk.

Evidence (`$LEAXER_EVIDENCE_DIR/W3/`; CPU only, `CUDA_VISIBLE_DEVICES` empty, no GUI, the default `<data>/uvc` cache, downloads not approved)
- `crash-loop.txt` (replaces the earlier one): three crashes (backoff 1 s, 2 s), then `Disabled`. It stays `Disabled` after (2) a re-plan with unchanged inputs (lock hash 8925b46c…), (3) a re-plan with the venv moved aside (disk: missing, empty lock hash) and (4) a re-plan after the scratch lock moves idna 3.22 → 3.20 (disk: outdated, empty lock hash), with `WorkerPool::ensure` refused. (5) `sync_env` runs python/project/lock, uv fails offline, the result is `Err(DownloadRequired (lock))` and the state is still `Disabled`, `ensure` still refused. (6) After the lock is restored, a re-plan and a no-op `sync_env` give `Ok` with the state still `Disabled` and lock hash 8925b46c…. (7) `enable` → `Ready`, and a new worker runs Echo.
- `outdated-offline-rerun.txt`: the `outdated` scenario after the helper refactor, run offline: the reuse in step 1 works (Ready, idna 3.22, Echo), then step 2 re-plans to `Outdated` and stops at `uv lock` with `DownloadRequired`, as in `outdated-offline.txt`. The online steps of `outdated` were not re-run, because they need download approval or the machine's shared uv cache.
- `cargo build --workspace`: exit 0 (only the known `memmap2` unused-dependency warning).

Deviations
- After a failed rebuild of a disabled environment, `EnvInfo.state` does not carry the failure message (it stays `Disabled`). The failure reaches the caller as the returned `EnvError` and the `failed` `EnvEvent`. The next `ensure` after `enable` reports `Failed` if the rebuild fails again.
- A failed rebuild leaves the new `pyproject.toml` in the environment folder (this was already so). `leaxer-env.json` still records the old inputs, so the next `ensure` compares against those and rewrites the project when it rebuilds.

Inbox: no open requests addressed to the workers lane. Sent: information notes to core (K7) and app (A7): `EnvState::Disabled` now always matches `WorkerError::Disabled` until `enable`.

Open items (not closable in this lane or on this machine)
- Windows code (Job Object, `Scripts\python.exe`, `CREATE_NO_WINDOW` + new process group) is still neither compiled nor run. No Windows target is installed, and installing one would write outside the allowed folders. H6.
- The antivirus-style slow first start is still only simulated (`LEAXER_DIAG_IMPORT_DELAY_S`). A real scan on Windows is H6.
- `WorkerHandle::export` / `import` still handle only inline and bytes values. Shared-memory, chunked and file transfer are W4 (the worker answers `unsupported`).
- No approval prompt for downloads (`DownloadRequired` is the hook) and no UI to re-enable a disabled environment (`WorkerPool::enable`): K7 and A7.

## W4: transfer and model manager

Built
- `leaxer-workers` `shm/`: `Segment` (POSIX `shm_open` mode 0600, exclusive create, `posix_fallocate` so a full tmpfs is an error and not SIGBUS; Windows named file mappings in `shm/windows.rs`), `SegmentPool` (host-created segments recycled per size class, quarter steps between powers of two, at most 4 free and 2 GiB), name validation, `sweep_prefix` and `sweep_stale_hosts` (Linux: remove the leftovers of a dead worker, and of hosts whose pid no longer exists, once at pool start).
- `transfer/`: `TensorBundle` / `HostValue` (named tensors + JSON metadata, SHA-256 helper), the shared 64-byte-aligned layout with validation (`layout.rs`), per-connection `TransferState` (chunk streams, in-flight host segments, pool), `WorkerHandle::export / import` with an explicit mode and `export_auto / import_auto` (shm, then chunked, then file, limited to `hello.transfer`, falling through on failure), `transfer_modes`, `transfer_stats`. A worker exit (crash included) unlinks the host's segments and sweeps the worker's. `WorkerError::Transfer`. `HostValue` changed shape (`ty`, `meta`, `data: Plain | Bundle`); nothing used the skeleton one yet.
- Protocol: `ValueRepr::Chunked` and `File` gained `tensors` and `meta` (defaults keep old frames valid) so every transport describes the same bundle; schema and `_protocol.py` regenerated; `worker-protocol.md` §3, §4 (rewritten), §2 and §7 updated.
- Worker `transfer/`: layout, `modes.py` (`hello.transfer` from a probe segment; `LEAXER_TRANSFER_DISABLE` simulates a host without shm), `segments.py` (pooled creation, validated opening of host segments), `bundles.py` (codecs for Image, Mask, Latent, Conditioning, opaque via the SDK registry, plain tensors; models refused), `handler.py` (`export`, `import`, chunk streams, bundle files). Everything from the host is validated before use: segment name and prefix, dtype, shape overflow, alignment, bounds, duplicate names, chunk order and length, bundle file must be a plain non-symlink file in the temp folder. `ValueStore.put_at/type_of`.
- Worker `models/` (replaces the W2 bookkeeping core): `ModelManager` with tiers gpu/cpu/mmap (mmap drops the RAM copy; the loader rebuilds it from the memory-mapped file), LRU, pin protection, `ram_budget_bytes` (cpu tier) and `vram_budget_bytes` (emulated smaller card), `use()` with memory modes (`modes.py`: gpu, model_offload, sequential_offload, auto with a reserve, one-step escalation on the host's `oom_retry`), per-entry `offload` override, `device=cpu` for encoders on the CPU, replaceable group-offload hook (`offload.py`: diffusers' block-level offloading for diffusers modules, generic hooks otherwise), OOM capture (memory report attached as a note to the error, unpinned entries leave the accelerator), `trim`, `offload`, `unload`, `unload_all`, `prefetch` on a helper thread, `model_state` with budget-aware VRAM. `Backend` abstraction: `TorchBackend` (real device) and `SimulatedBackend` (accounting only, used by demos).
- SDK: `lx.model_loader(name)` (`leaxer.loaders`); a model descriptor carries `loader`, `key`, `arch`; `materialize(handle)` rebuilds through it, and a `resident` handle of a dead worker is turned into a `ModelHandle` from its descriptor (W2's open item). `python-sdk.md` §4 rewritten, §5a lists the new diag nodes.
- `leaxer.diag`: `TensorSource` / `TensorDigest` (seeded float image with the SHA-256 of its bytes; the digest of an imported image), `FakeModelPressure`, `FakeModelLoad` registers a loader and returns a descriptor with `loader`, `key`, `arch`, `bytes`; `FakeModelUse` also returns the tier. Manifest rebuilt.
- Examples: `crates/leaxer-workers/examples/transfer` (roundtrip, fallback, crash), `examples/models` (tiers, restart), `python/leaxer-worker/examples/transfer_probe.py`, `transfer_codec_demo.py`, `model_manager_demo.py`.

Evidence (`$LEAXER_EVIDENCE_DIR/W4/`; CPU only, `CUDA_VISIBLE_DEVICES` empty, no GUI)
- `transfer-roundtrip.txt`: a seeded [1, 4096, 4096, 3] float32 image (192 MiB) made in the worker; exported through shm (83 ms, then 59 ms with the pooled segment), chunked (278 ms) and file (106 ms); the host's SHA-256 equals the worker's (7094ef34...) every time, with the host-side hash time printed. Imported back through shm (66 / 64 ms), chunked (171 ms) and file (107 ms), then hashed again inside the worker: equal. `export_auto` / `import_auto` chose shm. A 33 x 33 image (13068 data bytes in a 13120 byte bundle, so the last tensor is padded) goes through all three modes in both directions with equal digests. Segment names in the shared-memory folder are listed while the worker lives (pooled) and are empty after shutdown ("none left behind: true").
- `transfer-fallback.txt`: a worker started with shm disabled refuses `export(Shm)`; `export_auto` / `import_auto` fall back to chunked (273 / 128 ms); with shm and chunked disabled they fall back to file (150 / 74 ms); digests equal; nothing left behind.
- `transfer-crash.txt`: pooled segments of both sides exist, the worker is killed with SIGKILL, the supervisor logs "removed 1 shared-memory segment(s) the worker left behind", the folder is empty.
- `transfer-probe.txt`: over raw frames: valid exports in every mode (a segment is a real `/dev/shm` entry; inline refused for tensors), then 16 hostile imports (path-like and foreign segment names, views outside the segment, misaligned or negative offsets, unknown dtype, negative and overflowing shapes, repeated names, length beyond the real segment, out-of-order / short / unfinished chunk streams, bundle files outside the temp folder, behind a symlink, a system file) each answered with `req_error`; a valid import and export afterwards, ping, shutdown, no leftovers.
- `transfer-codec.txt`: Image, Mask, Latent (noise mask, batch_index, bf16), Conditioning (pooled, tensor and JSON extras), an opaque class, fp8 and empty tensors round-trip through chunked and file with equal tensors and metadata; a model handle is refused.
- `model-manager-demo.txt`: real torch modules and memory-mapped weight files on the CPU. Part 1 (RAM budget 300 MiB, 100 MiB models): A drops to mmap when D loads, `use(A)` rebuilds A from its file and pins it, E and F then push out C and D but never A, with everything pinned a load exceeds the budget with a warning and nothing moves, unpinning brings it back under the budget. Parts 2 to 5 run the same code on a simulated 2 GiB accelerator (accounting only): auto keeps unet + clip resident, a 1700 MiB model goes sequential (group hooks, 8 onloads / 8 offloads on a real 8-block module, moves are no-ops on the CPU), model_offload returns after use, `device=cpu`, `trim`, explicit `offload` to mmap, OOM capture (memory report note, accelerator cleared, retry with `oom_retry` moves auto from gpu to model_offload), a model larger than the card is refused with a clear message.
- `models-tiers.txt`: through the real worker with RAM budget 600 MiB and fake 256 MiB models: tier moves arrive as `leaxer.models` log frames and `model_state`; `FakeModelUse` rebuilds model-a from the mmap tier; `FakeModelPressure` loads three models while model-a is pinned (it is older than the models it pushes out and is never chosen); `model_cmd` offload / unload / prefetch / unload_all.
- `models-restart.txt`: the worker is killed; the host's old `resident` handle (it carries the descriptor) is used on the new worker, which rebuilds the model through its registered loader.
- `cargo build --workspace` passes; `cargo xtask python-protocol check` and `cargo xtask schema workers` produce no drift.

Deviations
- `WorkerHandle::export / import` and `HostValue` have new shapes (see above); `export` of a tensor in `inline` mode is refused; `import` of plain (non-tensor) values goes inline whatever mode is passed.
- A chunked or file bundle in the protocol carries its own `tensors` / `meta`, so a plain `File` value (empty `tensors`) and a bundle file are told apart by that field.
- Requests wait behind a running task (they run on the executor thread); only `prefetch` runs beside it.
- The host's chunk frames are queued without back-pressure (one extra copy of the value in the outgoing queue for a chunked import).
- Diffusers' group offloading cannot be removed, so an entry that leaves sequential mode is dropped and rebuilt through its loader.

Inbox: no open requests addressed to the workers lane. Sent: information notes to core (K6: export / import / model_cmd API, host ids, sweep, memory settings) and nodes (N6: `ctx.models`, memory modes, `lx.model_loader`, descriptor convention).

Open items
- Not run here: any CUDA path. `TorchBackend` with an accelerator (real free memory, `vram_budget_bytes`), diffusers' stream-based group offloading and the generic hooks moving real tensors between devices are written but only the CPU, the simulated accelerator and the hook schedule were exercised; N6 shows GPU behaviour.
- Windows file mappings (`shm/windows.rs`) are written to the Win32 API but not compiled or run (no Windows target here); the Windows leftover sweep is a no-op by design (mappings die with their last handle). H6.
- macOS segment names are limited to 31 characters (`shm_open`); the prototype names are longer than that on macOS only for long environment ids, and macOS is not a prototype target.
- K6 decides when to export (cache, previews, cross-environment edges) and which worker memory settings (`ram_budget_bytes`, `vram_budget_bytes`) to send.

## W5: workers inbox requests (decl fix, effect node, OOM node)

Built
- `leaxer.decl._drop_empty`: emptiness decided by identity (`None`, `False`, empty list or dict), so a zero `min`, `max`, `step` or default stays in the spec (6ac93e9). The `leaxer.diag` manifest is rebuilt: `min = 0` is back on seven ports. The core and detect manifests belong to the nodes lane.
- SDK and worker: `ctx.effect` (`leaxer.EffectInfo(approved, idempotency_key)`, `None` for ordinary nodes) from `Execute.effect`; `oom_retry` is now part of the `Context` interface. `run_node` chain steps accept `effect`, `oom_retry` and `memory_mode`.
- `leaxer.diag` (`faults.py`): `EffectWrite` (side-effect node, `cache: none`, `requires_approval`: refuses without approval or context, writes one file per hashed idempotency key with an exclusive create, `performed = false` on a repeat); `FakeMemoryModelLoad` (`memory_mode` input in the descriptor) and `FakeMemoryModelUse` (simulated card, raises `MemoryError`).

Evidence (`$LEAXER_EVIDENCE_DIR/W5/`; CPU only, no GUI)
- `effect-node.txt`: through the real worker: approved key k-0001 performed, the same key again skipped (`performed = false`), key k-0002 performed, an unapproved effect and a missing context refused with `invalid_input`; the ledger folder has exactly the two files with the first text of each key.
- `oom-fix-suggestion.txt`: loader `memory_mode` gpu fails with `out_of_memory` (1536 MiB on a 1024 MiB card); auto fails on the first attempt and succeeds with `oom_retry` (model_offload, 768 MiB); model_offload and sequential_offload succeed. So `SetInput(loader.memory_mode, model_offload)` turns the failure into success.

Deviations
- None from the contracts. The OOM nodes raise a plain `MemoryError`, so no model-manager memory report is attached.

Inbox: three requests relayed in the package task (the inbox file itself was empty after the disk re-creation); all recorded and marked DONE in it. The first is committed; the other two are implemented but their commits are blocked by the privacy guard (a pattern matching the worker directory names), see the integration inbox.

Open items
- Commits for the diag nodes, SDK context and notes wait for the guard fix. The leaxer.core and leaxer.detect manifests need a rebuild in the nodes lane.

