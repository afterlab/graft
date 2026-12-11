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
