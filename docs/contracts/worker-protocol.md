# Contract: worker protocol

Code: `crates/leaxer-protocol` (single definition); generated `protocol/worker.schema.json` and
`python/leaxer-worker/src/leaxer_worker/_protocol.py`. Traces to R§4 (supervised child processes,
framed msgpack over stdio, no ports, no PyO3, protocol defined once, worker kinds, Windows shared
memory), R§6 (progress, previews, cancel, model manager commands).

## 1. Transport and framing

- The worker is a child process; the host owns its stdin, stdout and stderr pipes. Frames travel on
  stdin (host → worker) and stdout (worker → host). stderr is free-form text captured into the log
  console (tagged `worker:<env>`), with the last 200 lines kept for crash reports.
- **Frame** = `u32` little-endian payload length ‖ payload; payload = one msgpack map with named
  fields (`rmp_serde::to_vec_named`), internally tagged by `"type"`. Default maximum 64 MiB; larger data
  never goes inline.
- **Protecting the stream from stray prints.** Before importing anything else the worker duplicates
  fd 1 to a private descriptor used for frames, points fd 1 at fd 2 (`os.dup2(2, 1)`) and sets
  `sys.stdout = sys.stderr`. Prints from Python or native libraries land in the log, never in frames.
  The same code works on Windows (CRT descriptors, binary mode).
- Identity `"leaxer-worker"`, version `(1, 0)`. A major mismatch makes the host refuse the worker with
  an actionable error (environment needs an SDK update). Unknown fields are ignored; an unknown
  message type gets `ReqError` or a log line, never a crash.
- The worker exits when stdin reaches EOF (orphan safety on every OS).

## 2. Messages

Host → worker (`HostMsg`): `init`, `execute`, `cancel {task, reason: user|job_failed|shutdown}`,
`release {values}`, `export {req, value, mode}`, `import {req, value, desc}`, `chunk`,
`transfer_done {segment}`, `model_cmd {req, cmd}`, `query {req, what}`, `ping {nonce}`,
`shutdown {grace_ms}`.

Worker → host (`WorkerMsg`): `hello` (first frame, unprompted), `ready`, `init_failed`, `started`,
`progress`, `preview`, `log`, `result {task, outputs, stats}`, `failed {task, error}`, `cancelled`,
`exported`, `imported`, `chunk`, `transfer_done`, `model_state` (after every task and whenever
residency changes), `req_error`, `pong {nonce, busy}`, `bye`.

Sequence:

```
worker: hello {protocol, version, worker_kind, sdk_version, pid, runtime, devices, transfer, max_frame}
host:   init {worker_id, env_id, plugins[{name, version, root, manifest_hash}], settings, dirs,
              path_map, shm_prefix, log_level}
worker: ready {nodes, warnings}        (or init_failed: e.g. a plugin's manifest hash is stale)
host:   execute {task, job, node_path, node_type, entry, inputs, want, cache_key, preview, hints, sink?, effect?}
worker: started → progress* / preview* / log* → result | failed | cancelled
worker: model_state
```

At `init` the worker imports each plugin by path (`sys.path` insertion of `<plugin>/src`), re-derives
its declarations and refuses a plugin whose manifest hash differs from the one the host sent.

Error kinds (`ErrorInfo.kind`): `invalid_input`, `out_of_memory`, `cancelled`, `dependency`,
`model_load`, `unsupported`, `worker_crashed`, `protocol`, `internal`; each with a one-sentence
`message`, optional `detail` (traceback or last stderr lines) and `hint`.

### Worker runtime behaviour (implemented in `leaxer_worker`)

- Two threads. The **reader thread** decodes frames and answers what must not wait for a running node: `ping`
  (→ `pong {busy}`), `cancel` (sets the task's flag), `shutdown` (cancels everything, the worker sends `bye`
  and exits after the current call returns) and EOF (cancel everything; if the node does not return within
  2 s the worker exits on its own). Everything else is queued to the **executor thread** (the main thread,
  where CUDA work runs), which handles messages in order.
- fd 0 is also protected: the protocol input is a private duplicate and fd 0 points at the null device, so a
  node cannot swallow a frame by reading stdin. `faulthandler` writes native crash traces to stderr.
- A frame that does not decode is consumed whole and never fatal: an `execute` that cannot be decoded is
  answered with `failed` (kind `protocol`), a request with a `req` id with `req_error`, anything else
  leaves a stderr line. An oversized frame (payload not consumed) ends the conversation like EOF.
  `execute` before `init` fails with `protocol`; a second `init` is answered with `init_failed`.
- `hello` is sent before any plugin is imported (torch is imported first, so `devices` and `runtime.torch`
  are real); plugin imports happen at `init`, and slow ones are visible as stderr lines
  (`leaxer_worker: importing plugin <name>`) before `ready`. A plugin whose re-derived manifest hash differs
  from the host's, whose name differs, or that cannot be imported yields `init_failed` (kinds `dependency`,
  `internal`), with the hint to rebuild the manifest. Node type ids are `<plugin>@<node version>/<id>`.
- Error mapping: `leaxer.UserError` → `invalid_input`; `MemoryError` / torch `OutOfMemoryError` →
  `out_of_memory` (after `gc.collect()` and `torch.cuda.empty_cache()`); `leaxer.Dependency` / `ImportError` →
  `dependency`; `leaxer.ModelLoadError` → `model_load`; `leaxer.Unsupported` → `unsupported`; `Cancelled` →
  `cancelled`; anything else → `internal` with `ExcType: message` and the traceback as `detail`. Scalar
  inputs (`Int`, `Float`, `String`, `Bool`) are checked against the port type before the node runs.
- Resident outputs get worker-local ids (`resident {id, worker}`); a `ModelHandle` also carries its
  descriptor. `release` drops ids; an input that names an id the worker no longer holds fails the task
  (`internal`, "not resident") so the host can re-run the producer. A `model_state` frame follows every
  task and every residency change. `model_cmd` is answered by a fresh `model_state` whose `reply_to` is the
  command's `req` (or by `req_error`); `query model_state` and `query memory` likewise. Unprompted frames
  leave `reply_to` empty, so the host never mistakes a task's trailing state for a command's answer. Not served yet (answered with `req_error unsupported`): `export`, `import`,
  `prefetch`, `query values` (the protocol has no reply message for a value listing).
- `hello.transfer` lists only what the worker implements; this runtime reports `["inline"]`.
- Preview matrices: a plugin may ship `preview_matrices.json` in its root
  (`{"<arch>": {"factors": [[r, g, b], ...], "bias": [r, g, b]}}`, output read as 0..1); lookup walks the
  dotted architecture id upwards (`flux1.dev` → `flux1`). Without a matrix a latent previews as its first
  three channels, normalised.

## 3. Values

`ValueDesc { ty, repr, meta }`. `repr` is one of:

| repr | use |
|---|---|
| `inline {value}` | scalars, resolved seeds, `ModelRef` (+ host-translated path), `FileRef`, small lists |
| `resident {id, worker, descriptor?}` | results normally stay in the worker; the host holds the handle |
| `shm` | tensor bundle in a shared-memory segment (`ShmRef { segment, len, tensors[TensorView], meta }`) |
| `chunked {stream, bytes, tensors, meta}` | the same bundle as `chunk` frames (stream id = the `req` of the export or import); used where shared memory is unavailable (WSL2) |
| `file {path, delete_after, tensors, meta}` | a plain file under a shared folder (`tensors` empty), or a bundle file (`tensors` set; WSL2 via `path_map`) |
| `bytes` | ≤ 1 MiB inline |
| `list {items}` | `List<T>` of descriptors |

- **Models are descriptors.** `resident` values with a `descriptor` (models, CLIPs, VAEs, upscalers) can be
  rebuilt by any worker of the same environment, so they survive worker restarts and move without
  bytes. A descriptor = loader entry + file hashes (+ host-resolved paths) + options + an ordered patch
  stack (LoRAs with strengths) + sampling settings. Values are never mutated in place: adding a LoRA
  yields a new descriptor, which keeps cache keys honest.
- A tensor leaves a worker only through `export`: previews/outputs prefer `shm`; the disk cache exports
  via `shm` and writes safetensors; a cross-environment edge exports from A and imports into B. The
  mode per edge is chosen from `hello.transfer`.
- `ValueMeta` describes values without bytes (image/mask/latent shapes, conditioning entries, model
  name/hash/patch count/prediction, `vae {arch, can_encode}`, audio/video for product scope, opaque
  summary) for the inspector, tooltips and MCP.
- Opaque plugin values cross only as tensor bundles via the SDK's `@opaque` registry (`to_bundle` /
  `from_bundle`). No pickle.

## 4. Shared memory

- Segment names: `{shm_prefix}-{worker_id}-{seq}`. Linux/macOS: POSIX `shm_open`; Python side
  `multiprocessing.shared_memory.SharedMemory(name, create, size, track=False)` so the resource tracker
  does not unlink a segment the other side still reads. Windows: named file mappings
  (`CreateFileMappingW` / `OpenFileMappingW` / `MapViewOfFile`); Python's `SharedMemory` uses the same API.
- **Ownership handshake.** The creator writes, sends the `ShmRef`, and keeps the segment (on Windows,
  its handle, which keeps the mapping alive) until the reader answers `transfer_done {segment}`; then it
  unlinks/closes. Segments are recycled from a small per-size-class pool.
- Layout: tensors contiguous, 64-byte aligned, little-endian, described by `TensorView {name, dtype
  (safetensors names), shape, offset}`.
- Fallbacks: `chunked` (frames of ≤ 16 MiB) or `file` when `shm` is not in `hello.transfer` (WSL2).

## 5. Progress, previews, cancel, liveness

- `progress` per sampler step, throttled to ≥ 30 ms apart; `activity` ∈ `load | encode | sample | decode |
  upscale | detect | hash | other`.
- `preview` at most every `min_interval_ms` (default 250), computed in the worker with a per-arch linear
  latent → RGB map (4×3 for SDXL, 16×3 for FLUX, plus bias; matrices fitted from real decodes and
  shipped with the core pack), ≤ `max_side` (default 320), RGB8 inline.
- **Cancel**: a reader thread decodes frames while the executor thread runs a node. `cancel` sets the
  task's flag at once; `ctx.check_cancelled()` (every sampler step, between model-load shards, per tile)
  raises `leaxer.Cancelled` → `cancelled`. No reply within `cancel_grace` (default 5 s) → the host kills
  the worker; the task still reports cancelled (not a crash); the worker restarts on demand.
- **Ping** every 10 s while executing; the reader thread answers even when CUDA work holds the executor.
  No pong for 60 s marks the worker `unresponsive` in the UI (the user may kill it); it is not
  auto-killed, because legitimate model loads can block for long.

## 6. Crashes, restarts, idle shutdown, orphans

- EOF on stdout or process exit → every in-flight and queued task of that worker fails with
  `worker_crashed` (exit code or signal + last stderr lines); the job fails cleanly with that message.
- Resident values of the dead worker are invalidated; descriptor-backed ones stay valid.
- Restart is lazy (next task for that environment) with backoff 1 s → 2 s → 5 s; three crashes within
  60 s disable the environment until the user re-enables it.
- Idle shutdown: no task for `idle_timeout` (default 10 min) → `shutdown {grace_ms: 5000}` → kill if still
  alive. `model_cmd unload_all` is the cooperative alternative; killing the worker is the fallback
  unload for uncooperative code.
- Orphan prevention: Linux `PR_SET_PDEATHSIG`; Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; every OS: exit on stdin EOF.

### Supervisor behaviour (implemented in `leaxer-workers`, `WorkerPool`)

- **Launch.** `<env python> -I -X utf8 -m leaxer_worker`, working directory the environment folder, the variables
  of §8 plus `WorkersConfig.extra_env`, with `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `VIRTUAL_ENV` removed.
  Unix: own process group (a Ctrl+C in the host's terminal does not reach it); Linux: `PR_SET_PDEATHSIG=SIGKILL`,
  forked from one long-lived spawner thread because the death signal follows the forking thread; Windows: one
  kill-on-close Job Object per host, `CREATE_NO_WINDOW`. Pipe IO runs on plain threads (writer, frame reader,
  stderr reader, waiter); the waiter owns the child, so a kill never hits a reused pid.
- **Start-up has no deadline** by default (`startup_timeout: None`). `worker_state` reports `Starting` with a
  phase (`launching Python` → `importing the worker runtime` → `initialising` → `importing plugin <name>`, taken
  from the worker's stderr lines), the elapsed time (re-sent every second) and the last stderr line, so a first
  start in a fresh environment or under an antivirus scan shows as progress, never as a handshake timeout. A
  major version mismatch in `hello` is refused with "the environment needs an SDK update"; `init_failed` stops the
  worker and is returned as an init error (not a crash).
- **Running.** One worker per environment; `ensure` reuses it (concurrent callers share one start). Task events
  are routed by task id; `model_cmd` and `query` replies by `req` (`reply_to` on `model_state`). A frame that does
  not decode is skipped with a log line. Ping every `ping_interval` while a task runs; no pong for
  `unresponsive_after` → `Unresponsive` (back to `Busy` on the next pong; never killed automatically).
- **Cancel** sends `cancel`; if the task is still running after `cancel_grace`, the worker is killed and the task
  reports `cancelled`; other tasks of that worker fail with `worker_crashed`; this is not counted as a crash.
- **Exit.** Every in-flight task fails with `worker_crashed`: message with the exit code or signal, `detail` = the
  last 20 stderr lines (the ring keeps 200, `stderr_tail`), unless it had a pending cancel (`cancelled`); pending
  requests fail the same way. An exit the host did not ask for is a crash: the next `ensure` waits 1 s, 2 s, then
  5 s after consecutive crashes (reset by a successful task); three crashes within 60 s disable the environment
  (lifecycle `Disabled` and `EnvState::Disabled` in `EnvManager::status`/`info`, kept across re-plans and environment
  builds, failed ones included, whatever the environment on disk is; `ensure` refuses) until `enable`, which
  re-checks the environment on disk. A worker that closes stdout but lives on is killed after 2 s.
- **Environment check.** Before a new worker starts, `ensure` runs `EnvManager::ensure`: a hash comparison
  when the plugins' inputs are unchanged, a rebuild when they changed, so a worker never starts in an outdated
  environment. A running worker keeps its environment; after a re-plan reports `Outdated`, `sync_env` stops it
  and rebuilds.
- **Idle and stop.** No task for `idle_timeout` → `shutdown {grace_ms}`, killed if still alive after the grace;
  the next task starts a new worker. `stop` / `shutdown` do the same on request; `sync_env` stops the worker
  before rebuilding the environment.
- stderr lines, worker `log` frames and host notes ("host: …") stream to `subscribe_logs` for the log console.

## 7. Model manager commands

`model_cmd`: `unload {key}`, `unload_all`, `offload {key, tier: gpu|cpu|mmap}`, `trim_vram {target_free}`
(offload LRU unpinned models until free ≥ target), `prefetch {descriptor, tier}`. `model_state`:
`reply_to` (the `req` it answers, else empty), entries `{key, label, arch, bytes, tier, pinned, last_used_ms}`, VRAM `{total, free, reserved}`, RAM.

## 8. Worker kinds and launch

| Kind | Launch | Prototype |
|---|---|---|
| `python` | `<env>/bin/python -I -X utf8 -m leaxer_worker` (Windows: `<env>\Scripts\python.exe`) | implemented |
| `native` | an executable speaking the same protocol | declared; refused at launch with `unsupported` |
| `wsl2` | `wsl.exe -d <distro> -- <python> -m leaxer_worker`, `path_map` + chunked/file transfer | declared |
| `comfy_compat` | adapter worker hosting ComfyUI nodes, node set from a scan | declared |

Environment set by the host: `PYTHONNOUSERSITE=1`, `PYTHONUTF8=1`, `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1` (configs are vendored; nothing gated is ever fetched; nodes never download
silently), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux), `LEAXER_WORKER=1`.

## 9. Noise (determinism contract)

Initial noise = `ctx.noise(seed, shape, start_index=0)`: a CPU `torch.Generator` seeded with `seed`,
float32 `randn`, one generator for the whole batch with items drawn in order (item `i` is the `i`-th
slice of one `[B, …]` draw), then moved to the device. This is the one rule; there are no per-item seeds.
To reproduce item `i` alone, the same generator first draws and discards `i` items' worth of values
(`start_index = i`), so the item equals the slice of the full batch bit for bit. The manifest records
`seed` and, for a single re-run item, its `batch_index`. Ancestral steps draw from a second CPU
generator seeded `seed + 1` (same draw-and-discard replay); SDE samplers use a `torchsde` Brownian tree
on the CPU seeded from the seed.

## 10. Schema generation

Rust types derive `schemars::JsonSchema`; `cargo xtask schema` writes `protocol/worker.schema.json`
(plus the plugin manifest, graph and edit-transaction schemas). `cargo xtask python-protocol` (workers
lane) generates `_protocol.py` (dataclasses + encode/decode helpers) from the schema. Both outputs are
committed; the Rust types are the one place the protocol is defined.

`cargo xtask python-protocol check` fails when `_protocol.py` differs from what the Rust types would
generate. The generated module is plain dataclasses over dicts (`decode_host_msg` / `encode_host_msg`,
`decode_worker_msg` / `encode_worker_msg`, `message_type`); msgpack and framing stay in `io.py`. `bin`
fields (`serde_bytes`) appear in the schema as `{"type": "string", "format": "binary"}` and map to
`bytes`. An unknown message type raises `UnknownVariant`; an enum with an `unknown` member (error kinds,
worker kinds) maps unrecognised strings to it. `cargo run -p leaxer-protocol --example roundtrip -- <dir>`
is the Rust ↔ Python frame round trip.
