# Contract: worker protocol

**In 0.1.x:** the protocol is version 1.0, between Graft and the worker it ships with; plugins reach it only through the SDK. ([the promise](README.md#compatibility-in-01x))

Code: `crates/graft-protocol` (single definition); generated `protocol/worker.schema.json` and
`python/graft-worker/src/graft_worker/_protocol.py`.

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
- Identity `"graft-worker"`, version `(1, 0)`. A major mismatch makes the host refuse the worker with
  an actionable error (environment needs an SDK update). Unknown fields are ignored; an unknown
  message type gets `ReqError` or a log line, never a crash.
- The worker exits when stdin reaches EOF (orphan safety on every OS).

## 2. Messages

Host → worker (`HostMsg`): `init`, `execute`, `call` (since 0.1.1), `cancel {task, reason: user|job_failed|shutdown}`,
`release {values}`, `export {req, value, mode}`, `import {req, value, desc}`, `chunk`,
`transfer_done {segment}`, `model_cmd {req, cmd}`, `query {req, what}`, `ping {nonce}`,
`shutdown {grace_ms}`.

Worker → host (`WorkerMsg`): `hello` (first frame, unprompted), `ready`, `init_failed`, `started`,
`progress`, `preview`, `audio_chunk`, `text_chunk`, `log`, `result {task, outputs, stats}`, `done {task, result, stats}` (the end of a `call`),
`failed {task, error}`, `cancelled`,
`exported`, `imported`, `chunk`, `transfer_done`, `model_state` (after every task and whenever
residency changes), `req_error`, `pong {nonce, busy}`, `bye`.

Sequence:

```
worker: hello {protocol, version, worker_kind, sdk_version, pid, runtime, devices, transfer, max_frame}
host:   init {worker_id, env_id, plugins[{name, version, root, manifest_hash, interface_hash?}], settings, dirs,
              path_map, shm_prefix, log_level}
worker: ready {nodes, warnings, failed[{plugin, error}]}        (or init_failed: no plugin could be loaded)
host:   execute {task, job, node_path, node_type, entry, inputs, want, cache_key, preview, hints, sink?, effect?, outputs_dir?, model_roots?, hold?}
        hints: {memory_mode?, device_index?, dtype?, oom_retry}; outputs_dir: the outputs folder of this job;
        model_roots: the folders searched for models when the task was sent (since 0.1.1; without it: GRAFT_MODEL_DIRS of the worker);
        hold: {requests, files, own}, only in a run that holds something (since 0.1.6): see "Held runs" below
worker: started → progress* / preview* / audio_chunk* / text_chunk* / log* → result | failed | cancelled
worker: model_state
host:   call {task, plugin, entry, params, model_roots?}
worker: started → progress* / text_chunk* / log* → done | failed | cancelled
worker: model_state
```

At `init` the worker imports each plugin by path (`sys.path` insertion of `<plugin>/src`), re-derives
its declarations and refuses a plugin whose `interface_hash` differs from the one the host sent: the node ids,
versions and entries, the names, types and list flags of the inputs and the names and types of the outputs. The host
computes that hash from the manifest as written, so a plugin built with an older SDK has one too. A difference in
`manifest_hash` alone (a text or a default, also one the SDK writes) only gives a warning. Pickle model files need no approval, so no hint names them. A task
on a CUDA worker initialises CUDA before it resets the peak-memory statistics, so a CPU node may be a fresh
worker's first task.

**A `call`** runs a function that no node is behind: the steps of the assistant (core-api.md §8a). `entry` is `module:function` of `plugin`,
imported from the `src` of that plugin only; `params` (JSON) are its keyword arguments, beside the same context object a node gets, on the same
executor thread. What it returns must be JSON and comes back in `done`. It has no node id, so it is in no manifest, no search and no workflow;
the host sends only entries of Graft's own core pack. `cancel` and the task ids are those of `execute`. The models it uses are marked
`assistant` in `model_state` until a node uses them (§7).

Error kinds (`ErrorInfo.kind`): `invalid_input`, `out_of_memory`, `cancelled`, `dependency`,
`model_load`, `unsupported`, `worker_crashed`, `protocol`, `internal`, `held` (since 0.1.6); each with a one-sentence
`message`, optional `detail` (traceback or last stderr lines) and `hint`.

**Held runs** (core-api.md §8). The host does not send the nodes that a run holds. `hold` is the second net, for a node that does more than it
declares: while it is active, and in threads it leaves behind, the worker refuses what the run holds and the task ends with `held`, also when
the node caught the refusal. `requests`: no connection, also none to this computer. `files`: no file written, moved or removed outside the
session's folder, the worker's cache folders and the temporary folder. Either: no other program, except ffmpeg, ffprobe, bwrap and this
Python for a node of Graft's own (`own`), and those with no address to send to. It uses an audit hook of Python (`graft_worker/guard.py`),
installed at the first such node. **It is no sandbox:** compiled code that opens its own sockets and files is not seen (PyTorch's and
safetensors' writers are; the video and picture libraries are not), nor is what a plugin does while it is imported, or what it does over a
connection that another library kept open from an earlier run.

### Worker runtime behaviour (implemented in `graft_worker`)

- Two threads. The **reader thread** decodes frames and answers what must not wait for a running node: `ping`
  (→ `pong {busy}`), `cancel` (sets the task's flag), `shutdown` (cancels everything, the worker sends `bye`
  and exits after the current call returns) and EOF (cancel everything; if the node does not return within
  2 s the worker exits on its own). Everything else is queued to the **executor thread** (the main thread,
  where CUDA work runs), which handles messages in order.
- fd 0 is also protected: the protocol input is a private duplicate and fd 0 points at the null device, so a
  node cannot swallow a frame by reading stdin. `faulthandler` writes native crash traces to stderr.
- A frame that does not decode is consumed whole and never fatal: an `execute` that cannot be decoded is
  answered with `failed` (kind `protocol`), as is a `call`, a request with a `req` id with `req_error`, anything else
  leaves a stderr line. An oversized frame (payload not consumed) ends the conversation like EOF.
  `execute` before `init` fails with `protocol`; a second `init` is answered with `init_failed`.
- `hello` is sent before any plugin is imported (torch is imported first, so `devices` and `runtime.torch`
  are real); plugin imports happen at `init`, and slow ones are visible as stderr lines
  (`graft_worker: importing plugin <name>`) before `ready`.
- Plugins load one by one, each after those it `requires`. One that cannot be imported, whose name or interface
  differs from the host's, or that needs one of these is left out: the worker takes back everything it registered
  (nodes, loaders, opaque classes, model rules, and whatever it put into module-level tables of other plugins), names
  it in `ready.failed` with the error, and serves the others. The host disables it with that reason, and those that
  need it, until the plugins are read again (Reload Plugins, a restart). `init_failed` comes only when there were
  plugins and none of them loaded. Node type ids are `<plugin>@<node version>/<id>`.
- Error mapping: `graft.UserError` → `invalid_input`; `MemoryError` / torch `OutOfMemoryError` →
  `out_of_memory` (after `gc.collect()` and `torch.cuda.empty_cache()`); `graft.Dependency` / `ImportError` →
  `dependency`; `graft.ModelLoadError` → `model_load`; `graft.Unsupported` → `unsupported`; `Cancelled` →
  `cancelled`; anything else → `internal` with `ExcType: message`. The first line of the text (300 characters) is the
  message; `detail` holds the traceback, for `invalid_input` the lines after the first. Scalar
  inputs (`Int`, `Float`, `String`, `Bool`) are checked against the port type before the node runs.
- Resident outputs get worker-local ids (`resident {id, worker}`); a `ModelHandle` also carries its
  descriptor. `release` drops ids; an input that names an id the worker no longer holds fails the task
  (`internal`, "not resident") so the host can re-run the producer. A `model_state` frame follows every
  task and every residency change. `release` is handled at once, also while a task runs, and the freed memory goes
  back to the system (`malloc_trim` with glibc). `model_cmd` is answered by a fresh `model_state` whose `reply_to` is the
  command's `req` (or by `req_error`); `query model_state` and `query memory` likewise. Unprompted frames
  leave `reply_to` empty, so the host never mistakes a task's trailing state for a command's answer. Not served (answered with `req_error unsupported`): `query values` (the protocol has no reply message
  for a value listing).
- `result.stats.sizes` says what resident values hold: `{id, parts: [{storage, bytes, vram}]}`, one part per tensor storage
  (or byte string) with a number that is the same wherever that storage appears, so the host counts shared memory
  once. Models and file handles have no parts and are not listed. A value a later task changed (a lazy clip that
  read its frames) is listed again. `files` names the files under `dirs.temp` the value still reads from (a clip that stays in
  its file): the host keeps them as long as the value.
- `hello.transfer` lists what the worker offers: `inline`, `chunked`, `file`, and `shm` when a probe segment can be
  created. `export` / `import` are served on the executor thread, so they wait
  for a running task; see §4 for what they do.
- Preview matrices: a plugin may ship `preview_matrices.json` in its root
  (`{"<arch>": {"factors": [[r, g, b], ...], "bias": [r, g, b], "layers": [...]}}`, output read as 0..1); lookup walks the
  dotted architecture id upwards (`flux1.dev` → `flux1`). `factors` + `bias` is a per-pixel linear map. The optional
  `layers` is a small convolution stack the worker runs instead, at latent resolution before downscaling the preview:
  each layer `{"kernel": [ky][kx][in][out], "bias": [out], "act": "silu"}` (`act` optional; odd square kernels,
  edge-replicating padding; the last layer has 3 outputs); readers without `layers` support use `factors`. Without a
  map a latent previews as its first three channels, normalised.

## 3. Values

`ValueDesc { ty, repr, meta }`. `repr` is one of:

| repr | use |
|---|---|
| `inline {value}` | scalars, resolved seeds, `ModelRef` (+ host-translated path), `FileRef`, small lists. A model file or folder arrives as `{path, sha256, name, kind, arch, folder}` with `ty` `ModelFile<kind>` or `ModelDir<kind>` (the folder path, its content hash); the host translates every path it sends (`graft_workers::worker_path`: on Windows an absolute path of 248 characters or more gets the `\\?\` / `\\?\UNC\` prefix, so deep model folders stay openable; a `wsl2` worker applies `path_map`) |
| `resident {id, worker, descriptor?}` | results normally stay in the worker; the host holds the handle |
| `shm` | tensor bundle in a shared-memory segment (`ShmRef { segment, len, tensors[TensorView], meta }`) |
| `chunked {stream, bytes, tensors, meta}` | the same bundle as `chunk` frames (stream id = the `req` of the export or import); used where shared memory is unavailable (WSL2) |
| `file {path, delete_after, tensors, meta}` | a plain file under a shared folder (`tensors` empty), or a bundle file (`tensors` set; WSL2 via `path_map`). For a plain file value `meta` is the producer's `FileValue.meta` plus `mime` (the concrete type, control-media.md §5.1), in both directions: a returned `FileValue` keeps its mime and metadata, and a `File` input arrives with them; the `ValueDesc.meta` of such a value is `video {fps, frames, width, height, audio}` or `audio {sample_rate, channels, samples}` when the metadata describes one |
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
  name/hash/patch count/prediction, `vae {arch, can_encode}`, audio/video, opaque summary) for the inspector,
  tooltips and MCP. Latent meta carries `frames` (video latent frames), `length` (audio latent frames) and `parts`
  ({name: shape}) when set; audio meta `batch`, `duration_ms` and `labels` (all optional, absent = unknown).
- Opaque plugin values cross only as tensor bundles via the SDK's `@opaque` registry (`to_bundle` /
  `from_bundle`). No pickle.

## 4. Shared memory and transfer

A tensor leaves or enters a worker only through `export` / `import` as a **bundle**: named tensors plus JSON
metadata. Images, masks, latents (any rank; a joint latent carries one `part.<name>` tensor per part and one `part_mask.<name>` per part noise mask), audio
(`waveform` [B, C, S] + `sample_rate`, `labels`), video (`frames` [F, H, W, C] and optionally `audio`, with `fps`, `fps_num`, `fps_den`),
conditioning and opaque values have a codec in the worker
(`transfer/bundles.py`; `meta.value` says which, `meta.format` is 1); models are descriptors and are refused. Opaque
values go through the SDK registry (`to_bundle` / `from_bundle`), never pickle. `export` of a tensor in mode
`inline` is refused.

- **Layout.** Tensors contiguous in the given order, each starting at a multiple of 64 bytes, little endian,
  safetensors dtype names (`F64 F32 F16 BF16 I64 I32 I16 I8 U64 U32 U16 U8 BOOL F8_E4M3 F8_E5M2`), described by
  `TensorView {name, dtype, shape, offset}`. The bundle length is the last tensor's end rounded up to 64. Both sides
  validate every view they receive before touching memory: known dtype, shape product without overflow, aligned
  offset, inside the length, unique non-empty names, total ≤ 32 GiB.
- **Segments.** Names: `{shm_prefix}-{worker_id}-{seq}` (worker-created) and `{shm_prefix}-{worker_id}-h{seq}`
  (host-created); only letters, digits, `_`, `-`, `.`; a name that does not carry the right prefix is refused.
  Linux/macOS: POSIX `shm_open` (mode 0600, exclusive create) with the space reserved up front (`posix_fallocate`), so
  a full tmpfs is a clean error instead of SIGBUS; Python side `multiprocessing.shared_memory.SharedMemory(name,
  create, size, track=False)` so the resource tracker does not unlink a segment the other side still reads. Windows:
  named file mappings (`CreateFileMappingW` / `OpenFileMappingW` / `MapViewOfFile`), the calls Python's
  `SharedMemory` uses; closing the creator's handle is the "unlink".
- **Ownership handshake.** The creator writes, sends the `ShmRef`, and keeps the segment (on Windows, its handle,
  which keeps the mapping alive) until the reader answers `transfer_done {segment}`. The reader copies the tensors
  out first, so a segment is free the moment `transfer_done` is sent. A creator then returns the segment to a pool
  keyed by size class (quarter steps between powers of two, at least 1 MiB; at most 4 free segments and 2 GiB) or
  unlinks it when the pool is full; a failed import abandons its segment instead of reusing it.
- **Export (worker to host)**: `shm` (the `exported` reply carries the `ShmRef`; the host answers `transfer_done`
  whatever happens), `chunked` (chunk frames of ≤ 16 MiB with stream id = the request's `req`, then the `exported`
  reply with `chunked {stream, bytes, tensors, meta}`), `file` (a 0600 file in `dirs.temp`, `delete_after: true`; the
  host accepts only a plain, non-symlink file inside that folder).
- **Import (host to worker)**: the same three in the other direction; the host picks the value id (top bit set, so it
  never collides), the worker answers `imported {req, value}` and stores the value under that id. A chunked import
  sends its chunks (stream id = the `req`) right before the `import`; the worker keeps at most 4 unfinished
  streams and drops one whose chunks are out of order. Bad input is answered with `req_error`, never a crash.
- **Choosing a mode.** The host offers shm → chunked → file, limited to `hello.transfer`, and falls through to the
  next mode when one fails (`WorkerHandle::export_auto` / `import_auto`); `export` / `import` take an explicit mode.
- **Leftovers.** When a worker exits (crash included) the host unlinks its own segments and, on Linux, removes every
  `/dev/shm` entry that starts with the worker's prefix; the pool also removes segments of dead hosts (`gr<pid>-…`,
  and `lx<pid>-…` from earlier builds, with no such process) once at start. Host segment prefixes are `gr<pid>`. A worker removes its own pool and bundle files on a clean shutdown.
- Fallbacks: `chunked` or `file` when `shm` is not in `hello.transfer` (WSL2).

## 5. Progress, previews, cancel, liveness

- `progress` per sampler step, throttled to ≥ 30 ms apart; `activity` ∈ `load | encode | sample | decode |
  upscale | detect | hash | other`.
- `preview` at most every `min_interval_ms` (default 250), computed in the worker with a per-arch linear
  latent → RGB map (4×3 for SDXL, 16×3 for FLUX, plus bias; matrices fitted from real decodes and
  shipped with the core pack), ≤ `max_side` (default 320), RGB8 inline. `method` (`latent_rgb | taesd | none`; empty: the
  one in `configure`) comes with each `execute`, so a changed setting applies to the next task.
- `audio_chunk {task, port, sample_rate, channels, pcm}`: a node streams audio while it runs with `ctx.audio_chunk(port, pcm, rate)`;
  `pcm` is interleaved little-endian f32 in -1..1, in order per port. The host may play or store it; the final value still arrives in `result`.
- `text_chunk {task, port, text}`: a task writes text while it runs with `ctx.stream(port, text)`. Each adds to the text of its port; the order
  across ports is kept. The worker joins what comes within 1/30 s into one message and sends the rest before the message that ends the task, also
  when that is `failed` or `cancelled`. The task gives whole characters. A node's full text still arrives in `result`, and only that is cached.
  The assistant's ports are `answer`, `thinking` and `tool`.
- `image_chunk {task, port, index, width, height, rgb}`: a picture a node has finished while it runs, `ctx.stream(port, ImageValue)`: RGB8 inline, at most
  512 px a side. `index` counts the pictures of the port from 0. It waits like text does, and of several pictures of a port that wait only the newest is sent.
  `ctx.stream(port, AudioValue)` sends an `audio_chunk`.
- **Cancel**: a reader thread decodes frames while the executor thread runs a node. `cancel` sets the
  task's flag at once; `ctx.check_cancelled()` (every sampler step, between model-load shards, per tile)
  raises `graft.Cancelled` → `cancelled`. No reply within `cancel_grace` (default 5 s) → the host kills
  the worker; the task still reports cancelled (not a crash); the worker restarts on demand.
- **Ping** every 10 s while executing; the reader thread answers even when CUDA work holds the executor.
  No pong for 60 s marks the worker `unresponsive` in the UI (the user may kill it); it is not
  auto-killed, because legitimate model loads can block for long.

## 6. Crashes, restarts, idle shutdown, orphans

- EOF on stdout or process exit → every in-flight and queued task of that worker fails with
  `worker_crashed` (exit code or signal + last stderr lines); the job fails cleanly with that message.
- Resident values of the dead worker are invalidated; descriptor-backed ones stay valid.
- Restart is lazy (next task for that environment) with backoff 1 s → 2 s → 5 s; three crashes within
  60 s disable the environment until the user's next run, which starts it again.
- Idle shutdown: no task for `idle_timeout` (default 10 min) → `shutdown {grace_ms: 5000}` → kill if still
  alive. `model_cmd unload_all` is the cooperative alternative; killing the worker is the fallback
  unload for uncooperative code.
- Orphan prevention: Linux `PR_SET_PDEATHSIG`; Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; every OS: exit on stdin EOF.

### Supervisor behaviour (implemented in `graft-workers`, `WorkerPool`)

- **Launch.** `<env python> -I -X utf8 -m graft_worker`, working directory the environment folder, the variables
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
(offload LRU unpinned models until free ≥ target; kept-loaded models stay), `yield_card {keep_ram}` (the assistant's models leave the
accelerator: to RAM while `keep_ram` bytes stay available beside them, else to their files; the host sends it before the first GPU task of a run), `prefetch {descriptor, tier}`,
`free_vram {mode: offload|unload|trim, target_free?}` (the Free VRAM node and action: `offload` moves accelerator
models to the `cpu` tier, `unload` drops models from the worker, `trim` offloads least recently used ones until
`target_free` bytes are free; models in use or kept loaded stay; afterwards the accelerator cache and torch's pinned
host cache are emptied). `model_state`: `reply_to` (the `req` it answers, else empty), entries `{key, label, arch,
bytes, tier, pinned, last_used_ms, residency, assistant}` (`pinned` = in use by the running call; `residency` = `auto |
keep_loaded | unload_after_use`, python-sdk.md §4; `assistant` = a `call` used it last, so it is the first to leave whatever is short), VRAM `{total, free, reserved}`, RAM, `pinned_host_bytes`
(page-locked host memory the worker holds, group offloading's copies included).
`unload {key}` drops kept-loaded models too (an explicit request); `unload_all` likewise. The host's idle shutdown
skips a worker whose last `model_state` lists a kept-loaded model.
Commands are served on the executor thread between tasks, except `prefetch`, which loads on a helper thread
(its `model_state` reply comes when the load is done) so the next model set warms while a task runs. A descriptor
names its `loader`, `key` and `arch` (see [python-sdk.md §4](python-sdk.md)); `unload` / `unload_all` skip models that
are in use. `WorkerSettings.ram_budget_bytes` caps the `cpu` tier (excess drops to `mmap`), `ram_keep_free_bytes` drops idle models
when the system has less RAM available, and `vram_budget_bytes` emulates
a smaller card.

## 8. Worker kinds and launch

| Kind | Launch | Status |
|---|---|---|
| `python` | `<env>/bin/python -I -X utf8 -m graft_worker` (Windows: `<env>\Scripts\python.exe`) | implemented |
| `native` | an executable speaking the same protocol | declared; refused at launch with `unsupported` |
| `wsl2` | `wsl.exe -d <distro> -- <python> -m graft_worker`, `path_map` + chunked/file transfer | declared |
| `comfy_compat` | adapter worker hosting ComfyUI nodes, node set from a scan | declared |

Environment set by the host: `PYTHONNOUSERSITE=1`, `PYTHONUTF8=1`, `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1` (configs are vendored; nothing gated is ever fetched; nodes never download
silently), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux), `GRAFT_WORKER=1`.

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
(plus the plugin manifest, graph and edit-transaction schemas). `cargo xtask python-protocol` generates `_protocol.py` (dataclasses + encode/decode helpers) from the schema. Both outputs are
committed; the Rust types are the one place the protocol is defined.

`cargo xtask python-protocol check` fails when `_protocol.py` differs from what the Rust types would
generate. The generated module is plain dataclasses over dicts (`decode_host_msg` / `encode_host_msg`,
`decode_worker_msg` / `encode_worker_msg`, `message_type`); msgpack and framing stay in `io.py`. `bin`
fields (`serde_bytes`) appear in the schema as `{"type": "string", "format": "binary"}` and map to
`bytes`. An unknown message type raises `UnknownVariant`; an enum with an `unknown` member (error kinds,
worker kinds) maps unrecognised strings to it. `cargo run -p graft-protocol --example roundtrip -- <dir>`
is the Rust ↔ Python frame round trip.
