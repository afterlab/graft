# Core lane notes, part 2 (K7, K8)

Continues [core.md](core.md).

## K7 — engine facade (2026-12-12)

Merged `lane/nodes` (the full graft.core manifest the SDXL example needs; this branch only had the skeleton one) and
`lane/workers` (already current).

**Built** (`crates/graft-core`, contract section 10 of core-api.md)

- `LocalEngine::start` (own multi-thread tokio runtime, usable inside or outside another runtime), `with_session`,
  `registry()`, `models()`, `runtime()`, `environments()`, `enable_environment`, `scan_models`, `wait_job`, `shutdown`.
  The full `EngineApi` over it: documents (open from path / new / JSON / PNG, save atomically, close, active
  document), the single write path with `doc_changed` events carrying origin and label, undo / redo with origin
  `undo` / `redo`, `set_selection`, validate (document, inline graph, recipe), run / cancel / job_status / outputs,
  node search and describe, models, recipes, approvals, event fan-out (one bounded queue per subscriber).
- Config layering (`config.rs`): defaults → user file → dev file → environment; unparsable file is an error; new keys
  for worker RAM/VRAM budgets, cache sizes and the recovery interval; `Config::load_from(&Layers)` also returns which
  layers took part.
- Seed store: `<data>/seed-state.json` (`JsonSeedState`) handed to the runtime; `Runtime::environments()` /
  `impl_hashes()` are read at each job's compile (so they are current at the head of the queue).
- Approvals (`remembered.rs`, `policy.rs`, `local/approve.rs`): remembered entries per (kind, blake3 of subject) read
  from `<data>/approvals.json` on every check; headless: CLI grants of the requesting run (run and request must both
  be origin cli), everything else denied with an explanation (and a note when a grant was ignored for its origin);
  the app engine queues requests (`pending_approvals`, `resolve_approval`, "remember" written only there).
  `run` asks for side effects (when `approve_effects`), pickle model files and environment builds before queueing;
  an approved build lets environments download while the job is unfinished.
- Recovery autosave (`local/recovery.rs`), recipes folder + watcher (`local/recipes.rs`), `apply_failure_fix`,
  credential facade (`credentials.rs`, keyring with the Secret Service backend; Windows and macOS backends compiled in
  by feature for H6).

**Evidence** (`$GRAFT_EVIDENCE_DIR/K7/`, `cargo run -p graft-core --example drive -- <scenario>`, `CUDA_VISIBLE_DEVICES`
empty; `all.txt` is one run of every scenario on the final commit)

- `config.txt` — layers shown with a hand-made user file, dev file and environment (which one won per key), a broken
  file is an error, and this machine's layers.
- `sdxl.txt` — the SDXL example opened with its models missing: 8 diagnostics (4 `model.missing`, 3 `node.unknown`,
  1 `type.unbound`), a run refused before queueing with the diagnostics; again with this machine's model roots (92
  files indexed; the example's placeholder names are still missing). The 3 unknown nodes (`LoadLoRA` x2,
  `FaceDetailer`) are not declared by the nodes lane's manifests yet.
- `docs.txt` — UI, agent and CLI edits, stale base revision refused, no-op sends no event, agent selection, undo/redo
  events, atomic save.
- `run.txt` + `run-output.png` — a primitives graph compiled and run (Rust node), then a diagnostic-worker graph:
  worker start events, outputs with a PNG (looked at: the diagnostic noise tensor, 192x192), second run cached, a
  count-2 batch whose increment seeds advance 43 → 44 with the seed store printed.
- `oom.txt` — out of memory in mode `gpu`: `ErrorSummary.fix` offered, applied to the open document through
  `apply_failure_fix` (revision 1, `doc_changed`), the next run succeeds.
- `recovery.txt` — autosave file written 1 s after an edit, a simulated crash (engine dropped), recovery listed and
  restored in a new engine (dirty), saving removes the file.
- `recipes.txt` — folder watched: `recipes_changed` on add and on removal; only the published recipe is listed; an
  unparsable file is skipped with a warning.
- `approvals.txt` — headless denial with the explanation; the app engine queue, approved with remember, written to
  approvals.json; the headless engine honours it for that file only; CLI grant approved, MCP-origin grant denied (with
  the note that it was ignored), a CLI grant naming another file denied; the same policy through real runs: a
  side-effect node denied without a grant and with an MCP grant, approved and run with `--approve side_effect`
  (ledger entry recorded); an unbuilt environment refused without a CLI grant (build not started).
- `keychain.txt` — store, read back (verified, not printed), delete, read after delete, delete again, invalid name
  refused, on the local Secret Service.

**Deviations / decisions**

- A published recipe is one with `meta.recipe.publish`; `list_recipes` returns only those (the MCP contract says the
  engine lists published recipes).
- Every job of a batch compiles with `run_index` 0 (the engine commits seeds at compile; see core-api.md §10). The
  K4 note "(+ run_index)" holds for a batch compiled at once.
- `request_approval_with(req, consent)` is public so IPC and examples can pass the requesting run's consent; the trait
  method looks it up through `details.job`.
- Documents opened from a PNG get a new id (a restore is a new document).

**Inbox**: no requests addressed to the core lane since the K6 gap pass. Remaining W3/W4 information notes are used:
`WorkerPool::ensure` through the engine, `EnvError::DownloadRequired` avoided by asking `sync_environment` first,
the disabled state refused with the re-enable path (`enable_environment`), RAM/VRAM budgets forwarded from config.

**Open items**

- A real pickle model through a run was not exercised (no pickle file feeds the diagnostic graphs); the
  `load_unsafe_model` policy is shown through `request_approval` and the run path asks for it by the same code
  (`approve_plan`).
- The compiler item from the K6 notes (a whole-type variable fed only by a constant) is still open in K4's code.
- Plugin changes after start are not hot-reloaded (the node registry is immutable inside the runtime); a restart
  picks them up.
- `lane/mcp`'s stub needs `fix: None` in its `ErrorSummary` literal (request already sent).

## K8 — inbox package: node colour/lock/dissolve, tabs, portable workflows, control/media seams (2026-12-12)

Merged `lane/nodes` (LoadLoRA and the N4/N5 core nodes). `lane/nodes-image` conflicts with `lane/nodes` in the
nodes lane's files, so it was not merged; its FaceDetailer was checked from a scratch copy of its plugin folders.

**Built**

- `graft-graph` (8b6c18a): `NodeLayout.locked`; ops `set_node_color` (label token or `#RRGGBB`, `is_node_color`),
  `set_node_locked`, `dissolve_nodes`; `EditError::Locked` / `InvalidColor`; a locked node refuses move, remove,
  dissolve and a moving `set_node_layout` (undo/redo replay unchecked); coalesced setters on one target replace their
  value; `ChangeSet.links_added` / `links_removed`; `migrate_layout` moves the app's interim `meta.locked_nodes` into
  the layout at `Session::new`; group interface ports named after the ports they feed.
- Portable workflows (7f96636): `FileRef::{portable_path, is_portable, is_absolute_anywhere, resolve_in}`;
  `graft_graph::files` (`file_sites`, `rewrite_ops`, `rewrite_in_place`); `local/portable.rs` (save collects inputs
  into `inputs/<sha prefix>/<name>`, `file.missing` with a Locate fix, `file.hash_changed`, `locate_input`);
  `bundle.rs` + `local/bundle.rs` (zip or folder export/import, safe unpacking); `EngineApi` close_document,
  set_active_document, locate_file, export_workflow, import_workflow (default bodies); relative bank files now resolve
  against the document folder in runs; the engine resolves backslash paths.
- `graft-registry` (dc77596): ControlNet / IP-Adapter / CLIP vision / Depth Anything rules, `.onnx` format, annotator
  folder and name subtypes, DETECT_VERSION 5.
- `graft-types` (b755245): `WidgetHint::{Video, Audio, TextFile}`, `WidgetHint::default_for`, `NodeSpec.view`
  (`NodeView::Compare`), registry check of view ports.
- `[media] ffmpeg / ffprobe` (25fd068): `Config.media`, forwarded to workers via `extra_env`.
- `graft-engine` / `graft-std` (909e93b): concrete output mime and metadata, `OutputRecord.meta`,
  `RunEvent::NodeOutputs`; `PreviewText`, `PreviewAny`; `RustCtx::new` with `temp_dir` and `describe`.
- (6649a92) plugin subgraph node inputs whose bound ports may stay unset are optional; `resolve_spec`;
  `describe_node` serves subgraph nodes.

**Evidence** (`$GRAFT_EVIDENCE_DIR/K8/`, CPU only, `CUDA_VISIBLE_DEVICES` empty)

- `layout.txt` — `cargo run -p graft-graph --example layout_demo`: colour scrub = one history entry, invalid colour
  refused, lock refuses move/delete/dissolve/reposition, rename allowed, dissolve lists links added/removed, undo equals
  the document before, legacy `meta.locked_nodes` migrated (dirty), group ports `clip` / `conditioning`, op JSON.
- `tabs.txt` — `drive tabs`: three documents, independent undo, active switching, reopen returns the open tab, close.
- `portable.txt` — `drive portable`: absolute, backslash and Windows-absolute inputs saved relative with sha256 (the
  outside file copied into the store), `file.missing`, fix offered from the store, Locate, the folder moved and reopened
  clean, `file.hash_changed`.
- `bundle.txt` — `drive bundle`: zip and folder export (deduplicated inputs), zip opened through open_document and
  re-imported next to the first, folder bundle opened in place, a `../` entry refused before writing, export with a
  missing input refused, no partial zip left.
- `scan-control.txt` — `scan --no-hash --root <extra root>`: all 18 files classified (controlnet sdxl / sdxl_union /
  flux_xlabs / flux_diffusers, ipadapter sdxl_base / sdxl_plus / flux_xlabs, clip_vision vit_h / vit_l, annotators);
  `scan-all-roots.txt` — every root, no change in the existing kinds (four files fewer than K3: removed from the roots).
- `views.txt` — `cargo run -p graft-registry --example views_demo`: default widget per type, the three media widgets,
  a compare view round trip, a bad view dropped with a warning, an unknown view read as absent.
- `previews.txt` + `previews-save.png` — `drive previews`: PreviewText / PreviewAny files (looked at: the text, a List
  summary, a 70 000-char string truncated at 64 KiB), `node_outputs` events on the run and on cache hits, a worker Image
  summarised by its metadata (batch 1, 64x64x3) while SavePng writes the diagnostic noise PNG (looked at).
- `media-env.txt` — the environment of a live worker started with a dev config carrying `[media]`: `GRAFT_FFMPEG` and
  `GRAFT_FFPROBE` present (not set in the host environment).
- `subgraph.txt` — `drive subgraph` with `GRAFT_DRIVE_PLUGINS` pointing at scratch copies of lane/nodes-image's plugin
  folders: FaceDetailer's spec (sam, negative optional), validated and compiled with and without them (inlined nodes,
  implicit Map region).
- `all.txt` — every drive scenario in one run on the final code (config shows `[media]` and the worker env).

**Deviations / decisions**

- A node without a layout that gets a colour or lock gets a layout at the origin (its inverse removes it).
- Saved documents keep inputs inside the document folder at their relative path; everything else goes to the
  content-addressed store `inputs/<16 hex>/<name>`. A missing absolute input is saved as `inputs/<name>` with its hash.
- Annotator subtypes for never-parsed files come from the file name; the standard lineart pickles get none
  (control lane told).
- `OutputRecord.meta` and `RunEvent::NodeOutputs` break struct literals / exhaustive matches in other lanes (listed in
  the mcp, app, app-panels and app-media inboxes).
- Build hazard: the shared target directory served stale workspace crates from other worktrees three times; builds here
  touch every `crates/**/*.rs` first (integration told).

**Inbox**: every open core entry handled and marked (DONE with commits; N8 item 1: design done, the hint waits on the
workers lane's `ExecHints.approved_models`). Sent: mcp (bundle CLI, forwarding the new EngineApi methods, two source
breaks), app (lock/colour/dissolve/tabs/export/locate APIs), app-panels and app-media (source breaks, media data),
workers (approved_models; SDK fields landed; ffmpeg env done in core), control, nodes-image, media, integration.

**Open items**

- `ExecHints.approved_models` (workers) before the engine can pass approved pickle files to workers.
- Node search (`search_nodes`) does not list plugin subgraph nodes yet (describe_node does).
- Not exercised: a real ffmpeg run (no media plugin on this branch) and a real control model load (GPU lanes).

## K8 gap pass — pattern-typed file mime, finished manifest in PNGs (2026-12-12)

**Built** (11d02a5)

- `graft-engine` outputs.rs: `file_mime` = `FileValue.meta.mime`, then a concrete type (the value's own, then the
  port's), then `by_extension` (png, jpg/jpeg, webp, gif, mp4, webm, wav, flac, mp3, only inside the declared family;
  `*/*` accepts all), else `application/octet-stream`. This is the cli-light 7bba38f fallback, placed after the
  meta step: no worker sends file meta and a worker value's own type is the declared pattern, so 909e93b had turned
  core `SaveImage` (`List<File<image/*>>`) records into octet-stream. Rust-node files use the same function.
- PNG embedding moved from `record` to `finish`: every fresh PNG output gets the finished manifest (outputs, total
  time, cache counts) and the graph, replacing SaveImage's provisional chunks; fresh PNGs are listed in the embedded copy
  with an empty `sha256` (a file cannot hold its own hash), sidecars and the job manifest have every hash taken after
  embedding; `OutputRecord.bytes` follows the rewritten file in `job_finished` (`node_outputs` keeps the size at
  node end). core-api.md §9 and graph-format.md §5 updated.
- `drive saveimage`: diag TensorSource → core SaveImage png and webp (CPU, no model).

**Evidence** (`$GRAFT_EVIDENCE_DIR/K8/`, `CUDA_VISIBLE_DEVICES` empty)

- `saveimage-mime.txt` — `drive saveimage`: records `image/png` 96x96 and `image/webp`; the embedded
  `graft.manifest` has total_ms 2117 and both outputs (webp hash, PNG hash empty); sidecar hashes equal
  `sha256sum` of the files on disk; graft.graph embedded.
- `saveimage-mime.png` — that PNG (looked at: the 96x96 diagnostic noise).
- `saveimage-mime-before.txt` — the same scenario built with the previous outputs.rs: both records
  `application/octet-stream`, no dimensions, and SaveImage's embedded manifest with total_ms 0 and outputs [].
- `previews.txt` — re-run on the fix: diag SavePng (concrete `File<image/png>`) still `image/png` 64x64, Preview
  files unchanged.

**Inbox**: X0-cli "pattern-typed file outputs carried mime image/*" DONE in 11d02a5, including its "Also seen" part.

**Open items**: none for these gaps.
