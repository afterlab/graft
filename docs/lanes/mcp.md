# Lane mcp — notes

Owned by the mcp lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## M1 — App IPC (`leaxer-ipc`)

**Built.**
- `endpoint`: endpoint names (Linux runtime dir, `<data>/run` otherwise or when `LEAXER_DATA_DIR` is set, Windows pipe name), private directories (0700), token / info / lock / recovery paths.
- `token`: 32 random bytes (hex) in a 0600 file, constant-time compare. `lock`: `<data>/engine.lock` (std file lock) plus `engine.info` naming the holder.
- `messages`: `ClientMsg` / `ServerMsg` / `ApiCall` and `call_engine` (one dispatch for every `EngineApi` method).
- `IpcServer` (`serve`, `serve_with(ServeOptions)`, `handed_over`, `shutdown`): token-checked hello (4 KiB, 5 s), concurrent requests, event stream, handover.
- `IpcEngine` (`connect`, `connect_with_token`): all of `EngineApi`; cancel-safe calls; `subscribe`; reconnects after a handover or a lost connection (re-reading the token, 30 s window).
- `handover::request` (GUI side) and the server side: refuse new runs, wait for jobs, write recovery copies and `handover.json`, tell clients, release the lock.
- `stub::StubEngine`: in-memory engine (documents, edits with revision check, selection, simulated runs with progress and a PNG output, approvals denied when headless). M2 can use it for its scripted sessions.
- Example `crates/leaxer-ipc/examples/ipc_demo.rs` (serve / attach / badtoken / run / watch / takeover as separate processes).
- Contract `mcp-cli.md` §1 extended with the implementation notes and handover mechanics.

**Evidence** (`$LEAXER_EVIDENCE_DIR/M1/`):
- `ipc-transcript.txt`: (1) app engine in one process, `attach` in a second: list, edit with a stale base refused, selection, run with 10 progress events and job_finished, outputs, approval; endpoint/token permissions (0700 dir, 0600 socket and token); wrong token refused (`PermissionDenied`); second engine on the same data dir refused naming the holder. (2) Handover: headless engine with an attached agent session; the app starts, takes over, the session's next calls reach the app engine (an in-flight call at that instant fails with `io`).
- `ipc-handover-running-job.txt`: handover requested while a job runs: a new `run` is denied with the explanation, the handover took about 1.5 s (job finished first), then the app serves.

**Deviations / notes.**
- `IpcServer::serve` keeps its skeleton signature (an app engine); `serve_with(ServeOptions)` adds headless mode and handover. `ApiCall`, `ClientMsg`, `ServerMsg` unchanged. Added `IpcEngine::headless`.
- Windows pipe name hashes domain and user name instead of the SID (no SID API without new unsafe code); the DACL is owner-rights only. The Windows code paths were not compiled or run here (no Windows target installed).
- Clippy `result_large_err` / `large_enum_variant` are allowed crate-wide: they come from `CoreError` and `ApiCall` payloads owned by the core contract.
- `Cargo.lock` changed only by the new dependencies of this crate (`png`, `rand`, `sha2`, `tracing`, `async-channel`, `leaxer-engine`).

**Inbox.** No requests were addressed to the mcp lane.

**Open items.**
- Switching a headless process from its `LocalEngine` to `IpcEngine` once `handed_over()` resolves (so the MCP session continues) is wiring for M3 (`crates/leaxer`) and M2's session object; the primitives are here.
- Named-pipe squatting by another process of the same user cannot be detected on Windows (the token would be sent to it); same-user processes are trusted by the design. Windows paths need a run on Windows.

## M2 — MCP server (`leaxer-mcp`)

**Built.**
- `LeaxerMcp` (`handler.rs`): hand-written rmcp 3.13 `ServerHandler` (`list_tools` / `call_tool` / `on_initialized`), generic over `Arc<dyn EngineApi>`; `serve_stdio`. Instructions differ attached vs headless (who decides approvals).
- All 14 static tools (`tools.rs` definitions with schemas, `statics.rs`, `jobs.rs`, `outputs.rs`); `edit_graph` / `set_selection` schemas embed the schemars schema of `Transaction` / `Item` (same JSON as Rust).
- `wait.rs`: waiting for jobs with progress notifications (when the client sent a progress token), client cancellation cancels the jobs, approval requests/decisions of this session collected into the result.
- `outputs.rs`: thumbnails as PNG image blocks (size-limited, off the async threads), everything else by path.
- `recipes.rs`: `recipe_<slug>` tools from `list_recipes` and published open documents, constant-capable types only, ModelFile enums from the registry, constants converted on call, a watcher that sends `tools/list_changed`.
- `leaxer-ipc` stub extended (the stub is this lane's): nodes pre-listed as queued, a graph titled "unsafe…" raises a `load_unsafe_model` approval (denied headless with the explanation, approved attached), cancellation stops the simulation, `open_document(path)` loads a graph file, `add_node` / `set_input` / `remove_nodes` edits show up in `get_graph`, models and one recipe are listed.
- Examples: `crates/leaxer-mcp/examples/mcp_stub_server.rs` (the server over stdio on the stub) and `mcp_session.rs` (spawns it, speaks raw JSON-RPC, prints every line, saves image blocks).

**Evidence** (`$LEAXER_EVIDENCE_DIR/M2/`):
- `session-attached.txt`: full stdio transcript. initialize (capabilities with listChanged), tools/list (15 tools), open_graph, malformed edit refused with `ops[0]`, edit_graph with id_map, get_graph showing the nodes, search_nodes, describe_node error as a tool error, set_selection (both forms), validate_graph, run with wait and 10 progress notifications, get_outputs, list_models, a recipe document opened then `notifications/tools/list_changed` and the new `recipe_doc_recipe` tool, `recipe_stub_portrait` called with a seed, model name and file (the stub job title shows the constants the engine received), unknown recipe input refused, an attached approval (progress message "waiting for approval in the Leaxer app", result with the approval approved), client cancellation of a waiting `job_status` (the job ends cancelled).
- `attached/image-1.png`: the get_outputs image block (32 px thumbnail of the 64 px stub output; looked at, a smooth gradient); `image-2.png`, `image-3.png`: recipe result blocks (64 px, not downscaled).
- `session-headless.txt`: headless initialize (instructions name both ways to approve), a pickle-model graph denied with the explanation (job failed, `is_error`, approval state denied with reason), and `run` with an `approvals` argument refused as an unknown field.

**Deviations / notes.**
- Sessions run against the stub engine, as the package asks; the real engine (K7) is wired by M3. The stub's `describe_node` returns an unknown-type error and its graph edits are limited to the three ops above.
- Contract `mcp-cli.md` §2 gained implementation notes (argument handling, result shapes, progress units, thumbnail limits, recipe conversions). `set_selection` accepts the op name beside `items` or the whole `SelectOp`.
- `list_recipes` carries no `publish` flag, so every listed recipe with an interface becomes a tool; this relies on the engine listing published recipes only (K7 / core to confirm). Open documents are checked for `meta.recipe.publish` here.
- Thumbnails are PNG only (the workspace `image` build has just the PNG codec); other image types come by path.
- Not run: the Windows paths, a real client (only the scripted raw-JSON-RPC client), clippy sweeps.

**Inbox.** No requests were addressed to the mcp lane.

**Open items.**
- M3: construct `LeaxerMcp` with `IpcEngine` (attached) or `LocalEngine` (headless); after a handover, switch the engine behind the server (`LeaxerMcp.engine` is fixed at construction, so M3 should wrap an engine that re-targets, or restart the server on `handed_over()`).
- Approval waiting attached relies on the app engine raising `ApprovalRequested` events; verified against the stub only.

## M3 — CLI and app wiring (`crates/leaxer`)

**Built.**
- `crates/leaxer`: `cli` (clap), `engine` (attach-if-running else headless `LocalEngine` + `IpcServer`), `run_cmd` (progress lines, JSON lines, exit codes, Ctrl-C), `mcp_cmd` + `switch` (MCP session that follows a handover), `tools` (validate, nodes, models, graph), `env_cmd`, `gui` (handover, engine, socket, UI), `console` (Windows parent-console attach), `exit`, `diag`, `graph_io`.
- `leaxer-ipc`: `HandoverDoc.id` and `ServeOptions::before_handover` (a headless engine runs its recovery pass, so the app restores unsaved documents with path and dirty state). `leaxer-mcp`: the attached state is a shared flag (`attached_flag`) so a session that moves to the app changes its wording.
- Merged lane/core (K7). Inbox request from K6 (`fix: None` in the stub's ErrorSummary): DONE in the merge commit.

**Evidence** (`$LEAXER_EVIDENCE_DIR/M3/`, all read):
- `run-transcript.txt`: primitives graph (human and `--json`), diagnostic-worker graph (worker starts, previews of cached nodes, `--count 2 --out`, `--set`, `--cache refresh --json`), validation failure exit 2 (text, `--json`, `run` of the same graph), usage errors exit 4, missing file exit 1.
- `png-and-approvals.txt` / `approvals.txt`: PNG restore (`graph from-png`, validate of the restored file, `run` on the PNG itself); a graph reading a pickle model file denied without a grant (exit 1, the explanation), still denied with a grant for another hash, approved with the file's sha256, and with a bare `--approve load_unsafe_model`; side-effect node skipped without and run with `--approve side_effect`. Note: no catalog node consumes a pickle file yet (the loaders do not declare the file as a model resource; detectors arrive with the detect nodes), so these runs used a scratch copy of the diagnostic plugin with one extra node that only reads a model file's size (never committed).
- `cli-signals-and-tools.txt`: Ctrl-C once (cancelled, exit 3, the node ends "cancelled"), twice (immediate exit 3, no worker left), `nodes list/describe`, `models list/hash/scan`, `env status`, `graph migrate`, `graph from-png` of a non-PNG (exit 1).
- `mcp-session-real.txt`: `leaxer mcp --headless` on the real engine over stdio: open a file, a stale base revision refused, an edit, search, models, a run with progress and `get_outputs` (image block), client cancellation of a waiting call (job ends cancelled), a pickle graph denied with the explanation (an MCP request cannot grant itself consent), an `approvals` argument refused as unknown.
- `handover-transcript.txt`, `handover-gui.png`, `mcp-image-1.png`: a headless MCP session with an edited file and an unsaved new document; the GUI starts in a nested headless compositor under the display lock; the session reports "continuing on the app", the same document ids now answer from the app's engine with their unsaved edits, a run through the session executes there and returns an image block; then `run --attach`, `nodes list` and `validate` attach to the app, `env sync` and a second GUI instance are refused naming the holder. The screenshot is the placeholder shell (the UI lane's panels are not on this branch).

**Deviations / notes.**
- `run` always serves the socket in headless mode (so a starting app can take over a long run and a second command attaches); contract text updated.
- The mcp wrapper maps document ids by title and path; two unsaved documents with the same title could swap.
- Windows: `console.rs` and the pipe paths were not compiled or run (no Windows target here).
- The plugin manifests of the core and diagnostic packs are reported stale by the registry (warning on every start); that belongs to the nodes lane.
- A side-effect node without `--approve side_effect` is skipped silently with exit 0 (engine semantics).

**Inbox.** One request (K6, `fix: None`), DONE.

**Open items.** Approvals while attached are decided in the app UI (A7); an attached run needing consent waits for it. Real client (not the scripted raw JSON-RPC one) not run.
