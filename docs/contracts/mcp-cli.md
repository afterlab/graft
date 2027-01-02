# Contract: app IPC, MCP tools, CLI

**In 0.1.x:** the commands and MCP tools of 0.1.0 keep their names and meanings and new ones are added. So are the fields of what programs read (`--json`, the tools' answers, exit codes): none goes or changes its type or values, and a reader skips fields, values of an open set and event types it does not know. What a command prints for people may change. ([the promise](README.md#compatibility-in-01x))

Code: `crates/graft-ipc`, `crates/graft-mcp`, `crates/graft` (binary).

## 1. App IPC (attach)

- **Endpoint.** Linux: `$XDG_RUNTIME_DIR/graft/engine.sock` (fallback `<data>/run/engine.sock`, directory
  mode 0700). When `GRAFT_DATA_DIR` is set explicitly, every OS uses `<data>/run/engine.sock` (Windows:
  the pipe name adds a hash of the data dir), so isolated instances with their own data dir (several
  development checkouts, a portable install) never attach to each other. macOS: `<data>/run/engine.sock`. Windows: named pipe
  `\\.\pipe\graft-engine-<hash of user SID>` created with a DACL granting only the current user.
  Implemented with `interprocess` local sockets. No TCP, no ports.
- **Token.** The server writes a random 32-byte token to `<data>/run/engine.token` (user-only
  permissions); clients send it in `hello`. Wrong token → connection closed.
- **Framing** = the worker protocol framing (u32 LE length + named msgpack). Protocol `"graft-ipc"`
  version `(1, 4)`. A minor adds calls and events: 1.1 `cancel`; 1.2 `storage`, `clear_storage`, `queue`, `asset_call`, `asset_report`
  and the events `storage` and `assets_changed`; 1.3 (0.1.6) the calls for large workflows, checks and held runs, results, runs, memory,
  model import, copies of workflows and details files, runs with `values` or `node:port` targets, the ops `copy_subgraph` and
  `change_sockets`, `list_outputs` with `query` or `offset`, and the questions about runs and results; 1.4 (0.1.7) the questions `install_from_bundle` and `file_use`. Neither side sends the other what its minor cannot read; a client says instead that
  the running Graft is older.
- **Messages.** Client: `hello {protocol, version, token, client}`, `request {id, call: ApiCall}` (one
  variant per `EngineApi` method), `subscribe`, `handover`. Server: `welcome {version, headless}`,
  `response {id, result}`, `event {EngineEvent}`, `handover {reconnect_after_ms}`. `IpcEngine` implements
  `EngineApi` on top, so `graft mcp` and `graft run --attach` share code with the in-process path.
- **Implementation notes.** The first frame (`hello`) is limited to 4 KiB and must arrive within
  5 s; a wrong token, protocol or major version closes the connection without a reply (the client reports
  `PermissionDenied`). Later frames are limited to 64 MiB. Requests run concurrently, so a waiting `run`
  never blocks a `cancel`; `subscribe` starts the event stream (`IpcEngine::subscribe` sends it
  lazily). A `run` whose origin is not `cli` has its `approvals` cleared by the server. The token is
  replaced on every serve and removed on release. `<data>/run/engine.info` (pid, headless, label) names the
  lock holder in error messages, because a held lock file cannot be read on Windows. The Unix socket
  directory and file are 0700 / 0600; a path over 100 bytes is refused with a hint to shorten
  `GRAFT_DATA_DIR`. The Windows pipe name hashes the user's domain and name (not the SID) and the DACL
  is `D:P(A;;GA;;;OW)` (owner rights only).
- **Ownership and handover.** The engine that serves the socket holds `<data>/engine.lock`. `graft mcp`
  connects if the socket answers (attach: edits appear live in the editor through `doc_changed`);
  otherwise it starts a headless `LocalEngine` that takes the lock and serves the same socket. When the
  GUI starts and finds a headless engine, it sends `handover`: the headless engine stops accepting jobs,
  lets running jobs finish (or the user cancels them), saves its open documents to the recovery area,
  releases the lock and switches itself to attach mode; the GUI takes the lock and opens those
  documents. The MCP session continues against the GUI after a short pause. Mechanics: the GUI calls
  `handover::request`; the headless server (a `ServeOptions { headless: true, .. }` server) refuses new
  `run` calls with an explanation, waits for running jobs (cancelling the rest after
  `handover_job_wait`), writes every dirty or unsaved document to `<data>/recovery/<document id>.json` plus a
  `handover.json` list, sends `handover {reconnect_after_ms}` to every client, stops listening, removes the
  token and releases the lock. `IpcServer::handed_over()` resolves with the report so the headless
  process can switch to `IpcEngine`; `IpcEngine` re-reads the token and reconnects for up to 30 s (calls in
  flight at that moment fail with `io`, later calls wait). Fallback if handover proves
  fragile: the GUI refuses to start while a headless engine runs and says how to stop the agent session.
- **Starting while another ends.** A Graft that closes or was killed resets or closes connections, may have no token
  and holds the lock a moment longer. The GUI asks again for up to 10 s (`handover::START_WAIT`), and waits as long for
  the lock and, on Windows, the pipe (`ServeOptions::start_wait`). An engine that answers is an answer at once; a
  closing app lets no new client in from the moment it quits. The command line and `graft mcp` do not wait.

## 2. MCP server (`graft mcp`, rmcp 3.13 over stdio)

A hand-written `ServerHandler` (`list_tools` / `call_tool`) because recipe tools are dynamic. Errors
meant for the agent are returned as tool results with `is_error` (edit errors and diagnostics verbatim),
not protocol errors.

| Tool | Input | Result |
|---|---|---|
| `search_nodes` | `{query, category?, accepts?: type, produces?: type, limit?}` | node summaries (plugin subgraph nodes such as `FaceDetailer` included): `type` (the full type id), title, category, description, port signature |
| `describe_node` | `{type, doc?}` | full `NodeSpec` with defaults, constraints, widget, docs (port types as `type`), its full id as `type`, `add_node`: a ready `edit_graph` op with the default inputs, and `needs`: the inputs to add to it, each in the form the op takes (absent when there are none); `type` is a full id (`graft.core@1.0/Sampler`) or a unique short one (`Sampler`). `@sub/<id>` with `doc`: a subgraph of the document, with what its sockets lead to inside, the subgraphs it uses and each call with its values |
| `list_documents` | `{saved?: bool}` | open documents: id, title, path, revision, dirty, active. With `saved` (since 0.1.6): the files of the workflows folder, newest first |
| `open_graph` | `{path?, new_title?, png?, copy?}` (one of them) | `{doc, left_out?}`; a `path` to a Graft PNG restores its graph like `png`, a `.zip` opens a bundle. Since 0.1.6: a `path` may be a ComfyUI workflow or picture (only with the app open; `left_out` names what could not be taken over, a line each), and `copy` (a document id) opens a copy in a new tab beside it, unsaved, with its files named in full |
| `list_templates` | `{query?, limit?}` | the shipped workflows, the best hits for the words first: `[{name, title, description, tags, models}]` (`models`: the kinds it loads, with the architecture when it names one) Since 0.1.6 also the user's own templates (`yours: true`; `open_template` takes `yours/<name>`). |
| `open_template` | `{name}` | `{doc}`: a shipped workflow as a new document, installed models filled in. `name` is a template's name or title; another one is refused with the closest names |
| `get_graph` | `{doc?, include_layout?: bool, as?: "json" \| "lines", scope?, depth?, nodes?, types?, find?, upstream?, downstream?, active?, values?, since?, edit?, against?, text?, offset?}` | `{doc, revision, graph}` (active document by default; layout omitted unless asked, and then `graph.frame_modes` lists each bypassed or muted frame). Since 0.1.6 any of the filters gives a part, with `cut` (links to what is left out) and `scopes`; `find` is `models`, `files`, `outputs`, `effects`, `unconnected` or `off`; `values` also gives the defaults. `since`: what changed after a revision (`too_old` from before the document was opened again); `edit`: what one edit changed; `against`: what differs from another open document, a file or `"saved"`; `text: "node:port"` (also `node:props.name`, with `scope`): one text whole in pages of 20,000 characters `{text, chars, offset, next}`; `as: "lines"`: one line per node. With `include_layout` also `arrangement` (sizes and places as the window draws them, and `issues`: `nodes_overlap`, `frames_overlap`, `half_in_frame`, `empty_frame`, `long_wire`, at most 20) |
| `edit_graph` | `{doc?, base_revision?, label?, ops?: EditOp[], preview?: bool, undo?: edit id}` (same JSON as Rust; an op without `scope` acts on `"root"`) | `{revision, id_map, changes, diagnostics, assets?, fitting?}` or a structured `EditError`; `fitting` (provisional) when a model was wired into a Sampler: `[{scope, node, arch, variant?, steps, cfg, sampler, scheduler, ops}]`, the settings that fit that model and in `ops` the `set_input` edits that give them (the edit itself sets none). `assets` (provisional): what each name of an asset became, a sentence each ("@mira in n_pos: Picture 1 to 3, Audio 1"), and which "@word" of this edit stayed text. The op `bind_asset` needs only `name` (and `version`): the rest is filled in Since 0.1.6: every answer has `edit` (its id) and `summary` `{nodes_modified, links_changed, problems_resolved, problems_introduced, problems_remaining}`; `preview` changes nothing (`applied: false`); `undo` takes back one edit, also after later ones, and names in `kept` what was changed since; ops `copy_subgraph {scope, id, subgraph?}` and `change_sockets {id, add_inputs, add_outputs, rename_inputs, rename_outputs, remove_inputs, remove_outputs, order_inputs, order_outputs}`. |
| `tidy_workflow` | `{doc?, scope?, moves?: [{ids, to?: [x, y], by?: [dx, dy]}], layout?: {nodes?, stages?: [{name, nodes}], frames? = true, stages_as? = "columns" \| "rows"}, frames?: [{do: "add" \| "rename" \| "color" \| "fit" \| "move" \| "remove", id?, title?, nodes?, color?, to?, by?}], name?, label?, base_revision?}` | `{doc, revision, moved, stages?: [{name, nodes, frame?}], locked?, locked_frames?, title?, renamed?, not_renamed?, frames?: [{id, title, what, was?, why?}], arrangement}`. One transaction (label `Tidy the workflow` or `label`) of layout ops only, built by `graft_graph::arrange::tidy` (the assistant and the programs of other vendors send the same one): `to` puts the group's top-left corner at the place, `by` moves each node; a layout puts each stage (given, else all the nodes as one) in a band, its nodes in columns by their distance from the stage's sources along its links (a node right of every node of its stage it reads from, one with no link in the stage in the first column), each column ordered to keep links short and uncrossed; the bands stand side by side left to right (`stages_as: "columns"`, default) or are rows top to bottom (`"rows"`); a selection where it was, and a frame titled with each named stage's name round it (the old frame that held most of the stage is taken over, with its color and the new title). A frame goes with its nodes or is fitted to them; an earlier stage whose nodes are in another one now, a frame left without nodes, and one that would cut through another are removed; groups inside a stage stay. `frames` works on single frames, named by id or by a title only one has, after the moves and the layout; `remove` keeps the nodes, and is refused for a bypassed or muted frame, whose nodes would run in another way. The answer's `frames` names each frame with what became of it (`added`, `moved`, `fitted`, `changed`, `removed`, `kept`) and `arrangement` is as in `get_graph`. Locked nodes and frames stay and are listed; a move that would put a node into or out of a bypassed or muted frame is refused. `name`: an unsaved document's title in the same step; a saved one's file is renamed in its folder (`EngineApi::rename_document`, through the app's tab when attached) after an `ApprovalKind::RenameFile {from, to}` approval, refused for a shipped example; `not_renamed` says why the user's answer was no |
| `view_workflow` | `{doc?, scope?, nodes?: [id], max_side? = 1568 (256 to 4096)}` | `{doc, revision, scope, shows: [x, y, width, height], size: [width, height], issues, more_issues, blank?}` and a PNG image block: the canvas as the window shows it, drawn from the document (`crates/graft-mcp/src/picture.rs`), so it needs no window. `nodes`: only the part round these. `blank` names the nodes whose result or picture is left out because this caller was not shown it; nothing is asked. Text too small to read at this size is left out |
| `set_selection` | `{doc?, op: SelectOp}` (same JSON as Rust: `{"op": "set" \| "add" \| "remove" \| "toggle", "items": Item[]}`, `{"op": "clear"}`, `{"op": "all", "items": scope}`) | `{selection}`; the editor follows it live when attached |
| `validate_graph` | `{doc?, path?, graph?, level?, targets?, hold?, severity?, code?, scope?, node?, ids?, offset?, limit?}` (`path`: a workflow file or a Graft PNG, checked without opening it) | `{ok, diagnostics, assets?}`; `assets` as in `edit_graph` Since 0.1.6: `diagnostics` have ids that stay across unrelated edits and a reopen; `summary` groups all problems; `level` is `structural`, `semantic`, `execution` or `resource` (missing files, models, plugins, Python parts, disk space); with `targets`, `hold` or a level from `execution` on, `path` says what would run, be held or be skipped, and `unproven` what only a run can show. |
| `save_graph` | `{doc?, path?}` | `{path}`. Since 0.1.7 a `path` that is there already is replaced only when it is the document's own file or holds the same workflow (by its id); else the call is refused: take another name |
| `run` | `{doc?, path?, graph?, inputs?, targets?, hold?: ["requests", "files"], sets?, seed?: "same" \| "each", count?, wait?: bool}` (a size input takes `"WxH"`, below) | `{job_ids}`, or the final status when `wait` Since 0.1.6: `batch` names several runs of one call for `queue`. `targets` also takes `node:port` (up to 9): a preview of that output, and nothing else is saved for it. `hold` leaves out what acts outside Graft (core-api.md §8); the answer has `held`. `sets` (up to 64 objects of `node:port` values, `sg_1/node:port` inside a subgraph) queues one run for each, `count` times over, at most 9999 in all, and leaves the document as it is; the sets share their seeds unless `seed` is `each`; the values are in the run record (`values`) and in `job_status`. |
| `job_status` | `{job_id, wait?: bool, timeout_s?, brief?: bool, log?: int}` | per-node states, progress, errors, outputs Since 0.1.6: `held` and `not_run` of a held run; `brief` gives only status, first error, failed, held and skipped nodes, progress and outputs; `log` (a number of lines, not with `wait` or `brief`) gives instead the first cause, warnings and the log lines round the error, home folder as `~`, what looks like a key blanked; kept for the 50 newest runs. |
| `cancel_job` | `{job_id}` | `{}`. Since 0.1.6 a run of the user's is cancelled only after their yes; else the result is `denied` |
| `queue` | `{action?: status \| list \| retry \| first \| cancel \| pause \| resume, jobs?: [id or "batch:<id>"], state?, limit?}` | `status`, `pause`, `resume`: `{paused?, running, waiting}`; an agent cannot end a pause the user made. Reason `fault`: Python does not start, or two runs in a row had the same error. Since 0.1.6: `list` gives batches in one line each and runs with node, step, error and time left (`left_ms`, from the third finished run); `retry` runs failed or cancelled ones again with the same seeds, values and hold, as a new batch of the caller; `first` puts waiting runs before all others; `cancel`. An agent that would cancel or overtake runs of the user asks them; a no refuses the whole call |
| `get_outputs` | `{job_id, thumbnails?: bool, max_side?: int}` | one JSON block `{job_id, max_side, outputs}` (path, mime, size, manifest per output), then PNG image blocks (≤ `max_side`, default 512); the full-size file is at `path` (large media by path only) |
| `view_result` | `{of: [name], crop?: [x, y, w, h] (0 to 1), at?: seconds, details?: bool, offset?: int, max_side?: int}` | since 0.1.6. Names: `output:1` (the newest), a job, `job/node`, `job/node:port`, a saved output's path. 1 to 9 results side by side in one picture under their numbers, and for each what made it (prompts, seeds, models, run time, the values given; `take_over`: the `set_input` edits that give the workflow these values and its seeds, fixed; `not_taken`: what of them no edit can give, and why; `details`: changed settings, whole prompts, node times, source files one step back). PNG, JPEG, WebP; films and GIFs at 6 moments or one (needs ffmpeg), sounds as a curve, texts in pages, SVG and JSON as text. No other file can be reached |
| `list_outputs` | `{mark?: "keep" \| "reject" \| "unmarked", limit?: int = 50, query?, offset?}` | `{outputs: [{path, bytes, modified, mark?}], total, kept, rejected, unmarked}`: the files Graft saved in the folders the Outputs panel lists, newest first, at most `limit` (1 to 500); `total` counts all that fit `mark` `query` (since 0.1.6): every word must be in the file name or the workflow's title; `offset` skips. |
| `mark_outputs` | `{paths, mark: "keep" \| "reject" \| "none"}` | `{marked}`: the marks the Outputs panel shows; it follows at once. No file changes and none is deleted. A path that is no saved output refuses the whole call |
| `list_assets` | `{query?, kind?, tag?, name?, look?: bool}` | words, not JSON: `<assets>`, one line per asset (at most 20), `</assets>`, then `14 more: use other words.` With `name` (`mira`, `@mira.face`) that one, with a line per file; `look`: its pictures as image blocks (at most 4, 512 px), what is said in sounds and the texts. Provisional |
| `edit_asset` | `{do: make\|add_files\|remove_files\|rename\|set\|delete\|undo, name, to?, files?: [{from, label}], kind?, called?, description?, tags?}` | one sentence and the number that takes the change back: `Made @harbour (1 picture). Undo: a_1`. `from`: `output:1` (the newest result of this session's runs, saved files before previews), `node:port` or an absolute path. `undo` with that number in `name` takes back that change and what this session did to the same asset after it. Provisional |
| `close_document` | `{doc?}` | `{closed, kept?}`. Since 0.1.6 unsaved changes are kept and offered at the next start (`kept: true`); a document whose changes cannot be kept stays open and the answer says why. Call `save_graph` first to write the file |
| `set_active_document` | `{doc?}` | `{active}`: the document the user is looking at and the default target of every tool |
| `export_workflow` | `{doc?, path, vendor_plugins?: bool}` | the bundle report: `{path, files[{path, sha256, bytes}], bytes, plugins?}` (`files`: `workflow.graft` first, then every input file; `bytes` their total); `path` is a `.zip` or a new folder; refused (naming the files) when an input file is missing. Since 0.1.7 a `.zip` that is there already is replaced only when it is a bundle of the same workflow. The document records its plugins (`requires.plugins`); `vendor_plugins` also carries the source of every git plugin it pins (`plugins/<host>/<path>@<commit>/`), listed in `plugins` |
| `list_plugins` | `{}` | `PluginInfo[]` (core-api.md §7) |
| `reload_plugins` | `{plugins?: string[], regenerate?: bool}` | `ReloadReport`: what changed, manifests rebuilt, workers stopped, problems per plugin. Open documents see the new node specs at once (`describe_node`, `search_nodes`, `validate_graph`); the tool list is unchanged |
| `plugin_versions` | `{source}` | `PluginVersions {source, url, versions: {tags[{name, kind, commit}], branches[…], default_branch?, head?}}`: tags newest semver first. `source`: a git path (`github.com/owner/repo`, `owner/repo`, any `host/path`, `//subdir`) or a URL (`https`, `http`, `ssh`, `git`, `file`, `user@host:path`) |
| `check_plugins` | `{doc?, path?, graph?}` | `PluginCheck {needs[{name, state: missing\|different, source, version, commit, url?, hash?, installed_version?, installed_commit?, in_store, install?}], satisfied[]}`; `install` is the exact `graft plugin add <source>@<commit>` command (absent for built-in and local plugins Graft cannot fetch) |
| `install_plugin` | `{source, version?, replace?: bool}` | resolves to an exact commit, then asks the user in the app (repository, version, commit); answers `{resolved, installed, report}`. Headless it is denied, and the denial names the command the user can run |
| `plugin_capabilities` | `{source, version?}` | `{resolved, capabilities: {name, version, commit, capabilities[{id, title, detail, risky}], files_read}}`: what the plugin at that commit can do, read from its files (side_effect, pickle_models, network, subprocess, native_code are `risky`; environment, model_downloads are information); the commit is fetched into the plugin store (nothing runs) |
| `plugin_gc` | `{apply?: bool}` | `PluginGcReport {entries[{source, commit, bytes}], bytes, kept, removed}`: store versions that `plugins.lock` does not name and no open document records; `apply: true` deletes them, with no approval (unused copies; a workflow that records one fetches it again) |
| `sync_plugins` | `{doc?, path?, graph?}` | `SyncReport {installed[], failed[[name, why]], remaining: PluginCheck}`: installs every recorded commit that is missing or different, after one question in the app; denied headless |
| `list_models` | `{kind?, arch?, query?, folder?, resolve?, rescan?, limit?}` | name, kind, arch, prediction, dtype, adapter, size, sha256 (if hashed; a folder's content hash), folder, display path Since 0.1.6: `resolve` (a name a workflow asks for) adds `match` (`exact`, `compatible`, `similar`), `rescan` reads the folders again, `limit`; when one file is left of the search its `trigger_words` and `defaults`. |
| `import_model` | `{path, kind?, folder?, name?, how?: copy \| move \| link, start?: bool}` | since 0.1.6. Without `start` what the file is, read from its header (never unpickled), the same file if it is here, the folders it can go to and its name there. With `start` the user is asked (approval `import_model`, never remembered, only their own answer), then the answer has its `list_models` row, or a `preparation` while a long copy goes on. Nothing is overwritten (`taken`: a free name is offered) |
| `list_variables` | `{}` | `[{name, secret, set}]`: the variables of Preferences > Variables (`docs/variables.md`); never a value, plain or secret |
| `list_declared_models` | `{}` | the models plugins declare: plugin, model id, title, kind, arch, folder, required, name, sha256, installed, downloading, size, left to download, source, page, licence, gated, card (the id of its card in the model library) Since 0.1.6 `{query?, missing?: bool, limit?}` cut the list. |
| `list_model_cards` | `{section?}` | the model library (since 0.1.5), first choices first: `ModelCardRow[]` with plugin, card, title, maker, section, summary, tags, pick, and of the version for this PC its label, models, fit (`fits`, `slower`, `processor`, `no_card`), left to download with all it needs, ready, needs_token, licence in one sentence, template. `section`: pictures, video, music, speech, language, upscale, control, 3d or other Since 0.1.6 `limit`. |
| `installed_models` | `{unused_days?, trash?: string[], restore?}` | the models on this PC (since 0.1.5): `files[]` (name, title, kind, size, the `cards` of the library it is a part of, `unused_days`, the titles of the workflows that use it, `in_use`, `kept`: why it cannot go), `copies[]` (names of files with the same content; `not_compared` files are still to be read), `size`, `free`, `recorded_days` (how long Graft has noted uses), `in_trash[]`. `unused_days` leaves only what no run used that long. `trash` moves files (by name) and models (by card) to the system's trash after one question in the app (`trash_models` approval; headless: denied); parts another installed model needs, links, and files in read-only or ComfyUI folders stay, and `report` says which and why. `restore` takes an id of `in_trash` |
| `download_models` | `{plugin, model?}` | downloads after the user's consent (attached: the app's dialog shows size, source and licence and the call waits; headless: denied unless remembered), with progress notifications (bytes); the `ModelDownloadReport`, `is_error` when a model was not installed. A `validate_graph` diagnostic `model.missing` names the declared model in `download: {plugin, model}` |
| `prepare_workflow` | `{doc?, path?, graph?, start?: bool, skip?: string[], instead?: string[], then_run?: bool, wait?: bool}` or `{id, action?: pause\|resume\|cancel, wait?}` | everything a workflow needs before it can run (core-api.md §8b). Without `start` only `{plan}`: nothing is asked or downloaded. With `start` the user is asked once for the whole list (headless: denied unless remembered), and the answer is `{plan, preparation}` as soon as the work has begun; it goes on in the engine, also when the client leaves. `skip` and `instead` name model ids of the plan's rows and their `others`. `wait` answers when it is over or paused, with progress notifications (bytes); `is_error` when a file failed. `id` gives the state of one that has begun |
| `list_downloads` | `{}` | every download (since 0.1.5): `Preparation[]`, a workflow's files, single models, links and the Assistant's, those that are over too until the user clears the list. `prepare_workflow {id, action}` steers one. A link of the user's own is started only in the app |
| `memory` | `{free?: [model name \| "all" \| "results"]}` | since 0.1.6. Card (name, VRAM used and free, busy, temperature), RAM, free disk space for outputs and downloads, loaded models (largest first, `more_models` those left out) and kept results, at most 1,500 bytes; without an NVIDIA card the card fields are missing. `free` unloads; a model in use stays; a name that is no loaded model refuses all. The user is asked when their runs wait |

- **Progress.** When `run` (with `wait`), `job_status` (with `wait`) or a recipe tool carries a progress
  token, the call sends MCP progress notifications while it waits: each job's state (`job <id>: queued`,
  `running`, then `succeeded` / `failed` / `cancelled`, sent at once) and node states and steps
  (`<node>: done`, `<node>: <activity> <step>/<total>`, at most four a second). `progress` counts the
  graph's nodes plus one per job for its end (a running node counts its fraction; loop and map element
  runs are named in `message` but not counted), so it only grows and reaches `total` at the last end.
  Without a token nothing is sent. Client cancellation of the request cancels the job.
- **Recipe tools.** Every graph in the recipes folder (and every open document) with
  `meta.recipe.publish = true` and a non-empty `interface` becomes tool `recipe_<slug>`. Input schema from
  the interface: `Int`/`Float` → number with min/max, `String` with choices → enum (a size input: a `WxH` string with its presets as examples), `Bool`, `Seed` →
  integer or `"random"`, `File<mime>` → path string, `ModelFile` → enum of matching registry names,
  `List<…>` → array of those. Interface inputs only use constant-capable types
  ([types.md §5](types.md)); an image enters a recipe as `File<image/*>` bound to a `LoadImage.file`.
  Calling it runs the recipe's interface outputs (`targets: interface`, below), waits, and returns like `get_outputs`. Folder changes send
  `notifications/tools/list_changed`.
- **Size inputs.** An interface input bound to a size preset (a `String` input with a `custom` choice beside `width` and `height`, as
  `EmptyLatent` has) also takes any `"WxH"` within the node's width and height limits: a preset when the node offers it, else
  `custom` with that width and height. The same in `run`, a recipe tool and `graft run --input size=1920x1080`. The compiler makes
  the size exact for every way to ask (core-api.md §5, exact sizes): 1080 for FLUX, which samples multiples of 16, is sampled
  as 1088 and cropped back.
- **Type fields.** The node type is `type` in every input and result (also in error JSON); `ty` is still read as `type` in
  `describe_node` and in `add_node` / `insert_on_link` ops. `crates/graft-mcp/tests/agent.rs` calls every tool and checks it.
- **The tool list is what an agent has.** The examples in the description of `edit_graph` build a text-to-image graph from an
  empty document as they stand (tested). Its schema leaves out the ops only the app sends (`paste`, `restore`, `set_requires`,
  `set_run_count`, `set_viewport`) and the `widget` of an interface input; both are still read.
- **Approvals.** Downloads, plugin installs from git, environment builds and an agent's runs with side-effect
  nodes raise an `ApprovalRequest` (side-effect nodes in runs from the app or the command line just run; removing
  unused plugin versions asks nothing). Pickle model files (`.pt`, `.pth`, `.ckpt`, `.bin`: detectors, upscalers, SAM,
  annotators) need no approval in the app, the CLI and MCP: the nodes read them weights-only and refuse a file that holds more. The policy (`crates/graft-core/src/approvals.rs`), in order:
  1. **Remembered approvals** (`<data>/approvals.json`, keyed by kind and the hash of the subject: URL or
     repo, plugin, environment, `node:effect`) are honoured by every engine, attached or
     headless. Only the app writes them, when the user ticks "remember".
  2. **Attached** (an app engine): the app shows the request and the tool call waits (timeout → denied). A run waiting
     here has no job yet and is stopped by giving up the call: Stop in the app (which also refuses other clients' waiting
     runs), Ctrl-C in `graft run`, or cancelling the MCP request. The run ends at once and the question goes away.
  3. **Headless `graft run`**: the user's own invocation may grant consent with
     `--approve sync_environment[=<environment>]`. Any other kind is refused with the reason: `side_effect` and
     `load_unsafe_model` need no approval, and `download` and `install_plugin` are asked for by their own commands (`graft models
     download`, `graft plugin add` / `sync`). Grants travel in
     `RunRequest.approvals`, count only for requests with origin `cli`, last for that invocation and are
     never persisted. `graft env sync` is itself consent for the environment it names.
  4. **Headless MCP** denies everything not already remembered or allowed, with a message naming
     Preferences > Agents and Approvals ("Agent actions": Allow approves an agent's requests without a question). MCP
     tools have no approval input, and grants carried by an MCP-origin request are ignored: MCP requests
     cannot carry grants. Origins are what a client says it is: policy for well-behaved clients, not a
     security boundary.
  Since 0.1.6: the Assistant asks before it starts more than 8 runs with one call (`runs` `start`; "Agent actions" can allow it); an MCP client or the
  Assistant that would cancel the user's runs, put its own before them or free memory while they wait asks (`runs` `cancel`, `first`, `free_memory`);
  a program in the chat asks once per chat before it sees results it did not make (`result_read`); `import_model` asks with `start`. Only the
  user's own answer grants the last three groups, none of them is remembered, and headless they are refused.
  Since 0.1.7: `sync_plugins` and `graft plugin sync` install from the repository; when it cannot be reached and the workflow's bundle has a copy of
  the code, the app asks `install_from_bundle`, which only the user's own answer grants, each time. Without the app it is refused.
  Since 0.1.7 a program of another vendor in the assistant's chat asks `file_use {agent, goes_to?, file}` before an edit (a preview too) or a run with other
  values brings in a file or folder that the workflow does not read yet: once for each and chat, never remembered, only the user's own answer grants it.
  Not asked: what is in the workflow's folder, an attachment, a result it made or was given. Neither the model on this PC nor an MCP client is asked.
  `side_effect` has `sites`, `files` and `at_run` since 0.1.7: a remembered yes is for that node, effect, sites and files. With `at_run` (an address only
  the run knows) nothing is remembered. What an earlier Graft remembered for a side effect is asked once more. A grant still names `<node>:<effect>`.

  A Ui-origin `download_models` with `asked: true` (the app's Download click, after showing size, source and
  licence) needs no second approval.

  So a graph with a pickle detector runs headless with no `--approve` at all.
- **Assets.** What a caller sees is decided by its `Access` (`crates/graft-mcp/src/assets.rs`): the model on this PC (`Reader::Here`, everything,
  nothing asked), a program in the assistant's chat (`Program`) or an MCP client (`Client`). For the last two: name, type, labels and version of the
  assets the open workflow uses, and name, type, labels and description of one the user named in a message, need no question; the list
  (name, type, tags, 200 characters of the description) is the approval `asset_read` without a name, once per connection or chat; pictures, transcripts and
  texts are `asset_read` with a name, whose `details` hold all that a yes sends (`{asset, files: [{label, kind, sha256}], texts: [{label, text}]}`), asked again
  when there is something new in it. Never sent: original files, sound, video, paths, file names, sizes and lengths, earlier versions, the workflows that use an asset.
  A name nobody told the caller is answered only after the question about the list, also when there is none. In `get_graph` the `assets` table
  has version, type and labels only, and a path into the library is replaced in every answer. `edit_asset` that deletes, removes or replaces asks
  `asset_change {action: delete|remove_files|replace_files, name, asset, files?}` with `details {asset, files, used_by}`. An MCP client's questions follow "Agent actions";
  in the chat the user alone answers `asset_read`. It is never remembered. Refusals begin with `denied: `.
  A result that is an asset as it is (an Asset node, or a node that reads a file of the library, before a preview or save node with no node that takes a
  model between; `crates/graft-mcp/src/shown.rs`) is `asset_read` for that file; after a no its place says "not shown: …". A `graph` that came from `get_graph` can be
  sent back: its stripped `assets` entries are filled in again from the open workflow. Problems and refusals say nothing of a LoRA or a file name of an asset, and nothing
  of an asset the workflow does not use. `export_workflow` always leaves the files of assets out.
  The user's words stand between `<assets>` marks as JSON strings on one line, with `<` and `>` replaced.
- Agents get no live remote-API calls through Graft (no such nodes exist).
- **`graft mcp --chat`** (hidden) is started by the program that answers in the assistant's chat ([outside-agents.md](../outside-agents.md)), never by hand: it
  passes stdin and stdout on to the app's socket in `GRAFT_CHAT`, with the session's key in `GRAFT_CHAT_KEY`. The app serves the assistant's tools there.
- **In the app.** The built-in assistant calls the same tools in the process: `graft_mcp::call_tool` with a `Call` whose
  `Caller` gives the name (`graft_core::ASSISTANT`, "Graft Assistant"), takes the progress and says when to stop. With
  `Call.doc` set every tool works on that document, and a `path` or inline `graph` is refused; `Call.turn` makes its edits
  one undo step (core-api.md §3). An MCP client that calls itself "Graft Assistant" is shown as "Graft Assistant (MCP)".
- **Implementation notes.**
  - Arguments: unknown fields are refused (`invalid arguments for <tool>: unknown field …`), so a tool can never be handed approval grants; `edit_graph` names the failing op (`ops[2]: …`). Every error meant for the agent is a tool result with `is_error` (the display sentence first, then the structured `CoreError` as JSON); only an unknown tool name is a protocol error.
  - `set_selection`: `op` is the op name with `items` beside it, or the whole `SelectOp` object. `run.targets` is a list of node ids, `"interface"` or `"all_outputs"`; `count` is 1 to 9999 (outside that the run is refused); a random seed is new every run, an increment seed goes up by one per run, a fixed seed stays. Requests always carry origin `mcp{client}` (the client's name from `initialize`) and no grants.
  - `run` with `wait`, `job_status` with `wait`, and a recipe call whose job did not succeed, return `{job_ids, status, jobs: [JobSnapshot…], approvals?}` (`job_status`: the snapshot, plus `approvals` and `timed_out`); `is_error` is set for a failed or cancelled job and the engine's error message (including a denial's explanation) is verbatim. `approvals` lists each request raised for this session with its state (`requested`, `approved`, `denied` + reason). Attached, the progress message reads "waiting for approval in the Graft app: …".
  - Progress: `progress` counts nodes (a running node adds its step fraction; values only grow), `total` is the node count of the jobs, `message` is `node: activity step/total`. Cancelling the request cancels the waited jobs. When the queue pauses, a message says so; `job_status` of a job that waits has the reason in `paused`. A pause for disk space is waited out; when the user, an agent or a fault paused the queue and none of the waited jobs runs, the call is answered after a few seconds with `status: queued`: the jobs stay in the queue, `job_status` with `wait` waits again.
  - `get_outputs`: one JSON block (every output with path, `kind` (`saved`, or `preview`: a file in the session folder, `<data>/tmp/session-<pid>/<job>/`, removed when the engine exits, or earlier to make room: `removed` is then true and `thumbnail` says "preview no longer kept"; the files a call names stay for five minutes), manifest, mime, size, dimensions, `text` for a text result up to 64 KiB; `image_block` names its image block) plus PNG image blocks for `image/png` outputs, downscaled to `max_side` (16–2048, default 512), at most 8 blocks, sources over 64 MiB by path only. Other image types and all media are listed by path.
  - Recipe tools: built from `list_recipes` (every entry that declares an interface; the engine lists published recipes) and from open documents with `meta.recipe.publish`; an open document replaces a recipe of the same slug. `Seed` accepts an integer or `"random"` (sent as `{"mode": …}`), `ModelFile<kind>` is an enum of registry names (sent as a `ModelRef` with name and kind), `File<mime>` is a path string (sent as `{"path": …}`); types without a constant form are left out and named in the description. The server watches engine events (recipes, models, documents opened/closed, interface or meta changes) and sends `notifications/tools/list_changed` when the tool list or a schema changed.

## 3. CLI (`graft`, clap)

```
graft [<workflow>…]                          start the GUI (a name that is neither a command nor a file: exit 4)
graft run <graph|png> [--input name=value]… [--set node:port=<json>]… [--target n1[,n2]]…
                       [--count N (1-9999)] [--out DIR] [--cache use|refresh|off] [--json] [--logs] [--attach | --headless]
                       [--approve sync_environment[=<env>]]…
                       [--each <glob|csv> | --watch <folder>] [--each-input NAME] [--skip-existing]
graft validate <graph> [--json]                  also what each name of an asset becomes (not in the JSON, which is the list of problems)
graft mcp [--attach-only | --headless]
graft nodes list [--json] | graft nodes describe <type>     (a full id or a unique short one: Sampler)
graft models scan | list [--kind K] [--folders | --files] [--json] | hash <file|folder>
graft models declared [--json]                       what plugins declare: size, source, licence, installed or not
graft models download <plugin> [<model>] [--yes] [--json]   prompt (size, source, licence), then resumable, hash-checked download
graft models cancel <plugin> <model>                 stop a download in the running app (it resumes next time)
graft models token set | clear | status              the Hugging Face token for gated models (OS keychain only; set reads stdin)
graft env status [--json] | plan [--json] | sync [<plugin>] [-v]      status: id, state, Python version, interpreter, plugins; sync <plugin>: plans and builds that one only
graft env gc [-y]                                delete environments no plugin uses (lists them with their size, asks; the one of a plugin that is turned off stays)
graft assets list [<words>…] [--kind K] [--tag T] [--json]
graft assets show <name> [--json]                its files and where they are, and the workflows that use it
graft assets add <file>… --name N [--label L]… [--kind K] [--called W] [--description W] [--tag T]… [--link]
graft assets edit <name> [--rename N] [--kind K] [--called W] [--description W] [--tag T]… [--add FILE [--label L]]… [--remove LABEL]… [--link] [-y]
graft assets delete <name> [-y]                  asks; it waits 30 days in Deleted
graft assets export <name>… -o <file> [--all-versions] | import <file>     .assets.zip, or a Character card
                                                 a no to a question of these is exit 3, a name that is not there exit 1
graft storage status [--json]                    previews and disk cache with their limits, the free space, whether the queue is paused
graft storage clear previews|cache [-y]          delete the temporary files nothing uses, or empty the disk cache (asks; saved outputs stay)
graft storage details-files [on|off]             whether runs save <file>.graft-manifest.json beside each output (off unless turned on; config [outputs] details_file)
graft graph migrate <in> [-o|--output <out>] | graph from-png <png> -o|--output <out>   from-png refuses an existing <out>
graft graph export <graph|png> <out.zip|folder> [--vendor-plugins] [--assets include|leave-out]   portable bundle: the graph, every input file it names (and the git plugins' sources)
graft graph import <bundle.zip|folder> [--into DIR]  unpack, print the workflow document's path
graft plugin new <name> [--dir D] [--no-build] [--toolkit]   scaffold a plugin that runs as is (name: acme.hello); --toolkit: one that uses graft_core.toolkit and shares the core pack's environment
graft plugin add <git path | URL | git repo path>[@version] [--version V] [--pin] [-y]   resolve, show repo/version/commit, ask, install
graft plugin add <folder> [--link] [-y]               copy (or link) a plugin folder
graft plugin versions <git source> [--json]          tags and branches
graft plugin update <name> [--to V] [-y]             newest version its request allows (pinned or an exact tag/commit: a note, exit 0; --to: that one, unpinned)
graft plugin pin <name> <version> [-y]               install that version and keep it there
graft plugin gc [-y]                             delete store versions nothing uses (lists them with their size, asks; MCP plugin_gc apply does not ask)
graft plugin sync <workflow> [-y]                    install what a workflow records (requires.plugins)
graft plugin list [--json] | remove <name>
graft plugin reload [<plugin>…] [--no-regenerate] [--json]
```

Git plugins (core-api.md §7a). A source is a git path, a GitHub shorthand `owner/repo`, any `host/path` (a loopback host is fetched over plain `http`), an optional `//subdir`, a full URL or a local repository; `@version` (or `--version`) is `latest` (default), `v1` / `v1.2` (newest matching tag), an exact tag, a branch or a commit (abbreviated is fine). `plugin add`, `update`, `pin` and `sync` print the repository, version and exact commit and ask `[y/N]` on stderr, reading the answer from stdin (`-y` / `--yes`: the command line is the consent; no answer is a no). The install fetches exactly that commit into the store and records it in `<data>/plugins/plugins.lock`; `remove` deactivates it (the store keeps the files). `graft run` on a workflow whose `requires.plugins` names a plugin that is missing or installed at another commit fails with exit code 2 and one `graft plugin add <source>@<commit>` line per plugin plus `graft plugin sync <workflow>`. Git runs non-interactively with timeouts (60 s to list refs, 600 s to fetch; `GRAFT_GIT_TIMEOUT` seconds overrides both).

Plugins. Without `GRAFT_PLUGIN_DIRS` the built-in packs are `python/plugins` of the Python root, found by one lookup shared with the worker (`GRAFT_PYTHON_ROOT`, else `python` beside the executable, `../share/graft/python`, `python` in a folder above the executable, then the checkout the binary was built from while it exists; never the working directory); a command started without them fails once, naming the folders searched; the user's plugins live in `<data>/plugins` (`plugin add` installs there, `plugin list` shows built-in, pack and installed plugins with source, environment and problems). `plugin new` writes `pyproject.toml`, `src/<pkg>/nodes.py` (an example node), `example.graft`, a README and `graft-plugin.json`, then builds the plugin's own environment (naming the plugin is the consent to what that downloads), its manifest and its `uv.lock`; `--no-build` skips all three. Every plugin command goes through the engine that serves the data directory (the app, `graft mcp`, or an in-process one), so `plugin reload` updates the running engine and its open documents. A `.zip` bundle given to `graph import` is unpacked next to itself unless `--into` names a folder; `graft run` / `validate` read relative input files (`inputs/…`) next to the graph file, so an imported bundle runs from any directory.

`run` prints one progress line per node on stderr (or JSON-lines `EngineEvent`s on stdout with `--json`)
and the output paths at the end. Default is attach-if-running, else headless; `--attach` submits to the
running app's queue (outputs appear in its Outputs panel). Exit codes: 0 success, 1 run failed, 2 validation
errors, 3 cancelled (Ctrl-C cancels the job; a second Ctrl-C kills workers), 4 usage error.

**Implementation notes.**
- `run` / `validate` read the file (or the graph embedded in a PNG, with a fresh graph id) and submit it as `GraphSource::Graph`, so attaching never opens documents in the running app. `--input name=value` / `--set node:port=value`: the value is JSON when it parses, else text. `--targets` takes node ids or `interface`: an interface run writes each interface output through a node added for it (Save Image and Save Audio into the outputs folder, Preview Text with the text in the record, Preview Mask, Preview Latent, else Preview Any; a file an output node made is that node's record), which is also how recipe tools run. `--out` sets the outputs folder of a headless run (a node's own `folder` input goes first; a relative one is inside it) and copies the files of an attached one; without it, a graph file inside a project folder (a `graft-project.json` in its folder or up to four folders above) writes to `<project>/outputs`, as in the app, and `--skip-existing` looks there. A relative `{"path": …}` in `--input` / `--set` is read from the current directory when the file is there; a plain number for a `Seed` input is that seed in fixed mode. Side-effect nodes run (the command line is the user's own run); `--approve side_effect` and `--approve load_unsafe_model` are refused with that reason (exit 4).
- Batch runs: `--each` takes a glob (`*`, `?`, `**`), a comma-separated list of files and globs, or a single `.csv` file, `--watch` a folder. A CSV is read as rows (RFC 4180: a header row naming the columns, quoted cells with `""` for a quote): the column named like the file input (`--each-input`, else the graph's only file input) holds the file, else the first column does; a relative file is read from the CSV's folder; every other named, non-empty cell of the row is applied as `--input <column>=<cell>` for that run (JSON when it parses, else text), over the command's own `--input`s. A missing file in any row fails the command before the first run. The graph runs once per file, sequentially, with the file as the interface input named by `--each-input` (default: the graph's only Image, Video, Audio or File input; several: the flag is required). Every node with a `filename_prefix` input at the top level of the graph gets the input file's stem, so outputs are `<stem>_NNNNN.<ext>` (inside a `Map`, wire `Path stem` into the prefix). `--skip-existing` skips a file when a folder the run saves into (a save node's own, else `--out`, else the configured one) already holds `<stem>_<digits>.*` or `<stem>.*`. A file that fails is reported and the rest run; the exit code is the worst one (1 when any failed, 3 when cancelled). `--watch` runs files that appear in the folder (hidden and `.part`, `.tmp`, `.crdownload` files are ignored, a file is taken once its size stops changing) until Ctrl-C; files already there run only with `--skip-existing`.
- Portable mode: a file named `graft.portable` next to the executable keeps the user configuration (`config.toml`) and the data folder (`data`) next to it; `GRAFT_*` variables still win. In a copy that updates itself on Windows the marker goes next to `Update.exe`, one folder above the program: an update replaces the program's folder (`current`) as a whole. A marker, data, workflows and configuration found in `current` are moved up at the start and by an update; when that fails the copy gets no updates. Anything else in `current` that Graft did not ship moves to `My files` beside it before an update (`graft_core::program_folder`).
- `graph export` of a workflow that uses assets needs `--assets`: without it nothing is written and the sentence names the assets and both choices (exit 1).
- `validate` (and MCP `validate_graph`) is the run's pre-flight (core-api.md §4): what it reports as an error is what `run` refuses. `run` prints the pre-flight's warnings on stderr before it starts (ports it `--set`s left out) and, when refused, the errors with exit 2.
- Output: one stderr line per node state change (`[i/n]` prefix with `--count` > 1), the output paths on stdout; `--json` prints one `EngineEvent` per line on stdout for this run's jobs (previews left out; logs and worker states only with `--logs`, which prints them on stderr without `--json`) including approval events. Logs go to stderr (`GRAFT_LOG`, default warn). A missed `job_finished` event is made up from `job_status` polling.
- Default mode attaches when an engine serves the data directory (app or another headless process), else starts a headless `LocalEngine`. `run`, `mcp`, `env sync` and `env gc` also serve the socket and hold the engine lock (so a second command attaches and an app can take over); `validate`, `nodes`, `models` and `graph migrate` do not. `models scan` / `env` work on an in-process engine; with an app running, `models scan` says the app keeps the index current and `env sync` and `env gc` refuse (the lock is taken).
- Ctrl-C: the first cancels the jobs and waits for them (exit 3); the second exits at once (exit 3) and the workers die with the host (parent-death signal / job object).
- `graft` (GUI): asks a headless engine to hand over, builds the app `LocalEngine`, opens the handed-over documents (unsaved ones through the core recovery file the headless engine wrote in `ServeOptions::before_handover`, clean ones from their file), serves the socket, then runs the UI. With files named and an app already running for the data directory, the running app opens each file in a tab (`open_document` over the socket) and the command exits 0; without files it is refused with a message.
- `graft mcp` headless wraps its engine in a `SwitchEngine`: after `handed_over()` it connects to the app, maps the document ids the agent holds to the app's (same title and path), keeps one event stream, sends `tools/list_changed` through the recipe watcher and flips the attached state of the instructions and progress wording.

Windows console: one GUI-subsystem `graft.exe` that attaches to the parent console for subcommands
(`AttachConsole(ATTACH_PARENT_PROCESS)`) so double-clicking never flashes a console; a separate
console-subsystem `graft-cli.exe` is the installer's option if prompt-return behaviour is a problem.
