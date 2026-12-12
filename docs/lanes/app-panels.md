# Lane app-panels — notes

Owned by the app-panels lane (see [PLAN.md](../PLAN.md) §3): the output viewer/gallery (A6) and the
model browser, log console, app mode, approval dialogs and start screen (A7), each as its own module in
`crates/leaxer-ui`. Lane app owns the tokens, canvas, node widgets, inspector, run state and queue.
Each package agent appends one section: what was built, evidence under `$LEAXER_EVIDENCE_DIR/<package>/`,
deviations, inbox requests handled, open items.

## A6: output viewer

Built (`crates/leaxer-ui/src/viewer/`, every file under 700 lines; examples `viewer_app`, `viewer_samples`):

- `png_meta.rs`: a PNG chunk scanner that reads the header and the two `leaxer.manifest` / `leaxer.graph` iTXt chunks without decoding pixels (the core crate's `graph_from_png` is still a `todo!`). Dropped files are untrusted: file size, chunk length and the inflated text are bounded (512 MiB / 32 MiB), pixel decode is bounded (16384 px side, 1 GiB). Also the writers used by the sample tool and the mask painter.
- `item.rs`: `OutputItem` from an engine `OutputRecord` or from a path alone. Manifest = sidecar `<file>.leaxer-manifest.json`, else the embedded one; graph = embedded `leaxer.graph`, else the manifest's. Thumbnails are decoded off the UI thread; full pixels only for A and B. Folder scan (newest first, 400 max).
- `panel.rs`, `actions.rs`, `render.rs`, `views.rs`, `table.rs`, `gallery.rs`, `ui.rs`, `keys.rs`, `options.rs`: `OutputsPanel` replaces the Outputs placeholder (same panel name `leaxer.outputs`, so persisted layouts keep working). It lists outputs from three sources: the outputs folder (engine config, else `LEAXER_OUTPUT_DIR`), `JobFinished` events from the engine bridge (saved outputs only), and files opened with the dialog or dropped on the window.
- Gallery: click selects A, Ctrl+click or right click selects B, arrow keys step A. Modes: View, Side by side, Wipe (drag the divider), Difference (per-channel absolute difference, gain 1/4/16, mean / max / share of changed pixels), Manifest diff, Mask. Zoom about the cursor on the wheel, drag to pan, Fit and 1:1.
- `manifest_diff.rs`: field-by-field diff of two manifests grouped as node inputs (from the resolved graph), seeds, models, plugins, workers, run (versions, cache, timings); output file hashes are left out. Single-output view when only A is selected.
- Reuse seed: one button per seed in the manifest (up to three); copies the value and emits `ViewerEvent::ReuseSeed { node, seed, source }`.
- PNG drop: the shell root accepts `ExternalPaths`, shows the Outputs panel, opens the file, and if it carries a graph validates it with `GraphDoc::load` and emits `ViewerEvent::RestoreGraph { graph, source }` (notice: title, node and link counts). "Restore graph" does the same for any output.
- Mask painter: round brush with paint / erase, size buttons and `[` `]`, invert, clear, coverage readout; saves an 8-bit grayscale PNG (white = masked) to `<output dir>/masks/<name>-mask-<n>.png` and emits `ViewerEvent::MaskSaved`.
- `File<mime>` without a built-in viewer (anything but PNG) shows a card with "Open with system app" (`xdg-open` with the canonical path); every output also has that button.
- Compact layout (panel narrower than 2.2 panel minimum widths, i.e. in a dock): small thumbnails, two gallery rows at most, side by side stacks vertically.
- Wiring in shared files, additive: `lib.rs` (`pub mod viewer`, `viewer::install_keys`), `panels.rs` (`PanelSet` holds the `OutputsPanel` instead of a placeholder, logs `ViewerEvent`s, `drop_files`), `shell.rs` (one `on_drop`). `Cargo.toml` of the crate: `png` (workspace) and `flate2 = "1"` (already in the lockfile).
- `examples/viewer_samples.rs` writes a sample folder in the documented layout (PNGs with both iTXt chunks plus sidecars, a plain PNG, an RGBA PNG, a WAV with a sidecar); `examples/viewer_app.rs` opens the panel alone or the whole shell (`--shell`) with presets (`--outputs`, `--select-a/-b`, `--mode`, `--wipe`, `--drop`, `--live`).

Evidence ($LEAXER_EVIDENCE_DIR/A6/, all looked at; nested headless compositor under the display lock, as in A1/A2; pointer input from the virtual-pointer client, keys from `wtype`). The images are real SDXL renders from the nodes lane's N1 evidence; the manifests are samples written by `viewer_samples` in the documented format, so they do not describe how those renders were made (the first three do match their sampler names; the others are stand-ins). No engine run existed for A6.

- `modes-2000-s1.0-{1-view,2-side,3-wipe,4-difference,5-manifest-diff,6-mask}.png`, `modes-2000-s1.5-*.png` (3000x1800 physical), `modes-900-s1.0-*.png`: every mode, A = euler/normal, B = dpmpp_2m/karras with a LoRA, seed and steps changed. The manifest diff shows the added LoRA node and model (green), changed sampler, scheduler, steps, cfg (orange), and the plugin version.
- `v-view-{fit,zoomed,panned,actual,fit-again}.png`: real wheel zoom (3 notches), a real drag pan, the 1:1 button and Fit. `v-view-alpha.png`: an RGBA output over the checkerboard. `v-view-file.png`: the WAV output with no viewer (card with the system-app button).
- `v-cmp-{side,wipe-mid,wipe-left}.png`: side by side and a real drag of the wipe divider. `v-cmp-diff-{x1,x4,x16}.png`: the Gain button cycling; `v-cmp-diff-seed.png`: difference against a different seed. `v-cmp-manifest*.png`: the diff for a sampler-only change (two rows) and a seed change (node input and seeds sections).
- `v-mask-{empty,painted,erased,bigger-brush,saved}.png`, `v-mask-saved-file.png`: real drag strokes, Erase, three `]` key presses, Save mask; the saved PNG is the mask (looked at: matches the strokes, erased notch included).
- `v-reuse-reuse-seed.png` + `v-reuse-events.txt`: the button's notice and the emitted `ReuseSeed` event. `v-reuse-system-app.png` + `v-reuse-xdg-open-stub.txt`: the system-app button on the WAV; a stub `xdg-open` first in PATH recorded the canonical file path (a real opener would have opened a window, which the rules forbid).
- `v-drop-restore.png` + `-events.txt`: a PNG with an embedded graph, delivered through the same `drop_paths` the window drop uses: "Restored graph ... 8 nodes, 10 links" and the `RestoreGraph` event with the parsed document. `v-drop-nograph.png`: a plain PNG gives the "carries no embedded graph" warning.
- `v-live-job-{before,after}.png`: a `JobFinished` event on the bridge's channel adds the output at the front of the gallery without changing the selection.
- `v-shell-outputs-tab-{2000,1300}.png`, `v-shell-narrow-sheet.png`: the panel inside the real shell as a right dock tab (wide, medium) and in the narrow overlay sheet (compact layout).

Deviations and notes:

- A real file drop from another program was not exercised: the nested compositor has no way to start a data-device drag, so `--drop` calls the same `drop_paths` function the shell's `on_drop` calls.
- `ViewerEvent`s have no consumer yet: `RestoreGraph` needs a document open path (`DocSource`/core session, A3) and `ReuseSeed` an edit of a node input; both are logged with tracing and visible in the notice. Request sent to the app lane inbox.
- Viewer-specific sizes are derived from existing tokens (thumbnail 72 x 1.5, compact width 2.2 x panel minimum); no new tokens were added because the tokens crate belongs to the app lane. `cargo xtask check-tokens` is clean.
- Image formats: only PNG is decoded (the workspace `image` build has the `png` feature only); other image mimes get the system-app card.
- Mask output goes next to the source image; wiring it to a `LoadImage`/mask input is the canvas side's job (`MaskSaved` carries the path).
- The Outputs tab shares the wide layout's right dock with the Inspector, so the panel is only ~380x570 there; the medium layout gives it the whole right dock. Layout proportions are A8's.

Inbox: `app-panels.md` held no requests. Sent: `app.md` (consume `ViewerEvent`; viewer tokens).

Open items: consumers of `ViewerEvent` (A3/A7/A8, first-light); live runs end to end (checked in A7/A8 and first-light); the model-browser, log, app-mode, approvals and start screen belong to A7.

## A7: models, log, app mode, approvals, start screen

Built (`crates/leaxer-ui/src/{models,logs,appmode,approvals,start}/`, every file under 700 lines; example `panels_app`):

- `models/`: the model browser over the engine's model registry: kind filter chips, search, badges (architecture, prediction type, precision, adapter, unsupported, pickle), the matched detection rule as a tooltip ("why"), a hashing progress strip (smallest files first, polled while files wait), a details pane (header metadata, sha256, copy hash, reveal, add loader) and drag-to-create-loader (`LoaderRequest`, `ModelDrag`). Under the no-sidebar layout it appears in two shapes, both wrappers over the same `ModelsPanel` entity:
  - **Models dialog** (`dialog.rs`): a floating, non-modal window (status bar "Models" or Ctrl+5; Escape or the close button closes it). It has no scrim so a row can be dragged out of it onto the canvas.
  - **Loader picker popover** (`ModelsPanel::picker`, `picker_popover`, `Shell::show_model_picker(kind, current, at, ..)`): one model kind, search, badges, why tooltip, hashing strip, the current value highlighted, no details or drag; a click picks (`ModelsEvent::Picked`) and closes, an outside click or Escape closes. Closing returns focus to the shell.
- `logs/`: the Log tab in the bottom dock: level toggles (debug off by default), worker/source tag chips with counts, search, pause, copy, auto-follow.
- `approvals/`: modal dialog per request (download, install plugin, sync environment, side effect, load unsafe model) showing who asked (this app, the CLI, or the named MCP client), "remember" checkbox, Deny/Approve, keyboard (left/right/tab/enter/escape), a status bar entry for waiting requests and the remembered approvals list with Forget.
- `start/`: start screen with the template cards (model slots filled from the registry), recent graphs, New graph / Open / Close; opening a graph hands it to the engine as the active document and enters app mode when it declares inputs.
- `appmode/`: the form from the graph interface (groups, text, prompt, select, slider, number, toggle, seed with fixed/random/increment, model slots), Run (starts a job on the engine), live status, and the outputs viewer (the A6 viewer) beside the form (below it at narrow widths).
- Shared files, additive: `lib.rs` (mods, `Launch.models_dialog/model_picker`), `shell.rs`, `panels.rs`, `actions.rs`, `arrangement.rs`, `layout_store.rs` (layout version 2), `bridge.rs`.
- No-sidebar layout, the parts that were mine: the Models side panel and the left dock are gone (`arrangement.rs`), Outputs moved to the bottom dock (Queue, Outputs, Log), `ToggleLeftDock` and its shortcut removed, the narrow left sheet removed, `PanelKind::Models` is no longer docked (its name stays registered so old persisted layouts do not break; the layout version bump discards them anyway).
- `examples/panels_app.rs`: `--models`, `--picker KIND`, `--start`, `--app-mode`, `--template N`, `--graph FILE`, `--approval KIND [--origin ui|mcp:NAME|cli] [--approval-after N]`, `--no-engine --feed log|approval`, `--check-templates`.

Evidence ($LEAXER_EVIDENCE_DIR/A7/, all looked at; nested headless compositor under the display lock, pointer from the virtual-pointer client, keys from `wtype`; real engine with the real model folders for the models shots; the earlier single-layout shots were deleted and re-shot in the no-sidebar layout):

- `models-dialog-2000-s1.5.png`, `models-dialog-900-s1.0.png`, `models-dialog-closed-2000-s1.0.png`: the dialog at two widths and scales, then closed with its close button. `models-kind-filter-*`, `models-search-flux-*`: kind chip "checkpoint" and the search "flux". `models-details-*`: a selected row with the details pane. `models-why-tooltip-*`: the rule tooltip. The hashing strip with its counter is visible in every dialog shot (it counts up between shots).
- `models-drag-mid-2000-s1.0.png` (the drag ghost over the canvas) and `models-drop-log-2000-s1.0.png` (the drop on the canvas logged as "loader requested through a drop on the window: ... LoadCheckpoint, input ckpt" in the Log tab).
- `picker-open/-search/-picked-closed/-picked-log-2000-s1.0.png`, `picker-900-s1.0.png`: the checkpoint picker, a typed search, a click on a row (popover closes), and the log line "model picked: ... (checkpoint)" reached with Ctrl+6 afterwards (this exposed a focus bug, fixed: focus returns to the shell when an overlay closes). 900 px shows the lora picker.
- `log-tab-2000/900`, `log-debug-on-*`, `log-level-filter-*`, `log-worker-tag-filter-*`, `log-search-*`: the Log tab in the bottom dock on a synthetic event feed (all levels, several sources).
- `approval-pending/-remember-checked/-approved/-remembered-list/-download-2000`, `approval-download-900`, `approval-denied-mcp-2000`: a download approval, ticking "remember", approving, the remembered list; an MCP-origin plugin approval denied ("the MCP client ..."). The requests came from a real `request_approval` call on the engine.
- `start-screen-2000-s1.0/-s1.5/900`, `template-opened-app-mode-2000/900`: the start screen at both scales and widths; a template opened into app mode with the checkpoint slot filled from the real registry.
- `appmode-form-2000/900`, `appmode-edited-2000`, `appmode-run-done-2000`: the form for a std-nodes-only graph, an edited value, and a run started from the Run button that ends with "Finished: 0 outputs." (that graph only produces values; see open items).

Deviations and notes:

- Escape could not be verified in the harness: `wtype` Escape does not reach the app at all (it fails the same way on the approval dialog and the start screen, whose handlers pre-date this pass). Escape is wired in three places (a shell-level `CloseOverlay` action bound to Escape, a capture action on the panel for the focused search field, a key handler); the close button, an outside click on the popover and a pick were exercised for real. Keyboard shortcuts via Ctrl+digit work in the harness.
- The pointer in the harness stops working about 8 to 10 s after launch (every click scripted later is ignored, keys still work), so every click script runs inside the first seconds.
- A shared cargo target directory across worktrees produced stale rlibs for `leaxer-tokens`/`leaxer-types` in a workspace build; building this worktree with its own target directory is clean.
- The top row (menus, run icon, tabs), removal of the Inspector side panel, the node hover card and inline errors are A8/A4/A5 per the app lane's ruling request; the Window menu entry for Models does not exist because there is no menu bar yet. The Models dialog is reachable through the status bar entry and Ctrl+5 (action `ShowModels`) until the menu lands.
- Running a template needs a GPU and models, which this lane does not use; no model was run.

Inbox: `app-panels.md` held the no-sidebar and title-bar decisions: the Models panel removal, the Models dialog and the picker popover are DONE here; the menu row, tabs, bottom-dock-only layout, inspector removal and status bar content belong to A8/A4/A5 (listed in the app lane's ruling request). Sent: `app.md`.

Open items: (1) canvas integration of the picker: a loader node's model field calls `Shell::show_model_picker` (or mounts `ModelsPanel::picker` + `picker_popover`) and applies `ModelsEvent::Picked(entry)` as a `SetInput`; dropping a `ModelDrag` on the canvas must create the loader from `LoaderRequest` (today it is logged); (2) the Window menu item for Models and the menu row (A8); (3) app mode lists value outputs only as chips: showing them needs `RunEvent::NodeOutputs` (core lane) and file outputs go to the Outputs viewer; (4) `ViewerEvent` consumers (A6 item) are still open.

## A7 gap pass: loader drop and picker, file output in app mode, Escape

Gaps closed (all five from the review):

1. **Drag to create a loader.** Dropping a `ModelDrag` on the window now adds the loader node: `PanelSet::add_loader` calls the new `CanvasView::add_loader` (`canvas/loader.rs`, a new file in the canvas module with one `mod` line; the canvas has no other public edit API) which applies `LoaderRequest::transaction` at the pointer as one undoable edit and selects the node. The Models "Add loader" button goes through the same function (canvas centre). The bridge log says what happened (added, or the refusal).
2. **Loader picker has an effect.** `ModelsEvent::Picked` now calls `PanelSet::model_picked`, which turns the entry into a `LoaderRequest` and `CanvasView::set_loader_model` sets the model on the selected loader node of the same type (one `SetInput`, undoable). A new action `PickLoaderModel` (Ctrl+7, "Choose the model of the selected loader node") opens the picker for the selected loader's model kind; with no single loader selected it logs a warning. Still UNMET: the picker is not mounted on the model field inside the node card itself (a click on the field opening the popover). The card widgets belong to the app lane; the exact request is in app.md (open the picker from the loader field and apply `ModelsEvent::Picked` through `CanvasView::set_loader_model`).
3. **App mode run with a file output.** A CPU graph (`examples/fixtures/save-image.leaxer.json`: LoadImage then SaveImage, interface input "File name prefix", interface output "Saved image") ran from the Run button in app mode on the real engine and the core Python worker (CPU only, CUDA hidden). The saved PNG appears in the app mode Outputs viewer, selected, with its thumbnail and the full image. This exposed a viewer bug, fixed: the engine's record can carry the port's wildcard type (`image/*`), so the gallery never decoded the file and showed a placeholder; `load_item` now falls back to the file name's type when the record's is not concrete. The first run also showed the "Set up a Python environment" approval dialog for real (the copied environment counted as outdated).
4. **Escape.** New headless gpui tests (`src/shell_tests.rs`, `gpui-kit/test-support` as a dev dependency) send Escape through the real keymap and focus path of a Shell in a test window, plus the `CloseOverlay` action: Models dialog, loader picker (and picker before dialog), start screen, approval dialog (Deny). They found a real bug: the shell-level Escape binding consumed the key before the start screen and approval dialog key handlers saw it, so Escape never dismissed either. `CloseOverlay` now closes the topmost overlay in order: approval (denies; or closes the remembered list), start screen, picker, Models dialog (`ApprovalCenter::dismiss`). 5 tests pass.
5. **Build.** `cargo build --workspace` passes with a worktree-local target directory. With the shared target directory it failed again in this pass (leaxer-graph "cannot find function type_node_consts", plus "waiting for file lock" from parallel lanes): artifacts of another worktree's older leaxer-types are picked up. An environment problem, not an A7 bug; re-check in the integrating environment with a clean or per-worktree target.

Evidence ($LEAXER_EVIDENCE_DIR/A7/, all looked at; nested headless sway harness, pointer and key input as before; keys must be sent as shift press-release then Ctrl+key, a plain `wtype` Ctrl+shift chord does not reach the app):

- `fix-drop-created-loader.png`: a checkpoint row dragged from the Models dialog onto the canvas; a "Load checkpoint" node exists at the drop point, selected, its ckpt field holding the file.
- `fix-picker-open-on-loader.png`: Ctrl+7 with that node selected opens the checkpoint picker beside it.
- `fix-picker-picked-set-on-node.png`: a click on a different checkpoint row closes the picker and the node's ckpt field now shows that file (was the first one).
- `fix-appmode-file-form.png`: app mode form for the save-image graph (prefix field, "Saved image" output chip, Run).
- `fix-appmode-file-running.png`: Run clicked; the real approval dialog for the Python environment (with the button focus on Deny).
- `fix-appmode-file-output-thumb.png`: after the run, "Finished: 1 output.", the saved PNG selected in the viewer at fit, two thumbnails (the earlier output of the first run is rescanned from the output folder), file info line 1024x1024, Restore graph and Open with system app.
- Unit evidence: `cargo test -p leaxer-ui --lib shell_tests`: 5 passed.

Deviations and notes:

- `RunEvent::NodeOutputs` is not in this branch (lane/core not merged), so no bridge arm was added; the file-output run above is the evidence for the gap. App mode value chips from `NodeOutputs` remain a seam for after the core merge.
- `panels_app` gained `--plugins DIR` (repeatable) for the graph panel's node catalog; without it the canvas has no loader node specs.
- Escape on the start screen and approval dialog was not verified in the compositor harness (the key does not reach the app there); the tests above are the evidence.

Inbox: `app-panels.md` now holds an owner decision "no app mode (binding)": remove the app-mode UI (form view, toggle, menu items) and keep `interface`, Publish Recipe and recipes, the interface/recipe editor moving to a Graph menu dialog. It arrived after this pass started and this pass's scope was the five review gaps, so it is NOT handled here: the `appmode/` module, `ToggleAppMode`, the app-mode entry from the start screen/templates and its status/title bar buttons are still present and need a dedicated removal package. Sent: `app.md` (loader field mounting; new `canvas/loader.rs`).

Open items: (1) remove app mode per the owner decision above; (2) picker on the loader node's own model field (app lane); (3) `NodeOutputs` consumers after merging lane/core.
