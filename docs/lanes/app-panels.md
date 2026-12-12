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
