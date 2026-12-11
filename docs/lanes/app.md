# Lane app — notes

Owned by the app lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## A1: tokens, theme, shell

Built (crates `leaxer-tokens`, `leaxer-ui`, `assets/`):

- Tokens: added `hover_of` / `pressed_of` / `Rgba::mix` (state recipes for coloured fills), `breakpoints::{Breakpoint, classify}`, `dock::*` default extents and `timing::{LAYOUT_SAVE_DEBOUNCE, DEV_FEED_INTERVAL}`. `design-tokens.md` documents them and the shell modules.
- Theme bridge (`theme.rs`, `theme_map.rs`): every field of gpui-kit's `ThemeColor` (about 150) assigned from token roles; fonts (Inter, Geist Mono), font size = rem 12, radii, dark mode only, no second focus ring. `StyledExt` applies type roles and elevations from tokens.
- Assets: Inter Regular/Medium/SemiBold and Geist Mono (OFL) and 34 icons of an MIT icon set (regular weight) under `assets/`, licences alongside, provenance in `assets/README.md`. Embedded with `include_bytes!`; `AppAssets` serves the icons and falls back to gpui-kit's bundle; the typed `Icon` enum is the only way the UI names an icon.
- Actions and keymap (`actions.rs`): 40 actions, key-context names (`Shell`, `Canvas`, `Inspector`, `Outputs`, `Queue`, `Models`, `Log`, `Palette`), the whole default keymap as one `SHORTCUTS` table built with `KeyBinding::load` (so `secondary` is Ctrl or Cmd by host). Editing keys (Delete, Ctrl+Z, ...) are bound to the `Canvas` context only, so text fields never lose them. Shell-level actions are wired (quit, dock toggles, reset layout, show panel 1 to 6); the edit and canvas actions are declared and bound for A2/A3 to handle.
- `EngineBridge` (`bridge.rs`): a foreground task drains an `async_channel::Receiver<EngineEvent>` and applies each event to an entity (log ring of 2000 lines, job counters, connection state) and re-emits it as `BridgeEvent`; the engine's `subscribe()` stream is used when an engine is passed, otherwise `Launch::events` (dev feed).
- Shell (`shell.rs`, `arrangement.rs`, `panels.rs`, `chrome.rs`): title bar (run button, dock toggles), gpui-kit `DockArea` with Models left, Graph centre, Inspector over Outputs right and Queue/Log tabs below; six placeholder panels with real identities (name, title, icon, key context); the Log panel renders bridge events, the Queue panel the job counters; status bar. Breakpoints: wide (>= 1600) all docks, medium (>= 1100) right dock tabs, narrow side docks removed with the Models and Inspector/Outputs panels shown as overlay sheets from the title-bar toggles; the layout re-arranges live when the window crosses a breakpoint.
- Persisted layout (`layout_store.rs`): one `DockAreaState` per wide and medium arrangement in `<data dir>/ui/layout.json`, written atomically after a 600 ms quiet period and on quit, restored through the panel registry (so restored panels are the live entities); a file of another schema version is ignored.
- `examples/dev_app.rs`: `--no-engine`, `--demo-events` (synthetic engine events through the bridge), `--size WxH`, `--data-dir`. `leaxer_ui::run_with(Launch)` is the entry point the binary will use; `run(engine)` stays.

Evidence ($LEAXER_EVIDENCE_DIR/A1/, all looked at):

- `shell-2000-s1.png`, `shell-2000-s1.5.png`: wide layout at 2000 logical px, scale 1.0 and 1.5 (the 1.5 file is 3000x1800 physical).
- `shell-900-s1.png`, `shell-900-s1.5.png`: narrow layout at 900 logical px, scale 1.0 and 1.5.
- `log-2000-s1-after.png`: after the Ctrl+6 shortcut (Show log), the Log tab lists the six demo events received through the bridge (info, warning and error colours).
- `sheet-right-900-s1-after.png`, `sheet-left-900-s1.5-after.png`: narrow layout with the Inspector and Models overlay sheets opened by shortcut (Ctrl+2, Ctrl+5).
- `live-resize-resize1.png` (1300 px, medium), `-resize2.png` (900 px, narrow), `-resize3.png` (2000 px, back to wide): the window crossing breakpoints at run time.
- `persist-a-toggle-bottom-after.png`, `persisted-layout.json`, `persist-b-relaunch.png`: Ctrl+J collapses the bottom dock, the layout file is written, a fresh process restores it with the bottom dock still collapsed.

Deviations and notes:

- Screenshot method: the handoff's compositor commands (`hyprctl keyword`/`dispatch` with config syntax) do not work on the installed compositor version (Lua configuration), and an unnamed-output capture mistake produced one image of a visible output, which I deleted. All final evidence was produced in a nested, headless sway session (`WLR_BACKENDS=headless`, own socket, its output sized to logical size times scale) under the display lock, started and killed by its own PID; nothing was opened on a visible output. The shortcut evidence types keys with `wtype` into that nested session.
- Narrow overlay sheets appear without the Pop motion (140 ms rise); the motion token exists but no animation is attached yet (A8 polish).
- The narrow arrangement is not persisted (only wide and medium are); panels are not closable (docks toggle instead) so a layout can never lose a panel.
- `LocalEngine::start` is still the skeleton's `todo!`, so evidence uses `--no-engine` with the dev event feed; the bridge's subscribe path with a real engine is untested until K7 lands.
- `Cargo.lock` changed (leaxer-ui now depends on serde, serde_json, directories, tracing, leaxer-engine, all already in the workspace).
- Inbox: `app.md` had no requests.

Open items: the canvas, widgets, inspector and the real panel contents belong to A2 to A7; panel bodies here are placeholders by design. Tab-bar chrome comes from gpui-kit's dock skin (its own radii and tab metrics), which A8's audit should check against the tokens.

## A2: canvas gate

Built (crates `leaxer-tokens`, `leaxer-ui` canvas; commits 78ba350..HEAD on lane/app):

- Tokens: `canvas::*` (grid, wire handles, frame fill/border, painted-text floor, frame-title floor, fit margin, overlay, auto-pan speed, widget-cache size, node title/body roles, label share), node-row control sizes (control 22, step button 16, slider value cell 40, toggle 28×16 / knob 12), `timing::{FRAME_IDLE_GAP, FRAME_LOG_INTERVAL}`; rem adapters in `theme.rs` (`rem_of`, `rem_size`, `rem_space`, `rem_radius`, `type_role_rem`, `zoomed_font_px`) and `icons::icon_rem`. `design-tokens.md` updated in the same commit.
- `canvas/` (every file < 400 lines): `model` (view-model: nodes, input rows with widget kind and value, wires by destination with reroute routes, reroutes, frames), `geometry` (node height, row tops, socket anchors, widget and slider spans, all from tokens; never read back from layout), `viewport` (graph↔screen, zoom about a point, pan, fit; `Lod` bands 0.6 / 0.3), `index` (uniform-grid spatial index, 512-unit cells, for nodes and wire bounds), `wires` (horizontal-tangent Béziers through reroutes, straight in the silhouette band, one `PathBuilder` per socket colour, hovered wire re-stroked at emphasis width; distance hit-test), `paint` (grid, frames with label colours and min-size titles, silhouette and compact nodes with painted titles/labels/values/slider/toggle, socket shapes circle/notched/square/ring with optional-unconnected dimming and hover enlargement, reroute dots), `rem_zoom` (pushes rem = REM_PX × zoom around a card's layout, prepaint and paint), `card` (full-detail node card: a div tree sized only in rems), `controls` (widget-entity cache keyed by node/input with LRU eviction that never drops a focused input; two control sets: `rem` = Leaxer rem-only slider, number with step buttons, toggle, select trigger, seed with randomise, all using gpui-kit `Input` restyled in rems for text entry; `kit` = gpui-kit Slider/NumberInput/Switch/Select/Input as they come), `element` (`CanvasElement`: culling through the indices, paint order grid → frames → wires → reroutes → nodes → sockets → overlay, pointer listeners), `view` (`CanvasView`: viewport, cards for visible nodes at full LOD, middle-drag pan anywhere and left-drag pan on empty canvas, wheel zoom about the cursor (Ctrl + pixel deltas zoom, plain pixel deltas pan), node/socket/wire hover, rem-slider drags, zoom in/out/reset and fit actions, overlay toggle Ctrl+Alt+F), `overlay` (frame interval and canvas build+layout+paint time, avg/max over 120 frames, counts drawn; `--frame-log` prints it each second), `probe` (`--probe`: screen positions of the showcase node's controls, an output socket and a clear wire; every value change and wheel delta), `fixture` (deterministic 1,200 nodes / 1,800 wires in 40 aligned columns, 14 templates plus a widget-showcase node, a reroute on every third link that spans two or more columns, 20 frames).
- The graph panel is now `CanvasView` (`PanelSet` holds it beside the five placeholders); `Launch.canvas` carries `CanvasOptions`; `dev_app` flags `--fixture --zoom --center --widgets rem|kit --overlay --auto-pan --frame-log --probe`.

Evidence ($LEAXER_EVIDENCE_DIR/A2/, all looked at; window 2000×1200 logical, wide layout, rem controls unless named kit):

- `canvas-z{0.3,0.6,1.0,1.6,2.0}-s{1.0,1.5}.png`: the fixture centred on the showcase node at each zoom and scale: silhouette-free compact painting at 0.3, real controls at 0.6–2.0, cards scale uniformly, text shaped at the zoomed size (1.5 files are 3000×1800 physical).
- `canvas-z{0.6,1.0,1.6,2.0}-s{1.0,1.5}-interact.png` + `.txt`: after a real pointer drag on the slider (≈0.42 → 0.88–0.91), a click on number "+" (28 → 29), on the toggle (on → off), on the select trigger (dpmpp_2m → dpmpp_2m_sde), then a click into the text field, Ctrl+A and typing "typed at zoom Z": the focused field shows the Accent border and the typed text; the .txt holds the probe positions and every value change the app logged. Zoom 0.3 has no interaction by design (compact LOD has no widget entities).
- `compare-kit-z{0.6,1.0,2.0}-s1.0.png`: gpui-kit's own controls under the same zooms: Switch keeps its px size (huge at 0.6, tiny at 2.0), stepper and caret icons stay px-sized, the seed value truncates at 0.6 and Select text loses its descenders at 2.0. This is the distortion the plan's fallback names, so `rem` is the default set.
- `pan-auto-z{0.15,0.3,0.6,1.0,2.0}-s1.0-{a,b}.png`, `pan-auto-z{0.6,1.0}-s1.5-{a,b}.png` + `.txt`: overlay readings during a continuous automatic pan over the fixture, per band (silhouette 0.15, compact 0.3, full 0.6–2.0); the .txt is the once-a-second frame log. Canvas build+layout+paint averaged 1.2–2.9 ms per run (worst single frame 12.7 ms) with up to 40 cards on screen at 0.6, up to 440 silhouettes at 0.15, and at most 11 colour paths for up to 801 wires.
- `pan-auto-control-empty-z1.0-s1.0-{a,b}.png` + `.txt`: the same pan over empty canvas (nothing drawn, canvas 0.2 ms): the frame interval stays 34.5 ms, so the ≈35 ms interval in every automatic-pan run is the evidence compositor's pacing, not canvas cost.
- `pan-drag-z0.6-s1.0-{mid,after}.png`, `pan-drag-z1.0-s1.5-{mid,after}.png` + `.txt`: a real middle-button drag pan (started over a card) with the overlay: view moves mid-drag, ≈19 ms frame interval, canvas 1.2–2.2 ms avg.
- `hover-wheel-z1.0-s1.0-socket.png` (output socket enlarged under the pointer), `-wire.png` (hovered wire at emphasis width and lighter), `-wheel-in.png` (six wheel notches up: zoom 2.0, clamped), `-wheel-out.png` (twelve notches down: zoom 0.1, silhouettes and frame titles), `.txt` (probe positions and the 18 wheel deltas).
- `keys-z1.0-s1.0-{fit,zoomin,reset-overlay}.png` + `.txt`: F fits the graph (clamped at zoom 0.1), Ctrl+= twice zooms in, Ctrl+0 resets to 1.0 and Ctrl+Alt+F shows the overlay.
- `empty-canvas-s1.0.png`: without the fixture the graph panel shows its empty state.

Deviations and notes:

- Full-LOD controls default to the Leaxer rem-only set (the plan's pre-designed fallback), decided from the compare-kit screenshots; the gpui-kit set stays selectable with `--widgets kit`. Text entry everywhere is gpui-kit `Input` with paddings, height and text size overridden in rems.
- The rem select trigger steps to the next option on click (Shift+click: previous); the option list popup belongs to A4's select widget.
- Values edited in cards live in the canvas view-model only; routing them through coalesced `SetInput` edits is A3/A4 (needs K2).
- A left drag on empty canvas pans until A3's gesture machine gives it to the marquee; node hits are decided from token geometry, so cards no longer block the canvas hitbox.
- Hairlines (card borders, field borders, grid lines) stay 1 px at every zoom on purpose; everything else in a card scales with the zoom.
- Painted text below 3 screen px is skipped; at zoom 0.3 and scale 1.0 compact labels are ≈3–3.6 px (present, barely legible), at scale 1.5 they read.
- Frame-time numbers come from the dev profile (workspace crates at opt-level 1) inside the nested headless compositor, which has no DRM device for buffer sharing; its presentation caps the automatic-pan frame interval at ≈35 ms regardless of content (control run). Release-build readings were not taken.
- Screenshot harness: as in A1, a nested headless sway session under the display lock, started and killed by its own PID; nothing opened on a visible output. Its seat has no pointer device, so pointer input comes from a small untracked virtual-pointer client (wlr virtual-pointer protocol); keys come from `wtype`.
- No new dependencies; `Cargo.lock` unchanged. `cargo xtask check-tokens` is clean.
- Inbox: `app.md` had no requests; no requests were sent to other lanes.

Open items: A3 feeds the canvas from the core session (document layout ↔ `CanvasGraph`, ids from `GraphDoc`), adds selection states and the gesture machine; A4 replaces the select trigger's stepping with its option list and adds the remaining widget kinds; the widget-cache eviction path (beyond 400 entities) is implemented but no evidence run exceeded it (≤ 40 cards on screen); wire paths are rebuilt every frame (no caching while the view is still), which the readings above did not require.

## A2 gap closure

A second A2 agent closed the gaps the review of the first A2 pass listed (commits 4ccf6ed..HEAD on lane/app).

Built:

- Keymap (`actions.rs`): canvas bindings without a modifier (F fit, Space and Shift+A add node, Delete, Backspace, Escape) use the new context `ctx::CANVAS_KEYS` = `Canvas && !Input`. GPUI checks `!` against the whole context stack, so they never fire while a gpui-kit `Input` (also the one inside its number input) has focus. Typing "of fifty" into a card's text field used to fit the view on the first 'f', drop the card and lose the rest of the typing; now the letters reach the field. Modified shortcuts are unchanged (the Input context's own Ctrl+A/C/V/X/Z bindings are deeper and win).
- Painted canvas text is sized through `theme::zoomed_font_px` (the adapter the contract names); `paint::text` takes a `Pixels` size. The socket shape proportions are tokens now: `leaxer_tokens::canvas::socket::{SQUARE_RADIUS, RING_STROKE, RING_CORE, NOTCH_WIDTH, NOTCH_DEPTH}`, documented in `design-tokens.md` in the same commit.
- The control element-id helper lives once in `canvas/controls/mod.rs` (rem and kit sets share it).
- Typed integer numbers are clamped to the widget's min/max like the float branch and the step buttons; seeds (typed or stepped) stay within the contract's unsigned 53-bit range (`model::SEED_MAX`). A number or seed field that loses focus while showing other text (out of range, unreadable) is rewritten with the value the canvas keeps.
- `dev_app`: an unreadable `--zoom` (not a positive number), `--size` or `--widgets` value, or a flag without its value, stops with a usage error (exit code 2) instead of silently using the default.
- Frame overlay and `--frame-log`: widget-cache entities alive and evicted so far (`entities=N evicted=M`).

Evidence ($LEAXER_EVIDENCE_DIR/A2/, all looked at; window 2000×1200 logical, same nested headless harness as before):

- `canvas-z{0.6,1.0,1.6,2.0}-s{1.0,1.5}-typed.png`, `-interact.png`, `-interact.txt` (re-captured, replacing the earlier files): slider drag, click into the text field, Ctrl+A, then typing "Fit from zoom Z As typed" (capital F, bare f, spaces, Shift+A), then number +, toggle, select and a click back into the field. The .txt has every keystroke's value ending in the full string, e.g. `value n_showcase.text = Fit from zoom 1.6 As typed`, and its only `probe canvas` lines (printed on every view change) are the two start-up lines before any value line: the zoom never changed while typing. The -typed shots show the focused field with the typed text at the card's zoom. `canvas-z{0.6..2.0}-s{1.0,1.5}.png` were re-shot by the same runs.
- `keys-z1.0-s1.0-{fit,zoomin,reset-overlay}.png` + `.txt` (re-captured): with the canvas focused (no text field), F still fits (zoom 0.10), Ctrl+= zooms in, Ctrl+0 resets and Ctrl+Alt+F shows the overlay.
- `canvas-z0.3-s{1.0,1.5}.png` (re-captured): compact painted titles, labels, values and frame titles through `zoomed_font_px`; ring, notched and square sockets after the token change.
- `clamp-z1.0-s1.0-{number-typed,seed-typed,blurred}.png` + `.txt`: typing 250 into the 0..100 number logs 2, 25, then 100; typing seventeen 9s into the seed ends at 9007199254740991; once focus leaves, the fields show 100 and the clamped seed; "+" at the maximum keeps 100.
- `evict-z0.6-s1.0-{start,band3,band6,band9,end}.png` + `.txt`: a serpentine of real middle-button drag pans over the fixture at zoom 0.6 with the overlay: entities grow to 400 (the cache size), then stay at 400 while evicted counts up to 202; the end shot is back inside the graph with cards rebuilt and the overlay reading "entities 400 (202 evicted)".
- `pan-auto-release-z{0.15,0.3,0.6,1.0,2.0}-s1.0-{a,b}.png`, `pan-auto-release-z{0.6,1.0}-s1.5-{a,b}.png`, `pan-auto-release-control-empty-z1.0-s1.0-{a,b}.png` + `.txt`: the automatic-pan overlay readings from a release build. Canvas build+layout+paint averaged 2.1–3.0 ms at 0.15–0.6 (worst frame 5.3 ms; up to 448 silhouettes, 40 cards), 1.0–1.2 ms at 1.0 and 0.5–0.6 ms at 2.0. The frame interval is again ≈35 ms in every run, the empty control included (canvas 0.19 ms), so the compositor caps it, not the canvas.
- `dev-app-flag-errors.txt`: the usage errors for `--zoom abc`, `--zoom -1`, `--widgets fancy`, `--size 20x` and a bare `--zoom` (each exit 2, no window).

Deviations and notes:

- `design-tokens.md` gained the `canvas::socket::*` row text and says that painted text goes through `zoomed_font_px`; no other contract changed. No new dependencies; `Cargo.lock` unchanged. `cargo xtask check-tokens` is clean and `cargo build --workspace` passes.
- Inbox: `app.md` holds one entry, information from W3 for A7 (sticky `EnvState::Disabled`, no change needed). It was not addressed to A2, so it is left open for A7. No requests were sent to other lanes.

Still open (not closable inside A2):

- Full-LOD rows default to Leaxer's rem-only controls, which is the plan's fallback for this risk. The compare-kit shots show gpui-kit's controls distorting under zoom (px paddings and icons), and A2 cannot change gpui-kit. `--widgets kit` still selects gpui-kit's set.
- The rem select trigger still steps through options on click (Shift+click goes back). The option-list popup comes with A4's select widget.
- Card edits stay in the canvas view-model. Routing them through coalesced `SetInput` edits needs the core session (K2), which A3 and A4 wire up.
- Frame intervals: the nested headless compositor caps them at ≈35 ms in dev and release builds, so only the canvas's own CPU time is a meaningful reading here. Frame pacing on a real output was not measured.
- Zoom 0.3 (compact LOD) has no interaction evidence because by design it has no widget entities. Interaction is shown at 0.6, 1.0, 1.6 and 2.0 at both scales.
- The eviction run checked LRU eviction, but not the rule that a focused input is never evicted (no field was focused during that pan).
