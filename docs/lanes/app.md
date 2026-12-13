# Lane app — notes

Owned by the app lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$GRAFT_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$GRAFT_INBOX/<owning lane>.md`.

Wording note (item 26): where the sections below say "Group" (group node, Group tab, "Group 2 nodes", Ctrl+G grouping, `group()` / `ungroup()`) they describe screenshots and code taken before the rename. The product says "Subgraph" in every user-visible string; the old name survives only in these notes, in the engine's `group` op and in the `a5-group` fixture file name.

## A1: tokens, theme, shell

Built (crates `graft-tokens`, `graft-ui`, `assets/`):

- Tokens: added `hover_of` / `pressed_of` / `Rgba::mix` (state recipes for coloured fills), `breakpoints::{Breakpoint, classify}`, `dock::*` default extents and `timing::{LAYOUT_SAVE_DEBOUNCE, DEV_FEED_INTERVAL}`. `design-tokens.md` documents them and the shell modules.
- Theme bridge (`theme.rs`, `theme_map.rs`): every field of gpui-kit's `ThemeColor` (about 150) assigned from token roles; fonts (Inter, Geist Mono), font size = rem 12, radii, dark mode only, no second focus ring. `StyledExt` applies type roles and elevations from tokens.
- Assets: Inter Regular/Medium/SemiBold and Geist Mono (OFL) and 34 icons of an MIT icon set (regular weight) under `assets/`, licences alongside, provenance in `assets/README.md`. Embedded with `include_bytes!`; `AppAssets` serves the icons and falls back to gpui-kit's bundle; the typed `Icon` enum is the only way the UI names an icon.
- Actions and keymap (`actions.rs`): 40 actions, key-context names (`Shell`, `Canvas`, `Inspector`, `Outputs`, `Queue`, `Models`, `Log`, `Palette`), the whole default keymap as one `SHORTCUTS` table built with `KeyBinding::load` (so `secondary` is Ctrl or Cmd by host). Editing keys (Delete, Ctrl+Z, ...) are bound to the `Canvas` context only, so text fields never lose them. Shell-level actions are wired (quit, dock toggles, reset layout, show panel 1 to 6); the edit and canvas actions are declared and bound for A2/A3 to handle.
- `EngineBridge` (`bridge.rs`): a foreground task drains an `async_channel::Receiver<EngineEvent>` and applies each event to an entity (log ring of 2000 lines, job counters, connection state) and re-emits it as `BridgeEvent`; the engine's `subscribe()` stream is used when an engine is passed, otherwise `Launch::events` (dev feed).
- Shell (`shell.rs`, `arrangement.rs`, `panels.rs`, `chrome.rs`): title bar (run button, dock toggles), gpui-kit `DockArea` with Models left, Graph centre, Inspector over Outputs right and Queue/Log tabs below; six placeholder panels with real identities (name, title, icon, key context); the Log panel renders bridge events, the Queue panel the job counters; status bar. Breakpoints: wide (>= 1600) all docks, medium (>= 1100) right dock tabs, narrow side docks removed with the Models and Inspector/Outputs panels shown as overlay sheets from the title-bar toggles; the layout re-arranges live when the window crosses a breakpoint.
- Persisted layout (`layout_store.rs`): one `DockAreaState` per wide and medium arrangement in `<data dir>/ui/layout.json`, written atomically after a 600 ms quiet period and on quit, restored through the panel registry (so restored panels are the live entities); a file of another schema version is ignored.
- `examples/dev_app.rs`: `--no-engine`, `--demo-events` (synthetic engine events through the bridge), `--size WxH`, `--data-dir`. `graft_ui::run_with(Launch)` is the entry point the binary will use; `run(engine)` stays.

Evidence ($GRAFT_EVIDENCE_DIR/A1/, all looked at):

- `shell-2000-s1.png`, `shell-2000-s1.5.png`: wide layout at 2000 logical px, scale 1.0 and 1.5 (the 1.5 file is 3000x1800 physical).
- `shell-900-s1.png`, `shell-900-s1.5.png`: narrow layout at 900 logical px, scale 1.0 and 1.5.
- `log-2000-s1-after.png`: after the Ctrl+6 shortcut (Show log), the Log tab lists the six demo events received through the bridge (info, warning and error colours).
- `sheet-right-900-s1-after.png`, `sheet-left-900-s1.5-after.png`: narrow layout with the Inspector and Models overlay sheets opened by shortcut (Ctrl+2, Ctrl+5).
- `live-resize-resize1.png` (1300 px, medium), `-resize2.png` (900 px, narrow), `-resize3.png` (2000 px, back to wide): the window crossing breakpoints at run time.
- `persist-a-toggle-bottom-after.png`, `persisted-layout.json`, `persist-b-relaunch.png`: Ctrl+J collapses the bottom dock, the layout file is written, a fresh process restores it with the bottom dock still collapsed.

Deviations and notes:

- Screenshot method: the host compositor's headless-output commands were not usable, so no capture was taken from the host session. All final evidence was produced in a nested, headless sway session (`WLR_BACKENDS=headless`, own socket, its output sized to logical size times scale) under the display lock, started and killed by its own PID; nothing was opened on a visible output. The shortcut evidence types keys with `wtype` into that nested session.
- Narrow overlay sheets appear without the Pop motion (140 ms rise); the motion token exists but no animation is attached yet (A8 polish).
- The narrow arrangement is not persisted (only wide and medium are); panels are not closable (docks toggle instead) so a layout can never lose a panel.
- `LocalEngine::start` is still the skeleton's `todo!`, so evidence uses `--no-engine` with the dev event feed; the bridge's subscribe path with a real engine is untested until K7 lands.
- `Cargo.lock` changed (graft-ui now depends on serde, serde_json, directories, tracing, graft-engine, all already in the workspace).
- Inbox: `app.md` had no requests.

Open items: the canvas, widgets, inspector and the real panel contents belong to A2 to A7; panel bodies here are placeholders by design. Tab-bar chrome comes from gpui-kit's dock skin (its own radii and tab metrics), which A8's audit should check against the tokens.

## A2: canvas gate

Built (crates `graft-tokens`, `graft-ui` canvas; commits 78ba350..HEAD on lane/app):

- Tokens: `canvas::*` (grid, wire handles, frame fill/border, painted-text floor, frame-title floor, fit margin, overlay, auto-pan speed, widget-cache size, node title/body roles, label share), node-row control sizes (control 22, step button 16, slider value cell 40, toggle 28×16 / knob 12), `timing::{FRAME_IDLE_GAP, FRAME_LOG_INTERVAL}`; rem adapters in `theme.rs` (`rem_of`, `rem_size`, `rem_space`, `rem_radius`, `type_role_rem`, `zoomed_font_px`) and `icons::icon_rem`. `design-tokens.md` updated in the same commit.
- `canvas/` (every file < 400 lines): `model` (view-model: nodes, input rows with widget kind and value, wires by destination with reroute routes, reroutes, frames), `geometry` (node height, row tops, socket anchors, widget and slider spans, all from tokens; never read back from layout), `viewport` (graph↔screen, zoom about a point, pan, fit; `Lod` bands 0.6 / 0.3), `index` (uniform-grid spatial index, 512-unit cells, for nodes and wire bounds), `wires` (horizontal-tangent Béziers through reroutes, straight in the silhouette band, one `PathBuilder` per socket colour, hovered wire re-stroked at emphasis width; distance hit-test), `paint` (grid, frames with label colours and min-size titles, silhouette and compact nodes with painted titles/labels/values/slider/toggle, socket shapes circle/notched/square/ring with optional-unconnected dimming and hover enlargement, reroute dots), `rem_zoom` (pushes rem = REM_PX × zoom around a card's layout, prepaint and paint), `card` (full-detail node card: a div tree sized only in rems), `controls` (widget-entity cache keyed by node/input with LRU eviction that never drops a focused input; two control sets: `rem` = Graft rem-only slider, number with step buttons, toggle, select trigger, seed with randomise, all using gpui-kit `Input` restyled in rems for text entry; `kit` = gpui-kit Slider/NumberInput/Switch/Select/Input as they come), `element` (`CanvasElement`: culling through the indices, paint order grid → frames → wires → reroutes → nodes → sockets → overlay, pointer listeners), `view` (`CanvasView`: viewport, cards for visible nodes at full LOD, middle-drag pan anywhere and left-drag pan on empty canvas, wheel zoom about the cursor (Ctrl + pixel deltas zoom, plain pixel deltas pan), node/socket/wire hover, rem-slider drags, zoom in/out/reset and fit actions, overlay toggle Ctrl+Alt+F), `overlay` (frame interval and canvas build+layout+paint time, avg/max over 120 frames, counts drawn; `--frame-log` prints it each second), `probe` (`--probe`: screen positions of the showcase node's controls, an output socket and a clear wire; every value change and wheel delta), `fixture` (deterministic 1,200 nodes / 1,800 wires in 40 aligned columns, 14 templates plus a widget-showcase node, a reroute on every third link that spans two or more columns, 20 frames).
- The graph panel is now `CanvasView` (`PanelSet` holds it beside the five placeholders); `Launch.canvas` carries `CanvasOptions`; `dev_app` flags `--fixture --zoom --center --widgets rem|kit --overlay --auto-pan --frame-log --probe`.

Evidence ($GRAFT_EVIDENCE_DIR/A2/, all looked at; window 2000×1200 logical, wide layout, rem controls unless named kit):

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

- Full-LOD controls default to the Graft rem-only set (the plan's pre-designed fallback), decided from the compare-kit screenshots; the gpui-kit set stays selectable with `--widgets kit`. Text entry everywhere is gpui-kit `Input` with paddings, height and text size overridden in rems.
- The rem select trigger steps to the next option on click (Shift+click: previous); the option list popup belongs to A4's select widget.
- Values edited in cards live in the canvas view-model only; routing them through coalesced `SetInput` edits is A3/A4 (needs K2).
- A left drag on empty canvas pans until A3's gesture machine gives it to the marquee; node hits are decided from token geometry, so cards no longer block the canvas hitbox.
- Hairlines (card borders, field borders, grid lines) stay 1 px at every zoom on purpose; everything else in a card scales with the zoom.
- Painted text below 3 screen px is skipped; at zoom 0.3 and scale 1.0 compact labels are ≈3–3.6 px (present, barely legible), at scale 1.5 they read.
- Frame-time numbers come from the dev profile (workspace crates at opt-level 1) inside the nested headless compositor, which has no DRM device for buffer sharing; its presentation caps the automatic-pan frame interval at ≈35 ms regardless of content (control run). Release-build readings were not taken.
- Screenshot harness: as in A1, a nested headless sway session under the display lock, started and killed by its own PID; nothing opened on a real display. Its seat has no pointer device, so pointer input comes from a small untracked virtual-pointer client (wlr virtual-pointer protocol); keys come from `wtype`.
- No new dependencies; `Cargo.lock` unchanged. `cargo xtask check-tokens` is clean.
- Inbox: `app.md` had no requests; no requests were sent to other lanes.

Open items: A3 feeds the canvas from the core session (document layout ↔ `CanvasGraph`, ids from `GraphDoc`), adds selection states and the gesture machine; A4 replaces the select trigger's stepping with its option list and adds the remaining widget kinds; the widget-cache eviction path (beyond 400 entities) is implemented but no evidence run exceeded it (≤ 40 cards on screen); wire paths are rebuilt every frame (no caching while the view is still), which the readings above did not require.

## A2 gap closure

A second A2 agent closed the gaps the review of the first A2 pass listed (commits 4ccf6ed..HEAD on lane/app).

Built:

- Keymap (`actions.rs`): canvas bindings without a modifier (F fit, Space and Shift+A add node, Delete, Backspace, Escape) use the new context `ctx::CANVAS_KEYS` = `Canvas && !Input`. GPUI checks `!` against the whole context stack, so they never fire while a gpui-kit `Input` (also the one inside its number input) has focus. Typing "of fifty" into a card's text field used to fit the view on the first 'f', drop the card and lose the rest of the typing; now the letters reach the field. Modified shortcuts are unchanged (the Input context's own Ctrl+A/C/V/X/Z bindings are deeper and win).
- Painted canvas text is sized through `theme::zoomed_font_px` (the adapter the contract names); `paint::text` takes a `Pixels` size. The socket shape proportions are tokens now: `graft_tokens::canvas::socket::{SQUARE_RADIUS, RING_STROKE, RING_CORE, NOTCH_WIDTH, NOTCH_DEPTH}`, documented in `design-tokens.md` in the same commit.
- The control element-id helper lives once in `canvas/controls/mod.rs` (rem and kit sets share it).
- Typed integer numbers are clamped to the widget's min/max like the float branch and the step buttons; seeds (typed or stepped) stay within the contract's unsigned 53-bit range (`model::SEED_MAX`). A number or seed field that loses focus while showing other text (out of range, unreadable) is rewritten with the value the canvas keeps.
- `dev_app`: an unreadable `--zoom` (not a positive number), `--size` or `--widgets` value, or a flag without its value, stops with a usage error (exit code 2) instead of silently using the default.
- Frame overlay and `--frame-log`: widget-cache entities alive and evicted so far (`entities=N evicted=M`).

Evidence ($GRAFT_EVIDENCE_DIR/A2/, all looked at; window 2000×1200 logical, same nested headless harness as before):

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

- Full-LOD rows default to Graft's rem-only controls, which is the plan's fallback for this risk. The compare-kit shots show gpui-kit's controls distorting under zoom (px paddings and icons), and A2 cannot change gpui-kit. `--widgets kit` still selects gpui-kit's set.
- The rem select trigger still steps through options on click (Shift+click goes back). The option-list popup comes with A4's select widget.
- Card edits stay in the canvas view-model. Routing them through coalesced `SetInput` edits needs the core session (K2), which A3 and A4 wire up.
- Frame intervals: the nested headless compositor caps them at ≈35 ms in dev and release builds, so only the canvas's own CPU time is a meaningful reading here. Frame pacing on a real output was not measured.
- Zoom 0.3 (compact LOD) has no interaction evidence because by design it has no widget entities. Interaction is shown at 0.6, 1.0, 1.6 and 2.0 at both scales.
- The eviction run checked LRU eviction, but not the rule that a focused input is never evicted (no field was focused during that pan).

## A2 second gap closure

A third A2 agent closed the gaps the review of the second pass listed (commits 7aa82a0..HEAD on lane/app).

Built:

- Seed field: a 16-digit seed ran under the randomise icon (the field left ≈108 px for text at the default card width; 16 Geist Mono digits at 11.5 need ≈111). `canvas::LABEL_SHARE` is now 30 % of the row instead of 34 %, which widens every node-row control by ≈9 graph units, and the seed input drops its right padding (the randomise button's own inset spaces the digits). The contract's largest seed (9007199254740991) and randomised 52-bit seeds now show all 16 digits with ≈10 graph units to spare when the field is not focused, at every zoom and scale (cards scale uniformly). `design-tokens.md` is updated in the same commit. The longest fixture input labels ("scheduler", "threshold") still fit.
- `int_range` keeps `lo <= hi`: an integer widget whose fractional bounds hold no whole number (min 0.5, max 0.7) no longer makes `i64::clamp` panic in `read()` or `stepped()`; it pins to the first whole number above its minimum.
- A middle-button press no longer moves focus. Before, the canvas's root div (it tracks focus, so GPUI focuses it on any press) and the view's own handler took focus on a middle press, so panning away from a field being edited dropped its focus and the cache's "never evict a focused entity" rule could never apply. The view now prevents the default on a middle press. Left and right presses on empty canvas still focus the canvas.
- `--probe` prints `probe focus=<node>.<input>|none` whenever the focused card field changes, with the entity and eviction counts and, for the field that lost focus, whether its entity is still alive.

Evidence ($GRAFT_EVIDENCE_DIR/A2/, all looked at; same nested headless harness, window 2000×1200 logical):

- `clamp-z1.0-s{1.0,1.5}-{number-typed,seed-typed,blurred,randomised,randomised2}.png` + `.txt` (the s1.0 set replaces the earlier files): typing 250 into the 0..100 number logs 100; seventeen 9s into the seed end at 9007199254740991. After blur the field shows all 16 digits clear of the bolt icon. Two randomise clicks show 4115444958367862 and 2571467280151016 (s1.0), and 3867093763203919 and 3412563193982325 (s1.5), every digit readable.
- `evict-focus-z0.6-s1.0-{focused,band3,band9,back,typed-after}.png` + `.txt`: click into the showcase text field and type "kept", then 90 middle-button drag pans (towards the graph's top-left corner, a serpentine over the fixture) and their exact reverse. The .txt has two `probe focus` lines only (none at start, then `n_showcase.text`), so the field kept focus for the whole run while the cache stayed at 400 entities and evicted 384. Back at the start, typing " after eviction" without clicking reaches the same field (`value n_showcase.text = kept after eviction`), and the Accent focus border shows. The "f" and the space did not fit the view or open the palette. The band shots were taken over empty canvas just past the graph's edge and carry the overlay readings mid-run (entities 260 with 0 evicted, then 400 with 192 evicted).
- `interact-z0.3-s{1.0,1.5}-{socket,click-type,pan,wheel-in}.png` + `.txt`: what pointer input does at compact LOD. Socket hover enlarges the dot, a middle drag pans, and wheel notches zoom 0.30 → 0.40 → 0.53 → 0.71, where cards with live controls replace the painted rows. A click on the painted text row followed by typing "zz" changes no value and focuses nothing (no `value` line; `probe focus=none`), as designed.

Deviations and notes:

- `LABEL_SHARE` is a contract token (`design-tokens.md`, owned by this lane). The painted compact rows and the probe use the same geometry, so they move with it. No new dependencies; `Cargo.lock` unchanged; `cargo xtask check-tokens` is clean and `cargo build --workspace` passes.
- The `int_range` guard was checked by reading the code only: no fixture widget has bounds without a whole number, and the workflow allows no assertion tests.
- Narrower cards (`NodeMinWidth` 160) still cannot show 16 digits. gpui-kit's `Input` scrolls its text and has no ellipsis, so such a card shows the start of the seed. Every node in the fixture and the catalog uses the default 240 width.
- Inbox: `app.md` still holds only W3's information for A7 (not addressed to A2, left open). No requests were sent.

Still open (cannot be closed inside A2):

- Full-LOD rows default to Graft's rem-only controls. This is the plan's own fallback: the compare-kit shots show gpui-kit's controls distorting under zoom, and A2 cannot change gpui-kit. `--widgets kit` still selects gpui-kit's set.
- The rem select trigger still steps through its options (Shift+click goes back). The option-list popup belongs to A4's select widget.
- Card edits live only in the canvas view-model. Sending them as `SetInput` edits needs K2 and the core session, which A3 and A4 wire up.
- Frame pacing on a real output was not measured. Screenshots use only a nested headless compositor, and the nested headless compositor caps the frame interval at ≈35 ms. Only the canvas's own CPU time is a meaningful reading.
- Zoom 0.3 still has no typing, focus or slider-drag evidence, because compact LOD has no widget entities by design. The new 0.3 runs show hover, pan and wheel-zoom, and that a click there edits nothing.

## A2 third gap closure

A fourth A2 agent closed the gaps the review of the third pass listed (commits bf964e1..HEAD on lane/app).

Built:

- Float bounds: `model::float_range` orders a float widget's bounds before any `f64::clamp` (an unreadable NaN bound is open, a maximum below the minimum pins the widget to its minimum), the same rule `int_range` applies to whole numbers, and `int_range` now builds on it. Typing (`read`), stepping (`stepped`), slider drags (`slider_value`), slider fractions (`slider_frac`, rem slider and painted compact slider) and the gpui-kit slider state all go through it, so a float widget with min 1.0 and max 0.0 no longer panics. Typed text that parses to a non-finite number keeps the current value.
- Seed field on narrow cards: `geometry::min_width` gives a node with a seed widget the width at which 16 Geist Mono digits, the input padding and caret room, the randomise button and the hairlines fit (about 230 at the default tokens; new tokens `canvas::SEED_DIGITS` 16 and `canvas::MONO_ADVANCE` 0.6, the font's 600/1000 advance). `CanvasGraph::new` widens narrower nodes, so a card asked for at `NodeMinWidth` 160 still shows every digit.
- Fixture: a "Bounds check" node (`n_bounds`, below the showcase, no wires) with a slider and a float number whose bounds are unordered (1.0..0.0), an integer whose bounds hold no whole number (0.5..0.7), a float number with a NaN minimum and the largest seed on a card made at `NodeMinWidth`. `--probe` prints its control positions too.
- Select option list: the rem select trigger opens a list under itself (window type scale, so it reads at every zoom; at least `MenuMinWidth`; Popup elevation; deferred over the canvas) with the current option checked. Click picks; Up/Down and Enter/Space work from the keyboard; Escape, a press outside, or any pan or zoom closes it; a second click on the trigger toggles it. The trigger keeps the Accent border while open. `geometry::control_rect` is the one control rect the painted rows, the list anchor and the probe share. `--probe` prints an opened list's option positions.
- Compact LOD (design change for the zoom 0.3 evidence item): in the compact band, live nodes get the same card as at full detail, at the canvas zoom. A node is live when a press on one of its controls armed it, it holds the focused field, is being slider-dragged or has its option list open (amended in the A4 review-gap pass: it used to be live under the pointer, which shifted the painted rows on hover; see "A4 review-gap pass"). Every other node stays painted with no widget entities, so the band costs what it did. `design-tokens.md` states the rule beside `LOD_COMPACT`, the seed minimum width, the bounds rule and the option list.

Evidence ($GRAFT_EVIDENCE_DIR/A2/, all from HEAD of this pass, all looked at; same nested headless harness):

- `canvas-z{0.3,0.6,1.0,1.6,2.0}-s{1.0,1.5}{,-typed,-menu,-interact}.png` + `-interact.txt` (window 2000×1200, wide layout; these replace every earlier file of those names): start shot, then a real slider drag (0.42 to 0.90 or 0.91), click into the text field, Ctrl+A, typing "Fit from zoom Z As typed" (-typed: focused field with Accent border), number + (28 → 29), toggle (on → off), a click on the select trigger (-menu: the list open under the trigger with the pointer on uni_pc), a pick (dpmpp_2m → uni_pc) and a click back into the field (-interact). Every .txt has the full typed string, the slider values, number 29, toggle off and select uni_pc, and its `probe canvas` lines show the target zoom only, never a change after the first value. Zoom 0.3 now has typing, focus and slider drag at both scales: the showcase is a live card at `lod=compact` (`probe focus=n_showcase.text`, entities=3) while its neighbours stay painted. Control x positions match the current geometry (x0=925 at zoom 1.0 in the 2000 px window).
- `canvas-w900-z{0.3,0.6,1.0,1.6,2.0}-s{1.0,1.5}{,-typed,-menu,-interact}.png` + `-interact.txt`: the same run in a 900×1200 window. The status bar reads "narrow layout, 900 px", side docks are gone and the graph panel is full width. Same values in every .txt.
- `bounds-z1.0-s{1.0,1.5}-{start,typed,blurred}.png`, `bounds-w900-z0.6-s{1.0,1.5}-{start,typed,blurred}.png` + `.txt`: on `n_bounds`: drags across the inverted slider (value 1.00), typing 0.3 into the inverted float and stepping both ways (stays 1.0), typing 5 into the no-whole-number integer and stepping both ways (stays 1), typing 50 into the NaN-minimum float (5.0, then 10.0 at its maximum), a step down (9.5) and typing " -7" (-7.0, accepted because the minimum is open). No app log has a panic and the app was still alive after each run. The blurred shots show every field with the value it keeps. The 16-digit seed shows whole on the card made at `NodeMinWidth`.
- `seed16-z{0.6,1.6,2.0}-s{1.0,1.5}.png`: centred on `n_bounds`: 9007199254740991 shows whole, clear of the randomise icon, at each zoom and scale.
- `hover-wheel-z1.0-s1.0-{socket,wire,wheel-in,wheel-out}.png` + `.txt`, `keys-z1.0-s1.0-{fit,zoomin,reset-overlay}.png` + `.txt`, `pan-drag-z0.6-s1.0-{mid,after}.png`, `pan-drag-z1.0-s1.5-{mid,after}.png` + `.txt`, `evict-z0.6-s1.0-{start,band3,band6,band9,end}.png` + `.txt`: re-shot from this HEAD with the same scripts. Socket and wire hover, 18 wheel deltas (zoom 2.0 in, 0.1 out), F fit (0.10), Ctrl+= and Ctrl+0, overlay; drag pans at canvas 2.3–2.4 ms average (0.6) and 1.4–1.6 ms (1.0, scale 1.5); the eviction serpentine reaches entities 400 and evicts 210.
- `compare-kit-z{0.6,1.0,2.0}-s1.0.png` (re-shot): gpui-kit's own controls still distort under zoom (the Switch keeps its px size, the kit number input truncates a 14-digit seed at 0.6), so the rem set stays the default.
- `interact-z0.3-*` from the previous pass is superseded: a click at compact LOD now reaches a live card.

Deviations and notes:

- Contract `design-tokens.md` (this lane's) changed in the commits that change the matching code: the compact-band live-card rule, `SEED_DIGITS`/`MONO_ADVANCE` and the seed minimum width, the bounds rule, the option list. No new dependencies; `Cargo.lock` unchanged; `cargo xtask check-tokens` clean; `cargo build --workspace` passes.
- The compact LOD change is the design change the review offered for the zoom 0.3 item. It keeps the three bands and their cost but gives up "no widget entities at compact LOD" for at most a few live nodes. At 0.3 and scale 1.0 a live card's text is about 3.5 px, so it works but is hard to read. The option list is drawn at window scale for that reason.
- Painted compact rows print the model value. A value whose bounds the widget pins (`n_bounds` inv_float 0.5, no_whole 0) shows unpinned until a live card first reads it back.
- The inverted slider pins to 1.00 but draws its knob at the left, because its range has no travel.
- Inbox: `app.md` still holds only W3's information for A7 (not addressed to A2, left open). No requests were sent.

Still open (cannot be closed inside A2):

- Full-LOD rows default to Graft's rem-only controls, the plan's own fallback. The re-shot compare-kit shots still show gpui-kit's controls distorting, and A2 cannot change gpui-kit. `--widgets kit` selects gpui-kit's set. The plan's text Input is gpui-kit's in both sets.
- Card edits live only in the canvas view-model. Sending them as `SetInput` edits needs K2 and the core session, which A3 and A4 wire up (A2's row needs only A1).
- Frame pacing on a real output was not measured. Screenshots use only a nested headless compositor, and the nested headless compositor caps the automatic-pan interval at about 35 ms. Only the canvas's own CPU time is a meaningful reading. This pass made no new attempt.

## A3 — gestures and editing

Built (commits bcc0fac..HEAD on lane/app; the stopped agent's work in progress was reviewed, kept and finished):

- `graft-ui::editor`: the core session (`graft_graph::Session`) of the open document, the node catalog it types against (built-in `graft.std`/`graft.flow`, plugin folders, extra manifests for types no folder declares) and the scopes open as tabs. The canvas changes the document only through transactions on it; selection, undo and redo are session state. Manifests (16 MiB) and graph files (64 MiB) are read with a size limit.
- Canvas: the current scope is projected into the view-model after every edit (`project`, `values`); `hit` decides a press in one priority order (widget > socket > reroute > node > frame corner/title > wire > canvas, token geometry only); `gesture` is the one state machine (pending click, move, resize, wire, marquee, pan, slider; window-level move/up; Escape drops the gesture and re-projects the untouched document); `finish` commits one transaction per gesture; `commit`/`commands` hold the write path and the editing commands; `palette` (fuzzy, filtered by a pending link), `context` (node, link and canvas menus), `panes`/`decor` (tabs, history list, notices, editing paint).
- Gestures and commands: click / Shift or Ctrl toggle, marquee (additive with a modifier), multi-select drag (frames carry what lies inside them), wire drag snapping by `can_connect` rank with incompatible sockets dimmed and a notice saying why a drop was refused, drag a connected input to pick its wire up (move or disconnect), drop on empty canvas → palette filtered to nodes that take/make the type, auto-connected, insert on link (drop a lone unconnected node on a wire, or "Insert node…" on a link), reroutes (double-click a wire; move, delete), frames (Ctrl+Shift+F, move with contents, resize corner), copy/cut/paste/duplicate/delete, delete and reconnect, bypass (Ctrl+Shift+B), mute (Ctrl+M), select all, undo/redo (Ctrl+Z, Ctrl+Shift+Z, Ctrl+Y) with selection restored, group/ungroup (Ctrl+G / Ctrl+Shift+G) and subgraph tabs (double-click a group node; tabs close, undo prunes dead tabs). Card edits are coalesced `SetInput` transactions: typing 25 characters into a prompt is one history entry.
- The history list (newest `HISTORY_ROWS` transactions, undone ones greyed with a redo mark) is off by default: Ctrl+H or `--history`.
- The 1,200-node fixture is now a document with its own node manifest (`fixture_doc`), edited through the session like any graph.
- dev_app: `--graph FILE`, repeatable `--manifest FILE` and `--plugins DIR`, `--history`; `--probe` prints node, socket, link, reroute and frame positions and every gesture, selection, edit (with history size), notice and palette query.
- Tokens: `canvas::PALETTE_ROWS` 10, `canvas::HISTORY_ROWS` 24 (design-tokens.md updated).

Evidence ($GRAFT_EVIDENCE_DIR/A3/, all from HEAD, all looked at; nested headless sway harness as in A2, window 2000×1200 logical, scale 1.0, demo graph at zoom 0.72; every shot shows the history list):

- `g1.txt`: transcript of the whole g1 run: 20 steps, 51 revisions, every gesture's `edit "…" history=N` line; no panic.
- `g1-00-start.png`: the demo graph opened from a file, history empty.
- `g1-01-select-click.png`, `g1-02-shift-click.png`: click selects the sampler, Shift+click adds the decoder (no history entry).
- `g1-03-multi-drag.png`: both selected nodes moved; history 1 "Move 2 nodes".
- `g1-04-marquee.png`: marquee selected the two nodes it enclosed.
- `g1-05a-esc-mid.png`, `g1-05b-esc-restored.png`: nodes mid-drag, then Escape: back in place, history unchanged.
- `g1-06-widget-priority.png`: a drag that starts on the negative prompt field moved nothing; typing "lowres, blurry, watermark" is one entry "Edit n_neg.text" (the transcript shows history staying at 2 for all 25 keystrokes).
- `g1-07a-insert-mid.png`, `g1-07b-insert-done.png`: a lone node held over the decoder's latent wire highlights it; release inserts it ("Insert Latent upscale on link to n_decode:latent").
- `g1-08a-wire-snap-mid.png`, `g1-08b-wire-snapped.png`: a VAE wire dropped over the decoder's body snaps to its vae input ("Connect n_vae2:vae → n_decode:vae").
- `g1-09a-wire-dims.png`, `g1-09b-wire-refused.png`: a mask wire dims every incompatible socket; dropping it on Save image is refused with "No input or output there takes this wire", no history entry.
- `g1-10a-pickup-mid.png`, `g1-10b-pickup-moved.png`: dragging the connected negative input picks its wire up; dropped on positive: "Move link …".
- `g1-11a-pickup-mid.png`, `g1-11b-disconnected.png`: picked up and dropped on empty canvas: "Disconnect n_save:images".
- `g1-12a-palette-filtered.png`, `g1-12b-palette-typed.png`, `g1-12c-added-connected.png`: a mask wire dropped on empty canvas opens "Nodes that take Mask" (3 entries); "grow" + Enter adds Mask grow already wired.
- `g1-13a-reroute-added.png`, `g1-13b-reroute-moved.png`, `g1-13c-reroute-deleted.png`: double-click a wire adds a reroute; drag moves it; Delete removes it (three entries).
- `g1-14a-frame-created.png`, `g1-14b-frame-moved.png`, `g1-14c-frame-resized.png`: Ctrl+Shift+F frames two nodes; dragging the title moves the frame with both nodes ("Move frame Frame and 2 nodes"); the corner resizes it.
- `g1-15a-pasted.png`, `g1-15b-duplicated.png`, `g1-15c-deleted.png`, `g1-15d-cut.png`: copy + paste at the pointer, Ctrl+D, Delete, Ctrl+X: one entry each.
- `g1-16a-undo3.png`, `g1-16b-redo1.png`: three undos (entries greyed, selection restored), one redo.
- `g1-17a-palette-fuzzy.png`, `g1-17b-palette-added.png`: Space opens the palette at the pointer; "smplr" fuzzy-matches Sampler only; Enter adds it.
- `g1-18a-context-node.png`, `g1-18b-bypassed.png`: node context menu with shortcuts; Bypass greys the node.
- `g1-18c-context-link.png`, `g1-18d-insert-palette.png`, `g1-18e-inserted.png`: link menu → "Insert node…" opens "Insert on link" filtered to Latent; Latent upscale is inserted on the link.
- `g1-18f-context-canvas.png`: canvas menu (Add node…, Paste, Select all).
- `g1-19a-grouped.png`, `g1-19b-group-tab.png`: Ctrl+G groups the two prompts into a group node with its outside links kept; double-click opens a Group tab showing the inputs/outputs nodes.
- `g1-20a-root-tab.png`, `g1-20b-ungrouped.png`, `g1-20c-undo-ungroup.png`: back to the root tab, Ctrl+Shift+G ungroups (nodes back in place), Ctrl+Z regroups.
- `g2.txt` + `g2-*.png` (demo graph with a FLUX prompt node): `01a/01b` dragging SDXL clip onto the FLUX prompt's clip input is refused with "architecture mismatch: expected Clip<flux1>, found Clip<sdxl>"; `02a–02c` dragging out of the empty FLUX clip input opens "Nodes that make Clip<flux1>", "flux" + Enter adds Load FLUX text encoders connected; `03a/03b` Ctrl+A then Escape; `04` Ctrl+M mutes; `05a–05d` insert on link then "Delete and reconnect" keeps the chain wired; `06a/06b` Ctrl+Z / Ctrl+Y; `07a/07b` group tab with both outputs routed to the group outputs.
- `fixture-z0.6-s1.0-{0-start,1-marquee,2-move-mid,3-moved,4-wire-dims,5-undo}.png` + `.txt`: on the 1,200-node fixture document: marquee of 6 nodes, one "Move 6 nodes" entry, a wire drag cancelled by Escape (no entry), Ctrl+Z restores.

Deviations and notes:

- Insert on link by dropping a node accepts only a lone node with no links, so dragging a wired node across wires never rewires it by accident.
- Paste and palette-added nodes go to the pointer; duplicate offsets by two grid cells. Nodes placed this way can overlap existing ones (no auto-layout).
- Group interface ports are named by core's `group` op (`{node}_{port}`); a request for readable names is in the core inbox.
- Core's validator panics on a spec whose maximum is below its minimum (the fixture's bounds-check node made `--fixture` abort). The app catalog now pins such bounds to the minimum for extra manifests (same result as the canvas bounds rule, re-checked in the fixture shots); the core fix for registry plugins is requested in the core inbox.
- Coordinator rulings applied: compact-LOD live cards and rem-only controls stay as they are; frame pacing is human check H3.
- No new third-party dependencies; `graft-registry` and `graft-std` (workspace crates) added to graft-ui. `cargo build --workspace` passes; `cargo xtask check-tokens` is clean.

Inbox:

- app.md, W3 (EnvState::Disabled): information for A7 (now lane app-panels); left open.
- app.md, coordinator review of A3 screenshots: the history-overlay item is handled (off by default, Ctrl+H or `--history`); the prompt text area, the SDXL size rows in the advanced fold and the small row text are A4/A8 items, left open for them.
- Sent: core.md (validator clamp panic on unordered bounds; readable group interface names).

Open items (not A3's): prompt multi-line widget, advanced fold and type-ramp check (A4/A8); frame pacing on a real display (H3).

## A3 gap closure

A second A3 agent closed the gaps the A3 review listed (commits 647ecba..HEAD on lane/app).

Built:

- Escape during a slider drag now puts the value back. A rem slider drag moves only the view-model while the button is down: `Gesture::Slider` remembers the row's value from when the press began, `set_value` updates the row in the view-model, and release commits one `SetInput` (none when the value is back where it began). Escape re-projects the untouched document like every other gesture. The slider press also focuses the canvas. Before, a press on a slider left focus where it was, so Escape and Ctrl+Z did not reach the canvas mid-drag.
- History labels use node titles and port names, not internal ids. The new `canvas::labels` module builds them from the view-model: "Edit Negative · text", "Connect Second VAE vae → VAE decode vae", "Move link Negative conditioning from Sampler negative to Sampler positive", "Disconnect Save image images", "Insert Latent upscale on link to VAE decode latent", "Add reroute on link to Sampler latent", "Move reroute", "Move frame \"Frame\" and 2 nodes", "Resize frame \"Frame\"", "Add Mask grow and connect from Mask grow mask", "Add Load FLUX text encoders and connect to FLUX prompt clip". A single node is named by its title ("Duplicate Second VAE", "Delete Second VAE", "Bypass Second VAE", "Mute Empty latent", "Delete and reconnect Latent upscale"). Several are counted ("Move 2 nodes", "Group 2 nodes").
- One `plural` helper (in `labels`). The copies in `commands` and `finish` are gone.

Evidence ($GRAFT_EVIDENCE_DIR/A3/, all from HEAD, all looked at; same nested headless sway harness, window 2000×1200, scale 1.0):

- `slider-esc-0-start.png`: fixture at zoom 1.0 on the Widget showcase, slider 0.42, history "0 done, 0 undone".
- `slider-esc-1-drag-mid.png`: slider dragged to 0.91 with the button held; history still 0.
- `slider-esc-2-esc-restored.png`: Escape, then release: slider back at 0.42, history "0 done, 0 undone" (transcript: `gesture cancelled: slider`, no edit line).
- `slider-esc-3-committed.png`: a drag released at 0.14 gives one entry, "Edit Widget showcase · slider".
- `slider-esc-4-drag-mid.png`, `slider-esc-5-esc-restored.png`: dragged to 0.73, then Escape: back to 0.14, history still "1 done, 0 undone".
- `slider-esc-6-undo.png`: Ctrl+Z restores 0.42, and the entry shows greyed as undone.
- `slider-esc.txt`: the transcript (drag values logged as `(drag)`, the two cancels, one edit, one undo).
- `g1.txt` + `g1-*.png`, `g2.txt` + `g2-*.png`: the whole g1 and g2 gesture runs re-shot from HEAD with the same scripts. Every `edit "…"` line and the history list in every shot use names (e.g. `g1-14c-frame-resized.png` shows entries 1–13, `g1-18e-inserted.png` entries 1–18, `g2-05d-deleted-reconnected.png` entries 1–4). No panic in either app log.

Deviations and notes:

- The slider fix does not do what the review suggested. The review asked for one of two things on Escape: commit the original value under the drag's coalesce key, or undo the scrub's entry. Core's `Session` has no call that drops a history entry. The first option would leave a no-op entry on the undo stack, and the second would leave the cancelled drag on the redo stack (after the drag's first edit had already cleared any earlier redo). Instead the document is not touched until release, which is the rule every other gesture follows ("the document, never touched mid-drag"). Escape then leaves the undo and redo stacks exactly as they were. One slider drag is still one history entry, as core-api §3 and A4's row require. Typing still coalesces per field visit through `CoalesceKey`. The trade-off: during a drag the document (and anything that reads it, such as a future live re-queue) sees the value only on release.
- The gpui-kit slider (`--widgets kit`, not the default) keeps its own drag state and still commits each change. It has no Escape handling, as before.
- The history list truncates long labels with an ellipsis at its fixed width (e.g. "Connect Second VAE vae → VAE deco…").
- No new dependencies; `Cargo.lock` unchanged; no token changes; `cargo build --workspace` passes.

Inbox (this pass was told to close exactly the three review gaps above, so it took on no inbox work):

- W3 (EnvState::Disabled): information for A7 (lane app-panels). Left open.
- Coordinator review of A3 screenshots: the remaining items (prompt text area, advanced fold, row text size) belong to A4/A8. Left open.
- app-panels (A6 ViewerEvent consumers: RestoreGraph opens a document, ReuseSeed sets a seed through `SetInput`, MaskSaved): not part of this pass. Left open for the coordinator to assign (A3 follow-up or A5).
- Review feedback on the canvas preview, items 1–11 (wire fragments at far zoom, dotted grid, brand icon, node shadows, category in the header, menu bar, per-node colour, extended node context menu, wire styles, activity indicator, minimap and zoom controls): addressed to A3/A4/A8 and much larger than this gap pass. None of it was started here. Left open for the coordinator to scope.
- No requests were sent.

Open items (not A3's): unchanged from A3 (prompt multi-line widget, advanced fold and type-ramp check for A4/A8; frame pacing on a real display, H3).

## A3 review-feedback pass

A third A3 agent closed the review's remaining gaps: review feedback items 1, 7, 8, 9 and 11 (canvas interaction, A3's), the app-panels ViewerEvent request (reassigned) and the assignment of the other items (ruling requested). Commits 2181070, c9ddef1 and the notes commit on lane/app.

Built:

- Node context menu: Rename… (F2; a text field over the title band, Enter sets the title, empty resets it to the type's), Colour › (No colour + the eight label colours with swatches), Collapse/Expand (Alt+C), Lock/Unlock (Ctrl+L), Copy, Cut, Paste, Duplicate, Bypass, Mute, Group (+ Open group, Ungroup on a group), Frame selection, Dissolve (Shift+Delete; `RemoveNodes { reconnect: true }`, the bypass rule) and Delete, with separators, shortcuts and submenus opened in place. Every command is one transaction with a named history label ("Rename Sampler to Main sampler", "Colour Main sampler Blue", "Collapse VAE decode", "Lock Second VAE", "Dissolve Latent upscale").
- Node colour (item 7): `NodeLayout.color` already exists in the document, so a colour is written there (`labelN`) by one `SetNodeLayout` through the single function `node_commands::colour_token`. It tints the title band (42 %) and the body (7 %) at every level of detail, and colours the node's minimap block.
- Collapse: `NodeLayout.collapsed`; a collapsed node is its title band, every socket sits on it, so wires, hit-testing and the card agree.
- Lock: a lock glyph (new `Icon::Lock`, a hand-drawn lock in the icon set's 256 grid) at the right of the title band; a locked node is left out of every move (a drag on it alone says "… is locked (unlock with Ctrl+L)") and out of Delete, Cut and Dissolve with the same notice. Core has no `locked` field yet, so `editor/locks.rs` keeps the ids in the document metadata (`meta.locked_nodes`, scope → ids) and changes them by one `SetMeta` transaction: undoable, in the history and saved with the graph. Only that file changes when core's field lands (core inbox note sent).
- Wire styles (item 9): `WireStyle` Spline (default), Angled (right-angle runs, rounded corners, a stub before a backwards turn) and Straight. One piece list per wire feeds drawing, hover and insert-on-link distance, the spatial index bounds, the reroute segment choice and the probe midpoints, so a wire is hit where it is drawn in every style and band. The style is kept in `<data dir>/ui/canvas.json` (new `canvas::settings`, atomic write) and chosen from the canvas menu's "Wire style ›" or the actions `WireStyleSpline/Angled/Straight`; `dev_app --wire-style` overrides it at start.
- Far-zoom wires (item 1): the fragments were whole straight wires mostly hidden under the opaque silhouettes (the endpoints were already right: both come from `geometry::socket_anchor`; see `diag-*.png`). Below the compact band wires are now simplified (splines straight, angled corners sharp) and drawn over the silhouettes at 55 % opacity, so each reads port to port; at compact and full detail they stay behind the cards.
- Minimap (item 11): bottom-right of the canvas (`MinimapWidth` × `MinimapHeight`), node blocks in their colour (uncoloured: Muted 55 %), frames at 22 % of their label colour, the viewport as an Accent rectangle. Press or drag pans there, the wheel over it zooms, Ctrl+Alt+M or the canvas menu's "Minimap" toggles it (kept in the settings). The block list is rebuilt only when the view-model's geometry changes (`Shared::generation`, bumped by `reindex`), not per frame.
- Zoom controls (item 11): a floating panel above the minimap: zoom out, the percentage (click: 100 %), zoom in, Fit. Fit (and F) now fits the selected nodes, or the whole graph when none is selected. The buttons call the same methods as the View actions.
- Actions and keymap rows: RenameNode (F2), LockNodes (Ctrl+L), CollapseNodes (Alt+C), DissolveNodes (Shift+Delete), ToggleMinimap (Ctrl+Alt+M); WireStyleSpline/Angled/Straight without keys (for the View menu).
- `--probe` node lines also print `collapsed`, `locked` and `colour`.
- Tokens: `WIRE_CORNER_RADIUS`, `WIRE_STUB`, `FAR_WIRE_OPACITY`, `NODE_TINT_TITLE`, `NODE_TINT_BODY`, `LABEL_NAMES`, `MINIMAP_*` (design-tokens.md updated).

Evidence ($GRAFT_EVIDENCE_DIR/A3/, all from HEAD; nested headless sway harness as before, window 2000×1200 logical, scale 1.0 unless named; looked at as noted):

- `ctx.txt`: transcript of the node-menu run (every `context menu […]`, `command`, `edit "…" history=N` and notice line; 12 edits, 8 undos, one move after the unlock).
- `ctx-00-start.png` … `ctx-12c-unlocked-moves.png` (demo graph, history list on; all looked at): `01` node menu with shortcuts; `02a/02b` rename field, "Rename Sampler to Main sampler"; `03a/03b` colour choices with swatches, blue and green headers; `04` VAE decode collapsed, wires on its title band; `05a` lock glyph; `05b/05c` a drag and Delete on the locked node refused with the notice, history unchanged; `05d` menu offers Unlock; `06` muted; `07` bypassed; `08a–08c` Latent upscale inserted on a link, Dissolve highlighted, dissolved with the sampler wired to VAE decode in one entry; `09` duplicated; `10a/10b` canvas menu (Add node, Paste, Select all, Wire style ›, Minimap ✓, Fit view), pasted; `11` deleted; `12a` four undos bring the dissolved node and its links back; `12b` undo past "Lock Second VAE" (greyed); `12c` the unlocked node moves ("Move Second VAE").
- `lockzoom.txt`, `lockzoom-1…7.png` (zoom 1.6; 1, 2, 3, 5 looked at): Ctrl+L lock glyph at full size, Alt+C collapse, F2 rename to "Pinned VAE", the zoom buttons (100 %, + → 121 %, − twice), three undos.
- `wirestyle-{spline,angled,straight}-z{0.3,1,2}.png` (9 shots, all looked at): each style at zoom 0.3, 1.0 and 2.0.
- `style-{spline,angled,straight}-z{1,0.45,0.2}.txt` and `-{0-start,1-hover,2-insert-mid,3-inserted,4-pickup-mid,5-disconnected}.png`: per style and band (full, compact, silhouette): hover a wire at its probed midpoint, insert Latent upscale on the VAE decode latent link by dropping it there, pick the Save image wire up and drop it on empty canvas. Every transcript has "Insert Latent upscale on link to VAE decode latent", and in the full and compact bands "Disconnect Save image images". Looked at: all nine insert-mid shots, the angled and straight hover shots at 1.0, straight pickup-mid at 0.45, spline inserted at 0.2; the other shots were not opened (their transcripts were read).
- `sweep-demo-z{0.1,0.15,0.2,0.25,0.29,0.3,0.35,0.45,0.59,0.6,0.8,1,1.4,2}.png` (all looked at, as one montage plus close-ups of 0.29 and 0.3) and `sweep-fixture-z{0.1,0.2,0.29,0.3,0.45,0.59,0.6,1,2}.png` (all looked at, as a montage of centre crops): zoom sweep across both band boundaries (0.29/0.3, 0.59/0.6). Below 0.3 every wire is one faint line from block edge to block edge; from 0.3 on, curves end on the sockets.
- `diag-demo-z0.15.png`, `diag-demo-z0.25.png`, `diag-fx-z0.15.png`: the same views before the fix (looked at): fixture wires broken into pieces between opaque silhouettes.
- `minimap-run1.txt`, `minimap-run2-restart.txt`, `minimap-0…10.png` (fixture, 1,200 nodes; 0, 1, 2, 3, 4, 6, 7, 8a, 9, 10 looked at): minimap at start; press in its top-left corner pans there; Wire style › Angled from the canvas menu; drag in it pans to the bottom-right; the wheel over it zooms (to 200 %); + at the maximum; Fit; Ctrl+Alt+M hides it (the zoom controls drop to the corner); after a restart with the same data dir the minimap is still hidden and the wires still angled (`ui/canvas.json`: angled, minimap false), and the canvas menu shows Minimap unchecked.
- `minimap-layout-2000-s1.5.png`, `minimap-layout-900-s1.0.png`, `minimap-layout-900-s1.5.png` (looked at): minimap and zoom controls at 900 px and scale 1.5, docks as the layout has them.

Deviations and notes:

- There is no menu bar yet (item 6, not A3's), so "View › Wire Style" and the View toggle for the minimap are the canvas menu rows plus the actions above; the menu bar package lists them.
- Lock is stored in `meta.locked_nodes` until core's `NodeLayout.locked` lands (core then also refuses the edits for agents; today only the canvas refuses them). A copy or duplicate of a locked node is not locked.
- In the silhouette band sockets are not hittable (A2/A3 rule), so wire pickup there is not possible in any style; hover and insert-on-link work there.
- The minimap shows the content together with the visible area, so the viewport rectangle is always inside it (Fit, far zoom, the default view). A press holds that map still for its drag, so the rectangle stays under the pointer; on release the map takes in the new view again. (This line said the rectangle was clipped only far from the content; the A3 review-gap pass below fixed the real fault.)
- Item 11 asks that the controls never cover the active-node edge indicator (item 10), which does not exist yet; they occupy only the bottom-right corner, inset by `Space::M`.
- No new dependencies; `Cargo.lock` unchanged; `cargo build --workspace` passes; `cargo xtask check-tokens` is clean.

Inbox:

- app-panels (A6 ViewerEvent consumers): REASSIGNED to A5 with the reason in the inbox (RestoreGraph needs workflow tabs and the multi-document facade; the consumers belong where the shell wires engine and documents; ReuseSeed/MaskSaved are one `SetInput` each on the canvas session).
- Review feedback items 1, 7, 8, 9, 11: DONE (status line in the inbox).
- Review feedback items 2, 3, 4, 5, 6, 10 and the "no sidebars" and "title bar and tabs" decisions: not A3's; a ruling request with a proposal is in the inbox: 2 dotted grid → A8, 3 brand icon → A8, 4 node shadows → A4, 5 category in the header → A4, 6 menu bar (with the title bar and tabs decision) → A8, 10 activity indicator → A5; no sidebars → A8 (layout), A4 (inspector features inline), A5 (run-info hover card). The coordinator decides; until then they stay open.
- Coordinator review of A3 screenshots (prompt text area, advanced fold, row text size): A4/A8, left open. W3 (EnvState::Disabled): information for A7, left open.
- Sent: core.md (interim lock storage in `meta.locked_nodes`, to migrate when `locked` lands).

Open items (not A3's): the coordinator's ruling on items 2–6, 10 and the two product decisions; the menu bar entries for Wire style and Minimap (item 6); core's `locked` field; prompt multi-line widget, advanced fold and type-ramp check (A4/A8); frame pacing on a real display (H3).

## A3 final review (after the out-of-memory stop)

The review-feedback pass had committed everything (code c9ddef1, tokens 2181070, notes 2c75d32); the worktree was clean. A fourth A3 agent checked every item of the A3 row and the items A3 took on (1, 7, 8, 9, 11, and the history list off by default) against the code and evidence. Nothing was missing, so nothing in the code changed.

Checked:

- Row items (one gesture state machine and its hit order, marquee, multi-select drag, `can_connect` snapping with dimmed sockets, wire pickup, drop on canvas → filtered palette, insert on link, Escape restores, reroutes, frames, copy/paste/duplicate/delete, undo/redo, fuzzy palette, context menus, group/ungroup and subgraph tabs): the g1/g2/fixture/slider-esc evidence is in A3/ with one named history entry per gesture.
- Item 8, Dissolve: `RemoveNodes { reconnect: true }` feeds each consumer from the first linked input that `can_connect` allows, in spec input order. That is "the producer of the first assignable input", and it is one transaction.
- Items 1, 7, 8, 9, 11: looked at again: ctx-01/03a/03b/04/05b/08b/08c/12a, wirestyle-angled-z1/z0.3, wirestyle-straight-z2, the demo sweep 0.1–0.6 (as a montage), sweep-fixture-z0.2/z0.3, minimap-2/9, minimap-layout-2000-s1.5 and -900-s1.5, style-angled-z0.45-4 and style-straight-z0.2-2.
- `cargo build --workspace` passes; `cargo xtask check-tokens` is clean; every graft-ui/graft-tokens file is under 700 lines (largest: canvas/view.rs, 585).

New evidence ($GRAFT_EVIDENCE_DIR/A3/, from HEAD, same nested headless sway harness, 2000×1200, scale 1.0):

- `verify-ctx-00…12c.png`: the node-menu run again on a fresh build, with `--wire-style angled`. The transcript has the same 12 edits with the same labels (Rename, Colour ×2, Collapse, Lock, Mute, Bypass, Insert, Dissolve, Duplicate, Paste, Delete), the lock notice twice and the undos. Looked at: 04 (collapsed node, angled wires end on its title band), 08c (dissolved, sampler wired straight to VAE decode, one entry), 12a (four undos bring Latent upscale and its links back).

Inbox: no app inbox entry is A3's beyond what the review-feedback pass recorded. The control-media request (node media slot, video/audio/text_file widgets, File socket hues, ffmpeg settings) is for A4/A5/AM5 and A8. File › Export Workflow is for the menu-bar package with core's API. Coordinator rulings applied as before: compact-LOD live cards and rem-only full-LOD controls accepted; real-display frame pacing is human check H3.

Open items (not A3's): unchanged from the review-feedback pass.

## A3 review-gap pass: minimap viewport rectangle and Group on locked nodes

A fifth A3 agent closed the two gaps the review found in the review-feedback work.

Built:

- Item 11, minimap viewport rectangle: `MinimapCache` now keeps the content bounds (`None` for an empty scope), and one function, `MinimapCache::world`, gives the area the minimap maps: the content united with `Viewport::visible(canvas)`. `paint` and `minimap_pan` both build their `Map` from it, so the rectangle is always drawn inside the minimap with its Accent border, also when the view holds all the content (the default demo view at 72 %, Fit, any zoomed-out view). Before, the map was the content alone, so the rectangle fell outside it, the content mask cut its border off and only the 10 % wash was left over the whole minimap. A press stores the map it shows (`minimap_press`) and the drag maps through that held map, so the rectangle stays under the pointer instead of drifting as the view moves; release and Escape drop it (`minimap_release`).
- Item 8, Group on locked nodes: `group()` (Ctrl+G and the node menu's Group) now refuses a selection that holds a locked node, as a whole, with the lock notice ("Second VAE is locked (unlock with Ctrl+L)"), and sends no transaction. Before, `CollapseToSubgraph` moved the locked node into the new subgraph and its `meta.locked_nodes` entry was lost. Refusing the whole group (not grouping the rest) keeps the selection the user asked for intact. Delete and Group share one helper, `locked_among`.

Evidence ($GRAFT_EVIDENCE_DIR/A3/, from this pass's build, nested headless sway harness as before, 2000×1200, scale 1.0; all looked at, the minimap as 2× crops of its corner):

- `mm-demo-z0.72-0-start.png`: the demo graph at 72 % with the history list: the Accent rectangle is inside the minimap and around all the node blocks.
- `mm-demo-z0.72-1-pressed.png`, `-2-drag-mid.png`, `-3-released.png`: a press near the minimap's top-left corner centres the view there (the rectangle's centre is under the press point, cut at the minimap edge), a drag to the bottom-right keeps the rectangle under the pointer, and after release the map takes in the new view.
- `mm-demo-z0.72-4-fit.png`: F (Fit, nothing selected) → 94 %; the rectangle frames all the blocks.
- `mm-demo-z0.2-0-start.png`: the demo graph at 20 %: the content is a small cluster inside the rectangle. `mm-demo-z0.2-1-fit.png`: the Fit button → 94 %, rectangle around all the blocks.
- `mm-fixture-0-start.png`: the 1,200-node fixture at 60 %: a small rectangle among the coloured blocks. `mm-fixture-1-fit.png`: Fit → 10 % (the zoom minimum; the fixture is taller than the view there), the rectangle across the content.
- `grp-lock-0-start.png` … `grp-lock-5-unlocked-grouped.png` (demo, history on): Ctrl+L locks Second VAE (`1`); Shift-click adds VAE decode (`2`); Ctrl+G is refused with the notice and the history still has only "Lock Second VAE" (`3`); the node menu's Group (`4a`, highlighted) is refused the same way (`4b`); after undoing the lock, Ctrl+G on the same two nodes makes "Group 2 nodes" (`5`). Transcript (`grp` run log): `edit "Lock Second VAE"`, `selection [n_decode, n_vae2]`, `notice Second VAE is locked (unlock with Ctrl+L)` twice with no `edit` line between them, `edit "undo"`, `edit "Group 2 nodes"`.

Deviations and notes:

- Lock stays in `meta.locked_nodes` (the in-app fix). Merging lane/core 8b6c18a (`NodeLayout.locked`, `EditError::Locked`, migration on open) and switching `editor/locks.rs` to it is the coordinator's call, and needs core's `CollapseToSubgraph` to refuse locked nodes too; the canvas refusal here stays correct either way.
- Build note: the shared cargo target directory is written by several lanes at once, and its path-dependency artefacts can come from another worktree's sources (this pass first saw graft-tokens and graft-types from other lanes, with missing items). Touching this worktree's sources forced a rebuild from them; the screenshots ran from a copy of the binary taken right after that build.
- No new dependencies; `Cargo.lock` unchanged; no token changes; `cargo build --workspace` passes; files stay under 700 lines (minimap.rs 159, commands.rs 361, gesture.rs 372).

Inbox: no new app inbox entry is A3's. The K8 note (lock field in core) is information for the coordinator's call above; the ruling request on items 2–6 and 10 is still open.

Open items (not A3's): unchanged from the review-feedback pass.

## A3 review-gap pass 2: Ungroup on locked groups and one content-bounds definition

A sixth A3 agent closed the two gaps the review of the previous pass found.

Built:

- Item 8, Ungroup on a locked group: `ungroup()` (Ctrl+Shift+G and the node menu's Ungroup) now refuses a selection that holds a locked group node, as a whole, with the lock notice ("Group is locked (unlock with Ctrl+L)"), and sends no transaction. Before, `ExpandSubgraphCall` removed the locked call node and left its `meta.locked_nodes` entry stale. Group, Ungroup and Delete now share `locked_among` and `refuse_locked`.
- Item 11, Fit all: one definition of the scope's content, `geometry::content_bounds` (nodes ∪ frames ∪ reroutes, a reroute counted as its dot's square via `geometry::reroute_bounds`). Fit with nothing selected, the first fit after load and `MinimapCache` all use it. Before, Fit used nodes only and the minimap used nodes and frames, so Fit left frame edges and reroutes outside its margin.

Evidence ($GRAFT_EVIDENCE_DIR/A3/, from this pass's build, nested headless sway harness as before, 2000×1200, scale 1.0, demo graph at 72 % with the history list; all looked at):

- `ungrp-lock-0-grouped.png`: Second VAE and VAE decode grouped with Ctrl+G ("Group 2 nodes").
- `ungrp-lock-1-locked.png`: Ctrl+L on the group node: lock glyph on its header, history "Group 2 nodes", "Lock Group".
- `ungrp-lock-2-ctrl-shift-g-refused.png`: Ctrl+Shift+G is refused with the notice "Group is locked (unlock with Ctrl+L)"; the group is still there and the history still has two entries.
- `ungrp-lock-3a-menu-ungroup.png`: the node menu on the locked group (Unlock offered, Ungroup highlighted). `ungrp-lock-3b-menu-ungroup-refused.png`: Return: the same notice, group intact, history still two entries.
- `ungrp-lock-4-unlocked-ungrouped.png`: after Ctrl+L unlocks it, Ctrl+Shift+G expands it: VAE decode and Second VAE are back and selected, history "Unlock Group", "Ungroup 1 group". Transcript (`ungrp` run log): `edit "Lock Group"`, `notice Group is locked …`, `context menu […, Ungroup, …]`, `command Ungroup`, `notice Group is locked …` with no `edit` line between the lock and the unlock, then `edit "Unlock Group"`, `edit "Ungroup 1 group"`.
- `fit-demo-z0.72-0-start.png`: the start view (reroute `r_model` at 813,224, above the Prompts frame).
- `fit-demo-z0.72-1-fit.png`: F with nothing selected → 88 % (was 94 % with nodes only in `mm-demo-z0.72-4-fit.png`). The reroute dot (770,118) and its wire loop, and the whole Prompts frame (top ≈118), are inside the view with the fit margin (≈52 px to the canvas top at y 66; the Empty latent bottom ≈1095 against the canvas bottom at 1145); the minimap rectangle frames all the blocks.

Deviations and notes:

- The minimap still draws node and frame blocks only (reroutes are dots of a few graph units, invisible at minimap scale); its content area now includes them, so the map and Fit agree.
- Build note: as in the previous pass, the shared target directory had picked up graft-tokens from another worktree; touching this worktree's graft-tokens/graft-types sources made `cargo build --workspace` build from them and pass.
- No new dependencies; `Cargo.lock` unchanged; no token changes; files stay under 700 lines (commands.rs 369, geometry.rs 118, view.rs 584, minimap.rs 158).

Inbox: no new app inbox entry is A3's; status line appended under the previous A3 line.

Open items (not A3's): unchanged from the review-feedback pass.

## A4: node content, menu row, tabs, one bottom dock

Built (commits on lane/app after the A3 passes):

- Node content (earlier commits 2b9feec, 7d46e8e): tall auto-growing prompt with weight highlighting, advanced fold (SDXL size rows folded by default), colour, curve, file, mask and model controls, linked-input chips, error band with the one-click fix and Show in log, hover card with run info, manifest category right-aligned in the header, node elevation (stronger when selected), larger readable row text from the type ramp. One `Slots` layout feeds the card, the painted levels of detail, sockets and hit-testing.
- Dotted grid (`paint::grid`): dots scale with zoom and fade out between zoom 0.18 and 0.45; View > Show Grid.
- Brand glyph (`Icon::Brand`) in the menu row, empty state and start screen; `assets/icon.png` and `assets/graft.desktop` with the application id `graft`.
- Snap to grid (`canvas/snap.rs`): node, reroute and frame moves, frame resize, paste, duplicate and palette placement snap to `NodeGrid`; Alt while dragging bypasses; the anchor node snaps and the rest keep their offsets; node widths and heights round up to the grid; arrow keys nudge one cell. Toggle: View > Snap to Grid (Ctrl+Alt+G), the Snap button in the zoom controls, canvas menu; persisted in `ui/canvas.json`. Default off.
- No inspector, no right or left dock, no app mode (module deleted; `interface`, Publish Recipe and recipes stay). Layout is menu row, workflow tab row, full-width canvas, one bottom dock (Queue, Outputs, Log) and the status bar. Layout version bumped to 3.
- Menu row: glyph, "Graft", File, Edit, View, Graph, Window, Help (gpui-component menu bar over `menus.rs`, shortcuts shown), Run icon at the far right (Cancel while jobs run, tooltip names the state). Run sends the active canvas graph to the engine as `GraphSource::Graph`.
- Workflow tabs (`canvas/workflows.rs`, `titlebar.rs`): one tab per open document with its own editor, undo history, viewport, folds; title, unsaved dot, close button, "+", middle-click close, drag to reorder, scrolling strip and an overflow list, Ctrl+T / Ctrl+W / Ctrl+Tab / Ctrl+Shift+Tab, File New/Open/Save/Save As, PNG import (also by drop), bundle (.zip) open and Export Workflow through the engine, closing a dirty tab asks for a second close. Subgraph navigation is a breadcrumb at the canvas top left.
- Interface and recipe dialog (Graph menu, Ctrl+Alt+I): list and remove exposed inputs and outputs, expose the selected node's ports, publish or unpublish the recipe (one transaction each).

Evidence ($GRAFT_EVIDENCE_DIR/A4/, nested headless sway; all looked at unless noted): `nodes-widgets-2000-s1.0.png`, `layout-2000-s1.5.png`, `layout-900-s1.0.png`, `layout-900-s1.5.png` (a node per widget kind, error bands, layout at both sizes and scales); `grid-z1.png`; `snap-snap-*.png` + `snap-transcript.txt` (free drag, snap on, snapped to multiples of 16, Alt bypass unsnapped, three nudges); `slider-*.png` + `slider-transcript.txt` (a slider drag is one history entry, undo and redo); `hover-0..2` (hover card, one-click fix applied then undone); `menu-file/view/graph/window.png` (menu-window not opened); `shell-2000.png`, `shell-newtab.png`, `tabs-1..5` (dirty dot, interface dialog, three tabs, reorder, close then previous), `tabs900-1-crowded.png`, `tabs900-3-overflow-list.png`.

Inbox handled: coordinator ruling items (grid, brand icon, shadows, category, snap, no inspector, menu row, tabs) DONE; no-sidebars decision DONE; no-app-mode decision DONE; coordinator review items (prompt text area, SDXL size rows folded, readable row text) DONE; app-panels loader request (model picker on the field, drop creates a loader) DONE in code (PickModel/AddLoader events, not exercised in a screenshot: the demo catalog has no loader); control-media widgets video/audio/text_file show as file fields with a pick button, the media slot is AM5's.

Deviations and open items:
- Menus are static (no check marks); the 900 px layout keeps all menus (they fit) instead of collapsing to one button.
- Tabs are editor sessions inside the canvas, not engine documents; the engine is given the graph at Run, Export and bundle open. (Engine-document tabs were wired in the A5 review-gap pass.)
- Node colour and lock still use the A3 storage (`meta.locked_nodes`); core's `NodeLayout.locked` is not adopted yet.
- Activity indicator, queue naming and edge indicator are A5's; the status bar still shows the A1 content.
- `examples/viewer_app.rs` (app-panels) no longer compiles against merged core (OutputRecord.meta); reported in the integration inbox with an env.sh cargo wrapper bug.
- Shortcut bypass for Ctrl+Tab in the harness not tested: tab stepping was verified with Ctrl+Shift+Tab only.


## A4 review-gap pass: reset to defaults, no hover shift, retaken layout shots, narrow controls, menus

A second A4 agent closed the gaps the review of the first A4 pass listed.

Built:

- Item 15, Reset to Defaults: `canvas/reset.rs`. The node context menu has "Reset to Defaults" (also Graph menu, no shortcut): every changed, unlinked constant input of every selected node goes back to its manifest default with one `ResetInput` per input in ONE transaction ("Reset 2 nodes to defaults"; links, titles, colours and locks are untouched; nothing changed shows the notice "Already at defaults"). Each widget has "Reset" at the top of its right-click menu and Ctrl+click on its label resets that input (one transaction, "Reset Range check · cfg"); both are offered only while the value differs from the default. `InputRow.changed` is computed in `project` (stored constant read differently from the manifest default; a seed's mode is not compared). The changed marker is a small accent dot (`Size::NodeChangedDot`) in the gap between label and control, drawn by the card and by the painted compact rows at the same spot (`geometry::changed_dot_left`), taking no layout room.
- Item 13, no layout shift: a node at the compact level of detail no longer turns live on hover. A press on one of its controls arms it (`canvas/live.rs`: the card appears for the next press, which edits the real widget), focus, a slider drag and an open option list keep it live; leaving the node without focus disarms it. Hover only adds the border highlight and the socket enlarge (`compact` now takes the hover flag). Decision: the first press arms, it does not also operate the control; making the painted rows and the card pixel-identical (the other option of the amended ruling) was not attempted.
- Narrow canvas (900 px): below `canvas::MINIMAP_MIN_CANVAS` (1000 logical px canvas width) the minimap collapses (View > Minimap stays checked and applies again when the window widens) and the zoom controls drop the Snap button, so nothing covers the error text; the menus stay fully expanded at 900 px (optional in the review).
- Item 14, node browsing and menus (`canvas/context_menu.rs`, `menu_tree.rs`, palette): submenus cascade BESIDE the parent (the parent stays open with its row lit), open after `timing::SUBMENU_DELAY` (180 ms) on hover or at once on click, a safe triangle from the pointer to the submenu's near edge keeps them open while the pointer crosses other rows, Right opens and Left closes a level, Escape closes one level, submenus flip to the other side near the window edge and keep their direction once flipped, a level taller than the window scrolls. Every context menu row reserves the same icon column (check, colour swatch or empty), shortcuts are right-aligned and chevrons sit at the right edge. The canvas menu has "Add Node": cascading categories (nested paths split on `>` or `/`, so "sampling > advanced" and "loaders/flux" nest) from every installed manifest, leaves show the node title and, on hover, a card with its description, inputs and outputs; choosing one adds it at the click point (one transaction). The palette shows the same category tree while its query is empty (Right/Left or Enter expand and collapse, counts per category) and fuzzy results otherwise; a wire dropped on empty canvas opens it filtered to compatible nodes and a double-click on empty canvas opens it at the pointer (new; Space and Shift+A already did). While a context menu is open the canvas arrow, Delete and Escape bindings no longer fire (`CANVAS_KEYS` excludes `CanvasMenu`): before, Up and Down moved the selected nodes instead of the highlight.
- Not changed: the menu bar's dropdowns are the component library's popup menus; they have no icons or checks, so their labels already align, and Wire Style already cascades beside its parent.

Evidence ($GRAFT_EVIDENCE_DIR/A4/, nested headless sway, all looked at unless noted):

- `rst-0-before.png` (changed dots on prompt, steps, cfg, strength), `rst-1-ctrlclick-label.png` (Ctrl+click on the cfg label: 7.5 to 6.0), `rst-2-widget-menu.png` + `rst-3-widget-reset.png` (right-click on the strength slider, Reset: 0.60 to 0.65, dot gone), `rst-4-node-menu.png` + `rst-5-multi-reset.png` (two nodes selected, Reset to Defaults: prompt cleared and steps 4, one history entry "Reset 2 nodes to defaults"; history list open), `rst-6-undo.png`; `reset-transcript.txt` has the log.
- `hover13-{old,new}-z{0.35,0.45,0.55,0.6}-s{1.0,1.5}-{rest,hover}.png` + `-crop.png` (rest | hover | difference) and `hover13-pixel-diff.txt`: old = the build before this pass (the card replaces the painted rows on hover: 6,663 to 19,472 pixels differ at zoom 0.35 to 0.55, any difference counted), new = this pass (0 pixels differ at every zoom and scale; zoom 0.6 is full detail in both). The test node has an error band, so its border stays red and the hover highlight is not visible on it. `press13-z0.45-{0-rest,1-hover,2-pressed,3-second-press}.png`: hover leaves the painted node, the first press arms it (live card, slider knob appears), the second press drags the slider (`value w1.strength = 0.73 (drag)`).
- `cas-0-root.png`, `cas-1-addnode.png` (Add Node beside the canvas menu, check column aligned with the other rows), `cas-2-level3.png`, `cas-3-leaf-card.png` (sampling > advanced > Sampler advanced with its card), `cas-4-added.png` (the node added at the click point), `cas-5-colour-swatches.png` (node menu without icons beside its Colour swatches), `pal2-1-flip2.png` (menu near the right edge: levels flip to the left, the third level keeps going left, the card flips), `pal2-2-wiredrop.png` (wire dropped on empty canvas: palette filtered to "Nodes that take Image", category tree), `pal-0-dblclick-palette.png`, `pal-1-tree.png` (double-click palette with the tree expanded by keyboard). Extra categories come from an untracked demo manifest.
- Retaken in the final layout: `nodes-widgets-2000-s1.0.png`, `layout-2000-s1.5.png`, `grid-z1.png`, `layout-900-s1.0.png`, `layout-900-s1.5.png` (minimap collapsed, short zoom controls, the "latent needs a value or a link" text fully visible), `menu-window.png` (now opened); `layout-900-tabs.png` was an old-layout shot and is deleted (`tabs900-*.png` show the tab row). Checked on a contact sheet: the other 2000 px shots (shell-*, hover-*, menu-*, slider-*, snap-*, tabs-*) already show the final layout.

Deviations and open items:

- Deferred, proposed to the coordinator (request in the app inbox; NOT yet agreed, so this is a proposal, not a recorded agreement): (1) tabs as engine documents: each tab is an `Editor` session in the canvas and the engine gets the graph at Run, Export and bundle open; the inbox decision wants one engine document per tab, which needs A5's engine wiring (EngineApi close_document and set_active_document from core are available); (2) adopting core's `NodeLayout.locked` and `set_node_color` (locks still live in `meta.locked_nodes`, colour uses layout colour through set_node_props) - `editor/locks.rs` is the one file that switches; (3) check marks on the menu bar items (View > Snap to Grid, Show Grid, Minimap, History): the library's popup menu rows are static action items; the context menus show checks.
- The first press at compact LOD arms a node instead of operating the control.
- `rst-*`, `cas-*`, `pal*` and `hover13-*` shots use the demo graph and an untracked category manifest; unreferenced early shots (`key-*`, `rst-probe-0`, `pal-2-flip-1`) were left in place because file deletion was refused in this run.


## A4 review-gap pass 2: menu bar on the shared menu kit, hover evidence, core lock and colour fields

A third A4 agent closed the gaps the second review listed.

Built:

- Items 14a and 14b, menu bar dropdowns: the component library's popup menu is gone from the menu row. `menu.rs` is the shared menu kit (levels, layout and edge flip, safe-triangle hover, submenu delay, keyboard navigation, the row with its reserved icon column, check or swatch, right-aligned shortcut and chevron). The canvas context menu (`canvas/context_menu.rs`) and the new `menubar.rs` are two hosts of it, so the File, Edit, View, Graph, Window and Help dropdowns look and behave like the context menus: every row reserves the left icon column, shortcuts come from the keymap (`actions::action_shortcut`), submenus (View > Wire Style) cascade beside the parent, open after the hover delay, stay open along the safe triangle and flip left near the window edge; Up/Down/Enter/Escape work, Right opens a submenu, Left closes one, and Left/Right on the root level step between menus; hovering another menu name while one is open switches to it. Closing hands focus back to the canvas so the items' actions (canvas and shell) reach their handlers. Escape needed an `on_action(CloseOverlay)` because the shell binds it.
- Items 12 and 14b, check marks: `CanvasView::menu_checked(action)` says whether a menu item is a toggle and its state; View > Snap to Grid, Show Grid, Minimap, History and the three Wire Style rows show their state in the check column and a click toggles them (the Snap button in the zoom controls follows).
- Fix found on the way: GPUI repeats the last pointer position after a layout change, which reopened a submenu right after Left closed it (the context menu had the same flaw). `Stack::hover` ignores a move to the same position.
- Locks and colour (the deferral that was not agreed, adopted here): `editor/locks.rs` now reads `NodeLayout.locked` and writes `EditOp::SetNodeLocked`; Colour writes `EditOp::SetNodeColor`. Core migrates a document an interim build saved with `meta.locked_nodes` when its session opens it. The canvas's own refusals (delete, group, ungroup, drag) stay as before and core now refuses the same edits too.
- Evidence reproducibility: the demo graph, the clean-node graph and the category manifest the evidence runs use are committed as `crates/graft-ui/examples/fixtures/a4-demo.graft.json`, `a4-clean.graft.json` and `a4-categories.manifest.json` (run `dev_app --no-engine --graph <graph> --manifest a4-widgets.manifest.json --manifest a4-categories.manifest.json --probe`).

Evidence ($GRAFT_EVIDENCE_DIR/A4/, nested headless sway, 2000×1200 unless named, all looked at):

- `menu-file.png`, `menu-edit.png`, `menu-view.png`, `menu-graph.png`, `menu-window.png`: the dropdowns with the icon column (labels start at the same x as the check marks' right edge on every row, with and without checks), shortcuts right-aligned. `menu-view.png` shows checks on Show Grid and Minimap.
- `menu-view-cascade.png`: Wire Style hovered, the submenu opened beside View after the delay with the check on Spline. `menu-view-cascade-left-closed.png` (Left: the submenu closes, the row stays lit), `menu-view-cascade-right-opened.png` (Right: it opens with its first row lit), `menu-esc-1-level-closed.png`, `menu-esc-2-menu-closed.png` (Escape closes a level, then the menu).
- `menu-view-snap-checked.png` (after clicking Snap to Grid: check on it), `menu-view-history-checked.png` (History clicked too), `menu-view-wire-angled-checked.png` (the check moved to Angled after clicking it in the submenu).
- `menu-nav-right-help.png`, `menu-nav-left-graph.png`, `menu-closed-by-click.png`: Right from Window opens Help, Left twice goes Window > Graph, a click outside closes.
- `menu-flip-narrow-view.png` (560 px window: the Wire Style submenu flips to the left of View), `menu-narrow-file.png`, `menu-view-s1.5.png`, `menu-view-cascade-s1.5.png` (scale 1.5, 1700×1000 logical).
- Item 13: `hover13-clean-z{0.35,0.45,0.55,0.6}-s{1.0,1.5}-{rest,hover,crop}.png` on a node without an error (the border keeps its normal colour): the hover shot differs from the rest shot only in the node's border highlight (the crop is rest | hover | difference ×10 at 300 %), counts in `hover13-clean-pixel-diff.txt` (tens to a few hundred pixels, all on the border outline, none inside the node). `hover13-socket-z0.45-s{1.0,1.5}-{rest,hover,crop}.png`: the pointer on the steps socket enlarges it and highlights the border. The earlier `hover13-old/new-*` set stays as the before/after of the layout shift.
- Locks and colour on core's fields: `lockcol-1-locked.png` … `lockcol-5-undone-both.png`; the log has `edit "Lock Range check"`, the refusal notice on Delete (no edit), `edit "Colour Range check Orange"`, then two undos.

Housekeeping: `key-*.png`, `rst-probe-0.png`, `pal-2-flip-1.png` and the scratch shots of this pass are deleted; the superseded menu shots are replaced by the names above.

Deviations and open items:

- Tabs as engine documents is NOT done. Each tab is an `Editor` session (a core `Session`) in the canvas and the engine gets the graph at Run, Export and bundle open. One engine document per tab means the editor would edit through the engine's document table (`edit`, undo, snapshot per `DocId`) with `set_active_document` on tab change and `close_document` on close, and it must still work with no engine attached (the demo). That is a re-plumbing of `editor/mod.rs` and the bridge, not a canvas change; the inbox decision on who owns it is still open, so it needs an explicit coordinator reassignment (request repeated in the app inbox).
- The menu bar no longer uses the library's popup, so `gpui_kit::base::GlobalState::set_app_menus` is not set any more; `cx.set_menus` is kept for the platform menu.
- `cargo build --workspace` passes; the two dead-code warnings in shell.rs and titlebar.rs predate this pass.

Inbox: the three A4 deferral proposals: (2) core lock and colour fields and (3) check marks on menu bar items are DONE in A4; (1) engine-document tabs stays open and needs a coordinator ruling.


## A5: live run state, node activity indicator, queue

Built (lane app; merged lane/core first, K7/K8 were already in):

- Item 10, node activity indicator (`canvas/activity.rs`, `activity_paint.rs`, `activity_edge.rs`, tokens in `graft-tokens/src/activity.rs`): the node the engine is executing has an accent outline, a pulsing glow under its card, a progress bar along the bottom of its title band, its step count ("12/200") over the category text and a "43 %" tag above its top-right corner; the latest preview image (`RenderImage`) hangs below it. Queued (washed, muted outline, "queued" tag), cached (teal outline and tag), finished (green, with its time), failed (red outline, "failed" tag) and not-run nodes each look different. The tag is only a coloured dot below zoom 0.45 and the silhouette level keeps the outline, bar and dot. A group node shows the strongest state of the nodes inside it. The engine reports a node when it starts, so on `JobStarted` the canvas marks every output node and everything upstream of it as queued (`pending_nodes`); nodes still queued when the job succeeds were served from the cache and show "cached".
- Failures reuse the issue band: a failed node's message, the engine's one-click fix (`ErrorSummary.fix`) and "Show in log" appear on the card (`issues_with_failures`, merged into the validation issues at projection); a cancelled node reports "cancelled", which is shown as "not run", not as an error.
- Edge indicator: while the running node is off-screen a pill at the nearest canvas edge shows an arrow pointing at it, its name and step ("Sampler · 47/200"); a click pans there (`reveal_node`, which also selects it and zooms in to at least 0.6). It keeps clear of the minimap and zoom controls (bottom-right corner reserve) and of the breadcrumb.
- Status bar (`runs/status.rs`): "Sampler · step 12/200", a thin progress bar, the ETA and "+N queued"; clicking pans to the node; with nothing running it shows the number of waiting jobs.
- Queue panel (`runs/queue.rs`, `runs/board.rs`): replaces the placeholder (`PlaceholderPanel` is gone). The running node by name (click to pan), a progress bar, "~N s left" (the node's pace so far), Cancel (the existing `CancelRun` action); the jobs newest first with status, node counts and time; the open job lists its nodes on a time line (start offset and length as a bar, state text) and its failure; a click on a node pans to it. `RunBoard` lives in the bridge and is fed from every `RunEvent`; the Run button names its jobs after the graph (a title given before the job's first event waits for it).
- Previews: RGB frames become `RenderImage`s, one per node; a replaced image goes to `RunLog::retired` and the canvas element calls `window.drop_image` at its next paint. `--probe` prints "preview images released N (alive M)".
- The A6 `ViewerEvent` consumers the app-panels request reassigned to A5 (`canvas/viewer_hooks.rs`, wired in `PanelSet::new`): ReuseSeed is one `SetInput` on the producing node's first unlinked seed input (a notice when it has none), RestoreGraph opens the graph as a new workflow tab, MaskSaved writes the file into the mask input the painter was opened from (`PaintMask` remembers the target).
- `dev_app`: `--run` queues the open graph at start, `--plugins DIR` now also reaches the engine, `--demo-run` feeds a synthetic run (no worker) over `examples/fixtures/a5-run.graft.json`. The fixture is a diagnostic-plugin graph: Source, a 200-step Sampler with previews (the diagnostic `ProgressPreview`), two PNG savers and an unused Sleep node. The engine needs the plugin folders of the core pack and the diagnostic plugin (`GRAFT_PLUGIN_DIRS`) so it reuses the environment the engine tests build.

Evidence ($GRAFT_EVIDENCE_DIR/A5/, nested headless sway under the display lock, all looked at; "real" = the real engine with the CPU diagnostic worker, 200 steps at 40 ms):

- `real1-3.png`, `real1-8.png`: run mid-way (glow, bar, "128/200", preview, status bar, queue with time line) and finished (green outlines with times, last preview kept). `real2-03-hover-card-running.png`: the hover card naming the run state while sampling. `real2-06-second-run-cached.png`: a second run, every node "cached", queue shows the cached job.
- `real2-rss.txt`: the app's resident memory sampled once a second over two runs: 217 to 220 MB, flat; the log shows 29 preview images released per run (alive 0 at the next run).
- `fail-2-failed.png`: an output folder that cannot be written (read-only): the saver fails, its card shows the message, red outline and "failed" tag, the queue shows the failed job. `showlog-2-log-tab.png`: "Show in log" on that card opens the Log tab at the failure line. `cancel-2-cancelled.png`: Cancel in the queue stops the run: the sampler reads "not run", no error band, the job "cancelled".
- `real3-s1.5-offscreen-indicator.png`, `real3-s1.5-indicator-clicked-panned.png`: scale 1.5, view away from the running node: the edge indicator, then the pan after a click on it (queued tag on the next node). `edge-a-offscreen-left.png` and `edge-c-status-click.png` (synthetic feed): the same with the status-bar click.
- `demo1-a-queued.png`, `demo1-c-running-mid.png`, `demo1-e-failed.png` (synthetic feed, all phases at once: finished, cached, running, queued, failed), `zoom-0.45-compact-running.png`, `zoom-0.2-silhouette-running.png` (the look at the compact and silhouette levels), `narrow-900-s1.5-running.png` (900 px window, scale 1.5, with a hover card).

Deviations and open items:

- Tabs as engine documents, run state per document and group-scope node paths: done in the review-gap pass below.
- The engine never sends a queued node state; the queued look comes from the canvas's own pending set (output nodes and their ancestors; muted and bypassed nodes excluded). A group node's inner outputs are not part of it.
- (Fixed in the review-gap pass: the preview now picks a free side.) A node's preview hangs below it and can cover the node under it while a run is in progress; it is gone when the next run starts.
- (Exercised in the review-gap pass.) ReuseSeed, RestoreGraph and MaskSaved were built and compile; they were not exercised with a screenshot (the diagnostic graph has no Seed-typed input and its PNGs carry no graph).
- (Throttled and measured in the review-gap pass.) Frame pacing during the pulse (it redraws every frame while a node runs) was not measured on a real output.
- The tokens check (`cargo xtask check-tokens`) passes; `cargo build --workspace` passes.

Inbox: A6 ViewerEvent consumers DONE; item 10 DONE; the `RunEvent::NodeOutputs` arm in the bridge was already present (ignored; the media slot belongs to app-media); A4's engine-document tabs request stays open.


## A5 review-gap pass: engine-document tabs, per-document run state, group scopes, agent-edit highlight, preview placement, frame pacing

A second A5 agent closed the gaps the review listed. The coordinator ruling for engine-document tabs never came, so it was built (the inbox lists it as reassigned to A5).

Built:

- Engine-document tabs (`editor/store.rs`, `editor/mod.rs`, `canvas/workflows.rs`): with an engine attached, every workflow tab is a document in the engine's document table. `Editor` no longer owns a `Session`: it owns a `Store` that is either a local session (no engine: the demo and `--no-engine` keep working) or an engine document reached through `LocalEngine::with_session`, so UI edits, undo, selection and the dirty flag are the engine's; the canvas, `graft mcp` and `graft run` edit the same document. New tab: `open_document`; activating a tab: `set_active_document`; closing a tab (or dropping its editor) closes the engine document. UI edits go straight to the session (no `DocChanged` echo); edits from other origins arrive as `DocChanged`. If another client closes a tab's document, the tab closes on the `DocClosed` event and, in the moment before, the editor falls back to an empty stand-in session rather than failing. `Run` sends `GraphSource::Doc` for an engine tab (the graph itself without an engine). `Session` accessors became `Editor::with`, `path`, `is_dirty`, `history`; `selection` returns a copy.
- Per-document run state (`canvas/jobs.rs`, `canvas/workflows.rs`): every tab has its own `RunLog` (parked with the tab) and agent marks. A Run claims its jobs for the workflow it started from (`begin_run`, `run_accepted`, `run_refused`; the first `JobQueued` of a Run with no answer yet takes the oldest claim); every later event of a job goes to that workflow's log whatever tab is on screen, and a job nobody claimed (started by another client) shows on the workflow on screen when its first event arrives (the engine does not say which document a job runs). The status bar and the queue name a job's node from the document that job runs, and a click on them switches to that tab (`reveal_job_node`). Closing a tab releases its preview images.
- Group scopes (`canvas/runpaths.rs`, `canvas/activity.rs`): engine paths inside a group are `group/inner` (nested groups chain). Each scope maps its nodes through the prefixes of the call chains that reach it (`scope_prefixes`; a subgraph called twice has two sets and the most telling state wins), so the activity look, failures with their fix, the hover card's run record and the active-node glow work inside a group; a group node on its parent scope shows the strongest state of what runs inside it. `reveal_node` opens the scope of the node it is asked for (a status-bar click on a running inner node enters the group), and "Reuse seed" does the same for a node inside a group.
- Queued set: `pending_paths` walks the document (any tab, not only the visible scope): output nodes and everything upstream of them, and for a group the nodes inside it that feed its outputs or are output nodes; muted and bypassed nodes are left out; the group node itself is not listed (it has no state of its own, its inner nodes carry it). The engine still never sends "queued", so this stays an inference made when the job starts: nodes still queued when the job succeeds were served from the cache and show "cached" (an upstream node that only fed a cached consumer is never reported by the engine, so it reads "queued" until the job ends, then "cached").
- Agent-edit highlight (`canvas/agent.rs`, `jobs.rs`, `activity_paint.rs`, tokens `AGENT_*`): a `DocChanged` from an MCP client or the CLI marks the nodes it added, whose inputs it changed or whose links it changed; they get a violet outline and glow held 2.6 s and faded over 1.8 s, the canvas shows the new state and a notice with the transaction's label; an edit of a tab that is not on screen is marked in that tab (and says so). `dev_app --demo-agent SECS[:TAB]` plays an agent: it calls the engine's own `edit_graph` with `Origin::Mcp`.
- Preview placement (`activity_paint::preview_rect`): a preview goes in the first of below, right, left, above the node where it covers no other node (checked through the node grid index); when all four are taken it stays below and is painted over its neighbours (it is the newest information of the run).
- Frame pacing: the pulse and the agent fade no longer request a frame every vsync; the element schedules one redraw per `REDRAW_INTERVAL` (33 ms), one timer at a time (`Shared::tick`).
- Preview atlas counters: `--probe`/`--frame-log` print `previews_made`, `previews_dropped` (successful `Window::drop_image` calls) and `previews_in_atlas` (the difference).
- dev_app: `--also-graph PATH` (more tabs), `--demo-agent SECS[:TAB]`, `--outputs DIR`, `--viewer-drop FILE`, `--viewer-select N`. Fixtures: `a5-group.graft.json` (a group with two samplers), `a5-stack.graft.json` (nodes stacked so the preview cannot go below), `a5-viewer.graft.json` (with `a4-widgets.manifest.json`: a seed and a mask input).

Evidence ($GRAFT_EVIDENCE_DIR/A5/, nested headless sway under the display lock, real engine with the CPU diagnostic worker, all looked at):

- Per-document run state: `tabs-01` (tab 1 running), `tabs-02` (tab 2, a copy of the same graph with the same node ids, shows nothing while tab 1 runs: before this pass it showed tab 1's glow), `tabs-03` (tab 1 back on screen while tab 2's own run executes: its finished run with times, previews and cached tags, no glow), `tabs-04` (tab 2 on screen: running 99/201 with its own preview), `tabs-05` (tab 2 finished), `tabs-06`/`tabs-07` (closing a modified tab asks first, then closes it and its engine document), `tabs-08` (Run after the close still works). No panic in the log.
- Group scopes: `group-01` (root scope: the group node carries the running state with the inner step 69/100), `group-02` (inside the group: inner sampler A queued, B running at 95 % with its preview), `group-03` (inside, settled: both done with times and previews).
- Agent-edit highlight: `agent-00` (before), `agent-01` (right after the engine edit: the sampler's steps 200 to 160 and a new "Agent saver" node outlined in violet with the notice, the tab shows the dirty dot), `agent-02` (fading), `agent-03` (gone, the edit stays).
- ReuseSeed, RestoreGraph, MaskSaved through the real viewer buttons and painter (no engine, sample outputs copied from the viewer evidence folder): `viewer-01` (the node's seed 0 and the output's "Reuse seed 7654321 (n_samp)" button), `viewer-02` (after the click: seed 7654321, changed marker, dirty tab, "Seed 7654321 of n_samp sent to the graph and copied"), `viewer-03` ("Restore graph": a new tab "Harbour at dusk" with 7 nodes), `viewer-04` (mask painted with three drags in the Mask mode, 12.9 % masked), `viewer-05` ("Mask saved as plain-no-manifest-mask-1.png"), `viewer-06` (the node's mask input now shows the saved file).
- Atlas memory: `atlas-previews-frame-stats.txt` (six runs, the sampler's steps changed before each so nothing is cached; 50 preview images made, 49 dropped through `drop_image`, `previews_in_atlas=1` at every one-second reading) with `atlas-01-run1.png` and `atlas-06-run6.png`.
- Frame pacing: while the glow pulses the canvas redraws at 22 to 26 frames per second (`placement-frame-stats.txt`, `atlas-previews-frame-stats.txt`: frame_avg_ms 38 to 46) and the canvas work is 1.2 to 2.4 ms per frame (max 10.5 ms with the tabs busy). The reference with `--auto-pan` (the old every-frame request, `pacing-vsync-reference-autopan.txt`) shows 28 to 29 frames per second here: the nested compositor's headless output does not run at 60 Hz, so this environment cannot show the saving a 60 or 144 Hz display gets; the redraw rate is now capped by `REDRAW_INTERVAL` instead of the display rate.
- Preview placement: `placement-01` (the sampler's preview sits to its right because "Save image" is directly below it; the neighbour is not covered), `placement-02`.

Deviations and open items:

- The first activation of a document in the engine makes it the MCP default target (`set_active_document` on every tab change); a job started by another client appears on the workflow on screen (see above).
- Keyboard shortcuts (Ctrl+Enter, Ctrl+W) were unreliable through the nested compositor's virtual keyboard in this pass; the evidence clicks the Run button and the tab close instead. Ctrl+Enter did start a queued run in one earlier pass.
- Found on the way, not mine, reported in the inboxes: the mask painter's "open the node's image" goes through the viewer's drop path, which also restores a graph embedded in that image (app-panels); the node-body image preview overlaps the rows below it (app-media).
- `cargo build --workspace` passes; `cargo xtask check-tokens` passes (run as `command cargo xtask check-tokens`: the env.sh cargo wrapper fails on `xtask`).

## A8: polish (merge of A7, product decision verification, token audit, labels, folder tabs)

Merged lane/app-panels into lane/app first. A7's interface dialog (`src/interface/`, `canvas/interface.rs`, `ShowInterface`, the status-bar "Interface" badge and its `--interface` flag) duplicated what A4 had already built under the Graph menu, so the Graph-menu dialog was kept and A7's copy dropped; A7's `canvas/loader.rs` (model drop creates a loader, set model on the selected loader) was kept without its own picker event, since A4's `PickModel` already carries the target. `shell_tests.rs` was an orphan test file (no `mod` line, assertion tests are out of scope) and was deleted. `RunEvent::NodeOutputs` was matched twice in `bridge.rs`; the dead arm is gone.

Built:

- Token audit (`cargo xtask check-tokens`, clean): the panels' derived sizes (token times 0.15, 0.4, 0.6, 0.8, 0.9, 1.5, 1.6, 1.9, 2.0, 4.0) are now named `Size` tokens (`ContextLabelColumn`, `PaletteTailMax`, `LogLevelColumn`, `StartCardWidth`, `StartContentMax`, `ViewerLabelColumn`, `ViewerMetaMax`, `ModelsDialogWidth`, `ModelsDetail{Width,Height}`, `ModelsHashColumn`, `ModelsRow`, `StatusProgress{Width,Height}`, `Queue{Status,Node,State}Column`), the dialog scrim, theme overlay, text selection and scrollbar opacities are palette tokens, and the canvas layout column span / auto-pan radius is `canvas::LAYOUT_COLUMN_SPAN`. The checker now also rejects opacity literals (`with_alpha(0.4)`, `.opacity(0.4)`; zero is allowed) and token multiples (`size(X) * 1.5`) in `graft-ui`; before this pass it passed only because it could not see them. A7's two metric tokens (thumbnail scale, compact width) stay derived from existing tokens and were left alone.
- Items 18, 18a and 19 (display labels), `src/display.rs`: ports show the manifest label (`label` on a spec port) or the id as words ("Strength Model", "CFG", "VAE", "LoRA", "I/O Out"); categories are title-cased per segment with a table of fixed spellings (VAE, LoRA, LoRAs, FLUX, SDXL, CLIP, ControlNet, IP-Adapter, I/O, PNG, GGUF, ...) and joined as "Loaders / LoRA" in the node header and the palette. The Add Node cascade and the palette tree use the same segment labels at every depth (checked at four levels: Add Node, Control, ControlNet, Depth). Ports carry the id and a separate label (`PortSpec.label`), so files, edits and the API are unchanged. Card rows, painted compact rows, output rows, the linked-source chip, history labels ("Edit Load LoRA · Strength Model") and the reset label use the label. `LABEL_SHARE` went from 0.34 to 0.40 so "Strength Model" no longer breaks mid-word at the default card width (the live card and the painted rows use the same constant, so the hover swap stays pixel-stable).
- Item 16b (folder tabs): the workflow tab row is gpui-kit's `TabBar` in its folder variant (`titlebar.rs`), fed by the theme bridge (`tab_bar`, `tab`, `tab_active` = the canvas colour so the active tab joins the canvas, `tab_foreground`, `tab_active_foreground`). Each tab adds only a white unsaved dot before the name and a close x after it; "+" sits at the far right of the strip, the overflow menu is the kit's, middle-click closes and tabs still drag to reorder. The custom tab list and its state were removed.
- Item 17: menu bar dropdowns now start at the left edge of their title's highlight box (the bounds probe is the padding box, it was the content box, a 8 px shift), and the minus key prints as "Ctrl+-" in menus (the keymap string "secondary--" was split into empty parts, giving "Ctrl++"). Every label comes from the keymap string itself, so labels cannot disagree with the bindings.
- Layout polish found by the matrix: the bottom dock was 220 px, so the Outputs tab had no room for the image stage (a selected output showed only the thumbnail strip, the empty-state icon sat on the toolbar); `dock::BOTTOM_HEIGHT` is 340 and gallery thumbnails are 1.0 times the token size (were 1.5). The log's search field was 17 px high next to 22 px chips; it now has the control height.

Evidence ($GRAFT_EVIDENCE_DIR/A8/, nested headless sway under the display lock, all looked at unless noted):

- Screenshot matrix, every panel by two widths (2000 and 900 logical) by two scales (1.0, 1.5): `matrix-queue-*` (demo run feed: running glow, steps, cached, queued tags, queue board), `matrix-outputs-*` (gallery, selected output in the stage), `matrix-log-*`, `matrix-start-*`, `matrix-approval-*`, `matrix-models-*`, `matrix-picker-*`, `matrix-interface-*` (Graph menu > Interface and Recipe). `menu-{file,edit,view,graph,window,help}-*` show each dropdown open at the same four size/scale combinations. The matrix pictures taken before the dock and thumbnail change (models, picker, interface, menus) were not retaken, those panels do not depend on it.
- Layout and decisions: `run-state-2000-s1.png` (menu row, folder tabs, one dock, status bar naming the running node and step, minimap, zoom controls, glow and progress), `tabs-{2000,900}-s{1,1.5}.png` (one saved and two unsaved tabs; at 900 the strip scrolls and the overflow chevron shows), `menu-align-guide-view-2000-s1.png` (a 1 px guide on the title's left edge, the dropdown starts on it, Zoom Out reads Ctrl+-), `node-labels-lora-2000-s1.png` (display labels, category right-aligned and muted, shadows), `addnode-categories-2000-s1.png` and `addnode-cascade-4-levels-2000-s1.png` (cascades open beside the parent, capitalised at every level, icon column reserved), `node-context-menu-2000-s1.png` (Rename, Colour, Collapse, Lock, Reset to Defaults, Copy, Cut, Paste, Duplicate, Bypass, Mute, Group, Frame, Dissolve, Delete).
- Wires: `sweep-z{0.1..2.0}.png` (16 zoom levels crossing every level-of-detail band, wires continuous from port to port at all of them) with `sweep-montage-*.png`; `wire-{spline,angled,straight}-z{0.3,1.0,2.0}.png` with `wire-styles-montage.png`.
- Fixtures added: `a8-labels.manifest.json`, `a8-labels.graft.json`, `a8-wires.graft.json` in `crates/graft-ui/examples/fixtures/`.

Product decisions checked against the merged build (the inbox list): no sidebars and one bottom dock with Queue, Outputs, Log (matrix); top row with glyph, name, menus and the run button at the far right (matrix; in the demo feed the run button shows the cancel glyph while a run is on); folder tabs (above); menus and their shortcuts (menu shots); wires at every zoom and style (above); dotted grid and drop shadows, stronger when selected (node shots); brand glyph in the title bar, the empty state and the start screen, the app icon through the desktop entry (`assets/icon.png`); category in the header (above); node colour and the context menu items (context menu shot; Colour sits behind a cascade, its palette was not opened in this pass); wire style under View (View menu shot); minimap and zoom controls bottom right, hidden minimap below the narrow breakpoint (matrix); activity indicator (queue shots, from the demo feed). Run state with a real engine was not repeated here (A5's evidence stands).

Error-state catalogue (each looked at in the matrix or the shots above): node type not installed and a missing required value (red outline, error band with "Show in log"); a value out of range with its one-click fix (`a4-demo`); queued, cached, running and finished tags on nodes (queue shots); empty queue ("Nothing is running", "No jobs yet"); log levels with an error line; unsupported and still-hashing models (Models dialog and picker); a waiting approval with Deny as the default action; no graph open (empty state); an engine-less shell (status bar "no engine"). Not shown for lack of a trigger: a failed run with a real engine, a disabled environment with its re-enable action (A7 covers the state, no screenshot here).

Deviations and open items:

- Error messages that name a port (`source needs a value or a link`) come from core's diagnostics with the raw id, so they were not converted; the canvas could not change them without core sending labels. The interface dialog keeps ids on purpose (they are the exposed names).
- A plugin cannot give an explicit category label yet: the manifest contract has no field, so the UI title-cases with its terms table. Requested from core in its inbox.
- Port previews: the hover card of a node leaf in the Add Node cascade lists its ports by label (`addnode-leaf-hover-card-2000-s1.png`); palette result rows list none.
- The Colour palette cascade, Lock glyph and Dissolve were verified by A3/A4 evidence and not reopened here.
- Ctrl-key shortcuts typed through the nested compositor are still unreliable (Ctrl+T, Ctrl+W did not fire), so tabs in the evidence are made with the mouse.
- A tab opened from a file starts at 100 % centred on the origin, not fitted; left as is (outside A8).
- `cargo build --workspace` passes; `cargo xtask check-tokens` passes.


## A8 review-gap pass: evidence retaken on the final build, port names in validation messages

Built:

- Validation messages that name a port now show its display label ("Latent Image needs a value or a link", was `latent_image needs ...`). `display::message` rewrites whole-word occurrences of the node's own port ids (manifest label when given, else the id as words) in the message core sends; `canvas::project::issues_by_node` applies it for the card band, the compact card and the hover card. Ids in files, the API, MCP and the log line are unchanged (core's `Diagnostic.port` still carries the id).
- Two raw ids found by the matrix and fixed: the Start screen's "Needs: SDXL lora" (now "SDXL LoRA", "FLUX VAE") and the Models dialog's kind filter chips ("lora 10", "clip_vision 2" now "LoRA 10", "CLIP Vision 2").
- Fixture: `a8-labels` gained a Sampler node (a required `latent_image` input with no default) so the label and message evidence has the Sampler.

Evidence ($GRAFT_EVIDENCE_DIR/A8/, nested headless sway under the display lock, final build, all looked at):

- `run-state-2000-s1.png`: demo run on the final build: folder tabs, display labels on the ports (Seed, Side, Delay Ms, Size, Steps), the cancel glyph top right, running glow with step 63/200, status bar and queue board. (The nodes carry a "not installed" band because the demo feed runs without the diagnostic plugin; the labels are what the shot is for.)
- `node-labels-before-after-2000-s1.png` (top: raw ids and the 0.34 label column, "strength_mo..." cut mid-word; bottom: the final build, "Strength Model" in full, "Latent Image needs a value or a link"), from `node-labels-before-2000-s1.png` (a temporary build with ids and the old share) and `node-labels-lora-sampler-2000-s1.png` (final build, full window). The stale `node-labels-lora-2000-s1.png` crop was deleted.
- Matrix retaken on the final build, 2000 and 900 wide by scale 1.0 and 1.5, every shot looked at: `matrix-{queue,outputs,log,start,approval,models,picker,interface}-*`, `menu-{file,edit,view,graph,window,help}-*`, `tabs-*`. Two earlier matrix sets were wrong and are replaced: `matrix-start-*` showed the empty canvas (it ran dev_app, which has no start flag), now the real Start screen from panels_app --start; `matrix-approval/models/picker-*` were also retaken on panels_app so the dialogs show. `tabs-2000-*` now shows one saved and two unsaved tabs (the drag that was meant to dirty the first tab missed its node at 2000 px).
- Narrow (900) cards clip the graph at the window edge because the demo graphs are wider than the view; that is the graph, not the layout.

Deviations and open items:

- An explicit category label from a plugin manifest still needs a core field (`category_labels` on the manifest and NodeSpec); requested from core in its inbox. Until then the UI title-cases category paths with the terms table. Port labels from the manifest are honoured.
- Messages core builds from ids other than the node's own ports (a failed worker's free text) are shown as sent.
- Matrix shots of queue, outputs, log, interface, menus and tabs were taken one build before the Start and Models label fix; those panels do not draw either of the changed strings.
- `cargo build --workspace` and `cargo xtask check-tokens` pass.

## Canvas media slots: preview and compare nodes show their content in the node

Built (the lane-app part of app-media's "Remaining for other lanes"):

- `canvas/media_slots.rs`: one `Entity<NodeMedia>` per node of the scope on screen whose spec has a `video`, `audio` or `text_file` widget (loader), `view: compare`, or `output_node` (every Preview*, Save*, Compare*). Loaders get `set_input_file` from the input constant and `set_frame_range` from `start_frame` / `frame_count` / `every_nth`; output nodes get `set_sources` from the node's `node_outputs` records (ports in node order, then batch index); compare nodes get `set_compare` with the ports the view names and the mode from the `mode_input` constant.
- `canvas/runinfo.rs` keeps each node's records per job: they stay after the run and are replaced by the next job's (a rerun that rewrites the same file starts a fresh host so the picture updates). Nodes the engine sent no `node_outputs` for fall back to the `job_finished` list.
- Picking a mode in a compare slot writes the node's mode input (`SetInput`, undoable); a changed mode input (the row's select, undo, an agent) moves the view. A file picked or dropped on a loader slot writes its file input.
- Rows: the slot sits under the inputs; its height is `preferred_height` at the node width (never read back from layout), the node's minimum width fits the slot, and the canvas redraws when a host's height changes on its own (a text finished loading).
- Text cards size by the lines they draw: each logical line is wrapped at the slot width (value font, monospace advance), counted up to the view's rows (12 in a node, 24 in the dock); past that the card scrolls.
- Keep clear (`canvas/clearance.rs`): a node whose slot grew pushes the nodes under it down. Saved positions do not change; the push is a display offset (`CanvasNode::shift`) recomputed from the saved layout whenever a slot height changes (not during a move or resize). Per node in saved top-to-bottom order, every node above it that overlaps it horizontally and was clear of it in the saved layout keeps the saved gap, up to `NodeRowGap`, under its grown and pushed bottom; nodes that overlapped in the saved layout stay as they were. A frame that held a grown or pushed node grows the same way (`Frame::grown`), and a node below such a frame keeps clear of it. A move or nudge of a pushed node commits where it was shown (`clearance::settle` adds its push to the transaction), so it does not jump on release.
- Culling and detail: every frame `set_visible` (slot rectangle intersects the view, not silhouette) and `set_lod`. Full: live players, wipe handle, transports (the slot owns the pointer). Compact: the slot is laid out at its rectangle over the painted card; stills, video posters and now compare pictures (image pairs and the paused players' frames of a video pair) without controls. Silhouette: plain boxes, no textures, players paused; node sizes do not change with zoom.
- dev_app hands the `[media]` ffmpeg / ffprobe paths to the UI's players and probes.

Evidence ($GRAFT_EVIDENCE_DIR/PV/, nested headless sway under the display lock, real engine under the GPU lock, release dev_app, all looked at): SDXL at 768x768, 12 steps: `pv-final-sdxl.png` (Preview image, Save image with its saved file, Compare wipe and side by side, Preview text, Preview value, Preview latent), `pv-final-media.png` / `pv-final-media2.png` (LoadVideo and PreviewVideo, CompareVideos, CompareImages, LoadAudio and PreviewAudio, LoadText and PreviewText, PreviewMask), `pv-wipe-dragged.png` (handle dragged), `pv-wipe-mode-diff.png` / `pv-wipe-mode-onion.png` (mode buttons write the Mode input), `pv-rerun.png` (new seed, previews updated), `pv-media-playing-zoom.png` (video, synced A/B and audio playing in the nodes), `pv-final-cv-side-playing-zoom.png` (video compare switched to side by side), `pv-final-compact.png` (compact detail), `pv-media-silhouette-zoom.png`.

Open items:

- A multi-line constant in a single-line `text` widget loses its newlines when the graph opens and the change is committed as an edit (seen on PreviewText's `text`); not changed here.
- Pick and drop on loader slots were not exercised (no file dialog or drag source in the nested compositor).
- A frame grown by keep clear does not push nodes beside it that it now covers unless they sit wholly below it; a frame moved or resized while grown commits its grown size.

Review gaps closed (same harness, display lock, release dev_app; this pass ran the text and media nodes on the CPU because another process held most of the GPU memory; all looked at): `pv-fix-text-wrap.png` and `pv-fix-text-wrap-zoom.png` (Preview text with the one-line prompt wrapped to six lines, all shown, nothing cut), `pv-fix-clear-media.png` (the Load audio waveform no longer covers Load text: Load text, and Load image under it, are pushed clear, and the frame holding both grew), `pv-fix-clear-compact.png` (the same column at compact detail), `pv-fix-before-drag.png` / `pv-fix-drag-pushed.png` (the pushed Load text dragged sideways out of the frame lands where it was dropped; the frame falls back to its saved size and Load image to its saved place).

Second review pass (SDXL with the fixed build; same harness, display lock, the whole session under the GPU lock): the 768x768, 12-step graph with new seeds (27/27 nodes, no cache hits), `pv-sdxl-fixed-canvas.png` and one crop per node: `pv-sdxl-fixed-n_prev.png`, `-n_save`, `-n_wipe`, `-n_side`, `-n_text` (the prompt summary wrapped to five lines, nothing cut), `-n_any`, `-n_lat`; media in the same run: `pv-sdxl-fixed-media.png`, `-m_video`, `-m_pv`, `-m_audio`, `-m_pa`, `-m_cv`, `-m_ci`, `-m_pt`, `-m_pm`, and `pv-sdxl-fixed-media-playing-zoom.png` (video and audio playing in the nodes). A long multi-line file in Preview text is shown up to the view's row cap (MAX_LINES); the last row can sit partly under the slot edge.

## Resizable nodes (item 20) and compare previews without the mode bar (item 21)

Built:

- Every node resizes. The handle is the bottom-right corner (`NodeResizeHandle` across, inside the card or just past it, ahead of the card's controls); a node that resizes in width only also has its right edge under the title band (sockets keep priority). The cursor shows the resize direction on hover (both ways on a media node's corner, left and right otherwise) and for the whole window during the drag. Collapsed nodes and the group interface pseudo-nodes have no handle.
- Standard nodes resize in width only: their height follows their content (prompts rewrap at the new width). Media nodes resize in width and height: preview and output nodes (Preview Image/Mask/Latent/Video/Audio/Text/Any, Save Image), Compare Images, Compare Videos, loaders with a media slot (image, video, audio, text; `rows::resizes_height` is true for every node that has a media slot).
- The media slot now fills the card width less `Space::S` on each side (was the fixed 256 host width). With a hand-set height the slot gets what the rows leave (`rows::media_fill`) and hands it to the host (`MediaHost::set_frame(width, height)`): stills, video frames, compare pictures, text cards and waveforms take what their own rows (loader row, captions, strip, transport, compare rows) leave and letterbox the picture in it (`fill` on `StillLayout` / `PlayerLayout` / `AudioLayout`). Wipe and side by side scale with the node; the wipe handle keeps working on the letterboxed box.
- Minimums: `geometry::resize_min_width` (`NodeMinWidth`, the seed width, the title, output labels and the longest word of each input label in the label column, at most `NodeCardWidth`; `NodeMediaMinWidth` for media nodes so the video transport fits) and `rows::min_height` (rows, the slot's own rows and a `NodePreviewMin` picture area). Sizes are whole grid cells (as every node size already was), so snap to grid applies.
- One resize is one `SetNodeLayout` ("Resize <node>" in the history, undo restores the previous size). Width goes to `layout.nodes.<id>.width` for every node, height to `.height` for media nodes only (core: `NodeLayout.height`, `EditError::InvalidSize` for a size that is not positive and finite; schemas regenerated; graph-format.md and core-api.md updated). Sizes survive save and reopen. Double-click on a handle resets the node to its default size ("Reset size of <node>": width and height cleared).
- Keep clear treats a hand-set height as saved geometry: only growth past it pushes the nodes below.
- Item 21: node compare views (Compare Images, Compare Videos) have no Wipe / Side / Diff / Onion buttons any more; the Mode input picks the mode. The picture shows the images with the A/B labels and the wipe handle; video compares keep the scrub bar and transport; difference and onion keep their gain and opacity rows. The dock viewer keeps its mode buttons (`CompareView::set_mode_bar`).
- LOD and culling: the culling and level-of-detail paths are the same (slot rectangle, painted compact cards, silhouettes); a resized node is culled, painted and hit-tested at its size. `--probe` node lines print the size and the saved height.

Evidence ($GRAFT_EVIDENCE_DIR/RS/, release dev_app, nested headless sway under the display lock, real engine under the GPU lock, SDXL 768x768 12 steps with Compare Images (wipe, side by side), Preview Image, Save Image, Load Video to Preview Video; all looked at):

- `rs-01-overview-after-run.png`: default sizes after the run; the compare nodes already show no mode bar and fill the card width.
- `rs-02-hover-corner-cursor.png`, `rs-02b-hover-corner-cursor-crop.png`: the resize cursor on the corner of Compare (wipe).
- `rs-03-compare-wipe-resized-large.png`: Compare (wipe) resized to 848x1152, picture letterboxed, wipe handle in the middle, one history entry.
- `rs-04-compare-side-by-side-resized-large.png`: the same node switched to side by side through its Mode dropdown; both pictures scale with the node.
- `rs-05-preview-image-resized.png`: Preview Image resized wide (976x496), letterboxed left and right.
- `rs-06-preview-video-resized.png`: Preview Video resized to 832x864, frame letterboxed, transport across the width.
- `rs-07a-standard-node-before.png`, `rs-07b-standard-node-edge-hover-cursor.png`, `rs-07d-edge-hover-cursor-crop.png`, `rs-07c-standard-node-width-changed.png`: Empty latent widened from its right edge (272 to 592); the drag also moved down and the height stayed 208.
- `rs-08-minimum-clamp.png`: drags far past the minimum: Empty latent 160x208, Preview Image 224x208 (96 picture), Preview Video 224x304 (transport fits).
- `rs-09-double-click-reset-preview-video.png`: double-click on the handle, Preview Video back to 272 wide and its content height.
- `rs-10-before-save.png`, `rs-11-saved.png`: final sizes, saved through File > Save (the file holds `width`/`height` for the media nodes and only `width` for Empty latent).
- `rs-12-reopened-sizes-kept.png`, `rs-13-reopened-compare-kept.png`: the saved file reopened in a new process (new seeds, samplers ran on the GPU): every size kept.
- `rs-14-zoomed-out-compact.png`, `rs-15-zoomed-out-silhouette.png`: the resized nodes at compact detail (media painted at their size) and as silhouettes.

Deviations and open items:

- Frame times were not measured; the resize changes no culling or painting path.
- A resize may make a node overlap its neighbours (no push for hand-set sizes, by design: the user chose the size).
- `cargo xtask check-tokens` reports three token multipliers from the earlier media-slot package (`compare/view.rs` mode row width test, `node/body.rs` empty slot heights); none was added here.
- A document opened with `--graph` has no path in dev_app, so File > Save writes `<title>.graft.json` into the working directory (seen in this pass; not changed here).

## X4 review-gap pass

- Merge: `graft-realworld-1` is merged into x/X4 (`d5a1244`). The image loader keeps X4's design (it uses the media slot, `FileKind::Image`); the inline `img()` preview, `preview_rect` and `growing_preview` of that branch are not carried over, since the slot now draws the image and takes part in the resizable-node layout. Everything else of the resize work (`media_fill`, locked frames, `blocked.rs` pulse) is taken as it was.
- Increment seed mode: the widget keeps showing the seed the user set (the base). The engine commits the seed it used at job start (`JsonSeedState::next`: the base the first time or when the base changed, then last + 1), so each run uses a new seed while the widget does not move. Writing the committed seed back into the widget would change the document on every run (a dirty tab and an undo entry per run). This is recorded as an open choice, not decided here: leave the widget on the base (current) or write back after each run.
- Outputs lists only `Saved` records. Text files written by Preview Text live under the temp directory (`Preview` kind) and never appear in Outputs, so text mode is reached through a saved text file, the Outputs "Open" button or a drop on the viewer. Opening a non-PNG file there no longer reports "carries no embedded graph" (only PNGs can hold a graph).
- Real OS dialogs: Choose file, Locate (file), File > Export Workflow, File > Open (bundle zip) and the Outputs "Open" button were driven through the real GTK file chooser (xdg-desktop-portal-gtk in a private session bus and runtime dir inside the nested compositor), not through the dev presets. The model Locate is an in-app picker and was exercised separately.
- Limit: at 900 px wide the dock viewer stage is small (the gallery keeps most of the dock height); media there is legible but small. Not changed here.
- Evidence ($GRAFT_EVIDENCE_DIR/X4/): the canvas after a run, Outputs newest, loaders before a run and compare (side by side, wipe, onion) at 2000 and 900 px, scale 1.0 and 1.5, plus Settings (ffmpeg, ffprobe), the socket hue crop, the text Outputs shot and the dialog shots.

## X7 pass (memory, plugins window, manifest labels, .graft)

- Status bar: a VRAM and a RAM segment (bar, used / total), live from `EngineEvent::Memory` plus a 2 s poll (RAM changes without events). Narrow layout shows the compact readings. Hovering it (250 ms grace) or clicking it (pins) opens the resident-models card: tier chip (VRAM / RAM / Disk), size, In use / Pinned / Unloads-after-use chips, a per-model Unload button, and Free VRAM / Unload All Models. File names are shown without their folder, a checkpoint's part (UNet, VAE, text encoders) beside it.
- Run menu (new, moved out of Graph): Run, Cancel Run, Free VRAM (offload), Unload All Models. The accelerators Ctrl+Shift+M / P / R are bound but did not fire through wtype in the nested compositor; the menu items were used for the evidence.
- Node hover card: a node with Free VRAM or Unload Model run info shows mode, freed, VRAM free after and the moved / unloaded model names instead of its description (the card is capped to the canvas and grows upwards near the dock).
- Plugins window (Window > Plugins): XG's window (add from git with versions, update, pin, remove) extended at the merge with the environment state and node count of each plugin, its problems in full (an unreadable manifest is a red row with a not-in-use chip) and a Reload Plugins button; the summary of a reload shows in the window. Reload Plugins (Window menu or the button) swaps the registry the node catalog reads, so open graphs update and Add Node shows new nodes without a restart.
- Category labels: the catalog now reads the engine's registry (before, the app listed only built-ins) and uses the manifest `category_labels`; the title-case table stays the fallback. Seen in Add Node (right-click) and the palette tree.
- Coordinator items: `graft-realworld-1` merged; "group" meaning subgraph swept in user-visible text and docs; the workflow extension is `.graft` (JSON inside), `.graft.json` and `.leaxer.json` still open and a save of one writes `<name>.graft`; bundles hold `workflow.graft` and still read older names. Kept on purpose: `python/plugins/graft-detect/subgraphs/face_detailer.graft.json` (referenced by the plugin manifest, pyproject and two gate scripts) and the lane history under `docs/lanes/` and `docs/design/`. `graft <file.graft>` opens files in the app (the desktop entry says `Exec=graft %F`).
- X7 review round 2: the Plugins window has the capability review in its add and update confirmation ("Approve and install"), "Remove unused versions…" with the size, one "built-in" chip, rows that keep Update, Pin and Remove in their own column with the source on its own line, and the cause of a failed environment. Accelerators: Run Ctrl+Enter, Free VRAM Ctrl+Shift+M, Reload Plugins Ctrl+Shift+R, Plugins Ctrl+Alt+P (Ctrl+Shift+P was bound twice, to Python setup and Plugins; Python setup keeps it) — all checked with real key input once the nested compositor had a persistent virtual keyboard (a keyboard that only exists during each wtype call is never seen by the app). A missing model and a node of a plugin that is not installed are calm (muted, a note on the model input, a plug glyph on the title; Download, Locate and Install in the hover card, which can be entered with the pointer, and in the status line when Run is blocked); no orange band. An engine document opened by another client (MCP) gets a tab. One decimal unit for sizes (KB, MB, GB). The status bar shows the card's VRAM before any worker runs (driver query, 4 s cache). On a narrow bar the engine text and event counter step aside while a run or a refused Run has a message to show. The model folder watcher ignores file reads (its own scan woke it every 0.5 s and the canvas dropped its hover each time).
- Seen and not changed: `cargo xtask check-tokens` reports two literals that are not from this pass (`settings.rs` label width multiplier, `viewer/views.rs` 30 ms timer). At 900 px wide the status bar clips the last label while a run message is shown.
- Evidence ($GRAFT_EVIDENCE_DIR/X7/, real engine, real FLUX Q4 then SDXL run on the GPU): status bar during the FLUX run and after Free VRAM, Run menu, resident-model card before and after a single unload and after Unload All, Free VRAM run info on the node card, Plugins window (installed list, add from a local git repo, error row, reload summary), a node added to an installed plugin appearing in Add Node after Reload Plugins, manifest labels in Add Node; at 2000 and 900 px, scale 1.0 and 1.5 (not every shot exists in all four combinations; the file names carry the size and scale).

Continued in [app-2.md](app-2.md) (items 24 to 28, merged from `graft-realworld-1`).
