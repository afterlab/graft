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
