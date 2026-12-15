# Contract: design-token module

Code: `crates/graft-tokens` (values), `crates/graft-ui/src/theme.rs` (the one adapter to GPUI and the
gpui-kit theme bridge).

## 1. Shape

`graft-tokens` is toolkit-free: it returns plain data (`Rgba` sRGB 0..1, design pixels as `f32`,
`Duration`s). 1 design px = 1 logical pixel at zoom 1. Only `graft-ui/src/theme.rs` converts to GPUI
types (`Rgba`/`Hsla`, `Pixels`, `Rems`), so a toolkit switch rewrites the adapter and the drawing layer,
never the tokens. `cargo xtask check-tokens` fails on raw colour, pixel/rem and duration literals in
`crates/graft-ui`.

| API | Returns |
|---|---|
| `color(ColorRole)` | `Background, Canvas, SurfaceSunken, Surface, SurfaceRaised, Field, Foreground, OnAccent, Muted, Faint, Border, BorderHover, BorderActive, Accent, AccentHover, AccentPressed, Ok, Warn, Error, ViewerCheckerLight/Dark, CanvasBlack/Grey/White, Label(1..=8)` |
| `SURFACE_LADDER`, `surface(level, State)` | ladder Background → Surface → SurfaceRaised → Field; hover = one step up, pressed = one step down, disabled = 40 % |
| `hover_of(c)`, `pressed_of(c)`, `Rgba::mix` | recipes for coloured fills (accent, status): hover = 12 % towards white, pressed = 15 % towards black |
| `selection_wash()`, opacity consts | selected row/header = Accent at 24 % + a 2 px Accent leading edge; marquee fill 15 %; dim 60 %; chip outline 50 %; unconnected optional socket 40 % |
| `socket(SocketRole)`, `socket_for(&Type) -> (SocketRole, SocketShape)` | socket palette (§2); `List<T>` → T's colour with the ring shape |
| `radius(Radius)` | Small 3 (controls, chips, popups), Medium 6 (panels, menus), Large 12 (dialogs), XLarge 16, Panel 0, Full (node cards and frames use `canvas::NODE_RADIUS`) |
| `space(Space)` | XXS 2, XS 4, S 8, M 12, L 16, XL 24, XXL 32, plus chrome gaps and paddings |
| `size(Size)` | control 26, rows 28–32, title bar 34, icons 12/16/20, slider track 4 / handle 12, panel min width 300; canvas: grid 25, node width 240, title band 36, row 26, caption line 22, socket 12 (14 hovered, hit 16), reroute 10, link hit 12, preview max 320, wire 1 / emphasis 2, drag threshold 4, snap radius 24, minimap 200×140; node-row controls 22, step button 16, slider value cell 40, toggle track 28×16 with a 12 knob |
| `font(TypeRole)` | Ui Inter 12/500, UiSmall 10.5/500, UiSmallStrong 10.5/600, Value Geist Mono 11.5/500 (every number, seed, hash, duration), Title Inter 13/600, NodeTitle Inter 14/600 (node titles), NodeLabel Inter 13/500 (node row labels) |
| `shadow(Elevation)` | Flat none; Popup 0 0 8 @45 %; Dialog 0 12 40 @60 %; Drag 0 18 48 @55 %; Node 0 2 10 @55 %; NodeSelected 0 6 20 @70 % |
| `motion(Motion, reduced)` | Fast 80 ms ease-out (hover, toggles); Pop 140 ms ease-out + 4 px rise (menus, palette); Sweep 1600 ms (indeterminate progress); Highlight 2000 ms (agent edits, "what changed"); `None` for every direct manipulation (pan, zoom, drags, wipes, sliders) |
| `REM_PX` | 12: the interface text size, which gpui-kit's Root uses as the window rem; the canvas zooms by setting rem = `REM_PX × zoom` inside its element |
| `zoom::{MIN, MAX, LOD_FULL, LOD_COMPACT, WHEEL_STEP}` | 0.1, 2.0, 0.6, 0.3, 1.1; at or above `LOD_FULL` every visible node is a live card; in the compact band nodes are painted, except the live ones (armed by a press on a control, holding a focused field, being slider-dragged, with an open option list), which get the same live card at the canvas zoom; hovering never makes a node live (hover adds the border highlight and the socket enlarge only); below `LOD_COMPACT` silhouettes |
| `canvas::MINIMAP_MIN_CANVAS` | 1000 logical px; a canvas narrower than this collapses the minimap (and drops the Snap button from the zoom controls) so they never cover node content |
| `canvas::run_pill::*`, zoom controls | the floating Run widget, flat (no shadow): `THICKNESS` 52, `INSET` 27 from the canvas edge, the Run button a `BUTTON` 40 white circle with a #101010 icon, `ICON` 18, `PITCH` 45 between items, fill #191919, a 1 px #1e1e1e border, the count and chevron #eaeaea; the zoom controls in the bottom-right corner are quiet buttons with no box: Snap to Grid (dots, Accent when on), Fit (corners) and the percentage with a chevron that opens the zoom menu (Zoom In, Zoom Out, Zoom to 100%, Zoom to Fit, Snap to Grid, Minimap) |
| `Size::{NodeResizeHandle, NodeMediaMinWidth, NodePreviewMin}` | 16, 224, 96; node resizing: the handle is the bottom-right corner (and, for a node that resizes in width only, the right edge below the title band), `NodeResizeHandle` screen px across at zoom ≥ 1, with a resize cursor on hover; a node is never narrower than its content minimum (`NodeMinWidth`, the seed width, the title, output labels and the longest word of each input label, at most `NodeCardWidth`), a node with a media slot never narrower than `NodeMediaMinWidth` (the video transport fits) nor shorter than its rows plus the slot's own rows and a `NodePreviewMin` picture area; the slot fills the card width less `Space::S` on each side |
| `Size::NodeChangedDot` | 5; the accent dot between a row label and its control that marks an input whose constant differs from the manifest default (Reset to Defaults and the per-input Reset clear it) |
| `canvas::socket::{MISSING_RING, MISSING_STROKE, MISSING_ALPHA, MISSING_PULSE_COUNT, MISSING_PULSE_GROWTH}`, `activity::{MISSING_PULSE, FAIL_ACCENT}` | 1.75, 0.18, 70 %, 3, 2.4, 1800 ms, 3; a required input with no value or link never shows a red border: its socket gets an Error ring 1.75 times the dot at 70 % (stroke 0.18 of the dot) and the hover cards explain; a Run the engine refuses for a needed node pulses that ring 3 times over 1800 ms, growing to 2.4 times and fading; a node that failed in the last run gets a 3 high Error accent along the top of its title band (the message in its hover card, a one-click fix in its context menu) |
| `timing::SUBMENU_DELAY` | 180 ms; a menu row with a submenu opens it after the pointer rests this long (a safe triangle keeps it open while the pointer travels) |
| `breakpoints::{WIDE, MEDIUM}`, `breakpoints::classify(width) -> Breakpoint` | 1600, 1100 (the layout is the same at every breakpoint: no side docks; the classes only key the remembered dock state); `Breakpoint::{Wide, Medium, Narrow}` |
| `dock::{BOTTOM_HEIGHT, TAB_MAX_WIDTH, DIRTY_DOT, DIALOG_WIDTH}` | the one bottom dock's default height (220; it starts collapsed to its tab strip until the first job or log error); a workflow tab's largest width (220), its unsaved dot (6) and the interface/recipe dialog (560). `Size::TabBar` (32) is the workflow tab row; `Size::TitleBar` (34) the menu row |
| `window::*`, `timing::*` | default/min window size; preview interval, toast, recovery debounce, layout-save debounce (600 ms), dev feed interval, frame idle gap (250 ms: longer frame intervals are idle, not frame time), frame-log interval (1 s) |
| `canvas::*` | dotted grid on a flat `Canvas` (#101010): one `GRID_DOT` 1 screen px dot (whole device pixels) per `NodeGrid` = 25 cell, `GRID_DOT_INK` #505050 at full strength; spacing doubles below 12 screen px; the dots fade out between zoom 0.18 and 0.45 and with a vignette fixed to the viewport (`grid_vignette`: full strength inside `GRID_VIGNETTE_INNER` 0.3 of the half-width and half-height, an ellipse with the viewport's aspect, nothing past `GRID_VIGNETTE_OUTER` 0.88, smoothstep between; only the dots fade); one lattice: snap to grid (on by default) moves nodes, reroutes and frames by the `NodeGrid` spacing, node widths and heights round up to multiples of it (`NodeCardWidth` 272 shows as 275), a new or fitted frame pads its nodes by one cell and rounds outward to the grid and a resized frame's corner lands on it (Snap on or off), a frame grown around a grown node grows by whole cells, Graph > Align to Grid snaps the selection (or everything); node cards and frames: `NODE_RADIUS` 8 (outer edge) and `NODE_BORDER` 1 graph unit (the radius scales with the zoom; a card's border is one hairline, a frame's never thinner), card border `NODE_BORDER_INK` #333333 (`NODE_BORDER_HOVER` #4a4a4a hovered, an Accent `SelectionEdge` border over it when selected), card fill `NODE_FILL` #1a1a1a; fields, selects, prompts and plots inside a card `NODE_CONTROL_RADIUS` 6; the header (`NodeTitleBand` 36) has the collapse chevron at the left (`IconSmall`), the `NodeTitle` title, the muted category, the lock glyph's room and an info icon (`Icon`, the node description as a tooltip) at the right, `Space::M` padding and a `NODE_RULE_ROLE` (Border) hairline under it (none when collapsed); the body starts `NODE_BODY_PAD` 4 under it: outputs first, right-aligned with their sockets on the right edge, then inputs, left-aligned with their sockets on the left edge; an input with a control shows its label on a `NodeCaption` 22 line and the control full width under it (`NodeControl` 22, `Space::Xs` after it); a required input to fill by a link, file or model gets a `NODE_REQUIRED_MARK` asterisk in `NODE_REQUIRED_ROLE` (Accent) at `NODE_REQUIRED_TYPE`; a changed input's reset button sits at the right end of its caption line and shows only while the row is hovered; wire handles (half the horizontal distance, at least 40), frame fill 7 % / border 45 % of the label colour, painted text skipped below 3 screen px, frame titles never below 11 screen px, fit margin 48 (Fit never zooms in past 100 %), the development examples' frame-time overlay (backdrop SurfaceSunken at 88 %, 120 frames averaged, auto-pan 900 screen px/s), 400 cached widget entities, the add-node palette lists 10 rows at once and the development examples' history list the newest 24 transactions, node title band Surface over the `NODE_FILL` body; `SEED_DIGITS` 16 and `MONO_ADVANCE` 0.6 (Geist Mono glyph advance per em) give the seed minimum width: a node with a seed widget is never narrower than the width at which all 16 digits, the input padding, the mode and randomise buttons and the hairlines fit in the full-width field (≈176 at the default tokens; `NodeMinWidth` 160 for every other node); `canvas::socket::*` socket shapes as shares of the dot diameter, centred on the card edge: a ring of the card fill 0.16 of the dot wide around each, a hovered socket (or the one a dragged wire would connect to) grows to 14 with a halo of its colour 1.9 times the dot at 28 %; square corner radius 1/6, ring stroke 1/5 around a 36 % core, seed notch 28 % wide × 42 % deep; wire styles: angled corners radius 12 with a 24 stub before a backwards turn, curved pieces sampled 24 times for hit-testing; below the compact band wires are simplified (straight, sharp corners) and drawn over the silhouettes at 55 %; node colours `label1`..`label8` (Red, Orange, Yellow, Green, Teal, Blue, Purple, Pink) tint the title band 42 % and the body 7 %; a bypassed node's title band takes `BYPASS_LABEL` (Purple) at `BYPASS_TINT` 55 %, a muted node is dimmed; minimap (`MinimapWidth` 200 × `MinimapHeight` 140) on SurfaceSunken at 92 %, uncoloured blocks Muted at 55 %, frames 22 % of their label colour, the viewport rectangle Accent with a 10 % fill |
| `activity::*` | node run look: `ActivityPhase` (queued Muted, running AccentHover, cached Label(5) teal, done Ok, failed Error, cancelled Warn, skipped Faint) through `phase_role`; the running node gets a `ACTIVE_EDGE` 3 outline, a glow (`GLOW_BLUR` 26, `GLOW_SPREAD` 2, opacity 28 % to 70 % over a `PULSE_PERIOD` of 1400 ms), a `PROGRESS_HEIGHT` 4 bar along the bottom of its title band and its step count (`12/200`) over the category; every phase has a `STATE_EDGE` 1.5 outline (settled phases at `SETTLED_EDGE_ALPHA` 55 %, a cancelled node at full strength), queued and skipped nodes are washed with the canvas colour at `QUEUED_WASH` 38 % and a skipped node's outline is dashed; the tag (`TAG_HEIGHT` 20, `TAG_TYPE` UiSmallStrong) sits in the header where the category ends, covering it, and reads the phase ("queued", "running", "cached", "1.4 s", "failed", "cancelled", "not run"; a running node with a step count shows the count there instead); below zoom `TAG_TEXT_MIN_ZOOM` 0.45 it is a bare dot above the top-right corner; a node's run preview (the Sampler's live and final latent) sits in the node under its rows at the card's width (the node grows by it, like a Save image preview), shown from zoom `PREVIEW_MIN_ZOOM` 0.3; the edge indicator for an off-screen running node is `INDICATOR_WIDTH` 210 × `INDICATOR_HEIGHT` 30, `INDICATOR_INSET` 14 from the canvas edge and clear of the `INDICATOR_RESERVED_WIDTH` 320 corner that holds the minimap and zoom controls; panning to a node zooms in to at least `REVEAL_MIN_ZOOM` 0.6; animations (the glow pulse, the agent highlight fading) redraw every `REDRAW_INTERVAL` 33 ms rather than every vsync; nodes an agent just edited get an `AGENT_ROLE` (Label(7), violet) outline of `AGENT_EDGE` 2.5 and a glow (`AGENT_GLOW_BLUR` 22, `AGENT_GLOW_ALPHA` 60 %), held `AGENT_HOLD` 2600 ms and faded over `AGENT_FADE` 1800 ms |

Rem adapters in `theme.rs`: `rem_of(px)`, `rem_size`, `rem_space`, `rem_radius`, `StyledExt::type_role_rem` (a type role in rems) and `zoomed_font_px` (painted text at a zoom: every label, value and frame title the canvas paints below the full level of detail is sized through it). Node cards on the canvas are sized only through these, so a card at zoom z is the zoom-1 card scaled by z; hairlines stay 1 px at every zoom.

Bounds: a widget's manifest `min`/`max` carry no ordering promise; controls order them before clamping (an unreadable bound is open, a maximum below the minimum pins the widget to its minimum; an integer range that holds no whole number pins to the first whole number above its minimum).

Option lists: a select trigger on the canvas opens an option list under itself at the window's own type scale (not the canvas zoom), at least `MenuMinWidth` wide with Popup elevation; a pick, Escape, a press outside it or any pan or zoom closes it.

Keyboard focus = the control's own border turns Accent (no second ring). Colour is never the only
carrier of meaning: socket shape and tooltip carry the type; error states add an icon and text.

## 2. Socket palette

Hues follow the associations node-graph users already know.

| Type | Colour | Shape |
|---|---|---|
| Model | violet `#C87AF0` | circle |
| Clip | gold `#F0C93C` | circle |
| Vae | rose `#E0567B` | circle |
| Conditioning | orange `#F2713C` | circle |
| Latent | magenta `#E05AD2` | circle |
| Image | blue `#5A7CF0` | circle |
| Mask | green `#4CD964` | circle |
| Int / Seed | cyan `#4AC8D4` | circle / notched circle |
| Float | yellow-green `#8FD44A` | circle |
| String | mint `#B4E3AB` | circle |
| Bool | chartreuse `#C7DC3C` | circle |
| ModelFile | pale gold `#F5E3A1` | circle |
| Opaque<…> | steel `#8FC0E3` | square |
| File<…> | neutral `#C9C9C9` | square |
| Audio / Video | `#7C5CFF` / `#2FC8A0` | circle |
| List<T> | T's colour | ring with inner dot |

## 3. Theme bridge, fonts and shell

The shell (`graft-ui`): `theme::apply` + `theme_map::colors` (every gpui-kit `ThemeColor` field, derived from token roles only), `assets` (fonts and icons embedded with `include_bytes!`, composed over gpui-kit's bundle), `icons` (the typed `Icon` enum), `actions` (every action, the key-context names and the default keymap as one table), `bridge::EngineBridge` (engine events in through an async-channel receiver), `layout_store` (dock layout per breakpoint in `<data dir>/ui/layout.json`), `arrangement` (default docks per breakpoint), `shell` (title bar, dock area, status bar, narrow-layout sheets).


At start-up `theme::apply(cx)` writes gpui-kit's global `Theme` from tokens: every `ThemeColor` field
(base, accent/primary, status, buttons, lists, tables, tabs, bars, sidebar, scrollbar, controls, charts); `font_family` "Inter",
`mono_font_family` "Geist Mono", `font_size` = `REM_PX`; radii; dark mode only. Inter and Geist Mono are
vendored under `assets/fonts/` (OFL, licence files alongside) and registered with
`cx.text_system().add_fonts(...)`, so the platform font never leaks in. Icons: a vendored, pinned subset
of an MIT icon set under `assets/icons/`, reached through a typed `Icon` enum.
