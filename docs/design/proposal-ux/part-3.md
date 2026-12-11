<!-- proposal-ux, part 3 of 3; continued from part-2.md -->

## 6. UI architecture

`leaxer-ui` is a GPUI application built only on `gpui-kit` 0.13 (default `gpui-pre` backend). It holds
no document logic: it renders `leaxer-host` state and turns input into `Transaction`s.

~~~text
crates/leaxer-ui/src/
  app.rs                 Application, actions, keymap, window open (gpui_kit::open_window is async)
  tokens/                THE design-token module: color.rs, metrics.rs, type_role.rs, elevation.rs,
                         state.rs (recipes), motion.rs, socket.rs
  theme.rs               tokens → gpui-kit Theme (colors, fonts, radii) + font registration
  kit/                   Leaxer wrappers over gpui-kit: button(kind), field, value_field, section,
                         badge, chip, progress_line, icon(role), tooltip — all styled from tokens
  shell/                 workspace.rs (DockArea + presets + persistence), top_bar.rs, status_bar.rs,
                         start_screen.rs, approvals.rs, drop.rs (PNG/graph/model file drops)
  canvas/                view.rs, viewport.rs, zoom_scope.rs, spatial.rs, lod.rs, paint_wires.rs,
                         paint_far.rs, card.rs, sockets.rs, gesture.rs, hit.rs, snap.rs, palette.rs,
                         placement.rs, clipboard.rs, minimap.rs, frames.rs, reroutes.rs, menus.rs
  widgets/               port editor factory + seed, model picker, prompt, mask painter, curve, color,
                         image picker
  panels/                inspector/, viewer/ (single, compare, gallery, manifest_diff), queue.rs,
                         models/ (tree, table, details), log.rs, app_mode/
  bridge/                session.rs: subscribes to Host change sets and engine events; entity updates
~~~

### 6.1 Design-token module (single source)

`leaxer_ui::tokens` is the only place a colour, pixel metric, radius, duration or font size is written. All
values are design pixels where 1 design px = 1 GPUI logical pixel; physical pixels are derived only in
painting code (hairlines snap via `window.pixel_snap`). A `scripts/check-tokens` grep (not a test suite)
flags raw `rgb(0x…)`, `px(<literal>)` and `Duration::from_millis` outside `tokens/`.

~~~rust
pub enum Color { Background, Canvas, SurfaceSunken, Surface, SurfaceRaised, Field,
                 Foreground, Muted, Faint, Border, BorderHover, BorderActive,
                 Accent, OnAccent, AccentHover, AccentPressed, Ok, Warn, Error,
                 CheckerLight, CheckerDark, ViewerCheckerLight, ViewerCheckerDark,
                 CanvasBlack, CanvasGrey, CanvasWhite, Label(u8 /*1..=8*/), Socket(SocketKind) }
pub fn color(c: Color) -> Hsla;
pub fn surface_step(c: Color, steps: i8) -> Color;      // ladder: Background → Surface → SurfaceRaised → Field
pub enum Radius { Small, Medium, Large, XLarge, Full, Panel }
pub enum Space  { XXS, XS, S, M, L, XL, XXL, Gutter, PanelHeader, ChromePadding, ChromeGap,
                  ChromeGroupGap, ControlInset, PropertyGutter, SectionPadding, MenuItemY, MenuItemX }
pub enum Size   { /* control, row and canvas extents, below */ }
pub enum Elevation { Flat, Popup, Dialog, Drag }
pub enum TypeRole { Ui, UiSmall, UiSmallStrong, Value, Title }
pub enum Motion { Fast, Pop, Sweep, Highlight, None }
pub fn motion_enabled() -> bool;                         // LEAXER_REDUCED_MOTION kill switch
~~~

Palette (dark theme):

| Role | Value | Use |
| --- | --- | --- |
| Background | `#111111` | Window, workspace, gutters between panels |
| Canvas | `#131313` | Node canvas and viewer work area |
| SurfaceSunken | `#0B0B0B` | Wells: thumbnails, plot backgrounds |
| Surface | `#181818` | Panel chrome, headers, status bar, list rows, card title band |
| SurfaceRaised | `#222222` | Cards, menus, popups, dialogs, hover step on Surface |
| Field | `#2B2B2B` | Input cells, slider tracks |
| Foreground / OnAccent | `#FFFFFF` | Primary text; text on Accent |
| Muted | `#999999` | Secondary text, resting icons, units |
| Faint | `#666666` | Placeholders, tertiary labels, grid dots, separators |
| Border / BorderHover / BorderActive | `#2E2E2E` / `#4A4A4A` / `#626262` | Hairlines at rest / hover / drag |
| Accent / AccentHover / AccentPressed | `#0A78C8` / `#3F96D5` / `#0863A6` | Selection, focus, primary action (OnAccent on Accent 4.6:1) |
| Ok / Warn / Error | `#3FBF6B` / `#E6A23C` / `#E0554E` | Cached/done, warnings, failures |
| ViewerChecker light/dark | `#3A3A3A` / `#2A2A2A` | Transparency grid in the viewer |
| CanvasGrey / Black / White | `#808080` / `#000000` / `#FFFFFF` | Viewer surrounds for judging edges |
| Label 1–8 | `#D97C7C #D9A66C #C9C76B #83BD84 #68BABA #799ED2 #AA8ACC #CE89B4` | Frame colours, queue tags |

Metrics: radius Small 3 (controls, chips, popup frames), Medium 6 (node cards), Large 12 (dialogs),
XLarge 16, Panel 0 (square panels), Full = pill. Spacing XXS 2, XS 4, S 8, M 12, L 16, XL 24, XXL 32,
Gutter 6, PanelHeader 10, ChromePadding 3, ChromeGap 4, ChromeGroupGap 12, ControlInset 1, MenuItem 6×10.
Sizes: Control 26 (painted box 24), ControlRoomy 32, HeaderRow / FooterRow / ListRow 32, PropertyRow 28,
TitleBar 34, Icon 12/16/20, ScrollBarTrack 12 (thumb 8), SliderTrack 4 / handle 12, ProgressTrack 6,
TooltipMaxWidth 320, MenuMinWidth 200, PanelMinWidth 300, PropertiesLabelWidth 96, ValueCellMin 72;
canvas: NodeGrid 16, NodeCardWidth 240, NodeTitleBand 32, NodeGroupTitle 30, NodeSocketDot 8 (12 hovered),
NodeRerouteDot 10, NodeLinkHandleMin 32, NodeLinkHit 12, NodeColumnGap 80, NodeRowGap 24, SelectionEdge 2,
ImageThumbnail 72, NodeMinimap 200×140. Strokes: hairline 1 (snapped), link 1, emphasis 2, focus ring 1.5.
Elevation: Popup `0 0 8 rgba(0,0,0,.45)`, Dialog `0 12 40 rgba(0,0,0,.6)`, Drag `0 18 48 rgba(0,0,0,.55)`.
Type: Ui Inter 12/500, UiSmall Inter 10.5/500, UiSmallStrong 10.5/600, Value Geist Mono 11.5/500 (every
number, seed, hash, duration), Title Inter 13/600. Motion: Fast 80 ms ease-out (hover, toggles), Pop
140 ms ease-out with a 4 px rise (menus, popups, palette), Sweep 1600 ms in-out (indeterminate progress),
Highlight 2000 ms ease-out (agent edits, "what changed" fades), None for every direct manipulation. State recipes: hover = one ladder step up + BorderHover; pressed = one
step down (AccentPressed on accent); selected row = Accent wash at 24% over the row surface + 2 px Accent
leading edge; keyboard focus = the control's own border turns Accent (no second ring); disabled = resting
ink at 40% and no hover response; overlays: marquee fill 15%, drag ghost 60%, dim 60%.

Socket palette (`SocketKind` → colour + shape; colour is never the only carrier — shape and tooltip too):

| Type | Colour | Shape |
| --- | --- | --- |
| Model | `#C87AF0` violet | circle |
| Clip | `#F0C93C` gold | circle |
| Vae | `#E0567B` rose | circle |
| Conditioning | `#F2713C` orange | circle |
| Latent | `#E05AD2` magenta | circle |
| Image | `#5A7CF0` blue | circle |
| Mask | `#4CD964` green | circle |
| Int / Seed | `#4AC8D4` cyan | circle / circle with notch |
| Float | `#8FD44A` yellow-green | circle |
| String | `#B4E3AB` mint | circle |
| Bool | `#C7DC3C` chartreuse | circle |
| Enum | `#F5E3A1` pale gold | circle |
| Opaque<…> | `#8FC0E3` steel | square |
| File<…> | `#C9C9C9` neutral | square |
| Audio / Video | `#7C5CFF` / `#2FC8A0` | circle |
| List<T> | T's colour | ring (hollow) with inner dot |
| optional, unconnected | type colour at 40% | hollow |

`theme.rs` maps tokens onto gpui-kit's `Theme` (`Theme::global_mut` / update): background, foreground, border,
accent, muted, popover, list, input, scrollbar and danger colours; `font_family` "Inter",
`mono_font_family` "Geist Mono", `font_size` 12 px (gpui-kit's Root sets the window rem from it),
`radius` 3, `radius_lg` 12, focus ring off (focus is the border). Inter and Geist Mono are vendored
(OFL) and registered at start with `cx.text_system().add_fonts(...)`, so the platform font never leaks in.
Icons: a vendored, pinned subset of an MIT icon set (regular/bold/fill weights) registered as assets,
accessed through a typed `Icon::…` enum with two roles (Chrome 16 px bold, Control 20 px fill).

### 6.2 Shell and dock layout

- **Top bar** (HeaderRow 32): graph tabs (dirty dot, close), "+" (start screen: templates, recent, open),
  Graph | App segmented control, **Run** (Primary; Ctrl+Enter; split button: Run, Run front of queue
  Ctrl+Shift+Enter, Run to selected, Batch count), queue chip ("2 queued"), auto-run toggle.
- **Status bar** (FooterRow 32): activity text (last edit/refusal message) · running job "Sampler 14/28 ·
  3.1 it/s · ETA 0:05" · worker chip (Stopped/Starting/Ready/Busy/Crashed, click for actions) · VRAM meter
  (used/total, segment per resident model on hover, Unload / Stop worker) · approvals waiting (badge).
- **Panels** (gpui-kit `DockArea`, `DockLayout` builder, each panel implements the dock `Panel` trait):
  Graph (center), Viewer + Gallery, Inspector, Queue, Models, Log. Panel headers are 32 px Surface with a
  hairline foot; panels are square (radius 0) with 6 px Background gutters.
- **Presets** chosen by logical window width (hysteresis 60 px), each persisted separately with
  `DockArea::dump/load` and a layout version:

~~~text
Wide (≥ 1400 logical, e.g. 2000):
┌─────────────────────────────────── top bar ─────────────────────────────────────┐
│ Models | Queue │            Graph canvas                │ Viewer  (A/B, live)   │
│   (left 280)   │                                        │───────────────────────│
│                │                                        │ Inspector (right 460) │
│                ├────────────────────────────────────────┤                       │
│                │ Log (bottom 180, collapsed by default) │                       │
└─────────────────────────────────── status bar ──────────────────────────────────┘

Compact (< 1400, e.g. 900):
┌────────────────────── top bar (tabs collapse to a menu) ─────────────────────┐
│▌│              Graph canvas                    │ Viewer | Inspector (360)    │
│▌│ (left dock collapsed to its tab strip:       │ (tabs, one at a time)       │
│▌│  Models, Queue, Log open as overlays)        │                             │
└────────────────────────────── status bar ────────────────────────────────────┘
~~~

  The canvas never gets narrower than 420 px; at Compact the inspector and viewer share one tab group and
  the side docks open on demand (gpui-kit's collapsed tab bar). App mode replaces the center with the form.
- Window: first show 1600×1000 (clamped to the screen), minimum 900×600, title "Leaxer — <graph>". All
  metrics are logical px, so 1.0 and 1.5 scale factors render the same layout with crisper glyphs at 1.5;
  hairlines and socket dots are snapped to device pixels so nothing blurs at 1.5.

### 6.3 Node canvas: structure and rendering

The canvas is Leaxer's own element tree inside the Graph panel:

1. **Background layer** (one `canvas()` element): Canvas fill, dot grid every NodeGrid×zoom in Faint
   (grid fades out below 0.4 zoom), frames (Label colour at 12% fill, 1 px border, NodeGroupTitle band with
   the title drawn at screen-constant size so frames stay readable as landmarks when zoomed out).
2. **Wire layer** (one `canvas()` element): every visible wire painted with `PathBuilder::stroke` +
   `cubic_bezier_to` (horizontal tangents, handle = max(NodeLinkHandleMin, |dx|/2)) and `window.paint_path`,
   colour = source socket kind, width 1 px screen (2 px when hovered or attached to a selected node),
   constant at every zoom. Wires through reroutes are chained segments. A running node's input wires carry
   a subtle moving dash (Motion-gated; disabled under reduced motion). Wire hit-testing uses the same curve
   flattened to a polyline with a NodeLinkHit (12 px) band.
3. **Card layer**: visible nodes as **real GPUI elements** (absolutely positioned `div`s) wrapped in one
   `ZoomScope` custom element. `ZoomScope` implements `Element` and runs its child's `request_layout`,
   `prepaint` and `paint` inside `window.with_rem_size(Some(base_rem × zoom), …)` (both layout and prepaint
   run in GPUI's Prepaint draw phase, which `with_rem_size` requires) and refines the text style's font size
   in rems. Card metrics are written in rems derived from tokens (`tokens::rem(Size::PropertyRow)`), so
   zoom scales layout, text and gpui-kit widgets together, and hit-testing stays correct because layout is
   real. The effective rem is quantised to 1/4 logical px to bound glyph-atlas variety while zooming.
4. **Overlay layer**: marquee, dragged wire, snap highlight, placement ghost, cut line, minimap
   (bottom-right, 200×140, with zoom buttons and slider), agent-edit highlights.

**Level of detail** (with 10% hysteresis so cards do not flicker at boundaries):

| Zoom | Cards | Widgets | Wires |
| --- | --- | --- | --- |
| ≥ 0.6 | full elements | live gpui-kit widgets | Bézier |
| 0.35 – 0.6 | elements, read-only | values as text; click zooms to 0.8 around the node to edit | Bézier |
| 0.15 – 0.35 | painted (`paint_far.rs`: quads, title via cached shaped lines, socket dots) | none | Bézier, 8 segments |
| < 0.15 | painted blocks in the category tint, no text; frames keep titles | none | straight, selected only highlighted |

**Culling and scale (1000+ nodes)**: a uniform spatial hash (512 design-px cells) of node and reroute
bounds, updated from change sets, gives visible ids per frame; only those become elements (or painted
blocks). Wires are culled by the bounding box of their control points. Widget state (gpui-kit
`InputState` entities etc.) is created lazily per visible port and kept in an LRU of ~200 so scrolling back
keeps cursor and undo state. Cards measure their height once per (type, collapsed, visible rows,
preview size) and cache it for culling and wire anchors. Live preview images are `Arc<RenderImage>` (BGRA
frames) swapped on update, with the old image released via `window.drop_image` so the sprite atlas does
not grow during long sampling runs.

### 6.4 Node card anatomy

~~~text
╭──────────────────────────────────────────────╮  SurfaceRaised card, Border hairline, radius 6
│ ▾ Sampler                         SDXL · 6.4s│  title band 32, Surface; caret; title Ui; arch/status UiSmall
│━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━│  2 px progress line in Accent while running
│                                       latent ●│  outputs first, right edge
│● model    ← LoRA Loader.model                 │  linked input: source label, no widget
│● positive ← Prompt.conditioning               │
│○ seed     [ 1240        ] [🎲] Random ▾       │  every widget row has its socket on the left edge
│● steps    [■■■■■■■□□□□□□ 28]                  │  PropertyRow 28, real gpui-kit widgets
│● sampler  [ dpmpp_2m_sde          ▾]          │
│  ▸ Advanced (3)                               │  advanced rows collapsed per card
│┌────────────────────────────────────────────┐│
││        live preview (step 14/28)            ││  SurfaceSunken well, aspect-correct, ≤ 2× width tall
│└────────────────────────────────────────────┘│
╰──────────────────────────────────────────────╯
~~~

States (each also changes something other than colour): **selected** 2 px Accent inset outline;
**queued** Muted clock glyph in the band; **running** Accent progress line + step count; **cached** Ok
"cached" chip; **done** duration in Value role; **error** 1 px Error border, Error glyph and the one-line
message under the title, full message + traceback in the inspector; **warning** (missing model, unsupported
file, stale manifest) Warn glyph with an action ("Locate…"); **bypassed** 50% opacity + "Bypassed" chip;
**muted** 50% opacity; **collapsed** title band only, connected sockets along the edges; **agent-edited**
Accent outline that fades out over `Motion::Highlight` (a Leaxer addition to the motion tokens, 2 s,
ease-out; static under reduced motion) plus an "Agent" chip until the user next interacts with it.

### 6.5 One gesture state machine

`canvas/gesture.rs` owns the only pointer state for the canvas:

~~~rust
pub enum Gesture {
    Idle,
    Pressed   { target: HitTarget, at: Point, mods: Modifiers },   // undecided until moved > 4 px
    Panning   { origin: Point, start_pan: Vec2 },
    Marquee   { start: Point, now: Point, mode: SelectMode },       // Replace | Add (Shift) | Toggle (Ctrl)
    MoveNodes { ids: Vec<NodeId>, start: Point, delta: Vec2, snap: bool },   // Alt bypasses grid snap
    ResizeNode{ id: NodeId, start_w: f32 },
    DragWire  { from: PortRef, detached: Option<InRef>, now: Point, snap: Option<(PortRef, Connectable)> },
    CutWires  { path: Vec<Point> },                                  // Ctrl + right drag
    AddReroute{ path: Vec<Point> },                                  // Shift + right drag
    Placing   { ty: NodeTypeId, ghost_at: Point, over_link: Option<InRef> },
    Widget,                                                          // a widget owns the pointer
}
pub enum HitTarget { Widget, Socket(PortRef), CardBody(NodeId), CardEdge(NodeId), Caret(NodeId),
                     Wire(InRef), Reroute(RerouteId), FrameTitle(FrameId), Minimap, Empty }
~~~

- **Hit priority**: Widget > Socket (with a 16 px screen-space slop) > Caret > CardEdge > CardBody > Reroute
  > Wire > FrameTitle > Empty. Widgets claim the pointer by stopping propagation in their own mouse-down
  handler; the canvas therefore only ever sees presses that are not on a widget, and its own hit test
  (spatial hash + card layout cache) resolves the rest. That makes "drag widget vs drag node vs pan vs
  marquee" one decision in one place.
- **Transitions**: `Pressed` becomes `MoveNodes` (card body), `DragWire` (socket; from a connected input it
  picks the existing wire up: `detached = Some`; Shift from an output moves all its wires), `Marquee` (empty
  canvas, left button) or `Panning` (middle button, Space+left, or left on empty canvas in the "ComfyUI
  navigation" preset where Ctrl+left is marquee). A press-release without movement is a click (select,
  toggle caret, focus).
- **Commit and cancel**: releasing commits exactly one transaction (`MoveNodes`, `Connect` /
  `Disconnect`, `AddReroute`, `ResizeNode`, cut = one `Disconnect` batch). **Esc** in any non-idle state
  restores the pre-gesture view and commits nothing. A document change from elsewhere (an agent) that
  removes the gesture's target cancels the gesture with a status message instead of committing stale data.
- **Wire snapping**: during `DragWire` every visible socket gets `can_connect(from, socket)` (the same
  function the edit op validates with). Compatible sockets brighten and grow to 12 px, incompatible ones dim
  to 40%; the wire snaps to the nearest compatible socket within 24 px screen distance, preferring
  `Exact` over `Coerces` over `Maps`; over an incompatible socket the wire turns Error red and a tooltip
  states the reason. Releasing on empty canvas opens the add-node palette filtered to nodes with a
  compatible port, and the chosen node is connected on placement.
- **Pan/zoom**: wheel zooms about the pointer (×1.1 per notch, continuous for trackpads and `PinchEvent`),
  range 0.1–2.0; Home/Ctrl+0 fit (never zooming in past 100% by itself), Ctrl+1 100%, F frame selection.
  No easing.

### 6.6 Canvas commands

| Binding | Action |
| --- | --- |
| Ctrl+Enter / Ctrl+Shift+Enter | Run / run at front of queue |
| Tab, double-click empty canvas | Add-node palette at the pointer |
| Ctrl+Z, Ctrl+Shift+Z / Ctrl+Y | Undo / redo (labels shown in Edit menu) |
| Ctrl+C / Ctrl+V / Ctrl+Shift+V | Copy / paste / paste keeping input links to unselected nodes |
| Ctrl+D | Duplicate and start placing |
| Delete / Backspace; Ctrl+Delete | Delete; dissolve (heal links through) |
| Ctrl+B / Ctrl+M | Bypass / mute |
| Ctrl+G / Ctrl+Shift+G | Frame selection / remove frame |
| Ctrl+Alt+G | Collapse selection into subgraph |
| Ctrl+A, Ctrl+Shift+A | Select all, select upstream of selection |
| Ctrl+Shift+L | Arrange selection (left-to-right by depth, NodeGrid aligned, one MoveNodes) |
| F2 / double-click title | Rename |
| Space (hold) + drag, middle drag | Pan |
| Esc | Cancel gesture / close palette |

**Add-node palette** (Pop motion, Popup elevation, 480 px wide): fuzzy search over display name, category,
keywords and port type names ("latent" finds everything with a latent port); results grouped by category
with the port signature in UiSmall Muted; recent nodes first; Enter starts **placement**: a 60% ghost card
follows the pointer, a click places it (one `AddNode`), over a compatible wire the wire emphasises and the
click inserts the node into it (`InsertOnLink`, best-matching ports). Esc cancels; nothing was created.
**Copy/paste** uses a `leaxer.clip/1` JSON payload (nodes, internal links, layout, frames) on the system
clipboard, pasted at the pointer with ids renamed on collision. **Context menus** on card, wire, reroute,
frame and canvas list only applicable commands (card: Run to here, Bypass, Collapse, Open subgraph, Expose
input to app, Copy as JSON, Reveal model, Help).

### 6.7 Widgets (shared by node cards, inspector and app mode)

`widgets::port_editor(port: &PortDef, value: &Value, cx) -> AnyElement` is the one factory; node cards use
the compact size, the inspector and app mode the roomy one. Kinds (R§4): slider (gpui-kit slider with the
number in Value role; drag = coalesced edit), number (value field: scrub by dragging the label, wheel
step, type to edit, Esc reverts), text, multiline prompt (gpui-kit code-editor input in Value role with
weight highlighting from the shared prompt parser; Ctrl+Up/Down adjusts the weight of the selection),
select (filtered by `by_arch`), toggle, seed (value + mode dropdown + dice button; shows the last used seed
after a run), color (gpui-kit colour picker), image (thumbnail + picker + drop target), mask painter (opens
the image in the viewer in paint mode: brush size/hardness, erase, invert, clear; strokes stored as vector
`MaskStrokes`), curve (small editor with draggable points, double-click to add/remove), file/model picker
(searchable popup listing registry entries filtered by kind and the port's architecture, with arch and
precision badges; missing hashes show a "Locate…" row).

### 6.8 Inspector

- **One node selected**: header (type, version, plugin, arch badge), Inputs (all rows, roomy widgets,
  linked inputs show the source with a jump link), Advanced (collapsed), Outputs (type, last value or
  thumbnail), **Run info** (state, duration, cached or not with the short cache key, peak VRAM, the memory
  mode chosen and why), **Errors** (message, hint, Apply-fix button, traceback in a collapsed Value-role
  block, "Open log"), Docs (manifest markdown).
- **Several selected**: shared inputs edited together (one transaction).
- **Nothing selected**: graph properties — name, description, **interface editor** (exposed inputs:
  label, widget override, group, order by drag; outputs), seed policy, run defaults, and "Publish as
  recipe" (makes the graph an MCP tool, 7.2). Any widget's context menu offers "Expose to app" which adds
  it here with one `SetInterface`.

### 6.9 Output viewer, gallery and compare

- **Viewer** (Canvas background with selectable surround: Canvas, checker, grey, black, white): fit / 100%
  / 200%, wheel zoom about the pointer, pan, pixel readout (RGB in Value role) on hover, all un-eased.
  A **Live** slot shows the running sampler's preview frames and switches to the final image on completion.
- **Gallery**: a virtual grid of thumbnails (256 px, generated once by the host into `thumbs/`), grouped by
  job, filter by graph / favourites / today, multi-select, star, delete to trash, reveal, copy image, "Use
  as input" (adds a LoadImage at the canvas centre), "Restore workflow", "Reuse seed".
- **Compare**: click = A, Ctrl+click = B. Modes: **Wipe** (draggable divider, Motion None), **Side by side**
  (zoom and pan locked), **Difference** (|A−B| ×4, computed on the CPU in Rust and cached), **Onion**
  (opacity slider), **Toggle** (hold `\`). Mismatched sizes are fitted to A with a Warn note.
- **Manifest diff** under the image: a two-column table of only what differs between A and B (seed,
  steps, sampler, prompt words added/removed highlighted, LoRA strengths, model hashes, upstream node
  values), so "why does B look better" has an answer.
- **Approve output** (only when the graph has side-effect nodes) runs them for that output (4.7).

### 6.10 Queue, models, log

- **Queue**: ListRow rows — status glyph, graph name, batch "3/8", progress line (ProgressTrack 6), elapsed /
  ETA (Value role); actions cancel, retry, move to top, clear finished; expanding a row shows the per-node
  timeline (bars by duration, cached nodes hatched, failed node in Error) — a profile for free.
- **Models**: left tree of kinds and folders; main gpui-kit table (virtualised) with name, arch badge
  ("SDXL", "SDXL v-pred ztsnr", "FLUX dev", "FLUX schnell", "Unsupported: …"), precision ("bf16", "fp8 e4m3",
  "GGUF Q4_K_S"), adapter ("LoCon"), size, hash state (fingerprint / hashing n% / sha256 short), folder;
  details pane with header metadata, LoRA trained tags (top tags from training metadata as clickable chips
  that append to the focused prompt), and actions: add loader to graph (or drag the row onto the canvas or
  onto a picker), copy hash, reveal, rescan. A "Missing in this graph" section lists unresolved references
  with Locate actions. Read-only folders show a lock glyph; Leaxer never writes into them.
- **Log**: virtual list of records (time, level glyph, source, message in Value role), level and source
  filters, search, pause auto-scroll on manual scroll, click a node-tagged line to select that node.

### 6.11 App mode

A form generated from `graph.interface`: title and description, inputs in declared groups and order using
the roomy widget factory (prompt boxes grow, seeds show dice, image inputs accept drops, model inputs show
only compatible files), a large Run button, the viewer (right at Wide, below at Compact) and a history strip
of this graph's outputs. Validation messages appear under the field they concern. Switching back to Graph
keeps state; both edit the same document through the same transactions. App mode is also the "recipe
form" for future shared recipes (R§3).

### 6.12 Error states (where and how each failure appears)

| Failure | Where | Primary action |
| --- | --- | --- |
| Incompatible link attempt | Wire turns Error red, tooltip reason; refusal in status line | — |
| Missing required input | Hollow socket ringed in Error, card Warn glyph; Run disabled with the reason | Jump to node |
| Unknown node type / plugin missing | Card drawn as "Missing: pkg@1.2/Name" with its ports from the file | Enable plugin |
| Model missing / hash mismatch / still hashing | Warn badge on the loader row | Locate… / Use this file |
| Unsupported model architecture | Picker shows it dimmed; loader Error with the detected family | Pick another file |
| Python environment not set up | Run button becomes "Set up Python runtime" with size estimate | Set up (approval) |
| Node exception | Card Error state + inspector traceback | Open log / Retry |
| Out of memory | Card Error with hint ("tiled VAE", "Model offload") | Apply fix (edit ops) + retry |
| Worker crash / hang | Status chip Crashed/Not responding; failed node shows last stderr | Restart worker / Kill |
| Cancelled | Card returns to idle; queue row "Cancelled" | — |
| Disk full / output write failed | Toast + queue row error | Open settings |

### 6.13 Live editing by agents (how the core makes it feel safe)

Agent transactions arrive through the control socket, are applied on the UI thread through the same
`Document::apply`, and their change sets drive the same incremental redraw. The user sees: cards appear
in place (agents may give positions; otherwise `AddNode` places them to the right of their inputs on the
grid without touching existing cards), the agent-edit highlight, the "Agent: …" undo label, and an
**Agent** indicator in the status bar while a client is attached (click to see its recent transactions and
to detach it). Approval requests (downloads, installs, side-effect runs) open a dialog naming the client and
the exact action, with Deny as the default button.

---

## 7. MCP and CLI

### 7.1 The Host facade

`leaxer-host` defines one trait used by the UI, the CLI and the MCP server, so all three drive the same
core and engine:

~~~rust
#[async_trait] pub trait Host: Send + Sync {
    async fn graphs(&self) -> Vec<GraphSummary>;
    async fn get_graph(&self, g: GraphSel, d: Detail) -> Result<GraphView>;
    async fn edit(&self, g: GraphSel, tx: Transaction) -> Result<Applied>;
    async fn validate(&self, g: GraphSel) -> Vec<Diagnostic>;
    async fn search_nodes(&self, q: NodeQuery) -> Vec<NodeSummary>;
    async fn describe_node(&self, ty: &NodeTypeId) -> Result<NodeDef>;
    async fn list_models(&self, q: ModelQuery) -> Vec<ModelRecord>;
    async fn run(&self, g: GraphSel, req: RunRequest) -> Result<JobId>;
    async fn job(&self, id: JobId, wait: Duration) -> Result<JobView>;
    async fn cancel(&self, id: JobId) -> Result<()>;
    async fn outputs(&self, id: JobId, thumbs: ThumbSpec) -> Result<Vec<OutputView>>;
    async fn recipes(&self) -> Vec<Recipe>;
    async fn approve(&self, a: RiskyAction) -> Approval;      // Granted | Denied | NoApprover
    fn events(&self) -> broadcast::Receiver<HostEvent>;
}
~~~

`LocalHost` owns core + engine in-process (GUI and headless). `RemoteHost` forwards each call over the
control socket to the running app's `ControlServer`, which marshals it onto the UI thread so agent edits
and user edits are serialised in one place.

### 7.2 `leaxer mcp`

- stdio transport (`rmcp::transport::stdio()`), `ServerHandler` implemented by hand (`list_tools` /
  `call_tool` → `CallToolResponse` in rmcp 3.13) because the tool list is dynamic (recipes); results carry
  both a short text summary and `structured_content` JSON.
- On start it connects to the per-user control socket and authenticates with the token file. If no app is
  running it starts a headless `LocalHost` (same config, registry and engine); an `engine.lock` file tells a
  GUI started afterwards that a headless engine is using the GPU, and the GUI shows that in the status bar.
- In headless mode the target graph is a file path; every applied transaction is saved to that file, so an
  agent's work persists and opens in the app with its full layout.

| Tool | Input (JSON) | Result |
| --- | --- | --- |
| search_nodes | `{query, input_type?, output_type?, limit?}` | node summaries: type id, display, category, port signatures |
| describe_node | `{type}` | full `NodeDef`: ports, types, defaults, ranges, choices (per arch), docs |
| get_graph | `{graph?: "active" or id or path, detail?: "compact" or "full" or "layout"}` | graph JSON, `rev`, diagnostics summary; compact omits layout and defaults to stay small |
| edit_graph | `{graph?, ops: EditOp[], label?, expect_rev?}`; new nodes may use temp ids `"$sampler"` referenced by later ops | `{rev, created: {"$sampler": "sampler_3"}, warnings, diagnostics}` |
| validate_graph | `{graph?}` | diagnostics with node/port refs, messages and suggested fixes |
| run | `{graph?, inputs?: {name: value}, set?: [{node, port, value}], batch_count?, wait?}` | `{job}`, or outputs when `wait` |
| job_status | `{job, wait_ms?}` | state, node, step/total, ETA; MCP progress notifications are sent to the request's progress token while it waits |
| get_outputs | `{job, thumbnail_px?: ≤ 512}` | inline image content (JPEG thumbnails) + paths, sizes, seeds, manifest summary; large media by path only |
| list_models | `{kind?, arch?, query?}` | registry records: name, short hash, kind, arch, attributes, path |
| `recipe_<slug>` | JSON Schema from the graph interface (ints with ranges, enums, strings, image paths, model choices limited to compatible files) | outputs as for get_outputs |

- **Recipes**: any open or saved graph with a non-empty interface and `meta.published = true` (set from the
  inspector) becomes a tool; descriptions come from the graph description and input labels. Changes
  trigger `notify_tool_list_changed`.
- **Approvals**: downloads, installs (environment setup) and runs that would execute side-effect nodes are
  `RiskyAction`s. Attached: the app shows the approval dialog and the call blocks until the user decides.
  Headless: refused with "This needs approval in the Leaxer app; open the app and retry", never silently
  granted. Agents never run live API calls; there are none in the prototype library.
- Every edit is labelled with the MCP client's name in the undo history and highlighted in the editor.

### 7.3 `leaxer run` and the other subcommands

~~~text
leaxer                                   start the GUI
leaxer run <graph.json|output.png> [--set node.port=value]... [--input name=value]...
           [--batch N] [--out DIR] [--json] [--no-cache] [--allow-side-effects]
leaxer mcp [--headless] [--graph PATH]
leaxer models scan|list [--kind K] [--arch A] [--json]
leaxer env setup|status
leaxer schema export|check
~~~

`leaxer run` uses `LocalHost`: compile, run, print progress (human lines on stderr, JSON lines with
`--json`), write outputs with manifests, print their paths. A PNG with an embedded graph is runnable
directly. Exit codes: 0 done, 1 run failed, 2 validation failed, 3 environment/setup error, 130 cancelled
(Ctrl+C sends `Cancel`, then kills the worker after the grace period). The CLI user is the human at the
keyboard, so `--allow-side-effects` is the CLI's explicit approval.

---

## 8. Windows considerations

- **No CUDA IPC**: GPU chains are scheduled into one worker (4.3); cross-worker data goes GPU → CPU → shared
  memory (`CreateFileMapping` named section / `memmap2` on a file in the cache dir on other platforms) → GPU.
  Handles never cross processes.
- **Paths**: environments live at `%LOCALAPPDATA%\Leaxer\e\<8hex>\` and uv's cache at
  `%LOCALAPPDATA%\Leaxer\uvc` to keep deep site-packages paths under MAX_PATH; Python is the uv-managed
  install. Paths cross the protocol as UTF-8; non-Unicode paths are refused with a clear message. Long
  user-chosen model paths are opened with verbatim (`\\?\`) prefixes in Rust; displayed paths are simplified.
- **File locking**: workers are stopped before `uv sync` or plugin updates; the model browser shows "in use
  by worker" for memory-mapped files and offers Unload before rename/delete; outputs are written to a temp
  name and renamed. Rust opens model files for hashing with full share flags (std's default) so ComfyUI or
  other tools can read them concurrently.
- **Antivirus**: environment creation and first imports are slow under real-time scanning; the setup step
  says so and links to instructions for excluding the Leaxer data folder (never changed automatically).
  Hashing reads sequentially in 8 MiB blocks to stay scanner-friendly.
- **Process lifetime**: workers are spawned with `CREATE_NO_WINDOW` and assigned to a Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, so they die with the app even on a crash; stdin-EOF exit (5.2) is
  the cross-platform backup. Linux uses a process group plus `PR_SET_PDEATHSIG`; macOS relies on stdin EOF.
- **Local socket**: `\\.\pipe\leaxer-<hash of user SID>` created with `FILE_FLAG_FIRST_PIPE_INSTANCE` and a
  DACL for the current user only, plus the token file in the user's config dir; Unix uses a socket in a
  0700 runtime directory. No TCP ports anywhere.
- **Credentials**: a `Credentials` trait over the `keyring` crate (Credential Manager, Secret Service,
  Keychain); graph files may name a credential, never contain one. The prototype library needs none.
- **GPU specifics**: pinned host memory is capped (large pinned allocations fail under WDDM), the model
  manager falls back to pageable memory; `torch.compile` is not relied on (no Triton by default);
  `expandable_segments` allocator config is set only where supported. bitsandbytes NF4 is enabled only if
  its import succeeds in the environment.
- **DPI and fonts**: layouts are in logical px and checked at 1.0 and 1.5; fonts are bundled so Windows
  font substitution never changes metrics.
- **WSL2 worker** (declared, R§3): the protocol over `wsl.exe -d <distro> -- python -m leaxer_sdk.worker`
  stdio, paths translated by the host; nothing else changes.

---

## 9. Build plan

Five lanes plus one integration package. A lane works through its packages in the listed order, one
fresh agent per package; agents hand off through commits and this plan. Lanes run in parallel once the
contract packages they depend on are committed. Sizes are modest code estimates (S ≤ 400 lines,
M 400–1200, L 1200–2500, always split into files under 700 lines). Sonnet builds fully specified packages;
Opus is named only where the package needs real design judgement or numerical correctness. The whole
prototype gets one validation (X1) and one landing.

**Lane 1 — Core (Rust)**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| C1 | Workspace scaffold, `leaxer-types`: ids, `Arch`/`ArchExpr`, `PortType`, `Value`, `NodeDef`, `WidgetHint`, plugin manifest + schema export | — | M | Sonnet |
| C2 | Graph document model and JSON format (3.3), load/save, declarative migrations, recovery writer | C1 | M | Sonnet |
| C3 | Edit operations, transactions, inverses, undo/redo, coalescing, selection, change sets, temp ids, expect_rev | C2 | L | Sonnet |
| C4 | Typing (unification, arch-of, coercions, auto-map, `can_connect`) and compiler (inline, prune, lazy, fold, seeds, Merkle keys, plan IR) | C3 | L | Opus |
| C5 | Rust primitives and control nodes (all of 5.10 Rust table) incl. wildcard/template/math engines | C4 | M | Sonnet |
| C6 | Output manifest model, PNG iTXt write/read in Rust (restore + gallery), graph-hash | C2 | S | Sonnet |

**Lane 2 — Engine and host (Rust)**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| E1 | `leaxer-protocol`: worker + control messages, framing codec, `worker.schema.json` export/check | C1 | M | Sonnet |
| E2 | `leaxer-registry`: folder config (ComfyUI-style layouts read-only), safetensors + GGUF header readers, detection rules (5.5, 5.8, 5.9), fingerprint + background sha256, SQLite index | C1 | L | Sonnet |
| E3 | uv environment manager: Python install, aggregate projects, lock/sync, env keys, progress parsing, Windows short paths | E1 | M | Sonnet |
| E4 | Worker supervisor: spawn, frames, stderr logs, heartbeat, idle shutdown, cancel grace + kill, crash handling, Job Object / pdeathsig | E1, E3 | M | Sonnet |
| E5 | Scheduler + job queue + value store + memory/disk cache + control-flow runtime + events + OOM retry | C4, E4 | L | Opus |
| E6 | Output store (SQLite index, thumbnails), `leaxer-host` trait + `LocalHost` | E5, C6 | M | Sonnet |

**Lane 3 — Python SDK and core node pack**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| P1 | `leaxer_sdk`: generated `_proto.py`, codec, decorators, manifest builder + source hash, `Ctx`, handle table, worker main loop with fd protection, cancel, heartbeat | E1 | M | Sonnet |
| P2 | Model manager: tiers, LRU, pinning, `use()`, VRAM reports, memory modes, OOM capture | P1 | M | Sonnet |
| P3 | SDXL single-file loading (UNet, CLIP-L/G, VAE incl. decoder-only, UNet-only), local configs, clip skip, conditioning (prompt parser, BREAK, chunks, size cond, combine/concat) | P2 | L | Sonnet |
| P4 | Sampling library: denoisers (eps, v, v+ztsnr, flow), schedulers ×6 + flow shift, samplers ×8 (flow variants), CFG, CFG rescale, CPU noise, advanced slicing, inpaint masking, previews | P1 | L | Opus |
| P5 | Adapter engine: format detection, key mapping (SDXL kohya/LyCORIS, FLUX kohya/XLabs/diffusers), ΔW for LoRA/LoCon(+Tucker)/LoHa/LoKr/DoRA, patch/unpatch, low-rank side path for quantised weights | P3 | L | Opus |
| P6 | FLUX: configs + tokenizer assets, transformer bf16/fp8/GGUF/NF4, CLIP-L, T5 fp16/fp8/GGUF, AE, FluxTextEncode, guidance, memory modes, prompt cache | P2, P4 | L | Opus |
| P7 | Latent and image nodes (5.10 Latent + Image tables) incl. spandrel upscale, LUT, composite, color, mask painter host | P3 | M | Sonnet |
| P8 | Masks and detailing (ultralytics, SAM, segs ops, grow/feather, crop/stitch), Face Detailer subgraph, TiledUpscale with seam fix | P4, P7 | L | Sonnet |
| P9 | Templates and starter graphs (5.10 list), manifest regeneration | P6, P8, C5 | S | Sonnet |

**Lane 4 — UI**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| U1 | Token module (6.1), theme mapping, fonts, icons, kit wrappers, token grep script | — | M | Sonnet |
| U2 | App shell: window, top bar, status bar, dock presets + persistence, start screen, file open/save/drop, approvals dialog | U1, E6 | M | Sonnet |
| U3 | Canvas rendering: viewport, ZoomScope (first: prove gpui-kit widgets scale under it), spatial hash, culling, LOD painters, wires, frames, reroutes, minimap | U2, C3 | L | Opus |
| U4 | Canvas interaction: gesture machine, hit testing, selection/marquee, node drag/resize, wire drag + snapping + detach, cut/reroute gestures, palette + placement + insert-on-link, copy/paste, context menus, keymap | U3 | L | Opus |
| U5 | Node cards + widget factory (all widget kinds), per-node states, live previews, linked-input labels | U4, E5 | L | Sonnet |
| U6 | Inspector incl. run info, errors with apply-fix, interface editor, publish recipe | U5 | M | Sonnet |
| U7 | Viewer, gallery, compare modes, difference, manifest diff, restore/reuse seed, mask paint mode | U2, E6 | L | Sonnet |
| U8 | Queue panel (with node timeline), model browser, log console | U2, E2, E5 | M | Sonnet |
| U9 | App mode form | U5, U7 | M | Sonnet |
| U10 | Polish at 2000 and 900 logical widths × 1.0 and 1.5 scale; agent presence; error-state catalog (6.12) pass | U6–U9, M2 | M | Sonnet |

**Lane 5 — Agent surface and CLI**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| M1 | Control protocol server in the app (`ControlServer` on local socket / named pipe, token, UI-thread marshalling) + `RemoteHost` | E1, E6 | M | Sonnet |
| M2 | `leaxer mcp`: rmcp server, all tools, recipe tools + list-changed, progress notifications, thumbnails, approvals, headless fallback + engine lock | M1 | M | Sonnet |
| M3 | `leaxer` binary subcommands: run, models, env, schema; exit codes; PNG-as-graph | E6 | S | Sonnet |

**Integration**

| WP | Scope | Depends on | Size | Model |
| --- | --- | --- | --- | --- |
| X1 | One end-to-end validation on real models, then one landing: SDXL eps; SDXL v-pred ztsnr with CFG rescale; decoder-only VAE; LoCon + kohya LoRA stack; hires fix; face detailer; tiled upscale; LUT + color; wildcard batch with retry gate; FLUX dev fp8 and GGUF Q8_0/Q4_K_S with T5 fp8 and GGUF; FLUX schnell 4 steps; FLUX → SDXL detail pass with swap order observed; cached re-run (only changed nodes run); cancel mid-sampling; worker kill recovery; PNG drop restore; `leaxer run`; MCP live edit + run + outputs + recipe tool; a generated 1200-node graph panned and zoomed smoothly; screenshots at the four size/scale combinations reviewed against 6.1–6.12 | all | M | Sonnet |

Totals: 35 packages, 7 on Opus (C4, E5, P4, P5, P6, U3, U4). Roughly 30–40k lines of Rust and 10–14k
lines of Python, all built together and landed once.

---

## 10. Verification notes

Checked against real source while writing this proposal:

- **gpui-kit 0.13.0** (crate source): it re-exports GPUI as `gpui_kit::*` with `gpui-pre` as the default
  backend (`gpui-fast` optional); `gpui_kit::open_window` returns a `Task` (asynchronous open);
  `gpui_kit::component` provides dock, inputs, slider, select, table, virtual list, markdown, colour picker;
  gpui-base's `DockArea` is built from a data-only `DockLayout` (`h_split/v_split/tabs/child/panel`) and
  persists with `dump`/`load` plus a version; gpui-component's `Root` sets the window rem from
  `Theme.font_size` every frame; widgets size mostly in rems (`h_6`, `h_8` …) with some px.
- **GPUI (gpui-pre 0.3.16)**: `canvas(prepaint, paint)`; `PathBuilder::stroke(width)`,
  `cubic_bezier_to(to, ctrl_a, ctrl_b)`, dash arrays; `Window::paint_path`, `paint_quad`, `paint_image(…
  Arc<RenderImage>…)` (RenderImage holds BGRA frames), `drop_image`; `with_rem_size` asserts the paint or
  prepaint phase and `draw_roots` runs layout inside the Prepaint phase; `set_rem_size`, `pixel_snap`,
  `scale_factor`; `PinchEvent` and `on_pinch`; `ExternalPaths` drops; `open_with_system`, `reveal_path`;
  `text_system().add_fonts`; clipboard entries can hold images.
- **rmcp 3.13.0**: `server`/`macros`/`schemars` features; `transport::stdio()`; `ServerHandler::list_tools` and
  `call_tool` (returning `CallToolResponse`) for dynamic tools; `notify_progress`, `notify_tool_list_changed`;
  image content and `structured_content`.
- **diffusers (main)**: `from_single_file` accepts a state dict or path, `config=` as a local directory,
  `quantization_config`; GGUF quantizer with Q8_0 and Q4_K among supported types, `GGUFLinear` /
  `GGUFParameter`; `enable_layerwise_casting` / `apply_layerwise_casting` and `apply_group_offloading` (block
  or leaf level, streams); `FluxTransformer2DModel` config fields; `AutoencoderKL` `shift_factor` and quant-conv
  flags; flow-match dynamic shifting parameters (base 0.5 / max 1.15 / 256 / 4096, exponential shift); FLUX
  checkpoint conversion and dev/schnell detection via `guidance_in`; LoRA conversion helpers for SDXL kohya
  (including LyCORIS conv names) and FLUX kohya/XLabs.
- **transformers**: GGUF loading recognises the `t5encoder` architecture.
- **k-diffusion** (MIT) has euler, euler_ancestral, dpmpp_2m, dpmpp_2m_sde, dpmpp_sde, dpmpp_3m_sde and the
  karras/exponential σ helpers; UniPC reference code is MIT; spandrel (MIT) loads via
  `ModelLoader().load_from_file`.
- **Model files in the wild** (headers only): v-prediction checkpoints carry `v_pred` and `ztsnr` marker
  keys; "decoder-only" VAEs exist both with and without encoder keys; LyCORIS LoCon files use
  `lora_down/lora_up/alpha` with kohya names; some community "checkpoints" are non-SDXL DiT models with
  `model.diffusion_model.blocks.*` keys (hence `Unsupported` classification).

Not verified (to be confirmed while building, in the package named):

- That every gpui-kit widget used on cards scales cleanly under `ZoomScope` (U3's first task). Fallback if
  one does not: render that widget's value as text below zoom 1.0 and mount the live widget only on the
  hovered/focused card.
- Wire tessellation cost for 1000+ visible wires on every pan frame (U3); fallback: polyline LOD earlier.
- fp8 storage + LoRA side path speed vs. dense bf16 (P5/P6); "scaled fp8" key naming in current files.
- NF4 via bitsandbytes through `from_single_file` on Windows (P6).
- T5 GGUF via diffusers' GGUF linear inside a transformers model (P6); fallback is transformers' own GGUF
  load (dequantised, more RAM).
- spandrel's handling of `.pth` with weights-only loading for every architecture (P7).
- CPU Brownian-tree noise for SDE samplers matching cross-GPU (P4).
- Exact image parity with ComfyUI for prompt weighting and CFG rescale (X1 compares visually).

---

## 11. Risks (stated plainly)

- **Canvas zoom by rem** is the riskiest UI decision; it is proven first in U3 with a fallback.
- **Private diffusers helpers** (LoRA key mapping) can change; the lock pins diffusers and P5 keeps a
  fallback table.
- **Licensing**: ComfyUI is GPL-3.0 — nothing may be copied from it; ultralytics is AGPL-3.0 and is pulled
  into the core pack's environment by the detector nodes, which matters for how Leaxer is licensed and
  distributed (open question below).
- **FLUX on 8 GB cards** works only with Q4 + sequential offload and will be slow; the UI says so instead of
  failing.
- **First-run download size** (Python + CUDA PyTorch ≈ several GB) is unavoidable; it is explicit and
  approved, with progress.
