//! The mesh viewer entity: loads on a media worker, renders on a media worker whenever the camera,
//! the picture's size or the display look changes (one render at a time; the latest wins), and shows
//! the result as a texture released with `drop_image` when replaced, hidden or dropped. In the dock its
//! toolbar (and its keys, while it has the keyboard) picks the display mode and the toggles.

use std::{cell::Cell, rc::Rc, sync::Arc};

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    load::{self, Mesh},
    look::{self, BackFaces, Background, Lights, Look, Mode},
    raster::{self, Camera, Frame},
};
use crate::canvas::viewport::Lod;

/// The picture's bounds at the last paint and the window's scale then.
type Stage = (Bounds<Pixels>, f32);
use crate::icons::{Icon, icon_rem};
use crate::media::{
    RowExtra,
    kind::MediaSource,
    pool,
    widgets::{button, label, same_extra},
};
use crate::opener;
use crate::popup::{self, Item};
use crate::theme::{self, StyledExt};

/// Longest side of a rendered picture, in device pixels.
const MAX_SIDE: f32 = 2048.0;
/// A full-size picture that takes longer than this (ms) is drawn at half its size while the pointer drags:
/// 30 pictures per second, with room for showing them.
const SMOOTH_MS: f32 = 25.0;
/// So is a picture with more pixels than this, however quickly it draws: handing it to the screen takes the time then.
const DRAG_PIXELS: u32 = 1_500_000;
/// The smallest picture height, in design px.
const MIN_PICTURE: f32 = 48.0;
/// A node-body picture is this much as tall as it is wide.
const NODE_ASPECT: f32 = 0.75;

/// The key context of a dock viewer that has the keyboard.
pub const KEYS: &str = "MeshView";

actions!(
    graft_mesh,
    [
        ShowTextured,
        ShowSolid,
        ShowWireframe,
        ShowSolidWire,
        ShowColours,
        ShowNormals,
        ShowParts,
        ShowUvChecker,
        NextMode,
        ToggleFlat,
        CycleBackFaces,
        ToggleGrid,
        ToggleAxes,
        ToggleBounds,
        CycleLights,
        CycleBackground,
        ResetDisplay,
        ResetView
    ]
);

/// The keys of each mode, in `Mode::ALL`'s order.
const MODE_KEYS: [&str; 8] = ["1", "2", "3", "4", "5", "6", "7", "8"];

/// Bind the dock viewer's keys (with the panels' own keys). They act while the viewer has the
/// keyboard (a click on the model gives it), before the Outputs panel's keys of the same name.
pub fn install_keys(cx: &mut App) {
    let at = Some(KEYS);
    cx.bind_keys([
        KeyBinding::new(MODE_KEYS[0], ShowTextured, at),
        KeyBinding::new(MODE_KEYS[1], ShowSolid, at),
        KeyBinding::new(MODE_KEYS[2], ShowWireframe, at),
        KeyBinding::new(MODE_KEYS[3], ShowSolidWire, at),
        KeyBinding::new(MODE_KEYS[4], ShowColours, at),
        KeyBinding::new(MODE_KEYS[5], ShowNormals, at),
        KeyBinding::new(MODE_KEYS[6], ShowParts, at),
        KeyBinding::new(MODE_KEYS[7], ShowUvChecker, at),
        KeyBinding::new("z", NextMode, at),
        KeyBinding::new("s", ToggleFlat, at),
        KeyBinding::new("c", CycleBackFaces, at),
        KeyBinding::new("g", ToggleGrid, at),
        KeyBinding::new("x", ToggleAxes, at),
        KeyBinding::new("b", ToggleBounds, at),
        KeyBinding::new("l", CycleLights, at),
        KeyBinding::new("k", CycleBackground, at),
        KeyBinding::new("shift-r", ResetDisplay, at),
        KeyBinding::new("f", ResetView, at),
    ]);
}

/// What node-body stills draw with, whatever the dock shows: textured, as before display modes.
const STILL: Look = Look {
    mode: Some(Mode::Textured),
    flat: false,
    back_faces: BackFaces::Show,
    grid: false,
    axes: false,
    bounds: false,
    lights: Lights::Studio,
    background: Background::Dark,
};

/// What a picture was drawn from: camera, device size, look and whether it was the lighter drag drawing.
type Key = (Camera, (u32, u32), Look, bool);

/// Where the viewer sits: its width and tallest picture in design px, whether it is the dock size
/// (interactive, with a control row), and the whole height when its node was sized by hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshLayout {
    pub width: f32,
    pub max_height: f32,
    pub dock: bool,
    pub fill: Option<f32>,
}

impl MeshLayout {
    /// The node-body size: a card's width less its padding, up to the node preview height.
    pub fn node_body() -> Self {
        Self {
            width: tk::size(tk::Size::NodeCardWidth) - tk::space(tk::Space::S) * 2.0,
            max_height: tk::size(tk::Size::NodePreviewMax),
            dock: false,
            fill: None,
        }
    }

    /// The dock size: the dock's default width less its padding; the host sets the height.
    pub fn dock() -> Self {
        Self {
            width: crate::media::dock_width() - tk::space(tk::Space::M) * 2.0,
            max_height: tk::size(tk::Size::NodePreviewMax) * 2.0,
            dock: true,
            fill: None,
        }
    }
}

/// The size to draw at while the pointer drags, when the full `size` takes `full_ms`.
fn drag_size(size: (u32, u32), full_ms: f32) -> (u32, u32) {
    if full_ms > SMOOTH_MS || size.0 * size.1 > DRAG_PIXELS {
        (size.0.div_ceil(2), size.1.div_ceil(2))
    } else {
        size
    }
}

enum State {
    Empty,
    Loading,
    Failed(String),
    Ready(Arc<Mesh>),
}

enum Event {
    Loaded {
        generation: u64,
        result: Result<Mesh, String>,
    },
    Frame {
        generation: u64,
        key: Key,
        frame: Frame,
    },
}

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    Orbit,
    Pan,
}

pub struct MeshViewer {
    layout: MeshLayout,
    lod: Lod,
    visible: bool,
    source: Option<MediaSource>,
    state: State,
    /// Bumped by every new source; events of an older one are dropped.
    generation: u64,
    camera: Camera,
    picture: Option<Arc<RenderImage>>,
    /// What the picture shown was drawn from.
    shown: Option<Key>,
    /// The parts mode's triangle at each pixel of the picture shown, with its size.
    ids: Option<(Arc<Vec<u32>>, u32, u32)>,
    /// The picture's sentence (a dense wireframe shows only some edges).
    note: Option<String>,
    /// The part under the pointer and where the pointer is in the picture.
    hover: Option<(String, Point<Pixels>)>,
    focus: FocusHandle,
    rendering: bool,
    /// How long the last full-size picture took to draw (ms).
    full_ms: f32,
    /// An element for the end of the control row.
    extra: Option<RowExtra>,
    /// The picture's bounds at the last paint (logical px) and the window's scale then.
    stage: Rc<Cell<Option<Stage>>>,
    drag: Option<(Drag, Point<Pixels>)>,
    retired: Vec<Arc<RenderImage>>,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
}

impl MeshViewer {
    pub fn new(layout: MeshLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<Event>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this.update(cx, |v, cx| v.on_event(event, cx)).is_err() {
                    break;
                }
            }
        });
        Self {
            layout,
            lod: Lod::Full,
            visible: true,
            source: None,
            state: State::Empty,
            generation: 0,
            camera: Camera::default(),
            picture: None,
            shown: None,
            ids: None,
            note: None,
            hover: None,
            focus: cx.focus_handle(),
            rendering: false,
            full_ms: 0.0,
            extra: None,
            stage: Rc::default(),
            drag: None,
            retired: Vec::new(),
            events,
            _listen: listen,
            _release: cx.on_release(|v, cx| {
                v.retire();
                for image in v.retired.drain(..) {
                    cx.drop_image(image, None);
                }
            }),
        }
    }

    /// Show this file (`None` clears the viewer). The camera goes back to the default view.
    pub fn set_source(&mut self, source: Option<MediaSource>, cx: &mut Context<Self>) {
        if source == self.source {
            return;
        }
        self.generation += 1;
        self.retire();
        self.camera = Camera::default();
        self.full_ms = 0.0;
        self.drag = None;
        self.state = State::Empty;
        self.source = source.clone();
        if let Some(source) = source {
            self.state = State::Loading;
            let (tx, generation) = (self.events.clone(), self.generation);
            let job = pool::run(move || {
                let result = load::load(&source.path, &source.mime);
                let _ = tx.send_blocking(Event::Loaded { generation, result });
            });
            if let Err(e) = job {
                self.state = State::Failed(e.to_string());
            }
        }
        cx.notify();
    }

    /// An element for the end of the control row (`None` removes it).
    pub fn set_row_extra(&mut self, extra: Option<RowExtra>, cx: &mut Context<Self>) {
        if !same_extra(&self.extra, &extra) {
            self.extra = extra;
            cx.notify();
        }
    }

    pub fn set_layout(&mut self, layout: MeshLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// Lay out at `width`, and at the whole `fill` height when the node was sized by hand.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        self.set_layout(
            MeshLayout {
                width,
                fill,
                ..self.layout
            },
            cx,
        );
    }

    pub fn set_lod(&mut self, lod: Lod, cx: &mut Context<Self>) {
        if self.lod != lod {
            self.lod = lod;
            if lod == Lod::Silhouette {
                self.retire();
            }
            cx.notify();
        }
    }

    /// Hidden or culled viewers give their picture back; showing renders it again.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            if !visible {
                self.retire();
            }
            cx.notify();
        }
    }

    /// Textures held now (for readings).
    #[cfg(feature = "dev")]
    pub fn held_textures(&self) -> usize {
        usize::from(self.picture.is_some())
    }

    fn retire(&mut self) {
        if let Some(image) = self.picture.take() {
            self.retired.push(image);
        }
        self.shown = None;
        self.ids = None;
        self.note = None;
        self.hover = None;
    }

    /// Height of the two rows under the picture, the toolbar and the stats line (dock only).
    pub fn overhead(&self) -> f32 {
        if self.layout.dock {
            (tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs)) * 2.0
        } else {
            0.0
        }
    }

    /// The look pictures are drawn with: the dock's chosen one, the textured still in a node body.
    fn look(&self) -> Look {
        if self.layout.dock { look::current() } else { STILL }
    }

    /// The mode the model is drawn in now.
    fn mode(&self) -> Option<Mode> {
        match &self.state {
            State::Ready(mesh) => Some(self.look().mode_for(mesh)),
            _ => None,
        }
    }

    /// Change the dock's look (every dock viewer's, saved for the next model and the next start).
    fn change_look(&mut self, f: impl FnOnce(&mut Look), cx: &mut Context<Self>) {
        look::change(f);
        cx.notify();
    }

    /// Draw in `mode`, unless the model cannot be (no texture coordinates for the UV checker).
    pub(crate) fn show_mode(&mut self, mode: Mode, cx: &mut Context<Self>) {
        if let State::Ready(mesh) = &self.state
            && mode.unavailable(mesh).is_some()
        {
            return;
        }
        self.change_look(|l| l.mode = Some(mode), cx);
    }

    /// The next mode the model can be drawn in.
    fn next_mode(&mut self, cx: &mut Context<Self>) {
        let State::Ready(mesh) = &self.state else {
            return;
        };
        let mut mode = self.look().mode_for(mesh);
        for _ in 0..Mode::ALL.len() {
            mode = Look::next(&Mode::ALL, mode);
            if mode.unavailable(mesh).is_none() {
                break;
            }
        }
        self.show_mode(mode, cx);
    }

    /// The display's defaults back: the model's own mode, smooth, back faces shown, no grid, axes or
    /// box, studio lights, dark.
    pub(crate) fn reset_display(&mut self, cx: &mut Context<Self>) {
        self.change_look(|l| *l = Look::default(), cx);
    }

    fn picture_height(&self, width: f32) -> f32 {
        let picture = match self.layout.fill {
            Some(fill) => fill - self.overhead(),
            None if self.layout.dock => self.layout.max_height - self.overhead(),
            None => (width * NODE_ASPECT).min(self.layout.max_height),
        };
        picture.max(MIN_PICTURE)
    }

    /// Height in design px at `width`, from the layout only.
    pub fn preferred_height(&self, width: f32) -> f32 {
        self.picture_height(width) + self.overhead()
    }

    fn on_event(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Loaded { generation, result } if generation == self.generation => {
                self.state = match result {
                    Ok(mesh) => State::Ready(Arc::new(mesh)),
                    Err(e) => {
                        tracing::warn!(target: "graft_ui::media", "mesh viewer: {e}");
                        State::Failed(e)
                    }
                };
            }
            Event::Frame {
                generation,
                key,
                mut frame,
            } => {
                self.rendering = false;
                if generation == self.generation && self.visible && self.lod != Lod::Silhouette {
                    let size = (frame.width, frame.height);
                    if Some(size) == self.target_size() && !key.3 {
                        self.full_ms = frame.millis;
                    }
                    self.note = frame.note.take();
                    self.ids = (!frame.ids.is_empty())
                        .then(|| (Arc::new(std::mem::take(&mut frame.ids)), frame.width, frame.height));
                    tracing::debug!(target: "graft_ui::media", "mesh picture {} x {} in {:.1} ms", size.0, size.1, frame.millis);
                    if let Some(image) =
                        image::RgbaImage::from_raw(frame.width, frame.height, frame.bgra)
                    {
                        if let Some(old) = self
                            .picture
                            .replace(Arc::new(RenderImage::new(vec![image::Frame::new(image)])))
                        {
                            self.retired.push(old);
                        }
                        self.shown = Some(key);
                    }
                }
            }
            Event::Loaded { .. } => {}
        }
        cx.notify();
    }

    /// The device size the picture is drawn at, from the last paint.
    fn target_size(&self) -> Option<(u32, u32)> {
        let (bounds, scale) = self.stage.get()?;
        let (w, h) = (
            f32::from(bounds.size.width) * scale,
            f32::from(bounds.size.height) * scale,
        );
        if w < 1.0 || h < 1.0 {
            return None;
        }
        let k = (MAX_SIDE / w.max(h)).min(1.0);
        Some(((w * k).round() as u32, (h * k).round() as u32))
    }

    /// Start a render when the picture is out of date and none is running.
    fn request_frame(&mut self) {
        let State::Ready(mesh) = &self.state else {
            return;
        };
        if self.rendering || !self.visible || self.lod == Lod::Silhouette {
            return;
        }
        let Some(mut size) = self.target_size() else {
            return;
        };
        // The full size follows when the pointer lets go.
        let dragging = self.drag.is_some();
        if dragging {
            size = drag_size(size, self.full_ms);
        }
        let (dock, look) = (self.layout.dock, self.look());
        let key = (self.camera, size, look, dock && dragging);
        if self.shown == Some(key) {
            return;
        }
        let bg = tk::color(tk::ColorRole::SurfaceSunken);
        let (mesh, camera, tx, generation) = (
            mesh.clone(),
            self.camera,
            self.events.clone(),
            self.generation,
        );
        let job = pool::run(move || {
            let bg = [bg.r, bg.g, bg.b];
            // A node body's still is the textured picture as it always was.
            let frame = if dock {
                raster::draw(&mesh, &camera, size.0, size.1, &look, bg, key.3)
            } else {
                raster::render(&mesh, &camera, size.0, size.1, bg)
            };
            let _ = tx.send_blocking(Event::Frame {
                generation,
                key,
                frame,
            });
        });
        self.rendering = job.is_ok();
    }

    fn view_height(&self) -> f32 {
        self.stage
            .get()
            .map_or(1.0, |(b, _)| f32::from(b.size.height))
    }

    fn pointer_down(&mut self, drag: Drag, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let drag = if e.modifiers.shift { Drag::Pan } else { drag };
        self.drag = Some((drag, e.position));
        self.hover = None;
        cx.notify();
    }

    /// The part under the pointer (parts mode): its name is shown beside the pointer.
    fn hover_at(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let hover = self.part_at(at);
        if hover.as_ref().map(|h| (&h.0, h.1)) != self.hover.as_ref().map(|h| (&h.0, h.1)) {
            self.hover = hover;
            cx.notify();
        }
    }

    fn part_at(&self, at: Point<Pixels>) -> Option<(String, Point<Pixels>)> {
        if self.drag.is_some() || self.mode() != Some(Mode::Parts) {
            return None;
        }
        let (State::Ready(mesh), Some((ids, w, h)), Some((bounds, _))) = (&self.state, &self.ids, self.stage.get()) else {
            return None;
        };
        let local = at - bounds.origin;
        let (fx, fy) = (
            f32::from(local.x) / f32::from(bounds.size.width).max(1.0),
            f32::from(local.y) / f32::from(bounds.size.height).max(1.0),
        );
        if !(0.0..1.0).contains(&fx) || !(0.0..1.0).contains(&fy) {
            return None;
        }
        let (x, y) = ((fx * *w as f32) as usize, (fy * *h as f32) as usize);
        let triangle = *ids.get(y * *w as usize + x)?;
        let part = *mesh.tri_part.get(triangle as usize)?;
        Some((mesh.parts.get(part as usize)?.clone(), local))
    }

    fn pointer_up(&mut self, cx: &mut Context<Self>) {
        self.drag = None;
        cx.notify();
    }

    fn pointer_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some((drag, last)) = self.drag else {
            return;
        };
        if e.pressed_button.is_none() {
            return self.pointer_up(cx);
        }
        let (dx, dy) = (
            f32::from(e.position.x - last.x),
            f32::from(e.position.y - last.y),
        );
        let height = self.view_height();
        match drag {
            Drag::Orbit => self.camera.orbit(dx, dy, height),
            Drag::Pan => self.camera.pan_by(dx, dy, height),
        }
        self.drag = Some((drag, e.position));
        cx.notify();
    }

    fn wheel(&mut self, e: &ScrollEvent, window: &Window, cx: &mut Context<Self>) {
        let steps = match e.delta {
            ScrollDelta::Lines(d) => d.y,
            ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
        };
        if steps != 0.0 {
            self.camera.zoom_by(steps);
            cx.notify();
        }
    }

    /// Whether it was turned, moved or zoomed.
    pub fn moved(&self) -> bool {
        self.camera != Camera::default()
    }

    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.camera = Camera::default();
        cx.notify();
    }

    fn status(&self) -> Option<(String, tk::ColorRole)> {
        match &self.state {
            State::Empty => Some(("Nothing to show".into(), tk::ColorRole::Muted)),
            State::Loading => Some(("Loading".into(), tk::ColorRole::Muted)),
            State::Failed(e) => Some((format!("Cannot show this mesh: {e}"), tk::ColorRole::Error)),
            State::Ready(_) if self.picture.is_none() => {
                Some(("Rendering".into(), tk::ColorRole::Muted))
            }
            State::Ready(_) => self.note.clone().map(|n| (n, tk::ColorRole::Muted)),
        }
    }

    /// The mode menu: every mode with its key; one the model cannot be drawn in is greyed with the reason.
    pub(crate) fn mode_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let State::Ready(mesh) = &self.state else {
            return Vec::new();
        };
        let now = self.look().mode_for(mesh);
        let me = cx.entity();
        Mode::ALL
            .iter()
            .zip(MODE_KEYS)
            .map(|(&mode, keys)| {
                let me = me.clone();
                let why = mode.unavailable(mesh);
                let text = match why {
                    Some(why) => format!("{} ({why})", mode.label()),
                    None => mode.label().to_owned(),
                };
                Item::new(text, move |_, cx| me.update(cx, |v, cx| v.show_mode(mode, cx)))
                    .checked(mode == now)
                    .enabled(why.is_none())
                    .keys(keys)
            })
            .collect()
    }

    /// The display menu: shading, back faces, grid, axes, box, lights, background and Reset. Its rows
    /// stay open, so a few can be changed in one go.
    pub(crate) fn display_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let me = cx.entity();
        let flip = |label: String, keys: &str, on: fn(&Look) -> bool, change: fn(&mut Look)| {
            let me = me.clone();
            Item::toggle(label, move || on(&look::current()), move |_, cx| {
                me.update(cx, |v, cx| v.change_look(change, cx))
            })
            .keys(keys)
        };
        let mut rows = vec![
            flip("Flat shading".into(), "S", |l| l.flat, |l| l.flat = !l.flat),
            Item::separator(),
        ];
        for back in BackFaces::ALL {
            let me = me.clone();
            rows.push(
                Item::toggle(
                    format!("Back faces: {}", back.label()),
                    move || look::current().back_faces == back,
                    move |_, cx| me.update(cx, |v, cx| v.change_look(|l| l.back_faces = back, cx)),
                )
                .keys("C"),
            );
        }
        rows.extend([
            Item::separator(),
            flip("Ground grid".into(), "G", |l| l.grid, |l| l.grid = !l.grid),
            flip("Axes".into(), "X", |l| l.axes, |l| l.axes = !l.axes),
            flip("Bounding box".into(), "B", |l| l.bounds, |l| l.bounds = !l.bounds),
            Item::separator(),
        ]);
        for lights in Lights::ALL {
            let me = me.clone();
            rows.push(
                Item::toggle(
                    format!("Lights: {}", lights.label()),
                    move || look::current().lights == lights,
                    move |_, cx| me.update(cx, |v, cx| v.change_look(|l| l.lights = lights, cx)),
                )
                .keys("L"),
            );
        }
        for background in Background::ALL {
            let me = me.clone();
            rows.push(
                Item::toggle(
                    format!("Background: {}", background.label()),
                    move || look::current().background == background,
                    move |_, cx| me.update(cx, |v, cx| v.change_look(|l| l.background = background, cx)),
                )
                .keys("K"),
            );
        }
        let me = me.clone();
        rows.extend([
            Item::separator(),
            Item::new("Reset display", move |_, cx| me.update(cx, |v, cx| v.reset_display(cx))).keys("Shift+R"),
        ]);
        rows
    }

    fn picture(&self, width: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let (stage, view) = (self.stage.clone(), cx.entity().downgrade());
        let (dragging, dragged) = (self.drag.is_some(), view.clone());
        let mut picture = div()
            .id("mesh-picture")
            .debug_selector(|| "mesh-picture".into())
            .relative()
            .w(theme::rem_of(width))
            .h(theme::rem_of(self.picture_height(width)))
            .flex_none()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .child(
                canvas(
                    move |bounds, window, _| {
                        let now = (bounds, window.scale_factor());
                        if stage.get() != Some(now) {
                            stage.set(Some(now));
                            // The first paint (or a resize) tells the size to render at.
                            window.on_next_frame(move |_, cx| {
                                let _ = view.update(cx, |_, cx| cx.notify());
                            });
                        }
                    },
                    move |_, (), window, _| {
                        if !dragging {
                            return;
                        }
                        // While dragging, follow the pointer anywhere in the window.
                        let on_move = dragged.clone();
                        window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                            if phase == DispatchPhase::Bubble {
                                let _ = on_move.update(cx, |v, cx| v.pointer_move(e, cx));
                            }
                        });
                        window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                            if phase == DispatchPhase::Bubble {
                                let _ = dragged.update(cx, |v, cx| v.pointer_up(cx));
                            }
                        });
                    },
                )
                .absolute()
                .size_full(),
            );
        if let Some(image) = &self.picture {
            picture = picture.child(
                img(image.clone())
                    .absolute()
                    .size_full()
                    .object_fit(ObjectFit::Fill),
            );
        }
        let tag = |text: String| {
            div()
                .px(theme::rem_space(tk::Space::Xs))
                .rounded(theme::rem_radius(tk::Radius::Small))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .type_role_rem(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .whitespace_nowrap()
                .child(text)
        };
        if let (true, State::Ready(mesh)) = (self.layout.dock && self.look().bounds, &self.state) {
            picture = picture.child(
                div()
                    .debug_selector(|| "mesh-box-size".into())
                    .absolute()
                    .bottom(theme::rem_space(tk::Space::Xs))
                    .right(theme::rem_space(tk::Space::Xs))
                    .child(tag(format!("Box {}", mesh.size_label()))),
            );
        }
        if let Some((name, at)) = &self.hover {
            let gap = theme::px_space(tk::Space::M);
            picture = picture.child(
                div()
                    .debug_selector(|| "mesh-part-name".into())
                    .absolute()
                    .left(at.x + gap)
                    .top(at.y + gap)
                    .child(tag(name.clone())),
            );
        }
        if let Some((text, role)) = self.status() {
            picture = picture.child(
                div()
                    .absolute()
                    .top(theme::rem_space(tk::Space::Xs))
                    .left(theme::rem_space(tk::Space::Xs))
                    .right(theme::rem_space(tk::Space::Xs))
                    .child(
                        div()
                            .px(theme::rem_space(tk::Space::Xs))
                            .rounded(theme::rem_radius(tk::Radius::Small))
                            .bg(theme::color(tk::ColorRole::SurfaceRaised))
                            .type_role_rem(tk::TypeRole::UiSmallStrong)
                            .text_color(theme::color(role))
                            .child(text),
                    ),
            );
        }
        // A double click opens the file in its own app; the button and F put the view back.
        let picture = opener::opens(picture, self.source.as_ref().map(|s| s.path.clone()));
        if !self.layout.dock {
            return picture;
        }
        let cursor = if self.drag.is_some() {
            CursorStyle::ClosedHand
        } else {
            CursorStyle::OpenHand
        };
        picture
            .cursor(cursor)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    this.pointer_down(Drag::Orbit, e, cx)
                }),
            )
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                if this.drag.is_none() {
                    this.hover_at(e.position, cx)
                }
            }))
            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                if !hovered && this.hover.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Pan, e, cx)),
            )
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Pan, e, cx)),
            )
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.wheel(e, window, cx)))
    }

    /// The two rows under the dock picture: reset, the mode and display menus, the pointer's uses where
    /// there is room and the panel's own button; then the stats line.
    fn controls(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let stats = match &self.state {
            State::Ready(mesh) => mesh.stats(),
            _ => String::new(),
        };
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth) * 3.0;
        let hint = roomy.then(|| {
            label(
                "drag: orbit \u{b7} right-drag or Shift+drag: pan \u{b7} scroll: zoom",
                tk::ColorRole::Faint,
            )
            .flex_none()
        });
        let extra = self.extra.clone().map(|f| f(window, cx));
        let menu = |id: &'static str, text: String, tip: &'static str| {
            button(id, false)
                .debug_selector(move || id.to_string())
                .child(label(format!("{text} \u{25be}"), tk::ColorRole::Foreground))
                .tooltip(move |window, cx| popup::tooltip(tip, window, cx))
        };
        let mode = self.mode().map_or("Mode", Mode::label).to_owned();
        let row = || {
            div()
                .flex_none()
                .w_full()
                .h(theme::rem_of(tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs)))
                .px(theme::rem_space(tk::Space::Xs))
                .flex()
                .items_center()
                .gap(theme::rem_space(tk::Space::Xs))
        };
        let tools = row()
            .child(
                button("mesh-reset", false)
                    .child(icon_rem(Icon::Fit, tk::Size::IconSmall, tk::ColorRole::Foreground))
                    .aria_label("Reset view")
                    .tooltip(|window, cx| popup::tooltip("Reset view (F)", window, cx))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.reset(cx))),
            )
            .child(menu("mesh-mode", mode, "Display mode (1-8, Z: next)").on_click(cx.listener(
                |this, e: &ClickEvent, window, cx| {
                    let rows = this.mode_menu(cx);
                    if !rows.is_empty() {
                        popup::open(rows, e.position(), window, cx);
                    }
                },
            )))
            .child(menu("mesh-display", "Display".into(), "Shading, back faces, grid, axes, box, lights, background").on_click(
                cx.listener(|this, e: &ClickEvent, window, cx| {
                    let rows = this.display_menu(cx);
                    popup::open(rows, e.position(), window, cx);
                }),
            ))
            .child(div().flex_1())
            .children(hint)
            .children(extra);
        div()
            .debug_selector(|| "mesh-controls".into())
            .flex_none()
            .w_full()
            .h(theme::rem_of(self.overhead()))
            .flex()
            .flex_col()
            .child(tools)
            .child(
                row()
                    .debug_selector(|| "mesh-stats".into())
                    .child({
                        let tip = SharedString::from(stats.clone());
                        div()
                            .id("mesh-facts")
                            .flex_1()
                            .min_w_0()
                            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                            .child(label(stats, tk::ColorRole::Muted).truncate())
                    }),
            )
    }
}

/// What a mode's key does: show the model in that mode.
fn mode_key<A: 'static>(mode: Mode, cx: &mut Context<MeshViewer>) -> impl Fn(&A, &mut Window, &mut App) + 'static {
    cx.listener(move |this, _: &A, _, cx| this.show_mode(mode, cx))
}

impl Render for MeshViewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for image in self.retired.drain(..) {
            let _ = window.drop_image(image);
        }
        self.request_frame();
        let width = self.layout.width;
        let root = div()
            .flex_none()
            .w(theme::rem_of(width))
            .h(theme::rem_of(self.preferred_height(width)))
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::SurfaceSunken));
        if self.lod == Lod::Silhouette {
            return root;
        }
        let root = root.child(self.picture(width, cx));
        if !self.layout.dock {
            return root;
        }
        root.track_focus(&self.focus)
            .key_context(KEYS)
            .on_action(mode_key::<ShowTextured>(Mode::Textured, cx))
            .on_action(mode_key::<ShowSolid>(Mode::Solid, cx))
            .on_action(mode_key::<ShowWireframe>(Mode::Wireframe, cx))
            .on_action(mode_key::<ShowSolidWire>(Mode::SolidWire, cx))
            .on_action(mode_key::<ShowColours>(Mode::Colours, cx))
            .on_action(mode_key::<ShowNormals>(Mode::Normals, cx))
            .on_action(mode_key::<ShowParts>(Mode::Parts, cx))
            .on_action(mode_key::<ShowUvChecker>(Mode::UvChecker, cx))
            .on_action(cx.listener(|this, _: &NextMode, _, cx| this.next_mode(cx)))
            .on_action(cx.listener(|this, _: &ToggleFlat, _, cx| this.change_look(|l| l.flat = !l.flat, cx)))
            .on_action(cx.listener(|this, _: &CycleBackFaces, _, cx| {
                this.change_look(|l| l.back_faces = Look::next(&BackFaces::ALL, l.back_faces), cx)
            }))
            .on_action(cx.listener(|this, _: &ToggleGrid, _, cx| this.change_look(|l| l.grid = !l.grid, cx)))
            .on_action(cx.listener(|this, _: &ToggleAxes, _, cx| this.change_look(|l| l.axes = !l.axes, cx)))
            .on_action(cx.listener(|this, _: &ToggleBounds, _, cx| this.change_look(|l| l.bounds = !l.bounds, cx)))
            .on_action(cx.listener(|this, _: &CycleLights, _, cx| {
                this.change_look(|l| l.lights = Look::next(&Lights::ALL, l.lights), cx)
            }))
            .on_action(cx.listener(|this, _: &CycleBackground, _, cx| {
                this.change_look(|l| l.background = Look::next(&Background::ALL, l.background), cx)
            }))
            .on_action(cx.listener(|this, _: &ResetDisplay, _, cx| this.reset_display(cx)))
            .on_action(cx.listener(|this, _: &ResetView, _, cx| this.reset(cx)))
            .child(self.controls(window, cx))
    }
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{Event, MeshLayout, MeshViewer, STILL, drag_size};
    use crate::media::MediaSource;
    use crate::media::mesh::load::{self, tests::two_parts};
    use crate::media::mesh::look::{self, BackFaces, Background, Lights, Look, Mode};
    use crate::media::mesh::raster::{Camera, draw};
    use gpui_kit::{AppContext, Bounds, TestAppContext, VisualTestContext, point, px, size};
    use std::sync::Arc;

    /// A mesh that draws slowly turns with fewer pixels, and so does a very large picture; others keep them all.
    #[test]
    fn a_heavy_mesh_drags_at_half_the_size() {
        assert_eq!(drag_size((1281, 900), 8.0), (1281, 900));
        assert_eq!(drag_size((1281, 900), 40.0), (641, 450));
        assert_eq!(drag_size((2048, 1172), 8.0), (1024, 586));
    }

    /// The dock viewer's toolbar has the mode and display menus and the stats line; its keys pick the
    /// mode and the toggles; the choice holds for the next model (a mode it cannot draw is greyed with
    /// the reason) and Reset gives the defaults back. A node body's still stays textured.
    #[gpui_kit::test]
    fn the_toolbar_and_keys_pick_the_display_and_it_is_kept(cx: &mut TestAppContext) {
        let dir = std::env::temp_dir().join(format!("graft-mesh-view-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::media::mesh::load::tests::squares(&dir);
        crate::media::mesh::load::tests::quad_cube(&dir);
        look::set(Look::default());
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            super::install_keys(cx);
        });
        let window = cx.open_window(size(px(600.0), px(900.0)), |_, cx| MeshViewer::new(MeshLayout::dock(), cx));
        let view = window.root(cx).unwrap();
        let cx = &mut VisualTestContext::from_window(window.into(), cx);
        let open = |name: &str, cx: &mut VisualTestContext| {
            let path = dir.join(name);
            view.update(cx, |v, cx| {
                v.set_source(Some(MediaSource::from_path(path.clone())), cx);
                let generation = v.generation;
                v.on_event(Event::Loaded { generation, result: load::load(&path, "") }, cx);
            });
            cx.run_until_parked();
        };
        open("square.obj", cx);
        for selector in ["mesh-picture", "mesh-controls", "mesh-mode", "mesh-display", "mesh-stats"] {
            assert!(cx.debug_bounds(selector).is_some(), "{selector}");
        }
        view.update(cx, |v, cx| {
            assert_eq!(v.mode(), Some(Mode::Textured), "a textured model starts textured");
            let modes = v.mode_menu(cx);
            assert_eq!(modes.iter().map(|i| i.label()).collect::<Vec<_>>(), Mode::ALL.map(Mode::label));
            assert!(modes.iter().all(|i| i.is_enabled()) && modes[0].is_checked());
            let rows: Vec<String> = v.display_menu(cx).iter().map(|i| i.label().to_owned()).filter(|l| !l.is_empty()).collect();
            for row in ["Flat shading", "Back faces: Cull", "Ground grid", "Axes", "Bounding box", "Lights: Flat", "Background: Checker", "Reset display"] {
                assert!(rows.iter().any(|r| r == row), "{row}: {rows:?}");
            }
        });
        view.update_in(cx, |v, window, cx| window.focus(&v.focus, cx));
        cx.simulate_keystrokes("2");
        assert_eq!(look::current().mode, Some(Mode::Solid));
        cx.simulate_keystrokes("g x b c l k s");
        let changed = Look {
            mode: Some(Mode::Solid),
            flat: true,
            back_faces: BackFaces::Cull,
            grid: true,
            axes: true,
            bounds: true,
            lights: Lights::Flat,
            background: Background::Light,
        };
        assert_eq!(look::current(), changed);
        assert!(cx.debug_bounds("mesh-box-size").is_some(), "the box's size is shown with the box");
        cx.simulate_keystrokes("z");
        assert_eq!(look::current().mode, Some(Mode::Wireframe));
        // The next model keeps the choice; one without uvs greys the UV checker and its key does nothing.
        open("cube.obj", cx);
        view.update(cx, |v, cx| {
            assert_eq!(v.mode(), Some(Mode::Wireframe));
            let checker = v.mode_menu(cx).pop().unwrap();
            assert_eq!(checker.label(), "UV checker (this model has no texture coordinates)");
            assert!(!checker.is_enabled());
        });
        cx.simulate_keystrokes("8");
        assert_eq!(look::current().mode, Some(Mode::Wireframe));
        cx.simulate_keystrokes("7");
        // The part under the pointer, from the picture's triangle at that pixel.
        let parts = Arc::new(two_parts(&dir));
        view.update(cx, |v, _| {
            let frame = draw(&parts, &Camera { yaw: 0.0, pitch: 0.0, ..Camera::default() }, 100, 100, &look::current(), [0.0; 3], false);
            v.state = super::State::Ready(parts.clone());
            v.ids = Some((Arc::new(frame.ids), 100, 100));
            v.stage.set(Some((Bounds::new(point(px(10.0), px(20.0)), size(px(100.0), px(100.0))), 1.0)));
            assert_eq!(v.part_at(point(px(40.0), px(70.0))).map(|p| p.0), Some("left".to_owned()));
            assert_eq!(v.part_at(point(px(80.0), px(70.0))).map(|p| p.0), Some("right".to_owned()));
            assert_eq!(v.part_at(point(px(12.0), px(22.0))), None);
        });
        cx.simulate_keystrokes("shift-r");
        assert_eq!(look::current(), Look::default());
        // A node body's still is textured whatever the dock shows.
        look::set(changed);
        let still = cx.new(|cx| MeshViewer::new(MeshLayout::node_body(), cx));
        still.read_with(cx, |v, _| assert_eq!(v.look(), STILL));
        look::set(Look::default());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
