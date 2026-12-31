//! The splat viewer entity: loads on a media worker, renders on a media worker whenever the camera, the up axis or the picture's
//! size changes (one render at a time; the latest camera wins), and shows the result as a texture released with `drop_image` when
//! replaced, hidden or dropped. While the pointer drags it draws a smaller picture, and from a file of more than a million
//! Gaussians every n-th of them (the row says so); on release the whole picture follows. The dock's row saves the splat as PLY or
//! SPZ.

use std::{cell::Cell, path::PathBuf, rc::Rc, sync::Arc};

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    load::{self, Splats},
    raster::{self, Camera, Frame},
};
use crate::canvas::viewport::Lod;
use crate::media::{
    RowExtra,
    kind::MediaSource,
    mesh::MeshLayout,
    pool,
    widgets::{button, label, same_extra},
};
use crate::opener;
use crate::popup;
use crate::theme::{self, StyledExt};

/// The picture's bounds at the last paint and the window's scale then.
type Stage = (Bounds<Pixels>, f32);

/// Longest side of a rendered picture, in device pixels.
const MAX_SIDE: f32 = 2048.0;
/// A full-size picture that takes longer than this (ms) is drawn at half its size while the pointer drags.
const SMOOTH_MS: f32 = 25.0;
/// One that takes longer than this is drawn at a quarter of its size.
const SLOW_MS: f32 = 120.0;
/// So is a picture with more pixels than this, however quickly it draws.
const DRAG_PIXELS: u32 = 1_500_000;
/// Up to this many Gaussians are all drawn while the pointer drags; a larger splat draws every n-th of them then.
pub const DRAG_SPLATS: usize = 1_000_000;
/// The smallest picture height, in design px.
const MIN_PICTURE: f32 = 48.0;
/// A node-body picture is this much as tall as it is wide.
const NODE_ASPECT: f32 = 0.75;
/// The up axes the row's button goes through.
const UPS: [([f32; 3], &str); 4] = [([0.0, 1.0, 0.0], "+Y"), ([0.0, -1.0, 0.0], "\u{2212}Y"), ([0.0, 0.0, 1.0], "+Z"), ([0.0, 0.0, -1.0], "\u{2212}Z")];

/// The size to draw at while the pointer drags, when the full `size` takes `full_ms`.
fn drag_size(size: (u32, u32), full_ms: f32) -> (u32, u32) {
    if full_ms > SLOW_MS {
        (size.0.div_ceil(4), size.1.div_ceil(4))
    } else if full_ms > SMOOTH_MS || size.0 * size.1 > DRAG_PIXELS {
        (size.0.div_ceil(2), size.1.div_ceil(2))
    } else {
        size
    }
}

/// Every how many Gaussians one is drawn while the pointer drags.
pub fn drag_stride(count: usize) -> usize {
    count.div_ceil(DRAG_SPLATS).max(1)
}

/// The name of an up vector: one of the four axes, or "file" for another.
fn up_name(up: [f32; 3]) -> &'static str {
    UPS.iter().find(|(v, _)| *v == up).map_or("file", |(_, n)| n)
}

/// "1,234,567"
fn group(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn megabytes(bytes: u64) -> String {
    match bytes {
        100_000_000.. => format!("{:.0} MB", bytes as f64 / 1e6),
        1_000_000.. => format!("{:.1} MB", bytes as f64 / 1e6),
        _ => format!("{:.0} KB", (bytes as f64 / 1e3).max(1.0)),
    }
}

/// "1.2 M", "350 k", "4,096".
fn count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1} M", n as f64 / 1e6)
    } else if n >= 100_000 {
        format!("{:.0} k", n as f64 / 1e3)
    } else {
        group(n)
    }
}

/// The row's facts: count, file size, SH degree, and how many are drawn while moving or now (the first two stay in sight in a
/// narrow dock).
pub fn facts(s: &Splats, drawn_stride: usize) -> String {
    let mut out = format!("{} splats \u{b7} {} \u{b7} SH {}", count(s.len()), megabytes(s.bytes), s.sh_degree());
    let moving = drag_stride(s.len());
    if drawn_stride > 1 {
        out.push_str(&format!(" \u{b7} drawn 1 in {drawn_stride}"));
    } else if moving > 1 {
        out.push_str(&format!(" \u{b7} 1 in {moving} while moving"));
    }
    out
}

enum State {
    Empty,
    Loading,
    Failed(String),
    Ready(Arc<Splats>),
}

enum Event {
    Loaded { generation: u64, result: Result<Splats, String> },
    Frame { generation: u64, key: Key, frame: Frame },
    Saved { generation: u64, result: Result<PathBuf, String> },
}

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    Orbit,
    Pan,
}

/// What a picture was drawn for: camera, up axis, device size and stride.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    camera: Camera,
    up: [f32; 3],
    size: (u32, u32),
    stride: usize,
}

pub struct SplatViewer {
    layout: MeshLayout,
    lod: Lod,
    visible: bool,
    source: Option<MediaSource>,
    state: State,
    /// Bumped by every new source; events of an older one are dropped.
    generation: u64,
    camera: Camera,
    up: [f32; 3],
    picture: Option<Arc<RenderImage>>,
    shown: Option<Key>,
    /// The stride the picture shown was drawn with (more than asked when a picture would hold too much).
    drawn_stride: usize,
    rendering: bool,
    /// How long the last full-size picture took to draw (ms).
    full_ms: f32,
    /// What the last save did, for the row.
    note: Option<(String, tk::ColorRole)>,
    extra: Option<RowExtra>,
    stage: Rc<Cell<Option<Stage>>>,
    drag: Option<(Drag, Point<Pixels>)>,
    retired: Vec<Arc<RenderImage>>,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
}

impl SplatViewer {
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
            up: [0.0, 1.0, 0.0],
            picture: None,
            shown: None,
            drawn_stride: 1,
            rendering: false,
            full_ms: 0.0,
            note: None,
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
        self.note = None;
        self.state = State::Empty;
        self.source = source.clone();
        if let Some(source) = source {
            self.state = State::Loading;
            let (tx, generation) = (self.events.clone(), self.generation);
            let job = pool::run(move || {
                let result = load::load(&source.path);
                let _ = tx.send_blocking(Event::Loaded { generation, result });
            });
            if let Err(e) = job {
                self.state = State::Failed(e.to_string());
            }
        }
        cx.notify();
    }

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
        self.set_layout(MeshLayout { width, fill, ..self.layout }, cx);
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

    #[cfg(feature = "dev")]
    pub fn held_textures(&self) -> usize {
        usize::from(self.picture.is_some())
    }

    fn retire(&mut self) {
        if let Some(image) = self.picture.take() {
            self.retired.push(image);
        }
        self.shown = None;
    }

    /// Height of the control row under the picture (dock only).
    pub fn overhead(&self) -> f32 {
        if self.layout.dock { tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0 } else { 0.0 }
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
                    Ok(splats) => {
                        self.up = splats.up;
                        State::Ready(Arc::new(splats))
                    }
                    Err(e) => {
                        tracing::warn!(target: "graft_ui::media", "splat viewer: {e}");
                        State::Failed(e)
                    }
                };
            }
            Event::Frame { generation, key, frame } => {
                self.rendering = false;
                if generation == self.generation && self.visible && self.lod != Lod::Silhouette {
                    let size = (frame.width, frame.height);
                    if Some(size) == self.target_size() && key.stride == 1 {
                        self.full_ms = frame.millis;
                    }
                    tracing::debug!(target: "graft_ui::media", "splat picture {} x {} in {:.1} ms (1 in {})", size.0, size.1, frame.millis, frame.stride);
                    if let Some(image) = image::RgbaImage::from_raw(frame.width, frame.height, frame.bgra) {
                        if let Some(old) = self.picture.replace(Arc::new(RenderImage::new(vec![image::Frame::new(image)]))) {
                            self.retired.push(old);
                        }
                        self.shown = Some(key);
                        self.drawn_stride = frame.stride;
                    }
                }
            }
            Event::Saved { generation, result } if generation == self.generation => {
                self.note = Some(match result {
                    Ok(path) => {
                        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        (format!("Saved as {name}"), tk::ColorRole::Muted)
                    }
                    Err(e) => (format!("Could not save: {e}"), tk::ColorRole::Error),
                });
            }
            Event::Loaded { .. } | Event::Saved { .. } => {}
        }
        cx.notify();
    }

    /// The device size the picture is drawn at, from the last paint.
    fn target_size(&self) -> Option<(u32, u32)> {
        let (bounds, scale) = self.stage.get()?;
        let (w, h) = (f32::from(bounds.size.width) * scale, f32::from(bounds.size.height) * scale);
        if w < 1.0 || h < 1.0 {
            return None;
        }
        let k = (MAX_SIDE / w.max(h)).min(1.0);
        Some(((w * k).round() as u32, (h * k).round() as u32))
    }

    /// Start a render when the picture is out of date and none is running.
    fn request_frame(&mut self) {
        let State::Ready(splats) = &self.state else {
            return;
        };
        if self.rendering || !self.visible || self.lod == Lod::Silhouette {
            return;
        }
        let Some(mut size) = self.target_size() else {
            return;
        };
        let mut stride = 1;
        // The full picture follows when the pointer lets go.
        if self.drag.is_some() {
            size = drag_size(size, self.full_ms);
            stride = drag_stride(splats.len());
        }
        let key = Key { camera: self.camera, up: self.up, size, stride };
        if self.shown == Some(key) {
            return;
        }
        let bg = tk::color(tk::ColorRole::SurfaceSunken);
        let (splats, tx, generation) = (splats.clone(), self.events.clone(), self.generation);
        let job = pool::run(move || {
            let cam = raster::orbit(&splats, &key.camera, key.up, key.size.0, key.size.1);
            let frame = raster::render(&splats, &cam, [bg.r, bg.g, bg.b], key.stride);
            let _ = tx.send_blocking(Event::Frame { generation, key, frame });
        });
        self.rendering = job.is_ok();
    }

    fn view_height(&self) -> f32 {
        self.stage.get().map_or(1.0, |(b, _)| f32::from(b.size.height))
    }

    fn pointer_down(&mut self, drag: Drag, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let drag = if e.modifiers.shift { Drag::Pan } else { drag };
        self.drag = Some((drag, e.position));
        cx.notify();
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
        let (dx, dy) = (f32::from(e.position.x - last.x), f32::from(e.position.y - last.y));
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

    /// Whether it was turned, moved, zoomed or set on another up axis.
    pub fn moved(&self) -> bool {
        self.camera != Camera::default() || matches!(&self.state, State::Ready(s) if s.up != self.up)
    }

    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.camera = Camera::default();
        if let State::Ready(s) = &self.state {
            self.up = s.up;
        }
        cx.notify();
    }

    /// The next of the four up axes.
    fn next_up(&mut self, cx: &mut Context<Self>) {
        let at = UPS.iter().position(|(v, _)| *v == self.up);
        self.up = UPS[at.map_or(0, |i| (i + 1) % UPS.len())].0;
        cx.notify();
    }

    /// Ask where to save the splat as PLY (`spz` false) or SPZ, and write it there off the UI thread.
    fn save_as(&mut self, spz: bool, cx: &mut Context<Self>) {
        let (State::Ready(splats), Some(source)) = (&self.state, &self.source) else {
            return;
        };
        let dir = source.path.parent().map(PathBuf::from).unwrap_or_default();
        let stem = source.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "splat".into());
        let name = format!("{stem}.{}", if spz { "spz" } else { "ply" });
        let chosen = crate::file_dialog::save_file(crate::file_dialog::Purpose::SaveSplat { spz }, &dir, &name, cx);
        let (splats, tx, generation) = (splats.clone(), self.events.clone(), self.generation);
        cx.spawn(async move |_, _| {
            let Some(path) = chosen.await else { return };
            let _ = pool::run(move || {
                let result = if spz { load::write_spz(&splats, &path) } else { load::write_ply(&splats, &path).map_err(|e| e.to_string()) };
                let _ = tx.send_blocking(Event::Saved { generation, result: result.map(|()| path) });
            });
        })
        .detach();
    }

    fn status(&self) -> Option<(String, tk::ColorRole)> {
        match &self.state {
            State::Empty => Some(("Nothing to show".into(), tk::ColorRole::Muted)),
            State::Loading => Some(("Loading".into(), tk::ColorRole::Muted)),
            State::Failed(e) => Some((format!("Cannot show this splat: {e}"), tk::ColorRole::Error)),
            State::Ready(_) if self.picture.is_none() => Some(("Rendering".into(), tk::ColorRole::Muted)),
            State::Ready(_) => None,
        }
    }

    fn picture(&self, width: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let (stage, view) = (self.stage.clone(), cx.entity().downgrade());
        let (dragging, dragged) = (self.drag.is_some(), view.clone());
        let mut picture = div()
            .id("splat-picture")
            .debug_selector(|| "splat-picture".into())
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
                            window.on_next_frame(move |_, cx| {
                                let _ = view.update(cx, |_, cx| cx.notify());
                            });
                        }
                    },
                    move |_, (), window, _| {
                        if !dragging {
                            return;
                        }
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
            picture = picture.child(img(image.clone()).absolute().size_full().object_fit(ObjectFit::Fill));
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
        let cursor = if self.drag.is_some() { CursorStyle::ClosedHand } else { CursorStyle::OpenHand };
        picture
            .cursor(cursor)
            .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Orbit, e, cx)))
            .on_mouse_down(MouseButton::Right, cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Pan, e, cx)))
            .on_mouse_down(MouseButton::Middle, cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Pan, e, cx)))
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.wheel(e, window, cx)))
    }

    /// The row under the dock picture: reset, the up axis, what the splat holds (or what a save did), the pointer's uses where
    /// there is room, the two saves, and the panel's own button.
    fn controls(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let (facts, ready) = match &self.state {
            State::Ready(s) => (facts(s, self.drawn_stride), true),
            _ => (String::new(), false),
        };
        let (facts, role) = self.note.clone().unwrap_or((facts, tk::ColorRole::Muted));
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth) * 3.5;
        let hint = roomy.then(|| label("drag: orbit \u{b7} right-drag or Shift+drag: pan \u{b7} scroll: zoom", tk::ColorRole::Faint).flex_none());
        let extra = self.extra.clone().map(|f| f(window, cx));
        let up = format!("Up {}", up_name(self.up));
        let text_button = |id: &'static str, text: String, tip: &'static str| {
            button(id, false)
                .child(label(text, tk::ColorRole::Foreground))
                .aria_label(tip)
                .tooltip(move |window, cx| popup::tooltip(tip, window, cx))
        };
        let saves = ready.then(|| {
            [
                text_button("splat-save-ply", "PLY".into(), "Save as PLY\u{2026}").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.save_as(false, cx))),
                text_button("splat-save-spz", "SPZ".into(), "Save as SPZ\u{2026}").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.save_as(true, cx))),
            ]
        });
        div()
            .debug_selector(|| "splat-controls".into())
            .flex_none()
            .w_full()
            .h(theme::rem_of(self.overhead()))
            .px(theme::rem_space(tk::Space::Xs))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xs))
            .child(
                button("splat-reset", false)
                    .child(crate::icons::icon_rem(crate::icons::Icon::Fit, tk::Size::IconSmall, tk::ColorRole::Foreground))
                    .aria_label("Reset view")
                    .tooltip(|window, cx| popup::tooltip("Reset view (F)", window, cx))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.reset(cx))),
            )
            .children(ready.then(|| text_button("splat-up", up, "Up axis: the next one").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.next_up(cx)))))
            .child({
                let tip = SharedString::from(facts.clone());
                div()
                    .id("splat-facts")
                    .flex_1()
                    .min_w_0()
                    .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                    .child(label(facts, role).truncate())
            })
            .children(hint)
            .children(saves.into_iter().flatten())
            .children(extra)
    }
}

impl Render for SplatViewer {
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
        if self.layout.dock { root.child(self.controls(window, cx)) } else { root }
    }
}

#[cfg(test)]
mod tests {
    use super::{drag_size, drag_stride, facts, up_name};

    /// A slow picture turns with fewer pixels, a very slow one with fewer still, and a splat past a million Gaussians with every
    /// n-th of them; the row says so.
    #[test]
    fn a_heavy_splat_drags_smaller_and_says_so() {
        assert_eq!(drag_size((1281, 900), 8.0), (1281, 900));
        assert_eq!(drag_size((1281, 900), 40.0), (641, 450));
        assert_eq!(drag_size((1281, 900), 200.0), (321, 225));
        assert_eq!(drag_size((2048, 1172), 8.0), (1024, 586));
        assert_eq!((drag_stride(1), drag_stride(1_000_000), drag_stride(1_000_001), drag_stride(3_500_000)), (1, 1, 2, 4));
        let mut s = crate::media::splat::load::tests::scene();
        assert_eq!(facts(&s, 1), format!("120 splats \u{b7} {} KB \u{b7} SH 3", (s.bytes as f64 / 1e3).round()));
        s.means.resize(2_400_000, [0.0; 3]);
        s.bytes = 595_200_000;
        assert_eq!(facts(&s, 1), "2.4 M splats \u{b7} 595 MB \u{b7} SH 3 \u{b7} 1 in 3 while moving");
        assert_eq!(facts(&s, 2), "2.4 M splats \u{b7} 595 MB \u{b7} SH 3 \u{b7} drawn 1 in 2");
        s.means.truncate(56_789);
        assert!(facts(&s, 1).starts_with("56,789 splats"));
        assert_eq!((up_name([0.0, -1.0, 0.0]), up_name([0.6, 0.8, 0.0])), ("\u{2212}Y", "file"));
    }
}
