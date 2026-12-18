//! The mesh viewer entity: loads on a media worker, renders on a media worker whenever the camera or
//! the picture's size changes (one render at a time; the latest camera wins), and shows the result
//! as a texture released with `drop_image` when replaced, hidden or dropped.

use std::{cell::Cell, rc::Rc, sync::Arc};

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    load::{self, Mesh},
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
use crate::popup;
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
        camera: Camera,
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
    /// The camera and device size of the picture shown.
    shown: Option<(Camera, (u32, u32))>,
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
    }

    /// Height of the control row under the picture (dock only).
    pub fn overhead(&self) -> f32 {
        if self.layout.dock {
            tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0
        } else {
            0.0
        }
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
                camera,
                frame,
            } => {
                self.rendering = false;
                if generation == self.generation && self.visible && self.lod != Lod::Silhouette {
                    let size = (frame.width, frame.height);
                    if Some(size) == self.target_size() {
                        self.full_ms = frame.millis;
                    }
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
                        self.shown = Some((camera, size));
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
        if self.drag.is_some() {
            size = drag_size(size, self.full_ms);
        }
        if self.shown == Some((self.camera, size)) {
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
            let frame = raster::render(&mesh, &camera, size.0, size.1, [bg.r, bg.g, bg.b]);
            let _ = tx.send_blocking(Event::Frame {
                generation,
                camera,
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
        if e.button == MouseButton::Left && e.click_count == 2 {
            self.reset(cx);
            return;
        }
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

    fn reset(&mut self, cx: &mut Context<Self>) {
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
            State::Ready(_) => None,
        }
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

    /// The row under the dock picture: reset, what the mesh holds, the pointer's uses where there is room, and
    /// the panel's own button.
    fn controls(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let facts = match &self.state {
            State::Ready(mesh) => mesh.facts(),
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
        div()
            .debug_selector(|| "mesh-controls".into())
            .flex_none()
            .w_full()
            .h(theme::rem_of(self.overhead()))
            .px(theme::rem_space(tk::Space::Xs))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xs))
            .child(
                button("mesh-reset", false)
                    .child(icon_rem(Icon::Fit, tk::Size::IconSmall, tk::ColorRole::Foreground))
                    .aria_label("Reset view")
                    .tooltip(|window, cx| popup::tooltip("Reset view", window, cx))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.reset(cx))),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(label(facts, tk::ColorRole::Muted).truncate()),
            )
            .children(hint)
            .children(extra)
    }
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
        if self.layout.dock {
            root.child(self.controls(window, cx))
        } else {
            root
        }
    }
}

#[cfg(test)]
mod tests {
    use super::drag_size;

    /// A mesh that draws slowly turns with fewer pixels, and so does a very large picture; others keep them all.
    #[test]
    fn a_heavy_mesh_drags_at_half_the_size() {
        assert_eq!(drag_size((1281, 900), 8.0), (1281, 900));
        assert_eq!(drag_size((1281, 900), 40.0), (641, 450));
        assert_eq!(drag_size((2048, 1172), 8.0), (1024, 586));
    }
}
