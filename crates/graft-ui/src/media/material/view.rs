//! The material viewer entity: reads the material on a media worker, renders on a media worker whenever
//! the view or the picture's size changes (one render at a time; the latest view wins), and shows the
//! result as a texture released with `drop_image` when replaced, hidden or dropped.

use std::{cell::Cell, path::Path, rc::Rc, sync::Arc};

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    load::{self, Map, Material},
    shade::{self, Look, Shape, ShapeKind, Show},
};
use crate::canvas::viewport::Lod;
use crate::file_dialog::{self, Purpose};
use crate::icons::{Icon, icon_rem};
use crate::media::{
    RowExtra,
    kind::MediaSource,
    mesh::raster::{Camera, Frame},
    pool,
    widgets::{button, label, same_extra},
};
use crate::opener;
use crate::popup::{self, Item};
use crate::theme::{self, StyledExt};

/// The picture's bounds at the last paint and the window's scale then.
type Stage = (Bounds<Pixels>, f32);
/// Longest side of a rendered picture, in device pixels.
const MAX_SIDE: f32 = 1600.0;
/// The smallest picture height, in design px.
const MIN_PICTURE: f32 = 48.0;
/// A node-body picture is this much as tall as it is wide.
const NODE_ASPECT: f32 = 0.75;
/// The tilings the buttons offer.
const TILINGS: [u32; 3] = [1, 2, 3];

/// Where the viewer sits: its width and tallest picture in design px, whether it is the dock size
/// (interactive, with control rows), and the whole height when its node was sized by hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialLayout {
    pub width: f32,
    pub max_height: f32,
    pub dock: bool,
    pub fill: Option<f32>,
}

impl MaterialLayout {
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

enum State {
    Empty,
    Loading,
    Failed(String),
    Ready(Arc<Material>),
}

/// The inputs of one picture.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    camera: Camera,
    look: Look,
    size: (u32, u32),
}

enum Event {
    Loaded { generation: u64, result: Result<Material, String> },
    Frame { generation: u64, key: Key, frame: Frame },
    Saved { generation: u64, message: String },
}

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    Object,
    Light,
}

pub struct MaterialViewer {
    layout: MaterialLayout,
    lod: Lod,
    visible: bool,
    source: Option<MediaSource>,
    state: State,
    /// Bumped by every new source; events of an older one are dropped.
    generation: u64,
    camera: Camera,
    look: Look,
    shape: Arc<Shape>,
    saved: Option<String>,
    picture: Option<Arc<RenderImage>>,
    shown: Option<Key>,
    rendering: bool,
    extra: Option<RowExtra>,
    stage: Rc<Cell<Option<Stage>>>,
    drag: Option<(Drag, Point<Pixels>)>,
    retired: Vec<Arc<RenderImage>>,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
}

fn first_look() -> Look {
    Look {
        shape: ShapeKind::default(),
        tiling: 1,
        show: Show::Lit,
        light: [0.0; 2],
    }
}

impl MaterialViewer {
    pub fn new(layout: MaterialLayout, cx: &mut Context<Self>) -> Self {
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
            camera: ShapeKind::default().camera(),
            look: first_look(),
            shape: Arc::new(Shape::new(ShapeKind::default())),
            saved: None,
            picture: None,
            shown: None,
            rendering: false,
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

    /// Show this `material.json` (`None` clears the viewer), on the sphere.
    pub fn set_source(&mut self, source: Option<MediaSource>, cx: &mut Context<Self>) {
        if source == self.source {
            return;
        }
        self.generation += 1;
        self.retire();
        self.look = first_look();
        self.show_shape(ShapeKind::default());
        self.saved = None;
        self.drag = None;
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

    /// An element for the end of the control row (`None` removes it).
    pub fn set_row_extra(&mut self, extra: Option<RowExtra>, cx: &mut Context<Self>) {
        if !same_extra(&self.extra, &extra) {
            self.extra = extra;
            cx.notify();
        }
    }

    pub fn set_layout(&mut self, layout: MaterialLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// Lay out at `width`, and at the whole `fill` height when the node was sized by hand.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        self.set_layout(MaterialLayout { width, fill, ..self.layout }, cx);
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

    /// Give the material to a viewer as its worker would (test windows run no workers).
    #[cfg(test)]
    pub(crate) fn loaded(&mut self, result: Result<Material, String>, cx: &mut Context<Self>) {
        self.on_event(Event::Loaded { generation: self.generation, result }, cx);
    }

    fn retire(&mut self) {
        if let Some(image) = self.picture.take() {
            self.retired.push(image);
        }
        self.shown = None;
    }

    fn show_shape(&mut self, kind: ShapeKind) {
        self.look.shape = kind;
        self.camera = kind.camera();
        self.shape = Arc::new(Shape::new(kind));
    }

    /// Height of the control rows under the picture (dock only).
    pub fn overhead(&self) -> f32 {
        if self.layout.dock {
            (tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs)) * 2.0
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
                    Ok(material) => {
                        self.look.tiling = material.tiling.min(TILINGS[2]);
                        State::Ready(Arc::new(material))
                    }
                    Err(e) => {
                        tracing::warn!(target: "graft_ui::media", "material viewer: {e}");
                        State::Failed(e)
                    }
                };
            }
            Event::Frame { generation, key, frame } => {
                self.rendering = false;
                if generation == self.generation
                    && self.visible
                    && self.lod != Lod::Silhouette
                    && let Some(image) = image::RgbaImage::from_raw(frame.width, frame.height, frame.bgra)
                {
                    if let Some(old) = self.picture.replace(Arc::new(RenderImage::new(vec![image::Frame::new(image)]))) {
                        self.retired.push(old);
                    }
                    self.shown = Some(key);
                }
            }
            Event::Saved { generation, message } if generation == self.generation => self.saved = Some(message),
            Event::Loaded { .. } | Event::Saved { .. } => {}
        }
        cx.notify();
    }

    /// The device size the picture is drawn at, from the last paint (half while dragging).
    fn target_size(&self) -> Option<(u32, u32)> {
        let (bounds, scale) = self.stage.get()?;
        let (w, h) = (f32::from(bounds.size.width) * scale, f32::from(bounds.size.height) * scale);
        if w < 1.0 || h < 1.0 {
            return None;
        }
        let k = (MAX_SIDE / w.max(h)).min(1.0) * if self.drag.is_some() { 0.5 } else { 1.0 };
        Some(((w * k).round().max(1.0) as u32, (h * k).round().max(1.0) as u32))
    }

    /// Start a render when the picture is out of date and none is running.
    fn request_frame(&mut self) {
        let State::Ready(material) = &self.state else {
            return;
        };
        if self.rendering || !self.visible || self.lod == Lod::Silhouette {
            return;
        }
        let Some(size) = self.target_size() else {
            return;
        };
        let key = Key { camera: self.camera, look: self.look, size };
        if self.shown == Some(key) {
            return;
        }
        let bg = tk::color(tk::ColorRole::SurfaceSunken);
        let (material, shape, tx, generation) = (material.clone(), self.shape.clone(), self.events.clone(), self.generation);
        let job = pool::run(move || {
            let frame = shade::render(&shape, &material, key.look, &key.camera, size.0, size.1, [bg.r, bg.g, bg.b]);
            let _ = tx.send_blocking(Event::Frame { generation, key, frame });
        });
        self.rendering = job.is_ok();
    }

    /// Whether it was turned, moved or zoomed, or lit from elsewhere.
    pub fn moved(&self) -> bool {
        self.camera != self.look.shape.camera() || self.look.light != [0.0; 2]
    }

    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.camera = self.look.shape.camera();
        self.look.light = [0.0; 2];
        cx.notify();
    }

    fn pointer_down(&mut self, drag: Drag, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let drag = if e.modifiers.shift { Drag::Light } else { drag };
        self.drag = Some((drag, e.position));
        cx.notify();
    }

    fn pointer_up(&mut self, cx: &mut Context<Self>) {
        self.drag = None;
        cx.notify();
    }

    /// Turn the object, or the light, by a pointer move in a picture `height` px tall.
    fn turn(&mut self, drag: Drag, dx: f32, dy: f32, height: f32) {
        match drag {
            Drag::Object => self.camera.orbit(dx, dy, height),
            Drag::Light => {
                let k = std::f32::consts::PI / height.max(1.0);
                self.look.light[0] += dx * k;
                self.look.light[1] = (self.look.light[1] + dy * k).clamp(-1.5, 1.5);
            }
        }
    }

    fn pointer_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some((drag, last)) = self.drag else {
            return;
        };
        if e.pressed_button.is_none() {
            return self.pointer_up(cx);
        }
        let height = self.stage.get().map_or(1.0, |(b, _)| f32::from(b.size.height));
        self.turn(drag, f32::from(e.position.x - last.x), f32::from(e.position.y - last.y), height);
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

    /// Ask where to save and write there: the whole material (`None`), or one map.
    fn save_as(&mut self, what: Option<Map>, cx: &mut Context<Self>) {
        let (State::Ready(material), Some(source)) = (&self.state, &self.source) else {
            return;
        };
        let (from, events, generation) = (source.path.clone(), self.events.clone(), self.generation);
        let file = what.and_then(|map| material.files.iter().find(|f| f.0 == map).map(|f| f.1.clone()));
        let dir = from.parent().map(Path::to_path_buf).unwrap_or_default();
        let (purpose, name) = match what {
            None => (Purpose::SaveMaterial, format!("{}.json", material.name)),
            Some(map) => (Purpose::SavePng, format!("{}_{}.png", material.name, map.key())),
        };
        let chosen = file_dialog::save_file(purpose, &dir, &name, cx);
        cx.spawn(async move |_, cx| {
            let Some(path) = chosen.await else {
                return;
            };
            let message = cx
                .background_executor()
                .spawn(async move {
                    let shown = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    let done = match file {
                        Some(file) if file == path => Ok(()),
                        Some(file) => std::fs::copy(file, &path).map(drop).map_err(|e| e.to_string()),
                        None => load::save_copy(&from, &path),
                    };
                    match done {
                        Ok(()) => format!("Saved {shown}"),
                        Err(e) => format!("Could not save {shown}: {e}"),
                    }
                })
                .await;
            let _ = events.send(Event::Saved { generation, message }).await;
        })
        .detach();
    }

    /// The rows of the Save button: all maps, then each one.
    fn save_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let State::Ready(material) = &self.state else {
            return Vec::new();
        };
        let me = cx.entity();
        let row = |text: String, what: Option<Map>| {
            let me = me.clone();
            Item::new(text, move |_, cx| me.update(cx, |v, cx| v.save_as(what, cx)))
        };
        let mut rows = vec![row("Save all maps\u{2026}".to_owned(), None), Item::separator()];
        for (map, _) in &material.files {
            rows.push(row(format!("Save {}\u{2026}", map.label().to_lowercase()), Some(*map)));
        }
        rows
    }

    /// The rows of the view button: lit, or one of the maps.
    fn show_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let State::Ready(material) = &self.state else {
            return Vec::new();
        };
        let me = cx.entity();
        let row = |text: &str, show: Show| {
            let me = me.clone();
            Item::new(text.to_owned(), move |_, cx| {
                me.update(cx, |v, cx| {
                    v.look.show = show;
                    cx.notify();
                })
            })
        };
        let mut rows = vec![row("Lit", Show::Lit), Item::separator()];
        for map in Map::ALL {
            if material.map(map).is_some() {
                rows.push(row(map.label(), Show::Only(map)));
            }
        }
        rows
    }

    fn status(&self) -> Option<(String, tk::ColorRole)> {
        match &self.state {
            State::Empty => Some(("Nothing to show".into(), tk::ColorRole::Muted)),
            State::Loading => Some(("Loading".into(), tk::ColorRole::Muted)),
            State::Failed(e) => Some((format!("Cannot show this material: {e}"), tk::ColorRole::Error)),
            State::Ready(_) => self
                .saved
                .clone()
                .map(|text| (text, tk::ColorRole::Muted))
                .or_else(|| self.picture.is_none().then(|| ("Rendering".into(), tk::ColorRole::Muted))),
        }
    }

    fn picture(&self, width: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let (stage, view) = (self.stage.clone(), cx.entity().downgrade());
        let (dragging, dragged) = (self.drag.is_some(), view.clone());
        let mut picture = div()
            .id("material-picture")
            .debug_selector(|| "material-picture".into())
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
        picture
            .cursor(if self.drag.is_some() { CursorStyle::ClosedHand } else { CursorStyle::OpenHand })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Object, e, cx)),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, e: &MouseDownEvent, _, cx| this.pointer_down(Drag::Light, e, cx)),
            )
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.wheel(e, window, cx)))
    }

    /// The two rows under the dock picture: shape and tiling, then the map, the facts and saving.
    fn controls(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let text = |id: SharedString, label_text: String, tip: &'static str, active: bool| {
            let selector = id.clone();
            button(id, active)
                .debug_selector(move || selector.to_string())
                .child(label(label_text, tk::ColorRole::Foreground))
                .tooltip(move |window, cx| popup::tooltip(tip, window, cx))
        };
        let row = || {
            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .px(theme::rem_space(tk::Space::Xs))
                .flex()
                .items_center()
                .gap(theme::rem_space(tk::Space::Xs))
        };
        let mut shapes = row().child(
            button("material-reset", false)
                .child(icon_rem(Icon::Fit, tk::Size::IconSmall, tk::ColorRole::Foreground))
                .aria_label("Reset view and light")
                .tooltip(|window, cx| popup::tooltip("Reset view and light (F)", window, cx))
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.reset(cx))),
        );
        for kind in ShapeKind::ALL {
            let id = format!("material-{}", kind.label().to_lowercase());
            shapes = shapes.child(
                text(id.into(), kind.label().to_owned(), "Shape", self.look.shape == kind).on_click(cx.listener(
                    move |this, _: &ClickEvent, _, cx| {
                        this.show_shape(kind);
                        cx.notify();
                    },
                )),
            );
        }
        shapes = shapes.child(div().flex_1());
        for n in TILINGS {
            shapes = shapes.child(
                text(format!("material-tile-{n}").into(), format!("{n}\u{d7}"), "Tiling", self.look.tiling == n).on_click(
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.look.tiling = n;
                        cx.notify();
                    }),
                ),
            );
        }
        let shown = match self.look.show {
            Show::Lit => "Lit",
            Show::Only(map) => map.label(),
        };
        let facts = match &self.state {
            State::Ready(material) => material.facts(),
            _ => String::new(),
        };
        let extra = self.extra.clone().map(|f| f(window, cx));
        div()
            .debug_selector(|| "material-controls".into())
            .flex_none()
            .w_full()
            .h(theme::rem_of(self.overhead()))
            .flex()
            .flex_col()
            .child(shapes)
            .child(
                row()
                    .child(
                        text("material-show".into(), format!("{shown} \u{25be}"), "Lit, or one map alone", false).on_click(cx.listener(
                            |this, e: &ClickEvent, window, cx| {
                                let rows = this.show_menu(cx);
                                if !rows.is_empty() {
                                    popup::open(rows, e.position(), window, cx);
                                }
                            },
                        )),
                    )
                    .child({
                        let tip = SharedString::from(facts.clone());
                        div()
                            .id("material-facts")
                            .flex_1()
                            .min_w_0()
                            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                            .child(label(facts, tk::ColorRole::Muted).truncate())
                    })
                    .child(
                        text("material-save".into(), "Save\u{2026}".to_owned(), "Save the maps", false).on_click(cx.listener(
                            |this, e: &ClickEvent, window, cx| {
                                let rows = this.save_menu(cx);
                                if !rows.is_empty() {
                                    popup::open(rows, e.position(), window, cx);
                                }
                            },
                        )),
                    )
                    .children(extra),
            )
    }
}

impl Render for MaterialViewer {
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
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{Drag, MaterialLayout, MaterialViewer, Show};
    use crate::media::MediaSource;
    use crate::media::material::load::{self, Map, tests::material};
    use crate::media::material::shade::ShapeKind;
    use gpui_kit::{TestAppContext, VisualTestContext, px, size};

    /// The dock viewer offers the three shapes, three tilings, each map and Save; drags turn the object
    /// or the light and Reset puts both back.
    #[gpui_kit::test]
    fn the_controls_pick_shape_tiling_and_map(cx: &mut TestAppContext) {
        let dir = std::env::temp_dir().join(format!("graft-material-view-{}", std::process::id()));
        let json = material(&dir, "opengl", &[("normal", [128, 128, 255]), ("height", [9; 3])]);
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let window = cx.open_window(size(px(600.0), px(900.0)), |_, cx| MaterialViewer::new(MaterialLayout::dock(), cx));
        let view = window.root(cx).unwrap();
        let cx = &mut VisualTestContext::from_window(window.into(), cx);
        view.update(cx, |v, cx| {
            v.set_source(Some(MediaSource::from_path(json.clone())), cx);
            v.loaded(load::load(&json), cx);
        });
        cx.run_until_parked();
        view.read_with(cx, |v, _| {
            assert_eq!(v.look.tiling, 2, "as saved");
            assert_eq!(v.look.shape, ShapeKind::Sphere);
        });
        for selector in ["material-picture", "material-controls", "material-sphere", "material-show", "material-save"] {
            assert!(cx.debug_bounds(selector).is_some(), "{selector}");
        }
        for selector in ["material-plane", "material-tile-3"] {
            let at = cx.debug_bounds(selector).unwrap().center();
            cx.simulate_click(at, Default::default());
        }
        view.read_with(cx, |v, _| {
            assert_eq!(v.look.shape, ShapeKind::Plane);
            assert_eq!(v.look.tiling, 3);
            assert_eq!(v.camera, ShapeKind::Plane.camera());
        });
        view.update(cx, |v, cx| {
            assert_eq!(v.show_menu(cx).len(), 2 + 3, "lit, a separator, and the three maps it has");
            assert_eq!(v.save_menu(cx).len(), 2 + 3);
            v.turn(Drag::Object, 30.0, 0.0, 100.0);
            v.turn(Drag::Light, 30.0, 10.0, 100.0);
            assert!(v.camera != ShapeKind::Plane.camera() && v.look.light != [0.0; 2]);
            v.look.show = Show::Only(Map::Height);
            v.reset(cx);
            assert!(v.camera == ShapeKind::Plane.camera() && v.look.light == [0.0; 2]);
        });
        std::fs::remove_dir_all(dir).unwrap();
    }
}
