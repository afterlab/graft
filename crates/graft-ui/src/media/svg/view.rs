//! The SVG viewer entity: parses on a media worker, renders on a media worker whenever the view or the
//! picture's size changes (one render at a time; the latest view wins), and shows the result as a texture
//! released with `drop_image` when replaced, hidden or dropped.

use std::{
    cell::Cell,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use gpui_kit::*;
use graft_std::svg::Svg;
use graft_tokens as tk;

use crate::canvas::viewport::Lod;
use crate::file_dialog::{self, Purpose};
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
const MAX_SIDE: f32 = 4096.0;
/// The share of the picture's area the drawing fills when fitted.
const FIT_SHARE: f32 = 0.96;
/// Zoom limits: screen pixels per unit of the drawing.
const MIN_SCALE: f32 = 0.01;
const MAX_SCALE: f32 = 256.0;
/// The factor of one zoom step (the wheel and the buttons).
const STEP: f32 = 1.25;
/// The smallest picture height, in design px.
const MIN_PICTURE: f32 = 48.0;
/// A node-body picture is this much as tall as it is wide.
const NODE_ASPECT: f32 = 0.75;
/// Checkerboard squares, in device pixels.
const CHECK: u32 = 8;
/// How much of the source the source view shows.
const SOURCE_SHOWN: usize = 64 * 1024;

/// Where the viewer sits: its width and tallest picture in design px, whether it is the dock size
/// (interactive, with control rows), and the whole height when its node was sized by hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvgLayout {
    pub width: f32,
    pub max_height: f32,
    pub dock: bool,
    pub fill: Option<f32>,
}

impl SvgLayout {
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

/// What the picture's area shows: the whole drawing fitted, or a zoom (screen pixels per unit of the
/// drawing) around a point of the drawing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct View {
    zoom: Option<f32>,
    centre: (f32, f32),
}

/// Where the drawing's origin lands and how large a unit is, in an area of `area`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placed {
    pub scale: f32,
    pub offset: (f32, f32),
}

impl View {
    pub(crate) fn placed(&self, area: (f32, f32), drawing: (f32, f32)) -> Placed {
        let fit = (area.0 / drawing.0).min(area.1 / drawing.1) * FIT_SHARE;
        let scale = self.zoom.unwrap_or(fit);
        let centre = if self.zoom.is_some() { self.centre } else { (drawing.0 / 2.0, drawing.1 / 2.0) };
        Placed {
            scale,
            offset: (area.0 / 2.0 - centre.0 * scale, area.1 / 2.0 - centre.1 * scale),
        }
    }

    /// Zoom by `factor`, keeping the point of the drawing under `at` (area coordinates) where it is.
    pub(crate) fn zoom_at(&mut self, factor: f32, at: (f32, f32), area: (f32, f32), drawing: (f32, f32)) {
        let now = self.placed(area, drawing);
        let scale = (now.scale * factor).clamp(MIN_SCALE, MAX_SCALE);
        let held = ((at.0 - now.offset.0) / now.scale, (at.1 - now.offset.1) / now.scale);
        self.zoom = Some(scale);
        self.centre = (
            held.0 - (at.0 - area.0 / 2.0) / scale,
            held.1 - (at.1 - area.1 / 2.0) / scale,
        );
    }

    pub(crate) fn pan(&mut self, by: (f32, f32), area: (f32, f32), drawing: (f32, f32)) {
        let now = self.placed(area, drawing);
        let centre = if self.zoom.is_some() { self.centre } else { (drawing.0 / 2.0, drawing.1 / 2.0) };
        self.zoom = Some(now.scale);
        self.centre = (centre.0 - by.0 / now.scale, centre.1 - by.1 / now.scale);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Background {
    #[default]
    Checker,
    White,
    Black,
}

impl Background {
    fn next(self) -> Self {
        match self {
            Self::Checker => Self::White,
            Self::White => Self::Black,
            Self::Black => Self::Checker,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Checker => "Checker",
            Self::White => "White",
            Self::Black => "Black",
        }
    }

    /// The colour a saved picture gets under the drawing: none over the checkerboard.
    fn png(self) -> Option<[u8; 4]> {
        match self {
            Self::Checker => None,
            Self::White => Some([255; 4]),
            Self::Black => Some([0, 0, 0, 255]),
        }
    }
}

/// The picture of the drawing in an area of `size` device pixels: `placed` in device pixels, the
/// background under the drawing's own rectangle and `around` outside it. BGRA, opaque.
pub(crate) fn compose(
    svg: &Svg,
    placed: Placed,
    size: (u32, u32),
    background: Background,
    around: [u8; 3],
) -> Result<Vec<u8>, String> {
    let drawn = svg.render(size, placed.scale, placed.offset, graft_std::svg::VIEW_SECONDS)?;
    let grey = |role| {
        let c = tk::color(role);
        [c.r, c.g, c.b].map(|v| (v * 255.0).round() as u8)
    };
    let (light, dark) = (grey(tk::ColorRole::ViewerCheckerLight), grey(tk::ColorRole::ViewerCheckerDark));
    let left = placed.offset.0;
    let top = placed.offset.1;
    let (right, bottom) = (left + svg.width * placed.scale, top + svg.height * placed.scale);
    let mut out = drawn.take();
    for (i, p) in out.chunks_exact_mut(4).enumerate() {
        let (x, y) = (i as u32 % size.0, i as u32 / size.0);
        let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
        let under = if fx >= left && fx < right && fy >= top && fy < bottom {
            match background {
                Background::Checker if (x / CHECK + y / CHECK).is_multiple_of(2) => light,
                Background::Checker => dark,
                Background::White => [255; 3],
                Background::Black => [0; 3],
            }
        } else {
            around
        };
        // Premultiplied source over an opaque colour.
        let rest = 255 - u32::from(p[3]);
        for c in 0..3 {
            p[c] = (u32::from(p[c]) + (u32::from(under[c]) * rest + 127) / 255).min(255) as u8;
        }
        p[3] = 255;
        p.swap(0, 2);
    }
    Ok(out)
}

/// What to save: the file itself, or a PNG of this width (0: the drawing's own size).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SaveAs {
    Svg,
    Png(u32),
}

/// Write `what` of the drawing to `to`.
pub(crate) fn save(svg: &Svg, what: SaveAs, background: Option<[u8; 4]>, to: &Path) -> Result<(), String> {
    let bytes = match what {
        SaveAs::Svg => svg.source.as_bytes().to_vec(),
        SaveAs::Png(width) => svg.to_png(width, 0, background)?.0,
    };
    std::fs::write(to, bytes).map_err(|e| e.to_string())
}

enum State {
    Empty,
    Loading,
    Failed(String),
    Ready(Arc<Svg>),
}

/// The inputs of one picture.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    placed: Placed,
    size: (u32, u32),
    background: Background,
}

enum Event {
    Loaded { generation: u64, result: Result<Svg, String> },
    Frame { generation: u64, key: Key, drawn: Result<Vec<u8>, String> },
    Saved { generation: u64, message: String },
}

/// The picture's bounds at the last paint (logical px) and the window's scale then.
type Stage = (Bounds<Pixels>, f32);

pub struct SvgViewer {
    layout: SvgLayout,
    lod: Lod,
    visible: bool,
    source: Option<MediaSource>,
    state: State,
    /// Bumped by every new source; events of an older one are dropped.
    generation: u64,
    view: View,
    background: Background,
    show_source: bool,
    /// What the last save did, shown until the file changes.
    saved: Option<String>,
    picture: Option<Arc<RenderImage>>,
    /// Why the drawing could not be drawn as it is placed now.
    refused: Option<String>,
    shown: Option<Key>,
    rendering: bool,
    extra: Option<RowExtra>,
    stage: Rc<Cell<Option<Stage>>>,
    drag: Option<Point<Pixels>>,
    retired: Vec<Arc<RenderImage>>,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
}

impl SvgViewer {
    pub fn new(layout: SvgLayout, cx: &mut Context<Self>) -> Self {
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
            view: View::default(),
            background: Background::default(),
            show_source: false,
            saved: None,
            picture: None,
            refused: None,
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

    /// Show this file (`None` clears the viewer), fitted.
    pub fn set_source(&mut self, source: Option<MediaSource>, cx: &mut Context<Self>) {
        if source == self.source {
            return;
        }
        self.generation += 1;
        self.retire();
        self.view = View::default();
        self.show_source = false;
        self.saved = None;
        self.drag = None;
        self.state = State::Empty;
        self.source = source.clone();
        if let Some(source) = source {
            self.state = State::Loading;
            let (tx, generation) = (self.events.clone(), self.generation);
            let job = pool::run(move || {
                let result = Svg::load(&source.path);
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

    pub fn set_layout(&mut self, layout: SvgLayout, cx: &mut Context<Self>) {
        if self.layout != layout {
            self.layout = layout;
            cx.notify();
        }
    }

    /// Lay out at `width`, and at the whole `fill` height when the node was sized by hand.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        self.set_layout(SvgLayout { width, fill, ..self.layout }, cx);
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

    /// Give the parsed drawing to a viewer as its worker would (test windows run no workers).
    #[cfg(test)]
    pub(crate) fn loaded(&mut self, result: Result<Svg, String>, cx: &mut Context<Self>) {
        self.on_event(Event::Loaded { generation: self.generation, result }, cx);
    }

    fn retire(&mut self) {
        if let Some(image) = self.picture.take() {
            self.retired.push(image);
        }
        self.refused = None;
        self.shown = None;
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
                    Ok(svg) => State::Ready(Arc::new(svg)),
                    Err(e) => {
                        tracing::warn!(target: "graft_ui::media", "svg viewer: {e}");
                        State::Failed(e)
                    }
                };
            }
            Event::Frame { generation, key, drawn } => {
                self.rendering = false;
                if generation == self.generation && self.visible && self.lod != Lod::Silhouette {
                    self.retire();
                    match drawn {
                        Ok(bgra) => {
                            let image = image::RgbaImage::from_raw(key.size.0, key.size.1, bgra);
                            self.picture = image.map(|i| Arc::new(RenderImage::new(vec![image::Frame::new(i)])));
                        }
                        Err(e) => {
                            tracing::warn!(target: "graft_ui::media", "svg viewer: {e}");
                            self.refused = Some(e);
                        }
                    }
                    // A refused one is not tried again until it is placed otherwise.
                    self.shown = Some(key);
                }
            }
            Event::Saved { generation, message } if generation == self.generation => self.saved = Some(message),
            Event::Loaded { .. } | Event::Saved { .. } => {}
        }
        cx.notify();
    }

    /// The picture's size in logical pixels and the window's scale, from the last paint.
    fn area(&self) -> Option<((f32, f32), f32)> {
        let (bounds, scale) = self.stage.get()?;
        let area = (f32::from(bounds.size.width), f32::from(bounds.size.height));
        (area.0 >= 1.0 && area.1 >= 1.0).then_some((area, scale))
    }

    fn drawing(&self) -> Option<(f32, f32)> {
        match &self.state {
            State::Ready(svg) => Some((svg.width, svg.height)),
            _ => None,
        }
    }

    /// Start a render when the picture is out of date and none is running.
    fn request_frame(&mut self) {
        let State::Ready(svg) = &self.state else {
            return;
        };
        if self.rendering || !self.visible || self.lod == Lod::Silhouette || self.show_source {
            return;
        }
        let Some((area, scale)) = self.area() else {
            return;
        };
        let k = scale * (MAX_SIDE / (area.0.max(area.1) * scale)).min(1.0);
        let placed = self.view.placed(area, (svg.width, svg.height));
        let key = Key {
            placed: Placed {
                scale: placed.scale * k,
                offset: (placed.offset.0 * k, placed.offset.1 * k),
            },
            size: ((area.0 * k).round().max(1.0) as u32, (area.1 * k).round().max(1.0) as u32),
            background: self.background,
        };
        if self.shown == Some(key) {
            return;
        }
        let around = tk::color(tk::ColorRole::SurfaceSunken);
        let around = [around.r, around.g, around.b].map(|v| (v * 255.0).round() as u8);
        let (svg, tx, generation) = (svg.clone(), self.events.clone(), self.generation);
        let job = pool::run(move || {
            let drawn = compose(&svg, key.placed, key.size, key.background, around);
            let _ = tx.send_blocking(Event::Frame { generation, key, drawn });
        });
        self.rendering = job.is_ok();
    }

    /// Zoom around the middle of the picture.
    fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        if let (Some((area, _)), Some(drawing)) = (self.area(), self.drawing()) {
            self.view.zoom_at(factor, (area.0 / 2.0, area.1 / 2.0), area, drawing);
            cx.notify();
        }
    }

    pub fn actual_size(&mut self, cx: &mut Context<Self>) {
        if let Some(drawing) = self.drawing() {
            self.view = View { zoom: Some(1.0), centre: (drawing.0 / 2.0, drawing.1 / 2.0) };
            cx.notify();
        }
    }

    /// Whether it was moved or zoomed.
    pub fn moved(&self) -> bool {
        self.view != View::default()
    }

    pub fn fit(&mut self, cx: &mut Context<Self>) {
        self.view = View::default();
        cx.notify();
    }

    fn pointer_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(last) = self.drag else {
            return;
        };
        if e.pressed_button.is_none() {
            self.drag = None;
            cx.notify();
            return;
        }
        if let (Some((area, _)), Some(drawing)) = (self.area(), self.drawing()) {
            let by = (f32::from(e.position.x - last.x), f32::from(e.position.y - last.y));
            self.view.pan(by, area, drawing);
        }
        self.drag = Some(e.position);
        cx.notify();
    }

    fn wheel(&mut self, e: &ScrollEvent, window: &Window, cx: &mut Context<Self>) {
        let steps = match e.delta {
            ScrollDelta::Lines(d) => d.y,
            ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
        };
        let (Some((bounds, _)), Some((area, _)), Some(drawing)) = (self.stage.get(), self.area(), self.drawing()) else {
            return;
        };
        if steps != 0.0 {
            let at = (f32::from(e.position.x - bounds.origin.x), f32::from(e.position.y - bounds.origin.y));
            self.view.zoom_at(STEP.powf(steps.clamp(-4.0, 4.0)), at, area, drawing);
            cx.notify();
        }
    }

    /// Screen pixels per unit of the drawing, as a percentage.
    fn percent(&self) -> Option<u32> {
        let ((area, _), drawing) = (self.area()?, self.drawing()?);
        Some((self.view.placed(area, drawing).scale * 100.0).round() as u32)
    }

    /// The number of elements of the drawing (its size and the file's are under the output's name).
    fn facts(&self) -> String {
        let State::Ready(svg) = &self.state else {
            return String::new();
        };
        format!("{} element{}", svg.elements, if svg.elements == 1 { "" } else { "s" })
    }

    /// Ask where to save and write it there.
    fn save_as(&mut self, what: SaveAs, cx: &mut Context<Self>) {
        let (State::Ready(svg), Some(source)) = (&self.state, &self.source) else {
            return;
        };
        let (svg, background, generation, events) = (svg.clone(), self.background.png(), self.generation, self.events.clone());
        let dir = source.path.parent().map(Path::to_path_buf).unwrap_or_default();
        let stem = source.path.file_stem().map_or_else(|| "drawing".to_owned(), |s| s.to_string_lossy().into_owned());
        let (purpose, name) = match what {
            SaveAs::Svg => (Purpose::SaveSvg, format!("{stem}.svg")),
            SaveAs::Png(_) => (Purpose::SavePng, format!("{stem}.png")),
        };
        let chosen = file_dialog::save_file(purpose, &dir, &name, cx);
        cx.spawn(async move |_, cx| {
            let Some(path): Option<PathBuf> = chosen.await else {
                return;
            };
            let message = cx
                .background_executor()
                .spawn(async move {
                    let shown = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                    match save(&svg, what, background, &path) {
                        Ok(()) => format!("Saved {shown}"),
                        Err(e) => format!("Could not save {shown}: {e}"),
                    }
                })
                .await;
            let _ = events.send(Event::Saved { generation, message }).await;
        })
        .detach();
    }

    /// The rows of the Save button.
    fn save_menu(&self, cx: &mut Context<Self>) -> Vec<Item> {
        let State::Ready(svg) = &self.state else {
            return Vec::new();
        };
        let me = cx.entity();
        let row = |text: String, what: SaveAs, fits: bool| {
            let me = me.clone();
            Item::new(text, move |_, cx| me.update(cx, |v, cx| v.save_as(what, cx))).enabled(fits)
        };
        let mut rows = vec![row("Save as SVG\u{2026}".to_owned(), SaveAs::Svg, true), Item::separator()];
        let own = svg.raster_size(0, 0).map(|(w, _)| w).ok();
        let widths = [own, own.map(|w| w.saturating_mul(2)), own.map(|w| w.saturating_mul(4)), Some(2048), Some(4096)];
        let names = ["", " at 2\u{d7}", " at 4\u{d7}", " 2048 px wide", " 4096 px wide"];
        for (width, name) in widths.into_iter().zip(names) {
            let width = width.unwrap_or(svg.width as u32);
            match svg.raster_size(width, 0) {
                Ok((w, h)) => rows.push(row(format!("Save as PNG{name} ({w} \u{d7} {h})\u{2026}"), SaveAs::Png(width), true)),
                Err(_) => rows.push(row(format!("Save as PNG{name} (too large)"), SaveAs::Png(width), false)),
            }
        }
        rows
    }

    fn status(&self) -> Option<(String, tk::ColorRole)> {
        match &self.state {
            State::Empty => Some(("Nothing to show".into(), tk::ColorRole::Muted)),
            State::Loading => Some(("Loading".into(), tk::ColorRole::Muted)),
            State::Failed(e) => Some((format!("Cannot show this SVG: {e}"), tk::ColorRole::Error)),
            State::Ready(_) if self.refused.is_some() && !self.show_source => {
                self.refused.as_ref().map(|e| (format!("Cannot show this SVG: {e}"), tk::ColorRole::Error))
            }
            State::Ready(svg) => self
                .saved
                .clone()
                .or_else(|| svg.notes())
                .map(|text| (text, tk::ColorRole::Warn))
                .or_else(|| (self.picture.is_none() && !self.show_source).then(|| ("Rendering".into(), tk::ColorRole::Muted))),
        }
    }

    fn source_view(&self, width: f32) -> Stateful<Div> {
        let text = match &self.state {
            State::Ready(svg) => {
                let source = &svg.source;
                let mut end = source.len().min(SOURCE_SHOWN);
                while !source.is_char_boundary(end) {
                    end -= 1;
                }
                let mut text = source[..end].to_owned();
                if end < source.len() {
                    text.push_str("\n\u{2026} (the rest is not shown; Save as SVG writes all of it)");
                }
                text
            }
            _ => String::new(),
        };
        div()
            .id("svg-source")
            .debug_selector(|| "svg-source".into())
            .w(theme::rem_of(width))
            .h(theme::rem_of(self.picture_height(width)))
            .flex_none()
            .overflow_scroll()
            .p(theme::rem_space(tk::Space::Xs))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .type_role_rem(tk::TypeRole::Value)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(text)
    }

    fn picture(&self, width: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let (stage, view) = (self.stage.clone(), cx.entity().downgrade());
        let (dragging, dragged) = (self.drag.is_some(), view.clone());
        let mut picture = div()
            .id("svg-picture")
            .debug_selector(|| "svg-picture".into())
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
                                let _ = dragged.update(cx, |v, cx| {
                                    v.drag = None;
                                    cx.notify();
                                });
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
        // A double click opens the file in its own app; the button and F fit the drawing again.
        let picture = opener::opens(picture, self.source.as_ref().map(|s| s.path.clone()));
        if !self.layout.dock {
            return picture;
        }
        picture
            .cursor(if self.drag.is_some() { CursorStyle::ClosedHand } else { CursorStyle::OpenHand })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    this.drag = Some(e.position);
                    cx.notify();
                }),
            )
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.wheel(e, window, cx)))
    }

    /// The two rows under the dock picture: the view's controls, then what the file holds.
    fn controls(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let percent = self.percent().map_or_else(String::new, |p| format!("{p} %"));
        let text = |id: &'static str, label_text: &'static str, tip: &'static str, active: bool| {
            button(id, active)
                .debug_selector(move || id.into())
                .child(label(label_text, tk::ColorRole::Foreground))
                .tooltip(move |window, cx| popup::tooltip(tip, window, cx))
        };
        let step = |id: &'static str, icon: Icon, tip: &'static str| {
            button(id, false)
                .child(icon_rem(icon, tk::Size::IconSmall, tk::ColorRole::Foreground))
                .aria_label(tip)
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
        let extra = self.extra.clone().map(|f| f(window, cx));
        div()
            .debug_selector(|| "svg-controls".into())
            .flex_none()
            .w_full()
            .h(theme::rem_of(self.overhead()))
            .flex()
            .flex_col()
            .child(
                row()
                    .child(
                        text("svg-fit", "Fit", "Fit the drawing (F)", !self.moved())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.fit(cx))),
                    )
                    .child(
                        text("svg-actual", "100 %", "Actual size (1)", false)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.actual_size(cx))),
                    )
                    .child(
                        step("svg-zoom-out", Icon::Minus, "Zoom out")
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.zoom_by(1.0 / STEP, cx))),
                    )
                    .child(label(percent, tk::ColorRole::Muted).flex_none())
                    .child(
                        step("svg-zoom-in", Icon::Plus, "Zoom in")
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.zoom_by(STEP, cx))),
                    )
                    .child(
                        text("svg-background", self.background.label(), "Background", false).on_click(cx.listener(
                            |this, _: &ClickEvent, _, cx| {
                                this.background = this.background.next();
                                cx.notify();
                            },
                        )),
                    )
                    .child(
                        text("svg-source-toggle", "Source", "Show the SVG source", self.show_source).on_click(cx.listener(
                            |this, _: &ClickEvent, _, cx| {
                                this.show_source = !this.show_source;
                                cx.notify();
                            },
                        )),
                    )
                    .child(div().flex_1()),
            )
            .child(
                row()
                    .child({
                        let facts = self.facts();
                        let tip = SharedString::from(facts.clone());
                        div()
                            .id("svg-facts")
                            .flex_1()
                            .min_w_0()
                            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                            .child(label(facts, tk::ColorRole::Muted).truncate())
                    })
                    .child(
                        text("svg-save", "Save\u{2026}", "Save as SVG or PNG", false).on_click(cx.listener(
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

impl Render for SvgViewer {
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
        let root = if self.show_source && self.layout.dock {
            root.child(self.source_view(width))
        } else {
            root.child(self.picture(width, cx))
        };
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
    use super::{Background, Placed, SaveAs, SvgLayout, SvgViewer, View, compose, save, Event, Key, State};
    use crate::media::MediaSource;
    use gpui_kit::{AppContext as _, Entity, IntoElement as _, TestAppContext, VisualTestContext, point, px, size};
    use graft_std::svg::Svg;
    use graft_tokens as tk;

    fn drawing() -> Svg {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><rect width="100" height="100" fill="#ff0000"/></svg>"##;
        Svg::parse(svg.to_vec()).unwrap()
    }

    /// Fitted, the drawing is centred; zooming keeps the point under the pointer, and panning follows it.
    #[test]
    fn zoom_keeps_the_point_under_the_pointer_and_pan_follows() {
        let (area, size) = ((400.0, 400.0), (200.0, 100.0));
        let mut view = View::default();
        let fitted = view.placed(area, size);
        assert!((fitted.scale - 1.92).abs() < 1e-4, "{}", fitted.scale);
        assert!((fitted.offset.0 - 8.0).abs() < 1e-3 && (fitted.offset.1 - 104.0).abs() < 1e-3, "{fitted:?}");
        let at = (100.0, 150.0);
        let under = |p: Placed| ((at.0 - p.offset.0) / p.scale, (at.1 - p.offset.1) / p.scale);
        let before = under(fitted);
        view.zoom_at(8.0, at, area, size);
        let zoomed = view.placed(area, size);
        let after = under(zoomed);
        assert!((before.0 - after.0).abs() < 1e-3 && (before.1 - after.1).abs() < 1e-3, "{before:?} {after:?}");
        view.pan((10.0, -20.0), area, size);
        let panned = view.placed(area, size);
        assert!((panned.offset.0 - zoomed.offset.0 - 10.0).abs() < 1e-3 && (panned.offset.1 - zoomed.offset.1 + 20.0).abs() < 1e-3);
        view.zoom_at(1e9, at, area, size);
        assert_eq!(view.placed(area, size).scale, 256.0, "zoom stops");
    }

    /// The picture is drawn at the zoom asked (a sharp edge, not a stretched one), the background lies under the
    /// drawing's rectangle only, and the pixels come out as BGRA.
    #[test]
    fn the_picture_is_sharp_at_any_zoom_over_the_background() {
        let svg = drawing();
        let placed = Placed { scale: 40.0, offset: (-3990.0, -1900.0) };
        let bgra = compose(&svg, placed, (20, 10), Background::White, [1, 2, 3]).unwrap();
        let px = |x: usize| <[u8; 4]>::try_from(&bgra[x * 4..x * 4 + 4]).unwrap();
        assert_eq!(px(9), [0, 0, 255, 255], "red up to the edge");
        assert_eq!(px(10), [255, 255, 255, 255], "white past it");
        let outside = compose(&svg, Placed { scale: 0.1, offset: (5.0, 5.0) }, (40, 30), Background::Black, [1, 2, 3]).unwrap();
        assert_eq!(&outside[..4], [3, 2, 1, 255], "around the drawing");
        let at = |x: usize, y: usize| (y * 40 + x) * 4;
        assert_eq!(&outside[at(20, 8)..at(20, 8) + 4], [0, 0, 0, 255], "under it");
        let checker = compose(&svg, Placed { scale: 1.0, offset: (0.0, 0.0) }, (200, 100), Background::Checker, [0; 3]).unwrap();
        assert_ne!(checker[150 * 4], checker[158 * 4], "squares alternate");
    }

    /// The dock shows the size and element count, a source view and a Save button with SVG and PNG sizes; a
    /// node body shows the drawing alone; a broken file says why.
    #[gpui_kit::test]
    fn the_viewer_has_its_controls_source_and_save_rows(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let cx = cx.add_empty_window();
        let dock = cx.update(|_, cx| cx.new(|cx| SvgViewer::new(SvgLayout::dock(), cx)));
        let node = cx.update(|_, cx| cx.new(|cx| SvgViewer::new(SvgLayout::node_body(), cx)));
        for view in [&dock, &node] {
            cx.update(|_, cx| {
                view.update(cx, |v, cx| {
                    v.set_source(Some(MediaSource::from_path(std::env::temp_dir().join("graft-u1-missing/mark.svg"))), cx);
                    v.loaded(Ok(drawing()), cx);
                })
            });
        }
        let draw = |view: &Entity<SvgViewer>, cx: &mut VisualTestContext| {
            let shown = view.clone();
            cx.draw(point(px(0.0), px(0.0)), size(px(500.0), px(600.0)), move |_, _| shown.into_any_element());
        };
        draw(&dock, cx);
        assert!(cx.debug_bounds("svg-picture").is_some() && cx.debug_bounds("svg-controls").is_some());
        assert!(cx.debug_bounds("svg-source").is_none());
        cx.update(|_, cx| {
            let v = dock.read(cx);
            assert_eq!(v.facts(), "2 elements");
        });
        cx.update(|_, cx| dock.update(cx, |v, cx| {
            v.show_source = true;
            cx.notify();
        }));
        draw(&dock, cx);
        assert!(cx.debug_bounds("svg-source").is_some() && cx.debug_bounds("svg-picture").is_none());
        let rows = cx.update(|_, cx| dock.update(cx, |v, cx| v.save_menu(cx).len()));
        assert_eq!(rows, 7, "SVG, a line and five PNG sizes");
        draw(&node, cx);
        assert!(cx.debug_bounds("svg-controls").is_none(), "a node body is a still");
        cx.update(|_, cx| dock.update(cx, |v, cx| {
            v.show_source = false;
            v.loaded(Err("the file has no drawing".into()), cx);
        }));
        cx.update(|_, cx| {
            let (text, role) = dock.read(cx).status().unwrap();
            assert!(text.contains("Cannot show this SVG: the file has no drawing"), "{text}");
            assert_eq!(role, tk::ColorRole::Error);
        });
    }

    /// A drawing that takes too much work where it is placed says so, once: the viewer goes on and does not ask again
    /// until it is placed otherwise.
    #[gpui_kit::test]
    fn a_drawing_that_is_too_heavy_says_so_and_is_not_asked_for_again(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let cx = cx.add_empty_window();
        let view = cx.update(|_, cx| cx.new(|cx| SvgViewer::new(SvgLayout::dock(), cx)));
        let blurs = r#"<feGaussianBlur stdDeviation="9"/>"#.repeat(900);
        let shapes = r##"<rect width="200" height="100" fill="#f00" filter="url(#f)"/>"##.repeat(400);
        let heavy = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"><filter id="f">{blurs}</filter>{shapes}</svg>"#);
        let draw = |cx: &mut VisualTestContext| {
            let shown = view.clone();
            cx.draw(point(px(0.0), px(0.0)), size(px(500.0), px(600.0)), move |_, _| shown.into_any_element());
            cx.run_until_parked();
        };
        cx.update(|_, cx| {
            view.update(cx, |v, cx| {
                v.set_source(Some(MediaSource::from_path(std::env::temp_dir().join("graft-heavy/mark.svg"))), cx);
                v.loaded(Svg::parse(heavy.into_bytes()), cx);
            })
        });
        draw(cx);
        // No media thread runs in a test: what one would answer comes from here.
        cx.update(|_, cx| {
            view.update(cx, |v, cx| {
                let area = v.area().expect("painted").0;
                let State::Ready(svg) = &v.state else {
                    panic!("not read");
                };
                let placed = v.view.placed(area, (svg.width, svg.height));
                let key = Key { placed, size: (area.0.round() as u32, area.1.round() as u32), background: v.background };
                let began = std::time::Instant::now();
                let drawn = compose(svg, placed, key.size, key.background, [0; 3]);
                assert!(began.elapsed().as_secs() < 5, "refused at once");
                v.rendering = true;
                v.on_event(Event::Frame { generation: v.generation, key, drawn }, cx);
                assert!(v.shown == Some(key) && !v.rendering, "not asked for again");
            })
        });
        draw(cx);
        cx.update(|_, cx| {
            let v = view.read(cx);
            let (text, role) = v.status().unwrap();
            assert!(text.contains("too much work") && role == tk::ColorRole::Error, "{text}");
            assert!(v.picture.is_none());
        });
    }

    #[test]
    fn it_saves_the_file_itself_or_a_png_of_the_width_asked() {
        let svg = drawing();
        let dir = std::env::temp_dir().join(format!("graft-svg-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let copy = dir.join("copy.svg");
        save(&svg, SaveAs::Svg, None, &copy).unwrap();
        assert_eq!(Svg::load(&copy).unwrap().source, svg.source);
        let png = dir.join("drawing.png");
        save(&svg, SaveAs::Png(800), Background::Black.png(), &png).unwrap();
        let read = image::open(&png).unwrap().into_rgba8();
        assert_eq!(read.dimensions(), (800, 400));
        assert_eq!(read.get_pixel(700, 200).0, [0, 0, 0, 255]);
        save(&svg, SaveAs::Png(0), None, &png).unwrap();
        assert_eq!(image::open(&png).unwrap().into_rgba8().get_pixel(150, 50).0[3], 0, "transparent without a colour");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
