//! The image surface: paints one or two images fitted into a rectangle with zoom and pan, a wipe
//! divider, an overlay (difference tint, mask) and a brush ring, and turns pointer input into
//! [`PointerEvent`]s for the panel. Everything is sized in logical px from tokens; image pixels map to
//! the screen through [`Xform`] only.

use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, rc::Rc};

use super::mask::{SQUARE, Square};
use super::pixels::{Picture, paint_tile};
use crate::theme;

/// Zoom is relative to "fit": 1.0 shows the whole image in the surface.
const ZOOM_MIN: f32 = 0.1;
const ZOOM_MAX: f32 = 64.0;
/// One wheel notch.
const WHEEL_STEP: f32 = 1.15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xform {
    pub zoom: f32,
    /// Offset of the image centre from the surface centre, logical px.
    pub pan: (f32, f32),
}

impl Default for Xform {
    fn default() -> Self {
        Xform { zoom: 1.0, pan: (0.0, 0.0) }
    }
}

impl Xform {
    /// Scale that fits `image` into `bounds`.
    pub fn fit_scale(bounds: Bounds<Pixels>, image: (u32, u32)) -> f32 {
        let (bw, bh) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
        (bw / image.0.max(1) as f32).min(bh / image.1.max(1) as f32).max(f32::EPSILON)
    }

    /// Where the image lands in `bounds`.
    pub fn rect(&self, bounds: Bounds<Pixels>, image: (u32, u32)) -> Bounds<Pixels> {
        let scale = Self::fit_scale(bounds, image) * self.zoom;
        let (w, h) = (image.0 as f32 * scale, image.1 as f32 * scale);
        let centre = bounds.center();
        Bounds {
            origin: point(centre.x + px(self.pan.0 - w / 2.0), centre.y + px(self.pan.1 - h / 2.0)),
            size: size(px(w), px(h)),
        }
    }

    /// Zoom by `factor` keeping the image point under `at` fixed.
    pub fn zoom_about(&mut self, at: Point<Pixels>, factor: f32, bounds: Bounds<Pixels>) {
        let zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        let ratio = zoom / self.zoom;
        let centre = bounds.center();
        let (dx, dy) = (f32::from(at.x - centre.x), f32::from(at.y - centre.y));
        self.pan = (dx - (dx - self.pan.0) * ratio, dy - (dy - self.pan.1) * ratio);
        self.zoom = zoom;
    }

    /// One image pixel per logical pixel, centred.
    pub fn actual(bounds: Bounds<Pixels>, image: (u32, u32)) -> Xform {
        Xform { zoom: (1.0 / Self::fit_scale(bounds, image)).clamp(ZOOM_MIN, ZOOM_MAX), pan: (0.0, 0.0) }
    }

    /// Image pixel under a screen point (may lie outside the image).
    pub fn to_image(&self, at: Point<Pixels>, bounds: Bounds<Pixels>, image: (u32, u32)) -> (f32, f32) {
        let rect = self.rect(bounds, image);
        let k = image.0 as f32 / f32::from(rect.size.width).max(f32::EPSILON);
        (f32::from(at.x - rect.origin.x) * k, f32::from(at.y - rect.origin.y) * k)
    }

    pub fn wheel(&mut self, at: Point<Pixels>, notches: f32, bounds: Bounds<Pixels>) {
        self.zoom_about(at, WHEEL_STEP.powf(notches), bounds);
    }
}

/// Which part of a layer is drawn, as a fraction of the surface width (the wipe divider).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Clip {
    Full,
    LeftOf(f32),
    RightOf(f32),
}

pub struct Layer {
    pub picture: Picture,
    pub clip: Clip,
    /// The layer's width and height as shares of the first one's, from their common top left corner.
    pub share: (f32, f32),
}

/// The mask where it shows, in squares at the size they are drawn with.
pub struct Tint {
    pub size: (u32, u32),
    pub squares: Vec<Square>,
    /// Some squares are still to come.
    pub more: bool,
}

pub struct SurfacePaint {
    /// Size of the first layer: it fills the rectangle the view gives it, and every other lies on it by its share.
    pub dims: (u32, u32),
    pub layers: Vec<Layer>,
    /// The tinted mask drawn over the layers.
    pub overlay: Option<Tint>,
    /// Draw a checkerboard under images with transparency.
    pub checker: bool,
    pub xform: Xform,
    /// Wipe divider position, fraction of the surface width.
    pub divider: Option<f32>,
    /// Brush ring: centre in window coordinates and its radius in screen px.
    pub brush: Option<(Point<Pixels>, f32)>,
    pub cursor: CursorStyle,
    /// Receives the surface bounds on every paint (the panel needs them for "fit" and "1:1").
    pub sink: Option<Rc<Cell<Bounds<Pixels>>>>,
}

#[derive(Clone, Copy, Debug)]
pub enum PointerEvent {
    /// `clicks`: which press of a row of quick ones this is; `keys`: Ctrl, Shift or the like is held.
    Down { button: MouseButton, at: Point<Pixels>, clicks: usize, keys: bool },
    Move { at: Point<Pixels> },
    Up { at: Point<Pixels> },
    /// Wheel notches (positive = zoom in).
    Wheel { at: Point<Pixels>, notches: f32 },
}

pub type PointerHandler = Rc<dyn Fn(PointerEvent, Bounds<Pixels>, &mut Window, &mut App)>;

fn quad_fill(window: &mut Window, bounds: Bounds<Pixels>, color: Hsla) {
    window.paint_quad(fill(bounds, color));
}

fn paint_checker(window: &mut Window, rect: Bounds<Pixels>, visible: Bounds<Pixels>) {
    let tile = theme::px_size(tk::Size::NodeGrid);
    quad_fill(window, visible, theme::color(tk::ColorRole::ViewerCheckerDark));
    let light = theme::color(tk::ColorRole::ViewerCheckerLight);
    for square in checker_squares(rect, visible, tile) {
        let cell = square.intersect(&visible);
        if cell.size.width > px(0.0) && cell.size.height > px(0.0) {
            quad_fill(window, cell, light);
        }
    }
}

/// The light squares that reach into `visible`, on the board that begins at the corner of the picture at `rect`. Those
/// before it are passed over, not walked: far zoomed in, the picture begins far outside the window.
fn checker_squares(rect: Bounds<Pixels>, visible: Bounds<Pixels>, tile: Pixels) -> Vec<Bounds<Pixels>> {
    let mut squares = Vec::new();
    // How many whole steps of `step` lie between `from` and `to`.
    let skip = |from: Pixels, to: Pixels, step: Pixels| (f32::from(to - from) / f32::from(step)).floor().max(0.0);
    let mut row = skip(rect.origin.y, visible.origin.y, tile) as u32;
    let mut y = rect.origin.y + tile * row as f32;
    while y < visible.bottom() {
        let first = rect.origin.x + if row.is_multiple_of(2) { tile } else { px(0.0) };
        let mut x = first + tile * 2.0 * skip(first, visible.origin.x, tile * 2.0);
        while x < visible.right() {
            squares.push(Bounds { origin: point(x, y), size: size(tile, tile) });
            x += tile * 2.0;
        }
        y += tile;
        row += 1;
    }
    squares
}

fn clip_bounds(clip: Clip, surface: Bounds<Pixels>) -> Bounds<Pixels> {
    let (x0, x1) = match clip {
        Clip::Full => (0.0, 1.0),
        Clip::LeftOf(f) => (0.0, f),
        Clip::RightOf(f) => (f, 1.0),
    };
    let w = surface.size.width;
    Bounds { origin: point(surface.origin.x + w * x0.clamp(0.0, 1.0), surface.origin.y), size: size(w * (x1 - x0).clamp(0.0, 1.0), surface.size.height) }
}

fn paint_surface(spec: &SurfacePaint, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
    quad_fill(window, bounds, theme::color(tk::ColorRole::SurfaceSunken));
    let rect = spec.xform.rect(bounds, spec.dims);
    let visible = rect.intersect(&bounds);
    let empty = |b: &Bounds<Pixels>| b.size.width <= px(0.0) || b.size.height <= px(0.0);
    if spec.checker && !empty(&visible) {
        paint_checker(window, rect, visible);
    }
    for layer in &spec.layers {
        let rect = Bounds { size: size(rect.size.width * layer.share.0, rect.size.height * layer.share.1), ..rect };
        let region = clip_bounds(layer.clip, bounds).intersect(&rect);
        if empty(&region) {
            continue;
        }
        layer.picture.paint(rect, region, window, cx);
    }
    if let Some(overlay) = &spec.overlay
        && !empty(&visible)
    {
        for square in &overlay.squares {
            paint_tile(&square.image, square.at, SQUARE, overlay.size, rect, visible, window);
        }
        if overlay.more {
            window.request_animation_frame();
        }
    }
    if let Some(divider) = spec.divider {
        let edge = theme::px_size(tk::Size::SelectionEdge);
        let x = bounds.origin.x + bounds.size.width * divider.clamp(0.0, 1.0);
        let line = Bounds { origin: point(x - edge / 2.0, bounds.origin.y), size: size(edge, bounds.size.height) };
        quad_fill(window, line, theme::color(tk::ColorRole::Accent));
        let knob = theme::px_size(tk::Size::Icon);
        let handle = Bounds { origin: point(x - knob / 2.0, bounds.center().y - knob / 2.0), size: size(knob, knob) };
        window.paint_quad(quad(handle, Corners::all(knob), theme::color(tk::ColorRole::Accent), Edges::all(theme::px_size(tk::Size::Hairline)), theme::color(tk::ColorRole::Foreground), BorderStyle::Solid));
    }
    if let Some((centre, radius)) = spec.brush {
        let r = px(radius.max(1.0));
        let ring = Bounds { origin: point(centre.x - r, centre.y - r), size: size(r * 2.0, r * 2.0) };
        window.paint_quad(quad(
            ring,
            Corners::all(r),
            gpui_kit::transparent_black(),
            Edges::all(theme::px_size(tk::Size::Hairline)),
            theme::color(tk::ColorRole::Foreground),
            BorderStyle::Solid,
        ));
    }
}

/// The canvas element for `spec`; pointer input goes to `handler` with the surface bounds.
pub fn surface(spec: SurfacePaint, handler: PointerHandler) -> Canvas<Hitbox> {
    canvas(
        |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
        move |bounds, hitbox, window, cx| {
            if let Some(sink) = &spec.sink {
                // What is drawn from the size (the zoom in percent) follows in the next frame.
                if sink.replace(bounds).size != bounds.size {
                    window.request_animation_frame();
                }
            }
            paint_surface(&spec, bounds, window, cx);
            window.set_cursor_style(spec.cursor, &hitbox);
            let (h, hb) = (handler.clone(), hitbox.clone());
            window.on_mouse_event(move |e: &MouseDownEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble && hb.is_hovered(window) {
                    let event = PointerEvent::Down { button: e.button, at: e.position, clicks: e.click_count, keys: e.modifiers.modified() };
                    h(event, bounds, window, cx);
                }
            });
            let (h, hb) = (handler.clone(), hitbox.clone());
            window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble && (hb.is_hovered(window) || e.dragging()) {
                    h(PointerEvent::Move { at: e.position }, bounds, window, cx);
                }
            });
            let h = handler.clone();
            window.on_mouse_event(move |e: &MouseUpEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble {
                    h(PointerEvent::Up { at: e.position }, bounds, window, cx);
                }
            });
            let (h, hb) = (handler, hitbox);
            window.on_mouse_event(move |e: &ScrollEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble && hb.should_handle_scroll(window) {
                    let line = window.line_height();
                    let notches = match e.delta {
                        ScrollDelta::Lines(d) => d.y,
                        ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(line),
                    };
                    h(PointerEvent::Wheel { at: e.position, notches }, bounds, window, cx);
                }
            });
        },
    )
}

#[cfg(test)]
mod tests {
    use super::checker_squares;
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn area(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds { origin: point(px(x), px(y)), size: size(px(w), px(h)) }
    }

    /// What of the walked squares shows.
    fn shows(squares: &[Bounds<Pixels>], visible: Bounds<Pixels>) -> Vec<Bounds<Pixels>> {
        squares.iter().map(|s| s.intersect(&visible)).filter(|c| c.size.width > px(0.0) && c.size.height > px(0.0)).collect()
    }

    /// The squares as counted from the picture's corner, every one of them: what is to show.
    fn all(rect: Bounds<Pixels>, visible: Bounds<Pixels>, tile: f32) -> Vec<Bounds<Pixels>> {
        let (x0, y0) = (f32::from(rect.origin.x), f32::from(rect.origin.y));
        let (right, bottom) = (f32::from(visible.right()), f32::from(visible.bottom()));
        let mut out = Vec::new();
        let (mut row, mut y) = (0, y0);
        while y < bottom {
            let mut x = x0 + if row % 2 == 0 { tile } else { 0.0 };
            while x < right {
                out.push(area(x, y, tile, tile));
                x += tile * 2.0;
            }
            y += tile;
            row += 1;
        }
        shows(&out, visible)
    }

    /// Far in, only the squares in the window are walked, and they are the same ones.
    #[test]
    fn only_the_squares_in_sight_are_walked() {
        let visible = area(100.0, 50.0, 1000.0, 700.0);
        // The whole picture in sight, and 64 times that far in.
        for rect in [area(100.0, 50.0, 1000.0, 700.0), area(-31_000.0, -22_000.0, 64_000.0, 44_800.0), area(-31_008.0, -22_024.0, 64_000.0, 44_800.0), area(400.0, 200.0, 100.0, 60.0)] {
            let seen = rect.intersect(&visible);
            let walked = checker_squares(rect, seen, px(16.0));
            assert_eq!(shows(&walked, seen), all(rect, seen, 16.0), "{rect:?}");
            let most = (f32::from(seen.size.width) / 16.0 + 3.0) * (f32::from(seen.size.height) / 16.0 + 3.0) / 2.0;
            assert!((walked.len() as f32) <= most, "{} squares walked for {rect:?}, {most} are enough", walked.len());
        }
    }
}
