//! Scopes over the viewer image: a histogram, a waveform, a vectorscope and a
//! pixel readout under the pointer. The analysis samples the decoded pixels once per image (a stride keeps
//! large images cheap), draws each scope into a small RGBA picture, and the overlay shows the pictures in a
//! panel in the corner of the pane. The toggles are session state shared by every viewer pane, like the guides.

use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
};

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use image::{Rgba, RgbaImage};

use super::item::render_image;
use super::overlay::{self, OverlayCtx};
use super::panel::OutputsPanel;
use super::ui::menu_button;
use crate::popup::Item;
use crate::theme::{self, StyledExt};

/// Pixels the analysis looks at, at most; larger images are sampled with a stride.
const SAMPLE_BUDGET: f32 = 2_000_000.0;
/// Waveform columns and rows (levels are paired), histogram height, vectorscope side.
const WAVE_COLS: usize = 256;
const WAVE_ROWS: usize = 128;
const HIST_ROWS: u32 = 96;
const VECTOR_SIDE: u32 = 128;
/// Backdrop of every scope picture and its graticule.
const BACKDROP: [u8; 4] = [18, 18, 20, 255];
const GRATICULE: [u8; 4] = [48, 48, 54, 255];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Scopes {
    pub histogram: bool,
    pub waveform: bool,
    pub vectorscope: bool,
    pub readout: bool,
}

impl Scopes {
    pub fn any(&self) -> bool {
        self.histogram || self.waveform || self.vectorscope || self.readout
    }

    fn pictures(&self) -> bool {
        self.histogram || self.waveform || self.vectorscope
    }
}

static STATE: Mutex<Scopes> = Mutex::new(Scopes {
    histogram: false,
    waveform: false,
    vectorscope: false,
    readout: false,
});

pub fn get() -> Scopes {
    *STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether something of the scopes is drawn where the pointer is: the others are of the whole picture.
pub(super) fn follows_pointer() -> bool {
    overlay::shown() && get().readout
}

#[cfg(test)]
pub(super) fn set(scopes: Scopes) {
    update(|s| *s = scopes);
}

fn update(f: impl FnOnce(&mut Scopes)) {
    f(&mut STATE.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The three scope pictures of one image and the clipping shares.
pub struct Analysis {
    pub histogram: RgbaImage,
    pub waveform: RgbaImage,
    pub vectorscope: RgbaImage,
    /// Share of sampled pixels with a channel at 0 and at 255, in percent.
    pub shadows_clipped: f32,
    pub highlights_clipped: f32,
}

fn put(img: &mut RgbaImage, x: i64, y: i64, color: [u8; 4]) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, Rgba(color));
    }
}

fn brighten(img: &mut RgbaImage, x: u32, y: u32, add: [u8; 3]) {
    let p = img.get_pixel_mut(x, y);
    for c in 0..3 {
        p.0[c] = p.0[c].max(add[c]);
    }
}

/// BT.709 chroma of a colour in 0..1: (Cb, Cr), each -0.5..0.5.
fn chroma(r: f32, g: f32, b: f32) -> (f32, f32) {
    (
        -0.1146 * r - 0.3854 * g + 0.5 * b,
        0.5 * r - 0.4542 * g - 0.0458 * b,
    )
}

fn vector_xy(cb: f32, cr: f32) -> (f32, f32) {
    let top = (VECTOR_SIDE - 1) as f32;
    ((cb + 0.5) * top, (0.5 - cr) * top)
}

fn vector_graticule() -> RgbaImage {
    let mut img = RgbaImage::from_pixel(VECTOR_SIDE, VECTOR_SIDE, Rgba(BACKDROP));
    let mid = (VECTOR_SIDE - 1) as f32 / 2.0;
    for n in 0..VECTOR_SIDE as i64 {
        put(&mut img, n, mid as i64, GRATICULE);
        put(&mut img, mid as i64, n, GRATICULE);
    }
    for radius in [mid, mid * 0.5] {
        for step in 0..720 {
            let a = (step as f32 / 720.0) * std::f32::consts::TAU;
            put(
                &mut img,
                (mid + radius * a.cos()).round() as i64,
                (mid - radius * a.sin()).round() as i64,
                GRATICULE,
            );
        }
    }
    // The skin-tone line, 123 degrees from the +Cb axis.
    let skin = 123.0_f32.to_radians();
    for step in 0..(mid as i64) {
        let d = step as f32;
        put(
            &mut img,
            (mid + d * skin.cos()).round() as i64,
            (mid - d * skin.sin()).round() as i64,
            [120, 90, 60, 255],
        );
    }
    // Targets for 75 % colour bars.
    for (r, g, b) in [
        (0.75, 0.0, 0.0),
        (0.75, 0.75, 0.0),
        (0.0, 0.75, 0.0),
        (0.0, 0.75, 0.75),
        (0.0, 0.0, 0.75),
        (0.75, 0.0, 0.75),
    ] {
        let (cb, cr) = chroma(r, g, b);
        let (cx, cy) = vector_xy(cb, cr);
        let ink = [
            (r * 300.0).min(255.0) as u8,
            (g * 300.0).min(255.0) as u8,
            (b * 300.0).min(255.0) as u8,
            255,
        ];
        for d in -2..=2i64 {
            for (x, y) in [(d, -2), (d, 2), (-2, d), (2, d)] {
                put(&mut img, cx.round() as i64 + x, cy.round() as i64 + y, ink);
            }
        }
    }
    img
}

/// Analyse one image: sample its pixels and draw the three scopes.
pub fn analyse(source: &RgbaImage) -> Analysis {
    let (w, h) = source.dimensions();
    let step = (((w as f32) * (h as f32) / SAMPLE_BUDGET)
        .sqrt()
        .ceil()
        .max(1.0)) as usize;
    let mut bins = [[0u32; 256]; 3];
    let mut wave = vec![0f32; 3 * WAVE_ROWS * WAVE_COLS];
    let mut column_samples = vec![0u32; WAVE_COLS];
    let mut chroma_counts = vec![0u32; (VECTOR_SIDE * VECTOR_SIDE) as usize];
    let (mut total, mut dark, mut bright) = (0u32, 0u32, 0u32);
    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let p = source.get_pixel(x as u32, y as u32).0;
            if p[3] == 0 {
                continue;
            }
            total += 1;
            let col = x * WAVE_COLS / w.max(1) as usize;
            column_samples[col] += 1;
            for c in 0..3 {
                bins[c][p[c] as usize] += 1;
                wave[(c * WAVE_ROWS + (p[c] as usize >> 1)) * WAVE_COLS + col] += 1.0;
            }
            if p[..3].contains(&0) {
                dark += 1;
            }
            if p[..3].contains(&255) {
                bright += 1;
            }
            let (cb, cr) = chroma(
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
            );
            let (vx, vy) = vector_xy(cb, cr);
            chroma_counts[vy.round() as usize * VECTOR_SIDE as usize + vx.round() as usize] += 1;
        }
    }

    // Histogram: the two end bins are left out of the scale, they hold the clipped pixels.
    let peak = bins
        .iter()
        .flat_map(|b| b[1..255].iter())
        .copied()
        .max()
        .unwrap_or(0)
        .max(1) as f32;
    let mut histogram = RgbaImage::from_pixel(256, HIST_ROWS, Rgba(BACKDROP));
    for x in 0..256usize {
        for (c, bin) in bins.iter().enumerate().take(3) {
            let height = ((bin[x] as f32 / peak).min(1.0).sqrt() * HIST_ROWS as f32).round() as u32;
            for row in 0..height {
                let p = histogram.get_pixel_mut(x as u32, HIST_ROWS - 1 - row);
                p.0[c] = 230;
            }
        }
    }

    // Waveform: how much of each column sits at each level, per channel, added.
    let mut waveform = RgbaImage::from_pixel(WAVE_COLS as u32, WAVE_ROWS as u32, Rgba(BACKDROP));
    for q in 0..5 {
        let y = (WAVE_ROWS - 1) - (q * (WAVE_ROWS - 1) / 4);
        for x in 0..WAVE_COLS {
            put(&mut waveform, x as i64, y as i64, GRATICULE);
        }
    }
    for row in 0..WAVE_ROWS {
        for col in 0..WAVE_COLS {
            let samples = column_samples[col].max(1) as f32;
            let mut add = [0u8; 3];
            for c in 0..3 {
                let share = wave[(c * WAVE_ROWS + row) * WAVE_COLS + col] / samples;
                add[c] = ((share * 40.0).min(1.0).sqrt() * 255.0) as u8;
            }
            if add != [0, 0, 0] {
                brighten(&mut waveform, col as u32, (WAVE_ROWS - 1 - row) as u32, add);
            }
        }
    }

    // Vectorscope: a density plot on the chroma plane.
    let mut vectorscope = vector_graticule();
    let densest = (*chroma_counts.iter().max().unwrap_or(&1)).max(1) as f32;
    for (n, count) in chroma_counts.iter().enumerate() {
        if *count > 0 {
            let v = ((*count as f32).ln_1p() / densest.ln_1p()).clamp(0.0, 1.0);
            brighten(
                &mut vectorscope,
                n as u32 % VECTOR_SIDE,
                n as u32 / VECTOR_SIDE,
                [
                    (60.0 + 120.0 * v) as u8,
                    (110.0 + 145.0 * v) as u8,
                    (80.0 + 110.0 * v) as u8,
                ],
            );
        }
    }

    let share = |n: u32| {
        if total == 0 {
            0.0
        } else {
            n as f32 * 100.0 / total as f32
        }
    };
    Analysis {
        histogram,
        waveform,
        vectorscope,
        shadows_clipped: share(dark),
        highlights_clipped: share(bright),
    }
}

struct Cached {
    /// Held so the pointer below stays unique to this image.
    source: Arc<RgbaImage>,
    histogram: Arc<RenderImage>,
    waveform: Arc<RenderImage>,
    vectorscope: Arc<RenderImage>,
    shadows_clipped: f32,
    highlights_clipped: f32,
}

thread_local! {
    static CACHE: RefCell<Option<Cached>> = const { RefCell::new(None) };
}

/// The analysis of `source`, computed again only when the image changes.
fn cached<R>(source: &Arc<RgbaImage>, read: impl FnOnce(&Cached) -> R) -> R {
    CACHE.with(|slot| {
        let mut slot = slot.borrow_mut();
        if !slot
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(&c.source, source))
        {
            let a = analyse(source);
            *slot = Some(Cached {
                source: source.clone(),
                histogram: render_image(&a.histogram),
                waveform: render_image(&a.waveform),
                vectorscope: render_image(&a.vectorscope),
                shadows_clipped: a.shadows_clipped,
                highlights_clipped: a.highlights_clipped,
            });
        }
        read(slot.as_ref().expect("filled above"))
    })
}

fn titled(
    title: &str,
    note: Option<String>,
    picture: Arc<RenderImage>,
    width: Pixels,
    height: Pixels,
) -> Div {
    // A picture shrunk to fit a small pane has room for its title only.
    let note = note.filter(|_| width >= theme::px_size(tk::Size::ViewerLabelColumn));
    let head = div()
        .flex()
        .justify_between()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .whitespace_nowrap()
        .child(
            div()
                .flex_none()
                .debug_selector(|| format!("scope-{title}"))
                .child(title.to_owned()),
        )
        .children(note.map(|n| div().flex_none().child(n)));
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        // As wide as the title when the picture is narrower: a name is never cut short.
        .flex_none()
        .min_w(width)
        .child(head)
        .child(img(picture).w(width).h(height).object_fit(ObjectFit::Fill))
}

/// Picture width over height of each scope, in the panel's order.
const HIST_ASPECT: f32 = 256.0 / HIST_ROWS as f32;
const WAVE_ASPECT: f32 = WAVE_COLS as f32 / WAVE_ROWS as f32;
const VECTOR_ASPECT: f32 = 1.0;
/// Share of the pane the scope panel may take: along its stacking direction, and across it.
const PANEL_ALONG: f32 = 0.7;
const PANEL_ACROSS: f32 = 0.45;

/// Picture heights (logical px) for the enabled scopes so the panel fits the pane: stacked in a row
/// when the pane is wide, in a column when it is tall, shrunk until every scope fits. `aspects` is
/// width over height per scope; `reserve` is the height kept free under the panel (the readout).
fn panel_sizes(bounds: Bounds<Pixels>, aspects: &[f32], reserve: f32) -> (bool, Vec<f32>) {
    let base = f32::from(theme::px_size(tk::Size::ViewerLabelColumn)) * 1.5;
    // Unmeasured pane: the design size, one column.
    let (w, h) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    let nominal: Vec<f32> = aspects.iter().map(|a| (base / a).min(base * 0.6)).collect();
    if w < 1.0 || h < 1.0 || aspects.is_empty() {
        return (false, nominal);
    }
    let pad = f32::from(theme::px_space(tk::Space::S));
    let gap = pad;
    let title =
        f32::from(theme::px_size(tk::Size::Icon)) + f32::from(theme::px_space(tk::Space::Xxs));
    let n = aspects.len() as f32;
    let (avail_w, avail_h) = ((w - pad * 4.0).max(1.0), (h - pad * 4.0 - reserve).max(1.0));
    let row = w > h * 1.3;
    let scale = if row {
        // Widths add up along the row; the tallest picture plus its title is the height.
        let along = (avail_w * PANEL_ALONG - gap * (n - 1.0)).max(1.0);
        let widths: f32 = nominal.iter().zip(aspects).map(|(h, a)| h * a).sum();
        let tallest = nominal.iter().copied().fold(0.0, f32::max);
        (along / widths).min((avail_h * PANEL_ACROSS - title).max(1.0) / tallest)
    } else {
        let along = (avail_h - (title + gap) * n).max(1.0);
        let heights: f32 = nominal.iter().sum();
        let widest = nominal
            .iter()
            .zip(aspects)
            .map(|(h, a)| h * a)
            .fold(0.0, f32::max);
        (along / heights).min(avail_w * PANEL_ACROSS / widest)
    };
    (row, nominal.iter().map(|h| h * scale.min(1.0)).collect())
}

fn readout(ctx: &OverlayCtx) -> Option<Div> {
    let at = ctx.hover.filter(|at| ctx.bounds.contains(at))?;
    let (x, y) = ctx.xform.to_image(at, ctx.bounds, ctx.dims);
    if x < 0.0 || y < 0.0 || x >= ctx.dims.0 as f32 || y >= ctx.dims.1 as f32 {
        return None;
    }
    // Until the whole file is read there are fewer pixels than it has.
    let (w, h) = ctx.rgba.dimensions();
    let within = |at: f32, side: u32, have: u32| ((at / side as f32 * have as f32) as u32).min(have - 1);
    let p = ctx.rgba.get_pixel(within(x, ctx.dims.0, w), within(y, ctx.dims.1, h)).0;
    let luma = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0 * 100.0;
    // One short text per group, so a narrow panel wraps between them.
    let mut facts = vec![
        format!("x {}  y {}", x as u32, y as u32),
        format!("R {}  G {}  B {}", p[0], p[1], p[2]),
    ];
    if p[3] != 255 {
        facts.push(format!("A {}", p[3]));
    }
    facts.push(format!("#{:02x}{:02x}{:02x}", p[0], p[1], p[2]));
    facts.push(format!("Y {luma:.0} %"));
    Some(
        div()
            .absolute()
            .left(theme::px_space(tk::Space::S))
            .bottom(theme::px_space(tk::Space::S))
            .max_w(ctx.bounds.size.width - theme::px_space(tk::Space::S) * 2.0)
            .flex()
            .flex_wrap()
            .items_center()
            .gap_x(theme::px_space(tk::Space::M))
            .gap_y(theme::px_space(tk::Space::Xxs))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Value)
            .child(
                div()
                    .size(theme::px_size(tk::Size::Icon))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    // A dark colour would be lost on the chip.
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Muted))
                    .bg(gpui_kit::rgb(
                        ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32,
                    )),
            )
            .children(facts.into_iter().map(|f| div().flex_none().child(f))),
    )
}

pub fn overlay(ctx: &OverlayCtx, _cx: &mut App) -> Option<AnyElement> {
    let s = get();
    if !overlay::shown() || !s.any() {
        return None;
    }
    let mut root = div().absolute().top_0().left_0().size_full();
    if s.pictures() {
        let aspects: Vec<f32> = [
            (s.histogram, HIST_ASPECT),
            (s.waveform, WAVE_ASPECT),
            (s.vectorscope, VECTOR_ASPECT),
        ]
        .into_iter()
        .filter_map(|(on, a)| on.then_some(a))
        .collect();
        // The readout sits under the panel, never on it.
        let reserve = if s.readout {
            f32::from(theme::px_size(tk::Size::NodeControl)) * 2.0
        } else {
            0.0
        };
        let (row, heights) = panel_sizes(ctx.bounds, &aspects, reserve);
        let mut sizes = heights
            .into_iter()
            .zip(aspects.iter().copied())
            .map(|(h, a)| (px(h * a), px(h)));
        let mut parts: Vec<Div> = Vec::new();
        let panel = div()
            .absolute()
            .top(theme::px_space(tk::Space::S))
            .right(theme::px_space(tk::Space::S))
            .flex()
            .debug_selector(|| "scopes".into())
            .when(!row, |d| d.flex_col())
            // Titles wider than their pictures can make a row wider than the pane: it wraps then.
            .when(row, |d| d.flex_wrap())
            .when(ctx.bounds.size.width >= px(1.0), |d| {
                d.max_w(ctx.bounds.size.width - theme::px_space(tk::Space::S) * 2.0)
            })
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised));
        cached(&ctx.rgba, |c| {
            if s.histogram
                && let Some((w, h)) = sizes.next()
            {
                let note = format!(
                    "clip {:.1} / {:.1} %",
                    c.shadows_clipped, c.highlights_clipped
                );
                parts.push(titled("Histogram", Some(note), c.histogram.clone(), w, h));
            }
            if s.waveform
                && let Some((w, h)) = sizes.next()
            {
                parts.push(titled("Waveform", None, c.waveform.clone(), w, h));
            }
            if s.vectorscope
                && let Some((w, h)) = sizes.next()
            {
                parts.push(titled("Vectorscope", None, c.vectorscope.clone(), w, h));
            }
        });
        root = root.child(panel.children(parts));
    }
    if s.readout
        && let Some(r) = readout(ctx)
    {
        root = root.child(r);
    }
    Some(root.into_any_element())
}

/// The Scopes button of the row over the view: lit while a scope is on, its menu holds the choices.
pub fn button(cx: &mut Context<OutputsPanel>) -> Stateful<Div> {
    let me = cx.entity();
    menu_button("scopes", "Scopes", get().any(), move || items(&me))
}

fn items(panel: &Entity<OutputsPanel>) -> Vec<Item> {
    let item = |label: &'static str, on: fn(&Scopes) -> bool, flip: fn(&mut Scopes)| {
        let panel = panel.clone();
        Item::toggle(
            label,
            move || on(&get()),
            move |_, cx| {
                update(flip);
                panel.update(cx, |_, cx| cx.notify());
            },
        )
    };
    vec![
        item("Histogram", |s| s.histogram, |s| s.histogram = !s.histogram),
        item("Waveform", |s| s.waveform, |s| s.waveform = !s.waveform),
        item(
            "Vectorscope",
            |s| s.vectorscope,
            |s| s.vectorscope = !s.vectorscope,
        ),
        item("Pixel Readout", |s| s.readout, |s| s.readout = !s.readout),
    ]
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{Arc, OverlayCtx, RgbaImage, overlay, update};
    use gpui_kit::{
        Bounds, IntoElement as _, ParentElement as _, Pixels, Styled as _, TestAppContext, div,
        point, px, size,
    };

    /// Every title is drawn in full, and inside the pane, however small the viewer is.
    #[gpui_kit::test]
    fn titles_are_whole_in_a_small_viewer(cx: &mut TestAppContext) {
        let _alone = crate::viewer::overlay::ONE_TEST.lock().unwrap_or_else(|e| e.into_inner());
        const TITLES: [&str; 3] = ["scope-Histogram", "scope-Waveform", "scope-Vectorscope"];
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        update(|s| (s.histogram, s.waveform, s.vectorscope) = (true, true, true));
        super::overlay::show(true);
        let cx = cx.add_empty_window();
        let rgba = Arc::new(RgbaImage::new(16, 9));
        let mut widths = |w: f32, h: f32| -> Vec<Pixels> {
            let pane = Bounds::new(point(px(0.0), px(0.0)), size(px(w), px(h)));
            let ctx = OverlayCtx {
                dims: (16, 9),
                xform: Default::default(),
                rgba: rgba.clone(),
                bounds: pane,
                hover: None,
            };
            cx.draw(pane.origin, pane.size, move |_, cx| {
                let scopes = overlay(&ctx, cx).expect("the scopes are on");
                div().relative().size_full().child(scopes).into_any_element()
            });
            let panel = cx.debug_bounds("scopes").expect("the panel");
            assert!(panel.left() >= px(0.0), "{w} x {h}: the panel starts at {panel:?}");
            TITLES
                .iter()
                .map(|t| {
                    let title = cx.debug_bounds(t).expect("a title");
                    assert!(
                        title.left() >= panel.left() && title.right() <= panel.right(),
                        "{w} x {h}: {t} at {title:?} leaves the panel {panel:?}"
                    );
                    title.size.width
                })
                .collect()
        };
        let whole = widths(1600.0, 1000.0);
        for (w, h) in [(900.0, 500.0), (420.0, 240.0), (300.0, 180.0), (240.0, 420.0)] {
            assert_eq!(widths(w, h), whole, "titles cut short at {w} x {h}");
        }
        update(|s| *s = Default::default());
        super::overlay::show(false);
    }
}
