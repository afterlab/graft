//! Frame guides over the viewer image: aspect mattes, title and action safe
//! areas, centre cross, thirds, and vertical-video UI zones. The settings are session state shared by
//! every viewer pane; the overlay paints straight onto the image rectangle, so guides follow zoom and pan.

use std::sync::Mutex;

use gpui_kit::*;
use graft_tokens as tk;

use super::overlay::{self, OverlayCtx};
use super::panel::OutputsPanel;
use super::ui::menu_button;
use crate::popup::{self, Item};
use crate::theme;

/// Aspect mattes: the label and width / height.
const ASPECTS: &[(&str, f32)] = &[
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("1:1", 1.0),
    ("4:3", 4.0 / 3.0),
    ("4:5", 4.0 / 5.0),
    ("1.85:1", 1.85),
    ("2.39:1", 2.39),
];

/// Vertical-video UI zones: approximate margins (top, bottom, left, right) as fractions of the frame
/// that platform interface elements tend to cover. They are guides, not a specification.
const ZONES: &[(&str, [f32; 4])] = &[
    ("Reels", [0.12, 0.22, 0.05, 0.12]),
    ("TikTok", [0.10, 0.24, 0.05, 0.14]),
    ("Shorts", [0.09, 0.20, 0.05, 0.13]),
];

/// Safe areas, as the fraction of the frame kept inside (SMPTE: action 93 %, title 90 %).
const ACTION_SAFE: f32 = 0.93;
const TITLE_SAFE: f32 = 0.90;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Guides {
    pub aspect: Option<usize>,
    pub zone: Option<usize>,
    pub action_safe: bool,
    pub title_safe: bool,
    pub centre: bool,
    pub thirds: bool,
}

impl Guides {
    pub fn any(&self) -> bool {
        self.aspect.is_some()
            || self.zone.is_some()
            || self.action_safe
            || self.title_safe
            || self.centre
            || self.thirds
    }
}

static STATE: Mutex<Guides> = Mutex::new(Guides {
    aspect: None,
    zone: None,
    action_safe: false,
    title_safe: false,
    centre: false,
    thirds: false,
});

pub fn get() -> Guides {
    *STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn update(f: impl FnOnce(&mut Guides)) {
    f(&mut STATE.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The crop of a `w` x `h` frame at width / height ratio `ratio`, centred: (x, y, width, height).
pub fn matte(w: f32, h: f32, ratio: f32) -> (f32, f32, f32, f32) {
    let (cw, ch) = if w / h > ratio {
        (h * ratio, h)
    } else {
        (w, w / ratio)
    };
    ((w - cw) / 2.0, (h - ch) / 2.0, cw, ch)
}

/// The frame inset to `fraction` of its size, centred.
fn inset(r: Bounds<Pixels>, fraction: f32) -> Bounds<Pixels> {
    let (w, h) = (r.size.width * fraction, r.size.height * fraction);
    Bounds {
        origin: point(r.center().x - w / 2.0, r.center().y - h / 2.0),
        size: size(w, h),
    }
}

fn rect(x: Pixels, y: Pixels, w: Pixels, h: Pixels) -> Bounds<Pixels> {
    Bounds {
        origin: point(x, y),
        size: size(w.max(px(0.0)), h.max(px(0.0))),
    }
}

fn outline(window: &mut Window, r: Bounds<Pixels>, color: Hsla) {
    window.paint_quad(quad(
        r,
        Corners::default(),
        gpui_kit::transparent_black(),
        Edges::all(theme::px_size(tk::Size::Hairline)),
        color,
        BorderStyle::Solid,
    ));
}

fn line(window: &mut Window, r: Bounds<Pixels>, color: Hsla) {
    window.paint_quad(fill(r, color));
}

fn paint(
    g: Guides,
    dims: (u32, u32),
    xform: super::surface::Xform,
    bounds: Bounds<Pixels>,
    window: &mut Window,
) {
    let frame = xform.rect(bounds, dims).intersect(&bounds);
    let image = xform.rect(bounds, dims);
    if image.size.width <= px(1.0) || image.size.height <= px(1.0) {
        return;
    }
    let ink = theme::color(tk::ColorRole::Accent);
    let hair = theme::px_size(tk::Size::Hairline);
    let mut crop = image;
    if let Some((_, ratio)) = g.aspect.and_then(|n| ASPECTS.get(n)) {
        let (x, y, w, h) = matte(
            f32::from(image.size.width),
            f32::from(image.size.height),
            *ratio,
        );
        crop = rect(image.origin.x + px(x), image.origin.y + px(y), px(w), px(h));
        let mut shade = theme::color(tk::ColorRole::SurfaceSunken);
        shade.a = 0.75;
        let bands = [
            rect(
                image.origin.x,
                image.origin.y,
                image.size.width,
                crop.origin.y - image.origin.y,
            ),
            rect(
                image.origin.x,
                crop.bottom(),
                image.size.width,
                image.bottom() - crop.bottom(),
            ),
            rect(
                image.origin.x,
                crop.origin.y,
                crop.origin.x - image.origin.x,
                crop.size.height,
            ),
            rect(
                crop.right(),
                crop.origin.y,
                image.right() - crop.right(),
                crop.size.height,
            ),
        ];
        for band in bands {
            let band = band.intersect(&frame);
            if band.size.width > px(0.0) && band.size.height > px(0.0) {
                line(window, band, shade);
            }
        }
        outline(window, crop.intersect(&frame), ink);
    }
    if let Some(&(_, [top, bottom, left, right])) = g.zone.and_then(|n| ZONES.get(n)) {
        let mut tint = theme::color(tk::ColorRole::Warn);
        tint.a = 0.28;
        let zones = [
            rect(
                crop.origin.x,
                crop.origin.y,
                crop.size.width,
                crop.size.height * top,
            ),
            rect(
                crop.origin.x,
                crop.bottom() - crop.size.height * bottom,
                crop.size.width,
                crop.size.height * bottom,
            ),
            rect(
                crop.origin.x,
                crop.origin.y + crop.size.height * top,
                crop.size.width * left,
                crop.size.height * (1.0 - top - bottom),
            ),
            rect(
                crop.right() - crop.size.width * right,
                crop.origin.y + crop.size.height * top,
                crop.size.width * right,
                crop.size.height * (1.0 - top - bottom),
            ),
        ];
        for zone in zones {
            let zone = zone.intersect(&frame);
            if zone.size.width > px(0.0) && zone.size.height > px(0.0) {
                line(window, zone, tint);
            }
        }
    }
    if g.action_safe {
        outline(window, inset(crop, ACTION_SAFE).intersect(&frame), ink);
    }
    if g.title_safe {
        outline(window, inset(crop, TITLE_SAFE).intersect(&frame), ink);
    }
    if g.thirds {
        let mut faint = ink;
        faint.a = 0.7;
        for n in 1..3 {
            let f = n as f32 / 3.0;
            line(
                window,
                rect(
                    crop.origin.x + crop.size.width * f - hair / 2.0,
                    crop.origin.y,
                    hair,
                    crop.size.height,
                )
                .intersect(&frame),
                faint,
            );
            line(
                window,
                rect(
                    crop.origin.x,
                    crop.origin.y + crop.size.height * f - hair / 2.0,
                    crop.size.width,
                    hair,
                )
                .intersect(&frame),
                faint,
            );
        }
    }
    if g.centre {
        let c = crop.center();
        let arm = theme::px_size(tk::Size::Icon);
        line(
            window,
            rect(c.x - arm, c.y - hair / 2.0, arm * 2.0, hair).intersect(&frame),
            ink,
        );
        line(
            window,
            rect(c.x - hair / 2.0, c.y - arm, hair, arm * 2.0).intersect(&frame),
            ink,
        );
    }
}

pub fn overlay(ctx: &OverlayCtx, _cx: &mut App) -> Option<AnyElement> {
    let g = get();
    if !overlay::shown() || !g.any() {
        return None;
    }
    let (dims, xform) = (ctx.dims, ctx.xform);
    Some(
        canvas(
            |_, _, _| (),
            move |bounds, _, window, _| paint(g, dims, xform, bounds, window),
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full()
        .into_any_element(),
    )
}

/// The Guides button of the row over the view: lit while a guide is on, its menu holds the choices.
pub fn button(cx: &mut Context<OutputsPanel>) -> Stateful<Div> {
    let me = cx.entity();
    menu_button("guides", "Guides", get().any()).on_click(move |e, window, cx| {
        popup::open(items(&me), e.position(), window, cx);
    })
}

/// The choices: one matte, the safe areas and lines, one platform's zones. A second press takes one off.
fn items(panel: &Entity<OutputsPanel>) -> Vec<Item> {
    let item = |label: String, on: Box<dyn Fn(&Guides) -> bool>, flip: Box<dyn Fn(&mut Guides)>| {
        let panel = panel.clone();
        Item::toggle(
            label,
            move || on(&get()),
            move |_, cx| {
                update(&*flip);
                panel.update(cx, |_, cx| cx.notify());
            },
        )
    };
    let one_of = |now: Option<usize>, n: usize| if now == Some(n) { None } else { Some(n) };
    let mut items = Vec::new();
    for (n, (name, _)) in ASPECTS.iter().enumerate() {
        items.push(item(
            format!("{name} Matte"),
            Box::new(move |g| g.aspect == Some(n)),
            Box::new(move |g| g.aspect = one_of(g.aspect, n)),
        ));
    }
    items.push(Item::separator());
    items.push(item(
        "Action Safe Area".into(),
        Box::new(|g| g.action_safe),
        Box::new(|g| g.action_safe = !g.action_safe),
    ));
    items.push(item(
        "Title Safe Area".into(),
        Box::new(|g| g.title_safe),
        Box::new(|g| g.title_safe = !g.title_safe),
    ));
    items.push(item(
        "Thirds".into(),
        Box::new(|g| g.thirds),
        Box::new(|g| g.thirds = !g.thirds),
    ));
    items.push(item(
        "Centre Cross".into(),
        Box::new(|g| g.centre),
        Box::new(|g| g.centre = !g.centre),
    ));
    items.push(Item::separator());
    for (n, (name, _)) in ZONES.iter().enumerate() {
        items.push(item(
            format!("{name} Interface Zones"),
            Box::new(move |g| g.zone == Some(n)),
            Box::new(move |g| g.zone = one_of(g.zone, n)),
        ));
    }
    items
}
