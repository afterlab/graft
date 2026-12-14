//! Frame guides over the viewer image (lane UIQ, package FG): aspect mattes, title and action safe
//! areas, centre cross, thirds, and vertical-video UI zones. The settings are session state shared by
//! every viewer pane; the overlay paints straight onto the image rectangle, so guides follow zoom and pan.

use std::sync::Mutex;

use gpui_kit::*;
use graft_tokens as tk;

use super::overlay::OverlayCtx;
use super::panel::OutputsPanel;
use super::ui::text_button;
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
    pub open: bool,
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
    open: false,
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

fn next(current: Option<usize>, len: usize) -> Option<usize> {
    match current {
        None => Some(0),
        Some(n) if n + 1 < len => Some(n + 1),
        Some(_) => None,
    }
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
    if !g.any() {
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

/// The header's "Guides" toggle.
pub fn toggle(cx: &mut Context<OutputsPanel>) -> Stateful<Div> {
    let g = get();
    text_button("guides", "Guides", g.open || g.any(), true).on_click(cx.listener(
        |_, _: &ClickEvent, _, cx| {
            update(|g| g.open = !g.open);
            cx.notify();
        },
    ))
}

fn click(
    cx: &mut Context<OutputsPanel>,
    f: fn(&mut Guides),
) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    cx.listener(move |_, _: &ClickEvent, _, cx| {
        update(f);
        cx.notify();
    })
}

/// The row of guide choices under the header, while the toggle is open.
pub fn controls(cx: &mut Context<OutputsPanel>) -> Option<Div> {
    let g = get();
    if !g.open {
        return None;
    }
    let aspect = g.aspect.map_or("Off", |n| ASPECTS[n].0);
    let zone = g.zone.map_or("Off", |n| ZONES[n].0);
    Some(
        div()
            .w_full()
            .flex_none()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::Xxs))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xxs))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                text_button(
                    "g-aspect",
                    format!("Matte {aspect}"),
                    g.aspect.is_some(),
                    true,
                )
                .on_click(click(cx, |g| g.aspect = next(g.aspect, ASPECTS.len()))),
            )
            .child(
                text_button("g-action", "Action safe", g.action_safe, true)
                    .on_click(click(cx, |g| g.action_safe = !g.action_safe)),
            )
            .child(
                text_button("g-title", "Title safe", g.title_safe, true)
                    .on_click(click(cx, |g| g.title_safe = !g.title_safe)),
            )
            .child(
                text_button("g-thirds", "Thirds", g.thirds, true)
                    .on_click(click(cx, |g| g.thirds = !g.thirds)),
            )
            .child(
                text_button("g-centre", "Centre", g.centre, true)
                    .on_click(click(cx, |g| g.centre = !g.centre)),
            )
            .child(
                text_button("g-zone", format!("UI zones {zone}"), g.zone.is_some(), true)
                    .on_click(click(cx, |g| g.zone = next(g.zone, ZONES.len()))),
            ),
    )
}
