//! A node at the compact level of detail: its title, category, labels, values, folds and error band
//! painted from token geometry, with no widget entities. Everything sits where `rows::Slots` and
//! `geometry` put the full card's parts.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::controls::rich::parse_hex;
use super::curve;
use super::geometry as geo;
use super::model::{CanvasGraph, CanvasNode, InputRow, Value, WidgetKind, slider_frac};
use super::paint::{self, border_role, rounded, scaled, text, text_fit};
use super::prompt;
use super::rows;
use super::viewport::Viewport;
use crate::theme;

/// Everything one node's painting needs: the viewport, the canvas and the mapping helpers.
struct Pen<'a> {
    vp: &'a Viewport,
    canvas: Bounds<Pixels>,
}

impl Pen<'_> {
    fn s(&self, p: Point<f32>) -> Point<Pixels> {
        self.vp.to_screen(p, self.canvas)
    }

    fn font(&self, role: TypeRole) -> Pixels {
        theme::zoomed_font_px(role, self.vp.zoom)
    }

    fn rect(&self, b: Bounds<f32>) -> Bounds<Pixels> {
        self.vp.rect_to_screen(b, self.canvas)
    }

    fn at(&self, node: &CanvasNode, dx: f32, y: f32) -> Point<Pixels> {
        self.s(point(node.pos.x + dx, y))
    }
}

/// `title` is false while a rename field stands in for the node's title.
pub fn compact(window: &mut Window, cx: &mut App, graph: &CanvasGraph, ix: u32, hovered: bool, title: bool, vp: &Viewport, canvas: Bounds<Pixels>) {
    let node = &graph.nodes[ix as usize];
    let pen = Pen { vp, canvas };
    let r = pen.rect(geo::node_bounds(node));
    paint::card(window, r, vp.zoom, Some(border_role(node, hovered)), node.label);
    window.with_content_mask(Some(ContentMask { bounds: r }), |window| {
        header(window, cx, node, title, &pen);
        if node.collapsed {
            return;
        }
        for (i, port) in node.outputs.iter().enumerate() {
            let at = pen.s(point(node.pos.x + node.width - geo::row_inset(), geo::output_y(node, i)));
            let role = tk::canvas::NODE_LABEL_TYPE;
            text(window, cx, &port.label, role, pen.font(role), at, theme::color(ColorRole::Muted), true);
        }
        for (i, row) in node.inputs.iter().enumerate() {
            if geo::input_visible(node, i) {
                input(window, cx, node, i, row, &pen);
            }
        }
        if let Some(b) = geo::fold_rect(node) {
            fold(window, cx, node, b, &pen);
        }
        if let Some(b) = geo::issue_rect(node) {
            issues(window, cx, node, b, &pen);
        }
    });
}

fn header(window: &mut Window, cx: &mut App, node: &CanvasNode, title: bool, pen: &Pen) {
    let y = node.pos.y + geo::title_band() / 2.0;
    let pad = tk::space(Space::S);
    let (title_role, cat_role) = (tk::canvas::NODE_TITLE_TYPE, tk::canvas::NODE_CATEGORY_TYPE);
    let lock = if node.locked { tk::size(Size::IconSmall) + pad } else { 0.0 };
    let band = |x0: f32, x1: f32| {
        let r = Bounds::from_corners(pen.s(point(node.pos.x + x0, node.pos.y)), pen.s(point(node.pos.x + x1, node.pos.y + geo::title_band())));
        ContentMask { bounds: r }
    };
    let split = node.width * (1.0 - tk::canvas::CATEGORY_SHARE);
    let has_category = !node.category.is_empty();
    let title_end = if has_category { split } else { node.width - pad - lock };
    // Both texts end in an ellipsis where they do not fit, as the live card's do.
    let z = pen.vp.zoom;
    if title {
        window.with_content_mask(Some(band(0.0, title_end)), |window| {
            let max = scaled((title_end - pad - if has_category { pad } else { 0.0 }).max(0.0), z);
            text_fit(window, cx, &node.title, title_role, pen.font(title_role), pen.at(node, pad, y), theme::color(ColorRole::Foreground), false, Some(max));
        });
    }
    if has_category {
        window.with_content_mask(Some(band(split, node.width - pad - lock)), |window| {
            let max = scaled((node.width - pad - lock - split).max(0.0), z);
            text_fit(window, cx, &node.category, cat_role, pen.font(cat_role), pen.at(node, node.width - pad - lock, y), theme::color(ColorRole::Muted), true, Some(max));
        });
    }
}

fn input(window: &mut Window, cx: &mut App, node: &CanvasNode, i: usize, row: &InputRow, pen: &Pen) {
    let z = pen.vp.zoom;
    let y = geo::input_y(node, i);
    let (label_role, value_role) = (tk::canvas::NODE_LABEL_TYPE, TypeRole::Value);
    let muted = theme::color(ColorRole::Muted);
    text(window, cx, &row.port.label, label_role, pen.font(label_role), pen.at(node, geo::row_inset(), y), muted, false);
    if row.changed && !row.linked {
        let d = tk::size(Size::NodeChangedDot);
        let x = node.pos.x + geo::changed_dot_left(node, i);
        let dot = Bounds::from_corners(pen.s(point(x, y - d / 2.0)), pen.s(point(x + d, y + d / 2.0)));
        window.paint_quad(rounded(dot, scaled(tk::radius(Radius::Full), z), theme::color(ColorRole::Accent), None));
    }
    let (left, right) = geo::widget_span(node);
    if row.linked {
        return;
    }
    let Some(kind) = row.widget.as_ref() else { return };
    let field = pen.rect(geo::control_rect(node, i));
    let radius = scaled(tk::radius(Radius::Small), z);
    let value = row.value.display(Some(kind));
    let value_ink = theme::color(ColorRole::Foreground);
    let pad = tk::space(Space::Xs);
    let draw_field = |window: &mut Window| window.paint_quad(rounded(field, radius, theme::color(ColorRole::Field), None));
    match kind {
        WidgetKind::Slider { min, max, .. } => {
            let (t0, t1) = geo::slider_track_span(node);
            let th = tk::size(Size::SliderTrack);
            let track = Bounds::from_corners(pen.s(point(t0, y - th / 2.0)), pen.s(point(t1, y + th / 2.0)));
            let full = scaled(tk::radius(Radius::Full), z);
            window.paint_quad(rounded(track, full, theme::color(ColorRole::Field), None));
            let frac = slider_frac(row.value.as_f64(), *min, *max);
            let filled = Bounds::new(track.origin, size(track.size.width * frac, track.size.height));
            window.paint_quad(rounded(filled, full, theme::color(ColorRole::Accent), None));
            text(window, cx, &value, value_role, pen.font(value_role), pen.s(point(right, y)), value_ink, true);
        }
        WidgetKind::Toggle => {
            let (tw, tt, kd) = (tk::size(Size::ToggleTrackWidth), tk::size(Size::ToggleTrackHeight), tk::size(Size::ToggleKnob));
            let on = row.value == Value::Bool(true);
            let track = Bounds::from_corners(pen.s(point(right - tw, y - tt / 2.0)), pen.s(point(right, y + tt / 2.0)));
            let ink = if on { ColorRole::Accent } else { ColorRole::Field };
            let full = scaled(tk::radius(Radius::Full), z);
            window.paint_quad(rounded(track, full, theme::color(ink), None));
            let inset = (tt - kd) / 2.0;
            let kx = if on { right - inset - kd } else { right - tw + inset };
            let knob = Bounds::from_corners(pen.s(point(kx, y - kd / 2.0)), pen.s(point(kx + kd, y + kd / 2.0)));
            window.paint_quad(rounded(knob, full, theme::color(ColorRole::Foreground), None));
        }
        WidgetKind::Prompt => {
            draw_field(window);
            let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
            let per_line = ((node.width - 2.0 * tk::space(Space::M) - 2.0 * pad) / (font.size * tk::canvas::PROSE_ADVANCE)).floor().max(1.0) as usize;
            let top = geo::control_rect(node, i).origin.y + pad + rows::line() / 2.0;
            let lines = rows::prompt_lines(&value, node.width);
            let marked = !prompt::marks(&value).is_empty();
            let ink = if marked { theme::color(tk::canvas::WEIGHT_UP) } else { value_ink };
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                for (n, line) in prompt::wrap(&value, per_line).iter().take(lines).enumerate() {
                    let at = pen.s(point(node.pos.x + geo::row_inset() + pad, top + n as f32 * rows::line()));
                    text(window, cx, &line.clone().into(), label_role, pen.font(label_role), at, ink, false);
                }
            });
        }
        WidgetKind::Curve { .. } => {
            draw_field(window);
            let b = geo::control_rect(node, i);
            let points = curve::parse(&value, curve::CHANNELS[0]);
            let mut path = PathBuilder::stroke(px(tk::size(Size::WireWidthEmphasis) * z));
            for (n, s) in curve::sample(&points, tk::canvas::CURVE_SAMPLES).iter().enumerate() {
                let p = pen.s(point(b.origin.x + b.size.width * s[0], b.origin.y + b.size.height * (1.0 - s[1])));
                if n == 0 { path.move_to(p) } else { path.line_to(p) }
            }
            if let Ok(path) = path.build() {
                window.paint_path(path, theme::color(ColorRole::Accent));
            }
        }
        WidgetKind::Color { .. } => {
            draw_field(window);
            let sw = tk::size(Size::NodeColorSwatch);
            let (cx0, cy) = (left + pad, y);
            let swatch = Bounds::from_corners(pen.s(point(cx0, cy - sw / 2.0)), pen.s(point(cx0 + sw, cy + sw / 2.0)));
            window.paint_quad(rounded(swatch, radius, parse_hex(&value).unwrap_or_else(|| theme::color(ColorRole::Muted)), Some(theme::color(ColorRole::BorderHover))));
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                text(window, cx, &value, value_role, pen.font(value_role), pen.s(point(cx0 + sw + pad, y)), value_ink, false);
            });
        }
        _ => {
            draw_field(window);
            let shown: SharedString = match kind {
                WidgetKind::Mask { .. } if value.is_empty() => "Paint mask".into(),
                WidgetKind::File { .. } | WidgetKind::Mask { .. } => value.rsplit(['/', '\\']).next().unwrap_or_default().to_owned().into(),
                _ => value.clone(),
            };
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                // The value ends in an ellipsis before the badge (or the chevron), never under it.
                let end = right - pad - tk::size(Size::IconSmall);
                let badge_w = row.badge.as_ref().map_or(0.0, |b| b.chars().count() as f32 * tk::font(TypeRole::UiSmall).size * tk::canvas::PROSE_ADVANCE + pad);
                let max = scaled((end - badge_w - left - 2.0 * pad).max(0.0), z);
                text_fit(window, cx, &shown, value_role, pen.font(value_role), pen.s(point(left + pad, y)), value_ink, false, Some(max));
                if let Some(badge) = &row.badge {
                    text(window, cx, badge, TypeRole::UiSmall, pen.font(TypeRole::UiSmall), pen.s(point(end, y)), muted, true);
                }
            });
        }
    }
}

fn fold(window: &mut Window, cx: &mut App, node: &CanvasNode, b: Bounds<f32>, pen: &Pen) {
    let role = tk::canvas::NODE_LABEL_TYPE;
    let label: SharedString = match (node.fold_open, node.slots.hidden) {
        (false, n) if n > 0 => format!("> Advanced ({n})").into(),
        (true, _) => "v Advanced".into(),
        _ => "> Advanced".into(),
    };
    let at = pen.s(point(b.origin.x + geo::row_inset(), b.origin.y + b.size.height / 2.0));
    text(window, cx, &label, role, pen.font(role), at, theme::color(ColorRole::Muted), false);
}

fn issues(window: &mut Window, cx: &mut App, node: &CanvasNode, b: Bounds<f32>, pen: &Pen) {
    let Some((_, first, _)) = node.band() else { return };
    let ink = if first.error { ColorRole::Error } else { ColorRole::Warn };
    let r = pen.rect(b);
    let fill = theme::hsla(tk::color(tk::canvas::NODE_BODY_ROLE).mix(tk::color(ink), tk::canvas::ISSUE_FILL));
    window.paint_quad(fill_quad(r, fill));
    let role = tk::canvas::NODE_LABEL_TYPE;
    let pad = tk::space(Space::S);
    let per_line = ((node.width - 2.0 * pad) / (tk::font(role).size * tk::canvas::PROSE_ADVANCE)).floor().max(1.0) as usize;
    for (n, line) in prompt::wrap(&first.message, per_line).iter().take(tk::canvas::ISSUE_LINES).enumerate() {
        let at = pen.s(point(b.origin.x + pad, b.origin.y + pad + rows::line() * (n as f32 + 0.5)));
        text(window, cx, &line.clone().into(), role, pen.font(role), at, theme::color(ColorRole::Foreground), false);
    }
    // The buttons the card shows, as plain chips.
    let h = tk::size(Size::NodeControl);
    let top = b.origin.y + b.size.height - pad - h;
    let mut x = b.origin.x + pad;
    let locate = node.issues.iter().any(|i| i.locate.is_some()).then(|| (SharedString::from("Locate\u{2026}"), first.fix.is_none()));
    let download = node.issues.iter().any(|i| i.download.is_some()).then(|| (SharedString::from("Download…"), true));
    let labels: Vec<(SharedString, bool)> = first.fix.iter().map(|(t, _)| (t.clone(), true)).chain(download).chain(locate).chain([("Show in log".into(), false)]).collect();
    for (label, primary) in labels {
        let w = label.chars().count() as f32 * tk::font(role).size * tk::canvas::PROSE_ADVANCE + 2.0 * pad;
        let chip = Bounds::from_corners(pen.s(point(x, top)), pen.s(point(x + w, top + h)));
        let fill = if primary { ColorRole::Accent } else { ColorRole::Field };
        window.paint_quad(rounded(chip, scaled(tk::radius(Radius::Small), pen.vp.zoom), theme::color(fill), None));
        let ink = if primary { ColorRole::OnAccent } else { ColorRole::Foreground };
        text(window, cx, &label, role, pen.font(role), pen.s(point(x + pad, top + h / 2.0)), theme::color(ink), false);
        x += w + tk::space(Space::Xs);
    }
}

fn fill_quad(r: Bounds<Pixels>, color: Hsla) -> PaintQuad {
    quad(r, Corners::default(), color, Edges::default(), transparent_black(), BorderStyle::Solid)
}
