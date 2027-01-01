//! A node at the compact level of detail: its title, category, labels, values and folds
//! painted from token geometry, with no widget entities. Everything sits where `rows::Slots` and
//! `geometry` put the full card's parts.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::controls::rich::parse_hex;
use super::controls::tall_text;
use super::curve;
use super::geometry as geo;
use super::model::{CanvasGraph, CanvasNode, InputRow, Side, Socket, Value, WidgetKind, slider_frac};
use super::paint::{self, chip, rounded, scaled, text, text_fit, text_fit_start};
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
pub fn compact(window: &mut Window, cx: &mut App, graph: &CanvasGraph, ix: u32, title: bool, vp: &Viewport, canvas: Bounds<Pixels>) {
    let node = &graph.nodes[ix as usize];
    let pen = Pen { vp, canvas };
    let r = pen.rect(geo::node_bounds(node));
    paint::card(window, r, vp.zoom, node);
    window.with_content_mask(Some(ContentMask { bounds: r }), |window| {
        header(window, cx, node, title, &pen);
        if node.collapsed {
            return;
        }
        for (i, port) in node.outputs.iter().enumerate() {
            if let Some(label) = port.adds() {
                add_row(window, cx, node, Side::Output, i, label, &pen);
                continue;
            }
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
    });
}

/// A glyph of `side` graph units centred on `c` (skipped when too small to see).
fn glyph(window: &mut Window, cx: &mut App, icon: crate::icons::Icon, c: Point<f32>, side: f32, ink: Hsla, pen: &Pen) {
    if side * pen.vp.zoom < tk::canvas::MIN_TEXT_PX {
        return;
    }
    let r = pen.rect(Bounds::new(point(c.x - side / 2.0, c.y - side / 2.0), size(side, side)));
    window.paint_svg(r, icon.path().into(), Some(icon.svg_bytes()), TransformationMatrix::unit(), ink, cx).ok();
}

/// The buttons of the row under the pointer, where the live card has them.
pub fn row_buttons(window: &mut Window, cx: &mut App, graph: &CanvasGraph, s: Socket, vp: &Viewport, canvas: Bounds<Pixels>) {
    let pen = Pen { vp, canvas };
    let (node, i) = (&graph.nodes[s.node as usize], s.index as usize);
    for (icon, at) in [(crate::icons::Icon::Close, geo::remove_rect(node, s.side, i)), (crate::icons::Icon::More, geo::more_rect(node, s.side, i))] {
        if let Some(b) = at {
            glyph(window, cx, icon, b.center(), tk::size(Size::IconSmall), theme::color(ColorRole::Muted), &pen);
        }
    }
}

fn header(window: &mut Window, cx: &mut App, node: &CanvasNode, title: bool, pen: &Pen) {
    let y = node.pos.y + geo::title_band() / 2.0;
    let (title_role, cat_role) = (tk::canvas::NODE_TITLE_TYPE, tk::canvas::NODE_CATEGORY_TYPE);
    let band = |x0: f32, x1: f32| {
        let r = Bounds::from_corners(pen.s(point(node.pos.x + x0, node.pos.y)), pen.s(point(node.pos.x + x1, node.pos.y + geo::title_band())));
        ContentMask { bounds: r }
    };
    let muted = theme::color(ColorRole::Muted);
    // The same parts as the live card's header: chevron, title, category, info icon, then the hairline.
    let caret = if node.collapsed { crate::icons::Icon::CaretRight } else { crate::icons::Icon::CaretDown };
    let small = tk::size(Size::IconSmall);
    glyph(window, cx, caret, point(node.pos.x + geo::header_pad() + small / 2.0, y), small, muted, pen);
    if let Some(b) = geo::info_rect(node) {
        glyph(window, cx, crate::icons::Icon::Info, b.center(), tk::size(Size::Icon), muted, pen);
    }
    // The same split as the live card's header; both texts end in an ellipsis where they do not fit.
    let fit = super::header::fit(window, node, pen.vp.zoom);
    let left = geo::title_left();
    let title_end = left + fit.title_width;
    let cat_end = node.width - geo::header_tail(node);
    let z = pen.vp.zoom;
    if title {
        window.with_content_mask(Some(band(left, title_end)), |window| {
            text_fit(window, cx, &node.title, title_role, pen.font(title_role), pen.at(node, left, y), theme::color(ColorRole::Foreground), false, Some(scaled(fit.title_width, z)));
        });
    }
    if !fit.category.is_empty() {
        let pad = tk::space(Space::S);
        window.with_content_mask(Some(band(cat_end - fit.category_width - pad / 2.0, cat_end + pad / 2.0)), |window| {
            text_fit(window, cx, &fit.category, cat_role, pen.font(cat_role), pen.at(node, cat_end, y), muted, true, Some(scaled(fit.category_width, z)));
        });
    }
    if !node.collapsed {
        let r = pen.rect(geo::node_bounds(node));
        let bottom = pen.s(point(node.pos.x, node.pos.y + geo::title_band())).y;
        let line = px(tk::size(Size::Hairline));
        window.paint_quad(fill(Bounds::new(point(r.origin.x, bottom - line), size(r.size.width, line)), theme::color(tk::canvas::NODE_RULE_ROLE)));
    }
}

/// The "+" row that ends a list: the same glyph and text as the live card's, on the socket's side.
fn add_row(window: &mut Window, cx: &mut App, node: &CanvasNode, side: Side, i: usize, label: &SharedString, pen: &Pen) {
    let role = tk::canvas::NODE_LABEL_TYPE;
    let y = geo::socket_anchor(node, side, i).y;
    let (icon, gap) = (tk::size(Size::IconSmall), tk::space(Space::Xs));
    let faint = theme::color(ColorRole::Faint);
    let right = side == Side::Output;
    let (icon_x, text_x) = match right {
        true => (node.pos.x + node.width - geo::row_inset() - icon / 2.0, node.pos.x + node.width - geo::row_inset() - icon - gap),
        false => (node.pos.x + geo::row_inset() + icon / 2.0, node.pos.x + geo::row_inset() + icon + gap),
    };
    glyph(window, cx, crate::icons::Icon::Plus, point(icon_x, y), icon, faint, pen);
    text(window, cx, label, role, pen.font(role), pen.s(point(text_x, y)), faint, right);
}

fn input(window: &mut Window, cx: &mut App, node: &CanvasNode, i: usize, row: &InputRow, pen: &Pen) {
    if let Some(label) = row.port.adds() {
        return add_row(window, cx, node, Side::Input, i, label, pen);
    }
    let z = pen.vp.zoom;
    let label_y = geo::input_y(node, i);
    let (label_role, value_role) = (tk::canvas::NODE_LABEL_TYPE, TypeRole::Value);
    let muted = theme::color(ColorRole::Muted);
    let gap = tk::space(Space::Xs);
    if let (true, Some(WidgetKind::Asset { view: Some(view) })) = (row.bare, &row.widget) {
        return asset(window, cx, node, i, view, pen);
    }
    text(window, cx, &row.port.label, label_role, pen.font(label_role), pen.at(node, geo::row_inset(), label_y), muted, false);
    // The required mark and the changed dot follow the label, as on the live card's caption line.
    let mut x = node.pos.x + geo::row_inset() + super::header::measure(window, &row.port.label, label_role) + gap;
    if rows::required(row) {
        let mark: SharedString = tk::canvas::NODE_REQUIRED_MARK.into();
        let role = tk::canvas::NODE_REQUIRED_TYPE;
        text(window, cx, &mark, role, pen.font(role), pen.s(point(x, label_y)), theme::color(tk::canvas::NODE_REQUIRED_ROLE), false);
        x += super::header::measure(window, &mark, role) + gap;
    }
    if rows::says_empty(row) {
        let note: SharedString = "empty".into();
        text(window, cx, &note, label_role, pen.font(label_role), pen.s(point(x, label_y)), theme::color(ColorRole::Faint), false);
    }
    if row.changed && !row.linked {
        let d = tk::size(Size::NodeChangedDot);
        let dot = Bounds::from_corners(pen.s(point(x, label_y - d / 2.0)), pen.s(point(x + d, label_y + d / 2.0)));
        window.paint_quad(rounded(dot, scaled(tk::radius(Radius::Full), z), theme::color(ColorRole::Accent), None));
    }
    if !rows::captioned(row) {
        if let Some(note) = &row.note {
            let (role, y) = (TypeRole::UiSmall, label_y + (tk::size(Size::NodeRow) + tk::font(TypeRole::UiSmall).line_height) / 2.0);
            text(window, cx, note, role, pen.font(role), pen.at(node, geo::row_inset(), y), muted, false);
        }
        return;
    }
    let Some(kind) = row.widget.as_ref() else { return };
    // The control sits full width under the label.
    let b = geo::control_rect(node, i);
    let field = pen.rect(b);
    let (left, right, y) = (b.origin.x, b.origin.x + b.size.width, b.center().y);
    let radius = scaled(tk::canvas::NODE_CONTROL_RADIUS, z);
    let value = row.value.display(Some(kind));
    let value_ink = theme::color(ColorRole::Foreground);
    let pad = gap;
    let draw_field = |window: &mut Window| window.paint_quad(rounded(field, radius, theme::color(ColorRole::Field), None));
    match kind {
        WidgetKind::Slider { min, max, .. } => {
            let (t0, t1) = geo::slider_track_span(node, i);
            let th = tk::size(Size::SliderTrack);
            let track = Bounds::from_corners(pen.s(point(t0, y - th / 2.0)), pen.s(point(t1, y + th / 2.0)));
            // Pills round by half their height (a larger radius is not drawn).
            let full = track.size.height / 2.0;
            window.paint_quad(rounded(track, full, theme::color(ColorRole::Field), None));
            let frac = slider_frac(row.value.as_f64(), *min, *max);
            let filled = Bounds::new(track.origin, size(track.size.width * frac, track.size.height));
            window.paint_quad(rounded(filled, full, theme::color(ColorRole::Accent), None));
            text(window, cx, &value, value_role, pen.font(value_role), pen.s(point(right, y)), value_ink, true);
        }
        WidgetKind::Toggle => {
            let (tw, tt, kd) = (tk::size(Size::ToggleTrackWidth), tk::size(Size::ToggleTrackHeight), tk::size(Size::ToggleKnob));
            let on = row.value == Value::Bool(true);
            let track = Bounds::from_corners(pen.s(point(left, y - tt / 2.0)), pen.s(point(left + tw, y + tt / 2.0)));
            let ink = if on { ColorRole::Accent } else { ColorRole::Field };
            window.paint_quad(rounded(track, track.size.height / 2.0, theme::color(ink), None));
            let inset = (tt - kd) / 2.0;
            let kx = if on { left + tw - inset - kd } else { left + inset };
            let knob = Bounds::from_corners(pen.s(point(kx, y - kd / 2.0)), pen.s(point(kx + kd, y + kd / 2.0)));
            window.paint_quad(rounded(knob, knob.size.height / 2.0, theme::color(ColorRole::Foreground), None));
        }
        _ if tall_text(kind, &row.value) => {
            draw_field(window);
            let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
            let per_line = ((node.width - 2.0 * tk::space(Space::M) - 2.0 * pad) / (font.size * tk::canvas::PROSE_ADVANCE)).floor().max(1.0) as usize;
            let top = geo::control_rect(node, i).origin.y + pad + rows::line() / 2.0;
            let lines = rows::prompt_lines(&value, node.width);
            let marked = matches!(kind, WidgetKind::Prompt) && !prompt::marks(&value).is_empty();
            let ink = if marked { theme::color(tk::canvas::WEIGHT_UP) } else { value_ink };
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                for (n, line) in prompt::wrap(&value, per_line).iter().take(lines).enumerate() {
                    let at = pen.s(point(node.pos.x + geo::row_inset() + pad, top + n as f32 * rows::line()));
                    let marks = row.named.as_ref().map(|n| n.highlights(line)).unwrap_or_default();
                    paint::text_marked(window, cx, &line.clone().into(), &marks, label_role, pen.font(label_role), at, ink);
                }
            });
            if let Some(named) = &row.named {
                names(window, cx, node, i, named, pen);
            }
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
        WidgetKind::Color => {
            draw_field(window);
            let sw = tk::size(Size::NodeColorSwatch);
            let (cx0, cy) = (left + pad, y);
            let swatch = Bounds::from_corners(pen.s(point(cx0, cy - sw / 2.0)), pen.s(point(cx0 + sw, cy + sw / 2.0)));
            window.paint_quad(rounded(swatch, scaled(tk::radius(Radius::Small), z), parse_hex(&value).unwrap_or_else(|| theme::color(ColorRole::Muted)), Some(theme::color(ColorRole::BorderHover))));
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                text(window, cx, &value, value_role, pen.font(value_role), pen.s(point(cx0 + sw + pad, y)), value_ink, false);
            });
        }
        // Lyrics and ABC scores are tall fields: their first lines from the top, as many as the field holds
        // (the live card draws the editor and the score; one centred line read as a broken field).
        WidgetKind::Lyrics { .. } | WidgetKind::Abc => {
            draw_field(window);
            let raw = match &row.value {
                Value::Text(t) => t.clone(),
                _ => value.clone(),
            };
            let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
            let per_line = ((node.width - 2.0 * tk::space(Space::M) - 2.0 * pad) / (font.size * tk::canvas::PROSE_ADVANCE)).floor().max(1.0) as usize;
            let room = ((b.size.height - 2.0 * pad) / rows::line()).floor().max(1.0) as usize;
            let top = b.origin.y + pad + rows::line() / 2.0;
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                for (n, line) in prompt::wrap(&raw, per_line).iter().take(room).enumerate() {
                    let at = pen.s(point(node.pos.x + geo::row_inset() + pad, top + n as f32 * rows::line()));
                    text(window, cx, &line.clone().into(), label_role, pen.font(label_role), at, value_ink, false);
                }
            });
        }
        _ => {
            draw_field(window);
            // Files show their name only and models their name without the extension, both cut from the
            // start so the end of the name stays visible, as the live card does.
            let needs = row.waits().filter(|_| matches!(kind, WidgetKind::Model { .. }));
            let named = needs.is_none() && matches!(kind, WidgetKind::File { .. } | WidgetKind::Folder { .. } | WidgetKind::Mask { .. } | WidgetKind::Model { .. });
            let (shown, faint): (SharedString, bool) = match kind {
                WidgetKind::Mask { .. } if value.is_empty() => ("Paint mask".into(), false),
                WidgetKind::Pose { .. } => (super::controls::pose::summary(&value), false),
                WidgetKind::Bbox { .. } | WidgetKind::Points { .. } => (super::controls::bbox::summary(kind, &value), false),
                WidgetKind::Model { .. } if value.is_empty() => ("Choose a model".into(), true),
                WidgetKind::Model { .. } if needs.is_some() => (needs.clone().unwrap_or_default(), true),
                WidgetKind::Model { .. } => (super::controls::rich::model_name(&value).to_owned().into(), row.unavailable),
                WidgetKind::Folder { usual } if value.is_empty() => (usual.clone(), true),
                WidgetKind::Folder { .. } => (value.clone(), false),
                WidgetKind::Asset { .. } => ("Choose an asset…".into(), false),
                _ if named => (super::controls::rich::leaf(&value).to_owned().into(), row.unavailable),
                _ => (value.clone(), false),
            };
            // A model or a file that is not here says so in the warning ink.
            let absent = !value.is_empty() && (needs.is_some() || (named && row.unavailable));
            let ink = if absent { theme::color(if row.coming { ColorRole::Muted } else { ColorRole::Warn }) } else if faint { theme::color(ColorRole::Faint) } else { value_ink };
            // The same chip as the live card: "missing" for a model that is not installed, else its architecture.
            let note: Option<SharedString> = match (needs, row.unavailable) {
                (Some(_), _) => None,
                (None, true) => Some(if row.coming { "on its way" } else { "missing" }.into()),
                (None, false) => row.badge.clone(),
            };
            window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                // The value ends before the chip (and the chevron), never under it.
                let end = pen.s(point(right - pad - tk::size(Size::IconSmall), y));
                let chip_w = note.as_ref().map_or(Pixels::ZERO, |n| chip(window, cx, n, pen.font(TypeRole::UiSmall), end, z) + scaled(pad, z));
                let start = pen.s(point(left + pad, y));
                let max = (end.x - chip_w - start.x).max(Pixels::ZERO);
                if named {
                    text_fit_start(window, cx, &shown, value_role, pen.font(value_role), start, ink, max);
                } else {
                    text_fit(window, cx, &shown, value_role, pen.font(value_role), start, ink, false, Some(max));
                }
            });
        }
    }
}

/// What stands under a prompt that names assets, where the live card has it (`names::layout`).
fn names(window: &mut Window, cx: &mut App, node: &CanvasNode, i: usize, names: &super::names::Names, pen: &Pen) {
    use super::controls::chips;
    use super::names::{GETS, Part, layout};
    let field = geo::control_rect(node, i);
    let from = point(field.origin.x, field.bottom() + tk::space(Space::Xs) * 1.5);
    let z = pen.vp.zoom;
    let radius = scaled(tk::radius(Radius::Small), z);
    for (part, at) in layout(names, field.size.width).0 {
        let place = Bounds { origin: from + at.origin, size: at.size };
        let on = pen.rect(place);
        let edge = match part {
            Part::Chip(c) if names.chips[c].sign.wrong() => names.chips[c].sign.ink(),
            _ => tk::canvas::CHIP_BORDER,
        };
        if part != Part::Count {
            window.paint_quad(rounded(on, radius, theme::color(ColorRole::SurfaceRaised), Some(theme::color(edge))));
        }
        // A line of text from `x`, in the middle of `y`, no wider than to `end`.
        let line = |window: &mut Window, cx: &mut App, s: SharedString, role: TypeRole, ink: ColorRole, x: f32, y: f32, end: f32| {
            let max = scaled((end - x).max(0.0), z);
            text_fit(window, cx, &s, role, pen.font(role), pen.s(point(x, y)), theme::color(ink), false, Some(max));
        };
        let (left, right, middle) = (place.left(), place.right(), place.center().y);
        let pad = tk::space(Space::S);
        let button = match part {
            Part::Chip(c) => {
                let chip = &names.chips[c];
                let side = tk::canvas::CHIP_PICTURE;
                let small = Bounds { origin: point(left + tk::space(Space::Xs), middle - side / 2.0), size: size(side, side) };
                let over = pen.rect(small);
                window.paint_quad(rounded(over, radius, theme::color(ColorRole::Field), None));
                match chips::picture(chip, window, cx) {
                    Some(picture) => {
                        window.paint_image(over, over, Corners::all(radius), picture, 0, false).ok();
                    }
                    None => glyph(window, cx, chips::sign_of(chip), small.center(), tk::size(Size::IconSmall), theme::color(ColorRole::Muted), pen),
                }
                let mut end = right - pad;
                if let Some(icon) = chip.sign.icon() {
                    let wide = tk::size(Size::IconSmall);
                    glyph(window, cx, icon, point(end - wide / 2.0, middle), wide, theme::color(chip.sign.ink()), pen);
                    end -= wide + pad;
                }
                let (x, half) = (small.right() + pad, tk::font(TypeRole::UiSmall).line_height / 2.0);
                line(window, cx, format!("@{}", chip.name).into(), TypeRole::UiSmallStrong, ColorRole::Foreground, x, middle - half, end);
                line(window, cx, chip.line.clone(), TypeRole::UiSmall, ColorRole::Muted, x, middle + half, end);
                continue;
            }
            Part::Count => {
                line(window, cx, names.count.clone().unwrap_or_default(), TypeRole::UiSmall, ColorRole::Muted, left, middle, right);
                continue;
            }
            Part::Way(c, k) => names.chips[c].ways[k].label(),
            Part::Meant => names.meant.as_ref().map(|m| m.label()).unwrap_or_default(),
            Part::Gets => GETS.into(),
        };
        let mut from = left + tk::space(Space::M);
        if part == Part::Gets {
            let wide = tk::size(Size::IconSmall);
            glyph(window, cx, crate::icons::Icon::Eye, point(from + wide / 2.0, middle), wide, theme::color(ColorRole::Muted), pen);
            from += wide + tk::space(Space::Xs);
        }
        line(window, cx, button, tk::canvas::CHIP_BUTTON_TYPE, ColorRole::Foreground, from, middle, right - pad);
    }
}

/// The picture and the words of an Asset node.
fn asset(window: &mut Window, cx: &mut App, node: &CanvasNode, i: usize, view: &super::asset_node::AssetView, pen: &Pen) {
    use super::asset_node::{Part, layout};
    let b = geo::control_rect(node, i);
    let radius = scaled(tk::radius(Radius::Small), pen.vp.zoom);
    let (parts, _) = layout(Some(view), b.size.width);
    for (part, at) in parts {
        let place = Bounds { origin: point(b.origin.x + at.origin.x, b.origin.y + at.origin.y), size: at.size };
        let on = pen.rect(place);
        let middle = pen.s(point(place.origin.x, place.center().y));
        let line = |window: &mut Window, cx: &mut App, s: SharedString, ink: ColorRole| {
            let role = TypeRole::UiSmall;
            text_fit(window, cx, &s, role, pen.font(role), middle + point(scaled(tk::space(Space::Xs), pen.vp.zoom), Pixels::ZERO), theme::color(ink), false, Some(on.size.width));
        };
        match part {
            Part::Picture => {
                let edge = view.missing.then(|| theme::color(ColorRole::Error));
                window.paint_quad(rounded(on, radius, theme::color(ColorRole::Field), edge));
                if view.missing {
                    line(window, cx, format!("@{} is not on this PC", view.name).into(), ColorRole::Foreground);
                } else if let Some(picture) = super::controls::asset::picture(view, window, cx) {
                    window.paint_image(on, on, Corners::all(radius), picture, 0, false).ok();
                }
            }
            Part::About => line(window, cx, view.about().into(), ColorRole::Muted),
            Part::Press(way) => {
                window.paint_quad(rounded(on, radius, theme::color(ColorRole::SurfaceRaised), Some(theme::color(ColorRole::BorderHover))));
                line(window, cx, way.label(), ColorRole::Foreground);
            }
            Part::Swap => {}
        }
    }
}

/// The "Advanced" fold row: the same caret glyph and text as the live card's.
fn fold(window: &mut Window, cx: &mut App, node: &CanvasNode, b: Bounds<f32>, pen: &Pen) {
    let role = tk::canvas::NODE_LABEL_TYPE;
    let label: SharedString = match node.slots.hidden {
        n if n > 0 => format!("Advanced ({n})").into(),
        _ => "Advanced".into(),
    };
    let (x, y) = (b.origin.x + geo::row_inset(), b.origin.y + b.size.height / 2.0);
    let side = tk::size(Size::IconSmall);
    let muted = theme::color(ColorRole::Muted);
    if side * pen.vp.zoom >= tk::canvas::MIN_TEXT_PX {
        let glyph = if node.fold_open { crate::icons::Icon::CaretDown } else { crate::icons::Icon::CaretRight };
        let r = pen.rect(Bounds::new(point(x, y - side / 2.0), size(side, side)));
        window.paint_svg(r, glyph.path().into(), Some(glyph.svg_bytes()), TransformationMatrix::unit(), muted, cx).ok();
    }
    text(window, cx, &label, role, pen.font(role), pen.s(point(x + side + tk::space(Space::Xs), y)), muted, false);
}
