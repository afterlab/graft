//! Node cards at the full level of detail: a div tree sized entirely in rems from the geometry
//! tokens, holding real controls. The canvas lays each card out at the bounds the geometry gives,
//! inside the rem-zoom wrapper. Every part sits at the top `rows::Slots` gives it, so the painted
//! levels of detail, the sockets and the hit-testing agree with the card.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space};

use super::controls::{self, RowAct, RowActions, RowCtx, WidgetCache, WidgetSet, rich};
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, MediaSpec, Value, WidgetKind};
use super::paint::{border_ink, fills};
use super::rows;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

pub struct CardCtx<'a> {
    pub graph: &'a CanvasGraph,
    pub set: WidgetSet,
    pub actions: &'a RowActions,
    pub hovered: Option<u32>,
    /// The media slots by node (previews, compares, loader files).
    pub media: &'a std::collections::HashMap<u32, Entity<crate::media::NodeMedia>>,
    /// The node whose title an open rename field stands in for (its title is left out).
    pub renaming: Option<u32>,
}

fn title_band(node: &CanvasNode, title: bool, fit: &super::header::HeaderFit) -> Div {
    let (fill, _) = fills(node);
    // The card clips its children to its box, not its rounded corners: the band rounds its own top corners
    // (all four when the node is collapsed to it).
    let radius = rem_of(tk::canvas::NODE_RADIUS);
    div()
        .h(rem_size(Size::NodeTitleBand))
        .rounded_t(radius)
        .when(node.collapsed, |d| d.rounded_b(radius))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::S))
        .px(rem_space(Space::S))
        .bg(fill)
        .text_color(theme::color(ColorRole::Foreground))
        .child(div().flex_1().min_w_0().truncate().type_role_rem(tk::canvas::NODE_TITLE_TYPE).when(title, |d| d.child(node.title.clone())))
        .when(!fit.category.is_empty(), |d| {
            d.child(
                div()
                    .flex_none()
                    .max_w(rem_of(fit.category_width))
                    .truncate()
                    .type_role_rem(tk::canvas::NODE_CATEGORY_TYPE)
                    .text_color(theme::color(ColorRole::Muted))
                    .child(fit.category.clone()),
            )
        })
        .children(node.locked.then(|| icon_rem(Icon::Lock, Size::IconSmall, ColorRole::Muted)))
}

fn label(text: SharedString, width: Option<Rems>) -> Div {
    let d = div().flex_none().min_w_0().truncate().type_role_rem(tk::canvas::NODE_LABEL_TYPE).text_color(theme::color(ColorRole::Muted)).child(text);
    match width {
        Some(w) => d.w(w),
        None => d,
    }
}

fn fold_row(ix: u32, node: &CanvasNode, actions: &RowActions) -> AnyElement {
    let act = actions.act.clone();
    let hidden = node.slots.hidden;
    let caret = if node.fold_open { Icon::CaretDown } else { Icon::CaretRight };
    let text: SharedString = if hidden > 0 { format!("Advanced ({hidden})").into() } else { "Advanced".into() };
    div()
        .id(ElementId::NamedInteger("fold".into(), u64::from(ix)))
        .h(rem_size(Size::NodeRow))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xs))
        .px(rem_space(Space::M))
        .cursor_pointer()
        .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
        .text_color(theme::color(ColorRole::Muted))
        .hover(|s| s.text_color(theme::color(ColorRole::Foreground)))
        .child(icon_rem(caret, Size::IconSmall, ColorRole::Muted))
        .child(text)
        .on_click(move |_, window, cx| act(RowAct::Fold(ix), window, cx))
        .into_any_element()
}

/// A dropped file (or a click on the preview) on a file input sets its path.
fn drop_target(row: Stateful<Div>, key: controls::Key, actions: &RowActions) -> Stateful<Div> {
    let set = actions.set.clone();
    row.on_drop(move |paths: &ExternalPaths, window, cx| {
        if let Some(path) = paths.paths().first() {
            set(key, Value::Text(path.to_string_lossy().into_owned().into()), window, cx);
            cx.stop_propagation();
        }
    })
}

/// The changed-from-default dot itself; hovering it says what it means.
fn dot(ix: u32, input: usize) -> Stateful<Div> {
    div()
        .id(ElementId::NamedInteger("changed-dot".into(), (u64::from(ix) << 16) | input as u64))
        .flex_none()
        .size(rem_size(Size::NodeChangedDot))
        .rounded(rem_radius(Radius::Full))
        .bg(theme::color(ColorRole::Accent))
        .tooltip(|window, cx| gpui_kit::component::tooltip::Tooltip::new("Changed from the default").build(window, cx))
}

/// The changed-from-default marker: a small accent dot between the label and the control (it takes
/// no layout room, so the card keeps the painted rows' geometry).
fn changed_dot(node: &CanvasNode, ix: u32, input: usize) -> Div {
    div().absolute().left(rem_of(geometry::changed_dot_left(node, input))).top_0().bottom_0().flex().items_center().child(dot(ix, input))
}

/// One input row (or captioned input: the label line, then the full-width control).
fn input_row(ctx: &CardCtx, ix: u32, i: usize, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let input = &node.inputs[i];
    let key = (ix, i as u16);
    let height = geometry::input_span(node, i).map_or(0.0, |s| s.height);
    let name = label(input.port.label.clone(), None);
    // The media slot's drop zone and Choose button pick a loader's file: its row shows no second field.
    let picked_in_slot = matches!(&node.media, Some(MediaSpec::Loader { input: m, .. }) if *m == i);
    let live = input.widget.as_ref().filter(|_| !input.linked && !picked_in_slot);
    let control = live.map(|kind| {
        let state = cache.ensure(key, ctx.set, kind, &input.value, window, cx);
        let row = RowCtx { row: input, width: node.width, key, kind, value: &input.value, state, actions: ctx.actions };
        (rich::curve_channels(&row), controls::control(ctx.set, row, window, cx))
    });
    let frame = div().id(ElementId::NamedInteger("input".into(), (u64::from(ix) << 16) | i as u64)).h(rem_of(height)).flex_none().flex().flex_col();
    if rows::captioned(input) {
        let (chips, control) = control.map_or((None, None), |(c, e)| (c, Some(e)));
        return frame
            .child(
                div()
                    .h(rem_size(Size::NodeCaption))
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(rem_space(Space::M))
                    // A full-width control's marker sits right after its caption.
                    .child(div().min_w_0().flex().items_center().gap(rem_space(Space::Xs)).child(name).children(input.changed.then(|| dot(ix, i))))
                    .children(chips),
            )
            .child(div().px(rem_space(Space::M)).children(control))
            .into_any_element();
    }
    let label_width = rem_of((node.width - 2.0 * geometry::row_inset()) * tk::canvas::LABEL_SHARE);
    // A linked row shows only socket and label: the label takes the width the control would have.
    // A loader's file row names the file the slot picked, read-only.
    let picked = picked_in_slot.then(|| picked_file(&input.value)).flatten().filter(|_| !input.linked);
    let name = if input.linked || (picked_in_slot && picked.is_none()) {
        label(input.port.label.clone(), None).flex_1()
    } else {
        label(input.port.label.clone(), Some(label_width))
    };
    let first = div().h(rem_size(Size::NodeRow)).flex_none().flex().items_center().gap(rem_space(Space::S)).px(rem_space(Space::M)).relative().children(input.changed.then(|| changed_dot(node, ix, i))).child(name);
    let first = first.children(control.map(|(_, e)| e)).children(picked);
    let frame = frame.child(first);
    if matches!(live, Some(WidgetKind::File { .. })) { drop_target(frame, key, ctx.actions).into_any_element() } else { frame.into_any_element() }
}

/// The name of a loader's chosen file, in the label style (the media slot below picks it).
fn picked_file(value: &Value) -> Option<Div> {
    let Value::Text(path) = value else { return None };
    let name = std::path::Path::new(path.as_ref() as &str).file_name()?.to_string_lossy().into_owned();
    Some(label(name.into(), None).flex_1())
}

/// A painted node's media slot, laid out alone at the slot's rectangle (the compact level of detail).
pub fn media_only(ix: u32, host: &Entity<crate::media::NodeMedia>) -> AnyElement {
    div().id(ElementId::NamedInteger("media".into(), u64::from(ix))).size_full().overflow_hidden().child(host.clone()).into_any_element()
}

pub fn card(ctx: &CardCtx, ix: u32, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let (_, body_fill) = fills(node);
    let fit = super::header::fit(window, node);
    let shell = div()
        .id(ElementId::NamedInteger("node".into(), u64::from(ix)))
        .size_full()
        .flex()
        .flex_col()
        .relative()
        .rounded(rem_of(tk::canvas::NODE_RADIUS))
        .bg(body_fill)
        .overflow_hidden()
        .text_color(theme::color(ColorRole::Foreground))
        .child(title_band(node, ctx.renaming != Some(ix), &fit));
    // The border is drawn over the content, so it takes no layout room and the rows keep the geometry's places.
    let border = div()
        .absolute()
        .inset_0()
        .rounded(rem_of(tk::canvas::NODE_RADIUS))
        .border(rem_of(tk::canvas::NODE_BORDER))
        .border_color(border_ink(ctx.hovered == Some(ix)));
    if node.collapsed {
        return shell.child(border).into_any_element();
    }
    let mut parts: Vec<(f32, AnyElement)> = Vec::new();
    for (i, p) in node.outputs.iter().enumerate() {
        let name = div()
            .h(rem_size(Size::NodeRow))
            .flex_none()
            .flex()
            .items_center()
            .justify_end()
            .px(rem_space(Space::M))
            .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
            .text_color(theme::color(ColorRole::Muted))
            .child(p.label.clone());
        parts.push((geometry::title_band() + i as f32 * geometry::row_height(), name.into_any_element()));
    }
    for i in 0..node.inputs.len() {
        if let Some(span) = geometry::input_span(node, i) {
            parts.push((span.top, input_row(ctx, ix, i, cache, window, cx)));
        }
    }
    if let Some(fold) = node.slots.fold {
        parts.push((fold.top, fold_row(ix, node, ctx.actions)));
    }
    if let (Some(span), Some(host)) = (node.slots.media, ctx.media.get(&ix)) {
        let slot = div()
            .id(ElementId::NamedInteger("media".into(), u64::from(ix)))
            .h(rem_of(span.height))
            .flex_none()
            .flex()
            .justify_center()
            .pt(rem_of(rows::media_pad()))
            .overflow_hidden()
            .child(host.clone());
        parts.push((span.top, slot.into_any_element()));
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    shell.children(parts.into_iter().map(|(_, e)| e)).child(border).into_any_element()
}
