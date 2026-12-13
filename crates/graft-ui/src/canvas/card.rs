//! Node cards at the full level of detail: a div tree sized entirely in rems from the geometry
//! tokens, holding real controls. The canvas lays each card out at the bounds the geometry gives,
//! inside the rem-zoom wrapper. Every part sits at the top `rows::Slots` gives it, so the painted
//! levels of detail, the sockets and the hit-testing agree with the card.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space};

use super::controls::{self, RowAct, RowActions, RowCtx, WidgetCache, WidgetSet, rich};
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, Value, WidgetKind};
use super::paint::{border_role, fills};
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
    let (fill, _) = fills(node.label);
    div()
        .h(rem_size(Size::NodeTitleBand))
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

fn button(id: ElementId, text: SharedString, primary: bool) -> Stateful<Div> {
    let (fill, ink) = if primary { (ColorRole::Accent, ColorRole::OnAccent) } else { (ColorRole::Field, ColorRole::Foreground) };
    div()
        .id(id)
        .h(rem_size(Size::NodeControl))
        .flex_none()
        .flex()
        .items_center()
        .px(rem_space(Space::S))
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(fill))
        .text_color(theme::color(ink))
        .cursor_pointer()
        .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
        .child(text)
}

/// The error band: the first banded issue's message, its one-click fix and "Show in log". Missing
/// required inputs and run failures never come here (a socket ring, a title accent).
fn issue_band(ix: u32, node: &CanvasNode, actions: &RowActions) -> AnyElement {
    let Some((at, first, count)) = node.band() else { return div().into_any_element() };
    let more = count - 1;
    let (glyph, ink) = if first.error { (Icon::ErrorCircle, ColorRole::Error) } else { (Icon::Warning, ColorRole::Warn) };
    let message: SharedString = if more > 0 { format!("{} (+{more} more)", first.message).into() } else { first.message.clone() };
    let fill = theme::hsla(tk::color(tk::canvas::NODE_BODY_ROLE).mix(tk::color(ink), tk::canvas::ISSUE_FILL));
    let key = |n: u64| ElementId::NamedInteger("issue".into(), (u64::from(ix) << 8) | n);
    let (act_log, act_fix) = (actions.act.clone(), actions.act.clone());
    let (act_locate, act_download) = (actions.act.clone(), actions.act.clone());
    let download = node.issues.iter().position(|i| i.download.is_some()).map(|n| {
        button(key(3), "Download…".into(), true).on_click(move |_, window, cx| act_download(RowAct::Download(ix, n), window, cx))
    });
    let locate = node.issues.iter().position(|i| i.locate.is_some()).map(|n| {
        button(key(2), "Locate\u{2026}".into(), first.fix.is_none()).on_click(move |_, window, cx| act_locate(RowAct::Locate(ix, n), window, cx))
    });
    let fix = first.fix.as_ref().map(|(text, _)| {
        button(key(0), text.clone(), true).on_click(move |_, window, cx| act_fix(RowAct::Fix(ix, at), window, cx))
    });
    div()
        .h(rem_of(rows::issue_height()))
        .flex_none()
        .flex()
        .flex_col()
        .gap(rem_space(Space::Xs))
        .px(rem_space(Space::S))
        .py(rem_space(Space::S))
        .bg(fill)
        .child(
            div()
                .h(rem_of(tk::canvas::ISSUE_LINES as f32 * rows::line()))
                .flex_none()
                .flex()
                .gap(rem_space(Space::Xs))
                .overflow_hidden()
                .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
                .text_color(theme::color(ColorRole::Foreground))
                .child(icon_rem(glyph, Size::IconSmall, ink).mt(rem_of((rows::line() - tk::size(Size::IconSmall)) / 2.0)))
                .child(div().flex_1().min_w_0().line_clamp(tk::canvas::ISSUE_LINES).child(message)),
        )
        .child(
            div()
                .flex()
                .gap(rem_space(Space::Xs))
                .children(fix)
                .children(download)
                .children(locate)
                .child(button(key(1), "Show in log".into(), false).on_click(move |_, window, cx| act_log(RowAct::ShowLog, window, cx))),
        )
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
    let live = input.widget.as_ref().filter(|_| !input.linked);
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
    let name = if input.linked {
        label(input.port.label.clone(), None).flex_1()
    } else {
        label(input.port.label.clone(), Some(label_width))
    };
    let first = div().h(rem_size(Size::NodeRow)).flex_none().flex().items_center().gap(rem_space(Space::S)).px(rem_space(Space::M)).relative().children(input.changed.then(|| changed_dot(node, ix, i))).child(name);
    let first = first.children(control.map(|(_, e)| e));
    let frame = frame.child(first);
    if matches!(live, Some(WidgetKind::File { .. })) { drop_target(frame, key, ctx.actions).into_any_element() } else { frame.into_any_element() }
}

/// A painted node's media slot, laid out alone at the slot's rectangle (the compact level of detail).
pub fn media_only(ix: u32, host: &Entity<crate::media::NodeMedia>) -> AnyElement {
    div().id(ElementId::NamedInteger("media".into(), u64::from(ix))).size_full().overflow_hidden().child(host.clone()).into_any_element()
}

pub fn card(ctx: &CardCtx, ix: u32, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let (_, body_fill) = fills(node.label);
    let fit = super::header::fit(window, node);
    let shell = div()
        .id(ElementId::NamedInteger("node".into(), u64::from(ix)))
        .size_full()
        .flex()
        .flex_col()
        .rounded(rem_radius(Radius::Medium))
        .bg(body_fill)
        .border_1()
        .border_color(theme::color(border_role(node, ctx.hovered == Some(ix))))
        .overflow_hidden()
        .text_color(theme::color(ColorRole::Foreground))
        .child(title_band(node, ctx.renaming != Some(ix), &fit));
    if node.collapsed {
        return shell.into_any_element();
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
    if let Some(band) = node.slots.issues {
        parts.push((band.top, issue_band(ix, node, ctx.actions)));
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    shell.children(parts.into_iter().map(|(_, e)| e)).into_any_element()
}
