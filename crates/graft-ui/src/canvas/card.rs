//! Node cards at the full level of detail: a div tree sized entirely in rems from the geometry
//! tokens, holding real controls. The canvas lays each card out at the bounds the geometry gives,
//! inside the rem-zoom wrapper. Every part sits at the top `rows::Slots` gives it, so the painted
//! levels of detail, the sockets and the hit-testing agree with the card. The canvas paints the border over
//! it (`borders`), so it takes no room here.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space};

use super::controls::{self, RowAct, RowActions, RowCtx, WidgetCache, WidgetSet, rich};
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, MediaSpec, PortSpec, RowEdit, Side, Socket, Value, WidgetKind};
use super::paint::fills;
use super::rows;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

pub struct CardCtx<'a> {
    pub graph: &'a CanvasGraph,
    pub set: WidgetSet,
    pub actions: &'a RowActions,
    /// The media slots by node (previews, compares, loader files).
    pub media: &'a std::collections::HashMap<u32, Entity<crate::media::NodeMedia>>,
    /// The node whose title an open rename field stands in for (its title is left out).
    pub renaming: Option<u32>,
}

/// The header: the collapse chevron, the semibold title, the muted category, the lock glyph's room and the
/// info icon (the hover card with the node's description), over a hairline (none when collapsed to the header).
fn title_band(ix: u32, node: &CanvasNode, title: bool, fit: &super::header::HeaderFit, actions: &RowActions) -> Div {
    let (fill, _) = fills(node);
    // The card clips its children to its box, not its rounded corners: the band rounds its own top corners
    // (all four when the node is collapsed to it).
    let radius = rem_of(tk::canvas::NODE_RADIUS);
    let act = actions.act.clone();
    let (caret, tip) = if node.collapsed { (Icon::CaretRight, "Expand") } else { (Icon::CaretDown, "Collapse") };
    let chevron = div()
        .id(ElementId::NamedInteger("collapse".into(), u64::from(ix)))
        .w(rem_size(Size::IconSmall))
        .h(rem_size(Size::Icon))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .child(icon_rem(caret, Size::IconSmall, ColorRole::Muted))
        .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip).build(window, cx))
        .on_click(move |_, window, cx| act(RowAct::Collapse(ix), window, cx));
    // The hover card opens over it (`hovercard`).
    let info = (!node.summary.is_empty()).then(|| {
        div()
            .id(ElementId::NamedInteger("info".into(), u64::from(ix)))
            .size(rem_size(Size::Icon))
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .child(icon_rem(Icon::Info, Size::Icon, ColorRole::Muted))
    });
    div()
        .h(rem_size(Size::NodeTitleBand))
        .rounded_t(radius)
        .when(node.collapsed, |d| d.rounded_b(radius))
        .when(!node.collapsed, |d| d.border_b(px(tk::size(Size::Hairline))).border_color(theme::color(tk::canvas::NODE_RULE_ROLE)))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::S))
        .px(rem_of(geometry::header_pad()))
        .bg(fill)
        .text_color(theme::color(ColorRole::Foreground))
        .child(chevron)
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
        // The warning, lock or missing-plugin glyph is painted over the card at `geometry::lock_center`: the header keeps its room.
        .children(node.marked().then(|| div().flex_none().size(rem_size(Size::IconSmall))))
        .children(info)
}

fn label(text: SharedString) -> Div {
    div().flex_none().min_w_0().truncate().type_role_rem(tk::canvas::NODE_LABEL_TYPE).text_color(theme::color(ColorRole::Muted)).child(text)
}

/// The small accent asterisk after a required input's label.
fn required_mark() -> Div {
    div().flex_none().type_role_rem(tk::canvas::NODE_REQUIRED_TYPE).text_color(theme::color(tk::canvas::NODE_REQUIRED_ROLE)).child(tk::canvas::NODE_REQUIRED_MARK)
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

/// The group a row's hover-only actions follow.
const ROW_GROUP: &str = "node-row";

/// A button at the end of a row, shown while the row is hovered.
fn row_button(id: &'static str, s: Socket, glyph: Icon, tip: SharedString, does: RowAct, actions: &RowActions) -> Stateful<Div> {
    let act = actions.act.clone();
    div()
        .id(ElementId::NamedInteger(id.into(), row_id(s)))
        .size(rem_size(Size::Icon))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(rem_radius(Radius::Small))
        .cursor_pointer()
        .invisible()
        .group_hover(ROW_GROUP, |s| s.visible())
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(icon_rem(glyph, Size::IconSmall, ColorRole::Muted))
        .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx))
        .on_click(move |_, window, cx| act(does.clone(), window, cx))
}

/// A number for the element ids of one row.
fn row_id(s: Socket) -> u64 {
    (u64::from(s.node) << 17) | (u64::from(s.index) << 1) | u64::from(s.side == Side::Output)
}

/// The hover buttons of a row: Remove for a part that can go, the socket menu and Remove for a subgraph
/// socket (Remove farthest from the socket), else Reset for a changed value.
fn row_buttons(port: &PortSpec, s: Socket, changed: bool, actions: &RowActions) -> Vec<Stateful<Div>> {
    let tip: SharedString = format!("Remove {}", port.label).into();
    let remove = || row_button("row-remove", s, Icon::Close, tip.clone(), RowAct::Remove(s), actions);
    match &port.edit {
        RowEdit::Part { removable: true } => vec![remove()],
        RowEdit::Socket => {
            let more = row_button("row-more", s, Icon::More, "Rename, move or remove".into(), RowAct::SocketMenu(s), actions);
            if s.side == Side::Input { vec![more, remove()] } else { vec![remove(), more] }
        }
        _ if changed => vec![row_button("reset", s, Icon::Undo, "Reset to default".into(), RowAct::Reset((s.node, s.index)), actions)],
        _ => Vec::new(),
    }
}

/// The "+" row that ends a list.
fn add_row(text: SharedString, s: Socket, actions: &RowActions) -> AnyElement {
    let act = actions.act.clone();
    let plus = icon_rem(Icon::Plus, Size::IconSmall, ColorRole::Faint);
    let right = s.side == Side::Output;
    div()
        .id(ElementId::NamedInteger("row-add".into(), row_id(s)))
        .h(rem_size(Size::NodeRow))
        .flex_none()
        .flex()
        .items_center()
        .when(right, |d| d.flex_row_reverse())
        .gap(rem_space(Space::Xs))
        .px(rem_space(Space::M))
        .cursor_pointer()
        .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
        .text_color(theme::color(ColorRole::Faint))
        .hover(|s| s.text_color(theme::color(ColorRole::Foreground)))
        .child(plus)
        .child(text)
        .on_click(move |_, window, cx| act(RowAct::Add(s), window, cx))
        .into_any_element()
}

/// One input row: a linked input (or one without a control) is its socket's label line; an input with a
/// control puts its label line (the caption: label, required mark, changed dot, hover actions) over the
/// full-width control.
fn input_row(ctx: &CardCtx, ix: u32, i: usize, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let input = &node.inputs[i];
    let key = (ix, i as u16);
    let height = geometry::input_span(node, i).map_or(0.0, |s| s.height);
    let mark = rows::required(input).then(required_mark);
    let frame = div().id(ElementId::NamedInteger("input".into(), (u64::from(ix) << 16) | i as u64)).h(rem_of(height)).flex_none().flex().flex_col().group(ROW_GROUP);
    let here = Socket { node: ix, side: Side::Input, index: i as u16 };
    if let Some(text) = input.port.adds() {
        return add_row(text.clone(), here, ctx.actions);
    }
    let mut buttons = row_buttons(&input.port, here, input.changed, ctx.actions);
    if matches!(input.widget, Some(WidgetKind::Prompt)) {
        buttons.push(row_button("row-large", here, Icon::Fit, "Open in a larger editor".into(), RowAct::LargePrompt(key), ctx.actions));
    }
    if !rows::captioned(input) {
        let line = div()
            .h(rem_size(Size::NodeRow))
            .flex_none()
            .flex()
            .items_center()
            .gap(rem_space(Space::Xs))
            .px(rem_space(Space::M))
            .child(label(input.port.label.clone()))
            .children(mark)
            .child(div().flex_1())
            .children(buttons);
        let note = input.note.clone().map(|n| {
            let id = ElementId::NamedInteger("input-note".into(), (u64::from(ix) << 16) | i as u64);
            div().id(id).role(Role::Paragraph).aria_label(n.clone()).px(rem_space(Space::M)).type_role_rem(tk::TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(div().truncate().child(n))
        });
        return frame.child(line).children(note).into_any_element();
    }
    // The media slot's drop zone and Choose button pick a loader's file: its row names the file, read-only.
    let picked_in_slot = matches!(&node.media, Some(MediaSpec::Loader { input: m, .. }) if *m == i);
    let live = input.widget.as_ref().filter(|_| !picked_in_slot);
    let control = live.map(|kind| {
        let state = cache.ensure(key, ctx.set, kind, &input.value, window, cx);
        let download = node.issues.iter().position(|n| n.download.is_some() && n.port.as_ref() == Some(&input.port.name));
        let row = RowCtx { row: input, width: node.width, key, kind, value: &input.value, state, download, actions: ctx.actions };
        (rich::curve_channels(&row).or_else(|| rich::prompt_notes(&row, window, cx)), controls::control(ctx.set, row, window, cx))
    });
    let (chips, control) = control.map_or((None, None), |(c, e)| (c, Some(e)));
    let picked = picked_in_slot.then(|| picked_file(&input.value)).flatten();
    let caption = div()
        .h(rem_size(Size::NodeCaption))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xs))
        .px(rem_space(Space::M))
        .child(label(input.port.label.clone()))
        .children(mark)
        .children(rows::says_empty(input).then(|| label("empty".into()).text_color(theme::color(ColorRole::Faint))))
        .children(input.changed.then(|| dot(ix, i)))
        .child(div().flex_1())
        .children(chips)
        .children(buttons);
    let inner = node.width - 2.0 * tk::space(Space::M);
    let names = input.named.as_ref().map(|n| controls::chips::chips(key, n, inner, ctx.actions, window, cx));
    let body = div().px(rem_space(Space::M)).children(control).children(names).children(picked.map(|p| div().h(rem_size(Size::NodeControl)).flex().items_center().child(p)));
    let frame = if rows::first_line(input) > 0.0 { frame.child(caption) } else { frame };
    let frame = frame.child(body);
    if matches!(live, Some(WidgetKind::File { .. })) { drop_target(frame, key, ctx.actions).into_any_element() } else { frame.into_any_element() }
}

/// The name of a loader's chosen file, in the label style (the media slot below picks it).
fn picked_file(value: &Value) -> Option<Div> {
    let Value::Text(path) = value else { return None };
    let name = std::path::Path::new(path.as_ref() as &str).file_name()?.to_string_lossy().into_owned();
    Some(label(name.into()).flex_1())
}

/// A painted node's media slot, laid out alone at the slot's rectangle (the compact level of detail).
pub fn media_only(ix: u32, host: &Entity<crate::media::NodeMedia>) -> AnyElement {
    div().id(ElementId::NamedInteger("media".into(), u64::from(ix))).size_full().overflow_hidden().child(host.clone()).into_any_element()
}

pub fn card(ctx: &CardCtx, ix: u32, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let (_, body_fill) = fills(node);
    let fit = super::header::fit(window, node, ctx.actions.zoom.get());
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
        .child(title_band(ix, node, ctx.renaming != Some(ix), &fit, ctx.actions));
    if node.collapsed {
        return shell.into_any_element();
    }
    let mut parts: Vec<(f32, AnyElement)> = Vec::new();
    for (i, p) in node.outputs.iter().enumerate() {
        let here = Socket { node: ix, side: Side::Output, index: i as u16 };
        let row = match p.adds() {
            Some(text) => add_row(text.clone(), here, ctx.actions),
            None => div()
                .id(ElementId::NamedInteger("output".into(), row_id(here)))
                .group(ROW_GROUP)
                .h(rem_size(Size::NodeRow))
                .flex_none()
                .flex()
                .items_center()
                .gap(rem_space(Space::Xs))
                .px(rem_space(Space::M))
                .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
                .text_color(theme::color(ColorRole::Muted))
                .children(row_buttons(p, here, false, ctx.actions))
                .child(div().flex_1())
                .child(label(p.label.clone()))
                .into_any_element(),
        };
        parts.push((node.slots.outputs + i as f32 * geometry::row_height(), row));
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
    let pad = div().flex_none().h(rem_of(tk::canvas::NODE_BODY_PAD));
    shell.child(pad).children(parts.into_iter().map(|(_, e)| e)).into_any_element()
}
