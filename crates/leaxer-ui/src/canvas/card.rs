//! Node cards at the full level of detail: a div tree sized entirely in rems from the geometry
//! tokens, holding real controls. The canvas lays each card out at the bounds the geometry gives,
//! inside the rem-zoom wrapper.

use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::controls::{self, RowActions, RowCtx, WidgetCache, WidgetSet};
use super::geometry;
use super::model::CanvasGraph;
use super::paint::fills;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

pub struct CardCtx<'a> {
    pub graph: &'a CanvasGraph,
    pub set: WidgetSet,
    pub actions: &'a RowActions,
    pub hovered: Option<u32>,
}

pub fn card(ctx: &CardCtx, ix: u32, cache: &mut WidgetCache, window: &mut Window, cx: &mut App) -> AnyElement {
    let node = &ctx.graph.nodes[ix as usize];
    let border = if ctx.hovered == Some(ix) { ColorRole::BorderHover } else { ColorRole::Border };
    let label_width = rem_of((node.width - 2.0 * geometry::row_inset()) * tk::canvas::LABEL_SHARE);
    let row = || div().h(rem_size(Size::NodeRow)).flex_none().flex().items_center().px(rem_space(Space::M));
    let (title_fill, body_fill) = fills(node.label);
    let title = div()
        .h(rem_size(Size::NodeTitleBand))
        .flex_none()
        .flex()
        .items_center()
        .justify_between()
        .gap(rem_space(Space::Xs))
        .px(rem_space(Space::S))
        .bg(title_fill)
        .type_role_rem(TypeRole::Ui)
        .text_color(theme::color(ColorRole::Foreground))
        .child(div().min_w_0().truncate().child(node.title.clone()))
        .children(node.locked.then(|| icon_rem(Icon::Lock, Size::IconSmall, ColorRole::Muted)));
    let shell = div()
        .id(ElementId::NamedInteger("node".into(), u64::from(ix)))
        .size_full()
        .flex()
        .flex_col()
        .rounded(rem_radius(Radius::Medium))
        .bg(body_fill)
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden()
        .text_color(theme::color(ColorRole::Foreground))
        .child(title);
    if node.collapsed {
        return shell.into_any_element();
    }
    let outputs = node.outputs.iter().map(|p| {
        row().justify_end().type_role_rem(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(p.name.clone())
    });
    let mut inputs = Vec::with_capacity(node.inputs.len());
    for (i, input) in node.inputs.iter().enumerate() {
        let key = (ix, i as u16);
        let label = div()
            .w(label_width)
            .flex_none()
            .min_w_0()
            .truncate()
            .type_role_rem(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Muted))
            .child(input.port.name.clone());
        let control = input.widget.as_ref().filter(|_| ctx.graph.input_link(ix, i as u16).is_none()).map(|kind| {
            let state = cache.ensure(key, ctx.set, kind, &input.value, window, cx);
            controls::control(ctx.set, RowCtx { key, kind, value: &input.value, state, actions: ctx.actions }, window, cx)
        });
        inputs.push(row().gap(rem_space(Space::S)).child(label).children(control));
    }
    shell
        .children(outputs)
        .children(inputs)
        .into_any_element()
}
