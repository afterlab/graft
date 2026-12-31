//! The control of an Asset node: the picture of what it gives, what it is, and the buttons that help when the asset is not
//! here or has changed. `asset_node::layout` places the parts.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::chips;
use super::{RowAct, RowCtx};
use crate::assets_tab::thumbs::{self, Small};
use crate::canvas::asset_node::{AssetView, Part, layout};
use crate::canvas::names::Way;
use crate::gallery::pictures;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_space};
use std::sync::Arc;

/// The picture of an Asset node, read in one size for every zoom.
pub(crate) fn picture(view: &AssetView, window: &Window, cx: &mut App) -> Option<Arc<RenderImage>> {
    let (face, _) = view.face.as_ref()?;
    let Some(Small::Picture(path)) = thumbs::of(&view.id, face, window, cx) else { return None };
    let wide = px(tk::size(Size::NodeCardWidth));
    pictures::part_of(&path, pictures::Part::Upper, size(wide, wide * tk::canvas::ASSET_PICTURE_ASPECT), window, cx)
}

pub(super) fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let super::WidgetKind::Asset { view } = row.kind else { return div().into_any_element() };
    let view = view.as_deref();
    let (parts, height) = layout(view, row.width - 2.0 * tk::space(Space::M));
    let mut drawn = Vec::new();
    for (n, (part, at)) in parts.into_iter().enumerate() {
        let base = div().absolute().left(rem_of(at.origin.x)).top(rem_of(at.origin.y)).w(rem_of(at.size.width)).h(rem_of(at.size.height));
        let Some(act) = part.act() else {
            let Some(view) = view else { continue };
            drawn.push(match part {
                Part::Picture if view.missing => lost(base, view),
                Part::Picture => shown(base, view, window, cx),
                _ => about(base, view),
            });
            continue;
        };
        let (key, does) = (row.key, row.actions.act.clone());
        let stop = row.actions.numbers.stop(chips::stop(key, n), cx);
        let ringed = stop.is_focused(window);
        let way = match &part {
            Part::Press(way) => Some(way.clone()),
            _ => None,
        };
        let label: SharedString = match (&way, view) {
            (Some(Way::Choose), None) => "Choose an asset…".into(),
            (Some(way), _) => way.label(),
            (None, _) => "Choose another asset".into(),
        };
        // The way out of a problem is the one to take.
        let first = way == Some(Way::Import);
        let (fill, ink) = if first { (ColorRole::Accent, ColorRole::OnAccent) } else { (ColorRole::SurfaceRaised, ColorRole::Foreground) };
        let button = base
            .id(ElementId::NamedInteger("asset-part".into(), (u64::from(key.0) << 24) | (u64::from(key.1) << 8) | n as u64))
            .debug_selector(move || if way.is_none() { "asset-swap".into() } else { format!("asset-way-{n}") })
            .role(Role::Button)
            .aria_label(label.clone())
            .flex()
            .items_center()
            .justify_center()
            .gap(rem_space(Space::Xs))
            .rounded(rem_radius(Radius::Small))
            .border_1()
            .border_color(theme::color(if ringed { if first { ColorRole::Foreground } else { ColorRole::Accent } } else if first { ColorRole::Accent } else { ColorRole::BorderHover }))
            .bg(theme::color(fill))
            .hover(|s| s.opacity(tk::assets::TEXT_INK))
            .cursor_pointer()
            .type_role_rem(tk::canvas::CHIP_BUTTON_TYPE)
            .text_color(theme::color(ink))
            .child(div().absolute().size_0().track_focus(&stop))
            .map(|d| match part {
                Part::Swap => {
                    let tip = label.clone();
                    d.child(icon_rem(Icon::Swap, Size::IconSmall, ColorRole::Foreground)).tooltip(move |window, cx| crate::popup::tooltip(tip.clone(), window, cx))
                }
                _ => d.children(first.then(|| icon_rem(Icon::Download, Size::IconSmall, ColorRole::OnAccent))).child(div().truncate().child(label)),
            })
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(move |_, window, cx| does(RowAct::Name(key, act.clone()), window, cx));
        drawn.push(button.into_any_element());
    }
    div().relative().flex_none().w_full().h(rem_of(height)).children(drawn).into_any_element()
}

fn about(base: Div, view: &AssetView) -> AnyElement {
    let text: SharedString = view.about().into();
    let ink = if view.problem.is_some() { ColorRole::Error } else { ColorRole::Muted };
    let tip = text.clone();
    base.id("asset-about")
        .role(Role::Paragraph)
        .aria_label(text.clone())
        .px(rem_space(Space::Xxs))
        .type_role_rem(TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(div().truncate().child(text))
        .tooltip(move |window, cx| crate::popup::tooltip(tip.clone(), window, cx))
        .into_any_element()
}

fn shown(base: Div, view: &AssetView, window: &mut Window, cx: &mut App) -> AnyElement {
    let radius = rem_radius(Radius::Small);
    let field = base.id("asset-picture").role(Role::Image).rounded(radius).overflow_hidden().bg(theme::color(ColorRole::Field));
    let Some((face, label)) = view.face.clone() else { return field.aria_label("No files").into_any_element() };
    let small = thumbs::of(&view.id, &face, window, cx);
    let inside = match &small {
        Some(Small::Picture(_)) => picture(view, window, cx).map(|p| img(p).size_full().object_fit(ObjectFit::Cover).rounded(radius).into_any_element()),
        Some(Small::Wave(peaks)) => Some(div().size_full().bg(thumbs::sound_field()).p(rem_space(Space::S)).child(thumbs::wave(peaks.clone(), thumbs::sound_ink())).into_any_element()),
        Some(Small::Text(text, _)) => Some(div().size_full().p(rem_space(Space::S)).type_role_rem(TypeRole::Value).child(text.clone()).into_any_element()),
        Some(Small::None) => {
            let glyph = crate::assets_tab::words::file_icon(face.kind);
            Some(div().size_full().flex().items_center().justify_center().child(icon_rem(glyph, Size::IconLarge, ColorRole::Muted)).into_any_element())
        }
        None => None,
    };
    let plate = div()
        .absolute()
        .left(rem_space(Space::S))
        .bottom(rem_space(Space::S))
        .max_w(relative(0.7))
        .px(rem_space(Space::Xs) * 1.5)
        .py(rem_space(Space::Xxs))
        .rounded(radius)
        .bg(theme::color(ColorRole::Background).opacity(tk::canvas::ASSET_PLATE))
        .type_role_rem(TypeRole::UiSmallStrong)
        .text_color(theme::color(ColorRole::Foreground))
        .truncate()
        .child(label.clone());
    field.aria_label(format!("@{}, {label}", view.name)).children(inside).child(plate).into_any_element()
}

/// The asset is not on this PC.
fn lost(base: Div, view: &AssetView) -> AnyElement {
    let (what, held) = (format!("@{} is not on this PC", view.name), view.lost());
    base.id("asset-lost")
        .role(Role::Alert)
        .aria_label(format!("{what}. {held}"))
        .rounded(rem_radius(Radius::Small))
        .border_1()
        .border_dashed()
        .border_color(theme::color(ColorRole::Error))
        .bg(theme::color(ColorRole::Field))
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(rem_space(Space::S))
        .p(rem_space(Space::S))
        .child(icon_rem(Icon::ErrorCircle, Size::IconLarge, ColorRole::Error))
        .child(div().w_full().truncate().text_center().type_role_rem(tk::canvas::NODE_LABEL_TYPE).text_color(theme::color(ColorRole::Foreground)).child(what))
        .child(div().w_full().text_center().type_role_rem(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(held))
        .into_any_element()
}
