//! The option list a rem select trigger opens: a popup under the trigger at the window's own type
//! scale (not the canvas zoom, so it reads at every zoom), one row per option with the current
//! one checked and the keyboard-highlighted one lit. The canvas view owns its state ([`Menu`]):
//! it closes on a pick, Escape, a press outside it or any pan or zoom.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use std::rc::Rc;

use super::controls::Key;
use super::viewport::Viewport;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// An open option list: the row it belongs to, the highlighted option, the view it opened in
/// (any pan or zoom closes it) and the focus handle that takes its keys.
pub struct Menu {
    pub key: Key,
    pub highlight: usize,
    pub viewport: Viewport,
    pub focus: FocusHandle,
}

/// What a key press does to an open list.
pub enum MenuKey {
    Close,
    Move(isize),
    Pick,
    Other,
}

pub fn key_of(e: &KeyDownEvent) -> MenuKey {
    match e.keystroke.key.as_str() {
        "escape" => MenuKey::Close,
        "up" => MenuKey::Move(-1),
        "down" => MenuKey::Move(1),
        "enter" | "space" => MenuKey::Pick,
        _ => MenuKey::Other,
    }
}

/// Where the list opens: under the trigger, at least `MenuMinWidth` wide.
pub fn placement(trigger: Bounds<Pixels>) -> (Point<Pixels>, Pixels) {
    let at = point(trigger.left(), trigger.bottom() + px_space(Space::Xxs));
    (at, trigger.size.width.max(px_size(Size::MenuMinWidth)))
}

/// Height of one option row (window px).
pub fn row_height() -> Pixels {
    px_size(Size::Control)
}

/// Centre of the first option row below the list's top edge (border and padding first).
pub fn first_row_centre() -> Pixels {
    px_size(Size::Hairline) + px_space(Space::Xxs) + row_height() / 2.0
}

pub struct MenuView<'a> {
    pub menu: &'a Menu,
    pub options: &'a [SharedString],
    pub current: usize,
    pub trigger: Bounds<Pixels>,
    pub pick: Rc<dyn Fn(usize, &mut Window, &mut App)>,
    pub key_down: Rc<dyn Fn(&KeyDownEvent, &mut Window, &mut App)>,
    /// A press outside the list (at this window position).
    pub dismiss: Rc<dyn Fn(Point<Pixels>, &mut Window, &mut App)>,
}

pub fn render(m: MenuView) -> AnyElement {
    let (at, width) = placement(m.trigger);
    let rows = m.options.iter().enumerate().map(|(i, label)| {
        let pick = m.pick.clone();
        let lit = i == m.menu.highlight;
        div()
            .id(ElementId::NamedInteger("canvas-menu-item".into(), i as u64))
            .h(row_height())
            .px(px_space(Space::S))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(div().w(px_size(Size::IconSmall)).flex_none().when(i == m.current, |d| d.child(icon(Icon::Check, Size::IconSmall, ColorRole::Accent))))
            .child(div().flex_1().min_w_0().truncate().child(label.clone()))
            .on_click(move |_, window, cx| pick(i, window, cx))
    });
    deferred(
        anchored().position(at).snap_to_window_with_margin(px_space(Space::S)).child(
            div()
                .id("canvas-menu")
                .key_context("CanvasMenu")
                .track_focus(&m.menu.focus)
                .occlude()
                .on_key_down(move |e, window, cx| (m.key_down)(e, window, cx))
                .on_mouse_down_out(move |e, window, cx| (m.dismiss)(e.position, window, cx))
                .w(width)
                .p(px_space(Space::Xxs))
                .flex()
                .flex_col()
                .rounded(px_radius(Radius::Medium))
                .bg(theme::color(ColorRole::SurfaceRaised))
                .border_1()
                .border_color(theme::color(ColorRole::Border))
                .elevation(Elevation::Popup)
                .type_role(TypeRole::Ui)
                .text_color(theme::color(ColorRole::Foreground))
                .children(rows),
        ),
    )
    .with_priority(1)
    .into_any_element()
}
