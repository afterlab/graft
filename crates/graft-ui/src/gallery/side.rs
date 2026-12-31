//! The list of places at the left of a page: one stop of the Tab key, where Up and Down go from place to place. In a
//! narrow window it shows the icons only.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use crate::icons::{Icon, icon};
use crate::popup;
use crate::theme::{self, StyledExt};

/// One place.
pub struct Item {
    pub id: &'static str,
    pub icon: Icon,
    pub label: SharedString,
    pub count: Option<usize>,
    /// Stands under the place above it.
    pub sub: bool,
    /// A line above it.
    pub apart: bool,
}

impl Item {
    pub fn new(id: &'static str, icon: Icon, label: impl Into<SharedString>) -> Self {
        Self {
            id,
            icon,
            label: label.into(),
            count: None,
            sub: false,
            apart: false,
        }
    }

    pub fn count(mut self, count: usize) -> Self {
        self.count = Some(count);
        self
    }

    pub fn sub(mut self) -> Self {
        self.sub = true;
        self
    }

    pub fn apart(mut self) -> Self {
        self.apart = true;
        self
    }
}

fn line(item: &Item, on: bool, ringed: bool, narrow: bool) -> Stateful<Div> {
    let ink = match (on, item.sub) {
        (false, true) => tk::ColorRole::Muted,
        _ => tk::ColorRole::Foreground,
    };
    let (label, count) = (item.label.clone(), item.count);
    let said = match count {
        Some(count) => format!("{label}, {count}"),
        None => label.to_string(),
    };
    let tip = label.clone();
    let id = item.id;
    div()
        .id(id)
        .debug_selector(move || format!("side-{id}"))
        .aria_label(said)
        .h(theme::scaled(tk::library::SIDE_ROW))
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(match ringed {
            true => theme::color(tk::ColorRole::Accent),
            false => transparent_black(),
        })
        .cursor_pointer()
        .text_color(theme::color(ink))
        .when(on, |d| d.bg(theme::hsla(tk::selection_wash())))
        .when(!on, |d| {
            d.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        })
        .child(icon(item.icon, tk::Size::Icon, ink))
        .when(narrow, |d| {
            d.justify_center()
                .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
        })
        .when(!narrow, |d| {
            d.when(item.sub, |d| d.pl(theme::px_space(tk::Space::Xl)))
                .child(div().flex_1().min_w_0().truncate().child(label))
                .children(count.map(|n| {
                    div()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(n.to_string())
                }))
        })
}

/// The places, the one called `on` in use; `foot` stands at the bottom, each a button of its own. `go` is told where to.
pub fn side(
    name: &'static str,
    items: &[Item],
    foot: &[Item],
    on: &str,
    narrow: bool,
    focus: &FocusHandle,
    window: &Window,
    go: impl Fn(&'static str, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let go: Rc<dyn Fn(&'static str, &mut Window, &mut App)> = Rc::new(go);
    let press = |id: &'static str| {
        let go = go.clone();
        move |_: &ClickEvent, window: &mut Window, cx: &mut App| go(id, window, cx)
    };
    let ringed = focus.is_focused(window) && window.last_input_was_keyboard();
    let ids: Vec<&'static str> = items.iter().map(|i| i.id).collect();
    let at = ids.iter().position(|id| *id == on);
    let count = items.len();
    let rule = || {
        div()
            .flex_none()
            .h(theme::px_size(tk::Size::Hairline))
            .m(theme::px_space(tk::Space::S))
            .bg(theme::color(tk::ColorRole::Border))
    };
    let mut list = div()
        .id("side-list")
        .role(Role::TabList)
        .aria_orientation(accesskit::Orientation::Vertical)
        .aria_label(name)
        .track_focus(focus)
        .tab_index(0)
        .flex()
        .flex_col();
    for (ix, item) in items.iter().enumerate() {
        let on = at == Some(ix);
        list = list.children(item.apart.then(rule)).child(
            line(item, on, on && ringed, narrow)
                .role(Role::Tab)
                .aria_selected(on)
                .aria_position_in_set(ix + 1)
                .aria_size_of_set(count)
                .on_click(press(item.id)),
        );
    }
    let step = go.clone();
    let list = list.on_key_down(move |e, window, cx| {
        let last = ids.len().saturating_sub(1);
        let to = match (e.keystroke.key.as_str(), at) {
            ("down", at) => at.map_or(0, |at| (at + 1).min(last)),
            ("up", at) => at.unwrap_or(0).saturating_sub(1),
            ("home", _) => 0,
            ("end", _) => last,
            _ => return,
        };
        cx.stop_propagation();
        if let Some(id) = ids.get(to) {
            step(id, window, cx);
        }
    });
    let foot = foot.iter().map(|item| {
        line(item, false, false, narrow)
            .role(Role::Button)
            .tab_index(0)
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_click(press(item.id))
    });
    let width = match narrow {
        true => tk::library::SIDE_ICONS,
        false => tk::library::SIDE_WIDTH,
    };
    div()
        .id("side")
        .w(theme::scaled(width))
        .h_full()
        .flex_none()
        .flex()
        .flex_col()
        .justify_between()
        .overflow_y_scroll()
        .py(theme::px_space(tk::Space::M))
        .px(theme::px_space(tk::Space::S))
        .border_r_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .bg(theme::color(tk::ColorRole::Surface))
        .child(list)
        .child(
            div()
                .flex_none()
                .pt(theme::px_space(tk::Space::M))
                .flex()
                .flex_col()
                .children(foot),
        )
}
