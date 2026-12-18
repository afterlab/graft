//! The option list a rem select trigger opens: a popup under the trigger at the window's own type
//! scale (not the canvas zoom, so it reads at every zoom), one row per option with the current
//! one checked and the keyboard-highlighted one lit. The canvas view owns its state ([`Menu`]):
//! it closes on a pick, Escape, a press outside it or any pan or zoom.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use std::rc::Rc;

use super::controls::Key;
use super::geometry;
use super::model::{SeedMode, Value, WidgetKind};
use super::view::CanvasView;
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
#[cfg(feature = "dev")]
pub fn first_row_centre() -> Pixels {
    px_size(Size::Hairline) + px_space(Space::Xxs) + row_height() / 2.0
}

pub struct MenuView<'a> {
    pub menu: &'a Menu,
    pub options: &'a [SharedString],
    /// The option picked now (a value that is none of them has none).
    pub current: Option<usize>,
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
            .child(div().w(px_size(Size::IconSmall)).flex_none().when(Some(i) == m.current, |d| d.child(icon(Icon::Check, Size::IconSmall, ColorRole::Accent))))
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

impl CanvasView {
    /// Open the option list of a select row, or close it when it is already open.
    pub(super) fn toggle_menu(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        if self.menu.as_ref().is_some_and(|m| m.key == key) {
            self.close_menu(window, cx);
            return;
        }
        if self.is_variable_row(key) {
            self.refresh_variables(cx);
        }
        let current = self.menu_current(key);
        let menu = Menu { key, highlight: current.unwrap_or(0), viewport: self.viewport, focus: cx.focus_handle() };
        window.focus(&menu.focus, cx);
        self.menu = Some(menu);
        self.actions.menu_open.set(Some(key));
        #[cfg(feature = "dev")]
        if self.options.harness.probe {
            self.probe_menu();
        }
        cx.notify();
    }

    pub(super) fn close_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.menu.take().is_some() {
            self.actions.menu_open.set(None);
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    /// A press outside the open list closes it, except on its own trigger, whose click toggles.
    pub(super) fn dismiss_menu(&mut self, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let on_trigger = match (self.menu.as_ref(), self.shared.bounds.get()) {
            (Some(m), Some(canvas)) => self.trigger_bounds(m.key, canvas).contains(&at),
            _ => false,
        };
        if !on_trigger {
            self.close_menu(window, cx);
        }
    }

    fn pick(&mut self, choice: usize, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(key) = self.menu.as_ref().map(|m| m.key) {
            self.close_menu(window, cx);
            if self.is_seed_row(key) {
                self.set_seed_mode(key, SeedMode::ALL[choice.min(SeedMode::ALL.len() - 1)], cx);
            } else if self.is_variable_row(key) {
                if let Some(name) = self.variable_name_at(choice) {
                    self.set_value(key, Value::Text(name.into()), window, cx);
                }
            } else {
                self.set_value(key, Value::Choice(choice), window, cx);
            }
        }
    }

    fn is_variable_row(&self, key: Key) -> bool {
        matches!(self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget, Some(WidgetKind::Variable))
    }

    fn is_seed_row(&self, key: Key) -> bool {
        matches!(self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget, Some(WidgetKind::Seed))
    }

    /// The option picked now: the select's choice or the seed's mode.
    fn menu_current(&self, key: Key) -> Option<usize> {
        let graph = self.shared.graph.borrow();
        let row = &graph.nodes[key.0 as usize].inputs[key.1 as usize];
        match (&row.widget, &row.value) {
            (Some(WidgetKind::Seed), _) => Some(row.seed_mode.index()),
            (Some(WidgetKind::Variable), Value::Text(t)) => self.actions.variables.borrow().iter().position(|v| v.name == t.as_ref()),
            (_, Value::Choice(i)) => Some(*i),
            _ => None,
        }
    }

    /// The list a row opens: a select's options, or the three seed modes.
    fn select_options(&self, key: Key) -> Option<Rc<[SharedString]>> {
        match &self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget {
            Some(WidgetKind::Select { options }) => Some(options.clone()),
            Some(WidgetKind::Seed) => Some(SeedMode::ALL.iter().map(|m| SharedString::from(m.label())).collect()),
            Some(WidgetKind::Variable) => Some(self.variable_options()),
            _ => None,
        }
    }

    fn menu_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(key) = self.menu.as_ref().map(|m| m.key) else { return };
        let count = self.select_options(key).map_or(0, |o| o.len());
        match key_of(e) {
            MenuKey::Close => self.close_menu(window, cx),
            MenuKey::Move(d) if count > 0 => {
                if let Some(menu) = self.menu.as_mut() {
                    menu.highlight = (menu.highlight as isize + d).rem_euclid(count as isize) as usize;
                }
                cx.notify();
            }
            MenuKey::Pick => {
                let choice = self.menu.as_ref().map_or(0, |m| m.highlight);
                self.pick(choice, window, cx);
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    /// The trigger of a select row on screen.
    fn trigger_bounds(&self, key: Key, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        let graph = self.shared.graph.borrow();
        self.viewport.rect_to_screen(geometry::control_rect(&graph.nodes[key.0 as usize], key.1 as usize), canvas)
    }

    /// `--probe`: where the open list's options are, so evidence scripts can click one.
    #[cfg(feature = "dev")]
    fn probe_menu(&self) {
        let (Some(menu), Some(canvas)) = (self.menu.as_ref(), self.shared.bounds.get()) else { return };
        let (at, width) = placement(self.trigger_bounds(menu.key, canvas));
        let pitch = row_height();
        let first = at.y + first_row_centre();
        let items = self.select_options(menu.key).map_or(0, |o| o.len());
        let r = |v: Pixels| f32::from(v).round() as i32;
        println!("probe menu key={}.{} items={items} x={} y0={} pitch={}", menu.key.0, menu.key.1, r(at.x + width / 2.0), r(first), r(pitch));
    }

    pub(super) fn menu_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.menu.as_ref()?;
        let canvas = self.shared.bounds.get()?;
        let options = self.select_options(menu.key)?;
        let current = self.menu_current(menu.key);
        let (a, b, c) = (cx.entity().downgrade(), cx.entity().downgrade(), cx.entity().downgrade());
        Some(render(MenuView {
            menu,
            options: &options,
            current,
            trigger: self.trigger_bounds(menu.key, canvas),
            pick: Rc::new(move |i, window, cx| {
                a.update(cx, |v, cx| v.pick(i, window, cx)).ok();
            }),
            key_down: Rc::new(move |e, window, cx| {
                b.update(cx, |v, cx| v.menu_key(e, window, cx)).ok();
            }),
            dismiss: Rc::new(move |at, window, cx| {
                c.update(cx, |v, cx| v.dismiss_menu(at, window, cx)).ok();
            }),
        }))
    }
}
