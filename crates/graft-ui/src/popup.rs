//! A small menu at a window position: the right-click menus of the panels' rows and the "..." buttons of
//! their headers. One is open at a time, drawn by the shell above everything else, with the rows of the
//! menu kit (`menu`), so it looks and behaves like the menu bar and the canvas menus.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use crate::actions::CloseOverlay;
use crate::menu::{self, Entry, Level, Mark, Nav, Spec, Stack};
use crate::theme;

type Run = Rc<dyn Fn(&mut Window, &mut App)>;
type Read = Rc<dyn Fn() -> bool>;

/// One row: a label and what a press does, or a separator.
#[derive(Clone)]
pub struct Item {
    label: SharedString,
    shortcut: Option<String>,
    check: Option<bool>,
    /// A toggle: its state is read at every draw, and pressing it leaves the menu open.
    toggle: Option<Read>,
    enabled: bool,
    run: Option<Run>,
}

impl Item {
    pub fn new(
        label: impl Into<SharedString>,
        run: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            shortcut: None,
            check: None,
            toggle: None,
            enabled: true,
            run: Some(Rc::new(run)),
        }
    }

    /// A checked row for one of several choices that may be on together: the menu stays open, so a few can be
    /// changed in one go. `on` tells the state, `flip` changes it.
    pub fn toggle(
        label: impl Into<SharedString>,
        on: impl Fn() -> bool + 'static,
        flip: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            toggle: Some(Rc::new(on)),
            ..Self::new(label, flip)
        }
    }

    pub fn separator() -> Self {
        Self {
            label: SharedString::default(),
            shortcut: None,
            check: None,
            toggle: None,
            enabled: false,
            run: None,
        }
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn checked(mut self, on: bool) -> Self {
        self.check = Some(on);
        self
    }

    /// The keys shown at the right of the row, as the panel binds them.
    pub fn keys(mut self, keys: impl Into<String>) -> Self {
        self.shortcut = Some(keys.into());
        self
    }

    #[cfg(test)]
    pub(crate) fn label(&self) -> &str {
        &self.label
    }

    #[cfg(test)]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[cfg(test)]
    pub(crate) fn is_checked(&self) -> bool {
        self.check == Some(true)
    }

    fn spec(&self) -> Spec {
        if self.run.is_none() {
            return Spec::separator();
        }
        Spec {
            label: self.label.to_string(),
            shortcut: self.shortcut.clone(),
            mark: self
                .toggle
                .as_ref()
                .map(|on| on())
                .or(self.check)
                .map_or(Mark::None, Mark::Check),
            submenu: false,
            separator: false,
            enabled: self.enabled,
        }
    }
}

/// A row by its place in the list; the last value is the separator.
#[derive(Clone, Copy, PartialEq)]
struct Row(usize);

impl Entry for Row {
    fn separator() -> Self {
        Row(usize::MAX)
    }

    fn opens_submenu(self) -> bool {
        false
    }
}

pub struct Popup {
    items: Vec<Item>,
    stack: Stack<Row>,
    /// What had the keyboard before; it gets it back.
    before: Option<FocusHandle>,
}

struct Current(Option<Entity<Popup>>);

impl Global for Current {}

/// Open a menu at `at` (window coordinates), closing the one that was open.
pub fn open(items: Vec<Item>, at: Point<Pixels>, window: &mut Window, cx: &mut App) {
    let before = window.focused(cx);
    let view = window.viewport_size();
    let popup = cx.new(|cx| {
        let rows: Vec<Row> = items
            .iter()
            .enumerate()
            .map(|(i, item)| match item.run {
                Some(_) => Row(i),
                None => Row::separator(),
            })
            .collect();
        let specs: Vec<Spec> = items.iter().map(Item::spec).collect();
        let mut stack = Stack::new(at, cx.focus_handle(), view);
        stack
            .levels
            .push(menu::layout(rows, &specs, at, None, false, view));
        Popup {
            items,
            stack,
            before,
        }
    });
    let focus = popup.read(cx).stack.focus.clone();
    window.focus(&focus, cx);
    // Opened on a press, the menu is in front of the panel pressed on: the same press must not hand the keyboard on to
    // that panel (`track_focus` takes it), or Esc and the arrows would act behind the menu.
    window.prevent_default();
    cx.set_global(Current(Some(popup)));
    window.refresh();
}

/// A tooltip for something that opens a menu or lies under one: nothing while a menu is open, since
/// it would cover the menu.
pub fn tooltip(text: impl Into<SharedString>, window: &mut Window, cx: &mut App) -> AnyView {
    if overlay(cx).is_some() {
        return cx.new(|_| gpui_kit::Empty).into();
    }
    let text = text.into();
    Tooltip::element(move |_, _| {
        div()
            .max_w(theme::px_size(tk::Size::ModelsInfoWidth))
            .child(text.clone())
    })
    .build(window, cx)
}

/// Where the open menu is, for the tests.
#[cfg(test)]
pub fn open_rect(cx: &App) -> Option<Bounds<Pixels>> {
    let popup = overlay(cx)?;
    popup.read(cx).stack.levels.first().map(menu::Level::rect)
}

/// Presses the row called `label` of the open menu, as a click does; false when there is none, or it is off.
#[cfg(test)]
pub fn press(label: &str, window: &mut Window, cx: &mut App) -> bool {
    let run = overlay(cx).and_then(|p| {
        let p = p.read(cx);
        p.items
            .iter()
            .find(|i| i.label == label && i.enabled)
            .and_then(|i| i.run.clone())
    });
    run.map(|run| run(window, cx)).is_some()
}

/// Which menu is open: what opened one can tell its own from the next.
pub fn current(cx: &App) -> Option<EntityId> {
    overlay(cx).map(|p| p.entity_id())
}

/// The open menu, for the shell to draw.
pub fn overlay(cx: &App) -> Option<Entity<Popup>> {
    cx.try_global::<Current>()?.0.clone()
}

impl Popup {
    fn close(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(focus) = self.before.take() {
            window.focus(&focus, cx);
        }
        cx.set_global(Current(None));
        window.refresh();
    }

    fn run(&mut self, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(item) = self.items.get(row).filter(|i| i.enabled) else {
            return;
        };
        let (run, stays) = (item.run.clone(), item.toggle.is_some());
        if !stays {
            self.close(window, cx);
        }
        if let Some(run) = run {
            // After this update, so the action may read or open anything, another menu too.
            window.defer(cx, move |window, cx| {
                run(window, cx);
                if stays {
                    window.refresh();
                }
            });
        }
    }

    fn key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        match self.stack.nav(key) {
            Nav::Pass | Nav::Side(_) | Nav::Open(_) => return false,
            Nav::Run(row) => self.run(row, window, cx),
            Nav::Close => self.close(window, cx),
            Nav::Moved => {}
        }
        cx.notify();
        true
    }
}

impl Render for Popup {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let level: &Level<Row> = &self.stack.levels[0];
        let rows: Vec<AnyElement> = self
            .items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let spec = item.spec();
                if spec.separator {
                    return menu::separator();
                }
                menu::row(("popup-row", i).into(), &spec, level.highlight == Some(i))
                    .on_mouse_move(cx.listener(move |this, e: &MouseMoveEvent, _, cx| {
                        this.stack.hover(0, i, e.position);
                        cx.notify();
                    }))
                    .on_click(cx.listener(move |this, _, window, cx| this.run(i, window, cx)))
                    .into_any_element()
            })
            .collect();
        let body = menu::body("popup".into(), level)
            .children(rows)
            .key_context("BarMenu")
            .track_focus(&self.stack.focus)
            .on_mouse_down_out(
                cx.listener(|this, _: &MouseDownEvent, window, cx| this.close(window, cx)),
            )
            .on_action(cx.listener(|this, _: &CloseOverlay, window, cx| this.close(window, cx)))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                if this.key(e.keystroke.key.as_str(), window, cx) {
                    cx.stop_propagation();
                }
            }));
        menu::place(0, level, body)
    }
}

#[cfg(test)]
mod tests {
    use super::{Item, current, open};
    use gpui_kit::{
        Context, FocusHandle, InteractiveElement as _, IntoElement, Modifiers, MouseButton,
        MouseDownEvent, ParentElement as _, Render, Styled as _, TestAppContext, Window, div,
        point, px,
    };

    /// A panel that takes the keyboard on a press, as every panel does, and opens a menu on the right button.
    struct Panel(FocusHandle);

    impl Render for Panel {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().track_focus(&self.0).on_mouse_down(
                MouseButton::Right,
                |e: &MouseDownEvent, window, cx| {
                    open(vec![Item::new("One", |_, _| {})], e.position, window, cx);
                },
            )
        }
    }

    /// The press that opens a menu leaves the keyboard with it, whatever the panel under it does.
    #[gpui_kit::test]
    fn a_menu_opened_on_a_press_keeps_the_keyboard(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let (panel, cx) = cx.add_window_view(|_, cx| Panel(cx.focus_handle()));
        let at = point(px(20.0), px(20.0));
        cx.simulate_mouse_down(at, MouseButton::Right, Modifiers::default());
        cx.update(|window, cx| {
            assert!(!panel.read(cx).0.is_focused(window));
            let menu = super::overlay(cx).unwrap();
            assert_eq!(current(cx), Some(menu.entity_id()));
            assert!(menu.read(cx).stack.focus.is_focused(window));
        });
    }

    /// A menu longer than the window scrolls by the wheel and by the keys, and its rows keep their height.
    #[gpui_kit::test]
    fn the_last_row_of_a_long_menu_is_reached(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let (_, cx) = cx.add_window_view(|_, _| Host);
        cx.simulate_resize(gpui_kit::size(px(1000.0), px(700.0)));
        let picked = std::rc::Rc::new(std::cell::Cell::new(None));
        for keys in [
            None,
            Some("end"),
            Some("up"),
            Some(
                "pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown",
            ),
        ] {
            let items = (0..200)
                .map(|i| {
                    let picked = picked.clone();
                    Item::new(format!("Row {i}"), move |_, _| picked.set(Some(i)))
                })
                .collect();
            cx.update(|window, cx| open(items, point(px(50.0), px(300.0)), window, cx));
            settle(cx);
            let menu = cx.update(|_, cx| super::open_rect(cx)).unwrap();
            assert!(menu.top() >= px(0.0) && menu.bottom() <= px(700.0));
            let row = cx.debug_bounds("menu-row-Row 0").unwrap();
            assert_eq!(
                row.size.height,
                crate::theme::px_size(graft_tokens::Size::Control)
            );
            match keys {
                None => {
                    cx.simulate_event(gpui_kit::ScrollEvent {
                        position: menu.center(),
                        delta: gpui_kit::ScrollDelta::Lines(point(0.0, -1000.0)),
                        ..Default::default()
                    });
                    settle(cx);
                    let last = cx.debug_bounds("menu-row-Row 199").unwrap();
                    assert!(last.bottom() <= menu.bottom() && last.top() >= menu.top());
                    cx.simulate_click(last.center(), Modifiers::default());
                }
                Some(keys) => {
                    cx.simulate_keystrokes(keys);
                    settle(cx);
                    let last = cx.debug_bounds("menu-row-Row 199").unwrap();
                    assert!(
                        last.bottom() <= menu.bottom() && last.top() >= menu.top(),
                        "{keys}"
                    );
                    cx.simulate_keystrokes("enter");
                }
            }
            settle(cx);
            assert_eq!(picked.take(), Some(199), "{keys:?}");
        }
    }

    fn settle(cx: &mut gpui_kit::VisualTestContext) {
        for _ in 0..3 {
            cx.update(|window, _| window.refresh());
            cx.run_until_parked();
        }
    }

    /// Draws the open menu, as the shell does.
    struct Host;

    impl Render for Host {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().children(super::overlay(cx))
        }
    }
}
