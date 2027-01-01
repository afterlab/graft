//! The menu bar: File, Edit, View, Graph, Window and Help, each dropdown drawn by the shared menu
//! kit (`menu`), so it has the same reserved icon column, check marks, shortcut column, cascading
//! submenus (hover delay, safe triangle, edge flip) and Left/Right/Up/Down/Enter/Escape keys as the
//! canvas context menus. Left and Right on the root level step between menus; hovering another
//! menu's name while one is open switches to it. Closing hands focus back to the canvas, so an
//! item's keymap action reaches the canvas (and, above it, the shell). A row whose action would do
//! nothing now (Undo with no history, Paste with nothing to paste, Cancel Run with nothing running)
//! is greyed and ignores clicks; the state is read from the shell when a menu opens. The Run
//! widget's chevron opens the Run menu beside the widget, its count the Run Count submenu.

use std::cell::RefCell;
use std::rc::Rc;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use crate::actions::{CloseOverlay, action_shortcut};
use crate::canvas::CanvasView;
use crate::menu::{self, Entry, Hover, Level, Mark, Nav, Spec, Stack};
use crate::menus;
use crate::shell::Shell;
use crate::start::StartScreen;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// One row of a dropdown: an index into the bar's node table.
#[derive(Clone, Copy, PartialEq)]
enum Item {
    Separator,
    Action(usize),
    Submenu(usize),
}

impl Entry for Item {
    fn separator() -> Self {
        Item::Separator
    }
    fn opens_submenu(self) -> bool {
        matches!(self, Item::Submenu(_))
    }
}

enum Node {
    /// `enabled` and `checked` are read when the menu opens (`Shell::menu_state`).
    Action {
        name: SharedString,
        action: Box<dyn Action>,
        enabled: bool,
        checked: Option<bool>,
    },
    Submenu {
        name: SharedString,
        items: Vec<Item>,
    },
}

/// The menu that is open.
struct Open {
    top: usize,
    stack: Stack<Item>,
}

pub struct MenuBar {
    nodes: Vec<Node>,
    tops: Vec<(SharedString, Vec<Item>)>,
    canvas: Entity<CanvasView>,
    /// Holds the recent list File > Open Recent shows.
    start: Entity<StartScreen>,
    /// What greys and checks the rows, and the Run menu's job count.
    shell: WeakEntity<Shell>,
    open: Option<Open>,
    /// Each menu name's bounds in the window, measured while painting.
    bounds: Rc<RefCell<Vec<Bounds<Pixels>>>>,
    /// The pointer's last position over a menu name (GPUI repeats it after a layout change).
    pointer: Point<Pixels>,
}

impl MenuBar {
    pub fn new(
        canvas: Entity<CanvasView>,
        start: Entity<StartScreen>,
        shell: WeakEntity<Shell>,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut bar = Self {
            nodes: Vec::new(),
            tops: Vec::new(),
            canvas,
            start,
            shell,
            open: None,
            bounds: Rc::default(),
            pointer: Point::default(),
        };
        // The shell is still being built: every row starts enabled until a menu opens.
        bar.rebuild(false, cx);
        bar.bounds
            .borrow_mut()
            .resize(bar.tops.len(), Bounds::default());
        bar
    }

    /// The menu that is open, by its position in the bar.
    #[cfg(test)]
    pub(crate) fn opened(&self) -> Option<usize> {
        self.open.as_ref().map(|o| o.top)
    }

    /// Each menu name's bounds in the window, as last painted.
    #[cfg(test)]
    pub(crate) fn name_bounds(&self) -> Vec<Bounds<Pixels>> {
        self.bounds.borrow().clone()
    }

    /// The menus as they are now (File > Open Recent follows the recent list, the Run menu the jobs),
    /// with each row's enabled and checked state (`state`: read them from the shell).
    fn rebuild(&mut self, state: bool, cx: &App) {
        self.nodes.clear();
        self.tops.clear();
        let shell = self.shell.upgrade().filter(|_| state);
        let run = shell
            .as_ref()
            .map_or_else(menus::RunState::default, |s| s.read(cx).run_state(cx));
        for menu in menus::menus(self.start.read(cx).recent(), run) {
            let items = self.add_items(menu.items);
            self.tops.push((menu.name, items));
        }
        let Some(shell) = shell else { return };
        let shell = shell.read(cx);
        for node in &mut self.nodes {
            if let Node::Action {
                action,
                enabled,
                checked,
                ..
            } = node
            {
                (*enabled, *checked) = shell.menu_state(action.as_ref(), cx);
            }
        }
    }

    fn add_items(&mut self, items: Vec<MenuItem>) -> Vec<Item> {
        let mut out = Vec::new();
        for item in items {
            match item {
                MenuItem::Separator => out.push(Item::Separator),
                MenuItem::Action { name, action, .. } => {
                    self.nodes.push(Node::Action {
                        name,
                        action,
                        enabled: true,
                        checked: None,
                    });
                    out.push(Item::Action(self.nodes.len() - 1));
                }
                MenuItem::Submenu(menu) => {
                    let items = self.add_items(menu.items);
                    self.nodes.push(Node::Submenu {
                        name: menu.name,
                        items,
                    });
                    out.push(Item::Submenu(self.nodes.len() - 1));
                }
                MenuItem::SystemMenu(_) => {}
            }
        }
        out
    }

    /// What a row shows: the name, the keymap's shortcut and, for a toggle, its check.
    fn spec(&self, item: Item) -> Spec {
        match item {
            Item::Separator => Spec::separator(),
            Item::Action(i) => {
                let Node::Action {
                    name,
                    action,
                    enabled,
                    checked,
                } = &self.nodes[i]
                else {
                    return Spec::separator();
                };
                let page = crate::pages::PageKind::opened_by(action.as_ref()).map(|p| p.icon());
                let panel =
                    || crate::panels::PanelKind::opened_by(action.as_ref()).map(|p| p.icon());
                let mark = match page.or_else(panel) {
                    Some(icon) => Mark::Icon(icon),
                    None => Mark::Check(checked.unwrap_or(false)),
                };
                Spec {
                    label: name.to_string(),
                    shortcut: action_shortcut(action.as_ref()),
                    mark,
                    submenu: false,
                    separator: false,
                    enabled: *enabled,
                }
            }
            Item::Submenu(i) => {
                let Node::Submenu { name, .. } = &self.nodes[i] else {
                    return Spec::separator();
                };
                Spec {
                    label: name.to_string(),
                    shortcut: None,
                    mark: Mark::None,
                    submenu: true,
                    separator: false,
                    enabled: true,
                }
            }
        }
    }

    fn level(
        &self,
        items: Vec<Item>,
        at: Point<Pixels>,
        parent: Option<(&Level<Item>, usize)>,
        prefer_left: bool,
        window: menu::Size2,
    ) -> Level<Item> {
        let specs: Vec<Spec> = items.iter().map(|i| self.spec(*i)).collect();
        menu::layout(items, &specs, at, parent, prefer_left, window)
    }

    /// Opens (or switches to) the menu at name `top`.
    fn open_top(&mut self, top: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(bounds) = self.bounds.borrow().get(top).copied() else {
            return;
        };
        self.open_at(top, point(bounds.left(), bounds.bottom()), window, cx);
    }

    /// The Run widget's dropdown: the Run menu beside the widget (`anchor`), on whichever side has room.
    pub fn open_run_menu(
        &mut self,
        anchor: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_run(anchor, window, cx);
    }

    fn open_run(&mut self, anchor: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.rebuild(true, cx);
        let Some(top) = self
            .tops
            .iter()
            .position(|(name, _)| name.as_ref() == "Run")
        else {
            return;
        };
        let items = self.tops[top].1.clone();
        self.open_items(top, items, anchor.origin, window, cx);
        // Below, above, right of or left of the widget: the first side the whole menu fits on.
        let win = window.viewport_size();
        if let Some(level) = self.open.as_mut().and_then(|o| o.stack.levels.first_mut()) {
            let (sz, gap) = (level.size, menu::margin());
            let x = anchor.origin.x.min(win.width - sz.width - gap).max(gap);
            let y = anchor.origin.y.min(win.height - sz.height - gap).max(gap);
            let sides = [
                point(x, anchor.bottom() + gap),
                point(x, anchor.origin.y - gap - sz.height),
                point(anchor.right() + gap, y),
                point(anchor.origin.x - gap - sz.width, y),
            ];
            let fits = |p: &Point<Pixels>| {
                p.x >= Pixels::ZERO
                    && p.y >= Pixels::ZERO
                    && p.x + sz.width <= win.width
                    && p.y + sz.height <= win.height
            };
            if let Some(p) = sides.into_iter().find(fits) {
                level.origin = p;
            }
        }
        cx.notify();
    }

    fn open_at(
        &mut self,
        top: usize,
        at: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.rebuild(true, cx);
        let items = self.tops[top].1.clone();
        self.open_items(top, items, at, window, cx);
    }

    fn open_items(
        &mut self,
        top: usize,
        items: Vec<Item>,
        at: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open = None;
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let win = window.viewport_size();
        let mut stack = Stack::new(at, focus, win);
        let root = self.level(items, at, None, false, win);
        stack.levels.push(root);
        self.open = Some(Open { top, stack });
        cx.notify();
    }

    fn close(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.open.take().is_some() {
            let focus = self.canvas.read(cx).focus_handle(cx);
            window.focus(&focus, cx);
            cx.notify();
        }
    }

    fn items_of(&self, item: Item) -> Vec<Item> {
        match item {
            Item::Submenu(i) => match &self.nodes[i] {
                Node::Submenu { items, .. } => items.clone(),
                Node::Action { .. } => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    /// Opens the submenu of row `row` of level `depth` beside it.
    fn open_child(
        &mut self,
        depth: usize,
        row: usize,
        first: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        let Some(open) = self.open.as_ref() else {
            return;
        };
        let Some(item) = open
            .stack
            .levels
            .get(depth)
            .and_then(|l| l.items.get(row))
            .copied()
        else {
            return;
        };
        let items = self.items_of(item);
        if items.is_empty() {
            return;
        }
        let stack = &open.stack;
        let child = self.level(
            items,
            stack.at,
            Some((&stack.levels[depth], row)),
            stack.prefer_left(depth),
            window.viewport_size(),
        );
        if let Some(open) = self.open.as_mut() {
            open.stack.push_child(depth, row, child, first);
        }
        cx.notify();
    }

    /// A row was clicked or entered: a submenu row opens its submenu, an action runs.
    fn run_row(&mut self, depth: usize, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(item) = self
            .open
            .as_ref()
            .and_then(|o| o.stack.levels.get(depth))
            .and_then(|l| l.items.get(row))
            .copied()
        else {
            return;
        };
        match item {
            Item::Separator => {}
            Item::Submenu(_) => self.open_child(depth, row, true, window, cx),
            Item::Action(i) => {
                let Node::Action {
                    action,
                    enabled: true,
                    ..
                } = &self.nodes[i]
                else {
                    return;
                };
                let action = action.boxed_clone();
                self.close(window, cx);
                window.dispatch_action(action, cx);
            }
        }
    }

    fn hover(&mut self, depth: usize, row: usize, pos: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(open) = self.open.as_mut() else {
            return;
        };
        match open.stack.hover(depth, row, pos) {
            Hover::Same => {}
            Hover::Moved => cx.notify(),
            Hover::Opens(seq) => {
                menu::after_delay(cx, seq, |bar, seq, cx| {
                    if let Some((depth, row)) = bar.open.as_ref().and_then(|o| o.stack.due(seq)) {
                        // The delayed open has no window handle; the stored size is the window's.
                        bar.open_after_delay(depth, row, cx);
                    }
                });
                cx.notify();
            }
        }
    }

    fn open_after_delay(&mut self, depth: usize, row: usize, cx: &mut Context<Self>) {
        let Some(open) = self.open.as_ref() else {
            return;
        };
        let Some(item) = open
            .stack
            .levels
            .get(depth)
            .and_then(|l| l.items.get(row))
            .copied()
        else {
            return;
        };
        let items = self.items_of(item);
        let stack = &open.stack;
        let child = self.level(
            items,
            stack.at,
            Some((&stack.levels[depth], row)),
            stack.prefer_left(depth),
            stack.window,
        );
        if let Some(open) = self.open.as_mut() {
            open.stack.push_child(depth, row, child, false);
        }
        cx.notify();
    }

    fn key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(open) = self.open.as_mut() else {
            return false;
        };
        let depth = open.stack.levels.len() - 1;
        let top = open.top;
        match open.stack.nav(key) {
            Nav::Pass => return false,
            Nav::Open(row) => self.open_child(depth, row, true, window, cx),
            Nav::Run(row) => self.run_row(depth, row, window, cx),
            Nav::Close => self.close(window, cx),
            Nav::Side(d) => {
                let n = self.tops.len() as isize;
                self.open_top((top as isize + d).rem_euclid(n) as usize, window, cx);
            }
            Nav::Moved => {}
        }
        cx.notify();
        true
    }

    fn level_element(
        &self,
        depth: usize,
        level: &Level<Item>,
        focus: &FocusHandle,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let specs: Vec<Spec> = level.items.iter().map(|i| self.spec(*i)).collect();
        let rows: Vec<AnyElement> = specs
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                if spec.separator {
                    return menu::separator();
                }
                menu::row(
                    ElementId::NamedInteger("bar-item".into(), (depth as u64) << 16 | i as u64),
                    spec,
                    level.highlight == Some(i),
                )
                .on_mouse_move(cx.listener(move |this, e: &MouseMoveEvent, _, cx| {
                    this.hover(depth, i, e.position, cx)
                }))
                .on_click(
                    cx.listener(move |this, _, window, cx| this.run_row(depth, i, window, cx)),
                )
                .into_any_element()
            })
            .collect();
        let body = menu::body(
            ElementId::NamedInteger("bar-menu".into(), depth as u64),
            level,
        )
        .children(rows)
        .on_mouse_down_out(cx.listener(|this, e: &MouseDownEvent, window, cx| {
            let on_name = this.bounds.borrow().iter().any(|b| b.contains(&e.position));
            if !on_name
                && !this
                    .open
                    .as_ref()
                    .is_some_and(|o| o.stack.contains(e.position))
            {
                this.close(window, cx);
            }
        }));
        let body = if depth == 0 {
            body.key_context("BarMenu")
                .track_focus(focus)
                // Escape is also bound to the shell's CloseOverlay, which would win over the key listener.
                .on_action(cx.listener(|this, _: &CloseOverlay, window, cx| {
                    this.key("escape", window, cx);
                }))
                .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                    if this.key(e.keystroke.key.as_str(), window, cx) {
                        cx.stop_propagation();
                    }
                }))
        } else {
            body
        };
        menu::place(depth, level, body)
    }
}

impl Render for MenuBar {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let open_top = self.open.as_ref().map(|o| o.top);
        let names: Vec<Stateful<Div>> = self
            .tops
            .iter()
            .enumerate()
            .map(|(i, (name, _))| {
                let bounds = self.bounds.clone();
                // The click area is the full height of the bar; the hover and open background is a small rounded box
                // inset from the bar's top and bottom and from its neighbours.
                let group: SharedString = format!("menu-name-{i}").into();
                div()
                    .id(("menu-name", i))
                    .group(group.clone())
                    .role(Role::MenuItem)
                    .aria_label(name.clone())
                    .aria_expanded(open_top == Some(i))
                    .relative()
                    .h_full()
                    .px(px_space(Space::Xxs))
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    // The name is content, not window chrome: on Windows the menu row is the title bar, whose empty
                    // space is a drag area, and without this the press over a name was taken as a window move
                    // (hover worked, the menu never opened).
                    .occlude()
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(ColorRole::Foreground))
                    .child(
                        div()
                            .h(px_size(Size::Control))
                            .px(px_space(Space::S))
                            .flex()
                            .items_center()
                            .rounded(px_radius(Radius::Small))
                            .when(open_top == Some(i), |d| {
                                d.bg(theme::hsla(tk::menu_highlight(true)))
                            })
                            .group_hover(group, move |s| {
                                s.bg(theme::hsla(tk::menu_highlight(open_top == Some(i))))
                            })
                            .child(name.clone()),
                    )
                    .child(
                        canvas(move |b, _, _| bounds.borrow_mut()[i] = b, |_, _, _, _| {})
                            .absolute()
                            .inset_0(),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        if this.open.as_ref().is_some_and(|o| o.top == i) {
                            this.close(window, cx);
                        } else {
                            this.open_top(i, window, cx);
                        }
                    }))
                    .on_mouse_move(cx.listener(move |this, e: &MouseMoveEvent, window, cx| {
                        let moved = std::mem::replace(&mut this.pointer, e.position) != e.position;
                        if moved && this.open.as_ref().is_some_and(|o| o.top != i) {
                            this.open_top(i, window, cx);
                        }
                    }))
            })
            .collect();
        let levels: Vec<AnyElement> = match self.open.as_ref() {
            Some(open) => open
                .stack
                .levels
                .iter()
                .enumerate()
                .map(|(d, l)| self.level_element(d, l, &open.stack.focus, cx))
                .collect(),
            None => Vec::new(),
        };
        div()
            .id("menu-bar")
            .role(Role::MenuBar)
            .aria_label("Main menu")
            .h_full()
            .flex()
            .items_center()
            .gap(px_space(Space::Xxs))
            .children(names)
            .children(levels)
    }
}
