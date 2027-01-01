//! The one frame every panel region uses: the left sidebar, the right sidebar and the bottom panel. It
//! draws the panel surface, the divider towards the workspace (one line, which is also the resize
//! handle) and the header (a title for one panel, plain tabs for several; at its right end the shown
//! panel's own buttons, then the close button). A panel only fills the space under the header, so no region can look different from another.
//!
//! The dock area keeps the layout (which region holds which panels, sizes, what is open); this file is
//! its appearance, the pointer handling of the dividers and the moving of panel tabs: a tab is dragged to a
//! place in any region's header or onto a region (a line shows where it lands; while a tab is dragged a closed
//! region shows a drop place of its own, `drop_place`), or moved with its menu (right click, or the menu key on
//! the header). The area itself is locked: it never splits a region or moves a panel by itself.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::dock::{
    DockArea, DockAreaRenderer, DockContext, DockEvent, DockPlacement, TabGroupContext,
    TabGroupRenderer,
};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::collections::HashMap;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use crate::actions;
use crate::arrangement::PanelMove;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::layout_store::LAYOUT_VERSION;
use crate::panels::{PanelKind, PanelSet};
use crate::popup::{self, Item};
use crate::rows;
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// The height of every region's header, the same as the workflow tab row beside it.
pub fn header_height() -> Pixels {
    theme::px_size(tk::Size::TabBar)
}

/// The region's name in the interface.
pub fn region_name(placement: DockPlacement) -> &'static str {
    match placement {
        DockPlacement::Left => "Left Sidebar",
        DockPlacement::Right => "Right Sidebar",
        DockPlacement::Bottom => "Bottom Panel",
        DockPlacement::Center => "Workspace",
    }
}

/// The action that opens or closes a region (View > Left Sidebar, Right Sidebar, Bottom Panel).
pub fn toggle_action(placement: DockPlacement) -> Box<dyn Action> {
    match placement {
        DockPlacement::Left => Box::new(actions::ToggleLeftSidebar),
        DockPlacement::Right => Box::new(actions::ToggleRightSidebar),
        _ => Box::new(actions::ToggleBottomPanel),
    }
}

/// A name and the shortcut of an action, as tooltips show them: "Outputs (Ctrl+3)".
pub fn hint(name: &str, action: &dyn Action) -> String {
    match actions::action_shortcut(action) {
        Some(keys) => format!("{name} ({keys})"),
        None => name.to_owned(),
    }
}

/// The dock area of the window, drawn by the panel frame. `shell` moves the panels the frame's tabs are dragged
/// or their menus send.
pub fn dock_area(
    panels: PanelSet,
    shell: WeakEntity<Shell>,
    keys: Rc<HeaderKeys>,
    window: &mut Window,
    cx: &mut App,
) -> Entity<DockArea> {
    cx.new(|cx| {
        let frame = PanelFrame {
            area: cx.entity().downgrade(),
            dragging: Rc::default(),
            panels,
            shell,
            keys,
        };
        let mut area =
            DockArea::new("graft", Some(LAYOUT_VERSION), window, cx).with_renderer(Rc::new(frame));
        // The tabs move only the frame's own way: the area's own drags would split a region.
        area.set_locked(true, window, cx);
        area
    })
}

struct PanelFrame {
    area: WeakEntity<DockArea>,
    /// The region whose divider is being dragged.
    dragging: Rc<Cell<Option<DockPlacement>>>,
    /// Where a header gets the shown panel's buttons from.
    panels: PanelSet,
    shell: WeakEntity<Shell>,
    keys: Rc<HeaderKeys>,
}

/// A panel tab being dragged.
#[derive(Clone, Copy, Debug)]
pub struct PanelDrag(pub PanelKind);

/// What hangs under the pointer while a panel tab is dragged: its name, as a workflow tab's does.
struct PanelGhost(&'static str);

impl Render for PanelGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let label = div()
            .px(theme::px_space(tk::Space::M))
            .h(header_height())
            .flex()
            .items_center()
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .whitespace_nowrap()
            .child(self.0);
        div().pt(header_height()).child(label)
    }
}

/// The keyboard in the region headers: each header is one stop of the Tab key, the arrows move a ring along its
/// tabs, Enter shows the tab under it and the menu key opens that tab's menu.
#[derive(Default)]
pub struct HeaderKeys {
    /// Where a dragged tab would land now.
    landing: Cell<Option<Landing>>,
    focus: RefCell<HashMap<DockPlacement, FocusHandle>>,
    cursor: RefCell<HashMap<DockPlacement, PanelKind>>,
    /// Where each header was drawn, for the menu the keyboard opens.
    places: RefCell<HashMap<DockPlacement, Bounds<Pixels>>>,
    /// The room each header had for its tabs.
    rooms: RefCell<HashMap<DockPlacement, Pixels>>,
}

/// How a tab stands in its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Face {
    Name,
    Icon,
    /// There is no room for it; the status bar's buttons show its panel.
    Out,
}

/// How the tabs stand in `room`: with their names, else the shown one with its name and the others as icons, else all as
/// icons a little closer, as many as there is room for with the shown one among them. Nothing is ever cut.
fn faces(names: &[f32], active: Option<usize>, icon: f32, room: f32) -> Vec<Face> {
    let (gap, close) = (tk::space(tk::Space::L), tk::space(tk::Space::S));
    let fits = |on: &dyn Fn(usize) -> bool| {
        let width = |(ix, name): (usize, &f32)| if on(ix) { *name } else { icon };
        let gaps = gap * names.len() as f32;
        names.iter().enumerate().map(width).sum::<f32>() + gaps <= room
    };
    let all = |_: usize| true;
    let shown = |ix: usize| Some(ix) == active;
    let count = names.len();
    if fits(&all) {
        return vec![Face::Name; count];
    }
    if fits(&shown) {
        let face = |ix| if shown(ix) { Face::Name } else { Face::Icon };
        return (0..count).map(face).collect();
    }
    let places = (((room + close) / (icon + close)) as usize).max(1);
    let others = places - active.map_or(0, |_| 1);
    let mut before = 0;
    let face = |ix| {
        if shown(ix) {
            return Face::Icon;
        }
        before += 1;
        if before <= others {
            Face::Icon
        } else {
            Face::Out
        }
    };
    (0..count).map(face).collect()
}

/// The place under a dragged panel tab: a tab (it goes before it), the room after a header's tabs, or a region's
/// content (both of these: after the last tab).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Landing {
    Tab(PanelKind),
    End(DockPlacement),
    Content(DockPlacement),
}

impl HeaderKeys {
    /// A drag is over: no line is left behind.
    pub fn drag_ended(&self) {
        self.landing.set(None);
    }

    /// Follows the dragged tab over the place `me`: the line shows while it is there.
    fn track(
        self: &Rc<Self>,
        me: Landing,
    ) -> impl Fn(&DragMoveEvent<PanelDrag>, &mut Window, &mut App) + 'static {
        let keys = self.clone();
        move |e, window, _| {
            let (over, now) = (e.bounds.contains(&e.event.position), keys.landing.get());
            if over && now != Some(me) {
                keys.landing.set(Some(me));
                window.refresh();
            } else if !over && now == Some(me) {
                keys.landing.set(None);
                window.refresh();
            }
        }
    }

    /// Whether the line of a place shows.
    fn lands(&self, at: Landing) -> bool {
        match (self.landing.get(), at) {
            (Some(Landing::Content(r)), Landing::End(e)) => r == e,
            (now, at) => now == Some(at),
        }
    }

    /// The keyboard goes to a region's header, the ring on the tab it shows.
    #[cfg(test)]
    pub fn focus_header(&self, region: DockPlacement, window: &mut Window, cx: &mut App) {
        let focus = self.focus(region, cx);
        window.focus(&focus, cx);
    }

    /// Whether a region's header has the keyboard.
    #[cfg(test)]
    pub fn header_focused(&self, region: DockPlacement, window: &Window, cx: &App) -> bool {
        self.focus(region, cx).is_focused(window)
    }

    fn focus(&self, region: DockPlacement, cx: &App) -> FocusHandle {
        self.focus
            .borrow_mut()
            .entry(region)
            .or_insert_with(|| cx.focus_handle().tab_stop(true))
            .clone()
    }
}

/// A panel moved by a drop or a menu: the shell moves it, and a header that had the keyboard keeps it, on the
/// tab where it is now.
fn move_panel(
    shell: &WeakEntity<Shell>,
    keys: &Rc<HeaderKeys>,
    kind: PanelKind,
    to: PanelMove,
    keyboard: bool,
    window: &mut Window,
    cx: &mut App,
) {
    keys.drag_ended();
    let moved = shell.update(cx, |shell, cx| {
        shell.move_panel(kind, to, window, cx);
        shell.region_of(kind)
    });
    if let (true, Ok(Some(region))) = (keyboard, moved) {
        keys.cursor.borrow_mut().insert(region, kind);
        let focus = keys.focus(region, cx);
        window.focus(&focus, cx);
    }
}

/// Where a closed region takes a dragged panel tab: a strip at its edge of the dock area, `inset` from the open
/// sidebars beside the bottom panel. It names the region and lights while the tab is over it.
pub fn drop_place(
    region: DockPlacement,
    inset: (Pixels, Pixels),
    shell: WeakEntity<Shell>,
) -> AnyElement {
    let deep = theme::scaled(tk::dock::DROP_PLACE);
    let (left, right) = inset;
    div()
        .id(("drop-place", region as usize))
        .debug_selector(move || format!("drop-place {}", region_name(region)))
        .absolute()
        .map(|d| match region {
            DockPlacement::Left => d.left_0().top_0().bottom_0().w(deep),
            DockPlacement::Right => d.right_0().top_0().bottom_0().w(deep),
            _ => d.left(left).right(right).bottom_0().h(deep),
        })
        .flex()
        .items_center()
        .justify_center()
        .p(theme::px_space(tk::Space::S))
        .bg(theme::color(tk::ColorRole::Surface))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .text_center()
        .drag_over::<PanelDrag>(|s, _, _, _| {
            s.bg(theme::color(tk::ColorRole::ChromeLit))
                .border_color(theme::color(tk::ColorRole::Foreground))
                .text_color(theme::color(tk::ColorRole::Foreground))
        })
        .on_drop(move |drag: &PanelDrag, window, cx| {
            let kind = drag.0;
            shell
                .update(cx, |shell, cx| {
                    shell.move_panel(kind, PanelMove::To(region, None), window, cx)
                })
                .ok();
        })
        .child(region_name(region))
        .into_any_element()
}

impl DockAreaRenderer for PanelFrame {
    /// A closed region leaves nothing behind: the status bar's buttons open it.
    fn closed_dock_extent(&self, _: DockPlacement) -> Pixels {
        Pixels::ZERO
    }

    fn render_dock(
        &self,
        dock: &DockContext,
        content: AnyElement,
        _: &mut Window,
        _: &mut App,
    ) -> AnyElement {
        let line = theme::px_size(tk::Size::Hairline);
        // The divider has its own pixel beside the panel, so nothing is drawn under it.
        div()
            .size_full()
            .relative()
            .flex()
            .map(|d| match dock.placement() {
                DockPlacement::Left => d.pr(line),
                DockPlacement::Right => d.pl(line),
                _ => d.pt(line),
            })
            .child(content)
            .child(self.divider(dock))
            .child(self.drag_tracker(dock))
            .into_any_element()
    }

    fn tab_group_renderer(&self) -> Rc<dyn TabGroupRenderer> {
        Rc::new(RegionFrame {
            panels: self.panels.clone(),
            shell: self.shell.clone(),
            keys: self.keys.clone(),
        })
    }
}

impl PanelFrame {
    /// The line between a region and the workspace. It is the resize handle: it widens and turns accent
    /// under the pointer and while it is dragged.
    fn divider(&self, dock: &DockContext) -> Stateful<Div> {
        let placement = dock.placement();
        let active = self.dragging.get() == Some(placement);
        let (rest, wide) = (
            theme::px_size(tk::Size::Hairline),
            px(tk::dock::DIVIDER_ACTIVE),
        );
        let hit = px(tk::dock::DIVIDER_HIT);
        let name = match placement {
            DockPlacement::Left => "divider-left",
            DockPlacement::Right => "divider-right",
            _ => "divider-bottom",
        };
        let side = |d: Div| match placement {
            DockPlacement::Left => d.top_0().bottom_0().right_0(),
            DockPlacement::Right => d.top_0().bottom_0().left_0(),
            _ => d.left_0().right_0().top_0(),
        };
        let bottom = placement == DockPlacement::Bottom;
        let line = side(div().absolute())
            .bg(theme::color(if active {
                tk::ColorRole::Accent
            } else {
                tk::ColorRole::Divider
            }))
            .map(|d| {
                let width = if active { wide } else { rest };
                if bottom { d.h(width) } else { d.w(width) }
            })
            .group_hover(name, move |s| {
                let s = s.bg(theme::color(tk::ColorRole::Accent));
                if bottom { s.h(wide) } else { s.w(wide) }
            });
        let dragging = self.dragging.clone();
        side(div().absolute())
            .map(|d| {
                if bottom {
                    d.h(hit).cursor_row_resize()
                } else {
                    d.w(hit).cursor_col_resize()
                }
            })
            .id(name)
            .group(name)
            .occlude()
            .on_mouse_down(MouseButton::Left, move |_, window, cx| {
                dragging.set(Some(placement));
                cx.stop_propagation();
                window.refresh();
            })
            .child(line)
    }

    /// A drag goes on wherever the pointer is, so its moves and its end are read from the window.
    fn drag_tracker(&self, dock: &DockContext) -> impl IntoElement {
        let (dock, area, dragging) = (dock.clone(), self.area.clone(), self.dragging.clone());
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let placement = dock.placement();
                if dragging.get() != Some(placement) {
                    return;
                }
                window.set_window_cursor_style(if placement == DockPlacement::Bottom {
                    CursorStyle::ResizeRow
                } else {
                    CursorStyle::ResizeColumn
                });
                window.on_mouse_event({
                    let (dock, area, dragging) = (dock.clone(), area.clone(), dragging.clone());
                    move |event: &MouseMoveEvent, phase, window, cx| {
                        if phase.bubble() && dragging.get() == Some(placement) {
                            let at = area.upgrade().map_or(event.position, |area| {
                                within_limits(area.read(cx), placement, event.position)
                            });
                            dock.resize_to(at, window, cx);
                        }
                    }
                });
                window.on_mouse_event(move |_: &MouseUpEvent, phase, window, cx| {
                    if phase.bubble() && dragging.get() == Some(placement) {
                        dragging.set(None);
                        dock.end_resize(window, cx);
                        // The size is the dock's, not the layout tree's: say that there is something to save.
                        area.update(cx, |_, cx| {
                            cx.emit(DockEvent::LayoutChanged);
                            cx.notify();
                        })
                        .ok();
                        window.refresh();
                    }
                });
            },
        )
        .absolute()
        .size_0()
    }
}

/// The pointer position a sidebar's divider may follow: the sidebar keeps its smallest width and the
/// workspace its own.
fn within_limits(
    area: &DockArea,
    placement: DockPlacement,
    mut at: Point<Pixels>,
) -> Point<Pixels> {
    let open = |p| {
        area.is_dock_open(p)
            .then(|| area.dock_size(p))
            .flatten()
            .unwrap_or(Pixels::ZERO)
    };
    let bounds = area.bounds();
    let min = theme::scaled(tk::dock::SIDEBAR_MIN);
    let width = f32::from(bounds.size.width) / theme::ui_scale();
    let room = |other| {
        let other = open(other);
        let count = if other > Pixels::ZERO { 2 } else { 1 };
        (theme::scaled(crate::arrangement::room(width, count)) - other).max(min)
    };
    match placement {
        DockPlacement::Left => {
            let most = bounds.left() + room(DockPlacement::Right);
            at.x = at.x.max(bounds.left() + min).min(most);
        }
        DockPlacement::Right => {
            let most = bounds.right() - room(DockPlacement::Left);
            at.x = at.x.min(bounds.right() - min).max(most);
        }
        DockPlacement::Bottom => {
            let workspace = bounds.size.height * tk::dock::WORKSPACE_SHARE;
            at.y = at.y.max(bounds.top() + workspace);
        }
        _ => {}
    }
    at
}

/// A region's panels: the header and the panel under it. The workspace has neither: it draws its own
/// tab strip.
struct RegionFrame {
    panels: PanelSet,
    shell: WeakEntity<Shell>,
    keys: Rc<HeaderKeys>,
}

fn kind_at(group: &TabGroupContext, ix: usize, cx: &App) -> Option<PanelKind> {
    PanelKind::from_name(group.panels().get(ix)?.panel_name(cx))
}

/// The group's panel names, in tab order.
fn kinds(group: &TabGroupContext, cx: &App) -> Vec<PanelKind> {
    (0..group.panels().len())
        .filter_map(|ix| kind_at(group, ix, cx))
        .collect()
}

impl RegionFrame {
    /// The region a group of panels is in; `None` for the workspace.
    fn region(&self, group: &TabGroupContext, cx: &App) -> Option<DockPlacement> {
        let kind = kind_at(group, 0, cx).filter(|k| *k != PanelKind::Graph)?;
        match self.shell.upgrade() {
            Some(shell) => shell.read(cx).region_of(kind),
            None => kind.home(),
        }
    }

    /// A region's header: its tabs (one is a title) and the place after them at the left; at the right the shown
    /// panel's buttons, then close.
    fn header(
        &self,
        placement: DockPlacement,
        group: &TabGroupContext,
        actions: Vec<AnyElement>,
        window: &mut Window,
        cx: &App,
    ) -> Stateful<Div> {
        let kinds = kinds(group, cx);
        let active = kind_at(group, group.active_ix(), cx);
        let focus = self.keys.focus(placement, cx);
        let alone = kinds.len() == 1;
        let widths: Vec<f32> = (kinds.iter())
            .map(|k| crate::canvas::measure(window, k.title(), tk::TypeRole::Ui).ceil())
            .collect();
        let at = kinds.iter().position(|k| Some(*k) == active);
        let faces = move |room: Pixels| {
            let room = f32::from(room) / theme::ui_scale();
            faces(&widths, at, tk::size(tk::Size::Icon), room)
        };
        // The room is known once the header was laid out; the first time there is enough.
        let room = self.keys.rooms.borrow().get(&placement).copied();
        let drawn = faces(room.unwrap_or(Pixels::MAX));
        let (rooms, named) = (self.keys.clone(), drawn.contains(&Face::Name));
        let seen = kinds.iter().copied().zip(drawn.iter().copied());
        let seen: Vec<_> = seen.filter(|(_, face)| *face != Face::Out).collect();
        let ring = focus.is_focused(window).then(|| {
            let cursor = self.keys.cursor.borrow().get(&placement).copied();
            cursor
                .filter(|k| seen.iter().any(|(kind, _)| kind == k))
                .or(active)
        });
        let tabs = seen.iter().map(|(kind, face)| Tab {
            named: *face == Face::Name,
            kind: *kind,
            region: placement,
            active: Some(*kind) == active,
            alone,
            ring: ring == Some(Some(*kind)),
        });
        // Room before the first tab for the line of a tab that lands there.
        let room = theme::px_size(tk::Size::SelectionEdge) * 2.0;
        let names = div()
            .debug_selector(move || format!("panel-tabs {}", region_name(placement)))
            .ml(-room)
            .pl(room)
            // A press there leaves the keyboard where it is, as on a tab.
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .items_center()
            .overflow_hidden()
            .gap(theme::px_space(match named {
                true => tk::Space::L,
                false => tk::Space::S,
            }))
            .children(tabs.map(|tab| self.panel_tab(tab, &kinds)))
            .child(self.end_place(placement))
            .on_prepaint(move |b, window, _| {
                let room = b.size.width - room;
                rooms.rooms.borrow_mut().insert(placement, room);
                if faces(room) != drawn {
                    window.on_next_frame(|window, _| window.refresh());
                }
            });
        let close = hint(
            &format!("Close {}", region_name(placement)),
            toggle_action(placement).as_ref(),
        );
        let (keys, shell, places) = (self.keys.clone(), self.shell.clone(), self.keys.clone());
        let kinds: Vec<PanelKind> = seen.iter().map(|(kind, _)| *kind).collect();
        div()
            .id(("region-header", placement as usize))
            .role(Role::TabList)
            .aria_label(region_name(placement))
            .track_focus(&focus)
            .on_key_down(move |e, window, cx| {
                header_key(e, placement, &kinds, active, &keys, &shell, window, cx)
            })
            .on_prepaint(move |b, _, _| {
                places.places.borrow_mut().insert(placement, b);
            })
            .w_full()
            .flex_none()
            .h(header_height())
            .pl(rows::inset())
            .pr(theme::px_space(tk::Space::Xs))
            .flex()
            .items_center()
            .relative()
            .text_color(theme::color(tk::ColorRole::Foreground))
            // The line under the workflow tabs goes on under the headers at their sides.
            .child(
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .bottom_0()
                    .h(theme::px_size(tk::Size::Hairline))
                    .bg(theme::color(tk::ColorRole::Divider)),
            )
            .child(names)
            .child(
                div()
                    .h_full()
                    .flex()
                    .items_center()
                    .debug_selector(move || format!("region-actions {}", region_name(placement)))
                    .children(actions),
            )
            .child(
                icon_button(
                    ("region-close", placement as usize),
                    Icon::Close,
                    false,
                    true,
                )
                .aria_label(close.clone())
                .tooltip(move |window, cx| Tooltip::new(close.clone()).build(window, cx))
                .on_click(move |_, window, cx| {
                    window.dispatch_action(toggle_action(placement), cx)
                }),
            )
    }

    /// A panel's tab: plain text, underlined in accent while its panel shows (a lone tab is the region's title). It
    /// never looks like a workflow tab (no fill, no close button, not joined to what is under it). It is dragged to
    /// another place, takes a tab dropped on it before itself, and has a menu that moves it.
    fn panel_tab(&self, tab: Tab, kinds: &[PanelKind]) -> Stateful<Div> {
        let Tab {
            kind,
            region,
            active,
            alone,
            named,
            ring,
        } = tab;
        let ink = if active || alone {
            tk::ColorRole::Foreground
        } else {
            tk::ColorRole::Muted
        };
        let (shell, keys) = (self.shell.clone(), self.keys.clone());
        let first = kinds.first() == Some(&kind);
        let (menu_shell, menu_keys, kinds) =
            (self.shell.clone(), self.keys.clone(), kinds.to_vec());
        div()
            .id(("panel-tab", kind as usize))
            .debug_selector(move || format!("panel-tab {}", kind.name()))
            .role(Role::Tab)
            .aria_label(kind.title())
            .aria_selected(active)
            .h_full()
            .flex()
            .flex_none()
            .items_center()
            .relative()
            .type_role(tk::TypeRole::Ui)
            .whitespace_nowrap()
            .text_color(theme::color(ink))
            .cursor_pointer()
            .when(!alone, |d| {
                d.hover(|s| s.text_color(theme::color(tk::ColorRole::Foreground)))
            })
            // A press leaves the keyboard where it is; only the Tab key brings it to the header.
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
            .on_click(move |_, window, cx| window.dispatch_action(kind.show_action(), cx))
            .on_mouse_down(MouseButton::Right, move |e, window, cx| {
                cx.stop_propagation();
                let below = menu_keys
                    .places
                    .borrow()
                    .get(&region)
                    .map_or(e.position, |b| point(e.position.x, b.bottom()));
                let items = tab_menu(kind, region, &kinds, &menu_shell, &menu_keys, false);
                popup::open(items, below, window, cx);
            })
            .on_drag(PanelDrag(kind), move |_, _, _, cx| {
                cx.new(|_| PanelGhost(kind.title()))
            })
            .on_drag_move(self.keys.track(Landing::Tab(kind)))
            .on_drop(move |drag: &PanelDrag, window, cx| {
                let to = PanelMove::To(region, Some(kind));
                move_panel(&shell, &keys, drag.0, to, false, window, cx);
            })
            .map(|d| match named {
                true => d.child(kind.title()),
                false => {
                    let hint = hint(kind.title(), kind.show_action().as_ref());
                    d.child(icon(kind.icon(), tk::Size::Icon, ink))
                        .tooltip(move |window, cx| Tooltip::new(hint.clone()).build(window, cx))
                }
            })
            .when(self.keys.lands(Landing::Tab(kind)), |d| {
                d.child(landing(first))
            })
            .when(active && !alone, |d| {
                d.child(
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .bottom_0()
                        .h(theme::px_size(tk::Size::SelectionEdge))
                        .bg(theme::color(tk::ColorRole::Accent)),
                )
            })
            .when(ring, |d| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::BorderActive)),
                )
            })
    }

    /// The rest of a header's left part: a tab dropped there, or on the region under it, goes after the last tab.
    fn end_place(&self, region: DockPlacement) -> Stateful<Div> {
        let (shell, keys) = (self.shell.clone(), self.keys.clone());
        div()
            .id(("panel-end", region as usize))
            .debug_selector(move || format!("panel-end {}", region_name(region)))
            .flex_1()
            .min_w(theme::px_space(tk::Space::L))
            .h_full()
            .relative()
            .on_drag_move(self.keys.track(Landing::End(region)))
            .on_drop(move |drag: &PanelDrag, window, cx| {
                move_panel(
                    &shell,
                    &keys,
                    drag.0,
                    PanelMove::To(region, None),
                    false,
                    window,
                    cx,
                );
            })
            .when(self.keys.lands(Landing::End(region)), |d| {
                d.child(landing(false))
            })
    }
}

/// One tab of a header, as it is drawn.
struct Tab {
    kind: PanelKind,
    region: DockPlacement,
    active: bool,
    alone: bool,
    /// Its name stands on it, else its icon.
    named: bool,
    /// The keyboard's ring is on it.
    ring: bool,
}

/// The line that shows where a dragged tab lands: before a tab, or after the last one. It takes no room.
fn landing(first: bool) -> Div {
    let width = theme::px_size(tk::Size::SelectionEdge);
    // In the middle of the gap before its place; before the first tab there is only a little room.
    let gap = if first {
        width
    } else {
        theme::px_space(tk::Space::L) / 2.0
    };
    div()
        .debug_selector(|| "panel-landing".into())
        .absolute()
        .top_0()
        .bottom_0()
        .left(-(gap + width / 2.0))
        .w(width)
        .bg(theme::color(tk::ColorRole::Foreground))
}

/// A tab's menu: to another region (at the end of its tabs) or one place along its own.
fn tab_menu(
    kind: PanelKind,
    region: DockPlacement,
    kinds: &[PanelKind],
    shell: &WeakEntity<Shell>,
    keys: &Rc<HeaderKeys>,
    keyboard: bool,
) -> Vec<Item> {
    let item = |label: &str, to: PanelMove, enabled: bool| {
        let (shell, keys) = (shell.clone(), keys.clone());
        Item::new(label.to_owned(), move |window, cx| {
            move_panel(&shell, &keys, kind, to, keyboard, window, cx)
        })
        .enabled(enabled)
    };
    let to = |place: DockPlacement| {
        item(
            &format!("Move to {}", region_name(place)),
            PanelMove::To(place, None),
            place != region,
        )
    };
    vec![
        to(DockPlacement::Left),
        to(DockPlacement::Right),
        to(DockPlacement::Bottom),
        Item::separator(),
        item(
            "Move Left",
            PanelMove::Along(-1),
            kinds.first() != Some(&kind),
        ),
        item(
            "Move Right",
            PanelMove::Along(1),
            kinds.last() != Some(&kind),
        ),
    ]
}

/// The keys of a focused header: Left and Right (Home, End) move the ring, Enter or Space shows the tab under it,
/// the menu key (or F10) opens its menu.
#[allow(clippy::too_many_arguments)]
fn header_key(
    e: &KeyDownEvent,
    region: DockPlacement,
    kinds: &[PanelKind],
    active: Option<PanelKind>,
    keys: &Rc<HeaderKeys>,
    shell: &WeakEntity<Shell>,
    window: &mut Window,
    cx: &mut App,
) {
    if kinds.is_empty() {
        return;
    }
    let here = keys.cursor.borrow().get(&region).copied();
    let here = here
        .or(active)
        .and_then(|k| kinds.iter().position(|x| *x == k))
        .unwrap_or(0);
    let to = match e.keystroke.key.as_str() {
        "left" => here.saturating_sub(1),
        "right" => (here + 1).min(kinds.len() - 1),
        "home" => 0,
        "end" => kinds.len() - 1,
        "enter" | "space" => {
            window.dispatch_action(kinds[here].show_action(), cx);
            // Showing a panel may give it the keyboard; the header keeps it.
            let focus = keys.focus(region, cx);
            window.focus(&focus, cx);
            return cx.stop_propagation();
        }
        "menu" | "f10" => {
            let at = keys.places.borrow().get(&region).map(|b| b.bottom_left());
            let items = tab_menu(kinds[here], region, kinds, shell, keys, true);
            popup::open(items, at.unwrap_or_default(), window, cx);
            return cx.stop_propagation();
        }
        _ => return,
    };
    keys.cursor.borrow_mut().insert(region, kinds[to]);
    window.refresh();
    cx.stop_propagation();
}

impl TabGroupRenderer for RegionFrame {
    fn frame(&self, group: &TabGroupContext, _: &mut Window, cx: &mut App) -> Stateful<Div> {
        let surface = match self.region(group, cx) {
            Some(_) => tk::ColorRole::Surface,
            None => tk::ColorRole::Canvas,
        };
        div().id("region").bg(theme::color(surface))
    }

    fn render_tab_bar(
        &self,
        group: &TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        match self.region(group, cx) {
            Some(placement) => {
                let actions = kind_at(group, group.active_ix(), cx)
                    .map(|kind| self.panels.header_actions(kind, cx))
                    .unwrap_or_default();
                self.header(placement, group, actions, window, cx)
                    .into_any_element()
            }
            None => Empty.into_any_element(),
        }
    }

    fn render_active_panel(
        &self,
        panel: AnyView,
        group: &TabGroupContext,
        _: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        if group.is_collapsed() {
            return Empty.into_any_element();
        }
        let region = self.region(group, cx);
        let (shell, keys) = (self.shell.clone(), self.keys.clone());
        div()
            .flex_1()
            .relative()
            .overflow_hidden()
            // A tab dropped on a region joins the end of its tabs.
            .when_some(region, |d, region| {
                d.debug_selector(move || format!("region-content {}", region_name(region)))
                    .on_drag_move(self.keys.track(Landing::Content(region)))
                    .on_drop(move |drag: &PanelDrag, window, cx| {
                        let to = PanelMove::To(region, None);
                        move_panel(&shell, &keys, drag.0, to, false, window, cx);
                    })
            })
            .child(match region {
                Some(_) => {
                    crate::kept::kept(panel, StyleRefinement::default().absolute().size_full())
                        .into_any_element()
                }
                // The workspace keeps its own parts: a frame of what moves on the canvas must not draw all of it.
                None => div().absolute().size_full().child(panel).into_any_element(),
            })
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::Face::{Icon, Name, Out};
    use super::faces;

    #[test]
    fn tabs_show_whole_names_or_icons() {
        let names = [50.0, 48.0, 60.0];
        let at = |room| faces(&names, Some(2), 16.0, room);
        assert_eq!(at(206.0), [Name; 3]);
        assert_eq!(at(205.0), [Icon, Icon, Name]);
        assert_eq!(at(140.0), [Icon, Icon, Name]);
        assert_eq!(at(139.0), [Icon; 3]);
        assert_eq!(at(64.0), [Icon; 3]);
        // The shown one is never the one that has no room.
        assert_eq!(at(63.0), [Icon, Out, Icon]);
        assert_eq!(at(20.0), [Out, Out, Icon]);
    }
}
