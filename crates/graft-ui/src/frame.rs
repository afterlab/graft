//! The one frame every panel region uses: the left sidebar, the right sidebar and the bottom panel. It
//! draws the panel surface, the divider towards the workspace (one line, which is also the resize
//! handle) and the header (a title for one panel, plain tabs for several; at its right end the shown
//! panel's own buttons, then the close button). A panel only fills the space under the header, so no region can look different from another.
//!
//! The dock area keeps the layout (which region holds which panels, sizes, what is open); this file is
//! only its appearance and the pointer handling of the dividers.

use gpui_kit::component::dock::{
    DockArea, DockAreaRenderer, DockContext, DockEvent, DockPlacement, TabGroupContext,
    TabGroupRenderer,
};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, rc::Rc};

use crate::actions;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::layout_store::LAYOUT_VERSION;
use crate::panels::{PanelKind, PanelSet};
use crate::rows;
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

/// The dock area of the window, drawn by the panel frame.
pub fn dock_area(panels: PanelSet, window: &mut Window, cx: &mut App) -> Entity<DockArea> {
    cx.new(|cx| {
        let frame = PanelFrame {
            area: cx.entity().downgrade(),
            dragging: Rc::default(),
            panels,
        };
        DockArea::new("graft", Some(LAYOUT_VERSION), window, cx).with_renderer(Rc::new(frame))
    })
}

struct PanelFrame {
    area: WeakEntity<DockArea>,
    /// The region whose divider is being dragged.
    dragging: Rc<Cell<Option<DockPlacement>>>,
    /// Where a header gets the shown panel's buttons from.
    panels: PanelSet,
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
    let min = px(tk::dock::SIDEBAR_MIN);
    let room = |other| (bounds.size.width - open(other) - px(tk::dock::WORKSPACE_MIN)).max(min);
    match placement {
        DockPlacement::Left => {
            let most = bounds.left() + room(DockPlacement::Right);
            at.x = at.x.max(bounds.left() + min).min(most);
        }
        DockPlacement::Right => {
            let most = bounds.right() - room(DockPlacement::Left);
            at.x = at.x.min(bounds.right() - min).max(most);
        }
        _ => {}
    }
    at
}

/// A region's panels: the header and the panel under it. The workspace has neither: it draws its own
/// tab strip.
struct RegionFrame {
    panels: PanelSet,
}

fn kind_at(group: &TabGroupContext, ix: usize, cx: &App) -> Option<PanelKind> {
    PanelKind::from_name(group.panels().get(ix)?.panel_name(cx))
}

/// The region a group of panels is in (every panel has one home).
fn home(group: &TabGroupContext, cx: &App) -> Option<DockPlacement> {
    kind_at(group, 0, cx)?.home()
}

impl TabGroupRenderer for RegionFrame {
    fn frame(&self, group: &TabGroupContext, _: &mut Window, cx: &mut App) -> Stateful<Div> {
        let surface = match home(group, cx) {
            Some(_) => tk::ColorRole::Surface,
            None => tk::ColorRole::Canvas,
        };
        div().id("region").bg(theme::color(surface))
    }

    fn render_tab_bar(&self, group: &TabGroupContext, _: &mut Window, cx: &mut App) -> AnyElement {
        match home(group, cx) {
            Some(placement) => {
                let actions = kind_at(group, group.active_ix(), cx)
                    .map(|kind| self.panels.header_actions(kind, cx))
                    .unwrap_or_default();
                header(placement, group, actions, cx).into_any_element()
            }
            None => Empty.into_any_element(),
        }
    }

    fn render_active_panel(
        &self,
        panel: AnyView,
        group: &TabGroupContext,
        _: &mut Window,
        _: &mut App,
    ) -> AnyElement {
        if group.is_collapsed() {
            return Empty.into_any_element();
        }
        div()
            .flex_1()
            .relative()
            .overflow_hidden()
            .child(panel.cached(StyleRefinement::default().absolute().size_full()))
            .into_any_element()
    }
}

/// A region's header: what it holds at the left; at the right the shown panel's buttons, then close.
fn header(
    placement: DockPlacement,
    group: &TabGroupContext,
    actions: Vec<AnyElement>,
    cx: &App,
) -> Stateful<Div> {
    let kinds: Vec<PanelKind> = (0..group.panels().len())
        .filter_map(|ix| kind_at(group, ix, cx))
        .collect();
    let names = div()
        .flex_1()
        .min_w_0()
        .h_full()
        .flex()
        .items_center()
        .overflow_hidden()
        .gap(theme::px_space(tk::Space::L));
    let names = match kinds.as_slice() {
        // One panel: its name as a title.
        [kind] => names.child(
            div()
                .type_role(tk::TypeRole::Ui)
                .whitespace_nowrap()
                .child(kind.title()),
        ),
        _ => names.children(
            kinds
                .iter()
                .enumerate()
                .map(|(ix, kind)| panel_tab(*kind, ix == group.active_ix())),
        ),
    };
    let close = hint(
        &format!("Close {}", region_name(placement)),
        toggle_action(placement).as_ref(),
    );
    div()
        .id(("region-header", placement as usize))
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
        .children(actions)
        .child(
            icon_button(
                ("region-close", placement as usize),
                Icon::Close,
                false,
                true,
            )
            .aria_label(close.clone())
            .tooltip(move |window, cx| Tooltip::new(close.clone()).build(window, cx))
            .on_click(move |_, window, cx| window.dispatch_action(toggle_action(placement), cx)),
        )
}

/// A panel's tab: plain text, underlined in accent while its panel shows. It never looks like a workflow
/// tab (no fill, no close button, not joined to what is under it).
fn panel_tab(kind: PanelKind, active: bool) -> Stateful<Div> {
    let ink = if active {
        tk::ColorRole::Foreground
    } else {
        tk::ColorRole::Muted
    };
    div()
        .id(("panel-tab", kind as usize))
        .role(Role::Tab)
        .aria_label(kind.title())
        .h_full()
        .flex()
        .flex_none()
        .items_center()
        .relative()
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(ink))
        .cursor_pointer()
        .hover(|s| s.text_color(theme::color(tk::ColorRole::Foreground)))
        .on_click(move |_, window, cx| window.dispatch_action(kind.show_action(), cx))
        .child(kind.title())
        .when(active, |d| {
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
}
