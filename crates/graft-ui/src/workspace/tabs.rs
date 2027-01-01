//! The workflow tabs, the header of the middle column: flat document tabs as tall as the row. The active one
//! has the canvas colour and no line under it, so it opens into the canvas; the others have the colour of the
//! bar, muted text and the line. Every title has a slot of one width on both sides (the workflow's or page's
//! icon, in whose place a run shows; the close cross, the unsaved dot or the pin), so a tab is as far from its
//! icon as from its last mark and nothing moves when a state changes. Back and forward stand at the left end, "+"
//! and the list of all tabs (when they do not fit) at the right end. The state is the canvas' (`canvas::tab_book`);
//! what a press does goes through the shell.

use crate::tip::Tooltip;
use gpui_kit::base::ElementExt as _;
use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Enter, Escape, Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use super::Workspace;
use crate::actions;
use crate::canvas::{CloseTabs, TabActivity, WorkflowInfo};
use crate::chrome::icon_button;
use crate::frame::{header_height, hint};
use crate::icons::{Icon, icon};
use crate::pages::PageKind;
use crate::popup::{self, Item};
use crate::theme::{self, StyledExt};

/// The payload of a tab being dragged: its workflow.
#[derive(Clone)]
pub struct TabDrag {
    pub uid: u64,
}

struct TabGhost(String, Icon);

impl Render for TabGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        // It hangs below the pointer, so the line in the row stays in sight.
        let label = div()
            .px(theme::px_space(tk::Space::M))
            .h(header_height())
            .max_w(theme::scaled(tk::dock::TAB_MAX_WIDTH))
            .flex()
            .items_center()
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Canvas))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .gap(theme::px_space(tk::Space::Xs))
            .child(icon(self.1, tk::Size::IconSmall, tk::ColorRole::Foreground))
            .child(div().truncate().child(self.0.clone()));
        div().pt(header_height()).child(label)
    }
}

/// The name field in the place of a tab's title.
struct Rename {
    uid: u64,
    input: Entity<InputState>,
    _follow: Subscription,
}

/// What the tab row remembers between frames.
pub(super) struct TabRow {
    /// The scroll of the tabs that are not pinned.
    scroll: ScrollHandle,
    /// The tab last scrolled into view, its place, and the width it had to fit in.
    revealed: Option<(u64, usize, Pixels)>,
    /// The tabs of the last frame, in their order.
    order: Vec<u64>,
    /// The pinned tabs stood still at the left end in the last frame.
    pins_still: Cell<bool>,
    /// Where each tab is in the window, from the last paint.
    places: Rc<RefCell<HashMap<u64, Bounds<Pixels>>>>,
    /// Where a dragged tab or file would land: the gap before the tab at this place.
    landing: Option<usize>,
    pointer: Point<Pixels>,
    rename: Option<Rename>,
    /// The tab a dragged asset waits over, and the wait until its workflow comes on screen.
    opens: Option<(u64, Task<()>)>,
    /// The row as one stop of the Tab key, and the tab the arrow keys are at.
    focus: FocusHandle,
    cursor: Option<u64>,
}

impl TabRow {
    pub fn new(cx: &mut Context<Workspace>) -> Self {
        Self {
            scroll: ScrollHandle::new(),
            revealed: None,
            order: Vec::new(),
            pins_still: Cell::default(),
            places: Rc::default(),
            landing: None,
            pointer: Point::default(),
            rename: None,
            opens: None,
            focus: cx.focus_handle().tab_stop(true),
            cursor: None,
        }
    }
}

/// What a screen reader says about a tab, and its tooltip under the name: everything its marks show.
fn marks(t: &WorkflowInfo) -> Vec<&'static str> {
    [
        (
            t.template,
            "a template of yours: saving changes the template",
        ),
        (t.pinned, "pinned"),
        (t.preview, "preview: double-click keeps it open"),
        (t.dirty, "unsaved changes"),
        (t.activity == TabActivity::Queued, "a run is waiting"),
        (
            t.activity == TabActivity::Paused,
            "a run is waiting: the queue is paused",
        ),
        (t.activity == TabActivity::Running, "running"),
        (t.activity == TabActivity::Failed, "the last run failed"),
    ]
    .into_iter()
    .filter_map(|(on, text)| on.then_some(text))
    .collect()
}

fn about(t: &WorkflowInfo) -> String {
    if PageKind::of(t.uid).is_some() {
        return t.title.clone();
    }
    let file = match &t.path {
        Some(path) => path.display().to_string(),
        None => "Not saved to a file yet".to_owned(),
    };
    let mut lines = vec![t.title.clone(), file];
    let marks = marks(t).join(", ");
    if let Some(first) = marks.get(..1) {
        lines.push(format!("{}{}", first.to_uppercase(), &marks[1..]));
    }
    lines.join("\n")
}

/// A line of one pixel at an edge of its parent; it takes no room, so every title keeps one baseline.
fn line() -> Div {
    div().absolute().bg(theme::color(tk::ColorRole::Divider))
}

/// A press of the pointer in the row leaves the keyboard where it is: Delete is about the selected nodes then,
/// not about a tab. Only the Tab key brings the keyboard into the row.
fn leave_focus(_: &MouseDownEvent, window: &mut Window, _: &mut App) {
    window.prevent_default();
}

fn slot() -> Div {
    div()
        .size(theme::scaled(tk::dock::TAB_SLOT))
        .flex_none()
        .relative()
        .flex()
        .items_center()
        .justify_center()
}

impl Workspace {
    /// The right end of a tab: close, or the pin of a pinned one; a dot in their place while it has unsaved
    /// changes and the pointer is elsewhere.
    fn end_slot(&self, t: &WorkflowInfo, group: &SharedString, cx: &mut Context<Self>) -> Div {
        let uid = t.uid;
        let (glyph, says) = match t.pinned {
            true => (Icon::Pin, format!("Unpin {}", t.title)),
            false => (Icon::Close, format!("Close {}", t.title)),
        };
        let pinned = t.pinned;
        let button = div()
            .id(("wf-end", uid))
            .role(Role::Button)
            .aria_label(says)
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(4, tk::State::Hover))))
            .when(t.dirty, |b| {
                b.invisible().group_hover(group.clone(), |s| s.visible())
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                cx.stop_propagation();
                this.with_shell(cx, |shell, cx| match pinned {
                    true => shell.pin_workflow(uid, window, cx),
                    false => shell.close_workflows(CloseTabs::This, Some(uid), window, cx),
                });
            }))
            .child(icon(glyph, tk::Size::IconSmall, tk::ColorRole::Muted));
        let dot = t.dirty.then(|| {
            div()
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .group_hover(group.clone(), |s| s.invisible())
                .child(
                    div()
                        .size(theme::scaled(tk::dock::DIRTY_DOT))
                        .rounded(theme::px_radius(tk::Radius::Full))
                        .bg(theme::color(tk::ColorRole::Foreground)),
                )
        });
        slot().children(dot).child(button)
    }

    fn render_tab(
        &self,
        t: &WorkflowInfo,
        at: usize,
        count: usize,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let uid = t.uid;
        let group = SharedString::from(format!("wf-tab-{uid}"));
        let ink = if t.active {
            tk::ColorRole::Foreground
        } else {
            tk::ColorRole::Muted
        };
        let page = PageKind::of(uid);
        // The assistant works on this workflow, whichever tab is on screen.
        let works = crate::assistant::working(cx).is_some_and(|d| t.doc.as_ref() == Some(&d));
        let still = |glyph| icon(glyph, tk::Size::IconSmall, ink).into_any_element();
        let mark = match t.activity {
            TabActivity::Running => {
                let side = theme::px_size(tk::Size::IconSmall);
                crate::spinner::spinner(side, theme::color(ink)).into_any_element()
            }
            TabActivity::Queued => still(Icon::Clock),
            TabActivity::Paused => still(Icon::Pause),
            TabActivity::Failed => still(Icon::ErrorCircle),
            TabActivity::Idle if works => crate::assistant::pulse(
                icon(Icon::Chat, tk::Size::IconSmall, tk::ColorRole::Accent),
                ("wf-assistant", uid),
            )
            .into_any_element(),
            TabActivity::Idle if t.template => still(Icon::Star),
            TabActivity::Idle => still(page.map_or(Icon::Workflow, PageKind::icon)),
        };
        let title = match self.tabs.rename.as_ref().filter(|r| r.uid == uid) {
            Some(rename) => self.rename_field(rename, cx).into_any_element(),
            None => div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .justify_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .when(t.preview, |d| d.italic())
                        .child(t.title.clone()),
                )
                .children(t.folder.clone().map(|folder| {
                    div()
                        .min_w_0()
                        .flex_shrink(2.0)
                        .truncate()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(folder)
                }))
                .into_any_element(),
        };
        let (tip, ghost) = (about(t), t.title.clone());
        let label = std::iter::once(t.title.as_str())
            .chain(t.folder.as_deref())
            .chain(marks(t))
            .chain(works.then_some("the assistant is working"))
            .collect::<Vec<_>>()
            .join(", ");
        // The ring of the arrow keys: the pointer never brings the keyboard here.
        let at_cursor = self.tabs.focus.is_focused(window) && self.tabs.cursor == Some(uid);
        let places = self.tabs.places.clone();
        let edge = theme::px_size(tk::Size::Hairline);
        div()
            .id(("wf-tab", uid))
            .group(group.clone())
            .role(Role::Tab)
            .aria_label(label)
            .aria_selected(t.active)
            .aria_position_in_set(at + 1)
            .aria_size_of_set(count)
            .on_prepaint(move |b, _, _| {
                places.borrow_mut().insert(uid, b);
            })
            .relative()
            .flex_none()
            .h_full()
            .min_w(theme::scaled(tk::dock::TAB_MIN_WIDTH))
            .max_w(theme::scaled(tk::dock::TAB_MAX_WIDTH))
            .px(theme::px_space(tk::Space::Xs))
            .gap(theme::px_space(tk::Space::Xs))
            .flex()
            .items_center()
            .type_role(tk::TypeRole::Ui)
            .whitespace_nowrap()
            .text_color(theme::color(ink))
            .when(t.active, |d| d.bg(theme::color(tk::ColorRole::Canvas)))
            .when(!t.active, |d| {
                d.hover(|s| s.text_color(theme::color(tk::ColorRole::Foreground)))
            })
            .child(
                slot()
                    .debug_selector(move || format!("tab-icon {uid}"))
                    .child(mark),
            )
            .child(title)
            .child(
                self.end_slot(t, &group, cx)
                    .debug_selector(move || format!("tab-end {uid}")),
            )
            .child(line().top_0().bottom_0().right_0().w(edge))
            .when(at_cursor, |d| {
                d.child(
                    div()
                        .absolute()
                        .inset_0()
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::BorderActive)),
                )
            })
            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
            .on_mouse_down(MouseButton::Left, leave_focus)
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                let keep = e.click_count() >= 2;
                this.with_shell(cx, |shell, cx| {
                    shell.show_workflow(uid, window, cx);
                    if keep {
                        shell.graph_do(cx, |c, cx| c.keep_preview(uid, cx));
                    }
                });
            }))
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(move |this, _, window, cx| {
                    this.with_shell(cx, |shell, cx| {
                        shell.close_workflows(CloseTabs::This, Some(uid), window, cx)
                    });
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    // Under the header row, not on the tab it belongs to.
                    let below = this
                        .tabs
                        .places
                        .borrow()
                        .get(&uid)
                        .map(|b| point(e.position.x, b.bottom()));
                    this.open_menu(uid, below.unwrap_or(e.position), window, cx);
                }),
            )
            // Pages stay right of the workflows.
            .when(page.is_none(), |d| {
                use crate::assets_tab::AssetDrag;
                let d = d
                    .drag_over::<AssetDrag>(|s, _, _, _| {
                        s.bg(theme::color(tk::ColorRole::SurfaceRaised))
                            .text_color(theme::color(tk::ColorRole::Foreground))
                    })
                    .on_drag_move(cx.listener(
                        move |this, e: &DragMoveEvent<AssetDrag>, window, cx| {
                            let over = e.bounds.contains(&e.event.position);
                            this.wait_over(uid, over, window, cx);
                        },
                    ))
                    .on_drop(cx.listener(move |this, drag: &AssetDrag, window, cx| {
                        this.tabs.opens = None;
                        this.with_shell(cx, |shell, cx| shell.show_workflow(uid, window, cx));
                        crate::assets_tab::use_in_workflow(drag.0.id.clone(), window, cx);
                    }));
                d.on_drag(TabDrag { uid }, move |_, _, _, cx| {
                    cx.new(|_| TabGhost(ghost.clone(), Icon::Workflow))
                })
            })
    }

    /// An asset held over a tab for a moment brings its workflow on screen, so that it can be dropped at its place there.
    fn wait_over(&mut self, uid: u64, over: bool, window: &mut Window, cx: &mut Context<Self>) {
        let waits = self.tabs.opens.as_ref().is_some_and(|(at, _)| *at == uid);
        match (over, waits) {
            (true, false) => {
                let wait = cx.spawn_in(window, async move |this, cx| {
                    let timer = cx.background_executor().timer(tk::timing::HOVER_CARD_DELAY);
                    timer.await;
                    let _ = this.update_in(cx, |this, window, cx| {
                        if cx.has_active_drag() {
                            this.with_shell(cx, |shell, cx| shell.show_workflow(uid, window, cx));
                        }
                    });
                });
                self.tabs.opens = Some((uid, wait));
            }
            (false, true) => self.tabs.opens = None,
            _ => {}
        }
    }

    /// A tab's right-click menu.
    fn open_menu(&self, uid: u64, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(shell) = self.shell.as_ref().and_then(|(s, _)| s.upgrade()) else {
            return;
        };
        let items = shell.read(cx).tab_menu(uid, &shell, cx);
        popup::open(items, at, window, cx);
    }

    // ----- renaming -----

    /// Opens the name field in the tab of `uid`, its whole text selected.
    pub(crate) fn rename(&mut self, uid: u64, window: &mut Window, cx: &mut Context<Self>) {
        let Some(name) = self.canvas.read(cx).name_of(uid) else {
            return;
        };
        let input = cx.new(|cx| InputState::new(window, cx).default_value(name));
        crate::numeric::focus_all(&input, window, cx);
        let follow = cx.subscribe_in(&input, window, |this, _, event: &InputEvent, window, cx| {
            // Leaving the field takes the name, like Enter.
            if matches!(event, InputEvent::Blur) {
                this.finish_rename(true, false, window, cx);
            }
        });
        self.tabs.rename = Some(Rename {
            uid,
            input,
            _follow: follow,
        });
        // A long name needs the room of the whole tab in view.
        self.tabs.revealed = None;
        cx.notify();
    }

    /// Closes the name field, with or without taking the name. A name that cannot be used is said, and the field
    /// stays open for another one when Enter asked.
    fn finish_rename(
        &mut self,
        take: bool,
        focus: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(rename) = self.tabs.rename.take() else {
            return;
        };
        cx.notify();
        if take {
            let name = rename.input.read(cx).value().to_string();
            let result = self
                .canvas
                .update(cx, |c, cx| c.rename_workflow(rename.uid, &name, cx));
            if let Err(why) = result {
                self.with_shell(cx, |shell, cx| shell.tell(why, cx));
                if focus {
                    self.tabs.rename = Some(rename);
                    return;
                }
            }
        }
        if focus {
            self.with_shell(cx, |shell, cx| shell.focus_canvas(window, cx));
        }
    }

    fn rename_field(&self, rename: &Rename, cx: &mut Context<Self>) -> Stateful<Div> {
        div()
            .id("wf-rename")
            .flex_1()
            .min_w(theme::scaled(tk::dock::TAB_MIN_WIDTH))
            .occlude()
            .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                this.finish_rename(true, true, window, cx);
                cx.stop_propagation();
            }))
            .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                this.finish_rename(false, true, window, cx);
                cx.stop_propagation();
            }))
            .on_mouse_down_out(
                cx.listener(|this, _, window, cx| this.finish_rename(true, true, window, cx)),
            )
            .child(
                Input::new(&rename.input)
                    .xsmall()
                    .aria_label("Workflow name"),
            )
    }

    // ----- dragging -----

    /// The gap the pointer is at: before the first tab whose middle is right of it.
    fn gap_at(&self, x: Pixels, tabs: &[WorkflowInfo]) -> usize {
        let places = self.tabs.places.borrow();
        tabs.iter()
            .position(|t| places.get(&t.uid).is_some_and(|b| x < b.center().x))
            .unwrap_or(tabs.len())
    }

    fn drag_over(&mut self, at: Point<Pixels>, row: Bounds<Pixels>, cx: &mut Context<Self>) {
        self.tabs.pointer = at;
        let landing = row.contains(&at).then(|| {
            let tabs = self.all_tabs(cx);
            self.gap_at(at.x, &tabs)
        });
        if self.tabs.landing != landing {
            self.tabs.landing = landing;
        }
        cx.notify();
    }

    /// While a drag is at an end of the row: scrolls it by one step and draws again.
    fn scroll_under_drag(&mut self, tabs: &[WorkflowInfo], window: &mut Window) {
        if self.tabs.landing.is_none() {
            return;
        }
        let view = self.tabs.scroll.bounds();
        let edge = theme::scaled(tk::dock::TAB_SCROLL_EDGE);
        let step = theme::scaled(tk::dock::TAB_SCROLL_STEP);
        let x = self.tabs.pointer.x;
        let by = if x < view.left() + edge {
            step
        } else if x > view.right() - edge {
            -step
        } else {
            return;
        };
        let mut offset = self.tabs.scroll.offset();
        let to = (offset.x + by).clamp(-self.tabs.scroll.max_offset().x, Pixels::ZERO);
        if to != offset.x {
            // The places are those of the last frame: they move along, so the line stays between two tabs.
            let moved = to - offset.x;
            let fixed = self.fixed_pins(tabs);
            let mut places = self.tabs.places.borrow_mut();
            for tab in &tabs[fixed..] {
                if let Some(place) = places.get_mut(&tab.uid) {
                    place.origin.x += moved;
                }
            }
            drop(places);
            offset.x = to;
            self.tabs.scroll.set_offset(offset);
            self.tabs.landing = Some(self.gap_at(x, tabs));
            window.request_animation_frame();
        }
    }

    /// Files dropped on the row: workflows open where they were dropped, anything else goes where it would go
    /// when dropped on the window.
    fn drop_files(&mut self, paths: &ExternalPaths, window: &mut Window, cx: &mut Context<Self>) {
        let mut gap = self.tabs.landing.take().unwrap_or(usize::MAX);
        let (flows, rest): (Vec<_>, Vec<_>) = paths
            .paths()
            .iter()
            .cloned()
            .partition(|p| graft_types::docfile::is_workflow_file(p));
        let canvas = self.canvas.clone();
        self.with_shell(cx, |shell, cx| {
            for path in flows {
                shell.open_file(path.clone(), window, cx);
                let opened = canvas.read(cx);
                let on_screen = opened.current_file().0;
                // A file that could not be read moved nothing.
                if on_screen == Some(graft_types::docfile::canonical(&path)) {
                    let uid = opened.active_uid();
                    canvas.update(cx, |c, cx| c.place_workflow(uid, gap, cx));
                    gap = gap.saturating_add(1);
                }
            }
            if !rest.is_empty() {
                shell.drop_paths(&rest, window, cx);
            }
        });
    }

    // ----- the keyboard -----

    /// The arrow keys move along the row, Enter shows the tab, Delete closes it, the menu key opens its menu.
    fn row_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        // The name field's own keys.
        if self.tabs.rename.is_some() {
            return;
        }
        let tabs = self.all_tabs(cx);
        let here = tabs
            .iter()
            .position(|t| Some(t.uid) == self.tabs.cursor)
            .or_else(|| tabs.iter().position(|t| t.active))
            .unwrap_or(0);
        let Some(uid) = tabs.get(here).map(|t| t.uid) else {
            return;
        };
        let to = match e.keystroke.key.as_str() {
            "left" => here.saturating_sub(1),
            "right" => (here + 1).min(tabs.len() - 1),
            "home" => 0,
            "end" => tabs.len() - 1,
            "enter" | "space" => {
                self.with_shell(cx, |shell, cx| shell.show_workflow(uid, window, cx));
                return cx.stop_propagation();
            }
            "delete" => {
                self.tabs.cursor = tabs.get(here + 1).or(tabs.first()).map(|t| t.uid);
                self.with_shell(cx, |shell, cx| {
                    shell.close_workflows(CloseTabs::This, Some(uid), window, cx)
                });
                return cx.stop_propagation();
            }
            "menu" | "f10" => {
                let at = self.tabs.places.borrow().get(&uid).map(|b| b.bottom_left());
                self.open_menu(uid, at.unwrap_or_default(), window, cx);
                return cx.stop_propagation();
            }
            _ => return,
        };
        self.tabs.cursor = tabs.get(to).map(|t| t.uid);
        self.reveal(&tabs, to);
        cx.stop_propagation();
        cx.notify();
    }

    /// Scrolls the tab at place `at` into view.
    fn reveal(&self, tabs: &[WorkflowInfo], at: usize) {
        let fixed = self.fixed_pins(tabs);
        if at >= fixed {
            self.tabs.scroll.scroll_to_item(at - fixed);
        }
    }

    /// How many pinned tabs stand still at the left end; none when they would take too much of the row, and
    /// then they scroll with the others.
    fn fixed_pins(&self, tabs: &[WorkflowInfo]) -> usize {
        let pinned = tabs.iter().filter(|t| t.pinned).count();
        let places = self.tabs.places.borrow();
        let width = tabs[..pinned]
            .iter()
            .filter_map(|t| places.get(&t.uid))
            .fold(Pixels::ZERO, |sum, b| sum + b.size.width);
        // The room of all tabs, whichever way they stand now.
        let view = self.tabs.scroll.bounds().size.width;
        let room = view + self.tabs_fixed_width(tabs, pinned);
        let fits = room.is_zero() || width <= room * tk::dock::TAB_PINNED_SHARE;
        if fits { pinned } else { 0 }
    }

    /// The width of the pinned tabs left of the scrolling ones, as they were drawn last.
    fn tabs_fixed_width(&self, tabs: &[WorkflowInfo], pinned: usize) -> Pixels {
        let left = self.tabs.scroll.bounds().left();
        let places = self.tabs.places.borrow();
        let first = tabs[..pinned].first().and_then(|t| places.get(&t.uid));
        match first {
            Some(b) if self.tabs.pins_still.get() => (left - b.left()).max(Pixels::ZERO),
            _ => Pixels::ZERO,
        }
    }

    // ----- the row -----

    pub(super) fn render_tabs(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let tabs: Vec<WorkflowInfo> = self.all_tabs(cx);
        self.tabs
            .places
            .borrow_mut()
            .retain(|uid, _| tabs.iter().any(|t| t.uid == *uid));
        if !cx.has_active_drag() {
            self.tabs.landing = None;
        }
        self.scroll_under_drag(&tabs, window);
        let active = tabs.iter().position(|t| t.active).unwrap_or(0);
        // A tab's menu borrows the keyboard and gives it back.
        let elsewhere = !self.tabs.focus.is_focused(window) && popup::overlay(cx).is_none();
        if elsewhere || !tabs.iter().any(|t| Some(t.uid) == self.tabs.cursor) {
            self.tabs.cursor = tabs.get(active).map(|t| t.uid);
        }
        let fixed = self.fixed_pins(&tabs);
        self.tabs.pins_still.set(fixed > 0);
        // The active tab comes into view when it changes or moves, and when the row gets narrower or wider.
        let now = tabs
            .get(active)
            .map(|t| (t.uid, active, self.tabs.scroll.bounds().size.width));
        if self.tabs.revealed != now {
            self.tabs.revealed = now;
            if active >= fixed {
                self.tabs.scroll.scroll_to_item(active - fixed);
            }
        }
        // Whether the tabs overflow is known after layout only: when that changes (a sidebar was dragged, a
        // tab opened), draw once more with or without the list.
        let overflows = self.tabs.scroll.max_offset().x > Pixels::ZERO;
        let width = self.tabs.scroll.bounds().size.width;
        // Other tabs may be under a pointer that did not move: what it is over shows from the next frame on.
        let order: Vec<u64> = tabs.iter().map(|t| t.uid).collect();
        let reordered = order != self.tabs.order;
        self.tabs.order = order;
        let (scroll, me) = (self.tabs.scroll.clone(), cx.entity_id());
        let measure = canvas(
            move |_, window, _| {
                let changed = reordered
                    || (scroll.max_offset().x > Pixels::ZERO) != overflows
                    || scroll.bounds().size.width != width;
                if changed {
                    window.on_next_frame(move |_, cx| cx.notify(me));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .size_0();
        let count = tabs.len();
        let mut items: Vec<Stateful<Div>> = tabs
            .iter()
            .enumerate()
            .map(|(i, t)| self.render_tab(t, i, count, window, cx))
            .collect();
        let loose = items.split_off(fixed);
        let edge = theme::px_size(tk::Size::Hairline);
        let canvas_view = self.canvas.read(cx);
        let (back, forward) = (canvas_view.can_go(true), canvas_view.can_go(false));
        let go = |id: &'static str, glyph, name: &'static str, to_back: bool, enabled: bool| {
            let says = if to_back {
                hint(name, &actions::WorkflowBack)
            } else {
                hint(name, &actions::WorkflowForward)
            };
            icon_button(id, glyph, false, enabled)
                .aria_label(says.clone())
                .tooltip(move |window, cx| Tooltip::new(says.clone()).build(window, cx))
                .when(enabled, |b| {
                    b.on_click(cx.listener(move |this, _, window, cx| {
                        this.with_shell(cx, |shell, cx| shell.go_workflow(to_back, window, cx))
                    }))
                })
        };
        let ends = || {
            div()
                .on_mouse_down(MouseButton::Left, leave_focus)
                .flex_none()
                .h_full()
                .px(theme::px_space(tk::Space::Xs))
                .flex()
                .items_center()
        };
        let start = ends()
            .relative()
            .child(go("wf-back", Icon::Back, "Back", true, back))
            .child(go("wf-forward", Icon::Forward, "Forward", false, forward))
            .child(line().top_0().bottom_0().right_0().w(edge));
        let plus_says = hint("New workflow", &actions::NewDocument);
        let plus = icon_button("wf-new", Icon::Plus, false, true)
            .aria_label(plus_says.clone())
            .tooltip(move |window, cx| Tooltip::new(plus_says.clone()).build(window, cx))
            // The new workflow takes the keyboard, so Space opens the palette as its empty state says.
            .on_click(|_, window, cx| window.dispatch_action(Box::new(actions::NewDocument), cx));
        let all = overflows.then(|| {
            icon_button("wf-all", Icon::CaretDown, false, true)
                .aria_label("All workflow tabs")
                .tooltip(|window, cx| popup::tooltip("All workflow tabs", window, cx))
                .on_click(cx.listener(|this, e: &ClickEvent, window, cx| {
                    let under = point(e.position().x, this.canvas_bounds.get().top());
                    this.open_list(under, window, cx)
                }))
        });
        // The row's own line runs under everything; the active tab stands over it.
        let under = line().left_0().right_0().bottom_0().h(edge);
        let landing = self.tabs.landing.map(|gap| self.landing_line(gap, &tabs));
        div()
            .id("wf-tabs")
            .role(Role::TabList)
            .aria_label("Workflow tabs")
            .track_focus(&self.tabs.focus)
            .on_key_down(cx.listener(Self::row_key))
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<TabDrag>, _, cx| {
                this.drag_over(e.event.position, e.bounds, cx)
            }))
            .on_drag_move(
                cx.listener(|this, e: &DragMoveEvent<ExternalPaths>, _, cx| {
                    this.drag_over(e.event.position, e.bounds, cx)
                }),
            )
            .on_drop(cx.listener(|this, d: &TabDrag, window, cx| {
                let (uid, gap) = (d.uid, this.tabs.landing.take());
                this.with_shell(cx, |shell, cx| {
                    if let Some(gap) = gap {
                        shell.graph_do(cx, |c, cx| c.place_workflow(uid, gap, cx));
                    }
                    shell.focus_canvas(window, cx);
                });
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.drop_files(paths, window, cx)
            }))
            .w_full()
            .flex_none()
            .h(header_height())
            .relative()
            .flex()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::Surface))
            .child(under)
            .child(start)
            .when(fixed > 0, |d| {
                d.child(div().flex_none().h_full().flex().children(items))
            })
            .child(
                div()
                    .id("wf-tabs-scroll")
                    .on_mouse_down(MouseButton::Left, leave_focus)
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .overflow_x_scroll()
                    .track_scroll(&self.tabs.scroll)
                    .children(loose),
            )
            .child(
                ends()
                    .relative()
                    .when(overflows, |d| {
                        // Over the last tab's own line when the row is scrolled to its end.
                        d.child(line().top_0().bottom_0().left(-edge).w(edge))
                    })
                    .child(plus)
                    .children(all),
            )
            .children(landing)
            // After the tabs, so it reads this frame's layout.
            .child(measure)
    }

    /// The line where a dragged tab will land: at the left edge of the tab after the gap.
    fn landing_line(&self, gap: usize, tabs: &[WorkflowInfo]) -> Div {
        let places = self.tabs.places.borrow();
        let view = self.tabs.scroll.bounds();
        let place = |i: usize| tabs.get(i).and_then(|t| places.get(&t.uid));
        let x = match place(gap) {
            Some(b) => b.left(),
            None => place(tabs.len().saturating_sub(1)).map_or(view.left(), Bounds::right),
        };
        let width = theme::px_size(tk::Size::SelectionEdge);
        let left = self.canvas_bounds.get().left();
        div()
            .absolute()
            .top_0()
            .bottom_0()
            .left((x.min(view.right()) - left - width / 2.0).max(Pixels::ZERO))
            .w(width)
            .bg(theme::color(tk::ColorRole::Foreground))
    }

    /// Where the tab of `uid` was drawn last, in the window.
    #[cfg(test)]
    pub(crate) fn tab_place(&self, uid: u64) -> Option<Bounds<Pixels>> {
        self.tabs.places.borrow().get(&uid).copied()
    }

    #[cfg(test)]
    pub(crate) fn focus_tabs(&self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.tabs.focus, cx);
    }

    /// The part of the row the tabs scroll in.
    #[cfg(test)]
    pub(crate) fn tab_view(&self) -> Bounds<Pixels> {
        self.tabs.scroll.bounds()
    }

    /// The list of all tabs, when they do not fit in the row.
    fn open_list(&self, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let me = cx.entity();
        let items = (self.all_tabs(cx).into_iter())
            .map(|t| {
                let (me, uid) = (me.clone(), t.uid);
                Item::new(t.full_name(), move |window, cx| {
                    me.update(cx, |this, cx| {
                        this.with_shell(cx, |shell, cx| shell.show_workflow(uid, window, cx))
                    })
                })
                .checked(t.active)
            })
            .collect();
        popup::open(items, at, window, cx);
    }
}
