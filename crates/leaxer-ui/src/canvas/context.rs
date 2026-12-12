//! Context menus: a right press selects what it hit (when it was not selected) and opens the
//! commands for it: nodes (rename, colour, collapse, lock, clipboard, bypass, mute, group, frame,
//! dissolve, delete), links (insert a node, add a reroute, delete), reroutes and frames (delete) or
//! the canvas (add node, paste, select all, wire style, minimap, fit). "Colour" and "Wire style"
//! open their choices in place. Arrows move, Enter runs, Escape or a press outside closes.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_graph::{NodeMode, SelectOp};
use leaxer_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::hit::Hit;
use super::project::is_fixed;
use super::view::CanvasView;
use super::wires::WireStyle;
use crate::actions::SHORTCUTS;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Rename,
    ColourMenu,
    /// A label colour 1..=8, or none.
    Colour(Option<u8>),
    /// Collapse (true) or expand the selection.
    Collapse(bool),
    /// Lock (true) or unlock the selection.
    Lock(bool),
    Copy,
    Cut,
    Paste,
    Duplicate,
    Delete,
    Dissolve,
    Bypass,
    Mute,
    Group,
    Ungroup,
    OpenGroup(u32),
    FrameSelection,
    SelectAll,
    AddNode,
    InsertNode(u32),
    AddReroute(u32, Point<f32>),
    DeleteLink(u32),
    WireStyleMenu,
    WireStyle(WireStyle),
    Minimap,
    Snap,
    FitView,
    Separator,
}

impl Command {
    fn label(self) -> String {
        let s = match self {
            Command::Rename => "Rename…",
            Command::ColourMenu => "Colour",
            Command::Colour(None) => "No colour",
            Command::Colour(Some(n)) => return tk::canvas::LABEL_NAMES[(n.clamp(1, 8) - 1) as usize].to_owned(),
            Command::Collapse(true) => "Collapse",
            Command::Collapse(false) => "Expand",
            Command::Lock(true) => "Lock",
            Command::Lock(false) => "Unlock",
            Command::Copy => "Copy",
            Command::Cut => "Cut",
            Command::Paste => "Paste",
            Command::Duplicate => "Duplicate",
            Command::Delete => "Delete",
            Command::Dissolve => "Dissolve",
            Command::Bypass => "Bypass",
            Command::Mute => "Mute",
            Command::Group => "Group",
            Command::Ungroup => "Ungroup",
            Command::OpenGroup(_) => "Open group",
            Command::FrameSelection => "Frame selection",
            Command::SelectAll => "Select all",
            Command::AddNode => "Add node…",
            Command::InsertNode(_) => "Insert node…",
            Command::AddReroute(..) => "Add reroute",
            Command::DeleteLink(_) => "Delete link",
            Command::WireStyleMenu => "Wire style",
            Command::WireStyle(w) => w.label(),
            Command::Minimap => "Minimap",
            Command::Snap => "Snap to grid",
            Command::FitView => "Fit view",
            Command::Separator => "",
        };
        s.to_owned()
    }

    /// The keymap row the command runs, as the menu shows it ("Ctrl+C").
    fn shortcut(self) -> Option<String> {
        let label = match self {
            Command::AddNode => "Add node".to_owned(),
            Command::Rename => "Rename".to_owned(),
            Command::Collapse(_) => "Collapse".to_owned(),
            Command::Lock(_) => "Lock".to_owned(),
            other => other.label(),
        };
        let keys = SHORTCUTS.iter().find(|s| s.label == label)?.keys;
        let part = |p: &str| match p {
            "secondary" if cfg!(target_os = "macos") => "Cmd".to_owned(),
            "secondary" => "Ctrl".to_owned(),
            other => {
                let mut c = other.chars();
                c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
            }
        };
        Some(keys.split('-').map(part).collect::<Vec<_>>().join("+"))
    }

    /// Opens a list of choices in place instead of running.
    fn opens_choices(self) -> bool {
        matches!(self, Command::ColourMenu | Command::WireStyleMenu)
    }
}

pub struct ContextMenu {
    pub at: Point<Pixels>,
    pub items: Vec<Command>,
    pub highlight: usize,
    pub focus: FocusHandle,
}

impl ContextMenu {
    /// Move the highlight by `d` rows, skipping separators.
    fn step(&mut self, d: isize) {
        let n = self.items.len() as isize;
        for _ in 0..n {
            self.highlight = (self.highlight as isize + d).rem_euclid(n) as usize;
            if self.items[self.highlight] != Command::Separator {
                return;
            }
        }
    }
}

/// What a menu row shows left of its label: a check, a colour swatch, or nothing.
enum Mark {
    None,
    Check(bool),
    Swatch(Option<u8>),
}

impl CanvasView {
    pub(super) fn open_context(&mut self, at: Point<Pixels>, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.close_palette(window, cx);
        self.close_menu(window, cx);
        let hit = self.hit_at(at, canvas);
        let graph_at = self.viewport.to_graph(at, canvas);
        let item = match hit {
            Hit::Node(ix) | Hit::Widget((ix, _)) => self.node_item(ix),
            Hit::Reroute(r) => self.reroute_item(r),
            Hit::FrameTitle(f) | Hit::FrameCorner(f) => self.frame_item(f),
            Hit::Wire(w) => self.link_item(w),
            _ => None,
        };
        if let Some(item) = item.filter(|i| !self.editor.selection().items.contains(i)) {
            self.select(SelectOp::Set(vec![item]), cx);
        }
        use Command as C;
        let items = match hit {
            Hit::Node(ix) | Hit::Widget((ix, _)) if !is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id) => self.node_menu(ix),
            Hit::Wire(w) => vec![C::InsertNode(w), C::AddReroute(w, graph_at), C::DeleteLink(w)],
            Hit::Reroute(_) | Hit::FrameTitle(_) | Hit::FrameCorner(_) => vec![C::Delete],
            _ => vec![C::AddNode, C::Paste, C::SelectAll, C::Separator, C::WireStyleMenu, C::Minimap, C::Snap, C::FitView],
        };
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        self.context = Some(ContextMenu { at, items, highlight: 0, focus });
        self.log_menu();
        cx.notify();
    }

    fn node_menu(&self, ix: u32) -> Vec<Command> {
        use Command as C;
        let ids = self.selected_nodes();
        let collapse = !self.all_selected(&ids, |n| n.collapsed);
        let lock = !self.all_selected(&ids, |n| n.locked);
        let call = self.shared.graph.borrow().nodes[ix as usize].call.is_some();
        let mut items = vec![C::Rename, C::ColourMenu, C::Collapse(collapse), C::Lock(lock), C::Separator, C::Copy, C::Cut, C::Paste, C::Duplicate];
        items.extend([C::Separator, C::Bypass, C::Mute, C::Group]);
        if call {
            items.extend([C::OpenGroup(ix), C::Ungroup]);
        }
        items.extend([C::FrameSelection, C::Separator, C::Dissolve, C::Delete]);
        items
    }

    fn log_menu(&self) {
        let Some(menu) = self.context.as_ref() else { return };
        let labels: Vec<String> = menu.items.iter().filter(|c| **c != Command::Separator).map(|c| c.label()).collect();
        self.log(format_args!("context menu [{}]", labels.join(", ")));
    }

    pub(super) fn close_context(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.context.take().is_some() {
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    fn context_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_mut() else { return };
        match e.keystroke.key.as_str() {
            "up" => menu.step(-1),
            "down" => menu.step(1),
            "enter" | "space" => {
                let cmd = menu.items[menu.highlight];
                self.run_command(cmd, window, cx);
            }
            "escape" => self.close_context(window, cx),
            _ => return,
        }
        cx.stop_propagation();
        cx.notify();
    }

    /// The choices a submenu command opens, in place of the menu's rows.
    fn choices(cmd: Command) -> Vec<Command> {
        match cmd {
            Command::ColourMenu => std::iter::once(Command::Colour(None)).chain((1..=8).map(|n| Command::Colour(Some(n)))).collect(),
            _ => WireStyle::ALL.into_iter().map(Command::WireStyle).collect(),
        }
    }

    fn run_command(&mut self, cmd: Command, window: &mut Window, cx: &mut Context<Self>) {
        if cmd == Command::Separator {
            return;
        }
        if cmd.opens_choices() {
            if let Some(menu) = self.context.as_mut() {
                menu.items = Self::choices(cmd);
                menu.highlight = 0;
            }
            self.log_menu();
            cx.notify();
            return;
        }
        let at = self.context.as_ref().map(|m| m.at);
        self.close_context(window, cx);
        self.log(format_args!("command {}", cmd.label()));
        match cmd {
            Command::Rename => self.open_rename(window, cx),
            Command::Colour(label) => self.set_colour(label, cx),
            Command::Collapse(_) => self.toggle_collapse(cx),
            Command::Lock(_) => self.toggle_lock(cx),
            Command::Copy => {
                self.copy(cx);
            }
            Command::Cut => self.cut(cx),
            Command::Paste => self.paste(cx),
            Command::Duplicate => self.duplicate(cx),
            Command::Delete => self.delete(false, "Delete", cx),
            Command::Dissolve => self.dissolve(cx),
            Command::Bypass => self.toggle_mode(NodeMode::Bypass, cx),
            Command::Mute => self.toggle_mode(NodeMode::Muted, cx),
            Command::Group => self.group(cx),
            Command::Ungroup => self.ungroup(cx),
            Command::OpenGroup(ix) => self.open_group(ix, cx),
            Command::FrameSelection => self.frame_selection(cx),
            Command::SelectAll => self.select_all(cx),
            Command::AddNode => self.open_palette(at.unwrap_or_else(|| self.drop_point()), None, window, cx),
            Command::InsertNode(w) => {
                let link = self.link_pending(w);
                self.open_palette(at.unwrap_or_else(|| self.drop_point()), link, window, cx);
            }
            Command::AddReroute(w, p) => self.add_reroute(w, p, cx),
            Command::DeleteLink(w) => self.delete_link(w, cx),
            Command::WireStyle(style) => self.set_wire_style(style, cx),
            Command::Minimap => self.toggle_minimap(cx),
            Command::Snap => self.toggle_snap(cx),
            Command::FitView => self.fit(cx),
            Command::ColourMenu | Command::WireStyleMenu | Command::Separator => {}
        }
    }

    fn mark(&self, cmd: Command) -> Mark {
        match cmd {
            Command::Colour(label) => Mark::Swatch(label),
            Command::WireStyle(w) => Mark::Check(w == self.settings.wire_style),
            Command::Minimap => Mark::Check(self.settings.minimap),
            Command::Snap => Mark::Check(self.settings.snap_to_grid),
            _ => Mark::None,
        }
    }

    fn menu_row(&self, i: usize, cmd: Command, lit: bool, cx: &mut Context<Self>) -> AnyElement {
        if cmd == Command::Separator {
            let line = div().h(px_size(Size::Hairline)).bg(theme::color(ColorRole::Border));
            return div().py(px_space(Space::Xxs)).child(line).into_any_element();
        }
        let side = px_size(Size::Icon);
        let lead = match self.mark(cmd) {
            Mark::None => None,
            Mark::Check(on) => Some(div().size(side).flex_none().when(on, |d| d.child(icon(Icon::Check, Size::Icon, ColorRole::Foreground)))),
            Mark::Swatch(label) => {
                let swatch = div().size(px_size(Size::IconSmall)).rounded(px_radius(Radius::Full));
                let swatch = match label {
                    Some(n) => swatch.bg(theme::color(ColorRole::Label(n))),
                    None => swatch.border_1().border_color(theme::color(ColorRole::Muted)),
                };
                Some(div().size(side).flex_none().flex().items_center().justify_center().child(swatch))
            }
        };
        let trail = if cmd.opens_choices() {
            Some(icon(Icon::CaretRight, Size::IconSmall, ColorRole::Muted).into_any_element())
        } else {
            cmd.shortcut().map(|s| div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(s).into_any_element())
        };
        div()
            .id(ElementId::NamedInteger("context-item".into(), i as u64))
            .h(px_size(Size::Control))
            .px(px_space(Space::MenuItemX))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .children(lead)
            .child(div().flex_1().type_role(TypeRole::Ui).child(cmd.label()))
            .children(trail)
            .on_click(cx.listener(move |this, _, window, cx| this.run_command(cmd, window, cx)))
            .into_any_element()
    }

    pub(super) fn context_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.context.as_ref()?;
        let rows: Vec<AnyElement> = menu.items.iter().enumerate().map(|(i, &cmd)| self.menu_row(i, cmd, i == menu.highlight, cx)).collect();
        Some(
            deferred(
                anchored().position(menu.at).snap_to_window_with_margin(px_space(Space::S)).child(
                    div()
                        .id("canvas-context")
                        .key_context("CanvasMenu")
                        .track_focus(&menu.focus)
                        .occlude()
                        .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| this.context_key(e, window, cx)))
                        .on_mouse_down_out(cx.listener(|this, _, window, cx| this.close_context(window, cx)))
                        .min_w(px_size(Size::MenuMinWidth))
                        .p(px_space(Space::Xxs))
                        .flex()
                        .flex_col()
                        .rounded(px_radius(Radius::Medium))
                        .bg(theme::color(ColorRole::SurfaceRaised))
                        .border_1()
                        .border_color(theme::color(ColorRole::Border))
                        .elevation(Elevation::Popup)
                        .text_color(theme::color(ColorRole::Foreground))
                        .children(rows),
                ),
            )
            .with_priority(1)
            .into_any_element(),
        )
    }
}
