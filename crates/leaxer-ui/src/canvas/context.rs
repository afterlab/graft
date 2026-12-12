//! Context menus: a right press selects what it hit (when it was not selected) and opens the
//! commands for it: nodes (clipboard, bypass, mute, group, frame, delete), links (insert a node,
//! add a reroute, delete), reroutes and frames (delete) or the canvas (add node, paste, select
//! all). Arrows move, Enter runs, Escape or a press outside closes.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_graph::{NodeMode, SelectOp};
use leaxer_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::hit::Hit;
use super::project::is_fixed;
use super::view::CanvasView;
use crate::actions::SHORTCUTS;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Copy,
    Cut,
    Paste,
    Duplicate,
    Delete,
    DeleteReconnect,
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
}

impl Command {
    fn label(self) -> &'static str {
        match self {
            Command::Copy => "Copy",
            Command::Cut => "Cut",
            Command::Paste => "Paste",
            Command::Duplicate => "Duplicate",
            Command::Delete => "Delete",
            Command::DeleteReconnect => "Delete and reconnect",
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
        }
    }

    /// The keymap row with the same label, as the menu shows it ("Ctrl+C").
    fn shortcut(self) -> Option<String> {
        let label = match self {
            Command::AddNode => "Add node",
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
}

pub struct ContextMenu {
    pub at: Point<Pixels>,
    pub items: Vec<Command>,
    pub highlight: usize,
    pub focus: FocusHandle,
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
            Hit::Node(ix) | Hit::Widget((ix, _)) if !is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id) => {
                let call = self.shared.graph.borrow().nodes[ix as usize].call.is_some();
                let mut items = vec![C::Copy, C::Cut, C::Duplicate, C::Bypass, C::Mute, C::Group];
                if call {
                    items.extend([C::OpenGroup(ix), C::Ungroup]);
                }
                items.extend([C::FrameSelection, C::Delete, C::DeleteReconnect]);
                items
            }
            Hit::Wire(w) => vec![C::InsertNode(w), C::AddReroute(w, graph_at), C::DeleteLink(w)],
            Hit::Reroute(_) | Hit::FrameTitle(_) | Hit::FrameCorner(_) => vec![C::Delete],
            _ => vec![C::AddNode, C::Paste, C::SelectAll],
        };
        let labels: Vec<&str> = items.iter().map(|c| c.label()).collect();
        self.log(format_args!("context menu [{}]", labels.join(", ")));
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        self.context = Some(ContextMenu { at, items, highlight: 0, focus });
        cx.notify();
    }

    pub(super) fn close_context(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.context.take().is_some() {
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    fn context_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_mut() else { return };
        let n = menu.items.len() as isize;
        match e.keystroke.key.as_str() {
            "up" => menu.highlight = (menu.highlight as isize - 1).rem_euclid(n) as usize,
            "down" => menu.highlight = (menu.highlight as isize + 1).rem_euclid(n) as usize,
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

    fn run_command(&mut self, cmd: Command, window: &mut Window, cx: &mut Context<Self>) {
        let at = self.context.as_ref().map(|m| m.at);
        self.close_context(window, cx);
        self.log(format_args!("command {}", cmd.label()));
        match cmd {
            Command::Copy => {
                self.copy(cx);
            }
            Command::Cut => self.cut(cx),
            Command::Paste => self.paste(cx),
            Command::Duplicate => self.duplicate(cx),
            Command::Delete => self.delete(false, "Delete", cx),
            Command::DeleteReconnect => self.delete(true, "Delete and reconnect", cx),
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
        }
    }

    pub(super) fn context_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.context.as_ref()?;
        let rows = menu.items.iter().enumerate().map(|(i, &cmd)| {
            div()
                .id(ElementId::NamedInteger("context-item".into(), i as u64))
                .h(px_size(Size::Control))
                .px(px_space(Space::MenuItemX))
                .flex()
                .items_center()
                .justify_between()
                .gap(px_space(Space::L))
                .rounded(px_radius(Radius::Small))
                .cursor_pointer()
                .when(i == menu.highlight, |d| d.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                .child(div().type_role(TypeRole::Ui).child(cmd.label()))
                .children(cmd.shortcut().map(|s| div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(s)))
                .on_click(cx.listener(move |this, _, window, cx| this.run_command(cmd, window, cx)))
        });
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
