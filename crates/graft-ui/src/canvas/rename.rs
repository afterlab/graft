//! Rename: a text field in place of a node's or a frame's title (F2, the context menu, a double-click
//! on the title). It sits exactly on the title at the canvas zoom (same type role, size, weight and
//! left edge, the header's width, the band's fill), follows pans and zooms, and so opening it moves
//! nothing. Enter sets the title as one transaction (an empty node title goes back to the node
//! type's own, an empty frame title to "Frame"); Escape or a press outside closes the field without a
//! change.

use gpui_kit::component::input::{Enter, Escape, Input, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::{EditOp, Transaction};
use graft_tokens::{self as tk, ColorRole, Space, TypeRole};
use graft_types::{FrameId, NodeId};

use super::model::{Side, Socket};
use super::sockets::{SubSocket, socket_label};
use super::view::CanvasView;
use crate::theme;

/// What the field renames.
#[derive(Clone, Debug)]
pub enum RenameTarget {
    Node(NodeId),
    Frame(FrameId),
    /// A socket of a subgraph, in the row of the card (by id) that shows it.
    Socket(SubSocket, SharedString),
}

pub struct Rename {
    pub target: RenameTarget,
    pub input: Entity<InputState>,
    /// What the field showed when it opened (a one-line field drops line breaks): the same text again
    /// is no change.
    shown: SharedString,
}

impl Rename {
    fn open(target: RenameTarget, title: SharedString, window: &mut Window, cx: &mut App) -> Self {
        let input = cx.new(|cx| InputState::new(window, cx).default_value(title));
        let shown = input.read(cx).value();
        focus_all(&input, window, cx);
        Self { target, input, shown }
    }
}

impl CanvasView {
    /// Opens the rename field on the one selected node, or the one selected frame.
    pub(super) fn open_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty()
            && let Some(s) = self.lit_socket()
        {
            return self.open_socket_rename(s, window, cx);
        }
        if ids.is_empty()
            && let Some(f) = self.selected_frame()
        {
            self.open_frame_rename(f, window, cx);
            return;
        }
        let [id] = ids.as_slice() else {
            self.notice("Select one node or frame to rename");
            return;
        };
        let Some(ix) = self.shared.graph.borrow().find(id.as_str()) else { return };
        let title = self.shared.graph.borrow().nodes[ix as usize].title.clone();
        self.log(format_args!("rename open {id}"));
        self.rename = Some(Rename::open(RenameTarget::Node(id.clone()), title, window, cx));
        cx.notify();
    }

    /// Opens the rename field on frame `f` (selecting it).
    pub(super) fn open_frame_rename(&mut self, f: u32, window: &mut Window, cx: &mut Context<Self>) {
        let Some((id, title)) = self.shared.graph.borrow().frames.get(f as usize).map(|fr| (FrameId::new(fr.id.as_ref()), fr.title.clone())) else { return };
        self.select(graft_graph::SelectOp::Set(vec![graft_graph::Item::Frame(self.editor.scope().clone(), id.clone())]), cx);
        self.log(format_args!("rename open frame {id}"));
        self.rename = Some(Rename::open(RenameTarget::Frame(id), title, window, cx));
        cx.notify();
    }

    /// Opens the rename field on the subgraph socket at `s`, in its row.
    pub(super) fn open_socket_rename(&mut self, s: Socket, window: &mut Window, cx: &mut Context<Self>) {
        let Some(socket) = self.subgraph_socket(s) else { return };
        let Some(card) = self.shared.graph.borrow().nodes.get(s.node as usize).map(|n| n.id.clone()) else { return };
        let label = socket_label(&self.editor.doc(), &socket.sg, socket.input, &socket.name);
        self.log(format_args!("rename open socket {}", socket.name));
        self.rename = Some(Rename::open(RenameTarget::Socket(socket, card), label.into(), window, cx));
        cx.notify();
    }

    fn close_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.rename.take().is_some() {
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    /// Enter: one `SetNodeTitle` ("Rename Old to New"); unchanged text makes no entry.
    fn commit_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(r) = self.rename.take() else { return };
        window.focus(&self.focus, cx);
        let typed = r.input.read(cx).value();
        if typed == r.shown {
            cx.notify();
            return;
        }
        let text = typed.trim().to_owned();
        let id = match r.target {
            RenameTarget::Frame(id) => {
                self.rename_frame(&id, &text, cx);
                cx.notify();
                return;
            }
            RenameTarget::Socket(socket, _) => return self.rename_socket(&socket, text, cx),
            RenameTarget::Node(id) => id,
        };
        let old = super::labels::node(&self.shared.graph.borrow(), id.as_str());
        if text == old {
            cx.notify();
            return;
        }
        let title = (!text.is_empty()).then(|| text.clone());
        let label = if text.is_empty() { format!("Reset title of {old}") } else { format!("Rename {old} to {text}") };
        let op = EditOp::SetNodeTitle { scope: self.editor.scope().clone(), id, title };
        self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx);
    }

    /// The node and the frame (view-model indices) whose title the open rename field stands in
    /// for: the canvas leaves that title out while the field is open.
    pub(super) fn renaming(&self) -> (Option<u32>, Option<u32>) {
        let graph = self.shared.graph.borrow();
        match self.rename.as_ref().map(|r| &r.target) {
            Some(RenameTarget::Node(id)) => (graph.find(id.as_str()), None),
            Some(RenameTarget::Frame(id)) => (None, graph.frames.iter().position(|f| f.id.as_ref() == id.as_str()).map(|i| i as u32)),
            Some(RenameTarget::Socket(..)) | None => (None, None),
        }
    }

    /// Where the field sits now (canvas-relative screen px: origin, size), its type role at the canvas
    /// zoom (size, line height) and its ink: exactly the title it stands in for, inside the header
    /// and clear of the card's border, so opening it moves nothing.
    fn rename_geometry(&self, r: &Rename) -> Option<(Point<Pixels>, Size<Pixels>, tk::TypeRole, Pixels, Pixels, Hsla)> {
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let zoom = self.viewport.zoom;
        let pad = tk::space(Space::S);
        let edge = tk::size(tk::Size::Hairline);
        let band = super::geometry::title_band();
        // A live card's header starts inside its border, which is one screen pixel at every zoom (a
        // painted node has none); a frame's title is centred in its band.
        let mut border = Pixels::ZERO;
        let (origin, width, height, role, ink, min_px) = match &r.target {
            RenameTarget::Node(id) => {
                let ix = graph.find(id.as_str())?;
                let n = &graph.nodes[ix as usize];
                if super::viewport::Lod::for_zoom(zoom) == super::viewport::Lod::Full || self.pressed_live == Some(ix) {
                    border = px(edge);
                }
                // The title's room in the header the card laid out (the category keeps its place).
                let room = super::header::cached(n).map_or_else(|| super::header::fallback_title_width(n), |f| f.title_width);
                (point(n.pos.x + super::geometry::title_left(), n.pos.y), room, band, tk::canvas::NODE_TITLE_TYPE, theme::color(ColorRole::Foreground), 0.0)
            }
            RenameTarget::Frame(id) => {
                let f = graph.frames.iter().find(|f| f.id.as_ref() == id.as_str())?;
                let label = theme::hsla(tk::color(ColorRole::Label(f.label)));
                (f.bounds.origin + point(pad, edge), f.bounds.size.width - 2.0 * pad, band - 2.0 * edge, TypeRole::UiSmallStrong, label, tk::canvas::FRAME_TITLE_MIN_PX)
            }
            RenameTarget::Socket(socket, card) => {
                let n = &graph.nodes[graph.find(card)? as usize];
                let (side, i, _) = n.ports().find(|(side, _, p)| p.name.as_ref() == socket.name.as_str() && (super::project::is_fixed(card) || (*side == Side::Input) == socket.input))?;
                let row = super::geometry::row_rect(n, side, i)?;
                let inset = super::geometry::row_inset();
                (row.origin + point(inset, edge), row.size.width - 2.0 * inset, row.size.height - 2.0 * edge, tk::canvas::NODE_LABEL_TYPE, theme::color(ColorRole::Foreground), 0.0)
            }
        };
        let at = self.viewport.to_screen(origin, canvas) - canvas.origin + point(border, border);
        let font = tk::font(role);
        let text = px((font.size * zoom).max(min_px));
        // The painted title's line box: its size times the role's line-height ratio.
        let line = text * (font.line_height / font.size);
        Some((at, size(px(width * zoom), px(height * zoom)), role, text, line, ink))
    }

    /// The field: no fill and no border of its own (only the caret and the selection show), in
    /// place of the title, which the canvas leaves out meanwhile.
    pub(super) fn rename_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let r = self.rename.as_ref()?;
        let (at, area, role, text, line, ink) = self.rename_geometry(r)?;
        let font = tk::font(role);
        // A title is left out while its field is open; a row keeps its label, so the field covers it.
        let row = matches!(r.target, RenameTarget::Socket(..));
        Some(
            div()
                .id("canvas-rename")
                .when(row, |d| d.bg(theme::color(ColorRole::Field)).rounded(px(tk::canvas::NODE_CONTROL_RADIUS * self.viewport.zoom)).px(px(tk::space(Space::Xs) * self.viewport.zoom)))
                .absolute()
                .left(at.x)
                .top(at.y)
                .w(area.width)
                .h(area.height)
                .flex()
                .items_center()
                .overflow_hidden()
                .occlude()
                .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                    this.commit_rename(window, cx);
                    cx.stop_propagation();
                }))
                .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                    this.close_rename(window, cx);
                    cx.stop_propagation();
                }))
                .on_mouse_down_out(cx.listener(|this, _, window, cx| this.close_rename(window, cx)))
                .child(
                    Input::new(&r.input)
                        .appearance(false)
                        .bordered(false)
                        .focus_bordered(false)
                        .h(area.height)
                        .px(Pixels::ZERO)
                        .py(Pixels::ZERO)
                        .font_family(font.family)
                        .font_weight(FontWeight(f32::from(font.weight)))
                        .text_color(ink)
                        .text_size(text)
                        .line_height(line),
                )
                .into_any_element(),
        )
    }
}

/// Focuses the field with its whole text selected. The selection is made once the field has been
/// laid out (the frame after it opens), so the highlight shows from the start.
fn focus_all(input: &Entity<InputState>, window: &mut Window, cx: &mut App) {
    input.update(cx, |s, cx| s.focus(window, cx));
    let input = input.clone();
    window.on_next_frame(move |window, cx| input.update(cx, |s, cx| s.select_all(window, cx)));
}
