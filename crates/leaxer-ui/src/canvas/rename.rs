//! Rename: a text field over a node's or a frame's title band (F2, the context menu, a double-click on
//! a frame title). Enter sets the title as one transaction (an empty node title goes back to the node
//! type's own, an empty frame title to "Frame"); Escape or a press outside closes the field without a
//! change.

use gpui_kit::component::input::{Enter, Escape, Input, InputState};
use gpui_kit::*;
use leaxer_graph::{EditOp, Transaction};
use leaxer_tokens::{ColorRole, Elevation, Radius, Size, Space};
use leaxer_types::{FrameId, NodeId};

use super::view::CanvasView;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// What the field renames.
#[derive(Clone, Debug)]
pub enum RenameTarget {
    Node(NodeId),
    Frame(FrameId),
}

pub struct Rename {
    pub target: RenameTarget,
    pub input: Entity<InputState>,
    /// Top-left of the node's title band (window px).
    pub at: Point<Pixels>,
}

impl CanvasView {
    /// Opens the rename field on the one selected node, or the one selected frame.
    pub(super) fn open_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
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
        let (Some(canvas), Some(ix)) = (self.shared.bounds.get(), self.shared.graph.borrow().find(id.as_str())) else { return };
        let (title, pos) = {
            let graph = self.shared.graph.borrow();
            let n = &graph.nodes[ix as usize];
            (n.title.clone(), n.pos)
        };
        let input = cx.new(|cx| InputState::new(window, cx).default_value(title));
        input.update(cx, |s, cx| {
            s.focus(window, cx);
            s.select_all(window, cx);
        });
        self.log(format_args!("rename open {id}"));
        self.rename = Some(Rename { target: RenameTarget::Node(id.clone()), input, at: self.viewport.to_screen(pos, canvas) });
        cx.notify();
    }

    /// Opens the rename field on frame `f` (selecting it).
    pub(super) fn open_frame_rename(&mut self, f: u32, window: &mut Window, cx: &mut Context<Self>) {
        let Some(canvas) = self.shared.bounds.get() else { return };
        let Some((id, title, pos)) = self.shared.graph.borrow().frames.get(f as usize).map(|fr| (FrameId::new(fr.id.as_ref()), fr.title.clone(), fr.bounds.origin)) else { return };
        self.select(leaxer_graph::SelectOp::Set(vec![leaxer_graph::Item::Frame(self.editor.scope().clone(), id.clone())]), cx);
        let input = cx.new(|cx| InputState::new(window, cx).default_value(title));
        input.update(cx, |s, cx| {
            s.focus(window, cx);
            s.select_all(window, cx);
        });
        self.log(format_args!("rename open frame {id}"));
        self.rename = Some(Rename { target: RenameTarget::Frame(id), input, at: self.viewport.to_screen(pos, canvas) });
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
        let text = r.input.read(cx).value().trim().to_owned();
        let id = match r.target {
            RenameTarget::Frame(id) => {
                self.rename_frame(&id, &text, cx);
                cx.notify();
                return;
            }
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

    pub(super) fn rename_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let r = self.rename.as_ref()?;
        Some(
            deferred(
                anchored().position(r.at).snap_to_window_with_margin(px_space(Space::S)).child(
                    div()
                        .id("canvas-rename")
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
                        .w(px_size(Size::NodeCardWidth))
                        .p(px_space(Space::Xxs))
                        .rounded(px_radius(Radius::Medium))
                        .bg(theme::color(ColorRole::SurfaceRaised))
                        .border_1()
                        .border_color(theme::color(ColorRole::Accent))
                        .elevation(Elevation::Popup)
                        .child(Input::new(&r.input)),
                ),
            )
            .with_priority(1)
            .into_any_element(),
        )
    }
}
