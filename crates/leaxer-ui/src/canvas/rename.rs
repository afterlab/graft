//! Rename: a text field in place of a node's or a frame's title (F2, the context menu, a double-click
//! on the title). It sits exactly on the title at the canvas zoom (same type role, size, weight and
//! left edge, the header's width, the band's fill), follows pans and zooms, and so opening it moves
//! nothing. Enter sets the title as one transaction (an empty node title goes back to the node
//! type's own, an empty frame title to "Frame"); Escape or a press outside closes the field without a
//! change.

use gpui_kit::component::input::{Enter, Escape, Input, InputState};
use gpui_kit::*;
use leaxer_graph::{EditOp, Transaction};
use leaxer_tokens::{self as tk, ColorRole, Space, TypeRole};
use leaxer_types::{FrameId, NodeId};

use super::view::CanvasView;
use crate::theme;

/// What the field renames.
#[derive(Clone, Debug)]
pub enum RenameTarget {
    Node(NodeId),
    Frame(FrameId),
}

pub struct Rename {
    pub target: RenameTarget,
    pub input: Entity<InputState>,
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
        let Some(ix) = self.shared.graph.borrow().find(id.as_str()) else { return };
        let title = self.shared.graph.borrow().nodes[ix as usize].title.clone();
        let input = cx.new(|cx| InputState::new(window, cx).default_value(title));
        input.update(cx, |s, cx| {
            s.focus(window, cx);
            s.select_all(window, cx);
        });
        self.log(format_args!("rename open {id}"));
        self.rename = Some(Rename { target: RenameTarget::Node(id.clone()), input });
        cx.notify();
    }

    /// Opens the rename field on frame `f` (selecting it).
    pub(super) fn open_frame_rename(&mut self, f: u32, window: &mut Window, cx: &mut Context<Self>) {
        let Some((id, title)) = self.shared.graph.borrow().frames.get(f as usize).map(|fr| (FrameId::new(fr.id.as_ref()), fr.title.clone())) else { return };
        self.select(leaxer_graph::SelectOp::Set(vec![leaxer_graph::Item::Frame(self.editor.scope().clone(), id.clone())]), cx);
        let input = cx.new(|cx| InputState::new(window, cx).default_value(title));
        input.update(cx, |s, cx| {
            s.focus(window, cx);
            s.select_all(window, cx);
        });
        self.log(format_args!("rename open frame {id}"));
        self.rename = Some(Rename { target: RenameTarget::Frame(id), input });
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

    /// Where the field sits now (canvas-relative screen px: origin, size), its type role at the canvas
    /// zoom (size, line height) and the fill behind it: exactly the title it replaces, so opening the
    /// field moves nothing.
    fn rename_geometry(&self, r: &Rename) -> Option<(Point<Pixels>, Size<Pixels>, tk::TypeRole, Pixels, Pixels, Hsla, Hsla)> {
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let zoom = self.viewport.zoom;
        let pad = tk::space(Space::S);
        let band = super::geometry::title_band();
        let (origin, width, role, ink, fill, min_px) = match &r.target {
            RenameTarget::Node(id) => {
                let n = &graph.nodes[graph.find(id.as_str())? as usize];
                let split = if n.category.is_empty() { n.width } else { n.width * (1.0 - tk::canvas::CATEGORY_SHARE) };
                let fill = super::paint::fills(n.label).0;
                (point(n.pos.x + pad, n.pos.y), split - 2.0 * pad, tk::canvas::NODE_TITLE_TYPE, theme::color(ColorRole::Foreground), fill, 0.0)
            }
            RenameTarget::Frame(id) => {
                let f = graph.frames.iter().find(|f| f.id.as_ref() == id.as_str())?;
                let label = tk::color(ColorRole::Label(f.label));
                let fill = theme::hsla(tk::color(ColorRole::Canvas).mix(label, tk::canvas::FRAME_FILL_OPACITY));
                (f.bounds.origin + point(pad, 0.0), f.bounds.size.width - 2.0 * pad, TypeRole::UiSmallStrong, theme::hsla(label), fill, tk::canvas::FRAME_TITLE_MIN_PX)
            }
        };
        let at = self.viewport.to_screen(origin, canvas) - canvas.origin;
        let font = tk::font(role);
        let text = px((font.size * zoom).max(min_px));
        let line = px(font.line_height * zoom).max(text);
        Some((at, size(px(width * zoom), px(band * zoom)), role, text, line, ink, fill))
    }

    pub(super) fn rename_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let r = self.rename.as_ref()?;
        let (at, area, role, text, line, ink, fill) = self.rename_geometry(r)?;
        let font = tk::font(role);
        Some(
            div()
                .id("canvas-rename")
                .absolute()
                .left(at.x)
                .top(at.y)
                .w(area.width)
                .h(area.height)
                .flex()
                .items_center()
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
                .bg(fill)
                .text_color(ink)
                .child(
                    Input::new(&r.input)
                        .appearance(false)
                        .h(area.height)
                        .px(Pixels::ZERO)
                        .py(Pixels::ZERO)
                        .font_family(font.family)
                        .font_weight(FontWeight(f32::from(font.weight)))
                        .text_size(text)
                        .line_height(line),
                )
                .into_any_element(),
        )
    }
}
