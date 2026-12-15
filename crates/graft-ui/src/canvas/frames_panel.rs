//! The Frames panel (left sidebar): every frame of the scope on the canvas, top to bottom, with its colour,
//! how many nodes it holds and its mode. A click jumps to the frame; Ctrl/Cmd-click adds a frame to the
//! selection and Shift-click selects a range. Bypass and Mute toggle the frame of the row, or every
//! selected frame when the row is selected; each toggle is one undo entry.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_graph::FrameMode;
use graft_tokens as tk;
use graft_types::FrameId;
use std::sync::Arc;

use super::frame_commands::FrameRow;
use super::view::CanvasView;
use crate::actions;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::panels::PanelKind;
use crate::popup::{self, Item};
use crate::rows;
use crate::theme;
use crate::widgets::message;

pub struct FramesPanel {
    focus: FocusHandle,
    canvas: Entity<CanvasView>,
    /// Selected rows, and the row a Shift-click extends from.
    selected: Vec<FrameId>,
    anchor: Option<FrameId>,
    _observe: Subscription,
}

impl EventEmitter<PanelEvent> for FramesPanel {}

impl FramesPanel {
    pub fn new(canvas: Entity<CanvasView>, cx: &mut Context<Self>) -> Self {
        // The canvas notifies on every change; the list is redrawn from its document.
        let observe = cx.observe(&canvas, |_, _, cx| cx.notify());
        Self {
            focus: cx.focus_handle(),
            canvas,
            selected: Vec::new(),
            anchor: None,
            _observe: observe,
        }
    }

    /// The region header's button while this panel shows.
    pub fn header_actions(panel: &Entity<Self>, _: &App) -> Vec<AnyElement> {
        let panel = panel.clone();
        vec![
            icon_button("frames-add", Icon::Plus, false, true)
                .tooltip(|window, cx| {
                    Tooltip::new("Frame the selected nodes (Ctrl+Shift+F)").build(window, cx)
                })
                // Frame Selection is the canvas's action, so the canvas takes the keyboard first.
                .on_click(move |_, window, cx| {
                    let focus = panel.read(cx).canvas.read(cx).focus_handle(cx);
                    window.focus(&focus, cx);
                    window.dispatch_action(Box::new(actions::FrameSelection), cx);
                })
                .into_any_element(),
        ]
    }

    fn click_row(
        &mut self,
        rows: &[FrameRow],
        id: &FrameId,
        e: &ClickEvent,
        cx: &mut Context<Self>,
    ) {
        let m = e.modifiers();
        if m.shift
            && let Some(from) = self
                .anchor
                .as_ref()
                .and_then(|a| rows.iter().position(|r| &r.id == a))
            && let Some(to) = rows.iter().position(|r| &r.id == id)
        {
            let (a, b) = (from.min(to), from.max(to));
            self.selected = rows[a..=b].iter().map(|r| r.id.clone()).collect();
        } else if m.secondary(cx) {
            match self.selected.iter().position(|s| s == id) {
                Some(at) => {
                    self.selected.remove(at);
                }
                None => self.selected.push(id.clone()),
            }
            self.anchor = Some(id.clone());
        } else {
            self.selected = vec![id.clone()];
            self.anchor = Some(id.clone());
            self.canvas
                .update(cx, |view, cx| view.jump_to_frame(id, cx));
        }
        cx.notify();
    }

    /// Bypass or Mute on a row: the selected frames when the row is one of them, else the row's frame.
    fn toggle(&mut self, id: &FrameId, mode: FrameMode, cx: &mut Context<Self>) {
        let ids = if self.selected.contains(id) {
            self.selected.clone()
        } else {
            vec![id.clone()]
        };
        self.canvas
            .update(cx, |view, cx| view.toggle_frames_mode(&ids, mode, cx));
    }

    /// A row's right-click menu.
    fn menu(&self, row: &FrameRow, cx: &mut Context<Self>) -> Vec<Item> {
        let (jump, jump_to) = (self.canvas.clone(), row.id.clone());
        let toggle = |label: &'static str, mode: FrameMode| {
            let (me, id) = (cx.entity(), row.id.clone());
            Item::new(label, move |_, cx| {
                me.update(cx, |this, cx| this.toggle(&id, mode, cx))
            })
            .checked(row.mode == mode)
        };
        vec![
            Item::new("Go to Frame", move |_, cx| {
                jump.update(cx, |view, cx| view.jump_to_frame(&jump_to, cx))
            }),
            Item::separator(),
            toggle("Bypass", FrameMode::Bypass),
            toggle("Mute", FrameMode::Mute),
        ]
    }

    fn row(
        &self,
        ix: usize,
        row: &FrameRow,
        all: &Arc<Vec<FrameRow>>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let selected = self.selected.contains(&row.id);
        let swatch = div()
            .flex_none()
            .size(theme::px_size(tk::Size::IconSmall))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::Label(row.label)));
        // The two modes are small toggles at the row's right end, lit while on; the node count is quiet.
        let toggle = |name: &'static str,
                      glyph: Icon,
                      label: &'static str,
                      mode: FrameMode,
                      cx: &mut Context<Self>| {
            let id = row.id.clone();
            let on = row.mode == mode;
            let hint = if on {
                format!("{label} is on: click to turn it off")
            } else {
                format!("{label} this frame's nodes")
            };
            icon_button((name, ix), glyph, on, true)
                .size(theme::px_size(tk::Size::StatusButton))
                .aria_label(hint.clone())
                .tooltip(move |window, cx| Tooltip::new(hint.clone()).build(window, cx))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    cx.stop_propagation();
                    this.toggle(&id, mode, cx);
                }))
        };
        let (id, all, menu_row) = (row.id.clone(), all.clone(), row.clone());
        let title_ink = if row.mode.is_active() {
            tk::ColorRole::Foreground
        } else {
            tk::ColorRole::Muted
        };
        rows::row(("frames-row", ix), selected)
            .on_click(
                cx.listener(move |this, e: &ClickEvent, _, cx| this.click_row(&all, &id, e, cx)),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    if !this.selected.contains(&menu_row.id) {
                        this.selected = vec![menu_row.id.clone()];
                        cx.notify();
                    }
                    popup::open(this.menu(&menu_row, cx), e.position, window, cx);
                }),
            )
            .child(
                div()
                    .w(theme::px_size(tk::Size::Icon))
                    .flex_none()
                    .flex()
                    .justify_center()
                    .child(swatch),
            )
            .child(rows::name(row.title.clone()).text_color(theme::color(title_ink)))
            .child(rows::note(row.members.to_string()))
            .child(
                div()
                    .flex_none()
                    .flex()
                    .child(toggle(
                        "frames-bypass",
                        Icon::StepForward,
                        "Bypass",
                        FrameMode::Bypass,
                        cx,
                    ))
                    .child(toggle(
                        "frames-mute",
                        Icon::Pause,
                        "Mute",
                        FrameMode::Mute,
                        cx,
                    )),
            )
    }
}

impl Render for FramesPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let all: Arc<Vec<FrameRow>> = Arc::new(self.canvas.read(cx).frame_rows());
        self.selected.retain(|id| all.iter().any(|r| &r.id == id));
        let list = if all.is_empty() {
            div()
                .flex_1()
                .child(message(
                    Icon::Frame,
                    "No frames in this graph. Select nodes and press Ctrl+Shift+F to frame them.",
                    tk::ColorRole::Muted,
                ))
                .into_any_element()
        } else {
            let items: Vec<Stateful<Div>> = all
                .iter()
                .enumerate()
                .map(|(i, r)| self.row(i, r, &all, cx))
                .collect();
            div()
                .id("frames-list")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .children(items)
                .into_any_element()
        };
        rows::body(&self.focus).child(list)
    }
}

impl Focusable for FramesPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for FramesPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Frames.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for FramesPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Frames.title()
    }
}
