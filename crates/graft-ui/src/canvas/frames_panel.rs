//! The Frames sidebar (Z1, right dock): every frame of the scope on the canvas, top to bottom, with
//! its colour, how many nodes it holds and its mode. A click jumps to the frame; Ctrl/Cmd-click adds
//! a frame to the selection and Shift-click selects a range. Bypass and Mute toggle the frame of the
//! row, or every selected frame when the row is selected; each toggle is one undo entry.

use gpui_kit::component::dock::{BasePanel, BasePanelView, PanelControl, PanelEvent, panel_handle};
use gpui_kit::*;
use graft_graph::FrameMode;
use graft_tokens as tk;
use graft_types::FrameId;
use std::sync::Arc;

use super::frame_commands::FrameRow;
use super::view::CanvasView;
use crate::bridge::EngineBridge;
use crate::icons::Icon;
use crate::sidebar::{Side, SidebarEntry};
use crate::theme::{self, StyledExt};
use crate::widgets::{message, text_button};

/// The persisted panel name; never change it.
const NAME: &str = "graft.sidebar.frames";

pub static SIDEBAR: SidebarEntry = SidebarEntry {
    name: NAME,
    title: "Frames",
    side: Side::Right,
    enabled: true,
    build,
};

/// The canvas made last: the sidebars of a window are built right after its canvas.
struct LastCanvas(WeakEntity<CanvasView>);

impl Global for LastCanvas {}

/// Called when a canvas is made, so the frames panel built next for its window follows it.
pub(super) fn note_canvas(canvas: WeakEntity<CanvasView>, cx: &mut App) {
    cx.set_global(LastCanvas(canvas));
}

fn build(_: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    let canvas = cx.try_global::<LastCanvas>().and_then(|c| c.0.upgrade());
    panel_handle(cx.new(|cx| FramesPanel::new(canvas, cx)))
}

pub struct FramesPanel {
    focus: FocusHandle,
    canvas: Option<WeakEntity<CanvasView>>,
    /// Selected rows, and the row a Shift-click extends from.
    selected: Vec<FrameId>,
    anchor: Option<FrameId>,
    _observe: Option<Subscription>,
}

impl EventEmitter<PanelEvent> for FramesPanel {}

impl FramesPanel {
    fn new(canvas: Option<Entity<CanvasView>>, cx: &mut Context<Self>) -> Self {
        // The canvas notifies on every change; the list is redrawn from its document.
        let observe = canvas
            .as_ref()
            .map(|c| cx.observe(c, |_, _, cx| cx.notify()));
        Self {
            focus: cx.focus_handle(),
            canvas: canvas.map(|c| c.downgrade()),
            selected: Vec::new(),
            anchor: None,
            _observe: observe,
        }
    }

    fn canvas(&self) -> Option<Entity<CanvasView>> {
        self.canvas.as_ref().and_then(WeakEntity::upgrade)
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
            if let Some(canvas) = self.canvas() {
                canvas.update(cx, |view, cx| view.jump_to_frame(id, cx));
            }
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
        if let Some(canvas) = self.canvas() {
            canvas.update(cx, |view, cx| view.toggle_frames_mode(&ids, mode, cx));
        }
    }

    fn row(
        &self,
        ix: usize,
        row: &FrameRow,
        rows: &Arc<Vec<FrameRow>>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let selected = self.selected.contains(&row.id);
        let swatch = div()
            .flex_none()
            .size(theme::px_size(tk::Size::IconSmall))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::Label(row.label)));
        let count = match row.members {
            1 => "1 node".to_owned(),
            n => format!("{n} nodes"),
        };
        let toggle =
            |name: &'static str, label: &'static str, mode: FrameMode, cx: &mut Context<Self>| {
                let id = row.id.clone();
                text_button((name, ix), label, row.mode == mode, true).on_click(cx.listener(
                    move |this, _: &ClickEvent, _, cx| {
                        cx.stop_propagation();
                        this.toggle(&id, mode, cx);
                    },
                ))
            };
        let (id, all) = (row.id.clone(), rows.clone());
        let title_ink = if row.mode.is_active() {
            tk::ColorRole::Foreground
        } else {
            tk::ColorRole::Muted
        };
        div()
            .id(("frames-row", ix))
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xxs))
            .cursor_pointer()
            .bg(theme::color(if selected {
                tk::ColorRole::SurfaceRaised
            } else {
                tk::ColorRole::Surface
            }))
            .on_click(
                cx.listener(move |this, e: &ClickEvent, _, cx| this.click_row(&all, &id, e, cx)),
            )
            .child(swatch)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .text_color(theme::color(title_ink))
                            .child(row.title.clone()),
                    )
                    .child(
                        div()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Faint))
                            .child(match row.mode {
                                FrameMode::Active => count,
                                mode => format!("{count} \u{b7} {}", mode.label()),
                            }),
                    ),
            )
            .child(toggle("frames-bypass", "Bypass", FrameMode::Bypass, cx))
            .child(toggle("frames-mute", "Mute", FrameMode::Mute, cx))
    }
}

impl Render for FramesPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let rows: Arc<Vec<FrameRow>> = Arc::new(
            self.canvas()
                .map(|c| c.read(cx).frame_rows())
                .unwrap_or_default(),
        );
        self.selected.retain(|id| rows.iter().any(|r| &r.id == id));
        let body = if rows.is_empty() {
            div()
                .flex_1()
                .child(message(
                    Icon::Grid,
                    "No frames here. Select nodes and press Frame Selection to group them.",
                    tk::ColorRole::Faint,
                ))
                .into_any_element()
        } else {
            let items: Vec<Stateful<Div>> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| self.row(i, r, &rows, cx))
                .collect();
            div()
                .id("frames-list")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .py(theme::px_space(tk::Space::Xs))
                .children(items)
                .into_any_element()
        };
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(body)
    }
}

impl Focusable for FramesPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for FramesPanel {
    fn panel_name(&self) -> &'static str {
        NAME
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl gpui_kit::component::dock::Panel for FramesPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(SIDEBAR.title.into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        SIDEBAR.title
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }
}
