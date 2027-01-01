//! The picker of a model input, a file's page, and what the canvas asks the window for.

use super::*;
use crate::bridge::Severity;
use crate::canvas::ModelName;
use crate::models::library::Place;
use crate::models::picker::{PickerEvent, Want};
use crate::snack;

impl Shell {
    /// "Model Info": the page of the file in the library.
    pub(super) fn show_model_info(
        &mut self,
        model: &ModelName,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let engine = self.bridge.read(cx).engine().cloned();
        let all = engine.map(|e| e.models().list(&Default::default()));
        let found = all.unwrap_or_default().into_iter().find(|e| model.is(e));
        match found {
            Some(entry) => self.show_library(Some(Place::File(entry.path)), window, cx),
            None => {
                let said = format!("{model} is not in the model folders");
                snack::show(Severity::Warn, said, Vec::new(), cx);
            }
        }
    }

    /// The node that loads this file, in the workflow on screen; why not, when it could not be added.
    pub(super) fn use_model(
        &mut self,
        path: &std::path::Path,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let shelf = crate::models::shelf::of(&self.bridge, cx);
        let request = shelf.read(cx).catalog.loads.get(path).cloned();
        let Some(request) = request else {
            let said = "No node of the installed packs loads this file";
            return snack::show(Severity::Warn, said, Vec::new(), cx);
        };
        self.set_start(false, cx);
        self.focus_canvas(window, cx);
        let (bridge, graph) = (self.bridge.clone(), self.panels.graph().clone());
        let via = "the Model library";
        let said = PanelSet::add_loader(&bridge, &graph, &request, None, via, cx);
        snack::show(Severity::Info, said, Vec::new(), cx);
    }

    /// Open the model picker for one loader kind at a window position. The canvas calls this from a
    /// loader node's model field; the choice comes back as a note on the log.
    pub fn show_model_picker(
        &mut self,
        want: Want,
        at: Point<Pixels>,
        target: Option<crate::canvas::InputTarget>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // The picker fits the window: near the right or bottom edge it moves in (never off-screen).
        let (win, m) = (window.viewport_size(), theme::px_space(tk::Space::S));
        let (w, h) = (
            theme::px_size(tk::Size::ModelsDetailWidth),
            theme::px_size(tk::Size::ModelsDetailHeight),
        );
        let at = point(
            at.x.min(win.width - w - m).max(m),
            at.y.min(win.height - h - m).max(m),
        );
        let bridge = self.bridge.clone();
        let picker = cx.new(|cx| ModelPicker::new(bridge, want, cx));
        self._picker_subscription = Some(cx.subscribe_in(
            &picker,
            window,
            move |this, _, event: &PickerEvent, window, cx| match event {
                PickerEvent::Picked(entry) => {
                    let text = format!("model picked: {} ({})", entry.name, entry.detected.kind);
                    tracing::info!("{text}");
                    this.bridge
                        .update(cx, |b, cx| b.note(Severity::Info, "models", text, cx));
                    if let Some(target) = &target {
                        this.panels
                            .graph()
                            .update(cx, |canvas, cx| canvas.apply_model(target, entry, cx));
                    }
                }
                PickerEvent::Closed => this.close_picker(window, cx),
                PickerEvent::Info(path) => {
                    this.picker = None;
                    this.show_model_info(&ModelName::Path(path.clone()), window, cx);
                }
            },
        ));
        let focus = picker.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.picker = Some((picker, at));
        cx.notify();
    }

    /// What the canvas asks for: the log, the model picker for a loader input, the mask painter.
    pub(super) fn canvas_event(
        &mut self,
        event: &crate::canvas::CanvasEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use crate::canvas::CanvasEvent;
        match event {
            CanvasEvent::PickModel {
                target,
                kind,
                archs,
                folder,
                current,
                at,
            } => {
                let want = Want {
                    kind: kind.clone(),
                    archs: archs.clone(),
                    current: current.clone(),
                    folder: *folder,
                };
                self.show_model_picker(want, *at, Some(target.clone()), window, cx)
            }
            CanvasEvent::EditFields { target, node, text } => {
                self.open_fields_editor(target.clone(), node.clone(), text.clone(), window, cx)
            }
            CanvasEvent::ModelInfo { model } => self.show_model_info(model, window, cx),
            CanvasEvent::DownloadModel { plugin, model } => {
                crate::models::downloads::declared(plugin, model, window, cx)
            }
            CanvasEvent::InstallPlugins => self.install_missing_plugins(window, cx),
            CanvasEvent::WorkflowsChanged => {
                self.tabs_changed(cx);
                cx.notify();
            }
            CanvasEvent::ConfirmClose { uids } => self.ask_close(uids.clone(), cx),
            CanvasEvent::PathUsed { path, title } => self
                .start
                .update(cx, |start, cx| start.remember(path, title, cx)),
            CanvasEvent::Made { path, picture } => self
                .start
                .update(cx, |start, cx| start.made(path, picture, cx)),
            CanvasEvent::FilesMoved { from, to } => self
                .start
                .update(cx, |start, cx| start.files_moved(from, to, cx)),
            CanvasEvent::WorkflowOpened { graph, title } => {
                self.check_workflow_plugins(graph.clone(), title.clone(), cx)
            }
            CanvasEvent::DocumentArrived if self.canvas_covered() => {
                self.set_start(false, cx);
                self.focus_canvas(window, cx);
            }
            CanvasEvent::DocumentArrived => {}
            CanvasEvent::EscapeUnused => self.escape_run(cx),
            CanvasEvent::PaintMask { image, target } => {
                self.panels.set_mask_target(Some(target.clone()));
                // The mask painter lives in the output viewer: open the node's image there.
                self.show_panel(PanelKind::Outputs, window, cx);
                if let Some(image) = image {
                    self.panels.paint_file(image, cx);
                }
            }
        }
    }

    pub(super) fn close_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.picker = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }
}
