use super::*;
use crate::canvas::ModelName;

impl Shell {
    /// Open (or close) the Models dialog, a floating window you can drag a model out of.
    pub fn show_models(&mut self, open: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.models_open = open;
        if open {
            self.panels
                .models()
                .update(cx, |panel, cx| panel.request_focus(cx));
        } else {
            // The dialog's focus handle goes away with it: put focus back so shortcuts keep working.
            self.focus_canvas(window, cx);
        }
        cx.notify();
    }

    /// Open the Models window on one model.
    pub(super) fn show_model_info(
        &mut self,
        model: &ModelName,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.panels
            .models()
            .update(cx, |panel, cx| panel.show_model(model, window, cx));
        self.show_models(true, window, cx);
    }

    /// Open the model picker for one loader kind at a window position. The canvas calls this from a
    /// loader node's model field; the choice comes back as a `ModelsEvent::Picked` note on the log.
    pub fn show_model_picker(
        &mut self,
        kind: &str,
        arch: Option<String>,
        folder: bool,
        current: Option<String>,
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
        let kind = kind.to_owned();
        let panel = cx.new(|cx| ModelsPanel::picker(bridge, kind, arch, current, folder, cx));
        self._picker_subscription = Some(cx.subscribe_in(
            &panel,
            window,
            move |this, _, event: &ModelsEvent, window, cx| {
                match event {
                    ModelsEvent::Picked(entry) => {
                        let text =
                            format!("model picked: {} ({})", entry.name, entry.detected.kind);
                        tracing::info!("{text}");
                        this.bridge.update(cx, |b, cx| {
                            b.note(crate::bridge::Severity::Info, "models", text, cx)
                        });
                        if let Some(target) = &target {
                            this.panels
                                .graph()
                                .update(cx, |canvas, cx| canvas.apply_model(target, entry, cx));
                        }
                    }
                    ModelsEvent::Closed => this.close_picker(window, cx),
                    ModelsEvent::Download { plugin, model } => this
                        .bridge
                        .update(cx, |b, cx| b.download_model_clicked(plugin, model, cx)),
                    ModelsEvent::Info(path) => {
                        this.close_picker(window, cx);
                        this.show_model_info(&ModelName::Path(path.clone()), window, cx);
                    }
                    ModelsEvent::AddLoader(_) => {}
                }
            },
        ));
        let focus = panel.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.picker = Some((panel, at));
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
                arch,
                folder,
                current,
                at,
            } => self.show_model_picker(
                kind,
                arch.clone(),
                *folder,
                current.clone(),
                *at,
                Some(target.clone()),
                window,
                cx,
            ),
            CanvasEvent::ModelInfo { model } => self.show_model_info(model, window, cx),
            CanvasEvent::DownloadModel { plugin, model } => self
                .bridge
                .update(cx, |b, cx| b.download_model(plugin, model, cx)),
            CanvasEvent::InstallPlugins => self.install_missing_plugins(window, cx),
            CanvasEvent::WorkflowsChanged => {
                self.tabs_changed(cx);
                cx.notify();
            }
            CanvasEvent::ConfirmClose { uids } => self.ask_close(uids.clone(), window, cx),
            CanvasEvent::PathUsed { path, title } => self
                .start
                .update(cx, |start, cx| start.remember(path, title, cx)),
            CanvasEvent::WorkflowOpened { graph, title } => {
                self.check_workflow_plugins(graph.clone(), title.clone(), cx)
            }
            CanvasEvent::DocumentArrived if self.start_open => {
                self.set_start(false, cx);
                self.focus_canvas(window, cx);
            }
            CanvasEvent::DocumentArrived => {}
            CanvasEvent::EscapeUnused => {
                if self.stoppable(cx) {
                    self.cancel_run(cx);
                }
            }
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
