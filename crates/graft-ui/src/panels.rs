//! The panels of the window's regions. `PanelKind` names them: each has a title, the action that shows it and a
//! home (the workspace in the middle, a sidebar or the bottom panel) where the first layout puts it.

use gpui_kit::component::dock::{BasePanelView, DockPlacement, panel_handle};
use gpui_kit::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::actions;
use crate::assistant::AssistantPanel;
use crate::bridge::{BridgeEvent, EngineBridge, Severity};
use crate::canvas::{CanvasEvent, CanvasOptions, CanvasView, InputTarget};
use crate::icons::Icon;
use crate::logs::LogPanel;
use crate::models::ModelsPanel;
use crate::runs::QueuePanel;
use crate::viewer::{OutputsPanel, ViewerEvent};
use crate::workflows::{TemplatesPanel, WorkflowsPanel};
use crate::workspace::Workspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelKind {
    Graph,
    Workflows,
    Templates,
    Outputs,
    Models,
    Assistant,
    Queue,
    Log,
}

/// The assistant is turned off (`[assistant] enabled = false`): its panel, button and menu item are not there.
#[cfg(not(test))]
static NO_ASSISTANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Each test runs its app on a thread of its own, so a test can turn the Assistant off without the others seeing it.
#[cfg(test)]
thread_local! {
    static NO_ASSISTANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Said once, before the window is built.
pub fn set_assistant(enabled: bool) {
    #[cfg(not(test))]
    NO_ASSISTANT.store(!enabled, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    NO_ASSISTANT.set(!enabled);
}

fn assistant_off() -> bool {
    #[cfg(not(test))]
    return NO_ASSISTANT.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    NO_ASSISTANT.get()
}

impl PanelKind {
    /// Every panel, in the order its region shows it.
    pub const ALL: [PanelKind; 8] = [
        PanelKind::Graph,
        PanelKind::Workflows,
        PanelKind::Templates,
        PanelKind::Outputs,
        PanelKind::Models,
        PanelKind::Assistant,
        PanelKind::Queue,
        PanelKind::Log,
    ];

    /// Whether the app has this panel.
    pub fn enabled(self) -> bool {
        self != PanelKind::Assistant || !assistant_off()
    }

    /// The persisted panel name. Never change one once shipped.
    pub fn name(self) -> &'static str {
        match self {
            PanelKind::Graph => "graft.graph",
            PanelKind::Workflows => "graft.workflows",
            PanelKind::Templates => "graft.templates",
            PanelKind::Outputs => "graft.outputs",
            PanelKind::Queue => "graft.queue",
            PanelKind::Log => "graft.log",
            PanelKind::Models => "graft.models",
            PanelKind::Assistant => "graft.assistant",
        }
    }

    pub fn from_name(name: &str) -> Option<PanelKind> {
        PanelKind::ALL.into_iter().find(|k| k.name() == name)
    }

    pub fn title(self) -> &'static str {
        match self {
            PanelKind::Graph => "Canvas",
            PanelKind::Workflows => "Workflows",
            PanelKind::Templates => "Templates",
            PanelKind::Outputs => "Outputs",
            PanelKind::Queue => "Queue",
            PanelKind::Log => "Log",
            PanelKind::Models => "Models",
            PanelKind::Assistant => "Assistant",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            PanelKind::Workflows => Icon::Workflow,
            PanelKind::Templates => Icon::Star,
            PanelKind::Queue => Icon::Stack,
            PanelKind::Log => Icon::Terminal,
            PanelKind::Outputs => Icon::Image,
            PanelKind::Models => Icon::Models,
            PanelKind::Assistant => Icon::Chat,
            PanelKind::Graph => Icon::Grid,
        }
    }

    /// The panel an action shows, for the lists of actions to show its icon.
    pub fn opened_by(action: &dyn Action) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.show_action().partial_eq(action))
    }

    /// The region the first layout (and Reset Layout) puts this panel in; where it is now is the window's
    /// [`Arrangement`](crate::arrangement::Arrangement). The graph is the workspace in the middle.
    pub fn home(self) -> Option<DockPlacement> {
        match self {
            PanelKind::Graph => None,
            PanelKind::Workflows | PanelKind::Templates => Some(DockPlacement::Left),
            PanelKind::Outputs | PanelKind::Models | PanelKind::Assistant => {
                Some(DockPlacement::Right)
            }
            PanelKind::Queue | PanelKind::Log => Some(DockPlacement::Bottom),
        }
    }

    /// The Window menu's action for this panel: opens its region and shows it.
    pub fn show_action(self) -> Box<dyn Action> {
        match self {
            PanelKind::Graph => Box::new(actions::ShowGraph),
            PanelKind::Workflows => Box::new(actions::ShowWorkflows),
            PanelKind::Templates => Box::new(actions::ShowTemplates),
            PanelKind::Outputs => Box::new(actions::ShowOutputs),
            PanelKind::Queue => Box::new(actions::ShowQueue),
            PanelKind::Log => Box::new(actions::ShowLog),
            PanelKind::Models => Box::new(actions::ShowModels),
            PanelKind::Assistant => Box::new(actions::ShowAssistant),
        }
    }
}

/// The panel entities, built once per window and reused across arrangements.
#[derive(Clone)]
pub struct PanelSet {
    graph: Entity<CanvasView>,
    /// The middle column: the workflow tabs and the canvas under them.
    workspace: Entity<Workspace>,
    workflows: Entity<WorkflowsPanel>,
    templates: Entity<TemplatesPanel>,
    outputs: Entity<OutputsPanel>,
    models: Entity<ModelsPanel>,
    assistant: Entity<AssistantPanel>,
    log: Entity<LogPanel>,
    queue: Entity<QueuePanel>,
    /// The mask input the painter was opened from; a saved mask goes there.
    mask_target: Rc<RefCell<Option<InputTarget>>>,
}

impl PanelSet {
    pub fn new(bridge: &Entity<EngineBridge>, canvas: CanvasOptions, cx: &mut App) -> Self {
        let engine = bridge.read(cx).engine().cloned();
        // What lies here goes when Graft closes: a preview opened in another app says so.
        let temp = engine.as_ref().map(|e| e.config.data_dir.join("tmp"));
        // Such a preview stays while Graft runs, whatever else is cleaned up.
        let hold = engine.clone().map(|e| {
            let hold: crate::opener::Hold = Rc::new(move |files| e.hold_files("opened", files));
            hold
        });
        crate::opener::install(temp, hold, cx);
        let graph = cx.new(|cx| CanvasView::with_engine(canvas, engine, cx));
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        let mask_target: Rc<RefCell<Option<InputTarget>>> = Rc::default();
        let (canvas, target) = (graph.clone(), mask_target.clone());
        cx.subscribe(&outputs, move |_, event: &ViewerEvent, cx| {
            tracing::info!(?event, "viewer event");
            match event {
                ViewerEvent::RestoreGraph { graph, file } => canvas.update(cx, |view, cx| {
                    view.flag_outside(graph, file);
                    view.open_workflow((**graph).clone(), None, cx)
                }),
                ViewerEvent::MaskSaved { path } => {
                    if let Some(target) = target.borrow_mut().take() {
                        canvas.update(cx, |view, cx| view.apply_file_input(&target, path, cx));
                    }
                }
            }
        })
        .detach();
        let models = cx.new(|cx| ModelsPanel::new(bridge.clone(), cx));
        // Why a download did not begin, wherever it was asked for.
        if let Some(get) = crate::models::downloads::get_view() {
            let canvas = graph.clone();
            cx.subscribe(&get, move |_, said: &crate::models::downloads::Said, cx| {
                canvas.update(cx, |c, cx| c.tell(said.0.clone(), cx))
            })
            .detach();
        }
        let assistant =
            cx.new(|cx| AssistantPanel::new(bridge.clone(), graph.clone(), outputs.clone(), cx));
        let log = cx.new(|cx| LogPanel::new(bridge.clone(), cx));
        let queue =
            cx.new(|cx| QueuePanel::new(bridge.clone(), graph.clone(), outputs.clone(), cx));
        assistant.update(cx, |panel, _| panel.queue = Some(queue.clone()));
        // Run events reach the canvas for its node hover cards.
        let canvas = graph.clone();
        cx.subscribe(bridge, move |_, event: &BridgeEvent, cx| match &*event.0 {
            graft_core::EngineEvent::Run { run } => {
                canvas.update(cx, |view, cx| view.on_run_event(run, event.1.clone(), cx))
            }
            other => canvas.update(cx, |view, cx| view.on_engine_event(other, cx)),
        })
        .detach();
        let workspace = cx.new(|cx| Workspace::new(graph.clone(), cx));
        let workflows = cx.new(|cx| WorkflowsPanel::new(bridge.clone(), graph.clone(), cx));
        let templates = cx.new(|cx| TemplatesPanel::new(bridge.clone(), graph.clone(), cx));
        // The lists show where the workflow on screen is, and the Models panel what it needs.
        let (list, shipped) = (workflows.clone(), templates.clone());
        let follow = move |graph: &Entity<CanvasView>, cx: &mut App| {
            let (path, title) = graph.read(cx).current_file();
            list.update(cx, |panel, cx| panel.set_current(path.clone(), cx));
            shipped.update(cx, |panel, cx| panel.set_current(path, title, cx));
            let (doc, _) = graph.read(cx).current_workflow();
            let id = graph.read(cx).current_doc();
            crate::models::downloads::workflow_shown(doc, id, cx);
        };
        follow(&graph, cx);
        cx.subscribe(&graph, move |graph, event: &CanvasEvent, cx| {
            if matches!(event, CanvasEvent::WorkflowsChanged) {
                follow(&graph, cx);
            }
        })
        .detach();
        Self {
            graph,
            workspace,
            workflows,
            templates,
            outputs,
            models,
            assistant,
            log,
            queue,
            mask_target,
        }
    }

    /// A loader was asked for (button or drop): the graph panel adds the node (one undoable edit,
    /// at `at` in window coordinates or the canvas centre) and the log says what happened.
    pub fn add_loader(
        bridge: &Entity<EngineBridge>,
        graph: &Entity<CanvasView>,
        request: &crate::models::LoaderRequest,
        at: Option<Point<Pixels>>,
        via: &str,
        cx: &mut App,
    ) -> String {
        let result = graph.update(cx, |canvas, cx| canvas.add_loader(request, at, cx));
        let name = request.model.name.rsplit('/').next().unwrap_or_default();
        let said = match &result {
            Ok(_) => format!("Added {name} to the workflow."),
            Err(e) => format!("{name} was not added: {e}"),
        };
        let (severity, text) = match result {
            Ok(id) => (
                Severity::Info,
                format!(
                    "added {} ({id}) with {} through {via}",
                    request.node_type, request.model.name
                ),
            ),
            Err(e) => (
                Severity::Warn,
                format!(
                    "could not add the loader for {} through {via}: {e}",
                    request.model.name
                ),
            ),
        };
        tracing::info!("{text}");
        bridge.update(cx, |b, cx| b.note(severity, "models", text, cx));
        said
    }

    /// The model kind and architectures of the selected loader node, for opening its picker.
    pub fn selected_loader_kind(&self, cx: &App) -> Option<(String, Vec<String>)> {
        let loader = self.graph.read(cx).selected_loader();
        loader.map(|(_, kind, archs)| (kind, archs))
    }

    /// Files dropped on the window: the outputs panel opens them (and restores an embedded graph).
    pub fn drop_files(&self, paths: &[std::path::PathBuf], cx: &mut App) {
        self.outputs
            .update(cx, |panel, cx| panel.drop_paths(paths, cx));
    }

    /// The mask painter's hand-off: open `path` in the outputs panel for painting, without the
    /// graph restore a dropped file gets.
    pub fn paint_file(&self, path: &std::path::Path, cx: &mut App) {
        self.outputs.update(cx, |panel, cx| {
            panel.open_for_painting(path.to_path_buf(), cx)
        });
    }

    pub fn entity_id(&self, kind: PanelKind) -> EntityId {
        match kind {
            PanelKind::Graph => self.workspace.entity_id(),
            PanelKind::Workflows => self.workflows.entity_id(),
            PanelKind::Templates => self.templates.entity_id(),
            PanelKind::Outputs => self.outputs.entity_id(),
            PanelKind::Models => self.models.entity_id(),
            PanelKind::Assistant => self.assistant.entity_id(),
            PanelKind::Log => self.log.entity_id(),
            PanelKind::Queue => self.queue.entity_id(),
        }
    }

    /// The painter opens for this mask input: remember it for the mask the painter saves.
    pub fn set_mask_target(&self, target: Option<InputTarget>) {
        *self.mask_target.borrow_mut() = target;
    }

    pub fn graph(&self) -> &Entity<CanvasView> {
        &self.graph
    }

    pub fn models(&self) -> &Entity<ModelsPanel> {
        &self.models
    }

    pub fn assistant(&self) -> &Entity<AssistantPanel> {
        &self.assistant
    }

    /// The buttons a panel puts at the right end of its region's header while it shows.
    pub fn header_actions(&self, kind: PanelKind, cx: &App) -> Vec<AnyElement> {
        match kind {
            PanelKind::Workflows => WorkflowsPanel::header_actions(&self.workflows),
            PanelKind::Outputs => OutputsPanel::header_actions(&self.outputs),
            PanelKind::Models => ModelsPanel::header_actions(&self.models),
            PanelKind::Assistant => AssistantPanel::header_actions(&self.assistant),
            PanelKind::Log => LogPanel::header_actions(&self.log, cx),
            _ => Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn templates(&self) -> &Entity<TemplatesPanel> {
        &self.templates
    }

    pub fn workflows(&self) -> &Entity<WorkflowsPanel> {
        &self.workflows
    }

    pub fn workspace(&self) -> &Entity<Workspace> {
        &self.workspace
    }

    pub fn queue(&self) -> &Entity<QueuePanel> {
        &self.queue
    }

    pub fn outputs(&self) -> &Entity<OutputsPanel> {
        &self.outputs
    }

    pub fn handle(&self, kind: PanelKind) -> Arc<dyn BasePanelView> {
        match kind {
            PanelKind::Graph => panel_handle(self.workspace.clone()),
            PanelKind::Workflows => panel_handle(self.workflows.clone()),
            PanelKind::Templates => panel_handle(self.templates.clone()),
            PanelKind::Outputs => panel_handle(self.outputs.clone()),
            PanelKind::Models => panel_handle(self.models.clone()),
            PanelKind::Assistant => panel_handle(self.assistant.clone()),
            PanelKind::Log => panel_handle(self.log.clone()),
            PanelKind::Queue => panel_handle(self.queue.clone()),
        }
    }
}
