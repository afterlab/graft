//! App mode state: the document it follows, the fields built from its interface, the run in flight.

use gpui_kit::component::input::{InputEvent, InputState, TextareaState};
use gpui_kit::component::slider::{SliderEvent, SliderState, SliderValue};
use gpui_kit::*;
use leaxer_core::{DocId, EngineEvent, JobId};
use leaxer_engine::RunEvent;
use leaxer_graph::GraphDoc;
use leaxer_registry::{ModelEntry, ModelQuery};
use serde_json::{Value, json};
use std::sync::Arc;

use super::fields::{Editor, Field, Kind, SEED_MODES, initial_value, kind_of, number_json, value_text};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::viewer::OutputsPanel;

/// What app mode asks the shell for.
#[derive(Clone, Debug)]
pub enum AppModeEvent {
    ShowGraph,
    ShowStart,
}

pub(super) enum RunState {
    Idle,
    /// `run` was sent; it returns once approvals are answered and the jobs are queued.
    Starting,
    Running { jobs: Vec<JobId>, step: u32, total: u32, activity: String },
    Done { ok: bool, text: String },
}

pub struct AppModePanel {
    pub(super) bridge: Entity<EngineBridge>,
    pub(super) focus: FocusHandle,
    pub(super) doc: Option<DocId>,
    pub(super) graph: Option<Arc<GraphDoc>>,
    pub(super) fields: Vec<Field>,
    pub(super) models: Vec<ModelEntry>,
    pub(super) run: RunState,
    pub(super) outputs: Entity<OutputsPanel>,
    /// Run problems that belong to no field.
    pub(super) problems: Vec<String>,
    pub(super) dirty: bool,
    /// A file chosen in the dialog, put into its field on the next render (it needs a window).
    pending_file: Option<(usize, std::path::PathBuf)>,
    pub(super) subscriptions: Vec<Subscription>,
    _bridge_subscription: Subscription,
}

impl EventEmitter<AppModeEvent> for AppModePanel {}

impl AppModePanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| this.on_engine_event(&event.0, cx));
        let mut panel = Self {
            bridge,
            focus: cx.focus_handle(),
            doc: None,
            graph: None,
            fields: Vec::new(),
            models: Vec::new(),
            run: RunState::Idle,
            outputs,
            problems: Vec::new(),
            dirty: false,
            pending_file: None,
            subscriptions: Vec::new(),
            _bridge_subscription: subscription,
        };
        panel.follow_engine(cx);
        panel
    }

    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus
    }

    /// Follow the engine's active document (called when app mode is shown and on document events).
    pub fn follow_engine(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else { return };
        let Some(doc) = engine.active_document() else { return };
        let Some(snapshot) = engine.with_session(&doc, |s| s.snapshot()) else { return };
        if self.doc.as_ref() == Some(&doc) && self.graph.as_ref().is_some_and(|g| Arc::ptr_eq(g, &snapshot)) {
            return;
        }
        self.doc = Some(doc);
        self.graph = Some(snapshot);
        self.models = engine.models().list(&ModelQuery::default());
        self.dirty = true;
        cx.notify();
    }

    /// Show a graph without an engine document (development launchers); running needs a document.
    pub fn set_graph(&mut self, graph: Arc<GraphDoc>, cx: &mut Context<Self>) {
        self.graph = Some(graph);
        self.dirty = true;
        cx.notify();
    }

    pub fn outputs(&self) -> &Entity<OutputsPanel> {
        &self.outputs
    }

    fn on_engine_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::DocOpened { .. } | EngineEvent::DocChanged { .. } | EngineEvent::DocClosed { .. } => self.follow_engine(cx),
            EngineEvent::ModelsChanged => {
                if let Some(engine) = self.bridge.read(cx).engine() {
                    self.models = engine.models().list(&ModelQuery::default());
                    cx.notify();
                }
            }
            EngineEvent::Run { run } => self.on_run_event(run, cx),
            _ => {}
        }
    }

    fn on_run_event(&mut self, run: &RunEvent, cx: &mut Context<Self>) {
        let RunState::Running { jobs, step, total, activity } = &mut self.run else { return };
        match run {
            RunEvent::NodeProgress { job, step: s, total: t, activity: a, .. } if jobs.contains(job) => {
                (*step, *total, *activity) = (*s, *t, a.clone());
            }
            RunEvent::JobFinished { job, status, outputs, error } if jobs.contains(job) => {
                jobs.retain(|j| j != job);
                let failed = error.as_ref().map(|e| e.message.clone());
                let ok = failed.is_none() && matches!(status, leaxer_engine::JobStatus::Succeeded);
                let text = match (&failed, ok) {
                    (Some(m), _) => format!("The run failed: {m}"),
                    (None, true) => format!("Finished: {} output{}.", outputs.len(), if outputs.len() == 1 { "" } else { "s" }),
                    (None, false) => format!("The run ended as {status:?}."),
                };
                if jobs.is_empty() {
                    self.run = RunState::Done { ok, text };
                    self.outputs.update(cx, |panel, cx| panel.select_front(cx));
                }
            }
            _ => {}
        }
        cx.notify();
    }

    /// Rebuild the fields from the current graph's interface. Values the user typed stay when the
    /// input still exists.
    pub(super) fn ensure_fields(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((ix, path)) = self.pending_file.take() {
            self.set_file(ix, &path, window, cx);
        }
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.subscriptions.clear();
        let Some(graph) = self.graph.clone() else {
            self.fields.clear();
            return;
        };
        let old: Vec<(String, Value)> = self.fields.iter().map(|f| (f.input.port.name.to_string(), f.value.clone())).collect();
        let mut fields = Vec::new();
        for input in &graph.interface.inputs {
            let kind = kind_of(input);
            let mut value = initial_value(&graph, input, &kind);
            if let Some((_, v)) = old.iter().find(|(n, _)| n == input.port.name.as_str()) {
                value = v.clone();
            }
            let ix = fields.len();
            let editor = self.make_editor(ix, &kind, &value, window, cx);
            let (integer, label) = (matches!(kind, Kind::Slider { integer: true, .. } | Kind::Number { integer: true }), input.port.label.clone().unwrap_or_else(|| input.port.name.to_string()));
            fields.push(Field {
                input: input.clone(),
                label,
                group: input.port.group.clone().unwrap_or_else(|| "Inputs".to_owned()),
                integer,
                editor,
                value,
                error: None,
            });
        }
        self.fields = fields;
    }

    fn make_editor(&mut self, ix: usize, kind: &Kind, value: &Value, window: &mut Window, cx: &mut Context<Self>) -> Editor {
        let text = value_text(value);
        let single = |this: &mut Self, text: String, window: &mut Window, cx: &mut Context<Self>| -> Entity<InputState> {
            let state = cx.new(|cx| InputState::new(window, cx).default_value(text));
            this.subscriptions.push(cx.subscribe_in(&state, window, move |this, _, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.edited(ix, cx);
                }
            }));
            state
        };
        match kind {
            Kind::Text => Editor::Text(single(self, text, window, cx)),
            Kind::Number { .. } => Editor::Number(single(self, text, window, cx)),
            Kind::Seed => Editor::Seed(single(self, value.get("value").map(value_text).unwrap_or_default(), window, cx)),
            Kind::File => Editor::File(single(self, text, window, cx)),
            Kind::Prompt => {
                let state = cx.new(|cx| TextareaState::new(window, cx).auto_grow(3, 8).default_value(text));
                self.subscriptions.push(cx.subscribe_in(&state, window, move |this, _, event: &InputEvent, _, cx| {
                    if matches!(event, InputEvent::Change) {
                        this.edited(ix, cx);
                    }
                }));
                Editor::Prompt(state)
            }
            Kind::Slider { min, max, step, .. } => {
                let start = value.as_f64().unwrap_or(*min) as f32;
                let state = cx.new(|_| SliderState::new().min(*min as f32).max(*max as f32).step(*step as f32).default_value(start));
                self.subscriptions.push(cx.subscribe_in(&state, window, move |this, _, event: &SliderEvent, _, cx| {
                    if matches!(event, SliderEvent::Change(_)) {
                        this.edited(ix, cx);
                    }
                }));
                Editor::Slider(state)
            }
            Kind::Choice(options) => Editor::Choice(options.clone()),
            Kind::Toggle => Editor::Toggle,
            Kind::Model(kind) => Editor::Model { kind: kind.clone() },
            Kind::Fixed => Editor::Fixed,
        }
    }

    /// An editor changed: copy its text or position into the field's JSON value.
    fn edited(&mut self, ix: usize, cx: &mut Context<Self>) {
        let Some(field) = self.fields.get_mut(ix) else { return };
        let integer = field.integer;
        let parsed: Result<Value, String> = match &field.editor {
            Editor::Text(s) => Ok(Value::from(s.read(cx).value().to_string())),
            Editor::Prompt(s) => Ok(Value::from(s.read(cx).value().to_string())),
            Editor::File(s) => {
                let t = s.read(cx).value().to_string();
                Ok(if t.trim().is_empty() { Value::Null } else { json!({"path": t.trim()}) })
            }
            Editor::Number(s) => {
                let t = s.read(cx).value().to_string();
                number_json(&t, integer).ok_or_else(|| format!("{:?} is not {}", t.trim(), if integer { "a whole number" } else { "a number" }))
            }
            Editor::Seed(s) => {
                let t = s.read(cx).value().to_string();
                t.trim().parse::<u64>().map(|n| json!({"mode": field.value.get("mode").cloned().unwrap_or(json!("fixed")), "value": n})).map_err(|_| format!("{:?} is not a seed (0 to 2^64-1)", t.trim()))
            }
            Editor::Slider(s) => {
                let v = match s.read(cx).value() {
                    SliderValue::Single(v) | SliderValue::Range(_, v) => f64::from(v),
                };
                Ok(if integer { Value::from(v.round() as i64) } else { Value::from((v * 1000.0).round() / 1000.0) })
            }
            _ => return,
        };
        match parsed {
            Ok(v) => {
                field.value = v;
                field.error = None;
            }
            Err(e) => field.error = Some(e),
        }
        cx.notify();
    }

    pub(super) fn set_value(&mut self, ix: usize, value: Value, cx: &mut Context<Self>) {
        if let Some(field) = self.fields.get_mut(ix) {
            field.value = value;
            field.error = None;
            cx.notify();
        }
    }

    pub(super) fn set_seed_mode(&mut self, ix: usize, mode: &str, cx: &mut Context<Self>) {
        if !SEED_MODES.contains(&mode) {
            return;
        }
        if let Some(field) = self.fields.get_mut(ix) {
            let value = field.value.get("value").cloned().unwrap_or(json!(0));
            field.value = json!({"mode": mode, "value": value});
            cx.notify();
        }
    }

    /// A file path for a `File` input (dialog or drop).
    pub(super) fn set_file(&mut self, ix: usize, path: &std::path::Path, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(Field { editor: Editor::File(state), .. }) = self.fields.get(ix) {
            let text = path.display().to_string();
            state.update(cx, |s, cx| s.set_value(text, window, cx));
        }
    }

    pub(super) fn pick_file(&mut self, ix: usize, cx: &mut Context<Self>) {
        let chosen = cx.prompt_for_paths(PathPromptOptions { files: true, directories: false, multiple: false, prompt: None });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = chosen.await {
                if let Some(path) = paths.into_iter().next() {
                    this.update(cx, |panel, cx| {
                        panel.pending_file = Some((ix, path));
                        cx.notify();
                    })
                    .ok();
                }
            }
        })
        .detach();
    }

    /// Compatible, supported model files for a `ModelFile<kind>` input.
    pub(super) fn models_for(&self, kind: &str) -> Vec<&ModelEntry> {
        let mut found: Vec<&ModelEntry> = self.models.iter().filter(|m| m.detected.kind.as_str() == kind && m.detected.unsupported.is_none()).collect();
        found.sort_by(|a, b| a.name.cmp(&b.name));
        found
    }

    pub(super) fn choose_model(&mut self, ix: usize, entry: &ModelEntry, cx: &mut Context<Self>) {
        let reference = leaxer_types::ModelRef {
            sha256: entry.sha256.clone(),
            name: entry.name.clone(),
            kind: entry.detected.kind.clone(),
            arch: entry.detected.arch.clone(),
            size: Some(entry.size),
            sources: Vec::new(),
        };
        if let Ok(v) = serde_json::to_value(reference) {
            self.set_value(ix, v, cx);
        }
    }
}
