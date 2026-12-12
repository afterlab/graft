//! Starting a run from the form and mapping what comes back (diagnostics, denial) onto the fields.

use leaxer_core::{CoreError, EngineApi, GraphSource, RunRequest, RunTargets};
use leaxer_graph::{Origin, Severity};
use leaxer_types::PortName;
use serde_json::Value;
use std::collections::BTreeMap;

use super::fields::{Editor, Field};
use super::panel::{AppModePanel, RunState};
use crate::rt;
use gpui_kit::*;

impl AppModePanel {
    /// Why Run is unavailable, if it is.
    pub(super) fn blocked(&self, cx: &App) -> Option<String> {
        let bridge = self.bridge.read(cx);
        if bridge.engine().is_none() {
            return Some("No engine is attached.".into());
        }
        if self.doc.is_none() {
            return Some("The graph is not an open document of the engine.".into());
        }
        if matches!(self.run, RunState::Starting | RunState::Running { .. }) {
            return Some("A run is in progress.".into());
        }
        self.fields.iter().find_map(|f| self.missing(f))
    }

    /// A required value that is not there, as the sentence Run shows.
    fn missing(&self, f: &Field) -> Option<String> {
        if let Some(e) = &f.error {
            return Some(format!("{}: {e}", f.label));
        }
        let empty = match &f.editor {
            Editor::Model { .. } | Editor::File(_) => f.value.is_null() && f.input.port.default.is_none(),
            _ => false,
        };
        empty.then(|| format!("{} needs a value.", f.label))
    }

    pub(super) fn start_run(&mut self, cx: &mut Context<Self>) {
        if let Some(why) = self.blocked(cx) {
            self.problems = vec![why];
            cx.notify();
            return;
        }
        let (Some(engine), Some(doc)) = (self.bridge.read(cx).engine().cloned(), self.doc.clone()) else { return };
        let mut inputs: BTreeMap<PortName, Value> = BTreeMap::new();
        for f in &mut self.fields {
            f.error = None;
            if !f.value.is_null() {
                inputs.insert(f.input.port.name.clone(), f.value.clone());
            }
        }
        self.problems.clear();
        self.run = RunState::Starting;
        cx.notify();
        let req = RunRequest {
            source: GraphSource::Doc { doc },
            inputs,
            set: Vec::new(),
            targets: RunTargets::Interface,
            count: 1,
            priority: 0,
            approve_effects: false,
            approvals: Vec::new(),
            cache: Default::default(),
            origin: Origin::Ui,
        };
        rt::call(cx, async move { engine.run(req).await }, |this, result, cx| {
            match result {
                Ok(jobs) => this.run = RunState::Running { jobs, step: 0, total: 0, activity: "queued".into() },
                Err(error) => this.run_refused(error),
            }
            cx.notify();
        });
    }

    fn run_refused(&mut self, error: CoreError) {
        self.run = RunState::Idle;
        match error {
            CoreError::Invalid { diagnostics } => {
                for d in diagnostics.0.iter().filter(|d| d.severity != Severity::Info) {
                    let text = match &d.hint {
                        Some(h) => format!("{} ({h})", d.message),
                        None => d.message.clone(),
                    };
                    let owner = self.fields.iter_mut().find(|f| f.input.bind.iter().any(|b| Some(&b.node) == d.node.as_ref() && Some(&b.port) == d.port.as_ref()));
                    match owner {
                        Some(f) => f.error = Some(text),
                        None => self.problems.push(text),
                    }
                }
                if self.problems.is_empty() && !self.fields.iter().any(|f| f.error.is_some()) {
                    self.problems.push("The graph is not valid.".into());
                }
            }
            CoreError::Denied { reason } => self.run = RunState::Done { ok: false, text: format!("Not run: {reason}") },
            other => self.problems.push(other.to_string()),
        }
    }

    pub(super) fn cancel_run(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), RunState::Running { jobs, .. }) = (self.bridge.read(cx).engine().cloned(), &self.run) else { return };
        for job in jobs.clone() {
            let engine = engine.clone();
            rt::call(cx, async move { engine.cancel(job).await }, |this, result, cx| {
                if let Err(e) = result {
                    this.problems.push(format!("Could not cancel: {e}"));
                    cx.notify();
                }
            });
        }
    }
}
