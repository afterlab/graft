//! The end of a preparation: the files that arrived go into the inputs, the workflow is checked, and run if the user said so.

use super::job::Kept;
use crate::{
    DocId, EngineEvent, GraphSource, PrepareState, RunRequest, RunTargets, local::LocalEngine,
    util::lock,
};
use graft_graph::{CoalesceKey, GraphDoc, Input, Node, Origin, Scope, Transaction};
use graft_registry::{DeclaredEntry, ModelEntry, ModelQuery};
use graft_types::{ModelRef, NodeId, PortName};
use serde_json::Value;

impl LocalEngine {
    /// Fills the inputs in, checks the workflow and runs it when the user said so.
    pub(super) async fn finish(&self, id: &str) {
        let Some(p) = self.change(id, true, |k| k.shown.state = PrepareState::Finishing) else {
            return;
        };
        if !p.files.is_empty()
            && let Err(e) = self.rescan().await
        {
            tracing::warn!("model scan after preparing a workflow: {e}");
        }
        let (kept, approvals) = {
            let jobs = lock(&self.preparing.jobs);
            let Some(job) = jobs.iter().find(|j| j.kept.shown.id == id) else {
                return;
            };
            (job.kept.clone(), job.approvals.clone())
        };
        let source = match (&p.doc, &kept.source) {
            (Some(doc), None) => {
                self.fill_prepared(doc, &kept);
                Some(GraphSource::Doc { doc: doc.clone() })
            }
            (_, source) => source.clone(),
        };
        // Documents take the files as after any other download.
        self.hub.publish(EngineEvent::ModelsChanged);
        let all_here = kept.all_here();
        let (mut ready, mut problems, mut jobs) = (false, Vec::new(), Vec::new());
        match &source {
            None if p.is_download() => {}
            None => problems.push(format!("Open {} to run it.", p.title)),
            Some(_) if !all_here => {}
            Some(source) => match self.draft(source, &Default::default()).await {
                Ok(draft) => {
                    ready = draft.plan.ready;
                    problems = left(&draft.plan);
                }
                Err(e) => problems.push(e.to_string()),
            },
        }
        if let Some(source) = source
            && ready
            && p.then_run
        {
            let run = RunRequest {
                source,
                inputs: Default::default(),
                set: Vec::new(),
                targets: RunTargets::AllOutputs,
                count: 1,
                priority: 0,
                approvals,
                cache: Default::default(),
                hold: Default::default(),
                values: Default::default(),
                origin: p.origin.clone(),
            };
            match self.run_jobs(run).await {
                Ok(started) => jobs = started,
                Err(e) => problems.push(e.to_string()),
            }
        }
        self.change(id, true, |k| {
            let p = &mut k.shown;
            p.state = if all_here {
                PrepareState::Done
            } else {
                PrepareState::Failed
            };
            (p.ready, p.problems, p.jobs) = (ready, problems, jobs);
        });
    }

    /// The workflow a preparation without a document was for (a template, a shot of the model library), its inputs filled
    /// with the files that arrived: what "Open" opens. None for one of an open document and for models alone.
    pub fn prepared_workflow(&self, id: &str) -> Option<GraphDoc> {
        let kept = {
            let jobs = lock(&self.preparing.jobs);
            jobs.iter().find(|j| j.kept.shown.id == id)?.kept.clone()
        };
        match &kept.source {
            Some(GraphSource::Graph { graph, .. }) => Some(self.filled(graph, &kept)),
            _ => None,
        }
    }

    /// The files that arrived go into their inputs, as one step with the turn that asked for them.
    fn fill_prepared(&self, doc: &DocId, kept: &Kept) {
        let Some(before) = self.with_session(doc, |s| s.snapshot()) else {
            return;
        };
        let graph = self.filled(&before, kept);
        let ops = graft_registry::input_edits(&before, &graph);
        if ops.is_empty() {
            return;
        }
        let tx = Transaction {
            ops,
            label: Some("Use the downloaded models".into()),
            coalesce: kept.shown.turn.as_deref().map(CoalesceKey::turn),
        };
        if let Err(e) = self.edit(doc, tx, None, Origin::System) {
            tracing::warn!("filling in the downloaded models: {e}");
        }
    }

    fn filled(&self, before: &GraphDoc, kept: &Kept) -> GraphDoc {
        let installed = self.models.list(&ModelQuery::default());
        let mut graph = before.clone();
        for c in &kept.choices {
            let mut declared = self.models.declared().into_iter();
            let d = declared.find(|d| d.plugin.as_str() == c.plugin && d.model.id == c.model);
            let Some((d, entry)) = d
                .and_then(|d| Some((self.models.installed(&d)?, d)))
                .map(|(e, d)| (d, e))
            else {
                continue;
            };
            let Some(name) = &c.name else {
                set_empty(
                    &mut graph,
                    (&c.scope, &c.node, &c.port),
                    &reference(&d, &entry, c.kind.clone()),
                );
                continue;
            };
            let Some(node) = node_of(&mut graph, &c.scope, &c.node) else {
                continue;
            };
            // Only where the input still holds what it did when the question was asked.
            if let Some(Input::Const { value }) = node.inputs.get_mut(&c.port) {
                let fill = &mut |place: &mut Value, m: ModelRef| {
                    let open = crate::sources::origins::is_open(&m);
                    let missing = || self.models.resolve(&m).is_none();
                    if m.name == *name
                        && (open || missing())
                        && let Ok(v) = serde_json::to_value(reference(&d, &entry, m.kind.clone()))
                    {
                        *place = v;
                    }
                };
                graft_registry::for_each_ref(value, fill);
            }
        }
        for g in &kept.given {
            set_empty(&mut graph, (&g.scope, &g.node, &g.port), &g.model);
        }
        graft_registry::fill_open_slots(&mut graph, &installed);
        graph
    }
}

fn node_of<'g>(graph: &'g mut GraphDoc, scope: &Scope, node: &NodeId) -> Option<&'g mut Node> {
    match scope {
        Scope::Root => graph.nodes.get_mut(node),
        Scope::Subgraph(id) => graph.subgraphs.get_mut(id)?.nodes.get_mut(node),
    }
}

/// Gives an input nobody set a model, unless it has something by now.
fn set_empty(
    graph: &mut GraphDoc,
    (scope, node, port): (&Scope, &NodeId, &PortName),
    model: &ModelRef,
) {
    let Some(node) = node_of(graph, scope, node) else {
        return;
    };
    let empty = match node.inputs.get(port) {
        None => true,
        Some(Input::Const { value }) => value.is_null(),
        Some(Input::Link { .. }) => false,
    };
    if empty && let Ok(value) = serde_json::to_value(model) {
        node.inputs.insert(port.clone(), Input::Const { value });
    }
}

/// What still keeps a workflow from running.
fn left(plan: &crate::PreparePlan) -> Vec<String> {
    let files = plan.downloads.iter().filter(|d| !d.optional);
    let files = files.map(|d| format!("{} is not here.", d.title));
    let unknown = plan.unknown.iter().map(|u| u.message.clone());
    let packs = plan.plugins.iter().map(|p| p.message.clone());
    let python = plan
        .python
        .iter()
        .map(|_| "Graft's Python parts are not set up.".to_owned());
    (files.chain(unknown).chain(packs).chain(python))
        .chain(plan.problems.iter().cloned())
        .collect()
}

/// The reference an input gets for a model that has arrived.
fn reference(d: &DeclaredEntry, e: &ModelEntry, kind: graft_types::ModelKind) -> ModelRef {
    let role = e.roles().find(|r| r.detected.kind == kind);
    ModelRef {
        sha256: Some(e.sha256.clone().unwrap_or_else(|| d.digest.clone())),
        name: e.name.clone(),
        kind,
        arch: role
            .and_then(|r| r.detected.arch)
            .or_else(|| d.model.arch.clone()),
        size: Some(e.size),
        folder: e.is_folder(),
        sources: Vec::new(),
    }
}
