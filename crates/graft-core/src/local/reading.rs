//! Parts of an open document, what changed in it, and edits that are only tried or taken back.

use super::{LocalEngine, run::Source};
use crate::{
    CoreError, DocId, EngineEvent, Result, RunTargets,
    util::{lock, other},
};
use graft_graph::{
    Applied, Changes, ChangesSince, CoalesceKey, Diagnostic, EditChanges, EditSummary, GraphDoc,
    GraphPart, GraphQuery, Origin, Revision, Scope, Severity, SubgraphAbout, Transaction, Undone,
    named::ScopeWires,
};
use graft_types::{InPortRef, NodeId, SubgraphId};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
};

/// An edit's document before and after it, and the folder its files are in.
pub(super) struct Seen {
    pub before: Arc<GraphDoc>,
    pub after: Arc<GraphDoc>,
    pub dir: Option<PathBuf>,
}

/// The problems a person or an agent would mend, by id.
fn by_id(all: &[Diagnostic]) -> BTreeMap<&str, &Diagnostic> {
    let told = all.iter().filter(|d| d.severity >= Severity::Warning);
    told.filter_map(|d| Some((d.id.as_deref()?, d))).collect()
}

impl LocalEngine {
    fn unknown(doc: &DocId) -> CoreError {
        CoreError::UnknownDocument { doc: doc.clone() }
    }

    fn dir_of(session: &graft_graph::Session) -> Option<PathBuf> {
        session.path().and_then(|p| p.parent()).map(PathBuf::from)
    }

    /// Every problem `validate` tells of a document that is not, or no longer, the open one.
    async fn all_problems(
        &self,
        graph: &GraphDoc,
        dir: Option<PathBuf>,
    ) -> Result<Vec<Diagnostic>> {
        let document = graft_graph::document_problems(graph, &*self.specs(), &*self.model_types());
        let source = Source {
            graph: graph.clone(),
            reads: self.reach(&graph.id, dir.as_deref()),
            dir,
            migrated: Vec::new(),
        };
        Ok(self.problems(source, document).await?.0)
    }

    /// An edit in numbers, and the problems it made that only the files or a run show.
    pub(super) async fn tell(&self, mut applied: Applied, seen: Seen) -> Applied {
        let (was, is) = tokio::join!(
            self.all_problems(&seen.before, seen.dir.clone()),
            self.all_problems(&seen.after, seen.dir.clone()),
        );
        let (Ok(was), Ok(is)) = (was, is) else {
            return applied;
        };
        let (was, is) = (by_id(&was), by_id(&is));
        let new: Vec<&Diagnostic> = (is.iter())
            .filter(|(id, _)| !was.contains_key(*id))
            .map(|(_, d)| *d)
            .collect();
        let links = applied
            .changes
            .links_added
            .iter()
            .chain(&applied.changes.links_removed);
        let links: BTreeSet<_> = links.map(|(scope, to, _)| (scope, to)).collect();
        applied.summary = Some(EditSummary {
            nodes_modified: Changes::between(&seen.before, &seen.after).nodes(),
            links_changed: links.len(),
            problems_resolved: was.keys().filter(|id| !is.contains_key(*id)).count(),
            problems_introduced: new.len(),
            problems_remaining: is.len(),
        });
        for d in new {
            if !applied.diagnostics.iter().any(|had| had.id == d.id) {
                applied.diagnostics.push(d.clone());
            }
        }
        applied
    }

    pub(super) async fn read_part(&self, doc: DocId, query: GraphQuery) -> Result<GraphPart> {
        let (revision, graph, dir) = self
            .with_session(&doc, |s| (s.revision(), s.snapshot(), Self::dir_of(s)))
            .ok_or_else(|| Self::unknown(&doc))?;
        let active = match query.active {
            true => Some(self.active_nodes(&graph, dir).await?),
            false => None,
        };
        let (specs, models) = (self.specs(), self.model_types());
        graft_graph::read_part(&graph, revision, &*specs, &*models, &query, active.as_ref())
            .map_err(other)
    }

    /// The nodes a run of all outputs takes now, in every scope.
    async fn active_nodes(
        &self,
        graph: &GraphDoc,
        dir: Option<PathBuf>,
    ) -> Result<BTreeSet<(Scope, NodeId)>> {
        let source = Source {
            graph: graph.clone(),
            reads: self.reach(&graph.id, dir.as_deref()),
            dir,
            migrated: Vec::new(),
        };
        let run = self.preflight(source, &RunTargets::AllOutputs).await?;
        let mut out = BTreeSet::new();
        for scope in graph.scopes() {
            let Some(nodes) = graph.scope_nodes(&scope) else {
                continue;
            };
            let taken = nodes.keys().filter(|id| run.takes(&scope, id));
            let mut here: BTreeSet<NodeId> = taken.cloned().collect();
            // Set and Get are links to the compiler: one is used when a node that runs reads through it.
            let wires = ScopeWires::of(nodes);
            loop {
                let reads = |to: &InPortRef| match to.node.is_subgraph_outputs() {
                    true => !here.is_empty(),
                    false => {
                        here.contains(&to.node)
                            && run.left(&scope, &to.node, Some(&to.port)).is_none()
                    }
                };
                let gets = wires
                    .gets
                    .keys()
                    .filter(|id| (graph.consumers(&scope, id).iter()).any(|(to, _)| reads(to)));
                let sets = wires
                    .sets
                    .iter()
                    .filter(|(name, _)| wires.gets_of(name).any(|get| here.contains(get)));
                let sets = sets.flat_map(|(_, sets)| sets);
                let more: Vec<NodeId> = (gets.chain(sets))
                    .filter(|id| !here.contains(*id))
                    .cloned()
                    .collect();
                if more.is_empty() {
                    break;
                }
                here.extend(more);
            }
            out.extend(here.into_iter().map(|id| (scope.clone(), id)));
        }
        Ok(out)
    }

    pub(super) fn about_subgraph(&self, doc: &DocId, id: &str) -> Result<SubgraphAbout> {
        let (revision, graph) = self
            .with_session(doc, |s| (s.revision(), s.snapshot()))
            .ok_or_else(|| Self::unknown(doc))?;
        let id = SubgraphId::new(id.strip_prefix("@sub/").unwrap_or(id));
        let (specs, models) = (self.specs(), self.model_types());
        graft_graph::describe_subgraph(&graph, revision, &*specs, &*models, &id).ok_or_else(|| {
            CoreError::UnknownNodeType {
                ty: format!("@sub/{id}"),
            }
        })
    }

    pub(super) async fn since(&self, doc: DocId, since: Revision) -> Result<ChangesSince> {
        let (mut out, states, dir) = self
            .with_session(&doc, |s| {
                let out = ChangesSince {
                    since,
                    revision: s.revision(),
                    selection: s.selection().clone(),
                    ..ChangesSince::default()
                };
                let then = match since == s.revision() {
                    true => Some((*s.snapshot()).clone()),
                    false => s.at(since),
                };
                (out, then.map(|then| (then, s.snapshot())), Self::dir_of(s))
            })
            .ok_or_else(|| Self::unknown(&doc))?;
        let Some((then, now)) = states else {
            out.too_old = true;
            return Ok(out);
        };
        out.changes = Changes::between(&then, &now);
        if out.changes.is_empty() {
            return Ok(out);
        }
        let (was, is) = tokio::join!(
            self.all_problems(&then, dir.clone()),
            self.all_problems(&now, dir.clone()),
        );
        let (was, is) = (was?, is?);
        let (was, is) = (by_id(&was), by_id(&is));
        let gone = was.keys().filter(|id| !is.contains_key(*id));
        out.problems_gone = gone.map(|id| (*id).to_owned()).collect();
        let new = is.iter().filter(|(id, _)| !was.contains_key(*id));
        out.problems_new = new.map(|(_, d)| (*d).clone()).collect();
        Ok(out)
    }

    pub(super) async fn preview(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
    ) -> Result<Applied> {
        let (applied, seen) = {
            let t = lock(&self.docs);
            let entry = t.docs.get(&doc).ok_or_else(|| Self::unknown(&doc))?;
            let session = &entry.session;
            let tx = self.bind_assets(session, tx);
            let (applied, after) = session
                .preview(&tx, base)
                .map_err(|edit| CoreError::Edit { edit })?;
            let seen = Seen {
                before: session.snapshot(),
                after: Arc::new(after),
                dir: Self::dir_of(session),
            };
            (applied, seen)
        };
        Ok(self.tell(applied, seen).await)
    }

    pub(super) fn changes_of(&self, doc: &DocId, edit: &str) -> Result<EditChanges> {
        self.with_session(doc, |s| s.edit_changes(edit))
            .ok_or_else(|| Self::unknown(doc))?
            .map_err(other)
    }

    pub(super) async fn take_back(
        &self,
        doc: DocId,
        edit: &str,
        base: Option<Revision>,
        origin: Origin,
        turn: Option<CoalesceKey>,
        preview: bool,
    ) -> Result<Undone> {
        let (mut undone, seen) = {
            let mut t = lock(&self.docs);
            let entry = t.docs.get_mut(&doc).ok_or_else(|| Self::unknown(&doc))?;
            let session = &mut entry.session;
            session
                .is_at(base)
                .map_err(|edit| CoreError::Edit { edit })?;
            let (before, revision) = (session.snapshot(), session.revision());
            let (undone, after) = session
                .take_back(edit, origin.clone(), turn, preview)
                .map_err(other)?;
            if undone.applied.revision != revision {
                self.hub.publish(EngineEvent::DocChanged {
                    doc: doc.clone(),
                    revision: undone.applied.revision,
                    origin,
                    label: session.history().undo.last().map(|e| e.label.clone()),
                    changes: undone.applied.changes.clone(),
                });
            }
            let seen = Seen {
                before,
                after: Arc::new(after),
                dir: Self::dir_of(session),
            };
            (undone, seen)
        };
        undone.applied = self.tell(undone.applied, seen).await;
        Ok(undone)
    }
}

#[cfg(test)]
#[path = "socket_op_tests.rs"]
mod socket_op_tests;
#[cfg(test)]
#[path = "take_back_tests.rs"]
mod take_back_tests;
#[cfg(test)]
#[path = "reading_tests.rs"]
mod tests;
