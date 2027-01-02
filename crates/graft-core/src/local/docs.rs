//! Documents: one `Session` per open document, and the one write path (`edit`).

use super::{LocalEngine, reading::Seen};
use crate::{
    CardView, CardViews, CoreError, DocId, DocInfo, DocSource, EngineEvent, Result, ScopeView,
    util::{io_err, lock, other, short_id, write_atomic},
};
use graft_graph::{
    Applied, CoalesceKey, EditOp, GraphDoc, ModelTypes, Origin, Revision, Scope, SelectOp,
    Selection, Session, SpecSource, Transaction, TurnEdits,
};
use graft_types::{NodeId, docfile};
use std::{
    collections::BTreeMap,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
};

#[cfg(test)]
#[path = "card_view_tests.rs"]
mod card_view_tests;
#[cfg(test)]
#[path = "rename_tests.rs"]
mod rename_tests;

/// What a window drew of one scope, and the workflow as it was then.
pub(crate) type Drawn = (Arc<GraphDoc>, ScopeView);

/// Renames the file of an open workflow by its name, as its tab does: `None` when no tab holds it.
pub type Renamer = Arc<
    dyn Fn(
            DocId,
            String,
        )
            -> Pin<Box<dyn Future<Output = Option<std::result::Result<PathBuf, String>>> + Send>>
        + Send
        + Sync,
>;

#[derive(Default)]
pub(crate) struct DocTable {
    pub docs: BTreeMap<DocId, DocEntry>,
    pub active: Option<DocId>,
    /// The last revision of each workflow that was closed, by its graph id. Who read one of them and asks what changed
    /// since is told that it is too old, also when the workflow is open again.
    closed: BTreeMap<String, Revision>,
}

impl DocTable {
    fn insert(&mut self, id: DocId, mut entry: DocEntry) {
        if let Some(last) = self.closed.get(&entry.session.snapshot().id) {
            entry.session.count_on(*last);
        }
        self.docs.insert(id, entry);
    }

    /// Takes a document out; the last one left becomes the active one in its place.
    pub fn remove(&mut self, doc: &DocId) -> Option<DocEntry> {
        let gone = self.docs.remove(doc)?;
        let last = self.closed.entry(gone.session.snapshot().id.clone());
        let last = last.or_default();
        *last = (*last).max(gone.session.revision());
        if self.active.as_ref() == Some(doc) {
            self.active = self.docs.keys().next_back().cloned();
        }
        Some(gone)
    }
}

pub(crate) struct DocEntry {
    pub session: Session,
    /// The state the recovery folder holds, or that needs no copy there.
    pub recovery: Option<(Revision, Option<PathBuf>)>,
    /// The document it was made a copy of ([`LocalEngine::copied_from`]).
    pub copy_of: Option<DocId>,
}

impl DocEntry {
    pub fn new(session: Session) -> Self {
        Self {
            session,
            recovery: None,
            copy_of: None,
        }
    }

    /// What tells one state of the document from another for the recovery folder.
    pub fn state(&self) -> (Revision, Option<PathBuf>) {
        (self.session.revision(), self.session.path().cloned())
    }

    pub fn title(&self) -> String {
        let doc = self.session.snapshot();
        // A new document's placeholder title ("Untitled") gives way to its file name, as in the app's tab.
        if !doc.meta.title.is_empty() && doc.meta.title != "Untitled" {
            return doc.meta.title.clone();
        }
        self.session
            .path()
            .and_then(graft_types::docfile::stem)
            .unwrap_or_else(|| "Untitled".into())
    }

    pub fn info(&self, id: &DocId, active: bool) -> DocInfo {
        DocInfo {
            doc: id.clone(),
            title: self.title(),
            path: self.session.path().cloned(),
            revision: self.session.revision(),
            dirty: self.session.is_dirty(),
            active,
            recipe: Some((self.session.snapshot().meta.recipe.as_ref()).is_some_and(|r| r.publish)),
        }
    }
}

impl LocalEngine {
    pub(crate) fn specs(&self) -> Arc<dyn SpecSource> {
        self.nodes.clone()
    }

    pub(crate) fn model_types(&self) -> Arc<dyn ModelTypes> {
        self.models.clone()
    }

    /// Examples and templates ask for "any installed file of this kind" (a `*` name): fill those slots.
    pub(crate) fn fill_open_slots(&self, graph: &mut GraphDoc) {
        graft_registry::fill_open_slots(
            graph,
            &self.models.list(&graft_registry::ModelQuery::default()),
        );
    }

    /// Open documents take the models that arrived since they were opened (a download the node or the Models
    /// panel offered): each slot still open that an installed file fits now is filled, as one edit per document. One
    /// that is being prepared gets its files at the end, in the step of the turn that asked.
    pub fn fill_open_docs(&self) {
        let models = self.models.list(&graft_registry::ModelQuery::default());
        let edits: Vec<(DocId, Vec<EditOp>)> = {
            let t = lock(&self.docs);
            let of = |(id, e): (&DocId, &DocEntry)| {
                let graph = e.session.snapshot();
                if self.is_prepared(&graph.id) {
                    return None;
                }
                let ops = graft_registry::open_slot_edits(&graph, &models);
                (!ops.is_empty()).then(|| (id.clone(), ops))
            };
            t.docs.iter().filter_map(of).collect()
        };
        for (doc, ops) in edits {
            let tx = Transaction {
                ops,
                label: Some("Use the installed models".into()),
                coalesce: None,
            };
            if let Err(e) = self.edit(&doc, tx, None, Origin::System) {
                tracing::warn!("open model slots: {e}");
            }
        }
    }

    pub(crate) fn new_session(&self, graph: GraphDoc) -> (Session, graft_graph::LoadReport) {
        Session::open(graph, self.specs(), self.model_types(), |graph| {
            self.fill_open_slots(graph);
        })
    }

    /// Registers a session as an open document; it becomes the active one.
    pub(crate) fn insert_doc(&self, session: Session) -> DocId {
        let id = DocId(short_id('d'));
        self.insert_entry(id.clone(), DocEntry::new(session));
        id
    }

    pub(crate) fn insert_entry(&self, id: DocId, entry: DocEntry) {
        {
            let mut t = lock(&self.docs);
            t.insert(id.clone(), entry);
            t.active = Some(id.clone());
        }
        self.reach_of(&id);
        self.hub.publish(EngineEvent::DocOpened { doc: id });
    }

    pub(crate) fn open(&self, src: DocSource) -> Result<DocId> {
        let (graph, path) = match src {
            DocSource::New { title } => (GraphDoc::new(title), None),
            DocSource::Json { graph } => (graph, None),
            DocSource::Path { path } if crate::bundle::is_zip(&path) => {
                return self.import_bundle(&path, None);
            }
            // A PNG Graft wrote carries its graph: opening it by path restores that graph.
            DocSource::Path { path } if is_png(&path) => return self.open(DocSource::Png { path }),
            DocSource::Path { path } => {
                let path = std::path::absolute(&path).map_err(|e| io_err(path.display(), e))?;
                if let Some(open) = self.find_open(&path) {
                    lock(&self.docs).active = Some(open.clone());
                    return Ok(open);
                }
                let graph = read_graph(&path)?;
                self.arrived_from(&graph, &path);
                (graph, Some(path))
            }
            DocSource::Png { path } => {
                let was = graph_of_png(self.runtime.records(), &path)?;
                self.arrived_from(&was, &path);
                let id = was.id.clone();
                let graph = was.with_new_id();
                self.publish_trust().copied(&id, &graph, None);
                (graph, None)
            }
        };
        let (mut session, _report) = self.new_session(graph);
        if let Some(path) = path {
            session.mark_saved(path);
        }
        Ok(self.insert_doc(session))
    }

    pub(crate) fn find_open(&self, path: &Path) -> Option<DocId> {
        lock(&self.docs)
            .docs
            .iter()
            .find(|(_, e)| e.session.path().is_some_and(|p| p == path))
            .map(|(id, _)| id.clone())
    }

    /// Saves atomically. Input files first become portable: each is stored relative to the target's
    /// folder (copied into its input store when it lives elsewhere), as one "Collect input files" edit.
    pub(crate) fn save(&self, doc: &DocId, path: Option<PathBuf>) -> Result<PathBuf> {
        let (target, graph, revision, old_dir) = {
            let t = lock(&self.docs);
            let entry = t
                .docs
                .get(doc)
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
            let target = path
                .or_else(|| entry.session.path().cloned())
                .ok_or_else(|| other("this document has no file yet; give a path to save it"))?;
            let old_dir = entry
                .session
                .path()
                .and_then(|p| p.parent())
                .map(PathBuf::from);
            (
                target,
                entry.session.snapshot(),
                entry.session.revision(),
                old_dir,
            )
        };
        // A file named `.graft.json` (the old extension) is saved as `.graft`.
        let target = graft_types::docfile::save_path(
            &std::path::absolute(&target).map_err(|e| io_err(target.display(), e))?,
        );
        let doc_dir = target.parent().map(PathBuf::from).unwrap_or_default();
        let reach = self.reach_of(doc);
        let (old, reach) = (old_dir.as_deref(), reach.as_deref());
        let (changes, missing) = self.collect_inputs(&graph, &doc_dir, old, reach)?;
        let assets = self.take_assets_along(&graph, &doc_dir, old, reach)?;
        for site in &missing {
            tracing::warn!(
                "saving {}: input {} ({}) is missing",
                target.display(),
                site.file.path,
                site.label()
            );
        }
        if !changes.is_empty() || !assets.is_empty() {
            let mut ops = graft_graph::rewrite_ops(&graph, &changes);
            ops.extend(assets);
            let tx = Transaction {
                ops,
                label: Some("Collect input files".into()),
                coalesce: None,
            };
            self.edit(doc, tx, Some(revision), Origin::System)?;
        }
        let mut t = lock(&self.docs);
        let entry = t
            .docs
            .get_mut(doc)
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        // The plugins it uses are recorded as installed now (source, version, commit).
        let mut snapshot = (*entry.session.snapshot()).clone();
        self.stamp_requires(&mut snapshot);
        snapshot.drop_unused_assets();
        write_atomic(&target, snapshot.to_json_pretty().as_bytes())
            .map_err(|e| io_err(target.display(), e))?;
        entry.session.mark_saved(target.clone());
        entry.recovery = None;
        drop(t);
        self.publish_trust().saved(&snapshot);
        self.reach_of(doc);
        self.remove_recovery_file(doc);
        Ok(target)
    }

    /// The app's tabs rename the files of the workflows they hold, as their Rename does: an agent's rename goes there
    /// first ([`Renamer`]). Each call wraps the one before, so every window gets its turn.
    pub fn set_renamer(&self, renamer: Renamer) {
        let mut slot = lock(&self.renamer);
        let before = slot.take();
        *slot = Some(match before {
            None => renamer,
            Some(before) => Arc::new(move |doc: DocId, name: String| {
                let (mine, before) = (renamer.clone(), before.clone());
                Box::pin(async move {
                    match mine(doc.clone(), name.clone()).await {
                        Some(done) => Some(done),
                        None => before(doc, name).await,
                    }
                })
            }),
        });
    }

    /// [`crate::EngineApi::rename_document`]: through the window that holds the workflow, else here (the file moves
    /// in its folder; the document stays as it is).
    pub(crate) async fn rename_doc(&self, doc: &DocId, name: &str) -> Result<PathBuf> {
        let name = name.trim();
        let old = self
            .with_session(doc, |s| s.path().cloned())
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?
            .ok_or_else(|| {
                other("this workflow has no file yet: its tab shows its title, which the same edit sets")
            })?;
        if crate::templates::is_shipped(&old) {
            return Err(other(crate::templates::SHIPPED_KEEPS_ITS_FILE));
        }
        if let Some(why) = docfile::name_problem(name) {
            return Err(other(why));
        }
        if docfile::stem(&old).as_deref() == Some(name) {
            return Ok(old);
        }
        let renamer = lock(&self.renamer).clone();
        if let Some(renamer) = renamer
            && let Some(done) = renamer(doc.clone(), name.to_owned()).await
        {
            return done.map_err(other);
        }
        let new = docfile::renamed(&old, name);
        // "poster" to "Poster" is the same file where names ignore case.
        if new.exists() && docfile::canonical(&new) != docfile::canonical(&old) {
            return Err(other(format!("{} is there already.", new.display())));
        }
        std::fs::rename(&old, &new).map_err(|e| io_err(old.display(), e))?;
        let templates = crate::templates::own::folder(&self.config.data_dir);
        if crate::templates::own::is_in(&templates, &docfile::canonical(&new)) {
            crate::templates::own::renamed(&old, &new);
        }
        self.with_session(doc, |s| match s.is_dirty() {
            true => s.file_moved(new.clone()),
            false => s.mark_saved(new.clone()),
        });
        Ok(new)
    }

    /// A window says how it draws the cards of a scope, whenever their sizes or pictures change.
    pub fn set_card_views(
        &self,
        doc: &DocId,
        scope: &Scope,
        from: Arc<GraphDoc>,
        cards: ScopeView,
    ) {
        lock(&self.drawn).insert((doc.clone(), scope.clone()), (from, cards));
    }

    /// [`crate::EngineApi::card_views`]: what the window said, without the sizes of nodes that changed since.
    pub(crate) fn cards_of(&self, doc: &DocId) -> Result<CardViews> {
        let now = self
            .with_session(doc, |s| s.snapshot())
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        let drawn = lock(&self.drawn);
        let mut out = CardViews::default();
        for ((_, scope), (then, cards)) in drawn.iter().filter(|((d, _), _)| d == doc) {
            let shape = |g: &GraphDoc, id: &NodeId| {
                let l = g.scope_layout(scope).and_then(|l| l.nodes.get(id));
                l.map(|l| (l.width, l.height, l.collapsed, l.rows.clone()))
            };
            let same = |id: &NodeId| {
                then.node(scope, id) == now.node(scope, id)
                    && shape(then, id).unwrap_or_default() == shape(&now, id).unwrap_or_default()
            };
            let arranged = |g: &GraphDoc| {
                let l = g.scope_layout(scope).cloned().unwrap_or_default();
                let nodes = l.nodes.into_iter().map(|(id, n)| (id, n.pos));
                (nodes.collect::<Vec<_>>(), l.frames)
            };
            let all_same = now
                .scope_nodes(scope)
                .into_iter()
                .all(|n| n.keys().all(same));
            let still = all_same && arranged(then) == arranged(&now);
            let there = cards
                .nodes
                .iter()
                .filter(|(id, _)| now.node(scope, id).is_some());
            let shown = there.map(|(id, card)| {
                let size = card.size.filter(|_| same(id));
                let picture = card.picture.clone();
                let down = if still { card.down } else { 0.0 };
                (
                    id.clone(),
                    CardView {
                        size,
                        down,
                        picture,
                    },
                )
            });
            let view = ScopeView {
                nodes: shown.collect(),
                frames: cards.frames.clone().into_iter().filter(|_| still).collect(),
            };
            out.0.insert(scope.to_string(), view);
        }
        Ok(out)
    }

    /// Closes a document (the caller checked for unsaved changes) and removes its recovery file.
    pub fn close_document(&self, doc: &DocId) -> Result<()> {
        lock(&self.docs)
            .remove(doc)
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        lock(&self.drawn).retain(|(d, _), _| d != doc);
        self.remove_recovery_file(doc);
        self.hub
            .publish(EngineEvent::DocClosed { doc: doc.clone() });
        Ok(())
    }

    /// The document the user is looking at (the MCP default target).
    pub fn set_active_document(&self, doc: &DocId) -> Result<()> {
        let mut t = lock(&self.docs);
        if !t.docs.contains_key(doc) {
            return Err(CoreError::UnknownDocument { doc: doc.clone() });
        }
        t.active = Some(doc.clone());
        Ok(())
    }

    pub fn active_document(&self) -> Option<DocId> {
        lock(&self.docs).active.clone()
    }

    /// Every open document (a client that opens documents itself asks, to show the ones it did not open).
    pub fn document_ids(&self) -> Vec<DocId> {
        lock(&self.docs).docs.keys().cloned().collect()
    }

    pub(crate) fn list_docs(&self) -> Vec<DocInfo> {
        let t = lock(&self.docs);
        t.docs
            .iter()
            .map(|(id, e)| e.info(id, t.active.as_ref() == Some(id)))
            .collect()
    }

    /// The current revision of an open document (0 for an unknown one).
    pub fn graph_revision(&self, doc: &DocId) -> Revision {
        self.with_session(doc, |s| s.revision()).unwrap_or(0)
    }

    pub(crate) fn graph_of(&self, doc: &DocId) -> Result<(Revision, GraphDoc)> {
        self.with_session(doc, |s| (s.revision(), (*s.snapshot()).clone()))
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })
    }

    /// The only write path: applies the transaction and announces the change to every client.
    pub(crate) fn edit(
        &self,
        doc: &DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied> {
        self.edit_seen(doc, tx, base, origin).map(|(a, _)| a)
    }

    /// [`Self::edit`] with the document before and after it.
    pub(super) fn edit_seen(
        &self,
        doc: &DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<(Applied, Seen)> {
        let asked = tx.label.clone();
        let mut t = lock(&self.docs);
        let entry = t
            .docs
            .get_mut(doc)
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        let (before, was) = (entry.session.revision(), entry.session.snapshot());
        let tx = self.bind_assets(&entry.session, tx);
        let applied = entry
            .session
            .apply(tx, origin.clone(), base)
            .map_err(|edit| CoreError::Edit { edit })?;
        if applied.revision != before {
            let label =
                asked.or_else(|| entry.session.history().undo.last().map(|e| e.label.clone()));
            self.hub.publish(EngineEvent::DocChanged {
                doc: doc.clone(),
                revision: applied.revision,
                origin,
                label,
                changes: applied.changes.clone(),
            });
        }
        let seen = Seen {
            before: was,
            after: entry.session.snapshot(),
            dir: entry
                .session
                .path()
                .and_then(|p| p.parent())
                .map(PathBuf::from),
        };
        Ok((applied, seen))
    }

    /// Where the edits of one assistant's turn are in the document's history.
    pub fn turn_edits(&self, doc: &DocId, turn: &CoalesceKey) -> TurnEdits {
        self.with_session(doc, |s| s.history().turn(turn))
            .unwrap_or(TurnEdits::None)
    }

    /// Takes a turn's edits back while they are the newest ([`TurnEdits::Newest`]); `None` when they are not.
    pub fn undo_turn(&self, doc: &DocId, turn: &CoalesceKey) -> Result<Option<Revision>> {
        self.step_history(doc, false, Some(turn))
    }

    /// Brings back what [`Self::undo_turn`] took; `None` when the graph was edited since.
    pub fn redo_turn(&self, doc: &DocId, turn: &CoalesceKey) -> Result<Option<Revision>> {
        self.step_history(doc, true, Some(turn))
    }

    /// Undo (`redo = false`) or redo; the new revision carries origin `Undo` / `Redo`. With `turn` only when
    /// the step is that turn's.
    pub(crate) fn step_history(
        &self,
        doc: &DocId,
        redo: bool,
        turn: Option<&CoalesceKey>,
    ) -> Result<Option<Revision>> {
        let mut t = lock(&self.docs);
        let entry = t
            .docs
            .get_mut(doc)
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        let history = entry.session.history();
        let next = if redo {
            history.redo.last()
        } else {
            history.undo.last()
        };
        if turn.is_some() && next.and_then(|e| e.key.as_ref()) != turn {
            return Ok(None);
        }
        let label = next.map(|e| e.label.clone());
        let applied = if redo {
            entry.session.redo(Origin::Redo)
        } else {
            entry.session.undo(Origin::Undo)
        };
        let Some(applied) = applied else {
            return Ok(None);
        };
        let (origin, label) = if redo {
            (Origin::Redo, label)
        } else {
            (Origin::Undo, label.map(|l| format!("Undo {l}")))
        };
        self.hub.publish(EngineEvent::DocChanged {
            doc: doc.clone(),
            revision: applied.revision,
            origin,
            label,
            changes: applied.changes,
        });
        Ok(Some(applied.revision))
    }

    pub(crate) fn select(&self, doc: &DocId, op: SelectOp) -> Result<Selection> {
        let selection = self
            .with_session(doc, |s| s.select(op).clone())
            .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
        self.hub
            .publish(EngineEvent::SelectionChanged { doc: doc.clone() });
        Ok(selection)
    }
}

pub(crate) fn read_graph(path: &Path) -> Result<GraphDoc> {
    let text = std::fs::read_to_string(path).map_err(|e| io_err(path.display(), e))?;
    GraphDoc::load(&text).map_err(|e| other(format!("{}: {e}", path.display())))
}

/// The workflow a picture of ours carries.
pub(crate) fn graph_of_png(records: &graft_engine::Records, path: &Path) -> Result<GraphDoc> {
    let text = records
        .graph_of_picture(path)
        .map_err(|e| io_err(path.display(), e))?;
    let text = text.ok_or_else(|| other(format!("{} carries no Graft graph", path.display())))?;
    GraphDoc::load(&text).map_err(|e| other(format!("{}: {e}", path.display())))
}

/// The file starts with the PNG signature.
pub(crate) fn is_png(path: &Path) -> bool {
    let mut head = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head))
        .is_ok()
        && head == *b"\x89PNG\r\n\x1a\n"
}
