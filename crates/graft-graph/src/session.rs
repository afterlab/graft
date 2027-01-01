//! One open document: snapshot, revision, history, selection.

use crate::apply::{Work, apply_op};
use crate::typer::Typer;
use crate::*;
use graft_types::*;
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};

/// Where an edit came from. Agent edits share the undo stack and are labelled in the UI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Origin {
    Ui,
    Mcp { client: String },
    Cli,
    Undo,
    Redo,
    System,
}

/// Bound socket types of one node instance, for drawing and snapping.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResolvedPorts {
    pub inputs: Vec<(PortName, Option<Type>)>,
    pub outputs: Vec<(PortName, Option<Type>)>,
    pub bindings: Bindings,
}

/// The ranked answer used by wire snapping and by `Connect`; defined next to `assignable`.
pub use graft_types::Connectable;

pub struct LoadReport {
    /// Nodes rewritten by a declarative migration or because a name of theirs changed.
    pub migrated: Vec<Migrated>,
    /// Initial validation plus one `migration.applied` info per migrated node.
    pub diagnostics: Diagnostics,
}

pub struct Session {
    doc: Arc<GraphDoc>,
    revision: Revision,
    history: History,
    selection: Selection,
    specs: Arc<dyn SpecSource>,
    models: Arc<dyn ModelTypes>,
    path: Option<PathBuf>,
    dirty: bool,
    /// The document as its file has it (or as it was opened): undo back to it leaves nothing to save.
    clean: Option<Arc<GraphDoc>>,
}

/// The result of running a transaction on a copy of the document.
struct Outcome {
    doc: GraphDoc,
    /// The transaction with every generated id filled in; what redo replays.
    resolved: Transaction,
    inverse: Transaction,
    id_map: std::collections::BTreeMap<String, String>,
}

/// Layout scopes with nothing in them are not kept, so undo returns to the exact starting document.
fn normalize(doc: &mut GraphDoc) {
    doc.layout.0.retain(|_, l| *l != ScopeLayout::default());
}

impl Session {
    /// Brings the document up to date ([`migrate_document`]) and validates it.
    pub fn new(
        doc: GraphDoc,
        specs: Arc<dyn SpecSource>,
        models: Arc<dyn ModelTypes>,
    ) -> (Session, LoadReport) {
        Self::open(doc, specs, models, |_| {})
    }

    /// [`Self::new`], where `fill` completes the document once its nodes have their current names and values
    /// (open model slots). What it fills in is no unsaved change.
    pub fn open(
        mut doc: GraphDoc,
        specs: Arc<dyn SpecSource>,
        models: Arc<dyn ModelTypes>,
        fill: impl FnOnce(&mut GraphDoc),
    ) -> (Session, LoadReport) {
        let migrated = migrate_document(&mut doc, &*specs);
        fill(&mut doc);
        let relaid = migrate_layout(&mut doc);
        let dirty = !migrated.is_empty() || relaid;
        let doc = Arc::new(doc);
        let session = Session {
            clean: (!dirty).then(|| doc.clone()),
            doc,
            revision: 0,
            history: History::default(),
            selection: Selection::default(),
            specs,
            models,
            path: None,
            dirty,
        };
        let mut diagnostics = session.validate();
        let notes = migrated.iter().map(Migrated::diagnostic);
        diagnostics.0.extend(notes);
        (
            session,
            LoadReport {
                migrated,
                diagnostics,
            },
        )
    }

    pub(crate) fn sources(&self) -> (&dyn SpecSource, &dyn ModelTypes) {
        (&*self.specs, &*self.models)
    }

    pub fn snapshot(&self) -> Arc<GraphDoc> {
        self.doc.clone()
    }
    pub fn revision(&self) -> Revision {
        self.revision
    }
    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
    pub fn history(&self) -> &History {
        &self.history
    }
    pub fn selection(&self) -> &Selection {
        &self.selection
    }
    pub fn mark_saved(&mut self, path: PathBuf) {
        // Relative inputs resolve against the document's folder: a relative path (`graft x.graft`) would
        // otherwise resolve against whatever folder the worker runs in.
        self.path = Some(std::path::absolute(&path).unwrap_or(path));
        self.dirty = false;
        self.clean = Some(self.doc.clone());
    }

    /// The document's file was renamed or moved: its new path. Unsaved changes stay unsaved.
    pub fn file_moved(&mut self, path: PathBuf) {
        self.path = Some(std::path::absolute(&path).unwrap_or(path));
    }

    /// The document holds work that is in no file although nothing was edited here (a copy of an open document).
    pub fn mark_unsaved(&mut self) {
        self.dirty = true;
        self.clean = None;
    }

    fn run(&self, tx: &Transaction, trusted: bool) -> Result<Outcome, EditError> {
        let mut work = Work::new((*self.doc).clone(), &*self.specs, &*self.models, trusted);
        let mut resolved = tx.clone();
        let mut inverses = Vec::with_capacity(tx.ops.len());
        for (i, op) in resolved.ops.iter_mut().enumerate() {
            work.index = i;
            inverses.push(apply_op(&mut work, op)?);
        }
        let label = tx.label.clone().unwrap_or_else(|| describe(tx));
        let inverse = Transaction {
            ops: inverses.into_iter().rev().flatten().collect(),
            label: Some(format!("Undo {label}")),
            coalesce: None,
        };
        normalize(&mut work.doc);
        Ok(Outcome {
            doc: work.doc,
            resolved,
            inverse,
            id_map: work.id_map,
        })
    }

    /// Makes `doc` the current snapshot and reports what changed and what became a problem.
    fn install(
        &mut self,
        doc: GraphDoc,
        id_map: std::collections::BTreeMap<String, String>,
        inverse: Transaction,
    ) -> Applied {
        let before = std::mem::replace(&mut self.doc, Arc::new(doc));
        self.revision += 1;
        if let Some(words) = self.words_changed(&before) {
            return Applied {
                revision: self.revision,
                inverse,
                id_map,
                changes: words.changes(before.assets != self.doc.assets),
                diagnostics: words.news(),
                fitting: Vec::new(),
                edit: None,
                summary: None,
            };
        }
        let changes = changes::diff(&before, &self.doc, &*self.specs, &*self.models);
        let structural = !(changes.nodes_added.is_empty()
            && changes.nodes_removed.is_empty()
            && changes.inputs_changed.is_empty()
            && changes.subgraphs_changed.is_empty()
            && !changes.interface_changed);
        let diagnostics = if structural {
            let old = validate::validate(&before, &*self.specs, &*self.models).0;
            self.validate()
                .0
                .into_iter()
                .filter(|d| d.severity >= Severity::Warning && !old.contains(d))
                .collect()
        } else {
            Vec::new()
        };
        self.selection.prune(&self.doc);
        Applied {
            revision: self.revision,
            inverse,
            id_map,
            changes,
            diagnostics,
            fitting: Vec::new(),
            edit: None,
            summary: None,
        }
    }

    /// All-or-nothing. `base`: optimistic concurrency (MCP passes the revision it read).
    pub fn apply(
        &mut self,
        tx: Transaction,
        origin: Origin,
        base: Option<Revision>,
    ) -> Result<Applied, EditError> {
        if let Some(expected) = base.filter(|b| *b != self.revision) {
            return Err(EditError::StaleRevision {
                expected,
                actual: self.revision,
            });
        }
        let out = self.run(&tx, false)?;
        if out.doc == *self.doc {
            return Ok(Applied {
                revision: self.revision,
                inverse: Transaction::default(),
                id_map: out.id_map,
                changes: ChangeSet::default(),
                diagnostics: Vec::new(),
                fitting: Vec::new(),
                edit: None,
                summary: None,
            });
        }
        let selection_before = self.selection.clone();
        let before = self.doc.clone();
        let mut recorded = out.resolved;
        recorded
            .ops
            .retain(|op| !matches!(op, EditOp::SetViewport { .. } | EditOp::SetRunCount { .. }));
        let label = tx.label.clone().unwrap_or_else(|| describe(&recorded));
        let mut applied = self.install(out.doc, out.id_map, out.inverse.clone());
        if !applied.changes.links_added.is_empty() {
            applied.fitting = fitting::fittings(
                &before,
                &self.doc,
                &*self.specs,
                &*self.models,
                &applied.changes.links_added,
            );
        }
        // The viewport follows the user around and is never an edit: a pan, a zoom or opening a subgraph
        // changes the document's saved view without making it modified or adding an undo step.
        if !recorded.ops.is_empty() && !out.inverse.ops.is_empty() {
            self.dirty = true;
            recorded.label = Some(label.clone());
            self.history.record(HistoryEntry {
                tx: recorded,
                inverse: out.inverse,
                label,
                origin,
                selection_before,
                key: tx.coalesce,
            });
        }
        Ok(applied)
    }

    /// `tx` with the edits that give the Sampler settings that fit the models its links bring (`Applied::fitting`): what
    /// the app sends for a gesture that wires something, so that link and settings are one undo step. A transaction that
    /// makes no link, or that is refused, comes back as it is.
    pub fn with_fitting(&self, mut tx: Transaction) -> Transaction {
        if !tx
            .ops
            .iter()
            .any(|op| matches!(op, EditOp::Connect { .. } | EditOp::InsertOnLink { .. }))
        {
            return tx;
        }
        let Ok(out) = self.run(&tx, false) else {
            return tx;
        };
        let links = changes::diff(&self.doc, &out.doc, &*self.specs, &*self.models).links_added;
        let fits = fitting::fittings(&self.doc, &out.doc, &*self.specs, &*self.models, &links);
        tx.ops.extend(fits.into_iter().flat_map(|f| f.ops));
        tx
    }

    /// `tx` with the edits that bind the names of assets it writes, so that both are one undo step: every "@word" and every
    /// Asset node that is new and that `library` knows (`crate::assets`). `find` gives the binding a name has in the
    /// library. A transaction that is refused comes back as it is.
    pub fn with_assets(
        &self,
        mut tx: Transaction,
        library: &asset_names::KnownNames,
        find: &dyn Fn(&str) -> Option<AssetBinding>,
    ) -> Transaction {
        let writes = |op: &EditOp| match op {
            EditOp::BindAsset { .. } | EditOp::UnbindAsset { .. } => false,
            EditOp::SetInput { to, .. } if to.port.as_str() == assets::NODE_NAME => true,
            op => serde_json::to_string(op).is_ok_and(|t| t.contains('@')),
        };
        if library.is_empty() || !tx.ops.iter().any(writes) {
            return tx;
        }
        // Typing on in a text whose names are all bound.
        if let [EditOp::SetInput { to, value, .. }] = tx.ops.as_slice()
            && to.port.as_str() != assets::NODE_NAME
            && let Some(text) = value.as_str()
            && assets::all_bound(text, library, &self.doc.assets)
        {
            return tx;
        }
        let Ok(out) = self.run(&tx, false) else {
            return tx;
        };
        let ops = assets::binding_ops(&self.doc, &out.doc, library, find);
        tx.ops.extend(ops);
        tx
    }

    /// The settings that fit the model wired into a Sampler, with the edits that give it all of them (the node menu's
    /// "Use the model's settings").
    pub fn model_settings(&self, scope: &Scope, node: &NodeId) -> Option<crate::Fitting> {
        fitting::model_settings(&self.doc, &*self.specs, &*self.models, scope, node)
    }

    /// Undoes the newest entry as a new revision and restores the selection from before it.
    /// `origin` is who asked; the revision itself is always `Origin::Undo`.
    pub fn undo(&mut self, origin: Origin) -> Option<Applied> {
        let _ = origin;
        self.history.open_coalesce = None;
        let entry = self.history.undo.pop()?;
        match self.run(&entry.inverse, true) {
            Ok(out) => {
                let applied = self.install(out.doc, out.id_map, entry.tx.clone());
                self.selection = entry.selection_before.clone();
                self.selection.prune(&self.doc);
                self.dirty = self.clean.as_ref() != Some(&self.doc);
                self.history.push_redo(entry);
                Some(applied)
            }
            Err(_) => {
                self.history.undo.push(entry);
                None
            }
        }
    }

    pub fn redo(&mut self, origin: Origin) -> Option<Applied> {
        let _ = origin;
        self.history.open_coalesce = None;
        let entry = self.history.redo.pop()?;
        match self.run(&entry.tx, true) {
            Ok(out) => {
                let applied = self.install(out.doc, out.id_map, entry.inverse.clone());
                self.dirty = self.clean.as_ref() != Some(&self.doc);
                self.history.push_undo(entry);
                Some(applied)
            }
            Err(_) => {
                self.history.redo.push(entry);
                None
            }
        }
    }

    /// The UI calls this at pointer-up / focus-out.
    pub fn end_coalescing(&mut self) {
        self.history.open_coalesce = None;
    }

    /// Changes the selection. Never recorded in history; agents use it to point at what they changed.
    pub fn select(&mut self, op: SelectOp) -> &Selection {
        self.selection.apply(op, &self.doc);
        &self.selection
    }

    pub fn validate(&self) -> Diagnostics {
        validate::validate(&self.doc, &*self.specs, &*self.models)
    }

    /// [`Self::validate`] to be made elsewhere, so that nobody waits for the document meanwhile.
    pub fn validation(&self) -> impl FnOnce() -> Diagnostics + Send + use<> {
        let (doc, specs, models) = (self.doc.clone(), self.specs.clone(), self.models.clone());
        move || validate::validate(&doc, &*specs, &*models)
    }

    /// What changed since `before`, when that is only the words of one text and the assets its names mean.
    pub fn words_changed(&self, before: &GraphDoc) -> Option<WordsChanged> {
        words::changed(before, &self.doc, &*self.specs, &*self.models)
    }

    /// Socket types of one node instance after binding its variables from its links.
    pub fn port_types(&self, scope: &Scope, node: &NodeId) -> ResolvedPorts {
        Typer::new(&self.doc, &*self.specs, &*self.models)
            .typing(scope, node)
            .map(|t| ResolvedPorts {
                inputs: t.inputs.clone(),
                outputs: t.outputs.clone(),
                bindings: t.bindings.clone(),
            })
            .unwrap_or_default()
    }

    /// The answer `Connect` will give, for wire snapping and drop targets.
    pub fn can_connect(&self, scope: &Scope, from: &OutPortRef, to: &InPortRef) -> Connectable {
        match Typer::new(&self.doc, &*self.specs, &*self.models).can_connect(scope, from, to) {
            Ok(c) => c,
            Err(EditError::Cycle { .. }) => Connectable::No(Mismatch::Cycle),
            Err(e) => Connectable::No(Mismatch::Port {
                reason: e.to_string(),
            }),
        }
    }

    /// Copies nodes of a scope into a clipboard payload.
    pub fn copy(&self, scope: &Scope, ids: &[NodeId]) -> Fragment {
        self.doc.copy_fragment(scope, ids)
    }
}

/// A history label for a transaction that carries none.
fn describe(tx: &Transaction) -> String {
    match tx.ops.as_slice() {
        [] => "Edit".to_owned(),
        [one] => one.name().replace('_', " "),
        [first, rest @ ..] => format!("{} and {} more", first.name().replace('_', " "), rest.len()),
    }
}
