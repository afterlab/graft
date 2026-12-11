//! Undo and redo: two bounded stacks of labelled, invertible transactions.

use crate::{CoalesceKey, EditOp, Origin, Selection, Transaction};

/// Default bound of each stack.
pub const HISTORY_LIMIT: usize = 500;

#[derive(Clone, Debug)]
pub struct HistoryEntry {
    /// What redo replays, with every generated id filled in.
    pub tx: Transaction,
    /// What undo replays.
    pub inverse: Transaction,
    pub label: String,
    pub origin: Origin,
    pub selection_before: Selection,
}

/// Two bounded stacks (default 500). Any new edit clears redo.
#[derive(Clone, Debug, Default)]
pub struct History {
    pub undo: Vec<HistoryEntry>,
    pub redo: Vec<HistoryEntry>,
    pub open_coalesce: Option<CoalesceKey>,
}

impl History {
    /// Records a fresh edit. An entry whose key equals the open one merges into the top entry
    /// instead (one slider drag = one undo step).
    pub fn record(&mut self, entry: HistoryEntry, key: Option<CoalesceKey>) {
        self.redo.clear();
        if key.is_some()
            && key == self.open_coalesce
            && let Some(top) = self.undo.last_mut()
        {
            top.merge(entry);
            return;
        }
        self.open_coalesce = key;
        self.undo.push(entry);
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
    }

    pub fn push_redo(&mut self, entry: HistoryEntry) {
        self.redo.push(entry);
        if self.redo.len() > HISTORY_LIMIT {
            self.redo.remove(0);
        }
    }

    pub fn push_undo(&mut self, entry: HistoryEntry) {
        self.undo.push(entry);
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
    }

    /// Labels of the undo stack, oldest first, for the history list.
    pub fn labels(&self) -> Vec<(&str, &Origin)> {
        self.undo.iter().map(|e| (e.label.as_str(), &e.origin)).collect()
    }
}

impl HistoryEntry {
    /// Folds a later edit with the same coalesce key into this entry. A repeated `set_input` on the
    /// same port only replaces the value; anything else appends, and the inverse undoes both.
    fn merge(&mut self, next: HistoryEntry) {
        if let ([EditOp::SetInput { scope, to, value }], Some(EditOp::SetInput { scope: s, to: t, value: v })) =
            (next.tx.ops.as_slice(), self.tx.ops.last_mut())
            && scope == s
            && to == t
        {
            *v = value.clone();
            return;
        }
        self.tx.ops.extend(next.tx.ops);
        let mut inverse = next.inverse.ops;
        inverse.append(&mut self.inverse.ops);
        self.inverse.ops = inverse;
    }
}

impl EditOp {
    /// The snake_case op name, for default history labels.
    pub fn name(&self) -> String {
        serde_json::to_value(self).ok().and_then(|v| v.get("op").and_then(|o| o.as_str().map(str::to_owned))).unwrap_or_default()
    }
}
