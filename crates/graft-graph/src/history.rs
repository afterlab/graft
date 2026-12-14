//! Undo and redo: two bounded stacks of labelled, invertible transactions.

use crate::{CoalesceKey, EditOp, Origin, Selection, Transaction};

/// Default bound of each stack.
pub(crate) const HISTORY_LIMIT: usize = 500;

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

    pub(crate) fn push_redo(&mut self, entry: HistoryEntry) {
        self.redo.push(entry);
        if self.redo.len() > HISTORY_LIMIT {
            self.redo.remove(0);
        }
    }

    pub(crate) fn push_undo(&mut self, entry: HistoryEntry) {
        self.undo.push(entry);
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
    }

    /// Labels of the undo stack, oldest first, for the history list.
    pub fn labels(&self) -> Vec<(&str, &Origin)> {
        self.undo
            .iter()
            .map(|e| (e.label.as_str(), &e.origin))
            .collect()
    }
}

impl HistoryEntry {
    /// Folds a later edit with the same coalesce key into this entry. A repeated setter on the same
    /// target (`set_input` on one port, a node's colour, lock, title or layout, one frame) only replaces
    /// the value, because the first inverse already restores the state before both; anything else
    /// appends, and the inverse undoes both.
    fn merge(&mut self, next: HistoryEntry) {
        if let ([op], Some(last)) = (next.tx.ops.as_slice(), self.tx.ops.last_mut())
            && absorb(last, op)
        {
            return;
        }
        self.tx.ops.extend(next.tx.ops);
        let mut inverse = next.inverse.ops;
        inverse.append(&mut self.inverse.ops);
        self.inverse.ops = inverse;
    }
}

/// Replaces `last`'s value with `next`'s when both set the same thing.
fn absorb(last: &mut EditOp, next: &EditOp) -> bool {
    use EditOp as E;
    match (last, next) {
        (
            E::SetInput {
                scope: s,
                to: t,
                value: v,
            },
            E::SetInput { scope, to, value },
        ) if s == scope && t == to => *v = value.clone(),
        (
            E::SetNodeColor {
                scope: s,
                ids: i,
                color: c,
            },
            E::SetNodeColor { scope, ids, color },
        ) if s == scope && i == ids => *c = color.clone(),
        (
            E::SetNodeLocked {
                scope: s,
                ids: i,
                locked: l,
            },
            E::SetNodeLocked { scope, ids, locked },
        ) if s == scope && i == ids => *l = *locked,
        (
            E::SetNodeTitle {
                scope: s,
                id: i,
                title: t,
            },
            E::SetNodeTitle { scope, id, title },
        ) if s == scope && i == id => *t = title.clone(),
        (
            E::SetNodeLayout {
                scope: s,
                id: i,
                layout: l,
            },
            E::SetNodeLayout { scope, id, layout },
        ) if s == scope && i == id => *l = layout.clone(),
        (
            E::UpdateFrame {
                scope: s,
                id: i,
                frame: f,
            },
            E::UpdateFrame { scope, id, frame },
        ) if s == scope && i == id => *f = frame.clone(),
        (
            E::UpdateNote {
                scope: s,
                id: i,
                note: n,
            },
            E::UpdateNote { scope, id, note },
        ) if s == scope && i == id => *n = note.clone(),
        _ => return false,
    }
    true
}

impl EditOp {
    /// The snake_case op name, for default history labels.
    pub fn name(&self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|v| v.get("op").and_then(|o| o.as_str().map(str::to_owned)))
            .unwrap_or_default()
    }
}
