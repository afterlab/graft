//! Undo and redo: two bounded stacks of labelled, invertible transactions.

use crate::{CoalesceKey, EditOp, Origin, Selection, Transaction};

/// Default bound of each stack.
pub(crate) const HISTORY_LIMIT: usize = 500;

#[derive(Clone, Debug)]
pub struct HistoryEntry {
    /// `e_...`: names the edit while the document is open, also when it was undone and made again. Edits that became one
    /// step have one id.
    pub id: String,
    /// What redo replays, with every generated id filled in.
    pub tx: Transaction,
    /// What undo replays.
    pub inverse: Transaction,
    pub label: String,
    pub origin: Origin,
    pub selection_before: Selection,
    /// The key it was recorded with: the entry of an assistant's turn is found by it.
    pub key: Option<CoalesceKey>,
}

/// Where the edits of one turn ([`CoalesceKey::turn`]) are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEdits {
    /// The turn changed nothing that is still in the history.
    None,
    /// They are the newest edit: undo takes them back.
    Newest,
    /// They were undone last: redo brings them back.
    Undone,
    /// The graph was edited after them.
    Older,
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
    /// instead (one slider drag = one undo step). So does one with the key of the turn the top entry is of,
    /// and what Graft itself edits after a turn (models that arrived, input files collected on a save). True when it only
    /// gave the newest step another value.
    pub fn record(&mut self, entry: HistoryEntry) -> bool {
        self.redo.clear();
        let key = entry.key.clone();
        if let Some(top) = self.undo.last_mut() {
            let open = key.is_some() && key == self.open_coalesce;
            let turn = top.key.as_ref().is_some_and(CoalesceKey::is_turn);
            let own = key.is_none() && entry.origin == Origin::System;
            if open || (turn && (key == top.key || own)) {
                return top.merge(entry);
            }
        }
        self.open_coalesce = key;
        self.push_undo(entry);
        false
    }

    /// An id no entry has.
    pub(crate) fn fresh_id(&self) -> String {
        let all = || self.undo.iter().chain(&self.redo);
        crate::doc::fresh_id("e_", crate::doc::random_u32, |id| all().any(|e| e.id == id))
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

    /// Where the edits of a turn are now. A turn the user edited in between has several entries; the newest counts.
    pub fn turn(&self, key: &CoalesceKey) -> TurnEdits {
        let of = |e: &HistoryEntry| e.key.as_ref() == Some(key);
        if self.undo.last().is_some_and(of) {
            TurnEdits::Newest
        } else if self.redo.last().is_some_and(of) {
            TurnEdits::Undone
        } else if self.undo.iter().any(of) {
            TurnEdits::Older
        } else {
            TurnEdits::None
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
    /// appends, and the inverse undoes both. True when it only replaced.
    fn merge(&mut self, next: HistoryEntry) -> bool {
        if let ([op], Some(last)) = (next.tx.ops.as_slice(), self.tx.ops.last_mut())
            && absorb(last, op)
        {
            return true;
        }
        self.tx.ops.extend(next.tx.ops);
        let mut inverse = next.inverse.ops;
        inverse.append(&mut self.inverse.ops);
        self.inverse.ops = inverse;
        false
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
