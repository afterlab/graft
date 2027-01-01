//! Earlier states of an open document: what it was at a revision, and before and after one edit. Nothing is kept for it but
//! the way back, step by step; a state is made again when somebody asks.

use crate::apply::{Work, apply_op};
use crate::history::HISTORY_LIMIT;
use crate::*;
use std::collections::VecDeque;

/// How to come from each revision to the one before it, the undone and redone steps too, which the history does not list.
#[derive(Debug, Default)]
pub(crate) struct Past {
    steps: VecDeque<Step>,
    /// The first revision that can still be made.
    oldest: Revision,
}

#[derive(Debug)]
struct Step {
    /// The revision it led to; one gesture leads to many.
    to: Revision,
    back: Transaction,
}

impl Past {
    /// `replaced`: the step gave the newest one another value (a slider on its way), so the way back is still the same.
    pub fn step(&mut self, to: Revision, back: Transaction, replaced: bool) {
        if let Some(last) = self.steps.back_mut().filter(|_| replaced) {
            last.to = to;
            return;
        }
        // A pan or a zoom: nothing anybody asks about.
        if back.ops.is_empty() {
            return;
        }
        self.steps.push_back(Step { to, back });
        if self.steps.len() > HISTORY_LIMIT
            && let Some(gone) = self.steps.pop_front()
        {
            self.oldest = gone.to;
        }
    }
}

/// One edit with the document before and after it.
pub(crate) struct EditStates {
    pub entry: HistoryEntry,
    pub before: GraphDoc,
    pub after: GraphDoc,
}

impl Session {
    /// The document was open before and had revisions up to `last`: this session counts on from there, so that none of
    /// them names another state.
    pub fn count_on(&mut self, last: Revision) {
        self.past.oldest = last + 1;
        self.start_at(last + 1);
    }

    /// The document at an earlier revision. In the middle of a gesture that is where it began. None: too long ago, or a
    /// revision this session never had.
    pub fn at(&self, revision: Revision) -> Option<GraphDoc> {
        if revision > self.revision() || revision < self.past.oldest {
            return None;
        }
        let steps = self.past.steps.iter().rev();
        let steps = steps.take_while(|s| s.to > revision).map(|s| &s.back);
        self.back(steps)
    }

    fn back<'a>(&self, steps: impl Iterator<Item = &'a Transaction>) -> Option<GraphDoc> {
        let mut doc = (*self.snapshot()).clone();
        for step in steps {
            doc = self.replay(doc, step)?;
        }
        Some(doc)
    }

    fn replay(&self, doc: GraphDoc, step: &Transaction) -> Option<GraphDoc> {
        let (specs, models) = self.sources();
        let mut work = Work::new(doc, specs, models, true);
        for op in &step.ops {
            apply_op(&mut work, &mut op.clone()).ok()?;
        }
        session::normalize(&mut work.doc);
        Some(work.doc)
    }

    /// What one edit of the history changed, by its id.
    pub fn edit_changes(&self, edit: &str) -> Result<EditChanges, String> {
        let found = self.edit_states(edit)?;
        Ok(EditChanges {
            edit: edit.to_owned(),
            label: found.entry.label,
            origin: found.entry.origin,
            revision: self.revision(),
            changes: Changes::between(&found.before, &found.after),
        })
    }

    pub(crate) fn edit_states(&self, edit: &str) -> Result<EditStates, String> {
        let history = self.history();
        if history.redo.iter().any(|e| e.id == edit) {
            return Err(format!("{edit} was undone"));
        }
        let Some(at) = history.undo.iter().position(|e| e.id == edit) else {
            return Err(format!(
                "no edit {edit} in the history of this document: it holds the last {HISTORY_LIMIT} steps since the document was opened"
            ));
        };
        let gone = || format!("what {edit} changed cannot be made out any more");
        let later = history.undo[at + 1..].iter().rev().map(|e| &e.inverse);
        let after = self.back(later).ok_or_else(gone)?;
        let entry = history.undo[at].clone();
        let before = self
            .replay(after.clone(), &entry.inverse)
            .ok_or_else(gone)?;
        Ok(EditStates {
            entry,
            before,
            after,
        })
    }
}
