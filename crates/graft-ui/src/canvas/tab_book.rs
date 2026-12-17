//! What the tab row knows about the open workflows beside their order: which were used last, the ones
//! visited before and after (back and forward), the pinned ones, the preview, the runs that failed
//! unseen and the tabs that were closed. Plain data by workflow number ([`Editor::uid`]): nothing here
//! reads or changes a document.
//!
//! [`Editor::uid`]: crate::editor::Editor::uid

use graft_graph::GraphDoc;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Visits kept for Back, and closed tabs kept for Reopen Closed Workflow.
const KEEP_VISITS: usize = 50;
const KEEP_CLOSED: usize = 20;

/// The one tab that the next single click in the Workflows panel replaces.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Preview {
    pub uid: u64,
    /// The template it was made from (its file has no path that tells).
    pub template: Option<String>,
    /// Told to the recent list once the tab is kept: looking at a workflow is not using it.
    pub used: Option<(PathBuf, String)>,
}

/// A closed tab: what Reopen Closed Workflow brings back.
#[derive(Clone, Debug)]
pub(super) struct Closed {
    pub what: ClosedWork,
    /// Where it stood in the row.
    pub at: usize,
    pub pinned: bool,
}

#[derive(Clone, Debug)]
pub(super) enum ClosedWork {
    File(PathBuf),
    /// It had no file: the document itself, and whether it held unsaved work.
    Doc { doc: Arc<GraphDoc>, unsaved: bool },
}

/// Where Back and Forward lead.
pub(super) struct Steps {
    back: Vec<u64>,
    ahead: Vec<u64>,
    replaced: HashMap<u64, PathBuf>,
}

#[derive(Default)]
pub(super) struct TabBook {
    /// Every open workflow, the most recently used first (so the first is the one on screen).
    used: Vec<u64>,
    back: Vec<u64>,
    ahead: Vec<u64>,
    pinned: HashSet<u64>,
    pub preview: Option<Preview>,
    /// Workflows whose run failed while another one was on screen.
    failed: HashSet<u64>,
    /// Previews another preview took the place of: Back reads their file again.
    replaced: HashMap<u64, PathBuf>,
    closed: Vec<Closed>,
    /// Opened and not checked for missing plugins yet: restored tabs and the preview.
    unchecked: HashSet<u64>,
}

impl TabBook {
    /// The workflows, the most recently used first.
    pub fn used(&self) -> &[u64] {
        &self.used
    }

    /// The user went to `uid`: the workflow left is the first one Back returns to.
    pub fn visit(&mut self, uid: u64) {
        if let Some(from) = self.used.first().copied()
            && from != uid
        {
            self.back.push(from);
            let excess = self.back.len().saturating_sub(KEEP_VISITS);
            self.back.drain(..excess);
            self.ahead.clear();
            self.prune();
        }
        self.land(uid);
    }

    /// `uid` is on screen now, without a step of its own in the history (Back, Forward, a closed tab).
    pub fn land(&mut self, uid: u64) {
        self.used.retain(|u| *u != uid);
        self.used.insert(0, uid);
        self.failed.remove(&uid);
    }

    /// `uid` is open but was not shown yet (a restored tab).
    pub fn add(&mut self, uid: u64) {
        if !self.used.contains(&uid) {
            self.used.push(uid);
        }
        self.unchecked.insert(uid);
    }

    /// Whether Back (or Forward) has somewhere to go; `open` tells whether a workflow still has a tab.
    pub fn can_step(&self, back: bool, open: impl Fn(u64) -> bool) -> bool {
        let list = if back { &self.back } else { &self.ahead };
        list.iter().any(|u| self.reachable(*u, &open))
    }

    fn reachable(&self, uid: u64, open: &impl Fn(u64) -> bool) -> bool {
        self.used.first() != Some(&uid) && (open(uid) || self.replaced.contains_key(&uid))
    }

    /// The workflow Back (or Forward) goes to; the one on screen joins the other side.
    pub fn step(&mut self, back: bool, open: impl Fn(u64) -> bool) -> Option<u64> {
        loop {
            let list = if back { &mut self.back } else { &mut self.ahead };
            let uid = list.pop()?;
            if !self.reachable(uid, &open) {
                continue;
            }
            if let Some(now) = self.used.first().copied() {
                let other = if back { &mut self.ahead } else { &mut self.back };
                other.push(now);
            }
            return Some(uid);
        }
    }

    /// The file of a replaced preview.
    pub fn replaced(&self, uid: u64) -> Option<&Path> {
        self.replaced.get(&uid).map(PathBuf::as_path)
    }

    /// Workflow `old` was opened again and has a new number.
    pub fn renumber(&mut self, old: u64, new: u64) {
        for u in self.back.iter_mut().chain(&mut self.ahead) {
            if *u == old {
                *u = new;
            }
        }
        self.replaced.remove(&old);
    }

    /// A preview gave its place to another one: `path` is how Back finds it.
    pub fn replace(&mut self, uid: u64, path: Option<PathBuf>) {
        if let Some(path) = path {
            self.replaced.insert(uid, path);
        }
        self.forget(uid);
        self.prune();
    }

    /// The steps back and forward as they are, for [`Self::set_steps`].
    pub fn steps(&self) -> Steps {
        Steps {
            back: self.back.clone(),
            ahead: self.ahead.clone(),
            replaced: self.replaced.clone(),
        }
    }

    /// Puts the steps back after a workflow was opened to follow one of them, which is no visit of its own.
    pub fn set_steps(&mut self, steps: Steps) {
        self.back = steps.back;
        self.ahead = steps.ahead;
        self.replaced.extend(steps.replaced);
        self.prune();
    }

    /// The tab of `uid` is gone.
    pub fn forget(&mut self, uid: u64) {
        self.used.retain(|u| *u != uid);
        self.pinned.remove(&uid);
        self.failed.remove(&uid);
        self.unchecked.remove(&uid);
        if self.is_preview(uid) {
            self.preview = None;
        }
        if !self.replaced.contains_key(&uid) {
            self.back.retain(|u| *u != uid);
            self.ahead.retain(|u| *u != uid);
        }
        // Landing on the workflow Back would go to is that step.
        while self.back.last().is_some_and(|u| self.used.first() == Some(u)) {
            self.back.pop();
        }
    }

    /// Files went to another place: what is opened again by its file is found there.
    pub fn moved(&mut self, moved: &super::file_moves::Move) {
        let files = self.closed.iter_mut().filter_map(|c| match &mut c.what {
            ClosedWork::File(path) => Some(path),
            ClosedWork::Doc { .. } => None,
        });
        let used = self.preview.iter_mut().filter_map(|p| Some(&mut p.used.as_mut()?.0));
        for path in files.chain(used).chain(self.replaced.values_mut()) {
            if let Some(new) = moved.of(path) {
                *path = new;
            }
        }
    }

    /// Replaced previews no step leads to are forgotten.
    fn prune(&mut self) {
        let (back, ahead) = (&self.back, &self.ahead);
        self.replaced.retain(|u, _| back.contains(u) || ahead.contains(u));
    }

    pub fn is_pinned(&self, uid: u64) -> bool {
        self.pinned.contains(&uid)
    }

    pub fn set_pinned(&mut self, uid: u64, on: bool) {
        if on {
            self.pinned.insert(uid);
        } else {
            self.pinned.remove(&uid);
        }
    }

    pub fn is_preview(&self, uid: u64) -> bool {
        self.preview.as_ref().is_some_and(|p| p.uid == uid)
    }

    pub fn fail(&mut self, uid: u64) {
        self.failed.insert(uid);
    }

    pub fn has_failed(&self, uid: u64) -> bool {
        self.failed.contains(&uid)
    }

    /// Whether the plugins of `uid` are still to be checked; asked once.
    pub fn take_unchecked(&mut self, uid: u64) -> bool {
        self.unchecked.remove(&uid)
    }

    pub fn closed(&mut self, tab: Closed) {
        self.closed.push(tab);
        let excess = self.closed.len().saturating_sub(KEEP_CLOSED);
        self.closed.drain(..excess);
    }

    pub fn reopen(&mut self) -> Option<Closed> {
        self.closed.pop()
    }

    pub fn can_reopen(&self) -> bool {
        !self.closed.is_empty()
    }
}

/// What tells workflows of the same name apart: the end of each one's folder, as short as it can be
/// ("client a", or "client a/drafts"). None for a name that is there once and for a workflow without a file.
pub(crate) fn tell_apart(tabs: &[(String, Option<PathBuf>)]) -> Vec<Option<String>> {
    let folders = |path: &Option<PathBuf>| -> Vec<String> {
        let dir = path.as_deref().and_then(Path::parent);
        let mut parts: Vec<String> = dir
            .into_iter()
            .flat_map(Path::components)
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .filter(|c| c != "/" && c != "\\")
            .collect();
        parts.reverse();
        parts
    };
    tabs.iter()
        .enumerate()
        .map(|(i, (title, path))| {
            let mut others = tabs
                .iter()
                .enumerate()
                .filter(|(j, (t, _))| *j != i && t == title)
                .peekable();
            others.peek()?;
            let mine = folders(path);
            if mine.is_empty() {
                return None;
            }
            let others: Vec<Vec<String>> = others.map(|(_, (_, p))| folders(p)).collect();
            let depth = (1..=mine.len())
                .find(|d| others.iter().all(|o| o.get(..*d) != mine.get(..*d)))
                .unwrap_or(mine.len());
            let mut shown: Vec<&str> = mine[..depth].iter().map(String::as_str).collect();
            shown.reverse();
            Some(shown.join("/"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{TabBook, tell_apart};
    use std::path::PathBuf;

    fn open(uids: &'static [u64]) -> impl Fn(u64) -> bool {
        move |u| uids.contains(&u)
    }

    #[test]
    fn back_and_forward_follow_the_visits() {
        let mut book = TabBook::default();
        book.land(1);
        for u in [2, 3] {
            book.visit(u);
        }
        assert!(!book.can_step(false, open(&[1, 2, 3])));
        assert_eq!(book.step(true, open(&[1, 2, 3])), Some(2));
        book.land(2);
        assert_eq!(book.step(true, open(&[1, 2, 3])), Some(1));
        book.land(1);
        assert_eq!(book.step(true, open(&[1, 2, 3])), None);
        assert_eq!(book.step(false, open(&[1, 2, 3])), Some(2));
        book.land(2);
        // A visit ends what was ahead.
        book.visit(1);
        assert!(!book.can_step(false, open(&[1, 2, 3])));
        assert_eq!(book.used(), [1, 2, 3]);
    }

    #[test]
    fn closing_leaves_the_last_used_one_and_no_step_to_the_closed_one() {
        let mut book = TabBook::default();
        book.land(1);
        for u in [2, 3, 1] {
            book.visit(u);
        }
        // Closing 1 lands on 3, which was used before it.
        assert_eq!(book.used()[1], 3);
        book.land(3);
        book.forget(1);
        assert_eq!(book.used(), [3, 2]);
        assert_eq!(book.step(true, open(&[2, 3])), Some(2));
    }

    #[test]
    fn back_finds_a_replaced_preview_by_its_file() {
        let mut book = TabBook::default();
        book.land(1);
        book.visit(2);
        book.visit(3);
        book.replace(2, Some(PathBuf::from("b.graft")));
        assert_eq!(book.step(true, open(&[1, 3])), Some(2));
        assert_eq!(book.replaced(2), Some(PathBuf::from("b.graft").as_path()));
        book.renumber(2, 4);
        assert_eq!(book.replaced(2), None);
    }

    #[test]
    fn same_names_show_the_shortest_folder_that_differs() {
        let tab = |title: &str, path: &str| {
            (
                title.to_owned(),
                (!path.is_empty()).then(|| PathBuf::from(path)),
            )
        };
        let shown = tell_apart(&[
            tab("Poster", "/work/a/drafts/Poster.graft"),
            tab("Poster", "/work/b/drafts/Poster.graft"),
            tab("Poster", "/work/b/final/Poster.graft"),
            tab("Other", "/work/b/Other.graft"),
            tab("Poster", ""),
        ]);
        let shown: Vec<Option<&str>> = shown.iter().map(Option::as_deref).collect();
        assert_eq!(
            shown,
            [Some("a/drafts"), Some("b/drafts"), Some("final"), None, None]
        );
    }
}
