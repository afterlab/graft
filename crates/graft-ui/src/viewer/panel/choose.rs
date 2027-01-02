//! Which outputs the list shows and how they lie, and which of them are chosen: one, two that are compared, or many.

use gpui_kit::*;
use graft_core::{MarkFilter, OutputMark};
use std::collections::HashSet;
use std::sync::Arc;

use super::{ItemId, OutputsPanel, Step, ViewMode};
use crate::queue::Past;
use crate::viewer::arrange::{self, Group as Shelved, Grouping, Row, Shelf};
use crate::viewer::item::OutputItem;
use crate::viewer::route::Group;

/// How many outputs were kept, rejected, and wait for a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::viewer) struct Tally {
    pub kept: usize,
    pub rejected: usize,
    pub unmarked: usize,
}

impl Tally {
    pub fn marked(self) -> usize {
        self.kept + self.rejected
    }

    pub fn all(self) -> usize {
        self.marked() + self.unmarked
    }
}

impl OutputsPanel {
    /// Whether an output passes the search and the kind filter, whatever its mark.
    fn matches(&self, i: &OutputItem) -> bool {
        self.filter.is_none_or(|g| Group::of(i.media()) == g) && self.query.split_whitespace().all(|w| i.key.contains(w))
    }

    /// The outputs that pass the search and the filters, with their places in the list.
    pub(in crate::viewer) fn visible(&self) -> impl Iterator<Item = (usize, &OutputItem)> {
        let passes = |i: &OutputItem| self.mark_filter.is_none_or(|f| f.takes(i.mark)) && self.matches(i);
        self.items.iter().enumerate().filter(move |(_, i)| passes(i))
    }

    pub(in crate::viewer) fn tally(&self) -> Tally {
        let mut tally = Tally::default();
        for item in self.items.iter().filter(|i| self.matches(i)) {
            match item.mark {
                Some(OutputMark::Keep) => tally.kept += 1,
                Some(OutputMark::Reject) => tally.rejected += 1,
                None => tally.unmarked += 1,
            }
        }
        tally
    }

    /// The visible outputs in the rows they lie in.
    pub(in crate::viewer) fn shelf(&mut self) -> Shelf {
        let mut runs = std::mem::take(&mut self.runs);
        let members = self.visible().map(|(at, i)| ((at, i.id), i));
        let groups = match self.grouping {
            Grouping::None => vec![Shelved { title: String::new(), members: members.map(|(m, _)| m).collect() }],
            Grouping::Day => arrange::by_day(members.map(|(m, i)| (m, i.modified)), std::time::SystemTime::now(), &jiff::tz::TimeZone::system()),
            Grouping::Run => runs.group(members.map(|(m, i)| (m, i.path.as_path()))),
        };
        self.runs = runs;
        Shelf::new(groups, self.grid_shape.0)
    }

    /// The runs of the Queue, which made the outputs.
    pub(crate) fn learn_runs(&mut self, history: Vec<Arc<Past>>, cx: &mut Context<Self>) {
        self.runs.learn(history);
        if self.grouping == Grouping::Run {
            cx.notify();
        }
    }

    pub(in crate::viewer) fn set_grouping(&mut self, grouping: Grouping, cx: &mut Context<Self>) {
        self.grouping = grouping;
        if let Some(dir) = self.ui_dir(cx) {
            grouping.save(&dir);
        }
        if let Some(a) = self.a {
            self.scroll_to(a);
        }
        cx.notify();
    }

    pub(in crate::viewer) fn show_marked(&mut self, only: Option<MarkFilter>, cx: &mut Context<Self>) {
        self.mark_filter = only;
        self.chosen.clear();
        // The view shows one of those in the list.
        let first = self.shelf().order.first().map(|(_, id)| *id);
        let seen = self.visible().any(|(_, i)| Some(i.id) == self.a);
        match first.filter(|_| !seen && self.mode != ViewMode::Mask) {
            Some(first) => self.select_a(first, cx),
            None => self.a.into_iter().for_each(|a| self.scroll_to(a)),
        }
        cx.notify();
    }

    /// Brings an output's row into view, unless the filters leave it out.
    pub(in crate::viewer) fn scroll_to(&mut self, id: ItemId) {
        let shelf = self.shelf();
        if let Some(place) = shelf.place(id) {
            let row = shelf.row_of(place);
            // The first row of a group comes with its heading.
            let headed = row > 0 && matches!(shelf.rows[row - 1], Row::Head { .. });
            if headed && self.grid_scroll.offset().y < Pixels::ZERO {
                self.grid_scroll.scroll_to_item(row - 1, ScrollStrategy::Nearest);
            }
            self.grid_scroll.scroll_to_item(row, ScrollStrategy::Nearest);
            self.strip_scroll.scroll_to_item(place, ScrollStrategy::Center);
        }
    }

    // ---- many ----------------------------------------------------------------------------------

    /// What an action is about: every chosen output in the order of the list, else the one shown.
    pub(in crate::viewer) fn targets(&mut self) -> Vec<ItemId> {
        if self.chosen.is_empty() {
            return self.a.into_iter().collect();
        }
        let mut order: Vec<ItemId> = self.shelf().order.iter().map(|(_, id)| *id).collect();
        order.retain(|id| self.chosen.contains(id));
        // Those a filter hides stay chosen: they are counted, and what is done is done to them too.
        let listed: HashSet<ItemId> = order.iter().copied().collect();
        let hidden: Vec<ItemId> = self.items.iter().map(|i| i.id).filter(|id| self.chosen.contains(id) && !listed.contains(id)).collect();
        order.extend(hidden);
        order
    }

    /// Several are chosen: no comparison, and no mask over one of them.
    fn choose(&mut self, ids: HashSet<ItemId>, show: ItemId, cx: &mut Context<Self>) {
        self.grabbed = None;
        self.chosen.clear();
        if self.b.is_some() || self.mode != ViewMode::Single {
            self.b = None;
            self.set_mode(ViewMode::Single, cx);
        }
        self.show(show, cx);
        self.chosen = if ids.len() > 1 { ids } else { HashSet::new() };
        cx.notify();
    }

    /// Ctrl+click: the second output is compared with the first, a third makes it a selection of many.
    pub(in crate::viewer) fn toggle(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let (a, b) = (self.a, self.b);
        self.anchor = Some(id);
        if self.chosen.is_empty() {
            return match (a, b) {
                (Some(a), Some(b)) if id != a && id != b => self.choose([a, b, id].into(), id, cx),
                (None, _) => self.select_a(id, cx),
                _ => self.select_b(id, cx),
            };
        }
        let mut ids = self.chosen.clone();
        let show = if ids.remove(&id) {
            a.filter(|a| ids.contains(a)).or_else(|| ids.iter().min().copied())
        } else {
            ids.insert(id);
            Some(id)
        };
        if let Some(show) = show {
            self.choose(ids, show, cx);
        }
    }

    /// Shift+click and Shift with the arrows: everything from where the selection began to `id`.
    pub(in crate::viewer) fn choose_to(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let order = self.shelf().order;
        let place = |id: Option<ItemId>| order.iter().position(|(_, i)| Some(*i) == id);
        let from = place(self.anchor).or_else(|| place(self.a));
        let (Some(from), Some(to)) = (from, place(Some(id))) else { return self.select_a(id, cx) };
        let ids = order[from.min(to)..=from.max(to)].iter().map(|(_, id)| *id).collect();
        self.anchor = Some(order[from].1);
        self.choose(ids, id, cx);
    }

    pub(in crate::viewer) fn choose_all(&mut self, cx: &mut Context<Self>) {
        let ids: HashSet<ItemId> = self.visible().map(|(_, i)| i.id).collect();
        self.choose_these(ids, cx);
    }

    /// A heading was pressed: its outputs.
    pub(in crate::viewer) fn choose_these(&mut self, ids: HashSet<ItemId>, cx: &mut Context<Self>) {
        let first = self.shelf().order.iter().map(|(_, id)| *id).find(|id| ids.contains(id));
        let show = self.a.filter(|a| ids.contains(a)).or(first);
        if let Some(show) = show {
            self.anchor = Some(show);
            self.choose(ids, show, cx);
        }
    }

    pub(in crate::viewer) fn choose_none(&mut self, cx: &mut Context<Self>) {
        self.grabbed = None;
        self.chosen.clear();
        self.anchor = self.a;
        cx.notify();
    }

    // ---- keys ----------------------------------------------------------------------------------

    /// One of the chosen was pressed, as a drag may begin there: the files of all of them are listed now, once, in the
    /// order of the list.
    pub(in crate::viewer) fn grab(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let ids = self.targets();
        self.grabbed = Some((id, ExternalPaths(self.paths_of(&ids).into())));
        cx.notify();
    }

    /// Where a key goes from the output shown.
    fn step_target(&mut self, step: Step) -> Option<ItemId> {
        let shelf = self.shelf();
        let last = shelf.order.len().checked_sub(1)?;
        let rows = self.grid_shape.1.max(1) as isize;
        let next = match (self.a.and_then(|id| shelf.place(id)), step) {
            (_, Step::First) | (None, _) => 0,
            (_, Step::Last) => last,
            (Some(at), Step::By(by)) => at.saturating_add_signed(by).min(last),
            (Some(at), Step::Rows(by)) => shelf.vertical(at, by),
            (Some(at), Step::Pages(by)) => shelf.vertical(at, by * rows),
        };
        Some(shelf.order[next].1)
    }

    /// In the full view there are no rows: up and down go one by one, a page is ten.
    fn as_seen(&self, step: Step) -> Step {
        match step {
            Step::Rows(by) if self.full.is_some() => Step::By(by),
            Step::Pages(by) if self.full.is_some() => Step::By(by * 10),
            step => step,
        }
    }

    /// Moves the selection as a key asks, by `step` in the thumbnails, and brings it into view.
    pub(in crate::viewer) fn step_selection(&mut self, step: Step, cx: &mut Context<Self>) {
        let step = self.as_seen(step);
        let Some(next) = self.step_target(step) else { return };
        if Some(next) != self.a || !self.chosen.is_empty() {
            self.stepping = true;
            self.select_a(next, cx);
        }
    }

    /// The same with Shift: the selection grows or shrinks to there.
    pub(in crate::viewer) fn extend_selection(&mut self, step: Step, cx: &mut Context<Self>) {
        let step = self.as_seen(step);
        if let Some(next) = self.step_target(step).filter(|next| Some(*next) != self.a) {
            self.choose_to(next, cx);
        }
    }

    /// The output after the shown one; the one compared with it is not a new one.
    pub(super) fn after_this(&mut self) -> Option<ItemId> {
        let order = self.shelf().order;
        let at = order.iter().position(|(_, id)| Some(*id) == self.a)?;
        order[at + 1..].iter().map(|(_, id)| *id).find(|id| Some(*id) != self.b)
    }
}
