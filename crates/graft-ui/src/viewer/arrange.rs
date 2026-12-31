//! How the thumbnails lie: in rows of as many as fit, under a heading for each day or each run when the person groups
//! them. The arrow keys walk over the same rows.

use jiff::tz::TimeZone;
use std::{
    collections::HashMap,
    ops::Range,
    path::Path,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use super::item::ItemId;
use crate::queue::Past;

const FILE: &str = "outputs-group";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Grouping {
    #[default]
    None,
    Day,
    Run,
}

impl Grouping {
    pub const ALL: [Grouping; 3] = [Grouping::None, Grouping::Day, Grouping::Run];

    pub fn label(self) -> &'static str {
        match self {
            Grouping::None => "No Groups",
            Grouping::Day => "Group by Day",
            Grouping::Run => "Group by Run",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Grouping::None => "none",
            Grouping::Day => "day",
            Grouping::Run => "run",
        }
    }

    pub fn load(dir: &Path) -> Self {
        let kept = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
        Self::ALL.into_iter().find(|g| g.name() == kept.trim()).unwrap_or_default()
    }

    pub fn save(self, dir: &Path) {
        if let Err(e) = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join(FILE), self.name())) {
            tracing::warn!("outputs grouping: {e}");
        }
    }
}

/// Some outputs under one heading.
#[derive(Debug, PartialEq)]
pub struct Group {
    pub title: String,
    pub members: Vec<Member>,
}

/// An output: its place in the list, and its id.
pub type Member = (usize, ItemId);

#[derive(Debug, PartialEq)]
pub enum Row {
    /// A heading and the outputs under it, as places in the order.
    Head { title: String, members: Range<usize> },
    Tiles(Range<usize>),
}

/// The rows, top to bottom.
#[derive(Default)]
pub struct Shelf {
    pub order: Vec<Member>,
    pub rows: Vec<Row>,
}

impl Shelf {
    /// One group without a title has no heading.
    pub fn new(groups: Vec<Group>, columns: usize) -> Self {
        let (mut shelf, columns) = (Self::default(), columns.max(1));
        for group in groups {
            let from = shelf.order.len();
            shelf.order.extend(group.members);
            let to = shelf.order.len();
            if !group.title.is_empty() {
                shelf.rows.push(Row::Head { title: group.title, members: from..to });
            }
            shelf.rows.extend((from..to).step_by(columns).map(|at| Row::Tiles(at..(at + columns).min(to))));
        }
        shelf
    }

    pub fn place(&self, id: ItemId) -> Option<usize> {
        self.order.iter().position(|(_, i)| *i == id)
    }

    /// The row an output lies in.
    pub fn row_of(&self, place: usize) -> usize {
        self.rows.iter().position(|r| matches!(r, Row::Tiles(t) if t.contains(&place))).unwrap_or(0)
    }

    /// The output `by` rows of thumbnails further down (up when negative) in the same column, else the last of a shorter
    /// row. At the first and the last row it goes no further.
    pub fn vertical(&self, place: usize, by: isize) -> usize {
        let tiles: Vec<&Range<usize>> = self.rows.iter().filter_map(|r| if let Row::Tiles(t) = r { Some(t) } else { None }).collect();
        let Some(row) = tiles.iter().position(|t| t.contains(&place)) else { return place };
        let next = tiles[row.saturating_add_signed(by).min(tiles.len() - 1)];
        (next.start + place - tiles[row].start).min(next.end - 1)
    }
}

/// The outputs of each run or batch the Queue remembers, by their files.
#[derive(Default)]
pub struct Runs {
    history: Vec<Arc<Past>>,
    /// The group of each file, made when it is asked for.
    by_file: Option<HashMap<std::path::PathBuf, usize>>,
    titles: Vec<String>,
}

impl Runs {
    pub fn learn(&mut self, history: Vec<Arc<Past>>) {
        self.history = history;
        self.by_file = None;
    }

    fn read(&mut self) {
        if self.by_file.is_some() {
            return;
        }
        let (mut files, mut places): (HashMap<_, _>, HashMap<&str, usize>) = Default::default();
        let mut found: Vec<(&Past, usize)> = Vec::new();
        for past in &self.history {
            let key = past.batch.as_ref().map_or(past.id.as_str(), |b| b.key.as_str());
            let at = *places.entry(key).or_insert_with(|| {
                found.push((past, 0));
                found.len() - 1
            });
            found[at].1 += 1;
            files.extend(past.outputs.iter().map(|p| (p.clone(), at)));
        }
        let title = |(past, runs): &(&Past, usize)| {
            let name = if past.title.is_empty() { "The workflow" } else { &past.title };
            let ended = UNIX_EPOCH + std::time::Duration::from_secs(past.finished);
            let at = super::render::local_time(ended);
            if past.batch.is_some() { format!("{name}, {runs} runs, {at}") } else { format!("{name}, {at}") }
        };
        self.titles = found.iter().map(title).collect();
        self.by_file = Some(files);
    }

    /// The members run by run, the run of the first one first; files of no known run come last.
    pub fn group<'a>(&mut self, members: impl Iterator<Item = (Member, &'a Path)>) -> Vec<Group> {
        self.read();
        let files = self.by_file.as_ref().expect("read above");
        let (mut groups, mut places, mut other): (Vec<Group>, HashMap<usize, usize>, Vec<Member>) = Default::default();
        for (member, path) in members {
            let Some(run) = files.get(path) else {
                other.push(member);
                continue;
            };
            let at = *places.entry(*run).or_insert_with(|| {
                groups.push(Group { title: self.titles[*run].clone(), members: Vec::new() });
                groups.len() - 1
            });
            groups[at].members.push(member);
        }
        if !other.is_empty() {
            groups.push(Group { title: "Other files".into(), members: other });
        }
        groups
    }
}

/// The members day by day of the local time, with the names the Queue gives the days; `members` are newest first.
pub fn by_day(members: impl Iterator<Item = (Member, Option<SystemTime>)>, now: SystemTime, zone: &TimeZone) -> Vec<Group> {
    let seconds = |t: SystemTime| t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut groups: Vec<Group> = Vec::new();
    for (member, at) in members {
        let title = at.map_or_else(|| "No date".to_owned(), |t| crate::queue::day(seconds(t), seconds(now), zone));
        // A file dropped in stands before the newer ones: its day may be there already.
        match groups.iter_mut().find(|g| g.title == title) {
            Some(group) => group.members.push(member),
            None => groups.push(Group { title, members: vec![member] }),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::PastBatch;
    use std::time::Duration;

    fn group(title: &str, ids: Range<u64>) -> Group {
        Group { title: title.into(), members: ids.map(|i| (i as usize, i)).collect() }
    }

    /// Up and down keep the column over headings and short rows, and stop at the ends.
    #[test]
    fn the_arrows_walk_over_the_headings() {
        let shelf = Shelf::new(vec![group("a", 0..5), group("b", 5..6), group("c", 6..12)], 4);
        let heads = shelf.rows.iter().filter(|r| matches!(r, Row::Head { .. })).count();
        assert_eq!((heads, shelf.rows.len()), (3, 8));
        assert_eq!(shelf.vertical(2, 1), 4, "a shorter row: its last");
        assert_eq!(shelf.vertical(4, 1), 5);
        assert_eq!(shelf.vertical(5, 1), 6);
        assert_eq!((shelf.vertical(9, 1), shelf.vertical(11, 1), shelf.vertical(3, -1)), (11, 11, 3));
        assert_eq!((shelf.vertical(0, 99), shelf.row_of(5)), (10, 4));
        let plain = Shelf::new(vec![group("", 0..3)], 4);
        assert_eq!(plain.rows, [Row::Tiles(0..3)]);
    }

    #[test]
    fn the_days_have_their_names() {
        // Thursday 31 December 2026, 09:00 UTC.
        let now = UNIX_EPOCH + Duration::from_secs(1_798_707_600);
        let ago = |hours: u64| Some(now - Duration::from_secs(hours * 3600));
        let files = [ago(1), ago(8), ago(10), ago(60), ago(2)];
        let groups = by_day(files.iter().enumerate().map(|(i, t)| ((i, i as u64), *t)), now, &TimeZone::UTC);
        let said: Vec<_> = groups.iter().map(|g| (g.title.as_str(), g.members.len())).collect();
        assert_eq!(said, [("Today", 3), ("Yesterday", 1), ("Mon 28 Dec", 1)]);
    }

    #[test]
    fn a_batch_is_one_group_and_unknown_files_come_last() {
        let past = |id: &str, batch: Option<&str>, file: &str| {
            let batch = batch.map(|key| PastBatch { key: key.into(), index: 1, total: Some(2) });
            Arc::new(Past { id: id.into(), title: "Foxes".into(), batch, outputs: vec![file.into()], ..Default::default() })
        };
        let mut runs = Runs::default();
        runs.learn(vec![past("3", None, "c"), past("2", Some("n"), "b"), past("1", Some("n"), "a")]);
        let files = ["mine", "c", "b", "a"];
        let groups = runs.group(files.iter().enumerate().map(|(i, f)| ((i, i as u64), Path::new(f))));
        let members: Vec<Vec<usize>> = groups.iter().map(|g| g.members.iter().map(|m| m.0).collect()).collect();
        assert_eq!(members, [vec![1], vec![2, 3], vec![0]]);
        assert!(groups[1].title.starts_with("Foxes, 2 runs, "), "{}", groups[1].title);
        assert_eq!(groups[2].title, "Other files");
    }

    #[test]
    fn the_grouping_is_remembered() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-group-{}", std::process::id()));
        assert_eq!(Grouping::load(&dir), Grouping::None);
        Grouping::Run.save(&dir);
        assert_eq!(Grouping::load(&dir), Grouping::Run);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
