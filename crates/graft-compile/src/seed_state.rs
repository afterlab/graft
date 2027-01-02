//! The persisted increment state (`<data>/seed-state.json`), shared by the app and the CLI.

use crate::NodePath;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    path::{Path, PathBuf},
    sync::Mutex,
};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Entry {
    /// The seed value the document asked to start from; a different start begins again there.
    start: u64,
    last: u64,
    /// Seeds that were given back (`give_back`) and that no run took since.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    free: BTreeSet<u64>,
}

impl Entry {
    /// What a run that never started took is free again, and the next run takes the first seed after the last one in use.
    fn release(&mut self, seed: u64) {
        self.free.insert(seed);
        while self.free.contains(&self.last) {
            self.last = self.last.wrapping_sub(1) & graft_types::SeedSpec::MAX;
        }
        while self.free.len() > KEEP_FREE {
            self.free.pop_first();
        }
    }
}

/// Free seeds that are remembered for each node.
const KEEP_FREE: usize = 1000;

/// The counted seeds a run took: for each node the start it counted from, and the seed.
#[derive(Debug, Default)]
pub struct TakenSeeds {
    graph: String,
    seeds: BTreeMap<NodePath, (u64, u64)>,
}

type Store = BTreeMap<String, BTreeMap<NodePath, Entry>>;

/// `next` returns the start the first time and one past the last committed value afterwards, as long as
/// the document's start value is unchanged. `commit` records the seeds a job was compiled with, and `give_back` returns
/// those of one that never started.
pub struct JsonSeedState {
    path: Option<PathBuf>,
    /// The seeds of a run that is made again: these nodes take them, whatever their mode (see [`Self::given`]).
    given: BTreeMap<NodePath, u64>,
    inner: Mutex<(Store, BTreeMap<(String, NodePath), u64>)>,
}

impl JsonSeedState {
    /// Loads (or starts) the store at `path`; it is rewritten atomically on every commit.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_owned();
        let store = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Store::new(),
            Err(e) => return Err(e),
        };
        Ok(Self {
            path: Some(path),
            given: BTreeMap::new(),
            inner: Mutex::new((store, BTreeMap::new())),
        })
    }

    /// A store that lives only as long as this value (demos, one-shot runs).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            given: BTreeMap::new(),
            inner: Mutex::new((Store::new(), BTreeMap::new())),
        }
    }

    /// The seeds of an earlier run (`Plan.seeds`), for the compile that makes this run again.
    pub fn of_run(seeds: BTreeMap<NodePath, u64>) -> Self {
        Self {
            given: seeds,
            ..Self::in_memory()
        }
    }

    /// The seeds given to [`Self::of_run`].
    pub fn given(&self) -> &BTreeMap<NodePath, u64> {
        &self.given
    }

    fn save(&self, store: &Store) -> io::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        graft_types::fs_util::write_atomic(path, &serde_json::to_vec_pretty(store)?)
    }
}

impl JsonSeedState {
    /// The value an `increment` seed takes next: `start` the first time (or after `start` changed),
    /// then one past the last committed value.
    pub fn next(&self, graph: &str, path: &NodePath, start: u64) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.1.insert((graph.to_owned(), path.clone()), start);
        match inner.0.get(graph).and_then(|g| g.get(path)) {
            Some(e) if e.start == start => e.last.wrapping_add(1) & graft_types::SeedSpec::MAX,
            _ => start,
        }
    }

    /// Records the seeds a job was compiled with, so that the next one compiled counts on from them. Gives what
    /// [`Self::give_back`] takes.
    pub fn commit(&self, graph: &str, seeds: &BTreeMap<NodePath, u64>) -> TakenSeeds {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (store, starts) = &mut *inner;
        let mut taken = BTreeMap::new();
        let mut changed = false;
        for (path, &last) in seeds {
            if let Some(&start) = starts.get(&(graph.to_owned(), path.clone())) {
                let entries = store.entry(graph.to_owned()).or_default();
                let before = entries.remove(path);
                let same = before.as_ref().filter(|e| e.start == start);
                let mut free = same.map(|e| e.free.clone()).unwrap_or_default();
                free.remove(&last);
                let now = Entry { start, last, free };
                changed |= before.as_ref() != Some(&now);
                entries.insert(path.clone(), now);
                taken.insert(path.clone(), (start, last));
            }
        }
        if changed {
            self.keep(store);
        }
        TakenSeeds {
            graph: graph.to_owned(),
            seeds: taken,
        }
    }

    /// The seeds of a run that was cancelled before it started: the next run takes them, unless a later one that stays
    /// was compiled already.
    pub fn give_back(&self, taken: &TakenSeeds) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entries) = inner.0.get_mut(&taken.graph) else {
            return;
        };
        for (path, (start, seed)) in &taken.seeds {
            if let Some(entry) = entries.get_mut(path).filter(|e| e.start == *start) {
                entry.release(*seed);
            }
        }
        self.keep(&inner.0);
    }

    /// A run comes back with the seeds it had. Those it gave back, and that nobody took since, are its own again: no run
    /// after it counts through them. Gives these; seeds of every other run change nothing.
    pub fn take_again(&self, graph: &str, seeds: &BTreeMap<NodePath, u64>) -> Option<TakenSeeds> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entries = inner.0.get_mut(graph)?;
        let mut taken = BTreeMap::new();
        for (path, seed) in seeds {
            if let Some(entry) = entries.get_mut(path)
                && entry.free.remove(seed)
            {
                // Nothing in use yet: the last one is the one before the start, which can be the highest there is.
                entry.last = match entry.last.wrapping_add(1) & graft_types::SeedSpec::MAX {
                    next if next <= *seed => *seed,
                    _ => entry.last,
                };
                taken.insert(path.clone(), (entry.start, *seed));
            }
        }
        if taken.is_empty() {
            return None;
        }
        self.keep(&inner.0);
        Some(TakenSeeds {
            graph: graph.to_owned(),
            seeds: taken,
        })
    }

    /// The store is a convenience: a failed write must not fail a run.
    fn keep(&self, store: &Store) {
        if let Err(e) = self.save(store) {
            tracing::warn!("could not save the seed state: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u64 = 5;

    struct Count(JsonSeedState);

    impl Count {
        fn path() -> NodePath {
            NodePath("seed".into())
        }

        fn next(&self) -> u64 {
            self.0.next("g", &Self::path(), START)
        }

        fn take(&self) -> TakenSeeds {
            self.0.commit("g", &[(Self::path(), self.next())].into())
        }

        fn again(&self, seed: u64) -> Option<TakenSeeds> {
            self.0.take_again("g", &[(Self::path(), seed)].into())
        }
    }

    #[test]
    fn the_seeds_of_runs_that_never_started_are_taken_by_the_next() {
        let c = Count(JsonSeedState::in_memory());
        let (five, six, seven) = (c.take(), c.take(), c.take());
        // In whichever order they go.
        c.0.give_back(&six);
        assert_eq!(c.next(), 8, "a later run has the seed after it");
        c.0.give_back(&seven);
        assert_eq!(c.next(), 6);
        c.0.give_back(&five);
        assert_eq!(c.next(), START);
        assert_eq!(c.take().seeds[&Count::path()], (START, START));
    }

    #[test]
    fn another_start_in_between_is_not_touched() {
        let c = Count(JsonSeedState::in_memory());
        let taken = c.take();
        c.0.next("g", &Count::path(), 100);
        c.0.commit("g", &[(Count::path(), 100)].into());
        c.0.give_back(&taken);
        assert_eq!(c.0.next("g", &Count::path(), 100), 101);
    }

    #[test]
    fn a_run_that_comes_back_has_its_seed_for_itself_also_after_a_restart() {
        let dir = std::env::temp_dir().join(format!("graft-seeds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("seed-state.json");
        let c = Count(JsonSeedState::open(&file).unwrap());
        c.take();
        let waited = [c.take(), c.take()];
        waited.iter().for_each(|t| c.0.give_back(t));

        let c = Count(JsonSeedState::open(&file).unwrap());
        assert!(c.again(START).is_none(), "the one that ran is made again");
        assert_eq!(c.next(), 6);
        assert!(c.again(6).is_some() && c.again(7).is_some());
        assert_eq!(c.next(), 8);
        assert!(c.again(7).is_none(), "once");

        // A state written before seeds could be given back.
        let old = r#"{"g": {"seed": {"start": 5, "last": 9}}}"#;
        std::fs::write(&file, old).unwrap();
        assert_eq!(Count(JsonSeedState::open(&file).unwrap()).next(), 10);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_file_is_written_only_when_something_changed() {
        let dir = std::env::temp_dir().join(format!("graft-unchanged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("seed-state.json");
        let c = Count(JsonSeedState::open(&file).unwrap());
        c.0.commit("g", &BTreeMap::new());
        assert!(!file.exists(), "no counted seed, nothing to keep");
        c.take();
        std::fs::remove_file(&file).unwrap();
        c.0.commit("g", &[(Count::path(), START)].into());
        c.0.commit("h", &BTreeMap::new());
        assert!(!file.exists(), "the same again");
        c.take();
        assert!(file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
