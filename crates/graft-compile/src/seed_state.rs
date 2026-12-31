//! The persisted increment state (`<data>/seed-state.json`), shared by the app and the CLI.

use crate::NodePath;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::Mutex,
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct Entry {
    /// The seed value the document asked to start from; a different start begins again there.
    start: u64,
    last: u64,
}

type Store = BTreeMap<String, BTreeMap<NodePath, Entry>>;

/// `next` returns the start the first time and one past the last committed value afterwards, as long as
/// the document's start value is unchanged. `commit` records the seeds a job ran with.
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

    /// Records the seeds a job ran with (the engine calls it when the job starts).
    pub fn commit(&self, graph: &str, seeds: &BTreeMap<NodePath, u64>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (store, starts) = &mut *inner;
        let entries = store.entry(graph.to_owned()).or_default();
        for (path, &last) in seeds {
            if let Some(&start) = starts.get(&(graph.to_owned(), path.clone())) {
                entries.insert(path.clone(), Entry { start, last });
            }
        }
        // The store is a convenience: a failed write must not fail a run.
        if let Err(e) = self.save(store) {
            tracing::warn!("could not save the seed state: {e}");
        }
    }
}
