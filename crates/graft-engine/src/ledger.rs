//! The effects ledger: idempotency keys of side-effect nodes that already ran successfully, so a re-run
//! (or a retried job) never repeats an effect. Persisted as JSON lines next to the cache.

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex, Weak},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LedgerEntry {
    /// Run-time idempotency key (hex).
    pub key: String,
    pub job: String,
    /// Node path of the instance that ran (`n_retry[2]/n_notify`).
    pub node: String,
    pub at: String,
    /// The constant outputs it produced, replayed when the key comes again.
    pub outputs: BTreeMap<String, serde_json::Value>,
}

pub(crate) struct EffectsLedger {
    path: PathBuf,
    entries: Mutex<BTreeMap<String, LedgerEntry>>,
    /// The keys runs look at or send now.
    turns: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
}

impl EffectsLedger {
    pub fn open(path: PathBuf) -> Self {
        let entries = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<LedgerEntry>(l).ok())
            .map(|e| (e.key.clone(), e))
            .collect();
        Self {
            path,
            entries: Mutex::new(entries),
            turns: Mutex::default(),
        }
    }

    /// Held from the look at `key` until its effect is recorded or did not happen.
    pub fn turn(&self, key: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut turns = crate::lock(&self.turns);
        turns.retain(|_, turn| turn.strong_count() > 0);
        let known = turns.get(key).and_then(Weak::upgrade);
        known.unwrap_or_else(|| {
            let turn = Arc::default();
            turns.insert(key.to_owned(), Arc::downgrade(&turn));
            turn
        })
    }

    pub fn get(&self, key: &str) -> Option<LedgerEntry> {
        crate::lock(&self.entries).get(key).cloned()
    }

    pub fn record(&self, entry: LedgerEntry) -> std::io::Result<()> {
        let line = serde_json::to_string(&entry)?;
        let mut g = crate::lock(&self.entries);
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{line}")?;
        g.insert(entry.key.clone(), entry);
        Ok(())
    }

    pub fn entries(&self) -> Vec<LedgerEntry> {
        crate::lock(&self.entries).values().cloned().collect()
    }
}
