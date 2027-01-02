//! Files an identical run already saved. A keyless output node (a Save) whose inputs have the same
//! identities as an earlier run, writing into the same folder, reuses that run's files while they all
//! still exist: it is reported cached and writes no copy. Kept as JSON lines next to the disk cache so
//! a new process knows them too.

use super::Outs;
use crate::value::{Ident, Val, Value, hex};
use graft_protocol::{ValueDesc, ValueRepr};
use graft_types::{ConstValue, PortName};
use graft_workers::EnvId;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Serialize, Deserialize)]
struct Entry {
    key: String,
    outputs: BTreeMap<String, Stored>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Stored {
    id: String,
    #[serde(flatten)]
    v: Kind,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Const { value: ConstValue },
    File { env: String, desc: ValueDesc },
    List { items: Vec<Stored> },
}

pub(crate) struct SavedOutputs {
    path: PathBuf,
    entries: Mutex<HashMap<String, BTreeMap<String, Stored>>>,
}

/// A saved file (or constant), never a value only a worker holds; `None` for anything else.
fn store(v: &Value, temp: &Path) -> Option<Stored> {
    let v2 = match &v.v {
        Val::Const(c) => Kind::Const { value: c.clone() },
        Val::Worker { env, desc, .. } => match &desc.repr {
            ValueRepr::File { path, .. } if !Path::new(path).starts_with(temp) => Kind::File {
                env: env.0.clone(),
                desc: (**desc).clone(),
            },
            _ => return None,
        },
        Val::List(items) => Kind::List {
            items: items
                .iter()
                .map(|i| store(i, temp))
                .collect::<Option<_>>()?,
        },
        Val::Host(_) => return None,
    };
    Some(Stored {
        id: hex(&v.id),
        v: v2,
    })
}

fn ident(s: &str) -> Ident {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = s
            .get(i * 2..i * 2 + 2)
            .and_then(|h| u8::from_str_radix(h, 16).ok())
            .unwrap_or(0);
    }
    out
}

fn restore(s: &Stored) -> Value {
    let id = ident(&s.id);
    let v = match &s.v {
        Kind::Const { value } => Val::Const(value.clone()),
        Kind::File { env, desc } => Val::Worker {
            env: EnvId(env.clone()),
            desc: Arc::new(desc.clone()),
            hold: None,
        },
        Kind::List { items } => Val::List(items.iter().map(restore).collect()),
    };
    Value { v, id }
}

impl SavedOutputs {
    /// Loads the entries whose files still exist (and drops the others from the file).
    pub fn open(path: PathBuf) -> Self {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut entries = HashMap::new();
        let mut lines = 0usize;
        for e in text
            .lines()
            .filter_map(|l| serde_json::from_str::<Entry>(l).ok())
        {
            lines += 1;
            if e.outputs.values().all(|s| restore(s).files_present()) {
                entries.insert(e.key, e.outputs);
            }
        }
        let me = Self {
            path,
            entries: Mutex::new(entries),
        };
        if lines != crate::lock(&me.entries).len() {
            me.rewrite();
        }
        me
    }

    fn rewrite(&self) {
        let entries = crate::lock(&self.entries);
        let body: String = entries
            .iter()
            .filter_map(|(key, outputs)| {
                serde_json::to_string(&Entry {
                    key: key.clone(),
                    outputs: outputs.clone(),
                })
                .ok()
            })
            .map(|l| l + "\n")
            .collect();
        // Whole or not at all.
        let _ = graft_types::fs_util::write_atomic(&self.path, body.as_bytes());
    }

    /// The outputs saved under `key`, when every file still exists.
    pub fn get(&self, key: &str) -> Option<Outs> {
        let outputs = crate::lock(&self.entries).get(key).cloned()?;
        let outs: Outs = outputs
            .iter()
            .map(|(p, s)| (PortName::new(p), restore(s)))
            .collect();
        outs.values().all(Value::files_present).then_some(outs)
    }

    /// Remembers a Save's outputs; outputs with anything but saved files and constants are not kept.
    pub fn put(&self, key: String, outs: &Outs, temp: &Path) -> std::io::Result<()> {
        let Some(outputs) = outs
            .iter()
            .map(|(p, v)| Some((p.as_str().to_owned(), store(v, temp)?)))
            .collect::<Option<BTreeMap<_, _>>>()
        else {
            return Ok(());
        };
        let line = serde_json::to_string(&Entry {
            key: key.clone(),
            outputs: outputs.clone(),
        })?;
        let mut g = crate::lock(&self.entries);
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{line}")?;
        g.insert(key, outputs);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_rewritten_whole_and_never_in_place() {
        let dir = std::env::temp_dir().join(format!("graft-saved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let list = dir.join("saved-outputs.jsonl");
        let gone = dir.join("gone.png");
        let gone = serde_json::json!({"path": gone});
        let line = serde_json::json!({"key": "k", "outputs": {"o": {"id": "00", "const": {"value": gone}}}});
        let line = format!("{line}\n");
        std::fs::write(&list, line.repeat(2)).unwrap();
        // Another name for the file as it was: it keeps that content unless it is written over.
        std::fs::hard_link(&list, dir.join("before")).unwrap();
        SavedOutputs::open(list.clone());
        assert_eq!(
            std::fs::read_to_string(dir.join("before")).unwrap(),
            line.repeat(2)
        );
        assert_ne!(std::fs::read_to_string(&list).unwrap(), line.repeat(2));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
