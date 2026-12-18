//! Variables (Preferences > Variables, `graft vars`): named values workflows use through the Variable node,
//! like environment variables but Graft's own (the real system environment is never read). Plain values live
//! in `<data>/variables.toml`; a secret's value lives only in the system keychain (service `graft`, account
//! `variable:<NAME>`), and the file keeps its name, that it is a secret and the sites it may be sent to.
//! Nothing here returns or prints a secret's value; the publishing nodes read it at the moment of sending.
//!
//! For the Preferences page: [`Variables::list`], [`Variables::set_plain`], [`Variables::set_secret`] (a new
//! value or only new sites), [`Variables::delete`], [`Variables::missing`] and [`names_in_graph`] for "NAME is
//! not set", [`parse_env`] for pasting or importing a `.env` file.

use crate::credentials::{CredentialError, CredentialStore};
use graft_graph::GraphDoc;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub use graft_publish::{not_set_name, valid_name};

/// One variable as the Preferences page lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VariableInfo {
    pub name: String,
    pub secret: bool,
    /// A plain variable's value; never a secret's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// A secret's "Only send to" sites (hosts, `host:port` or addresses).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub send_to: Vec<String>,
    /// False for a secret whose value the keychain does not hold (the node then says "NAME is not set").
    pub set: bool,
}

/// What agents see of a variable (MCP `list_variables`): its name, whether it is a secret and whether it is set;
/// never a value, plain or secret.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct VariableName {
    pub name: String,
    pub secret: bool,
    pub set: bool,
}

impl From<&VariableInfo> for VariableName {
    fn from(v: &VariableInfo) -> Self {
        Self {
            name: v.name.clone(),
            secret: v.secret,
            set: v.set,
        }
    }
}

/// `variables.toml`: one table per variable.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
struct Entry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    secret: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    send_to: Vec<String>,
}

/// Where secret values are kept: the system keychain in the app, memory in tests.
pub trait SecretStore: Send + Sync {
    fn get(&self, account: &str) -> Result<Option<String>, CredentialError>;
    fn set(&self, account: &str, secret: &str) -> Result<(), CredentialError>;
    fn delete(&self, account: &str) -> Result<bool, CredentialError>;
}

impl SecretStore for CredentialStore {
    fn get(&self, account: &str) -> Result<Option<String>, CredentialError> {
        CredentialStore::get(self, account)
    }
    fn set(&self, account: &str, secret: &str) -> Result<(), CredentialError> {
        CredentialStore::set(self, account, secret)
    }
    fn delete(&self, account: &str) -> Result<bool, CredentialError> {
        CredentialStore::delete(self, account)
    }
}

/// Secrets in memory (tests, and programs that must not touch the keychain).
#[derive(Default)]
pub struct MemorySecrets(Mutex<BTreeMap<String, String>>);

impl SecretStore for MemorySecrets {
    fn get(&self, account: &str) -> Result<Option<String>, CredentialError> {
        Ok(self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(account)
            .cloned())
    }
    fn set(&self, account: &str, secret: &str) -> Result<(), CredentialError> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(account.to_owned(), secret.to_owned());
        Ok(())
    }
    fn delete(&self, account: &str) -> Result<bool, CredentialError> {
        Ok(self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(account)
            .is_some())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VariableError {
    #[error("{0:?} is not a variable name: a letter or _, then letters, digits or _ (ISEKAI_KEY)")]
    Name(String),
    #[error("{0}")]
    Keychain(#[from] CredentialError),
    #[error("{0}")]
    File(String),
    #[error(
        "a secret needs at least one \"Only send to\" site (the host it is for, such as api.example.com)"
    )]
    NoSite,
    #[error("{0} has no saved value yet: type its value")]
    NoValue(String),
}

fn account(name: &str) -> String {
    format!("variable:{name}")
}

/// The variables store. Cheap to clone; reads the file on every call, so a change made by the Preferences
/// page or `graft vars` applies to the next request without a restart.
#[derive(Clone)]
pub struct Variables {
    path: PathBuf,
    secrets: Arc<dyn SecretStore>,
    lock: Arc<Mutex<()>>,
}

impl std::fmt::Debug for Variables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Variables({})", self.path.display())
    }
}

impl Variables {
    pub fn new(path: PathBuf, secrets: Arc<dyn SecretStore>) -> Self {
        Self {
            path,
            secrets,
            lock: Arc::default(),
        }
    }

    /// The app's store: `<data>/variables.toml` and the system keychain.
    pub fn for_config(config: &crate::Config) -> Self {
        Self::new(
            config.data_dir.join("variables.toml"),
            Arc::new(CredentialStore::default()),
        )
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read(&self) -> Result<BTreeMap<String, Entry>, VariableError> {
        match std::fs::read_to_string(&self.path) {
            Ok(text) => toml::from_str(&text)
                .map_err(|e| VariableError::File(format!("{}: {e}", self.path.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(VariableError::File(format!("{}: {e}", self.path.display()))),
        }
    }

    fn write(&self, all: &BTreeMap<String, Entry>) -> Result<(), VariableError> {
        let text = toml::to_string(all).map_err(|e| VariableError::File(e.to_string()))?;
        let text = format!(
            "# Graft variables (Preferences > Variables). Secret values are in the system keychain, not here.\n{text}"
        );
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| VariableError::File(e.to_string()))?;
        }
        graft_types::fs_util::write_atomic_private(&self.path, text.as_bytes())
            .map_err(|e| VariableError::File(format!("{}: {e}", self.path.display())))
    }

    fn check(name: &str) -> Result<(), VariableError> {
        if valid_name(name) {
            Ok(())
        } else {
            Err(VariableError::Name(name.to_owned()))
        }
    }

    fn info(&self, name: &str, e: &Entry) -> VariableInfo {
        VariableInfo {
            name: name.to_owned(),
            secret: e.secret,
            value: (!e.secret).then(|| e.value.clone().unwrap_or_default()),
            send_to: e.send_to.clone(),
            set: !e.secret
                || matches!(self.secrets.get(&account(name)), Ok(Some(v)) if !v.is_empty()),
        }
    }

    /// Every variable, by name. A secret's value is never part of it.
    pub fn list(&self) -> Result<Vec<VariableInfo>, VariableError> {
        Ok(self.read()?.iter().map(|(n, e)| self.info(n, e)).collect())
    }

    pub fn get(&self, name: &str) -> Result<Option<VariableInfo>, VariableError> {
        Ok(self.read()?.get(name).map(|e| self.info(name, e)))
    }

    /// Sets a plain variable (a secret of that name becomes plain and leaves the keychain).
    pub fn set_plain(&self, name: &str, value: &str) -> Result<(), VariableError> {
        Self::check(name)?;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut all = self.read()?;
        if all.get(name).is_some_and(|e| e.secret) {
            self.secrets.delete(&account(name))?;
        }
        all.insert(
            name.to_owned(),
            Entry {
                value: Some(value.to_owned()),
                ..Entry::default()
            },
        );
        self.write(&all)
    }

    /// Sets a secret: `value` goes to the keychain (`None` keeps the saved one and changes only the sites).
    pub fn set_secret(
        &self,
        name: &str,
        value: Option<&str>,
        send_to: &[String],
    ) -> Result<(), VariableError> {
        Self::check(name)?;
        let send_to: Vec<String> = send_to
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if send_to.is_empty() {
            return Err(VariableError::NoSite);
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut all = self.read()?;
        match value {
            Some(v) if !v.is_empty() => self.secrets.set(&account(name), v)?,
            _ => {
                let saved = all.get(name).is_some_and(|e| e.secret)
                    && matches!(self.secrets.get(&account(name))?, Some(v) if !v.is_empty());
                if !saved {
                    return Err(VariableError::NoValue(name.to_owned()));
                }
            }
        }
        all.insert(
            name.to_owned(),
            Entry {
                value: None,
                secret: true,
                send_to,
            },
        );
        self.write(&all)
    }

    /// Removes a variable (and a secret's keychain entry); false when there was none.
    pub fn delete(&self, name: &str) -> Result<bool, VariableError> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut all = self.read()?;
        let Some(e) = all.remove(name) else {
            return Ok(false);
        };
        if e.secret {
            self.secrets.delete(&account(name))?;
        }
        self.write(&all)?;
        Ok(true)
    }

    /// The names of `names` that are not set (no such variable, or a secret without a value), for
    /// "ISEKAI_KEY is not set" before a run.
    pub fn missing(&self, names: &[String]) -> Result<Vec<String>, VariableError> {
        let all = self.read()?;
        Ok(names
            .iter()
            .filter(|n| match all.get(n.as_str()) {
                None => true,
                Some(e) => !self.info(n, e).set,
            })
            .cloned()
            .collect())
    }
}

impl graft_publish::Variables for Variables {
    fn lookup(&self, name: &str) -> Result<Option<graft_publish::VarKind>, String> {
        let all = self.read().map_err(|e| e.to_string())?;
        Ok(all.get(name).map(|e| match e.secret {
            true => graft_publish::VarKind::Secret {
                send_to: e.send_to.clone(),
            },
            false => graft_publish::VarKind::Plain(e.value.clone().unwrap_or_default()),
        }))
    }

    fn secret_value(&self, name: &str) -> Result<Option<String>, String> {
        self.secrets
            .get(&account(name))
            .map_err(|e| format!("{name}: {e}"))
    }
}

/// The variable names a workflow's Variable nodes use (its subgraphs too), sorted, once each.
pub fn names_in_graph(doc: &GraphDoc) -> Vec<String> {
    let nodes = doc
        .nodes
        .values()
        .chain(doc.subgraphs.values().flat_map(|s| s.nodes.values()));
    let mut names: Vec<String> = nodes
        .filter(|n| {
            let ty = n.ty.to_string();
            ty.starts_with("graft.std@") && ty.ends_with("/Variable")
        })
        .filter_map(
            |n| match n.inputs.get(&graft_types::PortName::new("name"))? {
                graft_graph::Input::Const { value } => value.as_str().map(|s| s.trim().to_owned()),
                _ => None,
            },
        )
        .filter(|s| !s.is_empty())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The `NAME=value` lines of a `.env` file: `export`, quotes and comments as shells write them; lines that are
/// not an assignment are left out.
pub fn parse_env(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map_or(line, str::trim_start);
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim();
        if !valid_name(name) {
            continue;
        }
        let value = value.trim();
        let value = match value.chars().next() {
            Some(q @ ('"' | '\'')) => match value[1..].find(q) {
                Some(end) => {
                    let inner = &value[1..=end];
                    if q == '"' {
                        inner.replace("\\n", "\n").replace("\\\"", "\"")
                    } else {
                        inner.to_owned()
                    }
                }
                None => value.to_owned(),
            },
            _ => value
                .split_once(" #")
                .map_or(value, |(v, _)| v)
                .trim()
                .to_owned(),
        };
        out.push((name.to_owned(), value));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_publish::Variables as _;

    fn store(tag: &str) -> (Variables, Arc<MemorySecrets>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("graft-vars-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let secrets = Arc::new(MemorySecrets::default());
        (
            Variables::new(dir.join("variables.toml"), secrets.clone()),
            secrets,
            dir,
        )
    }

    #[test]
    fn plain_values_in_the_file_secrets_only_in_the_keychain() {
        let (v, secrets, dir) = store("split");
        v.set_plain("ISEKAI_URL", "https://isekai.example.com")
            .unwrap();
        v.set_secret(
            "ISEKAI_KEY",
            Some("isk_live_abcdef0123"),
            &["isekai.example.com".into()],
        )
        .unwrap();
        let file = std::fs::read_to_string(v.path()).unwrap();
        assert!(file.contains("https://isekai.example.com") && file.contains("ISEKAI_KEY"));
        assert!(
            !file.contains("isk_live_abcdef0123"),
            "a secret value is in the file"
        );
        assert_eq!(
            secrets.get("variable:ISEKAI_KEY").unwrap().as_deref(),
            Some("isk_live_abcdef0123")
        );
        let list = v.list().unwrap();
        assert_eq!(list.len(), 2);
        let key = list.iter().find(|i| i.name == "ISEKAI_KEY").unwrap();
        assert!(key.secret && key.set && key.value.is_none());
        assert_eq!(key.send_to, vec!["isekai.example.com".to_owned()]);
        assert!(!serde_json::to_string(&list).unwrap().contains("isk_live"));
        // What MCP's list_variables gives: names and kinds, no value at all.
        let names: Vec<VariableName> = list.iter().map(VariableName::from).collect();
        let shown = serde_json::to_string(&names).unwrap();
        assert!(shown.contains("ISEKAI_URL") && shown.contains("ISEKAI_KEY"));
        assert!(!shown.contains("isekai.example.com") && !shown.contains("isk_live"));
        // What the nodes see.
        assert_eq!(
            v.lookup("ISEKAI_URL").unwrap(),
            Some(graft_publish::VarKind::Plain(
                "https://isekai.example.com".into()
            ))
        );
        assert_eq!(
            v.secret_value("ISEKAI_KEY").unwrap().as_deref(),
            Some("isk_live_abcdef0123")
        );
        assert_eq!(v.lookup("NOPE").unwrap(), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn replacing_sites_kind_and_deleting() {
        let (v, secrets, dir) = store("replace");
        assert!(matches!(
            v.set_secret("K", Some("s3cret-value"), &[]),
            Err(VariableError::NoSite)
        ));
        assert!(matches!(
            v.set_secret("K", None, &["a.example".into()]),
            Err(VariableError::NoValue(_))
        ));
        v.set_secret("K", Some("s3cret-value"), &["a.example".into()])
            .unwrap();
        // New sites, same saved value.
        v.set_secret("K", None, &["b.example".into(), " ".into()])
            .unwrap();
        assert_eq!(
            v.get("K").unwrap().unwrap().send_to,
            vec!["b.example".to_owned()]
        );
        assert_eq!(
            secrets.get("variable:K").unwrap().as_deref(),
            Some("s3cret-value")
        );
        // A secret made plain leaves the keychain.
        v.set_plain("K", "visible").unwrap();
        assert_eq!(secrets.get("variable:K").unwrap(), None);
        v.set_secret("K", Some("again-secret"), &["b.example".into()])
            .unwrap();
        assert!(v.delete("K").unwrap());
        assert!(!v.delete("K").unwrap());
        assert_eq!(secrets.get("variable:K").unwrap(), None);
        assert!(matches!(
            v.set_plain("1BAD", "x"),
            Err(VariableError::Name(_))
        ));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_names_and_graph_names() {
        let (v, secrets, dir) = store("missing");
        v.set_plain("URL", "x").unwrap();
        v.set_secret("KEY", Some("value-1"), &["h".into()]).unwrap();
        secrets.delete("variable:KEY").unwrap();
        let names: Vec<String> = ["URL", "KEY", "OTHER"].map(String::from).to_vec();
        assert_eq!(
            v.missing(&names).unwrap(),
            vec!["KEY".to_owned(), "OTHER".to_owned()]
        );
        assert!(!v.get("KEY").unwrap().unwrap().set);
        let doc = GraphDoc::load(
            &serde_json::json!({
                "format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-000000000157",
                "nodes": {
                    "a": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_KEY"}}},
                    "b": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_URL"}}},
                    "c": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_KEY"}}},
                    "d": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "NOT_A_VARIABLE"}}}
                }
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            names_in_graph(&doc),
            vec!["ISEKAI_KEY".to_owned(), "ISEKAI_URL".to_owned()]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn env_files() {
        let text = "# keys\nexport ISEKAI_URL=https://isekai.example.com\nISEKAI_KEY=\"isk_1 #2\"\nR2_ACCESS_KEY='abc' \nEMPTY=\nnot a line\n1X=bad\nPLAIN=value # comment\n";
        assert_eq!(
            parse_env(text),
            vec![
                (
                    "ISEKAI_URL".to_owned(),
                    "https://isekai.example.com".to_owned()
                ),
                ("ISEKAI_KEY".to_owned(), "isk_1 #2".to_owned()),
                ("R2_ACCESS_KEY".to_owned(), "abc".to_owned()),
                ("EMPTY".to_owned(), String::new()),
                ("PLAIN".to_owned(), "value".to_owned()),
            ]
        );
    }
}
