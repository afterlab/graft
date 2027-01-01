//! Looking at results: which ones an agent names, and what made them (contract: core-api.md §12). Added in 0.1.6.

use graft_engine::{JobId, OutputRecord};
use graft_graph::{EditOp, Origin};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fmt, path::PathBuf, str::FromStr};

/// How many results are looked at together.
pub const MOST_RESULTS: usize = 9;

/// A result as an agent names it: `output:1` (the newest), a job, `job/node`, `job/node:port`, or the path of a file.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(try_from = "String", into = "String")]
#[schemars(with = "String")]
pub enum ResultRef {
    /// Counted from 1: the newest run first, and of a run what it saved before its previews.
    Newest(usize),
    Job {
        job: JobId,
        /// The path of a node, also inside a subgraph.
        node: Option<String>,
        port: Option<String>,
    },
    Path(PathBuf),
}

impl FromStr for ResultRef {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if let Some(n) = s.strip_prefix("output:") {
            return match n.parse() {
                Ok(n) if n > 0 => Ok(Self::Newest(n)),
                _ => Err(format!("{s:?}: results are counted from output:1")),
            };
        }
        let path = PathBuf::from(s);
        if path.is_absolute() {
            return Ok(Self::Path(path));
        }
        let (job, node) = match s.split_once('/') {
            Some((job, node)) => (job, Some(node)),
            None => (s, None),
        };
        let (node, port) = match node.and_then(|n| n.rsplit_once(':')) {
            Some((node, port)) => (Some(node), Some(port)),
            None => (node, None),
        };
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
        let empty = |part: Option<&str>| part.is_some_and(str::is_empty);
        if job.is_empty() || !job.chars().all(plain) || empty(node) || empty(port) {
            return Err(format!(
                "{s:?} names no result: give output:1 (the newest), a job, job/node, job/node:port or an absolute path"
            ));
        }
        Ok(Self::Job {
            job: JobId(job.to_owned()),
            node: node.map(str::to_owned),
            port: port.map(str::to_owned),
        })
    }
}

impl TryFrom<String> for ResultRef {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<ResultRef> for String {
    fn from(r: ResultRef) -> Self {
        r.to_string()
    }
}

impl fmt::Display for ResultRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Newest(n) => write!(f, "output:{n}"),
            Self::Path(path) => write!(f, "{}", path.display()),
            Self::Job { job, node, port } => {
                f.write_str(&job.0)?;
                if let Some(node) = node {
                    write!(f, "/{node}")?;
                }
                if let Some(port) = port {
                    write!(f, ":{port}")?;
                }
                Ok(())
            }
        }
    }
}

/// What [`crate::EngineApi::find_results`] looks for. A name that fits nothing refuses all of them.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResultFind {
    pub of: Vec<ResultRef>,
    /// Also the facts that only `details` shows.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub details: bool,
    pub origin: Origin,
}

/// A result of this session, or a saved output Graft knows.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FoundResult {
    /// The name it was asked for by; a job or a node may have several results.
    pub of: ResultRef,
    pub output: OutputRecord,
    /// The agent whose run made it. None: a run of the user's, or nobody knows any more.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    /// None: its record is gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made: Option<ResultFacts>,
}

/// What made a result, from the record of its run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResultFacts {
    /// The title of the workflow.
    pub workflow: String,
    /// RFC 3339, UTC.
    pub created: String,
    pub run_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompts: Vec<PromptFact>,
    /// By the path of the node.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub seeds: BTreeMap<String, u64>,
    /// Their names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// What the run was given in place of the values of the workflow, by `node:port`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, Value>,
    /// The edits that give the workflow these values and the seeds of this result, fixed: the next run makes it again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub take_over: Vec<EditOp>,
    /// What of them no edit can give, each in a sentence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_taken: Vec<String>,
    /// With `details`: every value that is not the default, by `node:port`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, Value>,
    /// With `details`: how long each node ran, in milliseconds.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_ms: BTreeMap<String, u64>,
    /// With `details`: the nodes whose result was there already.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cached: Vec<String>,
    /// With `details`: the files it was made from that are results themselves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<SourceResult>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PromptFact {
    pub node: String,
    pub port: String,
    pub text: String,
}

/// A result another one was made from, one step back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SourceResult {
    pub path: PathBuf,
    /// The input that reads it.
    pub node: String,
    pub port: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_way_to_name_a_result_comes_back_as_it_was() {
        let job = |node: Option<&str>, port: Option<&str>| ResultRef::Job {
            job: JobId("j01ab".into()),
            node: node.map(str::to_owned),
            port: port.map(str::to_owned),
        };
        let file = std::env::temp_dir().join("a b/fox: one.png");
        let file = file.to_str().unwrap();
        for (text, is) in [
            ("output:2", ResultRef::Newest(2)),
            ("j01ab", job(None, None)),
            ("j01ab/save", job(Some("save"), None)),
            ("j01ab/save:images", job(Some("save"), Some("images"))),
            (
                "j01ab/up/save[3]:images",
                job(Some("up/save[3]"), Some("images")),
            ),
            (file, ResultRef::Path(file.into())),
        ] {
            assert_eq!(text.parse(), Ok(is.clone()), "{text}");
            assert_eq!(is.to_string(), text);
            let json = serde_json::to_value(&is).unwrap();
            assert_eq!(json, text);
            assert_eq!(serde_json::from_value::<ResultRef>(json).unwrap(), is);
        }
        for wrong in [
            "", "output:0", "output:x", "j1/", "j1/a:", "../a.png", "a b",
        ] {
            assert!(wrong.parse::<ResultRef>().is_err(), "{wrong}");
        }
    }
}
