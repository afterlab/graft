//! The starter-model list (`starters.toml`, embedded): per family, the files a fresh install needs to
//! make a first image, pinned to a commit with size and sha256.

use super::{Host, NetworkSettings, ResolvedFile, ResolvedModel, safe_name};
use graft_types::LicenseInfo;
use serde::Deserialize;
use std::sync::OnceLock;

const DATA: &str = include_str!("starters.toml");

#[derive(Clone, Debug, Deserialize)]
pub struct Starter {
    pub id: String,
    /// The family's display name (`SD 1.5`, `Z-Image`).
    pub family: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub license: Option<LicenseInfo>,
    #[serde(rename = "file")]
    pub files: Vec<StarterFile>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct StarterFile {
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub folder: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Deserialize)]
struct List {
    starter: Vec<Starter>,
}

/// Every starter, in the file's order.
pub fn starters() -> &'static [Starter] {
    static LIST: OnceLock<Vec<Starter>> = OnceLock::new();
    LIST.get_or_init(|| match toml::from_str::<List>(DATA) {
        Ok(l) => l.starter,
        Err(e) => {
            tracing::error!("the built-in starter list does not parse: {e}");
            Vec::new()
        }
    })
}

impl Starter {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// The starter as a model to install, its links on the configured Hugging Face endpoint.
    pub fn resolved(&self, net: &NetworkSettings) -> ResolvedModel {
        let ep = net.hf_endpoint();
        let files = self
            .files
            .iter()
            .map(|f| ResolvedFile {
                name: safe_name(&f.path).unwrap_or_else(|| f.path.clone()),
                folder: f.folder.clone(),
                size: f.size,
                sha256: Some(f.sha256.clone()),
                url: format!("{ep}/{}/resolve/{}/{}", f.repo, f.revision, f.path),
                origin: Some(graft_types::ModelSource::HuggingFace {
                    repo: f.repo.clone(),
                    file: f.path.clone(),
                    revision: Some(f.revision.clone()),
                }),
            })
            .collect();
        let mut repos: Vec<&str> = self.files.iter().map(|f| f.repo.as_str()).collect();
        repos.dedup();
        ResolvedModel {
            key: format!("starter:{}", self.id),
            title: self.title.clone(),
            host: Host::HuggingFace,
            source: repos
                .iter()
                .map(|r| format!("huggingface.co/{r}"))
                .collect::<Vec<_>>()
                .join(", "),
            page: self
                .files
                .first()
                .map(|f| format!("https://huggingface.co/{}", f.repo)),
            license: self.license.clone(),
            gated: false,
            files,
        }
    }
}
