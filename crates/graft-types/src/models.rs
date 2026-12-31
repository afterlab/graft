//! Models a plugin declares (`PluginManifest.models`): what Graft may download for the user, with the
//! size, sha256 and source of every file, the licence and whether the source is gated. Plain data and
//! checks; the download itself lives in `graft-registry` (`models::download`).

use crate::{ArchId, ModelKind, Sha256};
use serde::{Deserialize, Serialize};

/// One downloadable model: a folder (a Hugging Face or diffusers-style repo) or a single file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeclaredModel {
    /// Unique within the plugin: `[a-z0-9][a-z0-9._-]*` (`graft models download <plugin> <id>`).
    pub id: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// The kind the model gets in the registry (the `ModelFile<kind>` / `ModelDir<kind>` ports that
    /// take it); also the first folder under Graft's model folder it is installed into.
    pub kind: ModelKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchId>,
    /// Other kinds the same file is (a checkpoint that holds its VAE: `vae`): one download fills their inputs too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<ModelKind>,
    /// Models of the same plugin, by id, without which this one does not run: files of its kind are installed beside it.
    /// Whoever prepares a workflow for this one fetches them with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub needs: Vec<String>,
    /// A folder (`ModelDir`) rather than one file (`ModelFile`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folder: bool,
    /// Needed by the plugin's nodes (`true`) or only recommended.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub required: bool,
    pub source: ModelDownloadSource,
    /// Every file, with its size and sha256 (checked after the download). For a folder the paths are
    /// relative to it; a single-file model has exactly one, which may sit in a folder of its repo: it is
    /// fetched from that path and installed by its file name.
    pub files: Vec<DeclaredFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<LicenseInfo>,
    /// The source requires accepting terms (and a Hugging Face token) before it serves the files.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelDownloadSource {
    /// `https://huggingface.co/<repo>/resolve/<revision>/<path>`. `revision` should be a commit, so the
    /// hashes stay true; `patterns` documents which repo files were taken (every file matches one).
    HuggingFace {
        repo: String,
        revision: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        patterns: Vec<String>,
    },
    /// Plain HTTPS URLs, one per file (`DeclaredFile.url`).
    Url {},
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeclaredFile {
    /// Relative path with `/` separators (inside the folder, or inside the repo for a single file).
    pub path: String,
    pub size: u64,
    pub sha256: Sha256,
    /// The file's URL (required for `Url` sources; overrides the Hugging Face URL otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LicenseInfo {
    /// SPDX id or name: `apache-2.0`, `openrail++`, `other`.
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// What the user agrees to (shown with the consent prompt).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// What it allows, in one plain sentence, the same for every model under it (added in 0.1.5; see [`Self::sentence`]).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plain: String,
    /// The class of that sentence, for a filter or a mark (added in 0.1.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terms: Option<LicenseTerms>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LicenseTerms {
    /// Use it for anything.
    Free,
    /// No commercial use of the model.
    NonCommercial,
    /// Commercial use has conditions; also a class this Graft does not know.
    #[serde(other)]
    Limits,
}

impl LicenseTerms {
    /// The stricter of the two.
    pub fn and(self, other: Self) -> Self {
        let rank = |t| {
            [Self::Free, Self::Limits, Self::NonCommercial]
                .iter()
                .position(|x| *x == t)
        };
        if rank(other) > rank(self) {
            other
        } else {
            self
        }
    }
}

impl LicenseInfo {
    /// What the licence allows in plain words, also for a plugin that does not say.
    pub fn sentence(&self) -> &str {
        match (self.plain.as_str(), self.note.as_str()) {
            ("", "") => "Read the licence before commercial use",
            ("", note) => note,
            (plain, _) => plain,
        }
    }
}

impl DeclaredModel {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Where the model is installed, relative to Graft's model folder (`/` separators):
    /// `<kind>/<plugin>/<id>` for a folder, `<kind>/<plugin>/<file>` for a single file. It is also the
    /// registry name a graph refers to it by.
    pub fn install_name(&self, plugin: &str) -> String {
        match (self.folder, self.files.first()) {
            (false, Some(f)) => {
                let name = f.path.rsplit('/').next().unwrap_or(&f.path);
                format!("{}/{plugin}/{name}", self.kind)
            }
            _ => format!("{}/{plugin}/{}", self.kind, self.id),
        }
    }

    /// The URL of one file.
    pub fn url_of(&self, file: &DeclaredFile) -> Option<String> {
        if let Some(u) = &file.url {
            return Some(u.clone());
        }
        match &self.source {
            ModelDownloadSource::HuggingFace { repo, revision, .. } => {
                let path: Vec<String> = file.path.split('/').map(url_part).collect();
                Some(format!(
                    "https://huggingface.co/{repo}/resolve/{}/{}",
                    url_part(revision),
                    path.join("/")
                ))
            }
            ModelDownloadSource::Url {} => None,
        }
    }

    /// Where the files come from, for the consent prompt: `huggingface.co/<repo>@<revision>` or the
    /// URL hosts.
    pub fn source_label(&self) -> String {
        match &self.source {
            ModelDownloadSource::HuggingFace { repo, revision, .. } => format!(
                "huggingface.co/{repo}@{}",
                &revision[..revision.len().min(12)]
            ),
            ModelDownloadSource::Url {} => {
                let mut hosts: Vec<&str> = self
                    .files
                    .iter()
                    .filter_map(|f| f.url.as_deref())
                    .map(host_of)
                    .collect();
                hosts.sort();
                hosts.dedup();
                hosts.join(", ")
            }
        }
    }

    /// A page the user can open for the source and its terms.
    pub fn source_page(&self) -> Option<String> {
        match &self.source {
            ModelDownloadSource::HuggingFace { repo, .. } => {
                Some(format!("https://huggingface.co/{repo}"))
            }
            ModelDownloadSource::Url {} => {
                let url = self.files.iter().find_map(|f| f.url.as_deref())?;
                let rest = url.strip_prefix("https://huggingface.co/")?;
                let (repo, _) = rest.split_once("/resolve/")?;
                Some(format!("https://huggingface.co/{repo}"))
            }
        }
    }

    /// Every problem of the declaration; empty when it can be downloaded.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let id_ok = self
            .id
            .starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
            && self.id.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
            })
            && self.id.len() <= 96;
        if !id_ok {
            out.push(format!(
                "model id {:?} must be lower-case letters, digits, '.', '_' or '-'",
                self.id
            ));
        }
        if !crate::ArchId::is_valid(self.kind.as_str()) {
            out.push(format!(
                "model {}: kind {:?} must be lower-case parts joined by dots",
                self.id, self.kind
            ));
        }
        if self.files.is_empty() {
            out.push(format!("model {}: no files", self.id));
        }
        if !self.folder && self.files.len() > 1 {
            out.push(format!(
                "model {}: a single-file model lists {} files (set folder = true)",
                self.id,
                self.files.len()
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for f in &self.files {
            if !portable(&f.path) {
                out.push(format!("model {}: file path {:?} must be relative, with '/' separators and no '..' or hidden parts", self.id, f.path));
            }
            if !seen.insert(f.path.to_ascii_lowercase()) {
                out.push(format!(
                    "model {}: file {:?} is listed twice",
                    self.id, f.path
                ));
            }
            let sha = f.sha256.as_str();
            if sha.len() != 64
                || !sha
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                out.push(format!(
                    "model {}: file {:?} needs a lower-case hex sha256",
                    self.id, f.path
                ));
            }
            match self.url_of(f) {
                Some(u) if u.starts_with("https://") => {}
                Some(u) => out.push(format!("model {}: {u:?} is not an https URL", self.id)),
                None => out.push(format!("model {}: file {:?} has no URL", self.id, f.path)),
            }
        }
        if let ModelDownloadSource::HuggingFace {
            repo,
            revision,
            patterns,
        } = &self.source
        {
            let parts: Vec<&str> = repo.split('/').collect();
            if parts.len() != 2
                || parts.iter().any(|p| {
                    p.is_empty()
                        || !p
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                })
            {
                out.push(format!(
                    "model {}: Hugging Face repo {repo:?} must be owner/name",
                    self.id
                ));
            }
            if revision.is_empty()
                || revision.contains(['/', '\\', ' ']) && !revision.starts_with("refs/")
            {
                out.push(format!(
                    "model {}: revision {revision:?} is not a commit, tag or branch",
                    self.id
                ));
            }
            for f in self.files.iter().filter(|_| !patterns.is_empty()) {
                if !patterns.iter().any(|p| glob_match(p, &f.path)) {
                    out.push(format!(
                        "model {}: file {:?} matches none of the patterns",
                        self.id, f.path
                    ));
                }
            }
        }
        out
    }
}

/// `*` matches within one path part, `**` across parts, `?` one character.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    fn go(p: &[u8], t: &[u8]) -> bool {
        match p.split_first() {
            None => t.is_empty(),
            Some((b'*', rest)) if rest.first() == Some(&b'*') => {
                let rest = &rest[1..];
                let rest = rest.strip_prefix(b"/").unwrap_or(rest);
                (0..=t.len()).any(|i| go(rest, &t[i..]))
            }
            Some((b'*', rest)) => (0..=t.len())
                .take_while(|&i| i == 0 || t[i - 1] != b'/')
                .any(|i| go(rest, &t[i..])),
            Some((b'?', rest)) => t.first().is_some_and(|&c| c != b'/') && go(rest, &t[1..]),
            Some((c, rest)) => t.first() == Some(c) && go(rest, &t[1..]),
        }
    }
    go(pattern.as_bytes(), text.as_bytes())
}

fn portable(path: &str) -> bool {
    crate::FileRef::is_portable(path) && path.split('/').all(|p| !p.starts_with('.'))
}

fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    rest.split(['/', '?', '#']).next().unwrap_or(rest)
}

/// Percent-encodes what a URL path part may not hold.
fn url_part(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_file(path: &str) -> DeclaredModel {
        serde_json::from_value(serde_json::json!({
            "id": "encoder", "title": "Encoder", "kind": "text_encoder",
            "source": {"type": "hugging_face", "repo": "owner/name", "revision": "c0"},
            "files": [{"path": path, "size": 3, "sha256": "a".repeat(64)}]
        }))
        .expect("a declaration")
    }

    #[test]
    fn a_single_file_may_sit_in_a_folder_of_its_repo() {
        let m = one_file("split_files/text_encoders/te.safetensors");
        assert_eq!(m.problems(), Vec::<String>::new());
        assert_eq!(
            m.url_of(&m.files[0]).as_deref(),
            Some(
                "https://huggingface.co/owner/name/resolve/c0/split_files/text_encoders/te.safetensors"
            )
        );
        assert_eq!(
            m.install_name("graft.core"),
            "text_encoder/graft.core/te.safetensors"
        );
    }

    /// A plugin's own kind starts with its name, as `graft check` asks (`acme_thing.lora`).
    #[test]
    fn a_kind_may_have_parts() {
        let mut m = one_file("te.safetensors");
        for (kind, fine) in [
            ("acme_thing.lora", true),
            ("acme.", false),
            ("Acme.lora", false),
        ] {
            m.kind = kind.into();
            assert_eq!(m.problems().is_empty(), fine, "{kind}");
        }
    }

    #[test]
    fn a_path_that_leaves_its_folder_is_refused() {
        for path in [
            "../te.safetensors",
            "a/../../te.safetensors",
            "/etc/te.safetensors",
            "C:/te.safetensors",
            "a\\te.safetensors",
            "a//te.safetensors",
            "a/./te.safetensors",
            ".hidden/te.safetensors",
            "a/",
            "",
        ] {
            for folder in [false, true] {
                let mut m = one_file(path);
                m.folder = folder;
                assert!(!m.problems().is_empty(), "{path:?}, folder {folder}");
            }
        }
    }
}
