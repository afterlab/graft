//! What a name of the table means here: its files on this computer, its words, or why it cannot be used.

use crate::Ctx;
use graft_graph::{AssetFileUse, AssetNote, NamedAsset};
use graft_types::*;
use std::path::PathBuf;
use std::sync::Arc;

/// An asset of the workflow's table.
pub(crate) struct Found {
    pub name: String,
    pub binding: AssetBinding,
    pub called: String,
    pub description: String,
    pub files: Vec<FoundFile>,
    pub loras: Vec<AssetLora>,
    /// It is not on this computer, and the workflow does not bring it along.
    pub missing: Option<Problem>,
    pub newer: Option<u32>,
    pub now_called: Option<String>,
    pub from_workflow: bool,
}

pub(crate) struct FoundFile {
    pub label: String,
    pub kind: FileKind,
    pub sha256: Sha256,
    pub path: Result<PathBuf, Problem>,
    pub has_sound: Option<bool>,
    /// What is said in it.
    pub said: Option<String>,
}

/// Why something cannot be used, with its code.
#[derive(Clone, Debug)]
pub(crate) struct Problem {
    pub code: &'static str,
    pub message: String,
}

impl Problem {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn note(&self, stops: bool) -> AssetNote {
        AssetNote {
            code: self.code.to_owned(),
            message: self.message.clone(),
            stops,
        }
    }
}

/// The asset a name of the table means; found once per compile.
pub(crate) fn find(cx: &Ctx<'_>, name: &str) -> Option<Arc<Found>> {
    let (name, binding) = graft_graph::assets::entry(&cx.doc.assets, name)?;
    if let Some(found) = cx.found.borrow().get(name) {
        return Some(found.clone());
    }
    let found = Arc::new(look(cx, name, binding));
    cx.found.borrow_mut().insert(name.clone(), found.clone());
    Some(found)
}

fn look(cx: &Ctx<'_>, name: &str, binding: &AssetBinding) -> Found {
    let asset = cx.assets.get(&binding.id);
    let version = asset.as_ref().and_then(|a| a.version_no(binding.version));
    // Each file by its content, from any version: an earlier one may have been removed.
    let known = |sha: &Sha256| {
        let versions = asset.iter().flat_map(|a| &a.versions);
        versions.flat_map(|v| &v.files).find(|f| f.sha256 == *sha)
    };
    let files: Vec<FoundFile> = binding
        .files
        .iter()
        .map(|b| {
            let of_library = known(&b.sha256);
            let path = match (of_library.map(|f| (f, cx.assets.state(f))), &b.path) {
                (Some((_, FileState::Ready { path })), _) => {
                    cx.opts.files.of_library(&path);
                    Ok(path)
                }
                (_, Some(path)) => Ok(cx.opts.files.path_of(&FileRef {
                    path: path.clone(),
                    sha256: None,
                })),
                (Some((f, FileState::Changed { .. })), _) => Err(Problem::new(
                    "asset.changed",
                    format!("@{name}: the file of {} ({}) was changed outside Graft. Take it as a new version in Assets, or put the old file back", b.label, f.name),
                )),
                (Some((f, FileState::Gone { .. })), _) => Err(Problem::new(
                    "asset.file_gone",
                    format!("@{name}: the file of {} ({}) is not where it was. Find it in Assets, or take it out of the asset", b.label, f.name),
                )),
                (None, None) => Err(Problem::new(
                    "asset.file_gone",
                    format!("@{name}: the file of {} is not on this PC. Import the asset, or choose another one", b.label),
                )),
            };
            FoundFile {
                label: b.label.clone(),
                kind: b.kind,
                sha256: b.sha256.clone(),
                has_sound: of_library.and_then(|f| f.has_sound),
                said: of_library
                    .and_then(|f| f.said.clone())
                    .or_else(|| Some(b.extra.get("said")?.as_str()?.to_owned()))
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty()),
                path,
            }
        })
        .collect();
    let brought = binding.files.iter().any(|f| f.path.is_some()) || binding.called.is_some();
    let missing = (asset.is_none() && !brought).then(|| {
        Problem::new(
            "asset.missing",
            format!("@{name} is not on this PC. Import it in Assets, choose another asset, or write it as plain words"),
        )
    });
    let words = version.or_else(|| asset.as_ref().and_then(Asset::now));
    let called = words.map(|v| v.called.clone()).or(binding.called.clone());
    let called = called.unwrap_or_default().trim().to_owned();
    let default = binding.kind.default_called().unwrap_or_default();
    Found {
        name: name.to_owned(),
        called: if called.is_empty() {
            default.to_owned()
        } else {
            called
        },
        description: (words
            .map(|v| v.description.clone())
            .or(binding.description.clone()))
        .unwrap_or_default()
        .trim()
        .to_owned(),
        loras: version.map_or(binding.loras.clone(), |v| v.loras.clone()),
        newer: asset
            .as_ref()
            .map(|a| a.current)
            .filter(|n| *n > binding.version),
        now_called: asset.as_ref().map(|a| a.name.clone()).filter(|n| n != name),
        from_workflow: asset.is_none() && brought,
        binding: binding.clone(),
        files,
        missing,
    }
}

impl Found {
    /// The file with this label; empty: the first of the kind (of any kind without one).
    pub fn file(&self, label: &str, kind: Option<FileKind>) -> Option<&FoundFile> {
        let key = asset_names::name_key(label.trim());
        self.files
            .iter()
            .filter(|f| kind.is_none_or(|k| f.kind == k))
            .find(|f| key.is_empty() || asset_names::name_key(&f.label) == key)
    }

    /// The name as it is spoken: `mira_lee` is Mira lee.
    pub fn spoken(&self) -> String {
        let name = self.name.replace('_', " ");
        let mut chars = name.chars();
        chars
            .next()
            .map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
    }

    /// The words of its text files.
    pub fn text(&self) -> Result<String, Problem> {
        let texts = self.files.iter().filter(|f| f.kind == FileKind::Text);
        let all: Result<Vec<String>, Problem> = texts.map(|f| self.text_of(f)).collect();
        Ok(all?.join("\n"))
    }

    pub fn text_of(&self, file: &FoundFile) -> Result<String, Problem> {
        let path = file.path.clone()?;
        let text = std::fs::read_to_string(&path).map_err(|e| {
            Problem::new(
                "asset.file_gone",
                format!(
                    "@{}: the text {} cannot be read ({e})",
                    self.name, file.label
                ),
            )
        })?;
        Ok(text.trim_start_matches('\u{feff}').trim().to_owned())
    }

    pub fn is_text(&self) -> bool {
        !self.files.is_empty() && self.files.iter().all(|f| f.kind == FileKind::Text)
    }

    /// For the report, with nothing used yet.
    pub fn named(&self) -> NamedAsset {
        let file = |f: &FoundFile| AssetFileUse {
            label: f.label.clone(),
            kind: f.kind,
            sha256: f.sha256.clone(),
            used: false,
            sent_as: None,
        };
        NamedAsset {
            name: self.name.clone(),
            id: self.binding.id.clone(),
            version: self.binding.version,
            kind: self.binding.kind,
            files: self.files.iter().map(file).collect(),
            loras: Vec::new(),
            newer: self.newer,
            now_called: self.now_called.clone(),
            from_workflow: self.from_workflow,
        }
    }
}
