//! The models on this PC as something to manage (`docs/contracts/core-api.md` §8c): which are here, what they take, when
//! a run last used them, which workflows name them, copies with the same content, and what Graft moved to the trash.

use graft_graph::Origin;
use graft_registry::HashState;
use graft_types::Sha256;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

/// Every model file of the model folders, and the models of the library they make up.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InstalledModels {
    /// The installed models of the library. Their files are named by their place in `files`.
    pub models: Vec<InstalledModel>,
    /// Each file (or model folder) once.
    pub files: Vec<InstalledFile>,
    /// Files with the same content, the largest waste first.
    pub same: Vec<SameFiles>,
    /// What all files take. Two names of one file count once.
    pub bytes: u64,
    /// Free on the disk models are downloaded to.
    #[serde(default)]
    pub free_bytes: Option<u64>,
    /// Graft's own folder, where models are downloaded to.
    #[serde(default)]
    pub downloads: PathBuf,
    /// Copies are found once the content of the files is known.
    pub hashing: HashState,
    /// Since when Graft keeps the times of use (milliseconds since 1970).
    pub since_ms: u64,
    /// What Graft moved to the trash and can bring back, the last first.
    #[serde(default)]
    pub trash: Vec<TrashedModels>,
}

/// A model of the library that is here.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InstalledModel {
    /// `plugin/card`.
    pub card: String,
    pub title: String,
    pub maker: String,
    pub section: String,
    /// The labels of the versions that are here.
    pub versions: Vec<String>,
    /// The files that are the model itself.
    pub own: Vec<usize>,
    /// What its workflow needs besides, and its extras.
    pub parts: Vec<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InstalledFile {
    pub path: PathBuf,
    /// The name in `list_models` and in workflows.
    pub name: String,
    /// The model it was declared as, else its file name.
    pub title: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// A model folder with its files, not one file.
    #[serde(default)]
    pub is_folder: bool,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// Plugin and id of the declared model it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared: Option<(String, String)>,
    /// The model folder it lies in.
    pub folder: PathBuf,
    /// Why Graft neither moves nor deletes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<Kept>,
    /// When a run last used it (milliseconds since 1970).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_ms: Option<u64>,
    /// The picture beside it, as Graft and the tools of Civitai keep it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<PathBuf>,
    /// The workflows that name it: open ones as they are in the window, and those of the workflows folder.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub used_by: Vec<ModelUse>,
    /// A run that goes or waits needs it.
    #[serde(default)]
    pub in_run: bool,
}

/// A workflow that names a model.
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct ModelUse {
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The open document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
}

/// Why Graft leaves a file alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Kept {
    /// Its folder is only read, as every folder a person adds unless they said otherwise.
    ReadOnly,
    /// Its folder belongs to ComfyUI too.
    ComfyUi,
    /// It is a link to a file that lies elsewhere.
    Link,
}

impl Kept {
    /// A sentence for the person.
    pub fn why(self) -> &'static str {
        match self {
            Self::ReadOnly => "Graft only reads this folder and never changes it",
            Self::ComfyUi => "This folder is shared with ComfyUI, so Graft never changes it",
            Self::Link => "This is a link to a file in another place, so Graft leaves it alone",
        }
    }
}

/// Files with one content.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SameFiles {
    /// Places in `files`, two at least.
    pub files: Vec<usize>,
    /// Of one of them.
    pub bytes: u64,
}

impl SameFiles {
    /// What is taken without need.
    pub fn wasted(&self) -> u64 {
        self.bytes * (self.files.len() as u64 - 1)
    }
}

/// Models that went to the trash in one step, and come back in one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrashedModels {
    pub id: String,
    pub title: String,
    pub bytes: u64,
    pub at_ms: u64,
    /// Each model with the notes and the picture beside it.
    pub files: Vec<Vec<PathBuf>>,
}

/// What to move to the system's trash.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrashModels {
    pub files: Vec<PathBuf>,
    /// What it is called in the list of the trash; the names of the files when empty.
    #[serde(default)]
    pub title: String,
    /// The app asks by itself where it must; for an agent the engine asks the person.
    pub origin: Origin,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TrashReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moved: Option<TrashedModels>,
    /// Those that stayed, each with the reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stayed: Vec<Stayed>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Stayed {
    pub path: PathBuf,
    pub why: String,
}

impl InstalledModel {
    pub fn files(&self) -> impl Iterator<Item = usize> + '_ {
        self.own.iter().chain(&self.parts).copied()
    }
}

impl InstalledModels {
    /// The files no installed model of the library has.
    pub fn loose(&self) -> Vec<usize> {
        let taken: BTreeSet<usize> = self.models.iter().flat_map(InstalledModel::files).collect();
        (0..self.files.len())
            .filter(|f| !taken.contains(f))
            .collect()
    }

    /// How many files of a model another installed one needs too.
    pub fn shared(&self, model: usize) -> usize {
        let others = || (self.models.iter().enumerate()).filter(|(at, _)| *at != model);
        let needed = |f: usize| others().any(|(_, m)| m.files().any(|o| o == f));
        self.models[model].files().filter(|f| needed(*f)).count()
    }

    /// The files that go when these models and these single files go: not what a model that stays needs, unless the
    /// file itself was chosen, and never what Graft keeps.
    pub fn going(&self, models: &BTreeSet<usize>, files: &BTreeSet<usize>) -> Vec<usize> {
        let stay = self
            .models
            .iter()
            .enumerate()
            .filter(|(at, _)| !models.contains(at));
        let needed: BTreeSet<usize> = stay.flat_map(|(_, m)| m.files()).collect();
        let of_models = models.iter().flat_map(|at| self.models[*at].files());
        let mut out: BTreeSet<usize> = of_models.filter(|f| !needed.contains(f)).collect();
        out.extend(files);
        out.retain(|f| self.files[*f].kept.is_none());
        out.into_iter().collect()
    }

    /// When one of the files was last used.
    pub fn last_used(&self, files: &[usize]) -> Option<u64> {
        files
            .iter()
            .filter_map(|f| self.files[*f].last_used_ms)
            .max()
    }

    /// The workflows that name one of the files, each once.
    pub fn used_by(&self, files: &[usize]) -> Vec<&ModelUse> {
        let all: BTreeSet<&ModelUse> = files.iter().flat_map(|f| &self.files[*f].used_by).collect();
        all.into_iter().collect()
    }

    pub fn size(&self, files: impl IntoIterator<Item = usize>) -> u64 {
        files.into_iter().map(|f| self.files[f].bytes).sum()
    }

    /// Not used for so long, as far as Graft knows: it has to have kept the times for as long itself.
    pub fn unused_since(&self, files: &[usize], before_ms: u64) -> bool {
        self.since_ms <= before_ms && self.last_used(files).is_none_or(|at| at < before_ms)
    }
}

/// The groups of files with one content: `one` tells which names are the same file on the disk, so that a hard link or
/// a folder that is searched twice is no copy.
pub(crate) fn same_files(
    files: &[InstalledFile],
    one: impl Fn(&Path) -> Option<(u64, u64)>,
) -> Vec<SameFiles> {
    let mut groups: HashMap<(&str, u64), Vec<usize>> = HashMap::new();
    for (at, f) in files.iter().enumerate() {
        if let Some(sha) = &f.sha256 {
            groups.entry((sha.as_str(), f.bytes)).or_default().push(at);
        }
    }
    let mut out: Vec<SameFiles> = groups
        .into_iter()
        .filter(|(_, all)| all.len() > 1)
        .filter_map(|((_, bytes), all)| {
            let mut seen = BTreeSet::new();
            let mut all: Vec<usize> = (all.into_iter())
                .filter(|at| one(&files[*at].path).is_none_or(|id| seen.insert(id)))
                .collect();
            all.sort_by(|a, b| files[*a].path.cmp(&files[*b].path));
            (all.len() > 1).then_some(SameFiles { files: all, bytes })
        })
        .collect();
    out.sort_by(|a, b| b.wasted().cmp(&a.wasted()).then(a.files.cmp(&b.files)));
    out
}

/// The files that belong to a model file: the notes, the Civitai info and the picture Graft, A1111 and Forge keep beside
/// it (`<stem>.json`, `<stem>.civitai.info`, `<stem>.metadata.json`, `<stem>.preview.<img>`, `<stem>.<img>`). None when
/// another model has the same stem (`a.safetensors` and `a.ckpt`).
pub fn beside(model: &Path, all: &[PathBuf]) -> Vec<PathBuf> {
    let (Some(dir), Some(stem)) = (model.parent(), model.file_stem().and_then(|s| s.to_str()))
    else {
        return Vec::new();
    };
    let twin = |p: &&PathBuf| {
        *p != model
            && p.parent() == Some(dir)
            && p.file_stem().and_then(|s| s.to_str()) == Some(stem)
    };
    if model.is_dir() || all.iter().any(|p| twin(&p)) {
        return Vec::new();
    }
    const IMG: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
    let mut out = Vec::new();
    for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = f.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(stem).and_then(|r| r.strip_prefix('.')) else {
            continue;
        };
        let rest = rest.to_ascii_lowercase();
        let ours = matches!(rest.as_str(), "json" | "civitai.info" | "metadata.json")
            || IMG.contains(&rest.as_str())
            || (rest.strip_prefix("preview.")).is_some_and(|x| IMG.contains(&x));
        if ours && f.path().is_file() && f.path() != model {
            out.push(f.path());
        }
    }
    out.sort();
    out
}

#[cfg(test)]
#[path = "installed_tests.rs"]
mod tests;
