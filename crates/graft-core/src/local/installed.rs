//! The models on this PC: what is here, who uses it, and the way to the trash and back (`crate::installed` has the words).

use super::LocalEngine;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, EngineEvent, InstalledFile,
    InstalledModel, InstalledModels, Kept, ModelCardInfo, ModelUse, Result, Stayed, TrashModels,
    TrashReport, TrashedModels,
    installed::{beside, same_files},
    trash_bin::{self, Bin},
    util::{io_err, lock, other, short_id, write_atomic},
};
use graft_assets::uses;
use graft_engine::{JobId, JobStatus};
use graft_graph::Origin;
use graft_registry::{ModelEntry, ModelQuery, ModelRoot, download::free_bytes, sidecar};
use graft_types::{
    ModelRef,
    docfile::{canonical, run_title, stem},
    fs_util::size_label,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

/// A use is written down again only when the last one is so old.
const USE_STEP_MS: u64 = 60_000;
/// Entries of the trash list; older ones are only in the system's trash.
const TRASH_KEPT: usize = 100;

fn now_ms() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_millis() as u64)
}

/// The record of uses and of the trash, in the data folder. Another process (the command line) writes the same files, so
/// each change reads them first.
pub(crate) struct Shelf {
    uses: PathBuf,
    trash: PathBuf,
    writes: Mutex<()>,
    bin: Mutex<Bin>,
}

#[derive(Default, Serialize, Deserialize)]
struct UseLog {
    since_ms: u64,
    used: BTreeMap<PathBuf, u64>,
}

/// One step into the trash, with the time the system's trash knows it by.
#[derive(Clone, Serialize, Deserialize)]
struct Thrown {
    since: i64,
    #[serde(flatten)]
    models: TrashedModels,
}

fn read_json<T: Default + for<'de> Deserialize<'de>>(path: &Path) -> T {
    let bytes = std::fs::read(path).ok();
    let read = bytes.and_then(|b| serde_json::from_slice(&b).ok());
    read.unwrap_or_default()
}

fn write_json(path: &Path, value: &impl Serialize) {
    let done = serde_json::to_vec_pretty(value).map_err(std::io::Error::other);
    if let Err(e) = done.and_then(|bytes| write_atomic(path, &bytes)) {
        tracing::warn!("{}: {e}", path.display());
    }
}

impl Shelf {
    pub fn new(data: &Path) -> Self {
        let shelf = Self {
            uses: data.join("model-use.json"),
            trash: data.join("model-trash.json"),
            writes: Mutex::default(),
            bin: Mutex::default(),
        };
        if !shelf.uses.exists() {
            let log = UseLog {
                since_ms: now_ms(),
                ..UseLog::default()
            };
            write_json(&shelf.uses, &log);
        }
        shelf
    }

    fn use_log(&self) -> UseLog {
        let mut log: UseLog = read_json(&self.uses);
        if log.since_ms == 0 {
            log.since_ms = now_ms();
        }
        log
    }

    /// These files are in use now.
    fn mark(&self, paths: &BTreeSet<PathBuf>) {
        let _one = lock(&self.writes);
        let (mut log, now) = (self.use_log(), now_ms());
        let old = |at: Option<&u64>| at.is_none_or(|at| at + USE_STEP_MS < now);
        let new: Vec<&PathBuf> = paths.iter().filter(|p| old(log.used.get(*p))).collect();
        if new.is_empty() {
            return;
        }
        log.used.extend(new.into_iter().map(|p| (p.clone(), now)));
        write_json(&self.uses, &log);
    }

    fn change_trash<T>(&self, f: impl FnOnce(&mut Vec<Thrown>) -> T) -> T {
        let _one = lock(&self.writes);
        let mut all: Vec<Thrown> = read_json(&self.trash);
        let before = all.len();
        let told = f(&mut all);
        if all.len() != before {
            let extra = all.len().saturating_sub(TRASH_KEPT);
            all.drain(..extra);
            write_json(&self.trash, &all);
        }
        told
    }

    /// What can still be brought back, the last first. The rest is forgotten.
    fn in_trash(&self) -> Vec<TrashedModels> {
        let all: Vec<Thrown> = read_json(&self.trash);
        let first: Vec<(&Path, i64)> = (all.iter())
            .map(|t| {
                let file = t.models.files.first().and_then(|f| f.first());
                (file.map_or(Path::new(""), PathBuf::as_path), t.since)
            })
            .collect();
        let here = lock(&self.bin).clone().holds(&first);
        let gone: HashSet<&str> = (all.iter().zip(&here))
            .filter(|(_, here)| !**here)
            .map(|(t, _)| t.models.id.as_str())
            .collect();
        if !gone.is_empty() {
            self.change_trash(|all| all.retain(|t| !gone.contains(t.models.id.as_str())));
        }
        let left = all.iter().filter(|t| !gone.contains(t.models.id.as_str()));
        left.rev().map(|t| t.models.clone()).collect()
    }
}

/// The folder belongs to a ComfyUI too: its program, its custom nodes or the notes it puts into its model folders.
fn is_comfy(folder: &Path) -> bool {
    let marks = |dir: &Path| {
        dir.join("folder_paths.py").is_file()
            || dir.join("custom_nodes").is_dir()
            || dir.join("checkpoints/put_checkpoints_here").is_file()
    };
    let named = |dir: &Path| {
        let name = dir.file_name().and_then(|n| n.to_str());
        name.is_some_and(|n| n.eq_ignore_ascii_case("ComfyUI"))
    };
    (folder.ancestors().take(4)).any(|dir| marks(dir) || named(dir))
}

/// Why nothing in this model folder is ever moved, if so. A ComfyUI folder stays closed whatever the list says.
pub fn folder_kept(root: &ModelRoot) -> Option<Kept> {
    kept_root(root, &canonical(&root.path))
}

fn kept_root(root: &ModelRoot, real: &Path) -> Option<Kept> {
    match (is_comfy(&root.path) || is_comfy(real), root.read_only) {
        (true, _) => Some(Kept::ComfyUi),
        (_, true) => Some(Kept::ReadOnly),
        _ => None,
    }
}

/// What Graft may do with the files of each model folder.
struct Folders {
    roots: Vec<(ModelRoot, PathBuf, Option<Kept>)>,
    links: HashMap<PathBuf, bool>,
}

impl Folders {
    fn new(roots: Vec<ModelRoot>) -> Self {
        let all = roots.into_iter().map(|r| {
            let real = canonical(&r.path);
            let kept = kept_root(&r, &real);
            (r, real, kept)
        });
        Self {
            roots: all.collect(),
            links: HashMap::new(),
        }
    }

    /// The folder a file was found in, and why it stays as it is.
    fn of(&mut self, path: &Path) -> (PathBuf, Option<Kept>) {
        let holds = self
            .roots
            .iter()
            .filter(|(r, ..)| path.starts_with(&r.path));
        let Some((root, real, kept)) = holds.max_by_key(|(r, ..)| r.path.components().count())
        else {
            return (
                path.parent().unwrap_or(path).to_path_buf(),
                Some(Kept::ReadOnly),
            );
        };
        let folder = path.parent().unwrap_or(path).to_path_buf();
        let elsewhere = *self
            .links
            .entry(folder.clone())
            .or_insert_with(|| !canonical(&folder).starts_with(real));
        let link = elsewhere || path.symlink_metadata().is_ok_and(|m| m.is_symlink());
        (root.path.clone(), kept.or(link.then_some(Kept::Link)))
    }
}

/// Which file on the disk a name is, where the system says.
#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    path.metadata().ok().map(|m| (m.dev(), m.ino()))
}

/// The real place stands for the file.
#[cfg(not(unix))]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    canonical(path).hash(&mut hasher);
    Some((0, hasher.finish()))
}

impl LocalEngine {
    /// Everything about the models on this PC. It reads the workflows that changed and asks the disk: not for the
    /// window's thread.
    pub async fn installed(&self) -> Result<InstalledModels> {
        let cards = self.list_cards().await?;
        let me = self.me.upgrade();
        let me = me.ok_or_else(|| other("the engine is shutting down"))?;
        tokio::task::spawn_blocking(move || me.installed_of(&cards))
            .await
            .map_err(|e| other(e.to_string()))
    }

    /// The same for cards that were read a moment ago.
    pub fn installed_of(&self, cards: &[ModelCardInfo]) -> InstalledModels {
        let entries = self.whole_models();
        let mut folders = Folders::new(self.models.roots());
        let log = self.shelf.use_log();
        let titles: HashMap<String, (String, (String, String))> =
            (self.declared_models().into_iter())
                .filter_map(|d| Some((d.installed?, (d.model.title, (d.plugin, d.model.id)))))
                .collect();
        let (mut used_by, in_run) = self.model_uses();
        let files: Vec<InstalledFile> = (entries.into_iter())
            .map(|e| {
                let (folder, kept) = folders.of(&e.path);
                let declared = titles.get(&e.name).cloned();
                let own = || stem(&e.path).unwrap_or_else(|| e.name.clone());
                let mut used: Vec<ModelUse> = used_by
                    .remove(&e.path)
                    .unwrap_or_default()
                    .into_iter()
                    .collect();
                // Open ones first.
                used.sort_by_key(|u| u.doc.is_none());
                InstalledFile {
                    title: declared
                        .as_ref()
                        .map_or_else(own, |(title, _)| title.clone()),
                    declared: declared.map(|(_, key)| key),
                    kind: e.detected.kind.to_string(),
                    arch: e.detected.arch.as_ref().map(|a| a.to_string()),
                    dtype: e.detected.dtype.clone(),
                    is_folder: e.is_folder(),
                    bytes: e.size,
                    sha256: e.sha256,
                    folder,
                    kept,
                    preview: sidecar::read_cached(&e.path).preview.clone(),
                    last_used_ms: log.used.get(&e.path).copied(),
                    used_by: used,
                    in_run: in_run.contains(&e.path),
                    name: e.name,
                    path: e.path,
                }
            })
            .collect();
        let at: HashMap<&str, usize> = (files.iter().enumerate())
            .rev()
            .map(|(at, f)| (f.name.as_str(), at))
            .collect();
        let models = cards.iter().filter(|c| c.installed);
        let models = models.map(|c| installed_model(c, &at)).collect();
        let mut seen = HashSet::new();
        let once = files
            .iter()
            .filter(|f| file_id(&f.path).is_none_or(|id| seen.insert(id)));
        InstalledModels {
            models,
            bytes: once.map(|f| f.bytes).sum(),
            same: same_files(&files, file_id),
            files,
            free_bytes: free_bytes(&self.download_folder()),
            downloads: self.download_folder(),
            hashing: self.models.hash_state(),
            since_ms: log.since_ms,
            trash: self.shelf.in_trash(),
        }
    }

    /// The models of the index as a person counts them: without the files of a model folder, which are one model, and
    /// without a folder nothing recognised.
    fn whole_models(&self) -> Vec<ModelEntry> {
        let mut all = self.models.list(&ModelQuery::default());
        all.retain(|e| !(e.is_folder() && e.detected.unsupported.is_some()));
        let folders: Vec<PathBuf> = (all.iter())
            .filter(|e| e.is_folder())
            .map(|e| e.path.clone())
            .collect();
        all.retain(|e| e.is_folder() || !folders.iter().any(|f| e.path.starts_with(f)));
        all
    }

    /// The workflows that name each model file, and the files of the runs that go or wait.
    fn model_uses(&self) -> (HashMap<PathBuf, BTreeSet<ModelUse>>, BTreeSet<PathBuf>) {
        let docs: Vec<_> = (lock(&self.docs).docs.iter())
            .map(|(id, e)| (id.clone(), e.session.path().cloned(), e.session.snapshot()))
            .collect();
        let mut found: HashMap<ModelRef, Option<PathBuf>> = HashMap::new();
        let mut file = |m: ModelRef| -> Option<PathBuf> {
            let find = |m: &ModelRef| self.models.resolve(m).map(|e| e.path);
            match found.get(&m) {
                Some(path) => path.clone(),
                None => {
                    let path = find(&m);
                    found.insert(m, path.clone());
                    path
                }
            }
        };
        let (mut out, mut open) = (HashMap::<_, BTreeSet<_>>::new(), HashSet::new());
        for (doc, path, graph) in docs {
            let by = ModelUse {
                title: run_title(&graph.meta.title, path.as_deref()),
                path: path.clone(),
                doc: Some(doc.0),
            };
            for path in named(&graph).into_iter().filter_map(&mut file) {
                out.entry(path).or_default().insert(by.clone());
            }
            open.extend(path.map(canonical));
        }
        let folders = [self.workflows_folder(), self.config.recipes_folder()];
        for (path, models) in self.assets.scan.models(&folders) {
            // An open workflow counts as it is in the window, not as it was saved.
            if open.contains(&canonical(&path)) {
                continue;
            }
            let by = ModelUse {
                title: stem(&path).unwrap_or_default(),
                path: Some(path),
                doc: None,
            };
            for path in models.into_iter().filter_map(&mut file) {
                out.entry(path).or_default().insert(by.clone());
            }
        }
        let mut in_run = BTreeSet::new();
        for graph in self.graphs_to_run() {
            in_run.extend(named(&graph).into_iter().filter_map(&mut file));
        }
        (out, in_run)
    }

    /// The workflows of the runs that go or wait, each once.
    fn graphs_to_run(&self) -> Vec<graft_graph::GraphDoc> {
        let runs: Vec<_> = (lock(&self.runs).iter())
            .map(|(job, q)| (job.clone(), q.request.input.clone()))
            .collect();
        let open = |job: &JobId| {
            let status = self.runtime.snapshot(job).map(|s| s.status);
            matches!(
                status,
                Some(JobStatus::Queued | JobStatus::Compiling | JobStatus::Running)
            )
        };
        let mut seen = HashSet::new();
        let open = runs.into_iter().filter(|(job, _)| open(job));
        open.filter(|(_, input)| seen.insert(std::sync::Arc::as_ptr(input)))
            .map(|(_, input)| input.graph.clone())
            .collect()
    }

    /// A run begins: its models are in use now. Off the thread that tells of events, since a large workflow is read.
    pub(super) fn run_uses(&self, job: &JobId) {
        let queued = lock(&self.runs).get(job).map(|q| q.request.input.clone());
        let (Some(input), Some(me)) = (queued, self.me.upgrade()) else {
            return;
        };
        self.handle.spawn_blocking(move || {
            let files = named(&input.graph).into_iter();
            let files = files.filter_map(|m| me.models.resolve(&m));
            me.shelf.mark(&files.map(|e| e.path).collect());
        });
    }

    /// Models a worker works with now, by the names it says ("dir/model.safetensors (UNet)"): also the Assistant's.
    pub(super) fn loaded_uses(&self, names: &[String]) {
        let plain = |n: &String| {
            n.rsplit_once(" (")
                .map_or(n.as_str(), |(n, _)| n)
                .to_owned()
        };
        let names: HashSet<String> = names.iter().map(plain).collect();
        let all = self.models.list(&ModelQuery::default()).into_iter();
        let files = all.filter(|e| names.contains(&e.name)).map(|e| e.path);
        self.shelf.mark(&files.collect());
    }

    /// Moves model files to the system's trash, each with the notes and the picture beside it. What Graft keeps (a folder it
    /// only reads, ComfyUI's, a link) stays, whoever asks. An agent's request asks the person.
    pub async fn trash_models(&self, req: TrashModels) -> Result<TrashReport> {
        let all = self.whole_models();
        let mut folders = Folders::new(self.models.roots());
        let (mut go, mut stayed) = (Vec::new(), Vec::new());
        for path in &req.files {
            let why = match all.iter().find(|e| e.path == *path) {
                None => Some("It is not in the model folders".to_owned()),
                Some(e) => match folders.of(path).1 {
                    Some(kept) => Some(kept.why().to_owned()),
                    None => {
                        go.push((e.path.clone(), e.size));
                        None
                    }
                },
            };
            stayed.extend(why.map(|why| Stayed {
                path: path.clone(),
                why,
            }));
        }
        go.sort();
        go.dedup();
        if go.is_empty() {
            return Ok(TrashReport {
                moved: None,
                stayed,
            });
        }
        let bytes = go.iter().map(|(_, b)| b).sum();
        let names: Vec<String> = go.iter().filter_map(|(p, _)| stem(p)).collect();
        let title = match req.title.is_empty() {
            true => names.join(", "),
            false => req.title,
        };
        if req.origin != Origin::Ui {
            self.ask_trash(&title, &go, bytes, req.origin).await?;
        }
        let paths: Vec<PathBuf> = all.into_iter().map(|e| e.path).collect();
        let bin = lock(&self.shelf.bin).clone();
        let since = trash_bin::now();
        let moved = tokio::task::spawn_blocking(move || {
            let (mut moved, mut failed, mut size) = (Vec::new(), Vec::new(), 0);
            for (path, bytes) in go {
                let mut group = vec![path.clone()];
                group.extend(beside(&path, &paths));
                match bin.delete(&group) {
                    Ok(()) => {
                        size += bytes;
                        moved.push(group);
                    }
                    Err(why) => failed.push(Stayed { path, why }),
                }
            }
            (moved, failed, size)
        });
        let (files, failed, bytes) = moved.await.map_err(|e| other(e.to_string()))?;
        stayed.extend(failed);
        let moved = (!files.is_empty()).then(|| TrashedModels {
            id: short_id('t'),
            title,
            bytes,
            at_ms: now_ms(),
            files,
        });
        if let Some(models) = moved.clone() {
            self.shelf
                .change_trash(|all| all.push(Thrown { since, models }));
            self.scan_models().await?;
        }
        Ok(TrashReport { moved, stayed })
    }

    async fn ask_trash(
        &self,
        title: &str,
        files: &[(PathBuf, u64)],
        bytes: u64,
        origin: Origin,
    ) -> Result<()> {
        let paths: Vec<&PathBuf> = files.iter().map(|(p, _)| p).collect();
        let req = ApprovalRequest {
            id: short_id('a'),
            kind: ApprovalKind::TrashModels {
                title: title.to_owned(),
                bytes,
            },
            summary: format!("Move {title} to the trash ({})", size_label(bytes)),
            details: serde_json::json!({ "files": paths }),
            origin,
        };
        match self.request_approval_with(req, None).await? {
            ApprovalDecision::Approved { .. } => Ok(()),
            ApprovalDecision::Denied { reason } => Err(CoreError::Denied {
                reason: reason.unwrap_or_else(|| "the user said no".into()),
            }),
        }
    }

    /// Brings back what one step moved to the trash. A new file in the place of one is never written over.
    pub async fn restore_models(&self, id: String) -> Result<TrashedModels> {
        let all: Vec<Thrown> = read_json(&self.shelf.trash);
        let thrown = all.into_iter().find(|t| t.models.id == id);
        let thrown = thrown.ok_or_else(|| other("That is no longer in the trash"))?;
        let (bin, back) = (lock(&self.shelf.bin).clone(), thrown.clone());
        tokio::task::spawn_blocking(move || bin.restore(&back.models.files, back.since))
            .await
            .map_err(|e| other(e.to_string()))?
            .map_err(|e| io_err("the trash", e))?;
        self.shelf
            .change_trash(|all| all.retain(|t| t.models.id != id));
        self.scan_models().await?;
        Ok(thrown.models)
    }

    /// Deleted models go to this folder instead of the system's trash: for tests and pictures.
    #[doc(hidden)]
    pub fn use_trash_folder(&self, dir: PathBuf) {
        *lock(&self.shelf.bin) = Bin::Folder(dir);
    }

    pub(super) fn tell_models_changed(&self) {
        self.hub.publish(EngineEvent::ModelsChanged);
    }

    /// The person stops the hashing of the model folders, or lets it go on.
    pub fn set_hashing(&self, on: bool) {
        match on {
            true => self.models.go_on_hashing(),
            false => self.models.stop_hashing(),
        }
        self.tell_models_changed();
    }
}

/// The models a graph names, in any of its parts.
fn named(graph: &graft_graph::GraphDoc) -> Vec<ModelRef> {
    uses::models(graph.to_json_pretty().as_bytes())
}

/// The card with the files of its installed versions, by the names the cards give.
fn installed_model(card: &ModelCardInfo, at: &HashMap<&str, usize>) -> InstalledModel {
    let here = card.versions.iter().filter(|v| v.installed);
    let place = |m: &crate::CardModel| at.get(m.installed.as_deref()?).copied();
    let (mut own, mut parts): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for v in here.clone() {
        own.extend(v.models.iter().filter_map(place));
        parts.extend(v.parts.iter().filter_map(place));
    }
    parts.extend(card.extras.iter().filter_map(place));
    own.sort();
    own.dedup();
    parts.sort();
    parts.dedup();
    parts.retain(|p| !own.contains(p));
    InstalledModel {
        card: format!("{}/{}", card.plugin, card.id),
        title: card.title.clone(),
        maker: card.maker.clone(),
        section: card.section.clone(),
        versions: here.map(|v| v.label.clone()).collect(),
        own,
        parts,
    }
}
