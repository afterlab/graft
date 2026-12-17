//! The model registry: scan, list, resolve, hash.

use super::{
    FileFormat, ModelEntry, ModelQuery, ModelRoot, ScanReport,
    declared::{self, DeclaredEntry, from_declaration},
    detect::{DETECT_VERSION, detect_unreadable, detect_with},
    detect_folder::detect_folder,
    detect_plugin::{PluginModelRule, rules_fingerprint},
    hash::{HashJob, HashProgress, HashReport, hash_file, hash_folder},
    header::{read_gguf_header, read_safetensors_header},
    hint::folder_hint,
    index,
    walk::{self, Candidate},
};
use crate::{FolderWatcher, RegistryError};
use graft_graph::{DeclaredModelRef, ModelStatus, ModelTypes};
use graft_types::{ArchId, ModelRef, Sha256};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

/// Cheap to clone: every clone shares the same index.
#[derive(Clone)]
pub struct ModelRegistry {
    pub(super) inner: Arc<Inner>,
}

pub(super) struct Inner {
    /// Replaced by [`ModelRegistry::set_roots`] (Preferences > General); a scan works on a snapshot.
    roots: RwLock<Vec<ModelRoot>>,
    index_path: PathBuf,
    pub(super) state: RwLock<State>,
    save_lock: Mutex<()>,
    hashing: AtomicBool,
}

#[derive(Default)]
pub(super) struct State {
    pub(super) entries: BTreeMap<PathBuf, ModelEntry>,
    /// The index was written under older detection rules: detect every file again on the next scan.
    redetect: bool,
    /// Detection rules of the loaded plugins ([`ModelRegistry::set_plugin_rules`]).
    rules: Arc<Vec<PluginModelRule>>,
    /// Fingerprint of the plugin rules (and declared models) `entries` were detected under.
    detected_rules: String,
    /// Models the loaded plugins declare ([`ModelRegistry::set_declared`]).
    pub(super) declared: Arc<Vec<DeclaredEntry>>,
}

/// The fingerprint of everything detection depends on besides the files.
fn detection_fingerprint(rules: &[PluginModelRule], declared: &[DeclaredEntry]) -> String {
    if declared.is_empty() {
        return rules_fingerprint(rules);
    }
    format!(
        "{}+{}",
        rules_fingerprint(rules),
        declared::fingerprint(declared)
    )
}

impl ModelRegistry {
    /// Opens the registry and loads the persisted index (a missing or foreign one is just empty).
    pub fn open(roots: Vec<ModelRoot>, index_path: PathBuf) -> Result<Self, io::Error> {
        let loaded = index::load(&index_path, DETECT_VERSION);
        // Entries of a folder that is no longer a root are gone at once, before any scan.
        let state = State {
            entries: loaded
                .entries
                .into_iter()
                .filter(|e| roots.iter().any(|r| e.path.starts_with(&r.path)))
                .map(|e| (e.path.clone(), e))
                .collect(),
            redetect: !loaded.detection_current,
            rules: Arc::default(),
            detected_rules: loaded.plugin_rules,
            declared: Arc::default(),
        };
        Ok(Self {
            inner: Arc::new(Inner {
                roots: RwLock::new(roots),
                index_path,
                state: RwLock::new(state),
                save_lock: Mutex::new(()),
                hashing: AtomicBool::new(false),
            }),
        })
    }

    pub fn roots(&self) -> Vec<ModelRoot> {
        self.inner.roots.read().expect("registry roots").clone()
    }

    /// Replaces the roots (the model folders changed in Preferences). The next scan drops the entries of a
    /// root that is gone and adds the files of a new one; callers rescan and restart the watcher.
    pub fn set_roots(&self, roots: Vec<ModelRoot>) {
        *self.inner.roots.write().expect("registry roots") = roots;
    }

    /// Replaces the plugins' detection rules. Returns true when they changed: the next scan then
    /// detects every file again (hashes are kept), so a newly installed plugin's files get their kind.
    pub fn set_plugin_rules(&self, rules: Vec<PluginModelRule>) -> bool {
        let mut s = self.inner.state.write().expect("registry state");
        if *s.rules == rules {
            return false;
        }
        s.rules = Arc::new(rules);
        true
    }

    /// Rescans the roots: reads headers of new or changed files (cheap), reuses everything else,
    /// persists the index. Hashing is separate ([`Self::start_hashing`], [`Self::hash_pending`]).
    pub fn scan(&self) -> Result<ScanReport, io::Error> {
        let roots = self.roots();
        let (old, redetect, rules, declared) = {
            let s = self.inner.state.read().expect("registry state");
            (
                s.entries.clone(),
                s.redetect || s.detected_rules != detection_fingerprint(&s.rules, &s.declared),
                s.rules.clone(),
                s.declared.clone(),
            )
        };
        let marks = walk::FolderMarks {
            names: declared
                .iter()
                .filter(|d| d.model.folder)
                .map(|d| d.name.clone())
                .collect(),
            files: rules
                .iter()
                .filter(|r| r.spec.folder && !r.spec.files.is_empty())
                .map(|r| r.spec.files.clone())
                .collect(),
        };
        let found = walk::collect(
            &roots,
            &declared
                .iter()
                .filter(|d| !d.model.folder)
                .map(|d| d.name.clone())
                .collect(),
            &marks,
        );
        let mut report = ScanReport {
            files: found.len(),
            ..ScanReport::default()
        };
        let mut next = BTreeMap::new();
        for c in &found {
            let prev = old.get(&c.path);
            let unchanged = prev.is_some_and(|p| p.size == c.size && p.mtime_ns == c.mtime_ns);
            match prev {
                None => report.new += 1,
                Some(_) if !unchanged => report.changed += 1,
                _ => {}
            }
            let entry = match prev {
                Some(p) if unchanged && !redetect => ModelEntry {
                    name: c.name(),
                    ..p.clone()
                },
                _ => {
                    let (detected, readable, folder) =
                        self.inspect(c, roots[c.root].layout, &rules, &declared);
                    report.unreadable += usize::from(!readable);
                    ModelEntry {
                        path: c.path.clone(),
                        name: c.name(),
                        size: c.size,
                        mtime_ns: c.mtime_ns,
                        sha256: prev.filter(|_| unchanged).and_then(|p| p.sha256.clone()),
                        format: c.format,
                        detected,
                        folder,
                    }
                }
            };
            next.insert(c.path.clone(), entry);
        }
        // A folder no rule claims is no second row beside the recognised weights file inside it (a
        // diffusers-layout ControlNet, a CLIP vision folder): that file is the model.
        let claimed: Vec<PathBuf> = next
            .values()
            .filter(|e| !e.is_folder() && e.detected.unsupported.is_none())
            .map(|e| e.path.clone())
            .collect();
        next.retain(|path, e| {
            !(e.is_folder()
                && e.detected.unsupported.is_some()
                && claimed.iter().any(|f| f.starts_with(path)))
        });
        report.removed = old.keys().filter(|p| !next.contains_key(*p)).count();
        {
            let mut s = self.inner.state.write().expect("registry state");
            // A hash finished while the headers were being read: keep it when the file is the same.
            for (path, entry) in next.iter_mut().filter(|(_, e)| e.sha256.is_none()) {
                if let Some(cur) = s
                    .entries
                    .get(path)
                    .filter(|c| c.size == entry.size && c.mtime_ns == entry.mtime_ns)
                {
                    entry.sha256 = cur.sha256.clone();
                }
            }
            report.pending_hash = next.values().filter(|e| e.sha256.is_none()).count();
            s.entries = next;
            s.redetect = false;
            s.detected_rules = detection_fingerprint(&rules, &declared);
        }
        self.save()?;
        Ok(report)
    }

    /// Header read plus detection for one file or folder; `false` when the header was unreadable.
    fn inspect(
        &self,
        c: &Candidate,
        layout: super::RootLayout,
        rules: &[PluginModelRule],
        declared: &[DeclaredEntry],
    ) -> (super::Detected, bool, Option<super::FolderSummary>) {
        let hint = folder_hint(layout, &c.relative);
        if c.format == FileFormat::Folder {
            let (d, summary) = detect_folder(c, &hint, rules, declared);
            return (d, true, Some(summary));
        }
        let header = match c.format {
            FileFormat::Safetensors => Some(read_safetensors_header(&c.path)),
            FileFormat::Gguf => Some(read_gguf_header(&c.path)),
            _ => None,
        };
        let (mut d, readable) = match header {
            Some(Err(e)) => (detect_unreadable(&e, &hint), false),
            Some(Ok(h)) => (detect_with(c.format, Some(&h), &hint, rules), true),
            None => (detect_with(c.format, None, &hint, rules), true),
        };
        // A downloaded single-file model no rule claims takes what its plugin declares.
        if readable
            && d.unsupported.is_some()
            && !d.rule.starts_with("plugin ")
            && let Some(mut decl) = from_declaration(&c.name(), false, declared)
        {
            decl.dtype = d.dtype.take();
            d = decl;
        }
        (d, readable, None)
    }

    /// The hash of an indexed entry: a file's SHA-256, or a folder's content hash (its files' hashes the
    /// index already holds are reused).
    fn hash_entry(&self, entry: &ModelEntry, cancel: Option<&AtomicBool>) -> io::Result<Sha256> {
        if !entry.is_folder() {
            return hash_file(&entry.path, cancel);
        }
        let files = walk::folder_files(&entry.path)
            .ok_or_else(|| io::Error::other("the model folder holds too many files"))?;
        let known = |p: &Path, size: u64, mtime: u128| {
            let s = self.inner.state.read().ok()?;
            s.entries
                .get(p)
                .filter(|e| e.size == size && e.mtime_ns == mtime)
                .and_then(|e| e.sha256.clone())
        };
        hash_folder(&entry.path, &files, &known, cancel)
    }

    /// Every indexed file matching the query, by name.
    pub fn list(&self, q: &ModelQuery) -> Vec<ModelEntry> {
        let needle = q.query.as_ref().map(|s| s.to_lowercase());
        let arch = q.arch.as_ref().map(ArchId::new);
        let s = self.inner.state.read().expect("registry state");
        let mut out: Vec<ModelEntry> = s
            .entries
            .values()
            .filter(|e| {
                q.kind
                    .as_ref()
                    .is_none_or(|k| e.detected.kind.as_str() == k)
            })
            .filter(|e| {
                arch.as_ref()
                    .is_none_or(|a| e.detected.arch.as_ref().is_some_and(|ea| ea.is_within(a)))
            })
            .filter(|e| {
                needle
                    .as_ref()
                    .is_none_or(|n| e.name.to_lowercase().contains(n))
            })
            .filter(|e| q.folder.is_none_or(|f| e.is_folder() == f))
            .cloned()
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
        out
    }

    /// By sha256, then by name within the kind (a name match with a different hash still resolves;
    /// [`ModelTypes::status`] reports it as `HashChanged`).
    pub fn resolve(&self, model: &ModelRef) -> Option<ModelEntry> {
        self.lookup(model).map(|(e, _)| e)
    }

    /// The entry and whether it is the exact file the reference names.
    fn lookup(&self, model: &ModelRef) -> Option<(ModelEntry, bool)> {
        let s = self.inner.state.read().expect("registry state");
        if let Some(hash) = &model.sha256
            && let Some(e) = s.entries.values().find(|e| e.sha256.as_ref() == Some(hash))
        {
            return Some((e.clone(), true));
        }
        let e = s
            .entries
            .values()
            .find(|e| e.name == model.name && e.detected.kind == model.kind)?;
        let same = match (&model.sha256, &e.sha256) {
            (Some(want), Some(have)) => want == have,
            // Not hashed yet (either side): the name is all there is to go on.
            _ => true,
        };
        Some((e.clone(), same))
    }

    /// Hash now (used when a run needs a not-yet-hashed file). Only files of the index qualify, so
    /// the registry never hashes an arbitrary path; a changed file needs a rescan first.
    pub fn hash_now(&self, path: &Path) -> Result<Sha256, io::Error> {
        let entry = self
            .inner
            .state
            .read()
            .expect("registry state")
            .entries
            .get(path)
            .cloned();
        let entry = entry
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "not an indexed model file"))?;
        if let Some(h) = &entry.sha256
            && walk::stamp(path) == Some((entry.size, entry.mtime_ns))
        {
            return Ok(h.clone());
        }
        let hash = self.hash_entry(&entry, None)?;
        if !self.store_hash(&entry, hash.clone()) {
            return Err(io::Error::other(
                "the file changed since the last scan; rescan first",
            ));
        }
        self.save()?;
        Ok(hash)
    }

    /// Records a hash when the file still has the stamp the entry was scanned with.
    pub(super) fn store_hash(&self, entry: &ModelEntry, hash: Sha256) -> bool {
        if walk::stamp(&entry.path) != Some((entry.size, entry.mtime_ns)) {
            return false;
        }
        let mut s = self.inner.state.write().expect("registry state");
        match s
            .entries
            .get_mut(&entry.path)
            .filter(|e| e.size == entry.size && e.mtime_ns == entry.mtime_ns)
        {
            Some(e) => {
                e.sha256 = Some(hash);
                true
            }
            None => false,
        }
    }

    /// Hashes every file that has no hash yet on `threads` threads, smallest first, persisting the
    /// index after each file. Returns an empty report when another run is already active.
    pub fn hash_pending(
        &self,
        threads: usize,
        cancel: &AtomicBool,
        progress: &(dyn Fn(HashProgress) + Sync),
    ) -> HashReport {
        if self.inner.hashing.swap(true, Ordering::AcqRel) {
            return HashReport::default();
        }
        let _guard = Guard(&self.inner.hashing);
        let mut todo: Vec<ModelEntry> = self
            .inner
            .state
            .read()
            .expect("registry state")
            .entries
            .values()
            .filter(|e| e.sha256.is_none())
            .cloned()
            .collect();
        todo.sort_by_key(|e| e.size);
        let started = Instant::now();
        let (next, done, bytes, failed) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        );
        let total = todo.len();
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, 16) {
                scope.spawn(|| {
                    while let Some(entry) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let hash = match self.hash_entry(entry, Some(cancel)) {
                            Ok(h) => h,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => return,
                            Err(_) => {
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        if !self.store_hash(entry, hash) {
                            failed.fetch_add(1, Ordering::Relaxed); // changed while hashing: the next scan picks it up
                            continue;
                        }
                        bytes.fetch_add(entry.size as usize, Ordering::Relaxed);
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        // The index is only a cache: a failed write loses a hash, not data.
                        let _ = self.save();
                        progress(HashProgress {
                            done: n,
                            total,
                            name: entry.name.clone(),
                            bytes: entry.size,
                            elapsed: started.elapsed(),
                        });
                    }
                });
            }
        });
        HashReport {
            hashed: done.load(Ordering::Relaxed),
            bytes: bytes.load(Ordering::Relaxed) as u64,
            failed: failed.load(Ordering::Relaxed),
            cancelled: cancel.load(Ordering::Relaxed),
            elapsed: started.elapsed(),
        }
    }

    /// [`Self::hash_pending`] on a background thread.
    pub fn start_hashing(
        &self,
        threads: usize,
        on_progress: impl Fn(HashProgress) + Send + Sync + 'static,
    ) -> HashJob {
        let cancel = Arc::new(AtomicBool::new(false));
        let (reg, flag) = (self.clone(), cancel.clone());
        let handle = std::thread::Builder::new()
            .name("graft-model-hash".into())
            .spawn(move || reg.hash_pending(threads, &flag, &on_progress))
            .expect("spawn hashing thread");
        HashJob { cancel, handle }
    }

    pub(super) fn persist(&self) -> io::Result<()> {
        self.save()
    }

    fn save(&self) -> io::Result<()> {
        let _serial = self.inner.save_lock.lock().expect("index lock");
        let (entries, rules) = {
            let s = self.inner.state.read().expect("registry state");
            (
                s.entries.values().cloned().collect(),
                s.detected_rules.clone(),
            )
        };
        index::save(&self.inner.index_path, entries, DETECT_VERSION, rules)
    }

    /// Watches the roots: after changes settle for `debounce`, rescans, starts hashing new files and
    /// reports the scan. Dropping the watcher stops it.
    pub fn watch(
        &self,
        debounce: Duration,
        on_update: impl Fn(ScanReport) + Send + 'static,
    ) -> Result<ModelWatcher, RegistryError> {
        let paths: Vec<PathBuf> = self
            .roots()
            .iter()
            .map(|r| r.path.clone())
            .filter(|p| p.is_dir())
            .collect();
        let reg = self.clone();
        let inner = FolderWatcher::start(&paths, debounce, is_model_path, move |_changed| {
            if let Ok(report) = reg.scan() {
                drop(reg.start_hashing(2, |_| {}));
                on_update(report);
            }
        })?;
        Ok(ModelWatcher { _watcher: inner })
    }
}

/// Keeps the watcher alive.
pub struct ModelWatcher {
    _watcher: FolderWatcher,
}

/// Model files, and anything else that is not hidden: a model folder changes through its `config.json`,
/// tokenizer files or a finished download being moved into place (a folder rename).
fn is_model_path(path: &Path) -> bool {
    let hidden = path.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| s.starts_with('.') && s.len() > 1)
    });
    !hidden
}

struct Guard<'a>(&'a AtomicBool);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl ModelTypes for ModelRegistry {
    /// The architecture the registry detected; a file that is not installed falls back to the
    /// architecture the document cached, so graphs still type offline.
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        self.resolve(model)
            .and_then(|e| e.detected.arch)
            .or_else(|| model.arch.clone())
    }
    fn status(&self, model: &ModelRef) -> ModelStatus {
        match self.lookup(model) {
            None => ModelStatus::Missing,
            Some((e, _)) if e.detected.unsupported.is_some() => {
                ModelStatus::Unsupported(e.detected.unsupported.unwrap_or_default())
            }
            Some((_, false)) => ModelStatus::HashChanged,
            Some((_, true)) => ModelStatus::Present,
        }
    }
    fn declared(&self, model: &ModelRef) -> Option<DeclaredModelRef> {
        self.declared_for(model).map(|d| d.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ModelQuery, ModelRoot, RootLayout};

    /// A plugin's folder rule claims a folder that has no config.json, under a kind folder of another
    /// kind: the spaCy English pipeline a speech pack declares as `g2p_model`, kept in `tts/`.
    #[test]
    fn a_folder_rule_without_a_config_lists_the_folder_with_its_kind() {
        let root = std::env::temp_dir().join(format!("graft-registry-rule-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for f in [
            "tts/en_core_web_sm/meta.json",
            "tts/en_core_web_sm/config.cfg",
            "tts/en_core_web_sm/tagger/model",
        ] {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"{}").unwrap();
        }
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        let spec: graft_types::ModelRuleSpec = serde_json::from_value(serde_json::json!({
            "kind": "g2p_model", "arch": "spacy_en", "folder": true,
            "files": ["meta.json", "config.cfg", "tagger/model"], "tensors": []
        }))
        .unwrap();
        reg.set_plugin_rules(vec![PluginModelRule {
            plugin: serde_json::from_value(serde_json::json!("graft.tts")).unwrap(),
            spec,
        }]);
        reg.scan().unwrap();
        let found = reg.list(&ModelQuery {
            kind: Some("g2p_model".into()),
            arch: Some("spacy_en".into()),
            folder: Some(true),
            ..ModelQuery::default()
        });
        assert_eq!(
            found.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["tts/en_core_web_sm"]
        );
        assert!(found[0].detected.unsupported.is_none());
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }

    /// The speech pack's own rules on the folders its models come in: spaCy, Chatterbox and Perth have no
    /// config.json; Florence-2 has Whisper's four files but its config says florence2, so it is no Whisper.
    #[test]
    fn the_speech_pack_rules_find_their_folders_and_no_florence_whisper() {
        let root =
            std::env::temp_dir().join(format!("graft-registry-speech-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // A safetensors file gets a readable (empty) header, so its folder is no unfinished download.
        let put = |f: &str, body: &str| {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            if f.ends_with(".safetensors") {
                let mut bytes = 2u64.to_le_bytes().to_vec();
                bytes.extend_from_slice(b"{}");
                std::fs::write(&p, bytes).unwrap();
            } else {
                std::fs::write(&p, body).unwrap();
            }
        };
        for f in ["meta.json", "config.cfg", "tagger/model"] {
            put(&format!("tts/en_core_web_sm/{f}"), "{}");
        }
        for f in [
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
        ] {
            put(&format!("tts/chatterbox/{f}"), "{}");
        }
        put("tts/perth-implicit/perth_net_250000.pth.tar", "x");
        put("tts/perth-implicit/hparams.yaml", "x");
        for (dir, model_type) in [
            ("stt/whisper-large-v3-turbo", "whisper"),
            ("shared-te/Florence-2-large", "florence2"),
        ] {
            put(
                &format!("{dir}/config.json"),
                &format!("{{\"model_type\": \"{model_type}\"}}"),
            );
            for f in [
                "model.safetensors",
                "preprocessor_config.json",
                "tokenizer.json",
            ] {
                put(&format!("{dir}/{f}"), "{}");
            }
        }
        let manifest = crate::read_manifest(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../python/plugins/graft-tts"),
        )
        .unwrap();
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        reg.set_plugin_rules(
            manifest
                .model_rules
                .iter()
                .map(|spec| PluginModelRule {
                    plugin: manifest.name.clone(),
                    spec: spec.clone(),
                })
                .collect(),
        );
        reg.scan().unwrap();
        let folders: Vec<(String, String, String)> = reg
            .list(&ModelQuery {
                folder: Some(true),
                ..ModelQuery::default()
            })
            .into_iter()
            .filter(|e| e.detected.unsupported.is_none())
            .map(|e| {
                let arch = e
                    .detected
                    .arch
                    .map(|a| a.as_str().to_owned())
                    .unwrap_or_default();
                (e.name, e.detected.kind.as_str().to_owned(), arch)
            })
            .collect();
        let want = [
            ("stt/whisper-large-v3-turbo", "stt", "whisper_stt"),
            ("tts/chatterbox", "tts", "chatterbox"),
            ("tts/en_core_web_sm", "g2p_model", "spacy_en"),
            ("tts/perth-implicit", "watermark", "perth"),
        ];
        assert_eq!(
            folders,
            want.map(|(a, b, c)| (a.to_owned(), b.to_owned(), c.to_owned()))
        );
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }
}
