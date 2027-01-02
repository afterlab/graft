//! The library of assets in the engine: calls run where they may wait for the disk, changes are told to every client,
//! and what only the engine knows is added (open and saved workflows, installed LoRAs, ffmpeg).

use super::LocalEngine;
use crate::{
    Config, DocId, EngineEvent, MediaSection, Result, hub::EventHub, util::lock, util::other,
};
use graft_assets::{Library, Options, uses};
use graft_registry::{FolderWatcher, ModelQuery, ModelRegistry};
use graft_types::{
    Asset, AssetBinding, AssetCall, AssetChange, AssetFile, AssetId, AssetLora, AssetReply,
    AssetUndo, AssetUse, FileState, asset_names::KnownNames, docfile::canonical,
};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

type Open = (DocId, Option<PathBuf>, Arc<graft_graph::GraphDoc>);

/// The library, and the scan of saved workflows for "used by".
pub(crate) struct AssetsPart {
    pub library: Arc<Library>,
    pub scan: Arc<uses::WorkflowScan>,
}

impl AssetsPart {
    pub fn new(config: &Config, models: Arc<ModelRegistry>) -> Self {
        let cache = config.data_dir.join("cache");
        let (ffmpeg, ffprobe) = media_tools(&own_media(config));
        *lock(&FFMPEG) = Some(ffmpeg.clone());
        let library = Library::new(Options {
            ffmpeg,
            ffprobe,
            find_lora: Some(Arc::new(move |name| installed_lora(&models, name))),
            keep_free: config.storage.keep_free_bytes(),
            ..Options::new(config.data_dir.join("assets"), cache.join("asset-thumbs"))
        });
        Self {
            library: Arc::new(library),
            scan: Arc::new(uses::WorkflowScan::new(cache.join("asset-uses.json"))),
        }
    }
}

/// The library as the compiler reads it.
pub(super) struct Source(pub Arc<Library>);

impl graft_compile::AssetSource for Source {
    fn get(&self, id: &AssetId) -> Option<Asset> {
        self.0.get(id)
    }
    fn state(&self, file: &AssetFile) -> FileState {
        self.0.file_state(file)
    }
    fn names(&self) -> Arc<KnownNames> {
        self.0.known_names()
    }
    fn has_sound(&self, video: &Path) -> Option<bool> {
        graft_assets::has_sound(video)
    }
}

/// An installed LoRA by its name in the Model library or its file name, as an asset points to it.
fn installed_lora(models: &ModelRegistry, name: &str) -> Option<AssetLora> {
    let all = models.list(&ModelQuery {
        kind: Some("lora".into()),
        ..ModelQuery::default()
    });
    let file = |n: &str| n.rsplit('/').next().unwrap_or_default().to_lowercase();
    let entry = all
        .iter()
        .find(|e| e.name == name)
        .or_else(|| all.iter().find(|e| file(&e.name) == file(name)))?;
    let sha256 = match &entry.sha256 {
        Some(sha) => sha.clone(),
        None => models.hash_now(&entry.path).ok()?,
    };
    Some(AssetLora {
        sha256,
        name: entry.name.clone(),
        family: entry.detected.arch.as_ref()?.to_string(),
        strength: 1.0,
        words: String::new(),
        source: None,
        extra: Default::default(),
    })
}

/// The ffmpeg of the engine in this process; none before one started.
static FFMPEG: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);

/// The ffmpeg that media nodes use, for who reads a film in this process. `graft mcp` beside the running app has no engine
/// of its own: it finds the program by the same settings.
pub fn ffmpeg() -> Option<PathBuf> {
    if let Some(known) = lock(&FFMPEG).clone() {
        return known;
    }
    let config = Config::load(&std::env::current_dir().unwrap_or_default()).ok()?;
    media_tools(&own_media(&config)).0
}

/// The settings, with what the setup downloaded.
fn own_media(config: &Config) -> MediaSection {
    config.media.with_managed(&config.data_dir.join("bin"))
}

/// ffmpeg and ffprobe as the workers and the viewers find them: the settings, the variables, then `PATH`.
fn media_tools(media: &MediaSection) -> (Option<PathBuf>, Option<PathBuf>) {
    let env = media.worker_env(|var| std::env::var_os(var));
    let find = |var: &str, tool: &str| {
        if let Some((_, path)) = env.iter().find(|(k, _)| k == var) {
            return Some(PathBuf::from(path));
        }
        let name = format!("{tool}{}", std::env::consts::EXE_SUFFIX);
        std::env::split_paths(&std::env::var_os("PATH")?)
            .map(|dir| dir.join(&name))
            .find(|p| p.is_absolute() && p.is_file())
    };
    let [ffmpeg, ffprobe] = MediaSection::VARS;
    (find(ffmpeg, "ffmpeg"), find(ffprobe, "ffprobe"))
}

impl LocalEngine {
    /// The library itself: names, binding and lists without waiting, once it is loaded.
    pub fn asset_library(&self) -> &Arc<Library> {
        &self.assets.library
    }

    /// An installed LoRA (its name in the Model library) as an asset points to it; None when it is not there or its
    /// family is not known. May hash the file: not for the drawing thread.
    pub fn asset_lora(&self, name: &str) -> Option<AssetLora> {
        installed_lora(&self.models, name)
    }

    /// Calls `f` with the names of the library and with what a workflow writes down for one of them.
    pub(super) fn with_binder<T>(
        &self,
        f: impl FnOnce(&KnownNames, &dyn Fn(&str) -> Option<AssetBinding>) -> T,
    ) -> T {
        let library = self.asset_library();
        f(&library.known_names(), &|name| {
            library.bind(name).map(|(_, binding)| binding)
        })
    }

    /// `tx` with the assets it names: a "@name" that is new and that the library knows is bound in the same undo step, and
    /// a `bind_asset` that says only which asset and version gets its files.
    pub fn bind_assets(
        &self,
        session: &graft_graph::Session,
        mut tx: graft_graph::Transaction,
    ) -> graft_graph::Transaction {
        for op in &mut tx.ops {
            if let graft_graph::EditOp::BindAsset {
                id, version, asset, ..
            } = op
                && asset.is_none()
            {
                *asset = self
                    .asset_library()
                    .get(id)
                    .and_then(|a| a.binding(*version));
            }
        }
        self.with_binder(|names, find| session.with_assets(tx, names, find))
    }

    /// A run starts with these: their last use is written down.
    pub(super) fn assets_used(&self, ids: &BTreeSet<AssetId>) {
        if ids.is_empty() {
            return;
        }
        match self.asset_library().used(ids) {
            Ok(ids) if !ids.is_empty() => self.hub.publish(EngineEvent::AssetsChanged { ids }),
            Ok(_) => {}
            Err(e) => tracing::warn!("the last use of an asset is not written down: {e}"),
        }
    }

    /// The library uses these programs from now on (the setup installed them, the settings changed).
    pub(super) fn set_asset_tools(library: &Library, media: &MediaSection) {
        let (ffmpeg, ffprobe) = media_tools(media);
        *lock(&FFMPEG) = Some(ffmpeg.clone());
        library.set_tools(ffmpeg, ffprobe);
    }

    /// Reads the library on a helper thread, tidies it, and follows what other Grafts write into it.
    pub(super) fn start_assets(&self) {
        let (library, hub) = (self.assets.library.clone(), self.hub.clone());
        self.handle.spawn_blocking(move || {
            library.load();
            hub.publish(EngineEvent::AssetsChanged { ids: Vec::new() });
            library.tidy();
        });
        match watch(self.assets.library.clone(), self.hub.clone()) {
            Ok(w) => lock(&self.watchers).push(Box::new(w)),
            Err(e) => tracing::warn!("the asset library is not watched: {e}"),
        }
    }

    pub(super) async fn call_assets(&self, call: AssetCall) -> Result<AssetReply> {
        let library = self.assets.library.clone();
        let (reply, ids) = match call {
            AssetCall::UsedBy { id } => return Ok(AssetReply::Uses(self.asset_uses(id).await?)),
            AssetCall::Used { ids } => {
                let written = blocking(move || library.used(&ids)).await??;
                (AssetReply::Done, written)
            }
            call => {
                let reply = blocking(move || library.call(call)).await??;
                let ids = changed(&reply);
                (reply, ids)
            }
        };
        if !ids.is_empty() {
            self.hub.publish(EngineEvent::AssetsChanged { ids });
        }
        Ok(reply)
    }

    /// Takes changes back where nobody waits for an answer (Undo in the chat). It writes small files only.
    pub fn undo_assets(&self, changes: Vec<AssetUndo>) -> Result<Vec<AssetChange>> {
        let reply = self.assets.library.call(AssetCall::Undo { changes })?;
        self.hub.publish(EngineEvent::AssetsChanged {
            ids: changed(&reply),
        });
        match reply {
            AssetReply::Changes(all) => Ok(all),
            other => Err(crate::util::other(format!(
                "unexpected answer of the asset library: {other:?}"
            ))),
        }
    }

    /// Open documents as they are now, and the saved workflows of the workflows and recipes folders.
    async fn asset_uses(&self, id: AssetId) -> Result<Vec<AssetUse>> {
        let docs: Vec<Open> = lock(&self.docs)
            .docs
            .iter()
            .map(|(id, e)| (id.clone(), e.session.path().cloned(), e.session.snapshot()))
            .collect();
        let (mut out, open) = open_uses(docs, &id);
        let folders = [self.workflows_folder(), self.config.recipes_folder()];
        let scan = self.assets.scan.clone();
        let saved = blocking(move || scan.used_by(&id, &folders)).await?;
        // An open document counts as it is in the window, not as it was saved.
        out.extend(saved.into_iter().filter(|u| {
            !u.path
                .as_ref()
                .is_some_and(|p| open.contains(&canonical(p)))
        }));
        Ok(out)
    }
}

/// The assets a call changed.
fn changed(reply: &AssetReply) -> Vec<AssetId> {
    let ids: BTreeSet<AssetId> = match reply {
        AssetReply::Change(c) if c.undo.is_some() => [c.asset.id.clone()].into(),
        AssetReply::Changes(all) => all.iter().map(|c| c.asset.id.clone()).collect(),
        _ => BTreeSet::new(),
    };
    ids.into_iter().collect()
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| other(e.to_string()))
}

/// The uses in open documents, and the files those documents have.
fn open_uses(open: Vec<Open>, id: &AssetId) -> (Vec<AssetUse>, BTreeSet<PathBuf>) {
    let (mut out, mut paths) = (Vec::new(), BTreeSet::new());
    for (doc, path, graph) in open {
        let title = graft_types::docfile::run_title(&graph.meta.title, path.as_deref());
        for m in uses::mentions(graph.to_json_pretty().as_bytes()) {
            if m.id == *id {
                out.push(AssetUse {
                    title: title.clone(),
                    path: path.clone(),
                    doc: Some(doc.0.clone()),
                    name: m.name,
                    version: m.version,
                });
            }
        }
        paths.extend(path.map(canonical));
    }
    (out, paths)
}

fn watch(
    library: Arc<Library>,
    hub: Arc<EventHub>,
) -> std::result::Result<FolderWatcher, graft_registry::RegistryError> {
    let dirs = library.watched();
    FolderWatcher::start(
        &dirs,
        Duration::from_millis(200),
        |p| p.extension().is_some_and(|e| e == "json"),
        move |_| match library.refresh() {
            Ok(ids) if !ids.is_empty() => hub.publish(EngineEvent::AssetsChanged { ids }),
            Ok(_) => {}
            Err(e) => tracing::warn!("the asset library: {e}"),
        },
    )
}

#[cfg(test)]
#[path = "assets_tests.rs"]
mod tests;
