//! Model sidecars: the small files beside a model that describe it, and what the model file's own
//! header says about it. Read for the Models panel and the LoRA picker; written only when the
//! user saves notes or defaults, or asks for a Civitai lookup.
//!
//! For a model `<dir>/<stem>.<ext>` (a model folder uses its whole name as the stem):
//!
//! | File | Written by | Read for |
//! |---|---|---|
//! | `<stem>.json` | Graft, A1111 and Forge (extra-network user metadata) | notes, `activation text` (trigger words), `sd version`, `description`; Graft's per-model defaults under `graft.defaults` |
//! | `<stem>.civitai.info` | Graft's Civitai lookup, Civitai Helper | the Civitai model version: trained words, base model, ids, description |
//! | `<stem>.metadata.json` | LoRA Manager (read only) | its `civitai` copy, notes, base model |
//! | `<stem>.preview.{png,jpg,jpeg,webp}`, `<stem>.{png,jpg,jpeg,webp}` | Graft's Civitai lookup, other tools | the preview image |
//!
//! Saving rewrites `<stem>.json` atomically and keeps every key Graft does not set. The safetensors
//! header adds `modelspec.trigger_phrase`, `ss_output_name`, the top `ss_tag_frequency` tags and
//! the base model (`modelspec.architecture`, `ss_base_model_version`); weights are never read.

use graft_types::{ArchId, fs_util};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::{BTreeMap, HashMap},
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

/// Image extensions a preview may have, in the order they are looked for.
pub const PREVIEW_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
/// Sidecar JSON files larger than this are not read (they are not sidecars).
const JSON_LIMIT: u64 = 8 << 20;
/// A safetensors header longer than this is not read for metadata.
const HEADER_LIMIT: u64 = 100 << 20;
/// How many `ss_tag_frequency` tags are offered.
const TOP_TAGS: usize = 8;
/// The Civitai answer and preview image are capped at these sizes.
const CIVITAI_JSON_LIMIT: u64 = 8 << 20;
const PREVIEW_LIMIT: u64 = 32 << 20;
pub const CIVITAI_HOST: &str = "civitai.com";

/// Settings applied to the samplers a model feeds when it is picked in a loader. Every field is
/// optional; an empty value leaves that input alone.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelDefaults {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// `cfg` counts from 1, as [`save_user`] writes it. The alphas did not say; see [`Self::current`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cfg_from_1: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<f64>,
}

impl ModelDefaults {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The defaults of a model of `arch` in the numbers of now: the alphas counted the CFG of Z-Image and Krea 2 from 0,
    /// one lower than on every other model.
    pub fn current(mut self, arch: Option<&ArchId>) -> Self {
        let was_lower = arch.is_some_and(|a| {
            ["zimage", "krea2"]
                .iter()
                .any(|f| a.is_within(&ArchId::new(*f)))
        });
        if let Some(cfg) = self.cfg.as_mut().filter(|_| was_lower && !self.cfg_from_1) {
            *cfg += 1.0;
            self.cfg_from_1 = true;
        }
        self
    }
}

/// The Civitai model version a file belongs to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CivitaiRef {
    pub model_id: Option<u64>,
    pub version_id: Option<u64>,
    pub model_name: Option<String>,
    pub version_name: Option<String>,
}

impl CivitaiRef {
    /// The model page on civitai.com (the version selected).
    pub fn url(&self) -> Option<String> {
        let model = self.model_id?;
        Some(match self.version_id {
            Some(v) => format!("https://{CIVITAI_HOST}/models/{model}?modelVersionId={v}"),
            None => format!("https://{CIVITAI_HOST}/models/{model}"),
        })
    }

    /// "Model name · version name".
    pub fn label(&self) -> String {
        match (&self.model_name, &self.version_name) {
            (Some(m), Some(v)) => format!("{m} · {v}"),
            (Some(m), None) => m.clone(),
            (None, Some(v)) => v.clone(),
            (None, None) => self
                .model_id
                .map(|m| format!("model {m}"))
                .unwrap_or_default(),
        }
    }
}

/// Everything the sidecars and the header say about one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelInfo {
    /// The preview image, when one exists beside the model.
    pub preview: Option<PathBuf>,
    /// The user's notes (`<stem>.json` `notes`).
    pub notes: String,
    /// Trigger words the user set (`activation text`, comma separated).
    pub user_words: Vec<String>,
    /// Civitai's trained words.
    pub civitai_words: Vec<String>,
    /// From the safetensors header: `modelspec.trigger_phrase` and `ss_output_name`.
    pub embedded_words: Vec<String>,
    /// The most frequent training caption tags (`ss_tag_frequency`), most frequent first.
    pub top_tags: Vec<String>,
    /// The base model a sidecar or the header names ("SDXL 1.0", "Flux.1 D", …).
    pub base_model: Option<String>,
    /// A plain-text description (HTML removed).
    pub description: Option<String>,
    pub civitai: Option<CivitaiRef>,
    pub defaults: ModelDefaults,
    /// Where notes, trigger words and defaults are saved (`<stem>.json`).
    pub sidecar: PathBuf,
}

impl ModelInfo {
    /// The trigger words to offer, without duplicates (case-insensitive): the user's, Civitai's,
    /// then the header's.
    pub fn trigger_words(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for w in self
            .user_words
            .iter()
            .chain(&self.civitai_words)
            .chain(&self.embedded_words)
        {
            if !out.iter().any(|o| o.eq_ignore_ascii_case(w)) {
                out.push(w.clone());
            }
        }
        out
    }
}

/// What the user edits in the sidebar; saved into `<stem>.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UserEdits {
    pub notes: String,
    pub trigger_words: Vec<String>,
    pub defaults: ModelDefaults,
}

/// `<dir>/<stem><suffix>` for a model file or folder.
pub fn sidecar_path(model: &Path, suffix: &str) -> PathBuf {
    named(model, model.is_dir(), suffix)
}

fn named(model: &Path, folder: bool, suffix: &str) -> PathBuf {
    let name = if folder {
        model.file_name()
    } else {
        model.file_stem()
    };
    let name = name
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    model.with_file_name(format!("{name}{suffix}"))
}

/// The user sidecar (`<stem>.json`).
pub fn user_sidecar(model: &Path) -> PathBuf {
    sidecar_path(model, ".json")
}

/// The Civitai sidecar (`<stem>.civitai.info`).
pub fn civitai_sidecar(model: &Path) -> PathBuf {
    sidecar_path(model, ".civitai.info")
}

thread_local! {
    static ASKED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How often this thread has asked the disk about a model or a file beside it. For tests.
#[doc(hidden)]
pub fn disk_questions() -> u64 {
    ASKED.with(|n| n.get())
}

fn asked() {
    ASKED.with(|n| n.set(n.get() + 1));
}

fn metadata(path: &Path) -> Option<fs::Metadata> {
    asked();
    fs::metadata(path).ok()
}

/// A file name as the file system compares it (Windows does not tell capitals apart).
fn folded(name: &OsStr) -> OsString {
    match cfg!(windows) {
        true => name.to_string_lossy().to_lowercase().into(),
        false => name.to_owned(),
    }
}

/// The names in one folder, and which of them are folders.
type Listing = HashMap<OsString, bool>;

fn list(dir: &Path) -> Option<Listing> {
    asked();
    let entries = fs::read_dir(dir).ok()?;
    let names = entries.map(|e| {
        let e = e.ok()?;
        let kind = e.file_type().ok()?;
        let dir = match kind.is_symlink() {
            true => metadata(&e.path()).is_some_and(|m| m.is_dir()),
            false => kind.is_dir(),
        };
        Some((folded(&e.file_name()), dir))
    });
    // A listing that broke off says nothing about what is not in it.
    names.collect()
}

/// A model and what stands around it, as far as that is known without asking for each name.
struct Beside<'a> {
    model: &'a Path,
    folder: bool,
    listing: Option<&'a Listing>,
}

impl<'a> Beside<'a> {
    fn of(model: &'a Path, listing: Option<&'a Listing>) -> Self {
        let name = model.file_name().map(folded);
        let folder = match listing.zip(name) {
            Some((l, name)) => l.get(&name).copied().unwrap_or(false),
            None => metadata(model).is_some_and(|m| m.is_dir()),
        };
        Self {
            model,
            folder,
            listing,
        }
    }

    /// [`sidecar_path`], when a file of that name may be there.
    fn file(&self, suffix: &str) -> Option<PathBuf> {
        self.may(named(self.model, self.folder, suffix))
    }

    fn may(&self, path: PathBuf) -> Option<PathBuf> {
        let there = self.listing.is_none_or(|l| {
            path.file_name()
                .is_some_and(|name| l.contains_key(&folded(name)))
        });
        there.then_some(path)
    }

    fn previews(&self) -> impl Iterator<Item = Option<PathBuf>> {
        [".preview.", "."].iter().flat_map(move |mid| {
            PREVIEW_EXTENSIONS
                .iter()
                .map(move |ext| self.file(&format!("{mid}{ext}")))
        })
    }

    fn preview(&self) -> Option<PathBuf> {
        self.previews()
            .flatten()
            .find(|p| metadata(p).is_some_and(|m| m.is_file()))
    }
}

/// The preview image beside a model: `<stem>.preview.<ext>` first, then `<stem>.<ext>`.
pub fn preview_path(model: &Path) -> Option<PathBuf> {
    Beside::of(model, None).preview()
}

/// Reads every sidecar and the safetensors metadata of a model. Missing or unreadable files count
/// as empty; this never fails.
pub fn read(model: &Path) -> ModelInfo {
    read_beside(&Beside::of(model, None))
}

fn read_beside(beside: &Beside) -> ModelInfo {
    let model = beside.model;
    let mut info = ModelInfo {
        sidecar: named(model, beside.folder, ".json"),
        preview: beside.preview(),
        ..Default::default()
    };
    let object = |suffix| beside.file(suffix).and_then(|p| read_object(&p));
    let user = object(".json");
    let civitai = object(".civitai.info");
    let manager = object(".metadata.json");
    let meta = if !beside.folder && is_safetensors(model) {
        asked();
        safetensors_metadata(model).unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    if let Some(u) = &user {
        info.notes = str_of(u, "notes").unwrap_or_default();
        info.user_words = split_words(&str_of(u, "activation text").unwrap_or_default());
        info.defaults = u
            .get("graft")
            .and_then(|g| g.get("defaults"))
            .and_then(|d| serde_json::from_value(d.clone()).ok())
            .unwrap_or_default();
    }
    if info.notes.is_empty()
        && let Some(m) = &manager
    {
        info.notes = str_of(m, "notes").unwrap_or_default();
    }
    // The Civitai version: our own lookup first, then LoRA Manager's copy.
    let version = civitai.clone().or_else(|| {
        manager
            .as_ref()
            .and_then(|m| m.get("civitai")?.as_object().cloned())
    });
    if let Some(v) = &version {
        info.civitai_words = v
            .get("trainedWords")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .flat_map(split_words)
                    .collect()
            })
            .unwrap_or_default();
        let r = civitai_ref(v);
        if r != CivitaiRef::default() {
            info.civitai = Some(r);
        }
    }
    info.embedded_words = split_words(
        meta.get("modelspec.trigger_phrase")
            .map_or("", String::as_str),
    );
    if let Some(name) = meta
        .get("ss_output_name")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        info.embedded_words.push(name.to_owned());
    }
    info.top_tags = meta
        .get("ss_tag_frequency")
        .map(|s| top_tags(s, TOP_TAGS))
        .unwrap_or_default();

    let unknown = |s: &String| !s.trim().is_empty() && !s.eq_ignore_ascii_case("unknown");
    info.base_model = user
        .as_ref()
        .and_then(|u| str_of(u, "sd version"))
        .filter(unknown)
        .or_else(|| {
            version
                .as_ref()
                .and_then(|v| str_of(v, "baseModel"))
                .filter(unknown)
        })
        .or_else(|| {
            manager
                .as_ref()
                .and_then(|m| str_of(m, "base_model"))
                .filter(unknown)
        })
        .or_else(|| meta.get("modelspec.architecture").cloned().filter(unknown))
        .or_else(|| meta.get("ss_base_model_version").cloned().filter(unknown));
    info.description = user
        .as_ref()
        .and_then(|u| str_of(u, "description"))
        .or_else(|| version.as_ref().and_then(|v| str_of(v, "description")))
        .or_else(|| {
            version.as_ref().and_then(|v| {
                v.get("model")?
                    .as_object()
                    .and_then(|m| str_of(m, "description"))
            })
        })
        .map(|d| plain_text(&d))
        .filter(|d| !d.is_empty());
    info
}

/// What `read_cached` compares to decide whether a cached read is still current: the size and
/// modification time of the model and of every sidecar it may have (absent files count too).
type Stamp = Vec<Option<(u64, std::time::SystemTime)>>;

fn stamp(beside: &Beside) -> Stamp {
    let sidecars = [".json", ".civitai.info", ".metadata.json"].map(|s| beside.file(s));
    std::iter::once(Some(beside.model.to_path_buf()))
        .chain(sidecars)
        .chain(beside.previews())
        .map(|p| metadata(&p?).and_then(|m| Some((m.len(), m.modified().ok()?))))
        .collect()
}

type Cache =
    std::sync::Mutex<std::collections::HashMap<PathBuf, (Stamp, std::sync::Arc<ModelInfo>)>>;

fn cache() -> &'static Cache {
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// [`read`], kept per model while the model file and its sidecars are unchanged (size and
/// modification time), so lists that show many models (the LoRA picker) read each one once: a
/// cached entry costs a few `stat` calls. Saving, a Civitai lookup or another tool writing a
/// sidecar changes its stamp, and the next call reads again.
pub fn read_cached(model: &Path) -> std::sync::Arc<ModelInfo> {
    cached(&Beside::of(model, None))
}

/// [`read_cached`] of many models, in their order, with one listing of each folder instead of a
/// question for every name a sidecar might have.
pub fn read_all(models: &[PathBuf]) -> Vec<std::sync::Arc<ModelInfo>> {
    let mut folders: HashMap<&Path, Option<Listing>> = HashMap::new();
    let read = models.iter().map(|model| {
        let listing = model.parent().and_then(|dir| {
            let listed = folders.entry(dir).or_insert_with(|| list(dir));
            listed.as_ref()
        });
        cached(&Beside::of(model, listing))
    });
    read.collect()
}

fn cached(beside: &Beside) -> std::sync::Arc<ModelInfo> {
    let model = beside.model;
    let now = stamp(beside);
    if let Some((s, info)) = cache().lock().ok().and_then(|c| c.get(model).cloned())
        && s == now
    {
        return info;
    }
    let info = std::sync::Arc::new(read_beside(beside));
    if let Ok(mut c) = cache().lock() {
        c.insert(model.to_path_buf(), (now, info.clone()));
    }
    info
}

/// Only the per-model defaults (one small file read): what the picker applies.
pub fn read_defaults(model: &Path) -> ModelDefaults {
    read_object(&user_sidecar(model))
        .and_then(|u| u.get("graft")?.get("defaults").cloned())
        .and_then(|d| serde_json::from_value(d).ok())
        .unwrap_or_default()
}

/// Saves notes, trigger words and defaults into `<stem>.json`, keeping every other key. An existing
/// file that is not a JSON object is left alone and reported.
pub fn save_user(model: &Path, edits: &UserEdits) -> io::Result<PathBuf> {
    let path = user_sidecar(model);
    let mut obj = match fs::read(&path) {
        Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
            Ok(Value::Object(o)) => o,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "{} is not a JSON object; it was left unchanged",
                        file_name(&path)
                    ),
                ));
            }
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => Map::new(),
        Err(e) => return Err(e),
    };
    set_or_remove(
        &mut obj,
        "notes",
        (!edits.notes.trim().is_empty()).then(|| Value::from(edits.notes.trim_end())),
    );
    let words: Vec<&str> = edits
        .trigger_words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .collect();
    set_or_remove(
        &mut obj,
        "activation text",
        (!words.is_empty()).then(|| Value::from(words.join(", "))),
    );
    let mut graft = obj
        .remove("graft")
        .and_then(|g| g.as_object().cloned())
        .unwrap_or_default();
    let defaults = ModelDefaults {
        cfg_from_1: edits.defaults.cfg.is_some(),
        ..edits.defaults.clone()
    };
    set_or_remove(
        &mut graft,
        "defaults",
        (!defaults.is_empty()).then(|| serde_json::to_value(&defaults).unwrap_or_default()),
    );
    if !graft.is_empty() {
        obj.insert("graft".into(), Value::Object(graft));
    }
    let mut bytes = serde_json::to_vec_pretty(&Value::Object(obj)).map_err(io::Error::other)?;
    bytes.push(b'\n');
    fs_util::write_atomic(&path, &bytes)?;
    Ok(path)
}

fn set_or_remove(obj: &mut Map<String, Value>, key: &str, value: Option<Value>) {
    match value {
        Some(v) => {
            obj.insert(key.to_owned(), v);
        }
        None => {
            obj.remove(key);
        }
    }
}

/// What a Civitai lookup found and saved.
#[derive(Clone, Debug, PartialEq)]
pub struct CivitaiFound {
    pub reference: CivitaiRef,
    /// The preview saved beside the model (or the one already there).
    pub preview: Option<PathBuf>,
    /// Why no preview was saved, when the lookup found the model but not a usable image.
    pub preview_note: Option<String>,
}

/// Looks a file up on Civitai by its SHA-256 (the only thing sent), saves the answer as
/// `<stem>.civitai.info` and, when the model has no preview yet, its first safe-for-work image as
/// `<stem>.preview.<ext>`. `Ok(None)`: Civitai does not know the file. Called only on a user action.
pub fn civitai_lookup(
    agent: &ureq::Agent,
    model: &Path,
    sha256: &str,
) -> Result<Option<CivitaiFound>, String> {
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("the file has no SHA-256 yet".into());
    }
    let url = format!("https://{CIVITAI_HOST}/api/v1/model-versions/by-hash/{sha256}");
    let mut resp = agent
        .get(&url)
        .header("Accept", "application/json")
        .call()
        .map_err(|e| format!("{CIVITAI_HOST}: {e}"))?;
    match resp.status().as_u16() {
        200 => {}
        404 => return Ok(None),
        429 => {
            return Err(format!(
                "{CIVITAI_HOST} is rate limiting requests; try again in a minute"
            ));
        }
        s => return Err(format!("{CIVITAI_HOST} answered HTTP {s}")),
    }
    let body = resp
        .body_mut()
        .with_config()
        .limit(CIVITAI_JSON_LIMIT)
        .read_to_vec()
        .map_err(|e| format!("reading the {CIVITAI_HOST} answer: {e}"))?;
    let Ok(Value::Object(version)) = serde_json::from_slice::<Value>(&body) else {
        return Err(format!(
            "{CIVITAI_HOST} sent an answer that is not a model version"
        ));
    };
    let mut bytes =
        serde_json::to_vec_pretty(&Value::Object(version.clone())).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    let info_path = civitai_sidecar(model);
    fs_util::write_atomic(&info_path, &bytes)
        .map_err(|e| format!("saving {}: {e}", file_name(&info_path)))?;
    let (preview, preview_note) = match preview_path(model) {
        Some(p) => (Some(p), None),
        None => match civitai_preview(agent, model, &version) {
            Ok(Some(p)) => (Some(p), None),
            Ok(None) => (
                None,
                Some("Civitai has no safe-for-work preview image for this version".to_owned()),
            ),
            Err(e) => (None, Some(format!("the preview image was not saved: {e}"))),
        },
    };
    Ok(Some(CivitaiFound {
        reference: civitai_ref(&version),
        preview,
        preview_note,
    }))
}

/// Saves the first still image of a Civitai version rated PG (`nsfwLevel` 1) as the preview.
fn civitai_preview(
    agent: &ureq::Agent,
    model: &Path,
    version: &Map<String, Value>,
) -> Result<Option<PathBuf>, String> {
    let images = version
        .get("images")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let pick = images.iter().find(|im| {
        let still = im
            .get("type")
            .and_then(Value::as_str)
            .is_none_or(|t| t == "image");
        let safe = match im.get("nsfwLevel") {
            Some(level) => level.as_u64() == Some(1),
            None => im.get("nsfw").is_some_and(|n| n == false || n == "None"),
        };
        still && safe
    });
    let Some(url) = pick.and_then(|im| im.get("url")?.as_str()) else {
        return Ok(None);
    };
    if !civitai_url(url) {
        return Err("the image is not on civitai.com".into());
    }
    let mut resp = agent.get(url).call().map_err(|e| e.to_string())?;
    if resp.status().as_u16() != 200 {
        return Err(format!(
            "the image host answered HTTP {}",
            resp.status().as_u16()
        ));
    }
    let mime = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = resp
        .body_mut()
        .with_config()
        .limit(PREVIEW_LIMIT)
        .read_to_vec()
        .map_err(|e| e.to_string())?;
    let ext = image_extension(&bytes, &mime).ok_or("the image is not PNG, JPEG or WebP")?;
    let path = sidecar_path(model, &format!(".preview.{ext}"));
    fs_util::write_atomic(&path, &bytes)
        .map_err(|e| format!("saving {}: {e}", file_name(&path)))?;
    Ok(Some(path))
}

/// True for https URLs on civitai.com or one of its subdomains (image.civitai.com).
fn civitai_url(url: &str) -> bool {
    let rest = url.strip_prefix("https://").unwrap_or("");
    let host = rest.split(['/', '?', '#', ':']).next().unwrap_or_default();
    host == CIVITAI_HOST || host.ends_with(".civitai.com")
}

/// The extension of an image by its magic bytes (the content type only breaks no tie).
fn image_extension(bytes: &[u8], _mime: &str) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else {
        None
    }
}

fn civitai_ref(v: &Map<String, Value>) -> CivitaiRef {
    CivitaiRef {
        model_id: v.get("modelId").and_then(Value::as_u64),
        version_id: v.get("id").and_then(Value::as_u64),
        model_name: v
            .get("model")
            .and_then(|m| m.get("name")?.as_str())
            .map(str::to_owned),
        version_name: v.get("name").and_then(Value::as_str).map(str::to_owned),
    }
}

/// The `__metadata__` table of a safetensors header (string values only); the tensors are skipped.
pub fn safetensors_metadata(path: &Path) -> io::Result<BTreeMap<String, String>> {
    #[derive(Deserialize)]
    struct Head {
        #[serde(rename = "__metadata__", default)]
        metadata: BTreeMap<String, Value>,
    }
    let mut f = File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len == 0 || len > HEADER_LIMIT || len > f.metadata()?.len().saturating_sub(8) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors header length out of range",
        ));
    }
    let mut json = vec![0u8; len as usize];
    f.read_exact(&mut json)?;
    let head: Head =
        serde_json::from_slice(&json).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(head
        .metadata
        .into_iter()
        .filter_map(|(k, v)| Some((k, v.as_str()?.to_owned())))
        .collect())
}

/// The most frequent tags of a kohya `ss_tag_frequency` value (`{dataset: {tag: count}}`), summed
/// over datasets; ties keep the name order.
pub fn top_tags(json: &str, n: usize) -> Vec<String> {
    let Ok(Value::Object(sets)) = serde_json::from_str::<Value>(json) else {
        return Vec::new();
    };
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for tags in sets.values().filter_map(Value::as_object) {
        for (tag, count) in tags {
            let tag = tag.trim();
            if !tag.is_empty() {
                *counts.entry(tag.to_owned()).or_default() += count.as_u64().unwrap_or(0);
            }
        }
    }
    let mut ranked: Vec<(String, u64)> = counts.into_iter().collect();
    ranked.sort_by_key(|r| std::cmp::Reverse(r.1));
    ranked.into_iter().take(n).map(|(t, _)| t).collect()
}

/// Comma-separated words, trimmed, empty ones dropped.
pub fn split_words(s: &str) -> Vec<String> {
    s.split(',')
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// HTML to plain text: tags dropped (block tags become line breaks), the common entities decoded,
/// runs of blank lines folded.
pub fn plain_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let Some(end) = rest[start..].find('>') else {
            rest = "";
            break;
        };
        let tag = rest[start + 1..start + end]
            .trim_start_matches('/')
            .to_ascii_lowercase();
        let name = tag
            .split(|c: char| !c.is_ascii_alphanumeric())
            .next()
            .unwrap_or("");
        if matches!(
            name,
            "p" | "br" | "li" | "div" | "h1" | "h2" | "h3" | "h4" | "ul" | "ol"
        ) {
            out.push('\n');
        }
        rest = &rest[start + end + 1..];
    }
    out.push_str(rest);
    let decoded = out
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    let mut text = String::new();
    let mut blank = 0;
    for line in decoded.lines().map(str::trim) {
        if line.is_empty() {
            blank += 1;
            continue;
        }
        if !text.is_empty() {
            text.push_str(if blank > 0 { "\n\n" } else { "\n" });
        }
        text.push_str(line);
        blank = 0;
    }
    text
}

fn is_safetensors(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        && path.is_file()
}

fn read_object(path: &Path) -> Option<Map<String, Value>> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > JSON_LIMIT {
        return None;
    }
    match serde_json::from_slice(&fs::read(path).ok()?).ok()? {
        Value::Object(o) => Some(o),
        _ => None,
    }
}

fn str_of(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-sidecar-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A minimal safetensors file: one empty tensor and the given metadata.
    fn write_safetensors(path: &Path, meta: &[(&str, &str)]) {
        let meta: Map<String, Value> = meta
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::from(*v)))
            .collect();
        let head = serde_json::json!({"__metadata__": meta, "w": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}});
        let json = serde_json::to_vec(&head).unwrap();
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&json);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn reads_every_source_and_saves_keeping_other_keys() {
        let dir = temp_dir("read");
        let model = dir.join("style.v2.safetensors");
        let freq = r#"{"10_set": {"red hat": 3, "blue sky": 9}, "2_other": {"red hat": 8}}"#;
        write_safetensors(
            &model,
            &[
                ("modelspec.trigger_phrase", "stylex, painted"),
                ("ss_output_name", "style_v2"),
                ("ss_tag_frequency", freq),
                ("ss_base_model_version", "sdxl_base_v1-0"),
            ],
        );
        fs::write(
            dir.join("style.v2.json"),
            r#"{"activation text": "Stylex", "preferred weight": 0.8, "sd version": "Unknown"}"#,
        )
        .unwrap();
        fs::write(dir.join("style.v2.civitai.info"), r#"{"id": 7, "modelId": 3, "name": "v2", "model": {"name": "Style"}, "trainedWords": ["stylex, sketch"], "baseModel": "SDXL 1.0", "description": "<p>Hi &amp; bye</p><p>two</p>"}"#).unwrap();
        fs::write(dir.join("style.v2.preview.png"), b"x").unwrap();

        let info = read(&model);
        assert_eq!(
            info.trigger_words(),
            ["Stylex", "sketch", "painted", "style_v2"]
        );
        assert_eq!(info.top_tags, ["red hat", "blue sky"]);
        assert_eq!(info.base_model.as_deref(), Some("SDXL 1.0"));
        assert_eq!(info.description.as_deref(), Some("Hi & bye\n\ntwo"));
        assert_eq!(info.preview, Some(dir.join("style.v2.preview.png")));
        let c = info.civitai.clone().unwrap();
        assert_eq!(
            c.url().as_deref(),
            Some("https://civitai.com/models/3?modelVersionId=7")
        );
        assert_eq!(c.label(), "Style · v2");

        let defaults = ModelDefaults {
            sampler: Some("euler".into()),
            steps: Some(8),
            cfg: Some(1.0),
            ..Default::default()
        };
        let edits = UserEdits {
            notes: "fast".into(),
            trigger_words: vec!["Stylex".into(), " ".into(), "ink".into()],
            defaults: defaults.clone(),
        };
        save_user(&model, &edits).unwrap();
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("style.v2.json")).unwrap()).unwrap();
        assert_eq!(saved["preferred weight"], 0.8);
        assert_eq!(saved["activation text"], "Stylex, ink");
        assert_eq!(saved["notes"], "fast");
        let saved = ModelDefaults {
            cfg_from_1: true,
            ..defaults
        };
        assert_eq!(read_defaults(&model), saved);
        assert_eq!(read(&model).notes, "fast");

        // Clearing everything removes Graft's keys and leaves the rest.
        save_user(&model, &UserEdits::default()).unwrap();
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("style.v2.json")).unwrap()).unwrap();
        assert!(saved.get("graft").is_none() && saved.get("notes").is_none());
        assert_eq!(saved["preferred weight"], 0.8);

        // A sidecar that is not an object is never overwritten.
        fs::write(dir.join("style.v2.json"), "[1]").unwrap();
        assert!(save_user(&model, &edits).is_err());
        assert_eq!(
            fs::read_to_string(dir.join("style.v2.json")).unwrap(),
            "[1]"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn many_models_are_read_from_one_listing_of_their_folder() {
        let dir = temp_dir("listing");
        let models: Vec<PathBuf> = (0..50)
            .map(|i| dir.join(format!("m{i}.safetensors")))
            .collect();
        for model in &models {
            write_safetensors(model, &[("ss_output_name", "x")]);
        }
        fs::write(dir.join("m3.json"), r#"{"notes": "third"}"#).unwrap();
        fs::write(dir.join("m4.preview.png"), b"x").unwrap();
        let before = disk_questions();
        let all = read_all(&models);
        // The listing, then per model its own size and header, and what is there beside it.
        let asked = disk_questions() - before;
        assert!(asked <= 1 + 2 * 50 + 4, "{asked}");
        assert_eq!(all[3].notes, "third");
        assert_eq!(all[4].preview, Some(dir.join("m4.preview.png")));
        assert_eq!(*all[5], read(&models[5]));
        assert_eq!(*all[3], read(&models[3]));

        fs::write(dir.join("m3.json"), r#"{"notes": "changed by hand"}"#).unwrap();
        assert_eq!(read_all(&models)[3].notes, "changed by hand");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cfg_an_alpha_saved_for_z_image_or_krea_2_is_one_lower() {
        let cfg = |text: &str, arch: &str| {
            let d: ModelDefaults = serde_json::from_str(text).unwrap();
            d.current(Some(&ArchId::new(arch))).cfg
        };
        assert_eq!(cfg(r#"{"cfg": 0}"#, "zimage"), Some(1.0));
        assert_eq!(cfg(r#"{"cfg": 3.5}"#, "krea2"), Some(4.5));
        assert_eq!(
            cfg(r#"{"cfg": 3.5, "cfg_from_1": true}"#, "krea2"),
            Some(3.5)
        );
        assert_eq!(cfg(r#"{"cfg": 6}"#, "sdxl"), Some(6.0));
        assert_eq!(cfg(r#"{"steps": 8}"#, "zimage"), None);
    }

    #[test]
    fn helpers() {
        assert!(civitai_url("https://image.civitai.com/x/y.jpeg"));
        assert!(!civitai_url("https://civitai.com.evil.example/x"));
        assert!(!civitai_url("http://civitai.com/x"));
        assert_eq!(image_extension(b"RIFF\0\0\0\0WEBPVP8 ", ""), Some("webp"));
        assert_eq!(split_words(" a, ,b "), ["a", "b"]);
        assert_eq!(
            sidecar_path(Path::new("/m/a.b.safetensors"), ".json"),
            PathBuf::from("/m/a.b.json")
        );
    }
}
