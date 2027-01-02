//! The user's own templates: plain workflow files in the folder `templates` of Graft's data, each with its picture beside
//! it under the same name. The name of the file is the name of the template. A file put there by hand is one too; one that
//! cannot be read is named with the reason.

use super::{TemplateModel, anchor_inputs, matches, models_of};
use crate::PublishTrust;
use crate::trash_bin::{self, Bin};
use graft_graph::GraphDoc;
use graft_types::{docfile, fs_util};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

/// The folder in Graft's data.
pub const FOLDER: &str = "templates";
/// Before the name of one of the user's where Graft's own stand beside it. No file name holds a slash, so the two never clash.
pub const YOURS: &str = "yours/";
/// The endings a picture beside a template may have; Graft writes the first.
const PICTURES: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
/// A larger file is no workflow.
const MAX_BYTES: u64 = 16 << 20;
/// Longer names do not fit every system together with the ending and the folder.
const MAX_CHARS: usize = 100;
const MAX_NAME_BYTES: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub struct Own {
    pub path: PathBuf,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub models: Vec<TemplateModel>,
    /// The model files its nodes name: for the search on this computer, never for an agent.
    pub files: Vec<String>,
    pub picture: Option<PathBuf>,
    pub saved: SystemTime,
}

/// A file in the folder that is no template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Broken {
    pub path: PathBuf,
    pub title: String,
    pub why: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwnList {
    /// Newest first.
    pub templates: Vec<Own>,
    pub broken: Vec<Broken>,
}

/// Why nothing was saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotSaved {
    /// The name cannot be used.
    Name(String),
    /// There is one of this name; it is called so.
    Taken(String),
    Failed(String),
}

/// What went to the trash together, for [`restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trashed {
    files: Vec<PathBuf>,
    since: i64,
}

type Read = Result<Own, String>;
/// When the file was written, how long it was, and what was in it.
type Known = (SystemTime, u64, Read);

/// What was read of a file, while it stays as it is: a list of hundreds is read once.
static READ: LazyLock<Mutex<HashMap<PathBuf, Known>>> = LazyLock::new(Mutex::default);

/// The folder of templates in Graft's data, in the form documents are opened under.
pub fn folder(data_dir: &Path) -> PathBuf {
    let dir = data_dir.join(FOLDER);
    match dir.exists() {
        true => docfile::canonical(dir),
        false => docfile::canonical(data_dir).join(FOLDER),
    }
}

/// The templates in `dir`. None when the folder is not there.
pub fn list(dir: &Path) -> OwnList {
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    let names: HashSet<&Path> = entries.iter().map(PathBuf::as_path).collect();
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    read.retain(|path, _| path.parent() != Some(dir) || names.contains(path.as_path()));
    let mut out = OwnList::default();
    for path in &entries {
        let hidden = path
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'));
        if hidden || !docfile::is_workflow_file(path) {
            continue;
        }
        let Ok(meta) = path
            .metadata()
            .and_then(|m| Ok((m.modified()?, m.len(), m.is_file())))
        else {
            continue;
        };
        let (at, len, true) = meta else { continue };
        let known = read.get(path).filter(|(a, l, _)| (*a, *l) == (at, len));
        let found = match known {
            Some((.., found)) => found.clone(),
            None => {
                let found = look(path, at);
                read.insert(path.clone(), (at, len, found.clone()));
                found
            }
        };
        let title = docfile::stem(path).unwrap_or_default();
        match found {
            Ok(own) => out.templates.push(Own {
                picture: places(path).find(|p| names.contains(p.as_path())),
                ..own
            }),
            Err(why) => out.broken.push(Broken {
                path: path.clone(),
                title,
                why,
            }),
        }
    }
    out.templates
        .sort_by_cached_key(|t| (std::cmp::Reverse(t.saved), t.title.to_lowercase()));
    out.broken.sort_by_cached_key(|b| b.title.to_lowercase());
    out
}

fn read_doc(path: &Path) -> Result<GraphDoc, String> {
    let len = path.metadata().map_err(|e| e.to_string())?.len();
    if len > MAX_BYTES {
        return Err(format!(
            "{} is more than a workflow may be",
            fs_util::size_label(len)
        ));
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    GraphDoc::load(&text).map_err(|e| e.to_string())
}

fn look(path: &Path, saved: SystemTime) -> Read {
    let graph = read_doc(path)?;
    let (models, files) = models_of(&graph, graph.scopes());
    Ok(Own {
        path: path.to_path_buf(),
        title: docfile::stem(path).unwrap_or_default(),
        description: graph.meta.description,
        tags: graph.meta.tags,
        models,
        files,
        picture: None,
        saved,
    })
}

/// Where the picture of the template `path` can be.
fn places(path: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    let stem = docfile::stem(path).unwrap_or_default();
    PICTURES
        .iter()
        .map(move |ending| path.with_file_name(format!("{stem}.{ending}")))
}

/// Whether `path` is a file directly in the folder of templates.
pub fn is_in(dir: &Path, path: &Path) -> bool {
    path.parent() == Some(dir)
}

impl Own {
    /// The name an agent opens it by.
    pub fn name(&self) -> String {
        format!("{YOURS}{}", self.title)
    }

    /// A new document from what the file holds now, with the files it names beside it in full.
    pub fn new_document(&self) -> Result<GraphDoc, String> {
        let was = read_doc(&self.path)?;
        let id = was.id.clone();
        let trust = trust(self.path.parent());
        trust.iter().for_each(|t| t.arrived(&was));
        let mut graph = was.with_new_id();
        graph.meta.title = self.title.clone();
        trust
            .iter()
            .for_each(|t| t.copied(&id, &graph, self.path.parent()));
        if let Some(dir) = self.path.parent() {
            anchor_inputs(&mut graph, dir);
            bound_in_full(&mut graph, dir);
        }
        Ok(graph)
    }

    /// How well it fits a word, as [`super::search`] weighs Graft's own.
    pub(super) fn weight(&self, word: &str) -> usize {
        let models = || {
            let words = |m: &TemplateModel| [Some(m.kind.clone()), m.arch.clone()];
            self.models.iter().flat_map(words).flatten()
        };
        let tags = self.tags.iter().cloned().chain(models());
        matches(word, &[&self.title], tags, &self.description)
    }
}

/// The files an asset brings along, named relative to `dir`, in full.
pub fn bound_in_full(graph: &mut GraphDoc, dir: &Path) {
    for file in graph.assets.values_mut().flat_map(|a| &mut a.files) {
        if let Some(path) = &mut file.path
            && Path::new(&*path).is_relative()
            && let full = dir.join(&*path)
            && full.is_file()
        {
            *path = full.to_string_lossy().into_owned();
        }
    }
}

/// Names Windows keeps for devices, with any ending.
fn is_reserved(name: &str) -> bool {
    let head = name.split('.').next().unwrap_or_default().trim_end();
    let head = head.to_ascii_uppercase();
    let numbered = |of: &str| {
        let n = head.strip_prefix(of).unwrap_or_default();
        n.len() == 1 && n.chars().all(|c| c.is_ascii_digit() && c != '0')
    };
    matches!(head.as_str(), "CON" | "PRN" | "AUX" | "NUL") || numbered("COM") || numbered("LPT")
}

/// Why a template cannot be called `name`, on any system its file may be taken to.
pub fn name_problem(name: &str) -> Option<String> {
    if let Some(why) = docfile::name_problem(name) {
        return Some(why);
    }
    if name.chars().count() > MAX_CHARS || name.len() > MAX_NAME_BYTES {
        return Some("This name is too long.".into());
    }
    is_reserved(name)
        .then(|| format!("Windows keeps the name {name} for itself. Choose another one."))
}

/// A name that can be used, near `title`: what the dialog begins with.
pub fn usable_name(title: &str) -> String {
    let fine = |c: char| match docfile::name_problem(&format!("a{c}a")) {
        Some(_) => '-',
        None => c,
    };
    let mut name = String::new();
    for c in title.chars().map(fine).take(MAX_CHARS) {
        if name.len() + c.len_utf8() <= MAX_NAME_BYTES {
            name.push(c);
        }
    }
    let name = name.trim_matches([' ', '.']);
    match name {
        "" => "Template".into(),
        name if is_reserved(name) => format!("Template {name}"),
        name => name.to_owned(),
    }
}

/// The file in `dir` of a template called `name`, also in other letters: two names that differ only so are one file on
/// Windows.
pub fn taken(dir: &Path, name: &str) -> Option<PathBuf> {
    let want = name.to_lowercase();
    let mut all = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path());
    all.find(|p| {
        docfile::is_workflow_file(p) && docfile::stem(p).is_some_and(|s| s.to_lowercase() == want)
    })
}

/// The pictures that belong to `path` and are there.
fn pictures_of(path: &Path) -> Vec<PathBuf> {
    places(path).filter(|p| p.is_file()).collect()
}

/// What is remembered of where workflows came from, beside the folder of templates.
fn trust(dir: Option<&Path>) -> Option<PublishTrust> {
    dir.and_then(Path::parent).map(PublishTrust::new)
}

fn failed(e: std::io::Error) -> NotSaved {
    NotSaved::Failed(e.to_string())
}

/// Saves `graph` as the template `name`, with a picture (a PNG) or none. One of the same name goes to the trash when
/// `replace` says so; it stays where it is when the new one cannot be written.
pub fn save(
    dir: &Path,
    name: &str,
    graph: &GraphDoc,
    picture: Option<&[u8]>,
    replace: bool,
    bin: &Bin,
) -> Result<PathBuf, NotSaved> {
    if let Some(why) = name_problem(name) {
        return Err(NotSaved::Name(why));
    }
    let old = taken(dir, name);
    if let Some(old) = old.as_ref().filter(|_| !replace) {
        return Err(NotSaved::Taken(docfile::stem(old).unwrap_or_default()));
    }
    let path = dir.join(format!("{name}{}", docfile::SUFFIX));
    let from = graph.id.clone();
    let mut graph = graph.clone().with_new_id();
    graph.meta.title = name.to_owned();
    for scope in graph.layout.0.values_mut() {
        scope.viewport = None;
    }
    // Both are on the disk before the old one goes.
    let waiting = |ending: &str| dir.join(format!(".{}.{ending}", graph.id));
    let (new, new_picture) = (waiting("new"), waiting("picture"));
    let write = || {
        fs_util::write_atomic(&new, graph.to_json_pretty().as_bytes())?;
        picture.map_or(Ok(()), |png| fs_util::write_atomic(&new_picture, png))
    };
    let clear = |e| {
        let _ = std::fs::remove_file(&new);
        let _ = std::fs::remove_file(&new_picture);
        e
    };
    write().map_err(failed).map_err(clear)?;
    let mut gone: Vec<PathBuf> = old.iter().cloned().collect();
    gone.extend(pictures_of(old.as_deref().unwrap_or(&path)));
    let since = trash_bin::now();
    if !gone.is_empty() {
        bin.delete(&gone).map_err(NotSaved::Failed).map_err(clear)?;
    }
    let place = || {
        if picture.is_some() {
            fs_util::rename(
                &new_picture,
                &path.with_file_name(format!("{name}.{}", PICTURES[0])),
            )?;
        }
        fs_util::rename(&new, &path)
    };
    place().map_err(|e| {
        for half in pictures_of(&path).iter().filter(|_| picture.is_some()) {
            let _ = std::fs::remove_file(half);
        }
        if !gone.is_empty()
            && let Err(e) = bin.restore(std::slice::from_ref(&gone), since)
        {
            tracing::warn!("the template that was there did not come back: {e}");
        }
        clear(failed(e))
    })?;
    // A template made of a workflow from elsewhere is from there too, any other one is the user's own.
    if let Some(trust) = trust(Some(dir)) {
        trust.copied(&from, &graph, None);
        trust.saved(&graph);
    }
    Ok(path)
}

/// The file of a template went from `from` to `to`: its picture goes along.
pub fn renamed(from: &Path, to: &Path) {
    let stem = docfile::stem(to).unwrap_or_default();
    for old in pictures_of(from) {
        let ending = old.extension().unwrap_or_default().to_string_lossy();
        let new = to.with_file_name(format!("{stem}.{ending}"));
        if let Err(e) = fs_util::rename(&old, &new) {
            tracing::warn!("the picture of a template stayed behind: {e}");
        }
    }
}

/// Writes what the template is called and says of itself into its file, and nothing else of it.
pub fn describe(path: &Path, description: &str) -> Result<(), String> {
    let mut graph = read_doc(path)?;
    graph.meta.title = docfile::stem(path).unwrap_or_default();
    graph.meta.description = description.to_owned();
    fs_util::write_atomic(path, graph.to_json_pretty().as_bytes()).map_err(|e| e.to_string())
}

/// Gives the template another picture (a PNG), or none. The one before goes to the trash.
pub fn set_picture(path: &Path, picture: Option<&[u8]>, bin: &Bin) -> Result<(), String> {
    let old = pictures_of(path);
    if !old.is_empty() {
        bin.delete(&old)?;
    }
    let (Some(png), Some(new)) = (picture, places(path).next()) else {
        return Ok(());
    };
    fs_util::write_atomic(&new, png).map_err(|e| e.to_string())
}

/// Moves the template and its picture to the trash.
pub fn trash(path: &Path, bin: &Bin) -> Result<Trashed, String> {
    let mut files = vec![path.to_path_buf()];
    files.extend(pictures_of(path));
    let since = trash_bin::now();
    bin.delete(&files)?;
    Ok(Trashed { files, since })
}

pub fn restore(trashed: &Trashed, bin: &Bin) -> Result<(), String> {
    bin.restore(std::slice::from_ref(&trashed.files), trashed.since)
}

#[cfg(test)]
#[path = "own_tests.rs"]
mod tests;
