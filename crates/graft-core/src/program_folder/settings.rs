//! The settings after files moved: every path in them that led to the old place leads to the new one. That is
//! config.toml and the lists the app keeps (outputs, models, recent files, open tabs, folders, recovery files).

use super::{KEPT, moves::Step};
use crate::config::{Config, Layers};
use std::{
    io,
    path::{Path, PathBuf},
};
use toml_edit::{Formatted, Item, Value};

/// Settings that name a folder things are saved in or read from: when the folder is Graft's own and what the user
/// had in it moved, they name the folder it moved to.
const FOLDERS: [&str; 6] = [
    "outputs_dir",
    "workflows_dir",
    "recipes_dir",
    "wildcard_dirs",
    "download_dir",
    "path",
];

pub(super) fn repoint(steps: &[Step], layers: &Layers) -> io::Result<()> {
    let map = Map::new(steps);
    if let Some(file) = &layers.user_file {
        toml(file, &map, true)?;
    }
    let (config, _) = Config::load_from(layers).map_err(io::Error::other)?;
    let data = &config.data_dir;
    let beside = layers.user_file.as_deref().and_then(Path::parent);
    let dirs = [data.clone(), data.join("ui"), data.join("recovery")];
    for dir in beside
        .map(Path::to_path_buf)
        .into_iter()
        .chain(dirs)
        .chain([config.user_plugin_dir()])
    {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let kind = entry.file_type()?;
            // One file that cannot be read or written does not keep the others at the old place.
            let done = match path.extension().and_then(|e| e.to_str()) {
                _ if kind.is_symlink() => relink(&path, &map),
                Some("json") if kind.is_file() => json(&path, &map),
                Some("toml") if kind.is_file() => toml(&path, &map, false),
                _ => Ok(()),
            };
            if let Err(e) = done {
                tracing::warn!("{} keeps an old path: {e}", path.display());
            }
        }
    }
    if steps.iter().any(|s| data.starts_with(&s.to)) {
        renew_environments(data);
    }
    Ok(())
}

/// A Python environment holds its own path: without its record the next setup builds it again.
fn renew_environments(data: &Path) {
    for env in std::fs::read_dir(data.join("e"))
        .into_iter()
        .flatten()
        .flatten()
    {
        let _ = std::fs::remove_file(env.path().join("graft-env.json"));
    }
}

/// Old path to new path.
pub(super) struct Map {
    /// The old path as compared, and the new one.
    moves: Vec<(String, PathBuf)>,
    /// The program folders things were kept from, and where they are kept.
    folders: Vec<(String, PathBuf)>,
}

impl Map {
    pub fn new(steps: &[Step]) -> Self {
        let mut moves: Vec<_> = steps
            .iter()
            .map(|s| (plain(&s.was.to_string_lossy()), s.to.clone()))
            .collect();
        // The longest first: the most exact one counts.
        moves.sort_by_key(|(was, _)| std::cmp::Reverse(was.len()));
        let mut folders: Vec<(String, PathBuf)> = Vec::new();
        for step in steps {
            let Some(kept) = step.to.ancestors().find(|p| p.ends_with(KEPT)) else {
                continue;
            };
            let depth = step.to.strip_prefix(kept).map_or(0, |r| r.iter().count());
            if let Some(program) = step.was.ancestors().nth(depth) {
                let folder = (plain(&program.to_string_lossy()), kept.to_path_buf());
                if !folders.contains(&folder) {
                    folders.push(folder);
                }
            }
        }
        Self { moves, folders }
    }

    /// The new path of `text`, when it is a path that moved or one in a folder that did.
    pub fn of(&self, text: &str) -> Option<String> {
        let path = plain(text);
        self.moves
            .iter()
            .find_map(|(was, to)| Some(join(to, inside(&path, was)?, text)))
    }

    /// The same, and for a folder of Graft the place of what the user had in it.
    fn folder(&self, text: &str) -> Option<String> {
        let path = plain(text);
        self.of(text).or_else(|| {
            let (program, kept) = self
                .folders
                .iter()
                .find(|(program, _)| inside(&path, program).is_some())?;
            self.moves
                .iter()
                .any(|(was, _)| inside(was, &path).is_some_and(|r| !r.is_empty()))
                .then(|| join(kept, inside(&path, program).unwrap_or_default(), text))
        })
    }
}

/// How paths are compared: without the verbatim prefix and a separator at the end, on Windows in one case and
/// with one separator. It keeps every character's place.
fn plain(path: &str) -> String {
    if !cfg!(windows) {
        return path.trim_end_matches('/').to_owned();
    }
    let path = path.strip_prefix(r"\\?\").unwrap_or(path);
    path.replace('/', "\\")
        .trim_end_matches('\\')
        .to_ascii_lowercase()
}

/// What follows `dir` in `path`: nothing for the folder itself, else a separator and the rest.
fn inside<'a>(path: &'a str, dir: &str) -> Option<&'a str> {
    path.strip_prefix(dir)
        .filter(|rest| rest.is_empty() || rest.starts_with(std::path::MAIN_SEPARATOR))
}

/// `to` and the end of `text` that is as long as `rest`, with the separators of `text`.
fn join(to: &Path, rest: &str, text: &str) -> String {
    let slashes = cfg!(windows) && !text.contains('\\');
    let text = match cfg!(windows) {
        true => text.trim_end_matches(['/', '\\']),
        false => text.trim_end_matches('/'),
    };
    let to = to.to_string_lossy();
    let end = &text[text.len() - rest.len()..];
    match slashes {
        true => format!("{}{end}", to.replace('\\', "/")),
        false => format!("{to}{end}"),
    }
}

/// Writes a changed file with the rights and the time it had: by the time of a recovery file Graft tells whether the
/// workflow was saved after it.
fn write(path: &Path, text: &str) -> io::Result<()> {
    let before = std::fs::metadata(path)?;
    graft_types::fs_util::write_atomic_private(path, text.as_bytes())?;
    let file = std::fs::File::options().write(true).open(path)?;
    file.set_modified(before.modified()?)?;
    std::fs::set_permissions(path, before.permissions())
}

fn json(path: &Path, map: &Map) -> io::Result<()> {
    match json_text(&std::fs::read_to_string(path)?, map) {
        Some(text) => write(path, &text),
        None => Ok(()),
    }
}

/// The document with the paths in its strings changed and every other byte as it was; none when there is none.
pub(super) fn json_text(text: &str, map: &Map) -> Option<String> {
    let (mut out, mut rest, mut changed) = (String::with_capacity(text.len()), text, false);
    while let Some(start) = rest.find('"') {
        let mut escaped = false;
        let end = rest[start + 1..].find(|c| {
            let ends = c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            ends
        })?;
        let token = &rest[start..start + end + 2];
        out.push_str(&rest[..start]);
        let new = serde_json::from_str::<String>(token)
            .ok()
            .and_then(|s| map.of(&s))
            .and_then(|s| serde_json::to_string(&s).ok());
        changed |= new.is_some();
        out.push_str(new.as_deref().unwrap_or(token));
        rest = &rest[start + end + 2..];
    }
    out.push_str(rest);
    changed.then_some(out)
}

fn toml(path: &Path, map: &Map, config: bool) -> io::Result<()> {
    let text = match std::fs::read_to_string(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        text => text?,
    };
    let mut doc: toml_edit::DocumentMut = text.parse().map_err(io::Error::other)?;
    table(doc.as_table_mut(), map, config);
    let new = doc.to_string();
    if new == text {
        return Ok(());
    }
    write(path, &new)
}

fn table(table: &mut toml_edit::Table, map: &Map, config: bool) {
    for (key, entry) in table.iter_mut() {
        let folder = config && FOLDERS.contains(&key.get());
        item(entry, map, config, folder);
    }
}

fn item(entry: &mut Item, map: &Map, config: bool, folder: bool) {
    match entry {
        Item::Value(v) => value(v, map, config, folder),
        Item::Table(t) => table(t, map, config),
        Item::ArrayOfTables(tables) => tables.iter_mut().for_each(|t| table(t, map, config)),
        Item::None => {}
    }
}

fn value(v: &mut Value, map: &Map, config: bool, folder: bool) {
    match v {
        Value::String(s) => {
            let new = match folder {
                true => map.folder(s.value()),
                false => map.of(s.value()),
            };
            if let Some(new) = new {
                let mut new = Formatted::new(new);
                *new.decor_mut() = s.decor().clone();
                *s = new;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|v| value(v, map, config, folder)),
        Value::InlineTable(t) => {
            for (key, v) in t.iter_mut() {
                let folder = config && FOLDERS.contains(&key.get());
                value(v, map, config, folder);
            }
        }
        _ => {}
    }
}

/// A linked plugin whose folder moved: the link points at the new place.
fn relink(link: &Path, map: &Map) -> io::Result<()> {
    let target = std::fs::read_link(link)?;
    let Some(new) = map.of(&target.to_string_lossy()) else {
        return Ok(());
    };
    let name = link.file_name().unwrap_or_default().to_string_lossy();
    let tmp = link.with_file_name(format!(".{name}.moved"));
    crate::local::link_dir(Path::new(&new), &tmp)?;
    crate::local::remove_link(link)?;
    graft_types::fs_util::rename(&tmp, link)
}
