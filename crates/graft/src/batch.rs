//! `graft run --each` and `--watch`: one run of the graph per input file.

use crate::{
    cli::RunArgs,
    exit::{CliError, CliResult},
};
use graft_graph::GraphDoc;
use graft_types::{Type, TypeExpr};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

/// The interface input a batch file goes to: `--each-input`, else the only input that takes a file.
pub fn file_input(graph: &GraphDoc, wanted: Option<&str>) -> CliResult<String> {
    let inputs = &graph.interface.inputs;
    if let Some(name) = wanted {
        return if inputs.iter().any(|i| i.port.name.as_str() == name) {
            Ok(name.to_owned())
        } else {
            Err(CliError::usage(format!(
                "--each-input {name}: the graph has no interface input of that name"
            )))
        };
    }
    let takes_file = |ty: &TypeExpr| {
        matches!(
            ty,
            TypeExpr::Concrete(Type::Image | Type::Video | Type::Audio | Type::File(_))
        )
    };
    let mut found = inputs.iter().filter(|i| takes_file(&i.port.ty));
    match (found.next(), found.next()) {
        (Some(one), None) => Ok(one.port.name.as_str().to_owned()),
        (None, _) => Err(CliError::usage(
            "--each/--watch: the graph has no Image, Video, Audio or File interface input; add one",
        )),
        _ => Err(CliError::usage(
            "--each/--watch: the graph has several file inputs; name one with --each-input",
        )),
    }
}

/// The files of `--each`: comma-separated entries, each a file or a glob (`*`, `?`, `**`), in order,
/// without repeats.
pub fn expand(spec: &str) -> CliResult<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = Vec::new();
    for entry in spec.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let found = if entry.contains(['*', '?']) {
            glob(entry)
        } else if Path::new(entry).is_file() {
            vec![PathBuf::from(entry)]
        } else {
            return Err(CliError::failed(format!("--each: {entry} is not a file")));
        };
        if found.is_empty() {
            return Err(CliError::failed(format!("--each: {entry} matches no file")));
        }
        for f in found {
            if !out.contains(&f) {
                out.push(f);
            }
        }
    }
    if out.is_empty() {
        return Err(CliError::usage("--each: no files given"));
    }
    Ok(out)
}

fn glob(pattern: &str) -> Vec<PathBuf> {
    let pattern = pattern.replace('\\', "/");
    let parts: Vec<&str> = pattern.split('/').collect();
    let fixed = parts
        .iter()
        .take_while(|p| !p.contains(['*', '?']))
        .count()
        .min(parts.len() - 1);
    let base = if fixed == 0 {
        if pattern.starts_with('/') {
            "/".to_owned()
        } else {
            ".".to_owned()
        }
    } else {
        parts[..fixed].join("/")
    };
    let base = if base.is_empty() { "/".into() } else { base };
    let depth = if pattern.contains("**") {
        usize::MAX
    } else {
        parts.len() - fixed
    };
    let mut files = Vec::new();
    walk(Path::new(&base), depth, &mut files);
    files.retain(|f| {
        let s = f.to_string_lossy().replace('\\', "/");
        let s = s
            .strip_prefix("./")
            .filter(|_| !pattern.starts_with("./"))
            .unwrap_or(&s);
        graft_types::glob_match(&pattern, s)
    });
    files.sort();
    files
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let path = e.path();
        if path.is_dir() {
            if depth > 1 {
                walk(&path, depth - 1, out);
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// The name saved files of a run get: the input file's stem.
pub fn stem(file: &Path) -> String {
    file.file_stem()
        .map_or_else(|| "input".to_owned(), |s| s.to_string_lossy().into_owned())
}

/// A file name part as the Save nodes write it (no characters Windows refuses).
fn clean(stem: &str) -> String {
    let s: String = stem
        .chars()
        .map(|c| {
            if c.is_control() || "<>:\"|?*\\/".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    s.trim_matches([' ', '.']).to_owned()
}

/// True when `dir` already holds outputs of `stem`: `<stem>_NNNNN.<ext>` or `<stem>.<ext>`.
pub fn has_outputs(dir: &Path, stem: &str) -> bool {
    let stem = clean(stem);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        let name = e.file_name().to_string_lossy().into_owned();
        name.strip_prefix(&stem).is_some_and(|rest| {
            rest.starts_with('.')
                || rest
                    .strip_prefix('_')
                    .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()))
        })
    })
}

/// Folder watching: the files that appeared since the last poll and have stopped growing.
pub struct Watcher {
    dir: PathBuf,
    seen: HashSet<PathBuf>,
    sizes: HashMap<PathBuf, u64>,
}

impl Watcher {
    /// `include_existing`: the files already there count as new.
    pub fn new(args: &RunArgs, dir: &Path) -> CliResult<Self> {
        if !dir.is_dir() {
            return Err(CliError::failed(format!(
                "--watch: {} is not a folder",
                dir.display()
            )));
        }
        let mut w = Self {
            dir: dir.to_path_buf(),
            seen: HashSet::new(),
            sizes: HashMap::new(),
        };
        if !args.skip_existing {
            w.seen.extend(w.files().into_iter().map(|(p, _)| p));
        }
        Ok(w)
    }

    fn files(&self) -> Vec<(PathBuf, u64)> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut files: Vec<(PathBuf, u64)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let partial = [".part", ".tmp", ".crdownload", ".partial"]
                    .iter()
                    .any(|x| name.to_lowercase().ends_with(x));
                let meta = e.metadata().ok().filter(|m| m.is_file())?;
                (!name.starts_with('.') && !partial).then(|| (e.path(), meta.len()))
            })
            .collect();
        files.sort();
        files
    }

    /// New files whose size is the same as at the previous poll (a copy in progress waits).
    pub fn poll(&mut self) -> Vec<PathBuf> {
        let mut ready = Vec::new();
        for (path, size) in self.files() {
            if self.seen.contains(&path) {
                continue;
            }
            if self.sizes.get(&path) == Some(&size) {
                self.seen.insert(path.clone());
                self.sizes.remove(&path);
                ready.push(path);
            } else {
                self.sizes.insert(path, size);
            }
        }
        ready
    }
}
