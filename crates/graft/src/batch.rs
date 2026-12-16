//! `graft run --each` and `--watch`: one run of the graph per input file.

use crate::{
    cli::RunArgs,
    exit::{CliError, CliResult},
    graph_io,
};
use graft_graph::GraphDoc;
use graft_types::{Type, TypeExpr};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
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

/// One run of `--each`: the input file and, for a CSV row, the row's other columns as interface inputs.
pub struct Item {
    pub file: PathBuf,
    pub inputs: BTreeMap<graft_types::PortName, serde_json::Value>,
}

/// The runs of `--each`: a single `.csv` file is read as rows ([`csv_rows`]); anything else is [`expand`]ed.
pub fn items(spec: &str, file_input: &str) -> CliResult<Vec<Item>> {
    let entries: Vec<&str> = spec
        .split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .collect();
    if let [one] = entries[..]
        && Path::new(one)
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("csv"))
        && Path::new(one).is_file()
    {
        return csv_rows(Path::new(one), file_input);
    }
    Ok(expand(spec)?
        .into_iter()
        .map(|file| Item {
            file,
            inputs: BTreeMap::new(),
        })
        .collect())
}

/// A CSV of runs. The first row names the columns. The column named like the file input (else the first
/// column) holds each run's file, relative to the CSV's folder unless absolute; every other named,
/// non-empty cell is an interface input of that run, as `--input name=value` (JSON when it parses, else text).
pub fn csv_rows(path: &Path, file_input: &str) -> CliResult<Vec<Item>> {
    let shown = path.display();
    let text = std::fs::read_to_string(path)
        .map_err(|e| CliError::failed(format!("--each: {shown}: {e}")))?;
    let mut rows = parse_csv(text.trim_start_matches('\u{feff}'))
        .into_iter()
        .filter(|r| r.iter().any(|c| !c.trim().is_empty()));
    let header: Vec<String> = rows
        .next()
        .ok_or_else(|| CliError::failed(format!("--each: {shown} has no header row")))?
        .iter()
        .map(|c| c.trim().to_owned())
        .collect();
    let col = header.iter().position(|h| h == file_input).unwrap_or(0);
    let base = path.parent().unwrap_or(Path::new("."));
    let mut out = Vec::new();
    for (i, row) in rows.enumerate() {
        let cell = row.get(col).map_or("", |c| c.trim());
        let file = if Path::new(cell).is_absolute() {
            PathBuf::from(cell)
        } else {
            base.join(cell)
        };
        if cell.is_empty() || !file.is_file() {
            return Err(CliError::failed(format!(
                "--each: {shown} row {}: {} is not a file",
                i + 1,
                if cell.is_empty() {
                    "the file cell is empty, it"
                } else {
                    cell
                }
            )));
        }
        let pairs: Vec<String> = header
            .iter()
            .zip(&row)
            .enumerate()
            .filter(|(j, (name, v))| *j != col && !name.is_empty() && !v.trim().is_empty())
            .map(|(_, (name, v))| format!("{name}={v}"))
            .collect();
        out.push(Item {
            file,
            inputs: graph_io::inputs(&pairs)?,
        });
    }
    if out.is_empty() {
        return Err(CliError::usage(format!("--each: {shown} has no rows")));
    }
    Ok(out)
}

/// CSV as RFC 4180 writes it: commas, double quotes around a cell (`""` inside one), CRLF or LF rows.
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cell, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            if c != '"' {
                cell.push(c);
            } else if chars.peek() == Some(&'"') {
                chars.next();
                cell.push('"');
            } else {
                quoted = false;
            }
            continue;
        }
        match c {
            '"' if cell.is_empty() => quoted = true,
            ',' => row.push(std::mem::take(&mut cell)),
            '\r' => {}
            '\n' => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            _ => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows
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
