//! Finding model files and model folders under the configured roots. Read-only: hidden entries
//! (`.cache`, download locks, unfinished downloads) are skipped, symlinks are followed once per target so
//! a loop cannot trap the walk.
//!
//! A model folder is a folder (not a root) with a `config.json` or `model_index.json` and at least one
//! weights file at any depth: a Hugging Face or diffusers-style repo. A folder without such a config is one
//! too when a plugin's folder rule finds its marker files in it (Chatterbox, spaCy, Perth) or when it is
//! where a declared folder model installs ([`FolderMarks`]). It is listed as a whole (its files are still
//! listed one by one too); a sub-model folder inside one (`text_encoder/`) is part of it, unless a plugin's
//! folder rule marks it: then it is listed too (ACE Music V1 Flash ships `dit/` and `lm/` in one repo).

use super::{FileFormat, ModelRoot};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const MAX_DEPTH: usize = 24;
/// Files listed for one model folder at most (a larger tree is not a model folder).
const MAX_FOLDER_FILES: usize = 20_000;

/// One file of a model folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderFile {
    /// Relative to the folder, `/` separators.
    pub rel: String,
    pub size: u64,
    pub mtime_ns: u128,
}

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub root: usize,
    pub path: PathBuf,
    pub relative: PathBuf,
    /// For a folder: the sum of its files' sizes.
    pub size: u64,
    /// For a folder: the newest file's modification time.
    pub mtime_ns: u128,
    pub format: FileFormat,
    /// The files of a model folder (`format == Folder`), sorted by path.
    pub files: Vec<FolderFile>,
}

impl Candidate {
    /// Friendly name: root-relative path with forward slashes on every platform.
    pub fn name(&self) -> String {
        slash_name(&self.relative)
    }
}

/// A relative path with `/` between its parts (the index's model names, on every OS).
fn slash_name(relative: &Path) -> String {
    relative
        .components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Modification time in nanoseconds since the epoch (0 when the platform cannot say).
pub fn mtime_ns(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

/// The (size, mtime) stamp the hash cache is keyed on; for a folder the total size and newest file.
pub fn stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    if meta.is_dir() {
        let files = folder_files(path)?;
        return Some(folder_stamp(&files));
    }
    Some((meta.len(), mtime_ns(&meta)))
}

pub(crate) fn folder_stamp(files: &[FolderFile]) -> (u64, u128) {
    (
        files.iter().map(|f| f.size).sum(),
        files.iter().map(|f| f.mtime_ns).max().unwrap_or(0),
    )
}

/// True when `dir` looks like the top of a model repo.
pub(crate) fn is_model_folder(dir: &Path) -> bool {
    dir.join("config.json").is_file() || dir.join("model_index.json").is_file()
}

/// What else makes a folder a model folder, beside a config with weights: the install name of a
/// declared folder model (`<kind>/<plugin>/<id>`, where a download puts it), or the marker files of a
/// plugin's folder rule. Such a folder needs no weights file by extension (spaCy's `tagger/model`,
/// Perth's `.pth.tar`).
#[derive(Clone, Debug, Default)]
pub(crate) struct FolderMarks {
    /// Install names of the declared folder models.
    pub names: HashSet<String>,
    /// Per folder rule: the files that must all be present (`*` matches within one path part).
    pub files: Vec<Vec<String>>,
}

impl FolderMarks {
    /// The files of `dir` when its name or a rule's marker files make it a model folder.
    fn claim(&self, dir: &Path, rel: &Path) -> Option<Vec<FolderFile>> {
        let named = self.names.contains(&slash_name(rel));
        // Cheap first: every literal marker of a rule is a file here (a rule of patterns only marks nothing).
        let maybe: Vec<&Vec<String>> = self
            .files
            .iter()
            .filter(|pats| {
                let mut literal = pats.iter().filter(|p| !p.contains('*')).peekable();
                literal.peek().is_some() && literal.all(|p| dir.join(p).is_file())
            })
            .collect();
        if !named && maybe.is_empty() {
            return None;
        }
        let files = folder_files(dir)?;
        let marked = maybe.iter().any(|pats| {
            pats.iter()
                .all(|p| files.iter().any(|f| graft_types::glob_match(p, &f.rel)))
        });
        (named || marked).then_some(files)
    }
}

/// The files of `dir` when it is a model folder: a config with a weights file, or marked ([`FolderMarks`]).
fn model_folder_files(dir: &Path, rel: &Path, marks: &FolderMarks) -> Option<Vec<FolderFile>> {
    if is_model_folder(dir)
        && let Some(files) = folder_files(dir).filter(|f| f.iter().any(|f| is_weights(&f.rel)))
    {
        return Some(files);
    }
    marks.claim(dir, rel)
}

/// Every non-hidden file below `dir`, sorted by relative path; `None` when the tree is too large.
pub fn folder_files(dir: &Path) -> Option<Vec<FolderFile>> {
    fn go(
        dir: &Path,
        rel: &str,
        depth: usize,
        seen: &mut HashSet<PathBuf>,
        out: &mut Vec<FolderFile>,
    ) -> bool {
        let Ok(read) = fs::read_dir(dir) else {
            return true;
        };
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let r = if rel.is_empty() {
                name.clone()
            } else {
                format!("{rel}/{name}")
            };
            if meta.is_dir() {
                let fresh = fs::canonicalize(&path).is_ok_and(|c| seen.insert(c));
                if fresh && depth < MAX_DEPTH && !go(&path, &r, depth + 1, seen, out) {
                    return false;
                }
            } else if meta.is_file() {
                out.push(FolderFile {
                    rel: r,
                    size: meta.len(),
                    mtime_ns: mtime_ns(&meta),
                });
                if out.len() > MAX_FOLDER_FILES {
                    return false;
                }
            }
        }
        true
    }
    let mut out = Vec::new();
    let mut seen: HashSet<PathBuf> = fs::canonicalize(dir).into_iter().collect();
    if !go(dir, "", 0, &mut seen, &mut out) {
        return None;
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Some(out)
}

/// Every model file and folder under `roots`. `declared`: the install names (`<kind>/<plugin>/<file>`) of
/// the models plugins declare, indexed whatever their extension (a downloaded config or tokenizer file).
/// `marks`: what makes a folder without a config a model folder.
pub(crate) fn collect(
    roots: &[ModelRoot],
    declared: &HashSet<String>,
    marks: &FolderMarks,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        let mut seen = HashSet::new();
        if let Ok(canon) = fs::canonicalize(&root.path) {
            seen.insert(canon);
        }
        walk(
            &root.path,
            Path::new(""),
            i,
            0,
            false,
            declared,
            marks,
            &mut seen,
            &mut out,
        );
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

#[allow(clippy::too_many_arguments)]
fn walk(
    dir: &Path,
    relative: &Path,
    root: usize,
    depth: usize,
    in_model: bool,
    declared: &HashSet<String>,
    marks: &FolderMarks,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<Candidate>,
) {
    let Ok(read) = fs::read_dir(dir) else { return };
    for entry in read.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        let rel = relative.join(&name);
        if meta.is_dir() {
            let fresh = fs::canonicalize(&path).is_ok_and(|c| seen.insert(c));
            if !fresh || depth >= MAX_DEPTH {
                continue;
            }
            let mut model = in_model;
            // Inside a model folder only a folder a plugin's rule marks is a model of its own: a repo that ships its
            // parts as folders (ACE Music V1 Flash: `dit/`, `lm/` beside a top-level config.json).
            let found = if in_model {
                marks.claim(&path, &rel)
            } else {
                model_folder_files(&path, &rel, marks)
            };
            if let Some(files) = found {
                let (size, mtime_ns) = folder_stamp(&files);
                out.push(Candidate {
                    root,
                    path: path.clone(),
                    relative: rel.clone(),
                    size,
                    mtime_ns,
                    format: FileFormat::Folder,
                    files,
                });
                model = true;
            }
            walk(
                &path,
                &rel,
                root,
                depth + 1,
                model,
                declared,
                marks,
                seen,
                out,
            );
        } else if meta.is_file() {
            let format = path
                .extension()
                .and_then(|e| e.to_str())
                .and_then(FileFormat::from_extension);
            let Some(format) = format.or_else(|| {
                declared
                    .contains(&slash_name(&rel))
                    .then_some(FileFormat::Other)
            }) else {
                continue;
            };
            let mtime_ns = mtime_ns(&meta);
            out.push(Candidate {
                root,
                path,
                relative: rel,
                size: meta.len(),
                mtime_ns,
                format,
                files: Vec::new(),
            });
        }
    }
}

/// A weights file by its extension (what makes a folder with a config a model folder).
pub(crate) fn is_weights(rel: &str) -> bool {
    Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .and_then(FileFormat::from_extension)
        .is_some_and(|f| !matches!(f, FileFormat::Cube))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::RootLayout;

    /// A fresh folder under the temp dir with these files (relative paths, `/` separators).
    fn tree(name: &str, files: &[&str]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("graft-walk-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for f in files {
            let p = root.join(f);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"x").unwrap();
        }
        root
    }

    fn folders(root: &Path, marks: &FolderMarks) -> Vec<String> {
        let roots = [ModelRoot {
            path: root.to_path_buf(),
            layout: RootLayout::Comfy,
            read_only: true,
        }];
        collect(&roots, &HashSet::new(), marks)
            .into_iter()
            .filter(|c| c.format == FileFormat::Folder)
            .map(|c| c.name())
            .collect()
    }

    #[test]
    fn a_folder_without_a_config_is_a_model_folder_when_a_rule_finds_its_markers() {
        let root = tree(
            "markers",
            &[
                "tts/en_core_web_sm/meta.json",
                "tts/en_core_web_sm/config.cfg",
                "tts/en_core_web_sm/tagger/model",
                "tts/chatterbox/ve.safetensors",
                "tts/chatterbox/t3_cfg.safetensors",
                "tts/notes/meta.json",
                "tts/voices/a.pt",
            ],
        );
        let marks = FolderMarks {
            files: vec![
                vec![
                    "meta.json".into(),
                    "config.cfg".into(),
                    "tagger/model".into(),
                ],
                vec!["ve.safetensors".into(), "t3_*.safetensors".into()],
                // Patterns only: marks nothing (it would list every folder of the tree).
                vec!["*.pt".into()],
            ],
            ..FolderMarks::default()
        };
        assert_eq!(
            folders(&root, &marks),
            ["tts/chatterbox", "tts/en_core_web_sm"]
        );
        // Without the rules neither is one (no config.json).
        assert!(folders(&root, &FolderMarks::default()).is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_declared_folder_model_is_a_model_folder_where_it_installs() {
        let root = tree(
            "declared",
            &[
                "watermark/graft.tts/perth-implicit/perth_net_250000.pth.tar",
                "watermark/graft.tts/perth-implicit/hparams.yaml",
                "watermark/other/hparams.yaml",
            ],
        );
        let marks = FolderMarks {
            names: ["watermark/graft.tts/perth-implicit".to_owned()].into(),
            ..FolderMarks::default()
        };
        let found = collect(
            &[ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            &HashSet::new(),
            &marks,
        );
        let folder = found
            .iter()
            .find(|c| c.format == FileFormat::Folder)
            .expect("the declared folder");
        assert_eq!(folder.name(), "watermark/graft.tts/perth-implicit");
        assert_eq!(folder.files.len(), 2);
        assert_eq!(
            found
                .iter()
                .filter(|c| c.format == FileFormat::Folder)
                .count(),
            1
        );
        let _ = fs::remove_dir_all(&root);
    }

    /// ACE Music V1 Flash as its repo ships it: a top-level config.json over `dit/`, `lm/` and `decoder/`. The repo is a
    /// model folder; the parts a rule marks are model folders too, a sub-folder no rule marks (`decoder/`) is not.
    #[test]
    fn a_folder_a_rule_marks_inside_a_model_folder_is_listed_too() {
        let root = tree(
            "subparts",
            &[
                "music/flash/config.json",
                "music/flash/dit/config.json",
                "music/flash/dit/tokenizer/tokenizer.json",
                "music/flash/dit/weights.safetensors",
                "music/flash/lm/tokenizer.json",
                "music/flash/lm/loop/weights.safetensors",
                "music/flash/lm/model.safetensors",
                "music/flash/decoder/config.json",
                "music/flash/decoder/weights.safetensors",
                "music/hf/config.json",
                "music/hf/text_encoder/config.json",
                "music/hf/text_encoder/model.safetensors",
            ],
        );
        let marks = FolderMarks {
            files: vec![
                vec!["config.json".into(), "tokenizer/tokenizer.json".into()],
                vec!["tokenizer.json".into(), "loop/weights.safetensors".into()],
            ],
            ..FolderMarks::default()
        };
        assert_eq!(
            folders(&root, &marks),
            [
                "music/flash",
                "music/flash/dit",
                "music/flash/lm",
                "music/hf"
            ]
        );
        // Without the rules only the repos are.
        assert_eq!(
            folders(&root, &FolderMarks::default()),
            ["music/flash", "music/hf"]
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_config_folder_still_needs_a_weights_file() {
        let root = tree(
            "config",
            &[
                "repo/config.json",
                "repo/readme.md",
                "hf/config.json",
                "hf/model.safetensors",
            ],
        );
        assert_eq!(folders(&root, &FolderMarks::default()), ["hf"]);
        let _ = fs::remove_dir_all(&root);
    }
}
