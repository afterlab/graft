//! Portable workflow bundles: one document plus every input file it names, as a `.zip` (any name
//! ending in `.zip`, conventionally `<name>.graft.zip`) or as a folder. Inside: `workflow.graft`
//! and `inputs/<hash prefix>/<name>`, the same layout a saved document keeps next to itself, so an
//! unpacked bundle is an ordinary document folder. Models are never bundled (hash references).

use graft_types::Sha256;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

/// The document inside a bundle.
pub const BUNDLE_DOC: &str = graft_types::docfile::BUNDLE_DOC;
/// Refuse archives that would unpack to more than this (a corrupt or hostile file).
const MAX_UNPACKED: u64 = 64 << 30;
const MAX_ENTRIES: usize = 100_000;
/// No workflow is larger than this.
const MOST_DOC: u64 = 1 << 30;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BundleReport {
    /// The bundle written (export) or the document opened (import).
    pub path: PathBuf,
    /// The workflow document first, then every input file.
    pub files: Vec<BundleFile>,
    /// Total bytes of those files.
    pub bytes: u64,
    /// Plugins whose source the bundle carries (`<name> <source> <version> <commit>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugins: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BundleFile {
    /// Path inside the bundle (`inputs/…`).
    pub path: String,
    pub sha256: Sha256,
    pub bytes: u64,
}

pub fn is_zip(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Writes a bundle: `files` are `(path inside the bundle, source file)`. A zip is written to a
/// temporary name and renamed, so a failed export leaves no half file; a folder must be new or empty.
pub(crate) fn write(target: &Path, doc_json: &str, files: &[(String, PathBuf)]) -> io::Result<()> {
    if is_zip(target) {
        if let Some(dir) = target.parent() {
            fs::create_dir_all(dir)?;
        }
        let tmp = target.with_extension(format!("zip.{}.partial", crate::util::short_id('x')));
        // Retried on Windows: replacing a .zip Explorer's preview or a scanner holds fails for a moment.
        let result = write_zip(&tmp, doc_json, files)
            .and_then(|_| graft_types::fs_util::rename(&tmp, target));
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        return result;
    }
    if target.is_dir() && fs::read_dir(target)?.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} is not empty; choose a new folder", target.display()),
        ));
    }
    fs::create_dir_all(target)?;
    crate::util::write_atomic(&target.join(BUNDLE_DOC), doc_json.as_bytes())?;
    for (rel, src) in files {
        let dest = target.join(rel);
        fs::create_dir_all(dest.parent().unwrap_or(target))?;
        fs::copy(src, &dest)?;
    }
    Ok(())
}

fn write_zip(path: &Path, doc_json: &str, files: &[(String, PathBuf)]) -> io::Result<()> {
    use zip::{CompressionMethod, write::SimpleFileOptions};
    let mut zip = zip::ZipWriter::new(fs::File::create(path)?);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    // Media inputs are compressed already; storing them keeps export fast.
    let stored = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .large_file(true);
    zip.start_file(BUNDLE_DOC, deflated)
        .map_err(io::Error::other)?;
    zip.write_all(doc_json.as_bytes())?;
    for (rel, src) in files {
        zip.start_file(rel.as_str(), stored)
            .map_err(io::Error::other)?;
        io::copy(&mut fs::File::open(src)?, &mut zip)?;
    }
    zip.finish().map_err(io::Error::other)?;
    Ok(())
}

/// The id of the workflow a `.graft` file or a bundle (`.zip` or folder) holds; none for anything else.
pub fn workflow_id_in(path: &Path) -> Option<String> {
    use io::Read;
    let kind = fs::metadata(path).ok()?;
    let mut text = String::new();
    if kind.is_dir() {
        let doc = graft_types::docfile::bundle_doc_in(path);
        text = fs::read_to_string(doc).ok()?;
    } else if kind.is_file() && is_zip(path) {
        let mut zip = zip::ZipArchive::new(fs::File::open(path).ok()?).ok()?;
        let doc = zip.by_name(BUNDLE_DOC).ok()?;
        doc.take(MOST_DOC).read_to_string(&mut text).ok()?;
    } else if kind.is_file() {
        let doc = fs::File::open(path).ok()?;
        doc.take(MOST_DOC).read_to_string(&mut text).ok()?;
    }
    Some(graft_graph::GraphDoc::load(&text).ok()?.id)
}

/// Unpacks a zip bundle into `dest` (created; must be new or empty) and returns the document's path.
/// Only `workflow.graft` (or its older names) and files under `inputs/` and `plugins/` (vendored plugin sources) are accepted; absolute names, `..` and
/// anything else refuse the whole archive before a byte is written.
pub(crate) fn unpack(zip_path: &Path, dest: &Path) -> io::Result<PathBuf> {
    let mut zip = zip::ZipArchive::new(fs::File::open(zip_path)?)
        .map_err(|e| bad(format!("{}: {e}", zip_path.display())))?;
    if zip.len() > MAX_ENTRIES {
        return Err(bad("the bundle has too many entries"));
    }
    let (mut names, mut total, mut doc_file) = (Vec::new(), 0u64, None::<String>);
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(io::Error::other)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().map_err(io::Error::other)?.into_owned();
        let safe = entry.enclosed_name().is_some() && graft_types::FileRef::is_portable(&name);
        let doc_name = graft_types::docfile::is_bundle_doc(&name);
        if !safe || !(doc_name || name.starts_with("inputs/") || name.starts_with("plugins/")) {
            return Err(bad(format!(
                "the bundle holds an unexpected entry {name:?}"
            )));
        }
        if doc_name {
            doc_file = Some(name.clone());
        }
        total = total.saturating_add(entry.size());
        names.push((i, name));
    }
    let Some(doc_file) = doc_file else {
        return Err(bad(format!("not a workflow bundle (no {BUNDLE_DOC})")));
    };
    if total > MAX_UNPACKED {
        return Err(bad("the bundle would unpack to more than 64 GiB"));
    }
    if dest.is_dir() && fs::read_dir(dest)?.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} is not empty", dest.display()),
        ));
    }
    for (i, name) in names {
        let mut entry = zip.by_index(i).map_err(io::Error::other)?;
        let out = graft_types::FileRef {
            path: name,
            sha256: None,
        }
        .resolve_in(dest);
        fs::create_dir_all(out.parent().unwrap_or(dest))?;
        io::copy(&mut entry, &mut fs::File::create(&out)?)?;
    }
    Ok(dest.join(doc_file))
}

/// The default folder a zip bundle unpacks into: next to it, named after it, made unique.
pub(crate) fn default_dest(zip_path: &Path) -> PathBuf {
    let name = zip_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "workflow".into());
    let stem = name
        .strip_suffix(".zip")
        .or_else(|| name.strip_suffix(".ZIP"))
        .unwrap_or(&name);
    let stem = stem.strip_suffix(".graft").unwrap_or(stem).to_owned();
    let parent = zip_path.parent().unwrap_or(Path::new("."));
    let mut dest = parent.join(&stem);
    let mut n = 2;
    while dest.exists() {
        dest = parent.join(format!("{stem}-{n}"));
        n += 1;
    }
    dest
}
