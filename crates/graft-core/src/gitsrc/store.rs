//! The immutable, commit-addressed plugin store: `<data>/plugins/store/<host>/<path>@<commit>/` holds
//! the repository's files at that commit (no `.git`), written once and never changed (its files are
//! read-only). Several commits of one repository sit side by side; `plugins.lock` says which is active.
//! `<entry>.origin` beside it says that Graft fetched it from there; an entry without one is fetched anew
//! at its next install. Code out of a workflow bundle lies elsewhere, under its content hash:
//! `<data>/plugins/from-bundles/<hash>/`.

use super::{GitSource, git, lock, versions};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

/// Under the user's plugin folder.
pub fn store_root(data_dir: &Path) -> PathBuf {
    crate::plugin_roots::user_plugin_root(data_dir).join("store")
}

pub fn entry_dir(data_dir: &Path, src: &GitSource, commit: &str) -> PathBuf {
    store_root(data_dir).join(src.store_rel(commit))
}

/// Code that came out of bundles, a folder per content hash. Nothing finds it by repository and commit.
pub(crate) fn bundle_root(data_dir: &Path) -> PathBuf {
    crate::plugin_roots::user_plugin_root(data_dir).join("from-bundles")
}

/// The folder of such code; none for a hash that is none.
pub(crate) fn bundle_dir(data_dir: &Path, hash: &str) -> Option<PathBuf> {
    let hex = hash.strip_prefix("sha256:")?;
    (hex.len() == 64 && versions::is_hex(hex)).then(|| bundle_root(data_dir).join(hex))
}

/// Whether `dir` lies where Graft keeps the code of git plugins, which it never writes into.
pub(crate) fn holds(data_dir: &Path, dir: &Path) -> bool {
    dir.starts_with(store_root(data_dir)) || dir.starts_with(bundle_root(data_dir))
}

/// What is known of an entry: `<entry>.origin`, beside the folder, whose hash must stay.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct EntryOrigin {
    /// Content hash of the files that were put there.
    pub hash: String,
    /// The address they were fetched from; of code from a bundle, the one they were not fetched from.
    pub address: String,
    pub commit: String,
    /// The bundle they came out of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

fn origin_file(dir: &Path) -> PathBuf {
    let mut name = dir.file_name().unwrap_or_default().to_owned();
    name.push(".origin");
    dir.with_file_name(name)
}

pub(crate) fn origin(dir: &Path) -> Option<EntryOrigin> {
    serde_json::from_slice(&fs::read(origin_file(dir)).ok()?).ok()
}

fn write_origin(dir: &Path, origin: &EntryOrigin) -> Result<(), String> {
    let file = origin_file(dir);
    let text = serde_json::to_vec_pretty(origin).map_err(|e| e.to_string())?;
    crate::util::write_atomic(&file, &text).map_err(|e| format!("{}: {e}", file.display()))
}

/// Whether the store has `src` at `commit` as Graft fetched it, so that installing it needs no network.
pub fn has(data_dir: &Path, src: &GitSource, commit: &str) -> bool {
    let dir = entry_dir(data_dir, src, commit);
    dir.is_dir() && origin(&dir).is_some()
}

/// True for a work tree with `.git` or a bare repository.
pub(crate) fn is_git_repo(dir: &Path) -> bool {
    dir.join(".git").exists()
        || (dir.join("HEAD").is_file() && dir.join("objects").is_dir() && dir.join("refs").is_dir())
}

/// Folders and files left out of the content hash: caches an interpreter may write next to the code.
fn skipped(name: &str, is_dir: bool) -> bool {
    if is_dir {
        name == "__pycache__"
    } else {
        name.ends_with(".pyc")
    }
}

fn collect(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(root.join(rel))? {
        let entry = entry?;
        let name = entry.file_name();
        let ty = entry.file_type()?;
        if skipped(&name.to_string_lossy(), ty.is_dir()) {
            continue;
        }
        let path = rel.join(&name);
        if ty.is_dir() {
            collect(root, &path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// `sha256:<hex>` over every file (sorted `/`-separated path, its length, its bytes; a symlink
/// counts as its target text), so the same tree hashes the same on every system.
pub(crate) fn content_hash(dir: &Path) -> io::Result<String> {
    let mut files = Vec::new();
    collect(dir, Path::new(""), &mut files)?;
    let key = |p: &Path| {
        p.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/")
    };
    files.sort_by_key(|p| key(p));
    let mut h = Sha256::new();
    for rel in files {
        let k = key(&rel);
        let full = dir.join(&rel);
        let meta = fs::symlink_metadata(&full)?;
        let bytes = if meta.file_type().is_symlink() {
            fs::read_link(&full)?
                .to_string_lossy()
                .into_owned()
                .into_bytes()
        } else {
            fs::read(&full)?
        };
        h.update((k.len() as u64).to_le_bytes());
        h.update(k.as_bytes());
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    Ok(format!("sha256:{:x}", h.finalize()))
}

fn set_read_only(dir: &Path, read_only: bool) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_dir() {
            set_read_only(&entry.path(), read_only)?;
        } else if ty.is_file() {
            let mut perm = entry.metadata()?.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perm.set_readonly(read_only);
            fs::set_permissions(entry.path(), perm)?;
        }
    }
    Ok(())
}

/// Deletes a store entry (its files are read-only). Retried on Windows, where a file a scanner or a
/// just-stopped worker still has open cannot be deleted for that moment.
pub fn remove_entry(dir: &Path) -> io::Result<()> {
    // First: what is left of a folder that could not be deleted whole is not vouched for.
    match fs::remove_file(origin_file(dir)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let _ = set_read_only(dir, false);
    graft_types::fs_util::remove_dir_all(dir)
}

fn tmp_dir(data_dir: &Path) -> io::Result<PathBuf> {
    let dir = store_root(data_dir).join(format!(".tmp-{}", crate::util::short_id('f')));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Fetches `commit` (full, or abbreviated: then the whole history is fetched to find it) from
/// `url` into a fresh bare repository and returns the repository and the full commit.
fn fetch_commit(tmp: &Path, url: &str, commit: &str) -> Result<(PathBuf, String), String> {
    let repo = tmp.join("repo.git");
    let templates = tmp.join("no-templates");
    fs::create_dir_all(&templates).map_err(|e| e.to_string())?;
    let (repo_s, templ) = (
        repo.to_string_lossy().into_owned(),
        format!("--template={}", templates.to_string_lossy()),
    );
    git::run(
        &["init", "--quiet", "--bare", &templ, &repo_s],
        None,
        git::LOCAL_TIMEOUT,
    )?;
    let shallow = versions::is_full_commit(commit)
        && git::run(
            &["fetch", "--quiet", "--no-tags", "--depth", "1", url, commit],
            Some(&repo),
            git::fetch_timeout(),
        )
        .is_ok();
    if !shallow {
        git::run(
            &[
                "fetch",
                "--quiet",
                "--no-tags",
                url,
                "+refs/heads/*:refs/remotes/origin/*",
                "+refs/tags/*:refs/tags/*",
            ],
            Some(&repo),
            git::fetch_timeout(),
        )?;
    }
    let full = git::run(
        &[
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{commit}^{{commit}}"),
        ],
        Some(&repo),
        git::LOCAL_TIMEOUT,
    )
    .map_err(|_| format!("commit {commit} is not in {url}"))?;
    if !full.starts_with(commit) {
        return Err(format!("{url} gave commit {full}, not {commit}"));
    }
    Ok((repo, full))
}

/// Resolves an abbreviated commit to the full one by fetching the history (nothing is kept).
pub(crate) fn full_commit(data_dir: &Path, url: &str, abbrev: &str) -> Result<String, String> {
    let tmp = tmp_dir(data_dir).map_err(|e| e.to_string())?;
    let result = fetch_commit(&tmp, url, abbrev).map(|(_, full)| full);
    let _ = fs::remove_dir_all(&tmp);
    result
}

/// The store entry of `src` at `commit` (a full commit), fetched first when it is not there yet.
/// Returns the entry folder and its content hash. An entry that Graft did not fetch (of a Graft before 0.1.7), or whose
/// files changed since, is fetched anew; files that an active plugin runs are never changed under it.
pub fn ensure(data_dir: &Path, src: &GitSource, commit: &str) -> Result<(PathBuf, String), String> {
    let dest = entry_dir(data_dir, src, commit);
    let io = |e: io::Error| format!("{}: {e}", dest.display());
    let present = match dest.is_dir() {
        true => Some(content_hash(&dest).map_err(io)?),
        false => None,
    };
    if let Some(hash) = &present
        && origin(&dest).is_some_and(|o| o.hash == *hash)
    {
        return Ok((dest, hash.clone()));
    }
    let tmp = tmp_dir(data_dir).map_err(|e| e.to_string())?;
    let result = (|| {
        let (repo, full) = fetch_commit(&tmp, &src.url, commit)?;
        let tree = tmp.join("tree");
        fs::create_dir_all(&tree).map_err(|e| e.to_string())?;
        let (git_dir, work_tree) = (
            format!("--git-dir={}", repo.to_string_lossy()),
            format!("--work-tree={}", tree.to_string_lossy()),
        );
        // read-tree + checkout-index write the files and run no hooks; the global attributes and
        // filters of a fetched repository are not consulted for anything executable.
        git::run(
            &[&git_dir, &work_tree, "read-tree", &full],
            None,
            git::LOCAL_TIMEOUT,
        )?;
        git::run(
            &[
                &git_dir,
                &work_tree,
                "-c",
                "core.autocrlf=false",
                "checkout-index",
                "--all",
                "--force",
            ],
            None,
            git::LOCAL_TIMEOUT,
        )?;
        let hash = content_hash(&tree).map_err(|e| e.to_string())?;
        let fetched = EntryOrigin {
            hash: hash.clone(),
            address: src.url.clone(),
            commit: full.clone(),
            bundle: None,
        };
        if let Some(present) = &present {
            if *present == hash {
                write_origin(&dest, &fetched)?;
                return Ok(hash);
            }
            let users = lock::users(data_dir, &dest, present);
            if !users.is_empty() {
                return Err(format!(
                    "{} runs other files under this commit than {} has: remove it (`graft plugin remove {}`), then install again",
                    users.join(", "),
                    src.install_arg(),
                    users[0]
                ));
            }
            tracing::warn!(
                "plugin store {}: not what its repository has; fetched anew",
                dest.display()
            );
            remove_entry(&dest).map_err(io)?;
        }
        set_read_only(&tree, true).map_err(|e| e.to_string())?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        // Retried on Windows: a folder cannot be renamed while a scanner reads a file just checked out.
        match graft_types::fs_util::rename(&tree, &dest) {
            Ok(()) => {}
            // Another install placed the same commit meanwhile: keep that one.
            Err(_) if content_hash(&dest).is_ok_and(|h| h == hash) => {}
            Err(e) => return Err(io(e)),
        }
        write_origin(&dest, &fetched)?;
        Ok(hash)
    })();
    let _ = set_read_only(&tmp, false);
    let _ = fs::remove_dir_all(&tmp);
    result.map(|hash| (dest, hash))
}

/// Places the copy of a plugin's repository that a bundle brought, when it is what `from.hash` says, and returns its
/// folder. Nothing but the entry of `plugins.lock` that names the bundle leads there.
pub(crate) fn keep_bundle_copy(
    data_dir: &Path,
    copy: &Path,
    from: &EntryOrigin,
) -> Result<PathBuf, String> {
    let dest = bundle_dir(data_dir, &from.hash).ok_or("the workflow records no content hash")?;
    if dest.is_dir() {
        if content_hash(&dest).is_ok_and(|h| h == from.hash) {
            return Ok(dest);
        }
        remove_entry(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    }
    let tmp = tmp_dir(data_dir).map_err(|e| e.to_string())?;
    let result = (|| {
        let tree = tmp.join("tree");
        copy_tree(copy, &tree).map_err(|e| e.to_string())?;
        // Of the files as they were copied: those in the bundle's folder can change meanwhile.
        let hash = content_hash(&tree).map_err(|e| e.to_string())?;
        if hash != from.hash {
            return Err(OTHER_COPY.to_owned());
        }
        set_read_only(&tree, true).map_err(|e| e.to_string())?;
        fs::create_dir_all(bundle_root(data_dir)).map_err(|e| e.to_string())?;
        // Retried on Windows (see `ensure`).
        graft_types::fs_util::rename(&tree, &dest)
            .map_err(|e| format!("{}: {e}", dest.display()))?;
        write_origin(&dest, from)
    })();
    let _ = set_read_only(&tmp, false);
    let _ = fs::remove_dir_all(&tmp);
    result.map(|()| dest)
}

/// Why a copy is not used whatever the user says.
pub(crate) const OTHER_COPY: &str = "the copy in the bundle is not the code the workflow records";

pub(crate) fn copy_tree(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let name = entry.file_name();
        if skipped(&name.to_string_lossy(), ty.is_dir()) {
            continue;
        }
        let (src, dst) = (entry.path(), to.join(&name));
        if ty.is_dir() {
            copy_tree(&src, &dst)?;
        } else {
            fs::copy(&src, &dst)?;
            // Copies of read-only files stay writable until the whole tree is placed.
            let mut perm = fs::metadata(&dst)?.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            perm.set_readonly(false);
            fs::set_permissions(&dst, perm)?;
        }
    }
    Ok(())
}
