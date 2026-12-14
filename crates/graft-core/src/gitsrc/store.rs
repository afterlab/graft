//! The immutable, commit-addressed plugin store: `<data>/plugins/store/<host>/<path>@<commit>/` holds
//! the repository's files at that commit (no `.git`), written once and never changed (its files are
//! read-only). Several commits of one repository sit side by side; `plugins.lock` says which is active.

use super::{GitSource, git, versions};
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
/// Returns the entry folder and its content hash. `expect_hash` (from a lock or a workflow) must match.
pub fn ensure(
    data_dir: &Path,
    src: &GitSource,
    commit: &str,
    expect_hash: Option<&str>,
) -> Result<(PathBuf, String), String> {
    let dest = entry_dir(data_dir, src, commit);
    if dest.is_dir() {
        let hash = content_hash(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        match expect_hash {
            Some(want) if want != hash => {
                // A damaged entry: fetch it again.
                tracing::warn!(
                    "plugin store {}: content hash {hash} is not the recorded {want}; fetching it again",
                    dest.display()
                );
                remove_entry(&dest).map_err(|e| format!("{}: {e}", dest.display()))?;
            }
            _ => return Ok((dest, hash)),
        }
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
        if let Some(want) = expect_hash
            && want != hash
        {
            return Err(format!(
                "the files of {} at {full} hash to {hash}, not the recorded {want}",
                src.repo_id()
            ));
        }
        set_read_only(&tree, true).map_err(|e| e.to_string())?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        // Retried on Windows: a folder cannot be renamed while a scanner reads a file just checked out.
        match graft_types::fs_util::rename(&tree, &dest) {
            Ok(()) => Ok(hash),
            // Another install placed the same commit meanwhile: the store is content-addressed, keep that one.
            Err(_) if dest.is_dir() => Ok(hash),
            Err(e) => Err(format!("{}: {e}", dest.display())),
        }
    })();
    let _ = set_read_only(&tmp, false);
    let _ = fs::remove_dir_all(&tmp);
    result.map(|hash| (dest, hash))
}

/// Places a vendored copy (from a workflow bundle) into the store when its hash matches.
pub fn adopt(
    data_dir: &Path,
    src: &GitSource,
    commit: &str,
    from: &Path,
    want_hash: &str,
) -> Result<PathBuf, String> {
    let dest = entry_dir(data_dir, src, commit);
    if dest.is_dir() {
        return Ok(dest);
    }
    let hash = content_hash(from).map_err(|e| format!("{}: {e}", from.display()))?;
    if hash != want_hash {
        return Err(format!(
            "the vendored copy of {} hashes to {hash}, not the recorded {want_hash}",
            src.repo_id()
        ));
    }
    let tmp = tmp_dir(data_dir).map_err(|e| e.to_string())?;
    let tree = tmp.join("tree");
    let copied = copy_tree(from, &tree)
        .map_err(|e| e.to_string())
        .and_then(|()| set_read_only(&tree, true).map_err(|e| e.to_string()));
    let placed = copied.and_then(|()| {
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        // Retried on Windows (see `ensure`).
        graft_types::fs_util::rename(&tree, &dest).or_else(|e| {
            if dest.is_dir() {
                Ok(())
            } else {
                Err(e.to_string())
            }
        })
    });
    let _ = set_read_only(&tmp, false);
    let _ = fs::remove_dir_all(&tmp);
    placed.map(|()| dest)
}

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
