//! Go-style plugin sources: a plugin is named by its git path (`github.com/owner/repo`, any
//! `host/path`, an optional `//subdir`, a GitHub shorthand `owner/repo`, a full URL or a `file://`
//! URL), resolved to an exact commit (tags with semver matching, `latest`, a branch, a commit),
//! fetched into an immutable commit-addressed store and activated through `plugins.lock`.
//! Contract: `docs/contracts/core-api.md` §7a, `docs/plugins.md` "Installing from git".
//!
//! Git always runs non-interactively with a timeout; nothing from a fetched repository is ever
//! executed while resolving or fetching (no hooks, no submodules, no filters of the repository's own).

pub mod git;
pub mod lock;
pub mod store;
pub mod versions;

use std::path::{Path, PathBuf};

/// Where a plugin's repository is and which folder of it holds the plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GitSource {
    /// Lower-case host (with its port), or `file` for a `file://` URL.
    pub host: String,
    /// The repository path on the host without `.git` (`owner/repo`); for `file`, the absolute path.
    pub path: String,
    /// The plugin's folder inside the repository (`//subdir`), `/`-separated.
    pub subdir: Option<String>,
    /// What git fetches from.
    pub url: String,
}

const SCHEMES: [&str; 4] = ["https://", "http://", "ssh://", "git://"];

fn is_loopback(host: &str) -> bool {
    let name = host
        .rsplit_once(':')
        .filter(|(_, port)| port.chars().all(|c| c.is_ascii_digit()))
        .map_or(host, |(h, _)| h);
    name == "localhost" || name.starts_with("127.") || name == "[::1]"
}

/// The URL a git path implies: `https://<host>/<path>` (plain `http` for a loopback host, which is
/// only ever this computer).
pub(crate) fn default_url(host: &str, path: &str) -> String {
    let scheme = if is_loopback(host) { "http" } else { "https" };
    format!("{scheme}://{host}/{path}")
}

fn clean_path(p: &str) -> String {
    let p = p.trim_matches('/');
    p.strip_suffix(".git").unwrap_or(p).to_owned()
}

fn check(s: &str) -> Result<(), String> {
    if s.is_empty() {
        return Err("an empty plugin source".into());
    }
    if s.starts_with('-')
        || s.chars().any(|c| c.is_whitespace() || c.is_control())
        || s.contains("::")
    {
        return Err(format!("{s:?} is not a git path or URL"));
    }
    if s.split('/').any(|c| c == "..") {
        return Err(format!("{s:?}: `..` is not allowed in a plugin source"));
    }
    Ok(())
}

/// Splits `source@version`: the version is what follows the last `@` after the last `/` (so
/// `git@host:owner/repo` keeps its user).
pub fn split_version(s: &str) -> (&str, Option<&str>) {
    match (s.rfind('@'), s.rfind('/')) {
        (Some(at), Some(slash)) if at > slash => {
            (&s[..at], Some(&s[at + 1..]).filter(|v| !v.is_empty()))
        }
        _ => (s, None),
    }
}

impl GitSource {
    /// Parses a plugin source without its `@version` (see [`split_version`]).
    pub fn parse(s: &str) -> Result<Self, String> {
        let s = s.trim();
        check(s)?;
        if let Some(rest) = s.strip_prefix("file://") {
            let (repo, subdir) = split_subdir(rest);
            if !repo.starts_with('/') && !looks_like_windows_path(repo) {
                return Err(format!("{s:?}: a file:// URL needs an absolute path"));
            }
            return Ok(Self {
                host: "file".into(),
                path: repo.trim_end_matches('/').to_owned(),
                subdir,
                url: format!("file://{}", repo.trim_end_matches('/')),
            });
        }
        for scheme in SCHEMES {
            if let Some(rest) = s.strip_prefix(scheme) {
                let (repo, subdir) = split_subdir(rest);
                let (authority, path) = repo
                    .split_once('/')
                    .ok_or_else(|| format!("{s:?} names no repository"))?;
                let host = authority
                    .rsplit_once('@')
                    .map_or(authority, |(_, h)| h)
                    .to_ascii_lowercase();
                let path = clean_path(path);
                if host.is_empty() || path.is_empty() {
                    return Err(format!("{s:?} names no repository"));
                }
                let url = format!("{scheme}{repo}");
                return Ok(Self {
                    host,
                    path,
                    subdir,
                    url: url.trim_end_matches('/').to_owned(),
                });
            }
        }
        if s.contains("://") {
            return Err(format!(
                "{s:?}: only https, http, ssh, git and file URLs are accepted"
            ));
        }
        // scp-like `user@host:path`.
        if let Some((user_host, path)) = s.split_once(':')
            && let Some((_, host)) = user_host.split_once('@')
            && !path.starts_with(|c: char| c.is_ascii_digit())
        {
            let (repo, subdir) = split_subdir(path);
            let (repo_url, path) = (format!("{user_host}:{repo}"), clean_path(repo));
            return Ok(Self {
                host: host.to_ascii_lowercase(),
                path,
                subdir,
                url: repo_url,
            });
        }
        // A git path: `host/path` or the GitHub shorthand `owner/repo`.
        let (repo, mut subdir) = split_subdir(s);
        let parts: Vec<&str> = repo
            .trim_matches('/')
            .split('/')
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() < 2 {
            return Err(format!(
                "{s:?} is not a git path: use owner/repo, host/owner/repo or a URL"
            ));
        }
        let first = parts[0];
        let is_host = first.contains('.') || first.contains(':') || first == "localhost";
        let (host, path) = if is_host {
            (first.to_ascii_lowercase(), parts[1..].join("/"))
        } else {
            ("github.com".to_owned(), parts.join("/"))
        };
        let mut path = clean_path(&path);
        // GitHub repositories are exactly owner/repo: anything after is a folder inside.
        if host == "github.com" {
            let segs: Vec<&str> = path.split('/').collect();
            if segs.len() > 2 {
                let inner = segs[2..].join("/");
                subdir = Some(match subdir {
                    Some(s) => format!("{inner}/{s}"),
                    None => inner,
                });
                path = segs[..2].join("/");
            }
        }
        if path.is_empty() {
            return Err(format!("{s:?} names no repository"));
        }
        let url = default_url(&host, &path);
        Ok(Self {
            host,
            path,
            subdir,
            url,
        })
    }

    /// Parses a recorded source with the URL recorded beside it (lock entries, `requires.plugins`).
    pub fn parse_with_url(source: &str, url: Option<&str>) -> Result<Self, String> {
        let mut src = Self::parse(source)?;
        if let Some(url) = url {
            // A git path is no address: git would read it as a folder on this computer.
            if !url.contains("://") && !is_scp_like(url) {
                return Err(format!("{url:?} is not an address git can fetch from"));
            }
            Self::parse(url)?;
            src.url = url.to_owned();
        }
        Ok(src)
    }

    /// The repository's identity: `host/path`, or the `file://` URL.
    pub(crate) fn repo_id(&self) -> String {
        if self.host == "file" {
            format!("file://{}", self.path)
        } else {
            format!("{}/{}", self.host, self.path)
        }
    }

    /// The plugin's identity: the repository's, plus `//subdir`.
    pub fn id(&self) -> String {
        match &self.subdir {
            Some(sub) => format!("{}//{sub}", self.repo_id()),
            None => self.repo_id(),
        }
    }

    /// The URL to record next to the identity, when the identity alone does not give it.
    pub(crate) fn recorded_url(&self) -> Option<String> {
        let implied = if self.host == "file" {
            self.repo_id()
        } else {
            default_url(&self.host, &self.path)
        };
        (self.url != implied).then(|| self.url.clone())
    }

    /// Where it really comes from, which is what a question names and what `graft plugin add` takes to install it again:
    /// the identity, or the URL (plus `//subdir`) when the identity does not imply it.
    pub fn install_arg(&self) -> String {
        match self.recorded_url() {
            Some(url) => match &self.subdir {
                Some(sub) => format!("{url}//{sub}"),
                None => url,
            },
            None => self.id(),
        }
    }

    /// `<host>/<path>@<commit>` under the store, of the address it is fetched from.
    pub(crate) fn store_rel(&self, commit: &str) -> PathBuf {
        let at = self.recorded_url().and_then(|url| Self::parse(&url).ok());
        at.as_ref().unwrap_or(self).named_rel(commit)
    }

    /// `<host>/<path>@<commit>` of the identity, with characters a file name cannot hold replaced: the folder in a bundle.
    pub(crate) fn named_rel(&self, commit: &str) -> PathBuf {
        let mut rel = PathBuf::from(safe(&self.host));
        let path = self.path.trim_start_matches('/');
        let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        for (i, seg) in segs.iter().enumerate() {
            if i + 1 == segs.len() {
                rel.push(format!("{}@{commit}", safe(seg)));
            } else {
                rel.push(safe(seg));
            }
        }
        rel
    }

    /// The plugin folder inside a checked-out tree.
    pub fn plugin_root(&self, tree: &Path) -> PathBuf {
        match &self.subdir {
            Some(sub) => sub
                .split('/')
                .filter(|s| !s.is_empty())
                .fold(tree.to_path_buf(), |p, s| p.join(s)),
            None => tree.to_path_buf(),
        }
    }
}

/// `user@host:path`, as ssh takes it.
fn is_scp_like(url: &str) -> bool {
    let host = url.split_once(':').map(|(user_host, _)| user_host);
    host.is_some_and(|h| h.contains('@') && !h.contains('/'))
}

fn looks_like_windows_path(p: &str) -> bool {
    let b = p.as_bytes();
    b.len() > 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// `repo//sub/dir` → (`repo`, `sub/dir`).
fn split_subdir(s: &str) -> (&str, Option<String>) {
    // A leading `/` (file paths) is part of the repository path, not a separator.
    let start = s.len() - s.trim_start_matches('/').len();
    match s[start..].find("//") {
        Some(i) => {
            let (repo, sub) = s.split_at(start + i);
            let sub = sub.trim_matches('/');
            (repo, (!sub.is_empty()).then(|| sub.to_owned()))
        }
        None => (s, None),
    }
}

fn safe(s: &str) -> String {
    s.chars()
        .map(|c| {
            if matches!(c, ':' | '\\' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// A source written as a path on this computer: it starts with `/`, `.`, `~` or a drive letter. It is
/// never read as a git path (`/srv/x` must not become `https://github.com/srv/x`).
pub fn is_local_path(s: &str) -> bool {
    s.starts_with(['/', '.', '~', '\\']) || looks_like_windows_path(s)
}

/// A local path to a git repository, optionally with `//subdir` (a plugin inside a bigger repository):
/// the repository folder and the folder inside it. `None` when the part before `//` is no repository.
pub fn local_repo(s: &str) -> Option<(PathBuf, Option<String>)> {
    let (repo, subdir) = split_subdir(s);
    let dir = Path::new(repo);
    (dir.is_dir() && store::is_git_repo(dir)).then(|| (dir.to_path_buf(), subdir))
}

/// Turns a plugin source given on a command line or in the app into a parsed source: a local git
/// repository (with an optional `//subdir`) becomes its `file://` URL; any other local path is an
/// error ("no such folder"); anything else must parse as a git path or URL.
pub(crate) fn from_user_input(s: &str) -> Result<(GitSource, Option<String>), String> {
    let (src, version) = split_version(s.trim());
    if let Some((repo, subdir)) = local_repo(src) {
        let abs = std::path::absolute(&repo).map_err(|e| format!("{src}: {e}"))?;
        let text = abs.to_string_lossy().replace('\\', "/");
        let url = if text.starts_with('/') {
            format!("file://{text}")
        } else {
            format!("file:///{text}")
        };
        let url = match subdir {
            Some(sub) => format!("{url}//{sub}"),
            None => url,
        };
        return Ok((GitSource::parse(&url)?, version.map(str::to_owned)));
    }
    if is_local_path(src) {
        let (repo, _) = split_subdir(src);
        return Err(if Path::new(repo).is_dir() {
            format!(
                "{repo} is a folder but not a git repository: install a plugin folder with `graft plugin add <folder>` (no //)"
            )
        } else {
            format!("no such folder: {repo}")
        });
    }
    Ok((GitSource::parse(src)?, version.map(str::to_owned)))
}
