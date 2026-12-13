//! Versions of a remote repository and how a requested version resolves to one commit.
//!
//! Requested versions: nothing or `latest` (the newest release tag `vX.Y.Z`, else the default
//! branch), `v1` / `v1.2` (the newest tag of that major or minor), an exact tag (`v1.2.3`), a branch,
//! or a commit (full or abbreviated). Every resolution ends in an exact commit.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    Tag,
    Branch,
}

/// One tag or branch of a remote.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RemoteRef {
    pub name: String,
    pub kind: RefKind,
    pub commit: String,
}

/// What a remote offers: its tags (newest semver first, then the others by name), its branches and
/// the default branch with its commit.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RemoteVersions {
    pub tags: Vec<RemoteRef>,
    pub branches: Vec<RemoteRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
}

/// Where a requested version led.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Resolution {
    /// What was asked for (`latest` when nothing was).
    pub requested: String,
    /// The tag the commit was chosen through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// The branch the commit was chosen through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub commit: String,
}

impl Resolution {
    /// The version to show and record: the tag, else the branch, else the short commit.
    pub fn label(&self) -> String {
        self.tag
            .clone()
            .or_else(|| self.branch.clone())
            .unwrap_or_else(|| self.commit.chars().take(12).collect())
    }
}

pub(crate) fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// A full commit id (SHA-1 or SHA-256 repositories).
pub(crate) fn is_full_commit(s: &str) -> bool {
    (s.len() == 40 || s.len() == 64) && is_hex(s)
}

/// `v1.2.3` (or `1.2.3`) as semver.
pub(crate) fn tag_semver(tag: &str) -> Option<semver::Version> {
    semver::Version::parse(tag.strip_prefix('v').unwrap_or(tag)).ok()
}

/// Parses `git ls-remote --symref <url>` output.
pub(crate) fn parse_ls_remote(text: &str) -> RemoteVersions {
    let mut out = RemoteVersions::default();
    let mut tags: Vec<RemoteRef> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("ref: ") {
            if let Some((target, name)) = rest.split_once('\t')
                && name.trim() == "HEAD"
            {
                out.default_branch = target.strip_prefix("refs/heads/").map(str::to_owned);
            }
            continue;
        }
        let Some((commit, name)) = line.split_once('\t') else {
            continue;
        };
        let (commit, name) = (commit.trim().to_owned(), name.trim());
        if name == "HEAD" {
            out.head = Some(commit);
        } else if let Some(branch) = name.strip_prefix("refs/heads/") {
            out.branches.push(RemoteRef {
                name: branch.to_owned(),
                kind: RefKind::Branch,
                commit,
            });
        } else if let Some(tag) = name.strip_prefix("refs/tags/") {
            // An annotated tag is listed twice; its peeled line (`^{}`) names the commit.
            if let Some(peeled) = tag.strip_suffix("^{}") {
                match tags.iter_mut().find(|t| t.name == peeled) {
                    Some(t) => t.commit = commit,
                    None => tags.push(RemoteRef {
                        name: peeled.to_owned(),
                        kind: RefKind::Tag,
                        commit,
                    }),
                }
            } else if !tags.iter().any(|t| t.name == tag) {
                tags.push(RemoteRef {
                    name: tag.to_owned(),
                    kind: RefKind::Tag,
                    commit,
                });
            }
        }
    }
    tags.sort_by(|a, b| match (tag_semver(&a.name), tag_semver(&b.name)) {
        (Some(x), Some(y)) => y.cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.name.cmp(&b.name),
    });
    out.tags = tags;
    out.branches.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Lists a remote's tags and branches (`git ls-remote`; no repository is created).
pub fn list(url: &str) -> Result<RemoteVersions, String> {
    let text = super::git::run(
        &["ls-remote", "--symref", url],
        None,
        super::git::list_timeout(),
    )?;
    Ok(parse_ls_remote(&text))
}

/// The newest release tag (no pre-release), else the newest pre-release.
fn newest<'a>(
    tags: impl Iterator<Item = &'a RemoteRef>,
    matches: impl Fn(&semver::Version) -> bool,
) -> Option<&'a RemoteRef> {
    let mut best: Option<(&RemoteRef, semver::Version)> = None;
    for t in tags {
        let Some(v) = tag_semver(&t.name).filter(|v| matches(v)) else {
            continue;
        };
        let better = match &best {
            None => true,
            Some((_, b)) => (v.pre.is_empty(), &v) > (b.pre.is_empty(), b),
        };
        if better {
            best = Some((t, v));
        }
    }
    best.map(|(t, _)| t)
}

/// What resolution needs besides the refs: an abbreviated commit is only known after a fetch.
#[derive(Debug, PartialEq, Eq)]
pub enum Resolved {
    Done(Resolution),
    /// A commit (full or abbreviated) none of the refs point at: fetch and look it up.
    Commit(String),
}

/// Resolves `requested` against the remote's refs.
pub fn resolve(remote: &RemoteVersions, requested: Option<&str>) -> Result<Resolved, String> {
    let req = requested
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .unwrap_or("latest");
    let done = |tag: Option<&RemoteRef>, branch: Option<&RemoteRef>, commit: &str| {
        Resolved::Done(Resolution {
            requested: req.to_owned(),
            tag: tag.map(|t| t.name.clone()),
            branch: branch.map(|b| b.name.clone()),
            commit: commit.to_owned(),
        })
    };
    if req == "latest" {
        if let Some(t) = newest(remote.tags.iter(), |_| true) {
            return Ok(done(Some(t), None, &t.commit));
        }
        let branch = remote
            .default_branch
            .as_ref()
            .and_then(|b| remote.branches.iter().find(|r| &r.name == b));
        return match (branch, &remote.head) {
            (Some(b), _) => Ok(done(None, Some(b), &b.commit)),
            (None, Some(head)) => Ok(done(None, None, head)),
            (None, None) => Err("the repository has no tags and no default branch".into()),
        };
    }
    if let Some(t) = remote.tags.iter().find(|t| t.name == req) {
        return Ok(done(Some(t), None, &t.commit));
    }
    // `v1`, `v1.2`: the newest tag of that major (and minor).
    let digits = req.strip_prefix('v').unwrap_or(req);
    let parts: Vec<&str> = digits.split('.').collect();
    if (1..=2).contains(&parts.len())
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
    {
        let major: u64 = parts[0]
            .parse()
            .map_err(|_| format!("{req:?} is not a version"))?;
        let minor: Option<u64> = parts.get(1).and_then(|m| m.parse().ok());
        if let Some(t) = newest(remote.tags.iter(), |v| {
            v.major == major && minor.is_none_or(|m| v.minor == m)
        }) {
            return Ok(done(Some(t), None, &t.commit));
        }
        return Err(format!(
            "no tag matches {req} (tags: {})",
            tag_names(remote)
        ));
    }
    if let Some(b) = remote.branches.iter().find(|b| b.name == req) {
        return Ok(done(None, Some(b), &b.commit));
    }
    if req.len() >= 4 && is_hex(req) {
        let lower = req.to_ascii_lowercase();
        if let Some(t) = remote.tags.iter().find(|t| t.commit.starts_with(&lower)) {
            return Ok(done(Some(t), None, &t.commit));
        }
        return Ok(Resolved::Commit(lower));
    }
    Err(format!(
        "{req:?} is neither a tag, a branch nor a commit of this repository (tags: {})",
        tag_names(remote)
    ))
}

fn tag_names(remote: &RemoteVersions) -> String {
    if remote.tags.is_empty() {
        return "none".into();
    }
    remote
        .tags
        .iter()
        .take(8)
        .map(|t| t.name.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}
