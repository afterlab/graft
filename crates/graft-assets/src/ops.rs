//! What a change does to an asset, without any file being touched.

use crate::Result;
use graft_types::{
    ASSET_FORMAT, ASSET_FORMAT_VERSION, Asset, AssetEdit, AssetError, AssetFile, AssetId,
    AssetKind, AssetLora, AssetVersion, Sha256,
    asset_names::{check_label, check_name, clean_name, free_name, name_key},
};
use std::collections::{BTreeMap, BTreeSet, HashSet};

const MAX_TAG: usize = 60;

/// A file that is in the library now, or is one the asset had.
#[derive(Clone, Debug)]
pub(crate) struct Taken {
    pub file: AssetFile,
    /// The label asked for; None: `file.label`, made free.
    pub label: Option<String>,
    pub alt: Option<String>,
}

pub(crate) fn new_id() -> AssetId {
    AssetId::new(format!("as_{}", uuid::Uuid::now_v7().simple()))
}

pub(crate) fn is_sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn good_name(name: &str) -> Result<String> {
    check_name(name).map_err(|problem| AssetError::BadName {
        name: name.to_owned(),
        problem,
    })
}

fn good_label(label: &str) -> Result<String> {
    check_label(label).map_err(|problem| AssetError::BadName {
        name: label.to_owned(),
        problem,
    })
}

/// Tags as they are kept: on one line, each once (without case).
pub(crate) fn tags(tags: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let clean = |t: &String| {
        let words: Vec<&str> = t
            .split(|c: char| c.is_whitespace() || c.is_control())
            .filter(|w| !w.is_empty())
            .collect();
        words.join(" ").chars().take(MAX_TAG).collect::<String>()
    };
    tags.iter()
        .map(clean)
        .filter(|t| !t.is_empty() && seen.insert(name_key(t)))
        .collect()
}

fn loras(loras: Vec<AssetLora>) -> Result<Vec<AssetLora>> {
    let mut seen = BTreeSet::new();
    for l in &loras {
        if !is_sha(l.sha256.as_str()) || !l.strength.is_finite() || l.family.is_empty() {
            return Err(AssetError::Refused {
                message: format!("the LoRA {} has no hash, family or strength", l.name),
            });
        }
        if !seen.insert(l.sha256.as_str()) {
            return Err(AssetError::Refused {
                message: format!("the LoRA {} is there twice", l.name),
            });
        }
    }
    Ok(loras)
}

/// The files with their labels: those asked for must be free, the others are made so.
fn labelled(files: Vec<Taken>, alt: &mut BTreeMap<String, String>) -> Result<Vec<AssetFile>> {
    if files.is_empty() {
        return Err(AssetError::Refused {
            message: "An asset has at least one file.".into(),
        });
    }
    let mut keys = HashSet::new();
    for t in &files {
        if let Some(label) = &t.label {
            let label = good_label(label)?;
            if !keys.insert(name_key(&label)) {
                return Err(AssetError::LabelTaken { label });
            }
        }
    }
    let mut out = Vec::with_capacity(files.len());
    for t in files {
        let mut file = t.file;
        file.label = match &t.label {
            Some(label) => good_label(label)?,
            None => {
                let label = free_name(&clean_name(&file.label, file.kind.as_str()), |k| {
                    keys.contains(k)
                });
                keys.insert(name_key(&label));
                label
            }
        };
        if let Some(text) = t.alt {
            set_alt(alt, &file.sha256, &text);
        }
        out.push(file);
    }
    Ok(out)
}

fn set_alt(alt: &mut BTreeMap<String, String>, sha: &Sha256, text: &str) {
    match text.trim() {
        "" => drop(alt.remove(sha.as_str())),
        text => drop(alt.insert(sha.as_str().to_owned(), text.to_owned())),
    }
}

/// A new asset, revision 1. `edit` has its name and what else the user gave.
pub(crate) fn make(edit: AssetEdit, files: Vec<Taken>, now: &str) -> Result<Asset> {
    let mut alt = BTreeMap::new();
    let kind = files.first().map_or(FALLBACK, |f| f.file.kind.into());
    let files = labelled(files, &mut alt)?;
    let version = AssetVersion {
        n: 1,
        made: now.to_owned(),
        called: edit.called.unwrap_or_default().trim().to_owned(),
        description: edit.description.unwrap_or_default().trim().to_owned(),
        files,
        loras: loras(edit.loras.unwrap_or_default())?,
        made_by: edit.made_by,
        extra: Default::default(),
    };
    Ok(Asset {
        format: ASSET_FORMAT.into(),
        version: ASSET_FORMAT_VERSION,
        id: new_id(),
        rev: 1,
        name: good_name(&edit.name.unwrap_or_default())?,
        kind: edit.kind.unwrap_or(kind),
        tags: tags(&edit.tags.unwrap_or_default()),
        made: now.to_owned(),
        changed: now.to_owned(),
        used: None,
        current: 1,
        last: 1,
        alt,
        versions: vec![version],
        extra: Default::default(),
    })
}

const FALLBACK: AssetKind = AssetKind::Other;

/// The asset after `edit`, or None when nothing is different. `files` are the files of `edit.files`, taken in.
pub(crate) fn change(
    asset: &Asset,
    edit: AssetEdit,
    files: Option<Vec<Taken>>,
    now: &str,
) -> Result<Option<(Asset, bool)>> {
    let mut next = asset.clone();
    if let Some(name) = &edit.name {
        next.name = good_name(name)?;
    }
    if let Some(kind) = edit.kind {
        next.kind = kind;
    }
    if let Some(t) = &edit.tags {
        next.tags = tags(t);
    }
    if let Some(n) = edit.current {
        if next.version_no(n).is_none() {
            return Err(AssetError::Refused {
                message: format!("@{} has no version {n}", asset.name),
            });
        }
        next.current = n;
    }
    let base = next.now().cloned().unwrap_or_default();
    let mut v = base.clone();
    if let Some(files) = files {
        v.files = labelled(files, &mut next.alt)?;
    }
    if let Some(called) = &edit.called {
        v.called = called.trim().to_owned();
    }
    if let Some(description) = &edit.description {
        v.description = description.trim().to_owned();
    }
    if let Some(l) = edit.loras {
        v.loras = loras(l)?;
    }
    for (sha, text) in edit.alt.iter().flatten() {
        let known = |v: &AssetVersion| v.files.iter().any(|f| f.sha256.as_str() == sha);
        if known(&v) || next.versions.iter().any(known) {
            set_alt(&mut next.alt, &Sha256::new(sha), text);
        }
    }
    let new_version = v != base;
    if new_version {
        next.last = highest(&next) + 1;
        v.n = next.last;
        v.made = now.to_owned();
        v.made_by = edit.made_by;
        next.current = v.n;
        next.versions.push(v);
    }
    Ok((next != *asset).then(|| (stamped(next, asset.rev, now), new_version)))
}

/// The highest version number the asset ever had.
pub(crate) fn highest(a: &Asset) -> u32 {
    a.versions.iter().map(|v| v.n).fold(a.last, u32::max)
}

/// `next` as the revision after `rev`.
pub(crate) fn stamped(mut next: Asset, rev: u64, now: &str) -> Asset {
    next.last = highest(&next);
    next.rev = rev + 1;
    next.changed = now.to_owned();
    next
}

/// The state `before` a change comes back as a new revision. No version is lost by it, and none changes its number.
pub(crate) fn back(now_is: &Asset, before: &Asset, now: &str) -> Asset {
    let mut next = before.clone();
    for v in &now_is.versions {
        if next.version_no(v.n).is_none() {
            next.versions.push(v.clone());
        }
    }
    next.versions.sort_by_key(|v| v.n);
    next.last = highest(now_is);
    next.used = now_is.used.clone();
    stamped(next, now_is.rev, now)
}

/// A copy under a name of its own, with the current version only.
pub(crate) fn duplicate(a: &Asset, name: String, now: &str) -> Asset {
    let mut v = a.now().cloned().unwrap_or_default();
    v.n = 1;
    v.made = now.to_owned();
    let mut alt = a.alt.clone();
    alt.retain(|sha, _| v.files.iter().any(|f| f.sha256.as_str() == sha));
    Asset {
        id: new_id(),
        rev: 1,
        name,
        made: now.to_owned(),
        changed: now.to_owned(),
        used: None,
        current: 1,
        last: 1,
        alt,
        versions: vec![v],
        ..a.clone()
    }
}
