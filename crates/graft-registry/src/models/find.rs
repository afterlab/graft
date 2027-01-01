//! Which files on this PC could be the one a workflow names, and how sure that is; and what one file is before it is in a
//! model folder.

use super::{
    Detected, FileFormat, ModelEntry, ModelQuery, ModelRegistry, RootLayout,
    detect::detect_with,
    header::{read_gguf_header, read_safetensors_header},
    hint::{folder_for, folder_hint},
};
use crate::HeaderError;
use graft_types::ArchId;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

/// How sure it is that a file is the one a workflow names.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ModelMatch {
    /// The same content, or the same name and kind and nothing that speaks against it. Only this is filled in by itself.
    Exact,
    /// The same family and kind, and a name close to it.
    Compatible,
    /// Only the name is close.
    Similar,
}

/// What [`ModelRegistry::look_at`] found in a file.
pub enum Looked {
    Is(Box<Detected>),
    /// Not what its ending says, or it cannot be read.
    NoModel,
    /// A model file that ends too early.
    Cut,
}

impl ModelRegistry {
    /// The files that could be the one called `name`, the surest first. `name` is a model's name as a workflow has it, or
    /// the SHA-256 of its content. The kind and the family of `q` say what it has to be for more than a close name.
    pub fn find(&self, name: &str, q: &ModelQuery) -> Vec<(ModelEntry, ModelMatch)> {
        let name = name.trim().replace('\\', "/");
        let all = self.list(&ModelQuery {
            query: q.query.clone(),
            folder: q.folder,
            ..ModelQuery::default()
        });
        let hash = name.to_ascii_lowercase();
        let of_hash = |e: &ModelEntry| e.sha256.as_ref().is_some_and(|h| h.as_str() == hash);
        if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            let same = all.into_iter().filter(of_hash);
            return same.map(|e| (e, ModelMatch::Exact)).collect();
        }
        let arch = q.arch.as_ref().map(ArchId::new);
        let kind_fits = |e: &ModelEntry| {
            let kind = q.kind.as_deref();
            kind.is_none_or(|k| e.detected.identities().any(|d| d.kind.as_str() == k))
        };
        let family_fits = |e: &ModelEntry| {
            let known = q.kind.as_deref().zip(arch.as_ref());
            known.is_some_and(|(k, a)| {
                e.roles()
                    .any(|r| r.detected.kind.as_str() == k && r.fits(a) == Some(true))
            })
        };
        // Two files of one name and another content: nothing says which one is meant.
        let named: Vec<&ModelEntry> = all
            .iter()
            .filter(|e| e.name == name && kind_fits(e))
            .collect();
        let one = match named.as_slice() {
            [] => false,
            [_] => true,
            [first, rest @ ..] => {
                first.sha256.is_some() && rest.iter().all(|e| e.sha256 == first.sha256)
            }
        };
        let speaks_against = |e: &ModelEntry| {
            arch.as_ref()
                .is_some_and(|a| kind_fits(e) && e.fits(a) == Some(false))
        };
        let wanted = words(&name);
        let mut found: Vec<(ModelEntry, ModelMatch, u32)> = all
            .iter()
            .filter_map(|e| {
                let near = match e.name == name {
                    true => 1001,
                    false => nearness(&wanted, &words(&e.name)),
                };
                let fits = if e.name == name && kind_fits(e) && one && !speaks_against(e) {
                    ModelMatch::Exact
                } else if near < NEAR {
                    return None;
                } else if family_fits(e) {
                    ModelMatch::Compatible
                } else {
                    ModelMatch::Similar
                };
                Some((e.clone(), fits, near))
            })
            .collect();
        found.sort_by(|a, b| (a.1, b.2, &a.0.name).cmp(&(b.1, a.2, &b.0.name)));
        found.into_iter().map(|(e, fits, _)| (e, fits)).collect()
    }

    /// What a file says it is, by its header. `relative`: as it would be known at that place of a model folder. A pickle
    /// file is never opened: only the place tells its kind.
    pub fn look_at(&self, path: &Path, relative: Option<&Path>) -> Looked {
        let Some(format) = format_of(path) else {
            return Looked::NoModel;
        };
        let header = match format {
            FileFormat::Safetensors => Some(read_safetensors_header(path)),
            FileFormat::Gguf => Some(read_gguf_header(path)),
            _ => None,
        };
        let header = match header.transpose() {
            Ok(h) => h,
            Err(HeaderError::Truncated(_)) => return Looked::Cut,
            Err(_) => return Looked::NoModel,
        };
        let own = Path::new(path.file_name().unwrap_or_default());
        let hint = folder_hint(RootLayout::Comfy, relative.unwrap_or(own));
        let rules = self
            .inner
            .state
            .read()
            .expect("registry state")
            .rules
            .clone();
        Looked::Is(Box::new(detect_with(
            format,
            header.as_ref(),
            &hint,
            &rules,
        )))
    }

    /// The folder of a model folder that files of a kind belong in. `Err`: the kinds there are.
    pub fn folder_of(&self, kind: &str) -> Result<PathBuf, Vec<String>> {
        if let Some(folder) = folder_for(kind) {
            return Ok(folder.into());
        }
        // A kind without a folder name of its own is the folder.
        let mut kinds: BTreeSet<String> = {
            let s = self.inner.state.read().expect("registry state");
            let declared = s.declared.iter().map(|d| d.model.kind.to_string());
            let rules = s.rules.iter().map(|r| r.spec.kind.to_string());
            declared.chain(rules).collect()
        };
        kinds.insert(Detected::LANGUAGE.into());
        let plain = |k: &str| k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if kinds.contains(kind) && plain(kind) {
            return Ok(kind.into());
        }
        kinds.extend(
            super::hint::KIND_FOLDERS
                .iter()
                .map(|(k, _)| (*k).to_owned()),
        );
        Err(kinds.into_iter().collect())
    }
}

/// What the ending of a file name stands for; `None` for a file that is no model.
pub fn format_of(path: &Path) -> Option<FileFormat> {
    FileFormat::from_extension(path.extension()?.to_str()?)
}

/// From here on a name is close, of 1000.
const NEAR: u32 = 600;

/// A file's name without what only says how it is stored.
struct Words {
    /// Without the gaps: "flux1dev" and "flux1-dev" are one name.
    joined: String,
    each: BTreeSet<String>,
}

fn words(name: &str) -> Words {
    let file = name.rsplit('/').next().unwrap_or_default();
    let stem = match file.rsplit_once('.') {
        Some((stem, ext)) if FileFormat::from_extension(ext).is_some() => stem,
        _ => file,
    };
    let stem = stem.to_lowercase();
    let all = || {
        stem.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
    };
    let stored = |w: &&str| {
        let digits = |r: &str| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit());
        let number = ["fp", "bf", "int", "q", "iq"];
        number.iter().any(|p| w.strip_prefix(p).is_some_and(digits))
            || matches!(*w, "scaled" | "e4m3fn" | "e5m2" | "gguf" | "pruned")
    };
    let mut told: Vec<&str> = all().filter(|w| !stored(w)).collect();
    if told.is_empty() {
        told = all().collect();
    }
    Words {
        joined: told.concat(),
        each: told.into_iter().map(str::to_owned).collect(),
    }
}

/// How many words two names share, of 1000.
fn nearness(a: &Words, b: &Words) -> u32 {
    if a.each.is_empty() || b.each.is_empty() {
        return 0;
    }
    if a.joined == b.joined {
        return 1000;
    }
    let both = a.each.intersection(&b.each).count();
    (2000 * both / (a.each.len() + b.each.len())) as u32
}

#[cfg(test)]
#[path = "find_tests.rs"]
mod tests;
