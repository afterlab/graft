//! Files on their way into the library: copied, or linked where they are.

use crate::{
    Library, Result,
    disk::{self, Copied},
    facts::{self, Facts},
    ops::Taken,
    store::{files_of, lock},
};
use graft_types::{
    Asset, AssetError, AssetFile, AssetLink, FileInput, FileSource, FileState, Sha256,
    fs_util::{canonicalize, sha256_file},
};
use std::{
    io,
    path::{Path, PathBuf},
};

/// The files of a change, all in the library now, and which copies are new.
#[derive(Default)]
pub(crate) struct Intake {
    pub files: Vec<Taken>,
    pub new: Vec<AssetFile>,
}

pub(crate) fn file_of(facts: Facts, sha256: Sha256, bytes: u64, name: String) -> AssetFile {
    AssetFile {
        // ops makes a label of it.
        label: Path::new(&name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        kind: facts.kind,
        sha256,
        bytes,
        mime: facts.mime.to_owned(),
        name,
        width: facts.width,
        height: facts.height,
        seconds: facts.seconds,
        has_sound: facts.has_sound,
        said: None,
        link: None,
        extra: Default::default(),
    }
}

impl Library {
    /// Takes the files in. Nothing names them yet: when the change fails, [`drop_new`](Self::drop_new) removes them.
    pub(crate) fn take(&self, files: Vec<FileInput>, asset: Option<&Asset>) -> Result<Intake> {
        let mut bytes = 0u64;
        for f in &files {
            if let FileSource::Path { path, link: false } = &f.source {
                bytes = bytes.saturating_add(disk::open_source(path)?.1.len());
            }
        }
        self.check_room(bytes)?;
        let mut out = Intake::default();
        for f in files {
            match self.take_one(f, asset, &mut out.new) {
                Ok(t) => out.files.push(t),
                Err(e) => {
                    self.drop_new(&out.new);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    fn take_one(
        &self,
        f: FileInput,
        asset: Option<&Asset>,
        new: &mut Vec<AssetFile>,
    ) -> Result<Taken> {
        let mut file = match &f.source {
            FileSource::Keep { sha256 } => {
                // The current version first: the label and the words are those the user sees.
                let now = asset.and_then(Asset::now);
                let mut all = now
                    .into_iter()
                    .flat_map(|v| &v.files)
                    .chain(asset.into_iter().flat_map(|a| files_of(a)));
                all.find(|x| x.sha256 == *sha256)
                    .cloned()
                    .ok_or_else(|| AssetError::Refused {
                        message: "The asset has no such file.".into(),
                    })?
            }
            FileSource::Path { path, link: true } => self.link(path)?,
            FileSource::Path { path, link: false } => {
                let (mut from, meta) = disk::open_source(path)?;
                // A file that grows while it is read is taken as it was found, or not at all.
                let copied = disk::copy_in(&self.layout, &mut from, meta.len())
                    .map_err(|e| self.copy_error(path, &e))?;
                let name = disk::safe_name(&path.to_string_lossy());
                let (file, is_new) = self.place(copied, name)?;
                if is_new {
                    new.push(file.clone());
                }
                file
            }
        };
        if let Some(said) = f.said {
            file.said = Some(said.trim().to_owned()).filter(|s| !s.is_empty());
        }
        Ok(Taken {
            file,
            label: f.label,
            alt: f.alt,
        })
    }

    pub(crate) fn copy_error(&self, path: &Path, e: &io::Error) -> AssetError {
        if e.kind() == io::ErrorKind::StorageFull {
            return AssetError::NoRoom {
                needed: path.metadata().map_or(1, |m| m.len()),
            };
        }
        AssetError::BadFile {
            path: path.to_owned(),
            message: format!("{}: {e}", path.display()),
        }
    }

    /// Reads what a copied file is and gives it its place; true when the library did not have it.
    pub(crate) fn place(&self, copied: Copied, name: String) -> Result<(AssetFile, bool)> {
        let at = copied.path().to_owned();
        let facts = facts::read(&at).map_err(|e| disk::io_error(&at, &e))?;
        let file = file_of(facts, copied.sha256.clone(), copied.bytes, name);
        let new = copied
            .keep(&self.layout, &file.name)
            .map_err(|e| disk::io_error(&self.layout.path_of(&file), &e))?;
        let mut file = file;
        self.ask_ffprobe(&mut file);
        crate::store::testing::at("copied");
        Ok((file, new))
    }

    /// The file where it is, hashed.
    pub(crate) fn link(&self, path: &Path) -> Result<AssetFile> {
        let bad = |message: String| AssetError::BadFile {
            path: path.to_owned(),
            message,
        };
        let shown = path.display();
        let full = canonicalize(path).map_err(|e| bad(format!("{shown}: {e}")))?;
        let (_, before) = disk::open_source(&full)?;
        let sha = sha256_file(&full, None).map_err(|e| bad(format!("{shown}: {e}")))?;
        let (_, after) = disk::open_source(&full)?;
        let (size, mtime) = (after.len(), disk::mtime(&after));
        if (before.len(), disk::mtime(&before)) != (size, mtime.clone()) {
            return Err(bad(format!(
                "{shown} is being written; try again when it is done"
            )));
        }
        let sha256 = Sha256::new(sha);
        lock(&self.hashes).insert((full.clone(), size, mtime.clone()), sha256.clone());
        let facts = facts::read(&full).map_err(|e| bad(format!("{shown}: {e}")))?;
        let mut file = file_of(
            facts,
            sha256,
            size,
            disk::safe_name(&full.to_string_lossy()),
        );
        file.link = Some(AssetLink {
            path: full,
            size,
            mtime,
            extra: Default::default(),
        });
        self.ask_ffprobe(&mut file);
        Ok(file)
    }

    /// Where a file is, and whether it is as it was. A linked one with another size or time is hashed again.
    pub fn file_state(&self, f: &AssetFile) -> FileState {
        let path = self.layout.path_of(f);
        let Ok(meta) = std::fs::metadata(&path) else {
            return FileState::Gone { path };
        };
        let Some(link) = &f.link else {
            return if meta.is_file() && meta.len() == f.bytes {
                FileState::Ready { path }
            } else {
                FileState::Gone { path }
            };
        };
        if !meta.is_file() {
            return FileState::Gone { path };
        }
        let mtime = disk::mtime(&meta);
        if (meta.len(), &mtime) == (link.size, &link.mtime) {
            return FileState::Ready { path };
        }
        // Another size is other content.
        if meta.len() != f.bytes {
            return FileState::Changed { path };
        }
        match self.hash_link(path.clone(), meta.len(), mtime) {
            Some(sha) if sha == f.sha256 => FileState::Ready { path },
            Some(_) => FileState::Changed { path },
            None => FileState::Gone { path },
        }
    }

    fn hash_link(&self, path: PathBuf, size: u64, mtime: String) -> Option<Sha256> {
        let key = (path, size, mtime);
        if let Some(sha) = lock(&self.hashes).get(&key) {
            return Some(sha.clone());
        }
        let sha = Sha256::new(sha256_file(&key.0, None).ok()?);
        lock(&self.hashes).insert(key, sha.clone());
        Some(sha)
    }

    /// Whether every copy an asset names is there; a sweep of another Graft may have taken one that nothing named yet.
    pub(crate) fn copies_there(&self, files: &[AssetFile]) -> bool {
        files.iter().all(|f| {
            f.link.is_some()
                || std::fs::metadata(self.layout.path_of(f))
                    .is_ok_and(|m| m.is_file() && m.len() == f.bytes)
        })
    }

    /// Removes copies this call made, when their change did not come about and nothing else names them.
    pub(crate) fn drop_new(&self, new: &[AssetFile]) {
        if new.is_empty() {
            return;
        }
        let done = self.write(|w| {
            // An item that cannot be read may name them: then they stay.
            if let Some(named) = w.named() {
                for f in new {
                    w.remove_copy(&f.sha256.as_str()[..16], &f.name, &named);
                }
            }
            Ok(())
        });
        if let Err(e) = done {
            tracing::warn!("copies of a change that failed stay until the next start: {e}");
        }
    }
}
