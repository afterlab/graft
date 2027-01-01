//! The calls of [`AssetCall`] on the library.

use crate::{
    Library, Result, ops, query,
    query::Entry,
    store::{Writer, files_of, lock},
};
use graft_types::{
    Asset, AssetCall, AssetChange, AssetEdit, AssetError, AssetFile, AssetFileState, AssetId,
    AssetList, AssetName, AssetQuery, AssetReply, AssetUndo, NewAsset, Sha256,
    asset_names::name_key, fs_util::rfc3339,
};
use std::{
    collections::{BTreeSet, HashSet},
    path::PathBuf,
    time::{Duration, SystemTime},
};

/// The last use is written at most this often.
const USED_EVERY: Duration = Duration::from_secs(60);

fn unchanged(asset: &Asset) -> AssetChange {
    AssetChange {
        asset: asset.clone(),
        undo: None,
        new_version: false,
    }
}

impl Library {
    /// `UsedBy` is not answered here: only the engine knows the workflows ([`crate::uses`]).
    pub fn call(&self, call: AssetCall) -> Result<AssetReply> {
        Ok(match call {
            AssetCall::List { query } => AssetReply::List(self.list(&query)?),
            AssetCall::Get { id } => AssetReply::Asset(match self.entry(&id) {
                Ok(e) => Some(Box::new(e.asset.clone())),
                Err(AssetError::NotFound { .. }) => None,
                Err(e) => return Err(e),
            }),
            AssetCall::Find { name } => {
                self.derived()?;
                AssetReply::Asset(self.find(&name).map(Box::new))
            }
            AssetCall::Names => AssetReply::Names(self.names()?),
            AssetCall::FreeName { name } => {
                let name = ops::good_name(&name)?;
                let d = self.derived()?;
                let taken = |k: &str| {
                    d.entries
                        .iter()
                        .any(|e| e.deleted.is_none() && e.key() == k)
                };
                AssetReply::Name(graft_types::asset_names::free_name(&name, taken))
            }
            AssetCall::Add { asset } => AssetReply::Change(Box::new(self.add(*asset)?)),
            AssetCall::Edit { id, rev, edit } => {
                AssetReply::Change(Box::new(self.edit(&id, rev, *edit)?))
            }
            AssetCall::Tag { ids, add, remove } => {
                AssetReply::Changes(self.tag(&ids, &add, &remove)?)
            }
            AssetCall::Duplicate { id } => AssetReply::Change(Box::new(self.write(|w| {
                let e = w.at(&id, None)?;
                let name = w.free_name(&e.asset.name, None)?;
                w.put(None, ops::duplicate(&e.asset, name, &w.now), None, true)
            })?)),
            AssetCall::Delete { ids } => AssetReply::Changes(self.write(|w| {
                let all = each(&ids, |id| w.at(id, None))?;
                all.iter().map(|e| w.delete(e)).collect()
            })?),
            AssetCall::Restore { ids } => AssetReply::Changes(self.write(|w| {
                let all = each(&ids, |id| w.entry(id))?;
                all.iter()
                    .filter(|e| e.deleted.is_some())
                    .map(|e| w.restore(e, e.asset.clone()))
                    .collect()
            })?),
            AssetCall::RemoveVersions { id, rev, versions } => {
                AssetReply::Change(Box::new(self.remove_versions(&id, rev, &versions)?))
            }
            AssetCall::Undo { changes } => AssetReply::Changes(self.undo(&changes)?),
            AssetCall::FindFile { id, sha256, path } => {
                AssetReply::Change(Box::new(self.find_file(&id, &sha256, path)?))
            }
            AssetCall::Files { id, version } => AssetReply::Files(self.files(&id, version)?),
            AssetCall::Thumb { id, sha256 } => AssetReply::Thumb(self.thumb(&id, &sha256)?),
            AssetCall::Used { ids } => {
                self.used(&ids)?;
                AssetReply::Done
            }
            AssetCall::UsedBy { .. } => AssetReply::Uses(Vec::new()),
            AssetCall::Export {
                ids,
                target,
                all_versions,
            } => AssetReply::Bytes(self.export(&ids, &target, all_versions)?),
            AssetCall::ExportBytes { ids, all_versions } => {
                AssetReply::Bytes(self.export_bytes(&ids, all_versions)?)
            }
            AssetCall::ImportPlan { file } => AssetReply::Plan(self.import_plan(&file)?),
            AssetCall::Import { file, choices } => {
                AssetReply::Changes(self.import(&file, &choices)?)
            }
        })
    }

    pub fn list(&self, q: &AssetQuery) -> Result<AssetList> {
        let d = self.derived()?;
        let mut list = query::list(d.entries.iter().map(|e| &**e), q);
        list.counts.bytes = d.bytes;
        list.damaged = d.damaged.clone();
        Ok(list)
    }

    pub fn names(&self) -> Result<Vec<AssetName>> {
        let d = self.derived()?;
        let live = d.entries.iter().filter(|e| e.deleted.is_none());
        let name = |e: &std::sync::Arc<Entry>| AssetName {
            id: e.asset.id.clone(),
            name: e.asset.name.clone(),
            labels: e.asset.now().map_or(Vec::new(), |v| {
                v.files.iter().map(|f| f.label.clone()).collect()
            }),
        };
        Ok(live.map(name).collect())
    }

    /// Copies first, without the lock, for they may take minutes; then the item, on what the disk holds then. When a copy
    /// was swept away between the two, all of it is done again.
    fn with_files<T>(
        &self,
        files: Option<&Vec<graft_types::FileInput>>,
        asset: Option<&Asset>,
        change: impl Fn(&Writer<'_>, Option<Vec<ops::Taken>>) -> Result<T>,
    ) -> Result<T> {
        let mut again = 3;
        loop {
            let taken = files.map(|f| self.take(f.clone(), asset)).transpose()?;
            let (taken, new) = taken.map_or((None, Vec::new()), |t| (Some(t.files), t.new));
            let copies: Vec<AssetFile> = taken.iter().flatten().map(|t| t.file.clone()).collect();
            again -= 1;
            let done = self.write(|w| {
                // Files the asset has already may be gone; that must not keep anybody from editing it.
                let fresh: Vec<AssetFile> = copies
                    .iter()
                    .filter(|f| !asset.is_some_and(|a| files_of(a).any(|x| x.sha256 == f.sha256)))
                    .cloned()
                    .collect();
                if !self.copies_there(&fresh) && again > 0 {
                    return Ok(None);
                }
                change(w, taken.clone()).map(Some)
            });
            match done {
                Ok(Some(done)) => return Ok(done),
                Ok(None) => {}
                Err(e) => {
                    self.drop_new(&new);
                    return Err(e);
                }
            }
        }
    }

    pub fn add(&self, new: NewAsset) -> Result<AssetChange> {
        // What needs no file is said before gigabytes are copied.
        let name = ops::good_name(&new.name)?;
        self.name_is_free(&name, None)?;
        let edit = AssetEdit {
            name: Some(name),
            kind: new.kind,
            tags: Some(new.tags),
            called: Some(new.called),
            description: Some(new.description),
            loras: Some(new.loras),
            made_by: new.made_by,
            ..AssetEdit::default()
        };
        self.with_files(Some(&new.files), None, |w, files| {
            let asset = ops::make(edit.clone(), files.unwrap_or_default(), &w.now)?;
            w.name_is_free(&asset.name, None)?;
            w.put(None, asset, None, true)
        })
    }

    pub fn edit(&self, id: &AssetId, rev: u64, mut edit: AssetEdit) -> Result<AssetChange> {
        let files = edit.files.take();
        let entry = self.entry(id)?;
        if entry.asset.rev > rev {
            return Err(AssetError::Outdated {
                name: entry.asset.name.clone(),
                rev: entry.asset.rev,
            });
        }
        if let Some(name) = &edit.name {
            self.name_is_free(&ops::good_name(name)?, Some(id))?;
        }
        self.with_files(files.as_ref(), Some(&entry.asset), |w, files| {
            let e = w.at(id, Some(rev))?;
            let Some((next, new_version)) = ops::change(&e.asset, edit.clone(), files, &w.now)?
            else {
                return Ok(unchanged(&e.asset));
            };
            if name_key(&next.name) != name_key(&e.asset.name) {
                w.name_is_free(&next.name, Some(id))?;
            }
            w.put(Some(&e), next, None, new_version)
        })
    }

    fn name_is_free(&self, name: &str, but: Option<&AssetId>) -> Result<()> {
        let d = self.derived()?;
        let key = name_key(name);
        let taken = |k: &str| {
            d.entries
                .iter()
                .any(|e| e.deleted.is_none() && Some(&e.asset.id) != but && e.key() == k)
        };
        // Its own name in other letters is always free.
        let own = but.is_some_and(|id| {
            d.entries
                .iter()
                .any(|e| e.asset.id == *id && e.key() == key)
        });
        if own || !taken(&key) {
            return Ok(());
        }
        Err(AssetError::NameTaken {
            name: name.to_owned(),
            free: graft_types::asset_names::free_name(name, taken),
        })
    }

    fn tag(&self, ids: &[AssetId], add: &[String], remove: &[String]) -> Result<Vec<AssetChange>> {
        let gone: HashSet<String> = ops::tags(remove).iter().map(|t| name_key(t)).collect();
        self.write(|w| {
            let mut out = Vec::new();
            for e in each(ids, |id| w.at(id, None))? {
                let mut tags = e.asset.tags.clone();
                tags.extend_from_slice(add);
                tags.retain(|t| !gone.contains(&name_key(t)));
                let edit = AssetEdit {
                    tags: Some(tags),
                    ..AssetEdit::default()
                };
                if let Some((next, _)) = ops::change(&e.asset, edit, None, &w.now)? {
                    out.push(w.put(Some(&e), next, None, false)?);
                }
            }
            Ok(out)
        })
    }

    fn remove_versions(&self, id: &AssetId, rev: u64, versions: &[u32]) -> Result<AssetChange> {
        self.write(|w| {
            let e = w.at(id, Some(rev))?;
            if versions.contains(&e.asset.current) {
                return Err(AssetError::Refused {
                    message: format!("Version {} is the current one.", e.asset.current),
                });
            }
            let mut next = e.asset.clone();
            next.last = ops::highest(&next);
            next.versions.retain(|v| !versions.contains(&v.n));
            if next.versions.len() == e.asset.versions.len() {
                return Ok(unchanged(&e.asset));
            }
            let named: HashSet<String> = files_of(&next).map(|f| f.sha256.to_string()).collect();
            next.alt.retain(|sha, _| named.contains(sha));
            let next = ops::stamped(next, e.asset.rev, &w.now);
            w.put(Some(&e), next, None, false)
        })
    }

    /// The last one first; all are looked at before one is written. Several changes of one asset go back in one step, to
    /// what it was before the first of them, when nothing else changed it between them or since.
    fn undo(&self, changes: &[AssetUndo]) -> Result<Vec<AssetChange>> {
        self.write(|w| {
            let mut chains: Vec<(&AssetId, Vec<u64>)> = Vec::new();
            for u in changes.iter().rev() {
                match chains.iter_mut().find(|(id, _)| **id == u.id) {
                    Some((_, revs)) => revs.push(u.rev),
                    None => chains.push((&u.id, vec![u.rev])),
                }
            }
            let mut plan = Vec::new();
            for (id, revs) in chains {
                let e = w.entry(id)?;
                let unbroken = revs.windows(2).all(|two| two[0] == two[1] + 1);
                if e.asset.rev != revs[0] || !unbroken {
                    return Err(AssetError::Outdated {
                        name: e.asset.name.clone(),
                        rev: e.asset.rev,
                    });
                }
                let first = revs[revs.len() - 1];
                let before = w.before(id, first);
                if before.is_none() && first > 1 {
                    return Err(AssetError::Refused {
                        message: format!(
                            "The state of @{} before is not kept any more.",
                            e.asset.name
                        ),
                    });
                }
                plan.push((e, before));
            }
            let mut out = Vec::new();
            for (e, before) in plan {
                out.push(match before {
                    // It was made by this change.
                    None => w.delete(&e)?,
                    Some((b, None)) => w.restore(&e, b)?,
                    Some((b, deleted)) => {
                        let next = ops::back(&e.asset, &b, &w.now);
                        w.put(Some(&e), next, deleted, false)?
                    }
                });
            }
            Ok(out)
        })
    }

    fn find_file(&self, id: &AssetId, sha: &Sha256, path: PathBuf) -> Result<AssetChange> {
        let entry = self.entry(id)?;
        let Some(old) = files_of(&entry.asset).find(|f| f.sha256 == *sha).cloned() else {
            return Err(AssetError::Refused {
                message: "The asset has no such file.".into(),
            });
        };
        let source = graft_types::FileSource::Path {
            path: path.clone(),
            link: old.link.is_some(),
        };
        let taken = self.take(vec![graft_types::FileInput::of(source)], None)?;
        let found = &taken.files[0].file;
        if found.sha256 != *sha {
            self.drop_new(&taken.new);
            return Err(AssetError::BadFile {
                message: format!(
                    "{} has other content. Edit the asset to use it as a new version",
                    path.display()
                ),
                path,
            });
        }
        if found.link.is_none() {
            // The copy is back; under the name each version has.
            for f in files_of(&entry.asset).filter(|f| f.sha256 == *sha && f.link.is_none()) {
                if f.name != found.name {
                    let (mut from, _) = crate::disk::open_source(&path)?;
                    let copied = crate::disk::copy_in(&self.layout, &mut from, f.bytes)
                        .map_err(|e| self.copy_error(&path, &e))?;
                    self.place(copied, f.name.clone())?;
                }
            }
            self.drop_new(&taken.new);
            return Ok(unchanged(&entry.asset));
        }
        self.write(|w| {
            let e = w.at(id, None)?;
            let mut next = e.asset.clone();
            for f in next.versions.iter_mut().flat_map(|v| &mut v.files) {
                if f.sha256 == *sha && f.link.is_some() {
                    f.link = found.link.clone();
                }
            }
            let next = ops::stamped(next, e.asset.rev, &w.now);
            w.put(Some(&e), next, None, false)
        })
    }

    pub fn files(&self, id: &AssetId, version: Option<u32>) -> Result<Vec<AssetFileState>> {
        let e = self.entry(id)?;
        let n = version.unwrap_or(e.asset.current);
        let Some(v) = e.asset.version_no(n) else {
            return Err(AssetError::Refused {
                message: format!("@{} has no version {n} any more", e.asset.name),
            });
        };
        let state = |f: &AssetFile| AssetFileState {
            label: f.label.clone(),
            sha256: f.sha256.clone(),
            state: self.file_state(f),
        };
        Ok(v.files.iter().map(state).collect())
    }

    /// Writes the last use; gives those it was written for (each at most once a minute).
    pub fn used(&self, ids: &BTreeSet<AssetId>) -> Result<Vec<AssetId>> {
        let recent = rfc3339(SystemTime::now() - USED_EVERY);
        let due = |e: &Entry| e.asset.used.as_ref().is_none_or(|u| *u < recent);
        let any = |id: &&AssetId| self.entry(id).is_ok_and(|e| due(&e));
        if !ids.iter().any(|id| any(&id)) {
            return Ok(Vec::new());
        }
        self.write(|w| {
            let mut written = Vec::new();
            for id in ids {
                // One that was deleted or cannot be read has no last use to write.
                if let Ok(e) = w.at(id, None)
                    && due(&e)
                {
                    let mut next = e.asset.clone();
                    next.used = Some(w.now.clone());
                    w.save(&next, None)?;
                    written.push(id.clone());
                }
            }
            Ok(written)
        })
    }

    /// Forgets which small pictures could not be made (the setup installed ffmpeg meanwhile).
    pub fn set_tools(&self, ffmpeg: Option<PathBuf>, ffprobe: Option<PathBuf>) {
        let mut o = lock(&self.options);
        (o.ffmpeg, o.ffprobe) = (ffmpeg, ffprobe);
        lock(&self.no_thumb).clear();
    }
}

/// `read` for every id once, all before anything is changed.
fn each<T>(ids: &[AssetId], read: impl Fn(&AssetId) -> Result<T>) -> Result<Vec<T>> {
    let mut seen = HashSet::new();
    ids.iter().filter(|id| seen.insert(*id)).map(read).collect()
}

impl Writer<'_> {
    fn name_is_free(&self, name: &str, but: Option<&AssetId>) -> Result<()> {
        self.lib.name_is_free(name, but)
    }

    fn delete(&self, e: &Entry) -> Result<AssetChange> {
        let next = ops::stamped(e.asset.clone(), e.asset.rev, &self.now);
        self.put(Some(e), next, Some(self.now.clone()), false)
    }

    /// `state` as the newest revision, not deleted, under a name that is free.
    fn restore(&self, e: &Entry, state: Asset) -> Result<AssetChange> {
        let mut next = ops::back(&e.asset, &state, &self.now);
        next.name = self.free_name(&next.name, Some(&next.id))?;
        self.put(Some(e), next, None, false)
    }
}
