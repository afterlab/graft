//! A library that is kept in memory only: the calls, before the real one is there. Files are read where they are.

use crate::{
    Result, facts,
    ops::{self, Taken},
    query::{self, Entry},
};
use graft_types::{
    Asset, AssetCall, AssetChange, AssetEdit, AssetError, AssetFile, AssetFileState, AssetId,
    AssetName, AssetReply, AssetThumb, AssetUndo, FileInput, FileKind, FileSource, FileState,
    Sha256,
    asset_names::{free_name, name_key},
    fs_util::{rfc3339_now, sha256_file},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::Mutex,
};

#[derive(Default)]
struct State {
    all: BTreeMap<AssetId, Entry>,
    before: HashMap<(AssetId, u64), Entry>,
    paths: HashMap<Sha256, PathBuf>,
}

#[derive(Default)]
pub struct MemoryLibrary {
    state: Mutex<State>,
}

impl State {
    fn get(&self, id: &AssetId) -> Result<&Entry> {
        self.all.get(id).ok_or_else(|| AssetError::NotFound {
            which: id.to_string(),
        })
    }

    fn live(&self) -> impl Iterator<Item = &Asset> {
        self.all
            .values()
            .filter(|e| e.deleted.is_none())
            .map(|e| &e.asset)
    }

    fn free(&self, name: &str, but: Option<&AssetId>) -> String {
        let taken: BTreeSet<String> = self
            .live()
            .filter(|a| Some(&a.id) != but)
            .map(|a| name_key(&a.name))
            .collect();
        free_name(name, |k| taken.contains(k))
    }

    fn put(&mut self, asset: Asset, deleted: Option<String>, new_version: bool) -> AssetChange {
        let undo = AssetUndo {
            id: asset.id.clone(),
            rev: asset.rev,
        };
        if let Some(old) = self.all.get(&asset.id) {
            self.before
                .insert((asset.id.clone(), asset.rev), old.clone());
        }
        self.all
            .insert(asset.id.clone(), Entry::new(asset.clone(), deleted));
        AssetChange {
            asset,
            undo: Some(undo),
            new_version,
        }
    }

    fn take(&mut self, files: Vec<FileInput>, asset: Option<&Asset>) -> Result<Vec<Taken>> {
        let mut out = Vec::new();
        for f in files {
            let mut file = match &f.source {
                FileSource::Keep { sha256 } => asset
                    .and_then(|a| {
                        let mut all = a.versions.iter().rev().flat_map(|v| &v.files);
                        all.find(|x| x.sha256 == *sha256).cloned()
                    })
                    .ok_or_else(|| AssetError::NotFound {
                        which: sha256.to_string(),
                    })?,
                FileSource::Path { path, .. } => {
                    let file = read(path).map_err(|e| AssetError::BadFile {
                        path: path.clone(),
                        message: format!("{}: {e}", path.display()),
                    })?;
                    self.paths.insert(file.sha256.clone(), path.clone());
                    file
                }
            };
            if let Some(said) = f.said {
                file.said = Some(said).filter(|s| !s.is_empty());
            }
            out.push(Taken {
                file,
                label: f.label,
                alt: f.alt,
            });
        }
        Ok(out)
    }

    fn delete(&mut self, id: &AssetId, gone: bool) -> Result<AssetChange> {
        let mut a = self.get(id)?.asset.clone();
        let now = rfc3339_now();
        if !gone {
            a.name = self.free(&a.name, Some(id));
        }
        Ok(self.put(
            ops::stamped(a.clone(), a.rev, &now),
            gone.then_some(now),
            false,
        ))
    }
}

fn read(path: &Path) -> std::io::Result<AssetFile> {
    let facts = facts::read(path)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    Ok(AssetFile {
        label: path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        kind: facts.kind,
        sha256: Sha256::new(sha256_file(path, None)?),
        bytes: path.metadata()?.len(),
        mime: facts.mime.into(),
        name: name.into_owned(),
        width: facts.width,
        height: facts.height,
        seconds: facts.seconds,
        has_sound: facts.has_sound,
        said: None,
        link: None,
        extra: Default::default(),
    })
}

impl MemoryLibrary {
    pub fn call(&self, call: AssetCall) -> Result<AssetReply> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = rfc3339_now();
        Ok(match call {
            AssetCall::List { query } => AssetReply::List(query::list(s.all.values(), &query)),
            AssetCall::Get { id } => {
                AssetReply::Asset(s.all.get(&id).map(|e| Box::new(e.asset.clone())))
            }
            AssetCall::Find { name } => {
                let key = name_key(name.trim_start_matches('@'));
                let found = s.live().find(|a| name_key(&a.name) == key);
                AssetReply::Asset(found.map(|a| Box::new(a.clone())))
            }
            AssetCall::Names => {
                let name = |a: &Asset| AssetName {
                    id: a.id.clone(),
                    name: a.name.clone(),
                    labels: a.now().map_or(Vec::new(), |v| {
                        v.files.iter().map(|f| f.label.clone()).collect()
                    }),
                };
                AssetReply::Names(s.live().map(name).collect())
            }
            AssetCall::FreeName { name } => AssetReply::Name(s.free(&name, None)),
            AssetCall::Add { asset } => {
                let files = s.take(asset.files, None)?;
                let edit = AssetEdit {
                    name: Some(asset.name),
                    kind: asset.kind,
                    tags: Some(asset.tags),
                    called: Some(asset.called),
                    description: Some(asset.description),
                    loras: Some(asset.loras),
                    made_by: asset.made_by,
                    ..AssetEdit::default()
                };
                let made = ops::make(edit, files, &now)?;
                let free = s.free(&made.name, None);
                if free != made.name {
                    return Err(AssetError::NameTaken {
                        name: made.name,
                        free,
                    });
                }
                AssetReply::Change(Box::new(s.put(made, None, true)))
            }
            AssetCall::Edit { id, rev, mut edit } => {
                let asset = s.get(&id)?.asset.clone();
                if asset.rev != rev {
                    return Err(AssetError::Outdated {
                        name: asset.name,
                        rev: asset.rev,
                    });
                }
                let files = match edit.files.take() {
                    Some(f) => Some(s.take(f, Some(&asset))?),
                    None => None,
                };
                let change = match ops::change(&asset, *edit, files, &now)? {
                    None => AssetChange {
                        asset,
                        undo: None,
                        new_version: false,
                    },
                    Some((next, new_version)) => {
                        let free = s.free(&next.name, Some(&id));
                        if free != next.name {
                            return Err(AssetError::NameTaken {
                                name: next.name,
                                free,
                            });
                        }
                        s.put(next, None, new_version)
                    }
                };
                AssetReply::Change(Box::new(change))
            }
            AssetCall::Tag { ids, add, remove } => {
                let gone: BTreeSet<String> = remove.iter().map(|t| name_key(t)).collect();
                let mut out = Vec::new();
                for id in ids {
                    let asset = s.get(&id)?.asset.clone();
                    let mut tags = asset.tags.clone();
                    tags.extend(add.iter().cloned());
                    tags.retain(|t| !gone.contains(&name_key(t)));
                    let edit = AssetEdit {
                        tags: Some(tags),
                        ..AssetEdit::default()
                    };
                    if let Some((next, _)) = ops::change(&asset, edit, None, &now)? {
                        out.push(s.put(next, None, false));
                    }
                }
                AssetReply::Changes(out)
            }
            AssetCall::Duplicate { id } => {
                let asset = s.get(&id)?.asset.clone();
                let copy = ops::duplicate(&asset, s.free(&asset.name, None), &now);
                AssetReply::Change(Box::new(s.put(copy, None, true)))
            }
            AssetCall::Delete { ids } => AssetReply::Changes(
                ids.iter()
                    .map(|id| s.delete(id, true))
                    .collect::<Result<_>>()?,
            ),
            AssetCall::Restore { ids } => AssetReply::Changes(
                ids.iter()
                    .map(|id| s.delete(id, false))
                    .collect::<Result<_>>()?,
            ),
            AssetCall::Undo { changes } => {
                let mut out = Vec::new();
                for u in changes {
                    let is = s.get(&u.id)?.clone();
                    if is.asset.rev != u.rev {
                        return Err(AssetError::Outdated {
                            name: is.asset.name,
                            rev: is.asset.rev,
                        });
                    }
                    let change = match s.before.get(&(u.id.clone(), u.rev)).cloned() {
                        Some(b) => s.put(ops::back(&is.asset, &b.asset, &now), b.deleted, false),
                        None => s.delete(&u.id, true)?,
                    };
                    out.push(change);
                }
                AssetReply::Changes(out)
            }
            AssetCall::Files { id, version } => {
                let a = &s.get(&id)?.asset;
                let files = a.version_no(version.unwrap_or(a.current));
                let state = |f: &AssetFile| {
                    let path = s.paths.get(&f.sha256).cloned().unwrap_or_default();
                    AssetFileState {
                        label: f.label.clone(),
                        sha256: f.sha256.clone(),
                        state: if path.is_file() {
                            FileState::Ready { path }
                        } else {
                            FileState::Gone { path }
                        },
                    }
                };
                AssetReply::Files(files.map_or(Vec::new(), |v| v.files.iter().map(state).collect()))
            }
            AssetCall::Thumb { id, sha256 } => {
                let mut files = s.get(&id)?.asset.versions.iter().flat_map(|v| &v.files);
                let picture = files.any(|f| f.sha256 == sha256 && f.kind == FileKind::Picture);
                let path = s.paths.get(&sha256).filter(|_| picture).cloned();
                AssetReply::Thumb(
                    path.map_or(AssetThumb::None, |path| AssetThumb::Picture { path }),
                )
            }
            AssetCall::Used { ids } => {
                for id in ids {
                    if let Some(e) = s.all.get_mut(&id) {
                        e.asset.used = Some(now.clone());
                    }
                }
                AssetReply::Done
            }
            AssetCall::UsedBy { .. } => AssetReply::Uses(Vec::new()),
            _ => {
                return Err(AssetError::Refused {
                    message: "The library cannot do this yet.".into(),
                });
            }
        })
    }
}
