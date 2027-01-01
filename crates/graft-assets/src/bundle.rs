//! `<name>.assets.zip`: assets on their way to another PC. Inside: `assets.json` and `files/<16 hex digits>/<name>`.
//!
//! An archive may come from anybody. It is checked whole before a byte is written; no path of it is ever used as a path
//! here (a file gets its place from its own hash and a name made safe); what it says of a file is read from the file.

use crate::{
    Library, Result, card, disk, ops,
    store::{Writer, check_asset, files_of},
};
use graft_types::{
    Asset, AssetChange, AssetError, AssetFile, AssetId, AssetSummary, AssetVersion, FileRef,
    FileState, ImportChoice, ImportItem, ImportPlan, ImportState, Sha256,
    asset_names::{check_label, check_name, clean_name, name_key},
    fs_util::{self, hex, rfc3339_now},
};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
use zip::{CompressionMethod, ZipArchive, write::SimpleFileOptions};

const FORMAT: &str = "graft.assets";
const VERSION: u32 = 1;
const LIST: &str = "assets.json";
/// The limits of workflow bundles.
const MAX_ENTRIES: usize = 100_000;
const MAX_UNPACKED: u64 = 64 << 30;
const MAX_LIST: u64 = 64 << 20;

#[derive(Serialize, Deserialize)]
struct List {
    format: String,
    version: u32,
    assets: Vec<Asset>,
}

fn bad(message: impl Into<String>) -> AssetError {
    AssetError::BadBundle {
        message: message.into(),
    }
}

/// `files/<16 hex>/<name>` in the archive.
fn inside(f: &AssetFile) -> String {
    format!("files/{}/{}", &f.sha256.as_str()[..16], f.name)
}

/// Assets read from an archive or a card, checked, with where each file is.
pub(crate) struct Source {
    pub assets: Vec<Asset>,
    pub files: Files,
}

pub(crate) enum Files {
    /// The number of the entry, by its name.
    Zip(Box<ZipArchive<File>>, HashMap<String, usize>),
    /// The pictures beside a character.json, by hash.
    Folder(HashMap<Sha256, PathBuf>),
}

impl Files {
    fn copy(&mut self, lib: &Library, f: &AssetFile) -> Result<disk::Copied> {
        let shown = f.name.clone();
        let failed = |e: io::Error| match e.kind() {
            io::ErrorKind::StorageFull => AssetError::NoRoom { needed: f.bytes },
            _ => bad(format!("{shown}: {e}")),
        };
        let copied = match self {
            Self::Zip(zip, entries) => {
                let at = entries[&inside(f)];
                let mut entry = zip.by_index(at).map_err(|e| failed(e.into()))?;
                disk::copy_in(&lib.layout, &mut entry, f.bytes).map_err(failed)?
            }
            Self::Folder(paths) => {
                let (mut from, _) = disk::open_source(&paths[&f.sha256])?;
                disk::copy_in(&lib.layout, &mut from, f.bytes).map_err(failed)?
            }
        };
        if copied.sha256 != f.sha256 || copied.bytes != f.bytes {
            return Err(bad(format!("{} is damaged", f.name)));
        }
        Ok(copied)
    }
}

/// Reads and checks a file of assets, or a Character card.
fn open(path: &Path, lib: &Library) -> Result<Source> {
    if card::is_card(path) {
        return card::read(path, lib);
    }
    let (file, _) = disk::open_source(path)?;
    let mut zip = ZipArchive::new(file).map_err(|e| bad(e.to_string()))?;
    if zip.len() > MAX_ENTRIES {
        return Err(bad("it has too many entries"));
    }
    let (mut entries, mut keys, mut total) = (HashMap::new(), HashSet::new(), 0u64);
    for i in 0..zip.len() {
        let entry = zip.by_index_raw(i).map_err(|e| bad(e.to_string()))?;
        let name = entry.name().map_err(|e| bad(e.to_string()))?.into_owned();
        if entry.is_dir() {
            continue;
        }
        let ours = name == LIST || name.starts_with("files/");
        if !ours || !FileRef::is_portable(&name) || entry.is_symlink() || entry.encrypted() {
            return Err(bad(format!("it holds something unexpected, {name:?}")));
        }
        // On Windows two names that differ in case are one file.
        if !keys.insert(name.to_lowercase()) {
            return Err(bad(format!("{name:?} is in it twice")));
        }
        total = total.saturating_add(entry.size());
        entries.insert(name, i);
    }
    if total > MAX_UNPACKED {
        return Err(bad("it would unpack to more than 64 GiB"));
    }
    let Some(list) = entries.get(LIST) else {
        return Err(bad(format!("there is no {LIST} in it")));
    };
    let mut json = Vec::new();
    zip.by_index(*list)
        .map_err(|e| bad(e.to_string()))?
        .take(MAX_LIST + 1)
        .read_to_end(&mut json)
        .map_err(|e| bad(e.to_string()))?;
    if json.len() as u64 > MAX_LIST {
        return Err(bad(format!("its {LIST} is too large")));
    }
    #[derive(Deserialize)]
    struct Head {
        format: String,
        version: u32,
    }
    let head: Head = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
    if head.format != FORMAT {
        return Err(bad("it is no file of assets"));
    }
    if head.version > VERSION {
        return Err(bad("a newer Graft made it"));
    }
    let list: List = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
    let mut ids = HashSet::new();
    let mut assets = Vec::new();
    for a in list.assets {
        let a = cleaned(a)?;
        if !ids.insert(a.id.clone()) {
            return Err(bad(format!("@{} is in it twice", a.name)));
        }
        for f in files_of(&a) {
            let size = match entries.get(&inside(f)) {
                Some(i) => zip.by_index_raw(*i).map_err(|e| bad(e.to_string()))?.size(),
                None => return Err(bad(format!("{} of @{} is missing", f.name, a.name))),
            };
            if size != f.bytes {
                return Err(bad(format!("{} of @{} is damaged", f.name, a.name)));
            }
        }
        assets.push(a);
    }
    if assets.is_empty() {
        return Err(bad("there is no asset in it"));
    }
    Ok(Source {
        assets,
        files: Files::Zip(Box::new(zip), entries),
    })
}

/// An asset of an archive as this library could hold it: a valid id, names by the rules, no link to a file of this PC.
fn cleaned(mut a: Asset) -> Result<Asset> {
    if !AssetId::is_valid(a.id.as_str()) {
        return Err(bad("an asset has no valid id"));
    }
    a.name = check_name(&a.name).unwrap_or_else(|_| clean_name(&a.name, a.kind.as_str()));
    a.tags = ops::tags(&a.tags);
    a.used = None;
    a.extra.remove("deleted");
    for v in &mut a.versions {
        let mut labels = HashSet::new();
        if v.files.is_empty() || v.n == 0 {
            return Err(bad(format!("a version of @{} has no files", a.name)));
        }
        for f in &mut v.files {
            f.link = None;
            f.label = check_label(&f.label).map_err(|e| bad(format!("{:?}: {e}", f.label)))?;
            if !labels.insert(name_key(&f.label)) {
                return Err(bad(format!(
                    "two files of @{} are called {}",
                    a.name, f.label
                )));
            }
        }
        if v.loras.iter().any(|l| !ops::is_sha(l.sha256.as_str())) {
            return Err(bad(format!("a LoRA of @{} has no hash", a.name)));
        }
    }
    check_asset(&a).map_err(|e| bad(format!("@{}: {e}", a.name)))?;
    a.last = ops::highest(&a);
    Ok(a)
}

/// Whether two versions give the same results, whatever their number.
fn same(a: &AssetVersion, b: &AssetVersion) -> bool {
    let file = |f: &AssetFile| (f.label.clone(), f.sha256.clone(), f.said.clone());
    a.called == b.called
        && a.description == b.description
        && a.loras == b.loras
        && a.files.iter().map(file).eq(b.files.iter().map(file))
}

/// The versions of `theirs` that `ours` does not have.
fn missing<'a>(ours: &Asset, theirs: &'a Asset) -> Vec<&'a AssetVersion> {
    let mut all: Vec<&AssetVersion> = theirs
        .versions
        .iter()
        .filter(|v| !ours.versions.iter().any(|o| same(o, v)))
        .collect();
    all.sort_by_key(|v| v.n);
    all
}

/// `ours` with what `theirs` has beyond it. Nothing of ours goes or changes its number; a newer version of theirs becomes
/// the current one.
fn merged(ours: &Asset, theirs: &Asset, now: &str) -> Asset {
    let mut next = ours.clone();
    let mut last = ops::highest(ours);
    for v in missing(ours, theirs) {
        let mut v = v.clone();
        let theirs_now = v.n == theirs.current;
        if next.version_no(v.n).is_some() {
            v.n = last + 1;
        }
        last = last.max(v.n);
        if theirs_now && v.n > next.current {
            next.current = v.n;
        }
        next.versions.push(v);
    }
    next.versions.sort_by_key(|v| v.n);
    next.last = last;
    let tags: Vec<String> = ours.tags.iter().chain(&theirs.tags).cloned().collect();
    next.tags = ops::tags(&tags);
    for (sha, text) in &theirs.alt {
        next.alt.entry(sha.clone()).or_insert_with(|| text.clone());
    }
    ops::stamped(next, ours.rev, now)
}

impl Library {
    fn export_list(
        &self,
        ids: &[AssetId],
        all: bool,
    ) -> Result<(Vec<Asset>, BTreeMap<String, (AssetFile, PathBuf)>)> {
        let (mut assets, mut files) = (Vec::new(), BTreeMap::new());
        let mut seen = HashSet::new();
        for id in ids.iter().filter(|id| seen.insert(*id)) {
            let mut a = self.entry(id)?.asset.clone();
            if !all {
                a.versions.retain(|v| v.n == a.current);
                let named: HashSet<String> = files_of(&a).map(|f| f.sha256.to_string()).collect();
                a.alt.retain(|sha, _| named.contains(sha));
            }
            a.used = None;
            for f in a.versions.iter_mut().flat_map(|v| &mut v.files) {
                let path = match self.file_state(f) {
                    FileState::Ready { path } => path,
                    FileState::Gone { .. } => {
                        return Err(AssetError::Refused {
                            message: format!(
                                "@{}.{} is not there, so it cannot be exported",
                                a.name, f.label
                            ),
                        });
                    }
                    FileState::Changed { .. } => {
                        return Err(AssetError::Refused {
                            message: format!("@{}.{} was changed outside Graft", a.name, f.label),
                        });
                    }
                };
                // Where the file is on this PC is nobody else's business.
                f.link = None;
                files.insert(inside(f), (f.clone(), path));
            }
            assets.push(a);
        }
        if assets.is_empty() {
            return Err(AssetError::Refused {
                message: "There is nothing to export.".into(),
            });
        }
        Ok((assets, files))
    }

    pub(crate) fn export_bytes(&self, ids: &[AssetId], all: bool) -> Result<u64> {
        let (_, files) = self.export_list(ids, all)?;
        Ok(files.values().map(|(f, _)| f.bytes).sum())
    }

    /// Written under a temporary name beside `target` and renamed, so there is a whole file or none.
    pub(crate) fn export(&self, ids: &[AssetId], target: &Path, all: bool) -> Result<u64> {
        let (assets, files) = self.export_list(ids, all)?;
        let refused = |message: String| AssetError::Refused { message };
        let dir = target.parent().filter(|d| !d.as_os_str().is_empty());
        let dir = dir.unwrap_or(Path::new("."));
        fs::create_dir_all(dir).map_err(|e| disk::io_error(dir, &e))?;
        let full = |p: &Path| fs_util::canonicalize(p).unwrap_or_else(|_| p.to_owned());
        if full(dir).starts_with(full(&self.layout.root)) {
            return Err(refused("Choose a folder outside the library.".into()));
        }
        let linked = |p: &Path| {
            self.derived().is_ok_and(|d| {
                let mut files = d.entries.iter().flat_map(|e| files_of(&e.asset));
                files.any(|f| f.link.as_ref().is_some_and(|l| l.path == p))
            })
        };
        if target.exists() && linked(&full(target)) {
            return Err(refused(
                "An asset uses this file where it is. Choose another name.".into(),
            ));
        }
        if target.is_dir() {
            return Err(refused(format!("{} is a folder", target.display())));
        }
        let mut tmp = target.as_os_str().to_owned();
        tmp.push(format!(".{}.part", std::process::id()));
        let tmp = PathBuf::from(tmp);
        let list = List {
            format: FORMAT.into(),
            version: VERSION,
            assets,
        };
        // A name that is there already is not ours to write or to remove.
        let new = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| disk::io_error(&tmp, &e))?;
        let written = write_zip(new, &list, &files).and_then(|()| {
            fs_util::rename(&tmp, target)?;
            Ok(target.metadata()?.len())
        });
        written.map_err(|e| {
            let _ = fs_util::remove_file(&tmp);
            disk::io_error(target, &e)
        })
    }

    pub(crate) fn import_plan(&self, file: &Path) -> Result<ImportPlan> {
        let source = open(file, self)?;
        let mut names = HashSet::new();
        let (mut out, mut all) = (Vec::new(), HashMap::new());
        for a in &source.assets {
            let ours = self.entry(&a.id).ok();
            let mut new: HashMap<Sha256, u64> = HashMap::new();
            for f in files_of(a).filter(|f| !self.copies_there(&[(*f).clone()])) {
                new.insert(f.sha256.clone(), f.bytes);
            }
            let bytes = new.values().sum();
            all.extend(new);
            let (name, state) = match &ours {
                Some(e) if e.deleted.is_none() && missing(&e.asset, a).is_empty() => {
                    (e.asset.name.clone(), ImportState::Same)
                }
                Some(e) => (e.asset.name.clone(), ImportState::NewVersions),
                None => {
                    let d = self.derived()?;
                    let taken = |k: &str| {
                        names.contains(k)
                            || d.entries
                                .iter()
                                .any(|e| e.deleted.is_none() && e.key() == k)
                    };
                    let free = graft_types::asset_names::free_name(&a.name, taken);
                    let state = if free == a.name {
                        ImportState::New
                    } else {
                        ImportState::NameTaken
                    };
                    (free, state)
                }
            };
            names.insert(name_key(&name));
            out.push(ImportItem {
                asset: AssetSummary::from(a),
                bytes,
                name,
                state,
            });
        }
        Ok(ImportPlan {
            assets: out,
            bytes: all.values().sum(),
        })
    }

    pub(crate) fn import(&self, file: &Path, choices: &[ImportChoice]) -> Result<Vec<AssetChange>> {
        let mut source = open(file, self)?;
        let choice = |id: &AssetId| choices.iter().find(|c| c.id == *id);
        source
            .assets
            .retain(|a| !choice(&a.id).is_some_and(|c| c.skip));
        for a in &mut source.assets {
            if let Some(name) = choice(&a.id).and_then(|c| c.name.as_deref()) {
                a.name = ops::good_name(name)?;
            }
        }
        let mut need: BTreeMap<String, AssetFile> = BTreeMap::new();
        for f in source.assets.iter().flat_map(files_of) {
            need.insert(inside(f), f.clone());
        }
        let bytes = need
            .values()
            .filter(|f| !self.copies_there(&[(*f).clone()]))
            .map(|f| f.bytes)
            .sum();
        self.check_room(bytes)?;
        let (mut new, mut facts) = (Vec::new(), HashMap::new());
        for f in need.values() {
            let placed = source
                .files
                .copy(self, f)
                .and_then(|copied| self.place(copied, f.name.clone()));
            match placed {
                Ok((file, is_new)) => {
                    if is_new {
                        new.push(file.clone());
                    }
                    facts.insert(f.sha256.clone(), file);
                }
                Err(e) => {
                    self.drop_new(&new);
                    return Err(e);
                }
            }
        }
        // What a file is comes from the file, not from the list.
        for f in source
            .assets
            .iter_mut()
            .flat_map(|a| &mut a.versions)
            .flat_map(|v| &mut v.files)
        {
            let is = &facts[&f.sha256];
            *f = AssetFile {
                label: f.label.clone(),
                said: f.said.take(),
                name: f.name.clone(),
                extra: std::mem::take(&mut f.extra),
                ..is.clone()
            };
        }
        let done = self.write(|w| {
            let all: Vec<AssetFile> = need.values().cloned().collect();
            if !self.copies_there(&all) {
                return Err(AssetError::Io {
                    message: "the copies went away meanwhile; import again".into(),
                });
            }
            // One that cannot be read here is not written over, and stops the import before anything is written.
            for a in &source.assets {
                if let Err(e @ AssetError::Damaged { .. }) = w.entry(&a.id) {
                    return Err(e);
                }
            }
            source.assets.iter().map(|a| w.import(a)).collect()
        });
        if done.is_err() {
            self.drop_new(&new);
        }
        let done: Vec<Option<AssetChange>> = done?;
        Ok(done.into_iter().flatten().collect())
    }
}

impl Writer<'_> {
    fn import(&self, theirs: &Asset) -> Result<Option<AssetChange>> {
        match self.entry(&theirs.id) {
            Ok(ours) => {
                if ours.deleted.is_none() && missing(&ours.asset, theirs).is_empty() {
                    return Ok(None);
                }
                let new_version = !missing(&ours.asset, theirs).is_empty();
                let mut next = merged(&ours.asset, theirs, &self.now);
                next.name = self.free_name(&next.name, Some(&next.id))?;
                self.put(Some(&ours), next, None, new_version).map(Some)
            }
            Err(AssetError::NotFound { .. }) => {
                let mut next = theirs.clone();
                next.rev = 1;
                next.name = self.free_name(&next.name, None)?;
                next.changed = self.now.clone();
                self.put(None, next, None, true).map(Some)
            }
            Err(e) => Err(e),
        }
    }
}

fn write_zip(
    to: File,
    list: &List,
    files: &BTreeMap<String, (AssetFile, PathBuf)>,
) -> io::Result<()> {
    let mut zip = zip::ZipWriter::new(to);
    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    // Pictures, sound and video are compressed already.
    let stored = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .large_file(true);
    zip.start_file(LIST, deflated).map_err(io::Error::other)?;
    zip.write_all(&serde_json::to_vec_pretty(list)?)?;
    let mut buf = vec![0u8; 1 << 20];
    for (name, (file, from)) in files {
        zip.start_file(name.as_str(), stored)
            .map_err(io::Error::other)?;
        let (mut from, mut hasher) = (File::open(from)?, sha2::Sha256::new());
        loop {
            let n = from.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            zip.write_all(&buf[..n])?;
        }
        if hex(&hasher.finalize()) != file.sha256.as_str() {
            return Err(io::Error::other(format!(
                "{} has other content now",
                file.name
            )));
        }
    }
    zip.finish().map_err(io::Error::other)?.sync_all()
}

/// The time an asset made here gets.
pub(crate) fn now() -> String {
    rfc3339_now()
}
