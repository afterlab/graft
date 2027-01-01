//! Bringing a model file of the user's into a model folder (contract: `core-api.md` §12): what the file is and where it
//! can go, one question, and the work. An agent can ask for any path, so what is not a model file on this PC gets one
//! answer, whatever is there.

use super::{LocalEngine, prepare::ImportPlan};
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, EngineEvent, FoundModel,
    ImportFolder, ImportFound, ImportHow, ImportModel, ImportReport, ModelEntry, ModelFind, Result,
    util::{other, short_id},
};
use graft_registry::{
    Detected, FileFormat, Looked, ModelRoot, RootLayout,
    download::{free_bytes, same_drive},
    format_of, hash_file,
    import::{self, FileStamp, ImportError},
    models::sidecar,
};
use graft_types::{docfile::canonical, folder, fs_util};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

const REFUSED: &str = "Graft can bring in one model file of this PC, by its whole path: .safetensors, .gguf, .ckpt, .pt, .pth, .bin, .th, .onnx or .cube. That is not one, or it is not there.";
const CHANGED: &str =
    "The file is not the one that was looked at any more, so it was not brought in. Look again.";

/// A copy that is done by then is answered with its model; a longer one goes on in the background.
const WAIT: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 10 });

/// What was found out before anything is asked.
struct Seen {
    report: ImportReport,
    from: PathBuf,
    stamp: FileStamp,
    /// The folder it goes to, its root, and its name below that.
    to: Option<(PathBuf, String)>,
}

/// Tells the work on another thread that nobody waits for it any more.
struct Gone(Arc<AtomicBool>);

impl Drop for Gone {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Why an import that had begun was not finished.
pub(super) fn why(e: &ImportError, to: &Path) -> String {
    let name = |p: &Path| {
        let name = p.file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    };
    match e {
        ImportError::Changed => CHANGED.into(),
        ImportError::Taken => {
            let dir = to.parent().unwrap_or(to);
            taken(&name(to), &import::free_name(dir, &name(to)))
        }
        ImportError::Same(_) => "The same model is here already.".into(),
        ImportError::Stopped => "The import was stopped.".into(),
        ImportError::DiskFull => {
            "There is not enough free space for the file, so it was not brought in.".into()
        }
        ImportError::Io(e) => format!("The file could not be brought in: {e}"),
    }
}

fn taken(name: &str, free: &str) -> String {
    format!(
        "The folder has a file called {name} already, and nothing is written over. Give another name: {free} is free."
    )
}

/// A path to another computer, or to a device: nobody is asked for it, not even whether it is there.
fn is_elsewhere(path: &Path) -> bool {
    let text = path.to_string_lossy();
    let plain = text.strip_prefix(r"\\?\").filter(|rest| {
        let b = rest.as_bytes();
        b.len() > 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
    });
    let text = plain.unwrap_or(&text);
    // `name:stream` is a part of a file that no folder shows.
    let drive = if cfg!(windows) { 2 } else { usize::MAX };
    let stream = text.get(drive..).is_some_and(|rest| rest.contains(':'));
    text.starts_with(r"\\") || text.starts_with("//") || stream
}

/// A folder that may not be there yet, with its links followed.
fn real(dir: &Path) -> PathBuf {
    let there = dir.ancestors().find(|d| d.exists()).unwrap_or(dir);
    let rest = dir.strip_prefix(there).unwrap_or(Path::new(""));
    canonical(there)
        .components()
        .chain(rest.components())
        .collect()
}

/// The model folder that holds `path`, the innermost one. All with their links followed.
fn root_of<'a>(roots: &'a [(ModelRoot, PathBuf)], path: &Path) -> Option<&'a ModelRoot> {
    let holds = roots.iter().filter(|(_, real)| path.starts_with(real));
    let inner = holds.max_by_key(|(_, real)| real.components().count());
    inner.map(|(root, _)| root)
}

/// What the files beside a model, and its header, say about using it.
fn say_recommended(found: &mut FoundModel) {
    let info = sidecar::read_cached(&found.model.path);
    found.trigger_words = info.trigger_words();
    let mut defaults = info
        .defaults
        .clone()
        .current(found.model.detected.arch.as_ref());
    // How the file counts is Graft's own business; the numbers are the ones of now.
    defaults.cfg_from_1 = false;
    found.defaults = (!defaults.is_empty()).then_some(defaults);
}

impl LocalEngine {
    pub(super) async fn find_model_files(&self, req: ModelFind) -> Result<Vec<FoundModel>> {
        if req.rescan {
            self.scan_models().await?;
        }
        let found = |model, fits| FoundModel {
            model,
            fits,
            trigger_words: Vec::new(),
            defaults: None,
        };
        let mut all: Vec<FoundModel> = match &req.resolve {
            Some(name) => {
                let all = self.models.find(name, &req.query).into_iter();
                all.map(|(m, fits)| found(m, Some(fits))).collect()
            }
            None => {
                let all = self.models.list(&req.query).into_iter();
                all.map(|m| found(m, None)).collect()
            }
        };
        if let [one] = all.as_mut_slice() {
            say_recommended(one);
        }
        Ok(all)
    }

    /// What the file is and where it can go; with `start` the question, and after a yes the work.
    pub(super) async fn bring_in(&self, req: ImportModel) -> Result<ImportReport> {
        let gone = Gone(Arc::default());
        let seen = self.looked(&req, &gone).await?;
        let Seen {
            mut report,
            from,
            stamp,
            to,
        } = seen;
        if !req.start {
            return Ok(report);
        }
        if let Some(same) = report.same.first() {
            report.model = Some(same.clone());
            return Ok(report);
        }
        let Some((dir, below)) = to else {
            return Err(other(match &report.found.kind {
                Some(_) => "There is no model folder Graft may write to. Choose a download folder in Preferences > Models.".to_owned(),
                None => format!("The file does not say what it is: give its kind. {}", self.kinds()),
            }));
        };
        if let Some(name) = &report.taken {
            return Err(other(taken(name, &report.name)));
        }
        let to = dir.join(&report.name);
        // A link and a move on one drive write nothing.
        let copies = match req.how {
            ImportHow::Copy => true,
            ImportHow::Move => !same_drive(&from, &dir),
            ImportHow::Link => false,
        };
        if copies {
            self.fits(&dir, stamp.size)?;
        }
        self.ask_to_import(&req, &from, &to, &report).await?;

        // Hours may have passed.
        let again = self.looked(&req, &gone).await?;
        if again.from != from || again.stamp != stamp {
            return Err(other(CHANGED));
        }
        if let Some(same) = again.report.same.first() {
            (report.model, report.same) = (Some(same.clone()), again.report.same);
            return Ok(report);
        }
        let plan = ImportPlan {
            from,
            stamp,
            to,
            moves: req.how == ImportHow::Move,
            done: None,
            note: None,
        };
        if !copies {
            match self.put(&plan, req.how, &gone).await? {
                Put::Done => {
                    self.rescan().await?;
                    self.hub.publish(EngineEvent::ModelsChanged);
                    self.say_what_it_is(&mut report, &plan.to);
                    return Ok(report);
                }
                Put::Same(model) => {
                    report.same = vec![model.clone()];
                    report.model = Some(model);
                    return Ok(report);
                }
                // One drive by its number, two for the system.
                Put::OtherDrive => self.fits(&dir, plan.stamp.size)?,
            }
        }
        let name = match below.is_empty() {
            true => report.name.clone(),
            false => format!("{below}/{}", report.name),
        };
        let to = plan.to.clone();
        let events = self.stream();
        let p = self.start_import(plan, name, req.origin)?;
        match self.import_ended(&p.id, &events, WAIT).await? {
            None => report.preparation = Some(p.id),
            Some(end) => {
                let place = end.done.unwrap_or_else(|| to.clone());
                self.say_what_it_is(&mut report, &place);
                if place != to {
                    report.same = report.model.iter().cloned().collect();
                }
                report.note = end.note.or(report.note);
            }
        }
        Ok(report)
    }

    /// The row of `list_models`, now that it is there.
    fn say_what_it_is(&self, report: &mut ImportReport, place: &Path) {
        let all = self.models.list(&Default::default());
        report.model = all.into_iter().find(|m| m.path == place);
        if report.model.is_none() {
            report.note = Some("The file is in its folder, but Graft does not list it.".into());
        }
    }

    fn fits(&self, dir: &Path, bytes: u64) -> Result<()> {
        let room = self.room_in(dir.to_path_buf());
        if room.fits(bytes) {
            return Ok(());
        }
        let size = fs_util::size_label;
        Err(other(format!(
            "The file needs {} in {}, Graft leaves {} free, and {} are free. Free some space, or link the file instead of copying it.",
            size(bytes),
            dir.display(),
            size(room.keep_free),
            size(room.free.unwrap_or(0))
        )))
    }

    async fn ask_to_import(
        &self,
        req: &ImportModel,
        from: &Path,
        to: &Path,
        report: &ImportReport,
    ) -> Result<()> {
        let verb = match req.how {
            ImportHow::Copy => "Copy",
            ImportHow::Move => "Move",
            ImportHow::Link => "Link",
        };
        let ask = ApprovalRequest {
            id: short_id('a'),
            kind: ApprovalKind::ImportModel {
                from: from.display().to_string(),
                to: to.display().to_string(),
                bytes: report.found.size,
                how: req.how,
                can_run_code: report.found.can_run_code,
            },
            summary: format!(
                "{verb} {} ({}) to {}",
                from.display(),
                fs_util::size_label(report.found.size),
                to.display()
            ),
            details: serde_json::Value::Null,
            origin: req.origin.clone(),
        };
        match self.request_approval_with(ask, None).await? {
            ApprovalDecision::Approved { .. } => Ok(()),
            ApprovalDecision::Denied { reason } => Err(CoreError::Denied {
                reason: reason.unwrap_or_else(|| "the user said not now".into()),
            }),
        }
    }

    /// A link, or a move on one drive.
    async fn put(&self, plan: &ImportPlan, how: ImportHow, gone: &Gone) -> Result<Put> {
        let me = self.me.upgrade();
        let me = me.ok_or_else(|| other("the engine is shutting down"))?;
        let to = plan.to.clone();
        let (plan, gone) = (plan.clone(), gone.0.clone());
        let work = move || {
            // The look did not open a pickle file; the user's yes is for reading it too.
            if is_pickle(&plan.from)
                && let Some(model) = me.same_content(&plan.from, &plan.stamp, &gone)?
            {
                return Ok(Put::Same(model));
            }
            let dir = plan.to.parent().unwrap_or(&plan.to);
            std::fs::create_dir_all(dir)?;
            let done = match how {
                ImportHow::Link => import::link_file(&plan.from, &plan.stamp, &plan.to),
                _ => import::move_file(&plan.from, &plan.stamp, &plan.to),
            };
            match done {
                Err(ImportError::Io(e))
                    if e.kind() == std::io::ErrorKind::CrossesDevices && how == ImportHow::Move =>
                {
                    Ok(Put::OtherDrive)
                }
                other => other.map(|()| Put::Done),
            }
        };

        let done = tokio::task::spawn_blocking(work).await;
        done.map_err(|e| other(e.to_string()))?.map_err(|e| {
            let hint = match how {
                ImportHow::Link if cfg!(windows) => {
                    " Windows allows a link only with Developer Mode on, or on the drive the file is on: copy it instead."
                }
                _ => "",
            };
            let hint = if matches!(e, ImportError::Io(_)) { hint } else { "" };
            other(format!("{}{hint}", why(&e, &to)))
        })
    }

    async fn looked(&self, req: &ImportModel, gone: &Gone) -> Result<Seen> {
        let me = self.me.upgrade();
        let me = me.ok_or_else(|| other("the engine is shutting down"))?;
        let (req, gone) = (req.clone(), gone.0.clone());
        tokio::task::spawn_blocking(move || me.look(&req, &gone))
            .await
            .map_err(|e| other(e.to_string()))?
    }

    /// Changes nothing, and opens no pickle file.
    fn look(&self, req: &ImportModel, gone: &AtomicBool) -> Result<Seen> {
        let roots: Vec<(ModelRoot, PathBuf)> = (self.models.roots().into_iter())
            .map(|r| (canonical(&r.path), r))
            .map(|(real, r)| (r, real))
            .collect();
        let refused = || other(REFUSED);
        let from = self.source(&req.path, &roots).ok_or_else(refused)?;
        let stamp = FileStamp::of(&from).ok_or_else(refused)?;
        let can_run_code = is_pickle(&from);
        let own = match self.models.look_at(&from, None) {
            Looked::Is(d) => *d,
            Looked::NoModel => return Err(refused()),
            Looked::Cut => {
                return Err(other(
                    "The file ends before its model does: it was not copied or downloaded to its end.",
                ));
            }
        };
        let kind = self.kind_of(&own, req.kind.as_deref())?;
        let kept = root_of(&roots, &from).and_then(super::installed::folder_kept);
        if req.how == ImportHow::Move && kept.is_some() {
            return Err(other(
                "The file is in a model folder that Graft only reads, so it is not moved out of it. Copy or link it, or use it where it is.",
            ));
        }
        let same = self.same_files(&from, &stamp, gone)?;
        let given = req.name.as_deref().map(str::trim);
        let name = new_name(given, &from)?;

        let mut folders = Vec::new();
        let mut below = PathBuf::new();
        if let Some(kind) = &kind {
            below = self
                .models
                .folder_of(kind)
                .map_err(|_| other(self.kinds()))?;
            folders = self.targets(&roots, &below, &from);
        }
        let chosen = match &req.folder {
            None => folders.first(),
            Some(dir) => {
                let found = folders.iter().find(|(f, _)| folder::same(f, dir));
                if found.is_none() && kind.is_some() {
                    let all = folders.iter().map(|(f, _)| f.display().to_string());
                    let all: Vec<String> = all.collect();
                    return Err(other(format!(
                        "A file of this kind cannot go to that folder. It can go to: {}",
                        all.join(", ")
                    )));
                }
                found
            }
        };
        let is_taken = chosen.is_some_and(|(dir, _)| import::is_taken(&dir.join(&name)));
        let (taken, name) = match chosen {
            Some((dir, _)) if is_taken && same.is_empty() => {
                let free = import::free_name(dir, &name);
                (Some(name), free)
            }
            _ => (None, name),
        };
        // What the list will say of it there.
        let there = match (&kind, self.models.look_at(&from, Some(&below.join(&name)))) {
            (Some(_), Looked::Is(d)) => *d,
            _ => own,
        };
        let note = (there.unsupported.as_ref().filter(|_| kind.is_some()))
            .map(|why| format!("Graft does not load a file like this: {why}"));
        let to = chosen.map(|(dir, layout)| {
            let below = match layout {
                RootLayout::Comfy => below.to_string_lossy().replace('\\', "/"),
                RootLayout::Flat => String::new(),
            };
            (dir.clone(), below)
        });
        let folder = |(path, _): &(PathBuf, RootLayout)| ImportFolder {
            free_bytes: free_bytes(path),
            path: path.clone(),
            kind: graft_types::ModelKind::new(kind.clone().unwrap_or_default()),
        };
        let report = ImportReport {
            found: ImportFound {
                kind: kind.as_deref().map(graft_types::ModelKind::new),
                arch: there.arch,
                dtype: there.dtype,
                size: stamp.size,
                can_run_code,
            },
            folders: folders.iter().map(folder).collect(),
            same,
            name,
            taken,
            note,
            model: None,
            preparation: None,
        };
        Ok(Seen {
            report,
            from,
            stamp,
            to,
        })
    }

    /// The file with its links followed, when it is one that may be brought in.
    fn source(&self, path: &Path, roots: &[(ModelRoot, PathBuf)]) -> Option<PathBuf> {
        if !path.is_absolute() || is_elsewhere(path) {
            return None;
        }
        let from = fs_util::canonicalize(path).ok()?;
        if is_elsewhere(&from) || !from.is_file() || format_of(&from).is_none() {
            return None;
        }
        // Graft's own files are not the user's; a model folder among them is.
        let private = from.starts_with(canonical(&self.config.data_dir));
        if private && root_of(roots, &from).is_none() {
            return None;
        }
        // When the library cannot be read nobody knows.
        let of_asset = self.assets.library.has_file(&from).unwrap_or(true);
        (!of_asset).then_some(from)
    }

    /// What the file is: as its header says, and where that says nothing as the caller does.
    fn kind_of(&self, own: &Detected, asked: Option<&str>) -> Result<Option<String>> {
        let says = Some(own.kind.to_string()).filter(|k| k != "unknown");
        let Some(asked) = asked.map(str::trim).filter(|a| !a.is_empty()) else {
            return Ok(says);
        };
        if self.models.folder_of(asked).is_err() {
            return Err(other(format!("{asked:?} is no kind. {}", self.kinds())));
        }
        let fits = own.identities().any(|d| d.kind.as_str() == asked);
        match says {
            Some(says) if own.unsupported.is_none() && !fits => Err(other(format!(
                "The file is a {says} by its header, not a {asked}. Leave the kind out."
            ))),
            _ => Ok(Some(asked.to_owned())),
        }
    }

    fn kinds(&self) -> String {
        // No kind is called like this.
        let all = self.models.folder_of("").err().unwrap_or_default();
        format!("The kinds are: {}", all.join(", "))
    }

    /// The folders a file of a kind can go to, the download folder first. Graft only reads the others.
    fn targets(
        &self,
        roots: &[(ModelRoot, PathBuf)],
        below: &Path,
        from: &Path,
    ) -> Vec<(PathBuf, RootLayout)> {
        let downloads = self.download_folder();
        let mut all: Vec<&ModelRoot> = (roots.iter().map(|(r, _)| r))
            .filter(|r| !r.read_only)
            .collect();
        all.sort_by_key(|r| !folder::same(&r.path, &downloads));
        // In a folder without kinds only its header tells what a file is.
        let header = matches!(
            format_of(from),
            Some(FileFormat::Safetensors | FileFormat::Gguf | FileFormat::Cube)
        );
        let all = all.into_iter().filter_map(|r| match r.layout {
            RootLayout::Comfy => Some((r.path.join(below), r.layout)),
            RootLayout::Flat => header.then(|| (r.path.clone(), r.layout)),
        });
        // A link in it can lead into a folder that is only read.
        let may = |dir: &Path| {
            let real = real(dir);
            root_of(roots, &real).is_none_or(|r| !r.read_only) && import::can_write(&real)
        };
        all.filter(|(dir, _)| may(dir)).collect()
    }

    /// The models that are this file already, or hold the same.
    fn same_files(
        &self,
        from: &Path,
        stamp: &FileStamp,
        gone: &AtomicBool,
    ) -> Result<Vec<ModelEntry>> {
        let all = self.models.list(&Default::default());
        let itself = |e: &&ModelEntry| !e.is_folder() && canonical(&e.path) == from;
        if let Some(e) = all.iter().find(itself) {
            return Ok(vec![e.clone()]);
        }
        if is_pickle(from) {
            return Ok(Vec::new());
        }
        let same = self.same_content(from, stamp, gone);
        Ok(same
            .map_err(|e| other(why(&e, from)))?
            .into_iter()
            .collect())
    }

    /// Reads the file only when there is a model of its size.
    fn same_content(
        &self,
        from: &Path,
        stamp: &FileStamp,
        gone: &AtomicBool,
    ) -> std::result::Result<Option<ModelEntry>, ImportError> {
        let all = self.models.list(&Default::default());
        if !all.iter().any(|e| !e.is_folder() && e.size == stamp.size) {
            return Ok(None);
        }
        let hash = hash_file(from, Some(gone))?;
        if FileStamp::of(from).as_ref() != Some(stamp) {
            return Err(ImportError::Changed);
        }
        Ok(self.here_already(stamp.size, &hash))
    }
}

enum Put {
    Done,
    Same(ModelEntry),
    OtherDrive,
}

fn is_pickle(path: &Path) -> bool {
    format_of(path) == Some(FileFormat::Pickle)
}

/// The name it gets: one that every system takes, with the ending the file has.
fn new_name(given: Option<&str>, from: &Path) -> Result<String> {
    let own = from.file_name().unwrap_or_default().to_string_lossy();
    let ending = own.rsplit_once('.').map_or("", |(_, e)| e);
    let name = match given.filter(|g| !g.is_empty()) {
        None => own.to_string(),
        Some(g) => {
            let has = g.rsplit_once('.').map(|(_, e)| e);
            match has {
                Some(e) if e.eq_ignore_ascii_case(ending) => g.to_owned(),
                Some(_) if format_of(Path::new(g)).is_some() => {
                    return Err(other(format!(
                        "The new name has to end in .{ending}, as the file does."
                    )));
                }
                _ => format!("{g}.{ending}"),
            }
        }
    };
    match import::is_safe_name(&name) {
        true => Ok(name),
        false => Err(other(format!(
            "{name:?} is no name for a file in a model folder: give one without slashes and without any of : * ? \" < > |, that does not begin or end with a dot."
        ))),
    }
}

#[cfg(test)]
#[path = "import_tests.rs"]
mod tests;
