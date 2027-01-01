//! An update on Windows replaces the folder of the program (`current`, beside `Update.exe`) as a whole, and what a
//! user keeps in there would go with it. So everything in it that Graft did not ship moves out first, to
//! [`KEPT`] beside it, and settings follow.
//!
//! Velopack's `Update.exe apply` (1.2.161, what every alpha carries) does this: it unpacks the new version, runs the old
//! program with `--veloapp-obsolete`, renames `current` to `packages\VelopackTemp\tmp_<random>`, puts the new version in
//! its place, runs the new program with `--veloapp-updated`, waits up to 15 seconds for it, and then deletes the old
//! folder. Hence three times to act:
//!
//! - [`before_update`], when the app has quit for an update: all of it moves, or there is no update.
//! - [`while_updating`], the new program's hook: the old folder is still there, so one rename takes it away from the
//!   updater and nothing in it can be deleted any more. This is what saves the files when an alpha updates.
//! - [`at_start`], every start: finishes what was cut off, and points the settings at the new places.
//!
//! Setup.exe over an installed Graft and the uninstaller delete the whole install folder, [`KEPT`] too:
//! [`before_removal`] and [`after_setup`] put the user's files in a folder beside it, and the next start of an
//! installed Graft takes them back.
//!
//! On Linux an AppImage is one file and its updater replaces only that. But the Python side and the examples are
//! copied to a folder per build (`copies`), and there [`leave_version`] does the same before an old one is removed.
//!
//! A file only ever moves by a rename on its disk, never over another file. In doubt it is the user's.

#[cfg(target_os = "linux")]
mod copies;
mod known;
mod moves;
mod settings;
#[cfg(test)]
mod tests;

use crate::config::{Layers, PORTABLE_MARKER};
#[cfg(target_os = "linux")]
pub(crate) use copies::ours;
#[cfg(target_os = "linux")]
pub use copies::{hold_copy, put_back};
pub use known::FILE_LIST;
use known::Known;
use moves::{Plan, Step, there};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The folder beside the program's for what the user had in it.
pub const KEPT: &str = "My files";

/// What portable mode keeps together; the marker last, until it has moved the old place counts.
const PORTABLE: [&str; 4] = ["data", "workflows", "config.toml", PORTABLE_MARKER];

/// The folder of the version before, beside the downloaded packages, while the user's files are taken out of it.
const PREVIOUS: &str = "previous version";

/// What moved, until the settings follow and the app has said it.
const RECORD: &str = "moved-files.json";

const NO_LIST: &str = "This copy of Graft has lost its list of files (graft.files) and cannot tell them from yours, so it does not update itself. Download the new version instead.";
const PORTABLE_STUCK: &str = "Graft's portable data is still in the folder an update replaces, so there are no updates. Close every other Graft and start it again.";

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Record {
    /// Planned, perhaps cut off in the middle.
    todo: Vec<Step>,
    done: Vec<Step>,
    /// The settings know the new places.
    pointed: bool,
    /// Why the last update did not happen.
    refused: Option<String>,
}

impl Record {
    fn read(dir: &Path) -> Self {
        std::fs::read(dir.join(RECORD))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn write(&self, dir: &Path) -> std::io::Result<()> {
        let path = dir.join(RECORD);
        if self.todo.is_empty() && self.done.is_empty() && self.refused.is_none() {
            return match there(&path) {
                true => graft_types::fs_util::remove_file(&path),
                false => Ok(()),
            };
        }
        graft_types::fs_util::write_atomic(&path, &serde_json::to_vec_pretty(self)?)
    }

    /// Does what is planned; what cannot be done stays planned.
    fn go_on(&mut self) {
        for step in std::mem::take(&mut self.todo) {
            match moves::take(&step) {
                Ok(()) if there(&step.to) => {
                    self.done.push(step);
                    self.pointed = false;
                }
                // The user took it away meanwhile.
                Ok(()) => {}
                Err(b) => {
                    tracing::warn!(target: "graft", "{} stays for now: {}", b.path.display(), b.error);
                    self.todo.push(step);
                }
            }
        }
    }
}

/// The folders of one copy of Graft.
struct Place {
    /// What an update replaces.
    program: PathBuf,
    /// Where [`KEPT`] and portable mode's files are.
    home: PathBuf,
    /// Where the record is.
    state: PathBuf,
}

/// The folder of an installed copy whose program is in `dir`: an update replaces `dir` as a whole, and
/// nothing else in there.
pub(crate) fn install_root(dir: &Path) -> Option<&Path> {
    let root = dir.parent()?;
    (dir.file_name()? == "current" && root.join("Update.exe").is_file()).then_some(root)
}

impl Place {
    /// This program's; none for a copy without an updater.
    fn here() -> Option<Self> {
        #[cfg(target_os = "linux")]
        if std::env::var_os("APPIMAGE").is_some() {
            let data = directories::ProjectDirs::from("", "", "graft")?;
            return Some(Self::of_versions(data.data_dir().parent()?));
        }
        let exe = std::env::current_exe().ok()?;
        install_root(exe.parent()?).map(Self::at)
    }

    fn at(root: &Path) -> Self {
        Self {
            program: root.join("current"),
            home: root.to_path_buf(),
            state: root.join("packages"),
        }
    }

    /// Linux: `share` is `~/.local/share`.
    fn of_versions(share: &Path) -> Self {
        Self {
            program: share.join("graft-app").join(env!("CARGO_PKG_VERSION")),
            home: share.join("graft"),
            state: share.join("graft-app"),
        }
    }

    /// One process at a time moves files; held until the file is dropped.
    fn lock(&self) -> Option<std::fs::File> {
        std::fs::create_dir_all(&self.state).ok()?;
        let file = std::fs::File::create(self.state.join("moved-files.lock")).ok()?;
        file.lock().ok()?;
        Some(file)
    }

    /// Portable mode is on in the program's folder and not in the one above it.
    fn portable_in_the_way(&self, program: &Path) -> bool {
        program.join(PORTABLE_MARKER).is_file()
            && !self.home.join(PORTABLE_MARKER).is_file()
            && self.home.join("Update.exe").is_file()
    }

    /// The steps that bring portable mode's files from `from` to the home folder; none when one is there already.
    fn portable_steps(&self, from: &Path, was: &Path) -> Result<Vec<Step>, String> {
        let mut steps = Vec::new();
        for name in PORTABLE.into_iter().filter(|n| there(&from.join(n))) {
            let to = self.home.join(name);
            if there(&to) {
                return Err(format!("{} is there already", to.display()));
            }
            steps.push(Step {
                was: was.join(name),
                from: from.join(name),
                to,
                stays: false,
            });
        }
        Ok(steps)
    }

    /// Portable mode's files leave the program's folder, all or none.
    fn portable_up(&self, record: &mut Record) {
        if !self.portable_in_the_way(&self.program) {
            return;
        }
        let moved = self
            .portable_steps(&self.program, &self.program)
            .and_then(|steps| match moves::all(&steps) {
                Ok(()) => Ok(steps),
                Err((b, _)) => Err(format!("{}: {}", b.path.display(), b.error)),
            });
        match moved {
            Ok(steps) => {
                record.done.extend(steps);
                record.pointed = false;
            }
            Err(e) => eprintln!(
                "graft: could not move the portable data out of {}: {e}",
                self.program.display()
            ),
        }
    }

    /// Where the user's files in `program` go. `stays`: the program goes on running if the update fails.
    fn plan(
        &self,
        program: &Path,
        was: &Path,
        found: known::Found,
        stays: bool,
    ) -> std::io::Result<Plan> {
        let mut plan = Plan::default();
        let kept = self.home.join(KEPT);
        for rel in found.own {
            plan.add(was.join(&rel), program.join(&rel), kept.join(&rel))?;
        }
        for rel in found.edited {
            plan.add_edited(was.join(&rel), program.join(&rel), kept.join(&rel), stays)?;
        }
        Ok(plan)
    }

    /// The user's files leave the program's folder, all of them or none. The error is for the user.
    fn make_room(&self) -> Result<(), String> {
        let _lock = self.lock();
        let mut record = Record::read(&self.state);
        record.go_on();
        // What could not be done is planned again.
        record.todo.clear();
        record.refused = None;
        let refuse = |mut record: Record, why: String| {
            record.refused = Some(why.clone());
            let _ = record.write(&self.state);
            Err(why)
        };
        if self.portable_in_the_way(&self.program) {
            return refuse(record, PORTABLE_STUCK.into());
        }
        let Some(known) = Known::of(&self.program) else {
            return refuse(record, NO_LIST.into());
        };
        let plan = known
            .scan(&self.program)
            .and_then(|found| self.plan(&self.program, &self.program, found, true));
        let plan = match plan {
            Ok(plan) => plan,
            Err(e) => {
                let why = format!(
                    "Graft was not updated: it could not read its folder ({e}), and an update would delete what is yours in it."
                );
                return refuse(record, why);
            }
        };
        record.todo = plan.steps.clone();
        if let Err(e) = record.write(&self.state) {
            return Err(format!(
                "Graft was not updated: it cannot write to {} ({e}).",
                self.state.display()
            ));
        }
        let steps = std::mem::take(&mut record.todo);
        if let Err((blocked, stuck)) = moves::all(&steps) {
            record.pointed &= stuck.is_empty();
            record.done.extend(stuck);
            let why = format!(
                "Graft was not updated: {} is in the way ({}). An update would delete it. Close the program that uses it, then restart to update again.",
                blocked.path.display(),
                blocked.error
            );
            return refuse(record, why);
        }
        plan.tidy();
        self.inputs_along(&self.program, &known, &steps);
        record.pointed &= steps.is_empty();
        record.done.extend(steps);
        // Something new since the scan, or a step that did not do what it should.
        match known.scan(&self.program) {
            Ok(left) if left.own.is_empty() => {
                let _ = record.write(&self.state);
                Ok(())
            }
            left => {
                let file = left.ok().and_then(|f| f.own.into_iter().next());
                let file = self.program.join(file.unwrap_or_default());
                let why = format!(
                    "Graft was not updated: {} is in the way. Restart to update again.",
                    file.display()
                );
                refuse(record, why)
            }
        }
    }

    /// Takes the user's files out of `program`, the folder of a version that is replaced, one by one: what cannot
    /// move now is tried again at the next start. Settings know the folder as `was`.
    fn settle(&self, program: &Path, was: &Path, stays: bool) -> Option<(Known, Plan)> {
        let mut record = Record::read(&self.state);
        record.go_on();
        record.todo.retain(|s| !s.from.starts_with(program));
        let known = Known::of(program).unwrap_or_else(Known::of_alphas);
        let mut found = match known.scan(program) {
            Ok(found) => found,
            Err(e) => {
                tracing::warn!(target: "graft", "{}: {e}", program.display());
                return None;
            }
        };
        let mut portable = Vec::new();
        if self.portable_in_the_way(program)
            && let Ok(steps) = self.portable_steps(program, was)
        {
            found
                .own
                .retain(|rel| !PORTABLE.iter().any(|n| rel == Path::new(n)));
            portable = steps;
        }
        let plan = match self.plan(program, was, found, stays) {
            Ok(plan) => plan,
            Err(e) => {
                tracing::warn!(target: "graft", "{}: {e}", program.display());
                return None;
            }
        };
        record.todo.extend(portable);
        record.todo.extend(plan.steps.iter().cloned());
        let _ = record.write(&self.state);
        record.go_on();
        let _ = record.write(&self.state);
        plan.tidy();
        self.inputs_along(program, &known, &record.done);
        Some((known, plan))
    }

    /// Settles a folder nobody needs any more and removes what is left of it, Graft's own files. True: it is gone.
    fn settle_and_remove(&self, program: &Path, was: &Path) -> bool {
        let Some((known, plan)) = self.settle(program, was, false) else {
            return false;
        };
        for twin in plan.twins {
            let _ = graft_types::fs_util::remove_file(&twin);
        }
        known.clean(program)
    }

    /// The folders of earlier versions whose update was cut off.
    fn previous(&self) -> Vec<PathBuf> {
        let mut dirs = folders(&self.state);
        dirs.retain(|d| {
            d.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(PREVIOUS))
        });
        dirs
    }

    fn settle_previous(&self) {
        for dir in self.previous() {
            self.settle_and_remove(&dir, &self.program);
        }
    }

    /// A workflow saved beside an example names the example's pictures by their place in the same folder: it gets
    /// them along, as second names of the same files. Where that is not possible the workflow asks for them.
    fn inputs_along(&self, program: &Path, known: &Known, steps: &[Step]) {
        const MAX: u64 = 16 << 20;
        let kept = self.home.join(KEPT);
        for step in steps {
            let (Ok(rel), Some(to)) = (step.to.strip_prefix(&kept), step.to.parent()) else {
                continue;
            };
            let small = step
                .to
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() <= MAX);
            if !small || !graft_types::docfile::is_workflow_file(&step.to) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&step.to) else {
                continue;
            };
            let dir = rel.parent().unwrap_or(Path::new(""));
            let dir = dir.to_string_lossy().replace('\\', "/");
            for input in known.under(&dir) {
                let (from, to) = (program.join(&dir).join(input), to.join(input));
                if text.contains(&format!("\"{input}\"")) && !there(&to) {
                    if let Some(dir) = to.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    let _ = std::fs::hard_link(from, to);
                }
            }
        }
    }

    /// The hook of the new version: see the module.
    fn while_updating(&self, updater: &[PathBuf]) {
        let _lock = self.lock();
        let old: Vec<PathBuf> = updater
            .iter()
            .flat_map(|temp| folders(temp))
            .filter(|dir| is_program(dir))
            .map(|dir| {
                // One rename, and the updater has nothing left to delete.
                let aside = moves::names(&self.state.join(PREVIOUS)).find(|p| !there(p));
                match aside {
                    Some(to) if graft_types::fs_util::rename(&dir, &to).is_ok() => to,
                    _ => dir,
                }
            })
            .collect();
        for dir in &old {
            self.settle_and_remove(dir, &self.program);
        }
    }

    fn at_start(&self, layers: impl FnOnce() -> Layers) {
        let outside = outside(&self.home).filter(|o| o.join(RECORD).is_file());
        let record = Record::read(&self.state);
        if !self.portable_in_the_way(&self.program)
            && outside.is_none()
            && record.todo.is_empty()
            && (record.done.is_empty() || record.pointed)
            && self.previous().is_empty()
        {
            return;
        }
        let _lock = self.lock();
        self.settle_previous();
        let mut record = Record::read(&self.state);
        self.portable_up(&mut record);
        if let Some(outside) = outside {
            self.take_back(&outside, &mut record);
        }
        record.go_on();
        if !record.pointed && !record.done.is_empty() {
            // Before the settings change, so that a start that is cut off here does it again.
            let _ = record.write(&self.state);
            match settings::repoint(&record.done, &layers()) {
                Ok(()) => record.pointed = true,
                Err(e) => tracing::warn!(target: "graft", "settings still name old folders: {e}"),
            }
        }
        let _ = record.write(&self.state);
    }

    /// What the app says once, when there is something to say.
    fn take_notice(&self) -> Option<String> {
        if !self.state.join(RECORD).is_file() {
            return None;
        }
        let _lock = self.lock();
        let mut record = Record::read(&self.state);
        let kept = self.home.join(KEPT);
        let mut said: Vec<String> = record.refused.take().into_iter().collect();
        if record.pointed {
            let mut names: Vec<String> = Vec::new();
            let mut portable = false;
            for step in &record.done {
                match step.to.strip_prefix(&kept) {
                    Ok(rel) => names.push(rel.display().to_string()),
                    Err(_) => portable |= step.to.starts_with(&self.home),
                }
            }
            if portable {
                said.push(format!(
                    "Graft's portable data is now in {}, where updates leave it alone.",
                    self.home.display()
                ));
            }
            if !names.is_empty() {
                let more = names.len().saturating_sub(3);
                names.truncate(3);
                let more = match more {
                    0 => String::new(),
                    n => format!(" and {n} more"),
                };
                said.push(format!(
                    "An update replaces Graft's program folder, so your files in it moved to {}: {}{more}.",
                    kept.display(),
                    names.join(", ")
                ));
            }
            for step in &record.done {
                tracing::info!(target: "graft", "moved {} to {}", step.was.display(), step.to.display());
            }
            record.done.clear();
        }
        let _ = record.write(&self.state);
        (!said.is_empty()).then(|| said.join(" "))
    }

    /// Everything of the user's in the install folder `old` (this one, or what Setup.exe renamed it to) goes to the
    /// folder beside this one, which neither of them deletes.
    fn take_out(&self, old: &Path) {
        let Some(outside) = outside(&self.home) else {
            return;
        };
        let place = Self::at(old);
        let _lock = place.lock();
        // First in its order inside the old folder…
        place.settle_previous();
        let mut record = Record::read(&place.state);
        place.portable_up(&mut record);
        let _ = record.write(&place.state);
        place.settle(&place.program, &self.program, true);
        // …then all of it out. The record goes first: by it the next start knows the folder.
        let mut record = Record::read(&place.state);
        for step in &mut record.done {
            for path in [&mut step.was, &mut step.to] {
                if let Ok(rel) = path.strip_prefix(old) {
                    *path = self.home.join(rel);
                }
            }
        }
        record.todo.clear();
        let mut before = Record::read(&outside);
        before.done.extend(record.done);
        let written = serde_json::to_vec_pretty(&before)
            .map_err(std::io::Error::other)
            .and_then(|b| graft_types::fs_util::write_atomic(&outside.join(RECORD), &b));
        if let Err(e) = written {
            tracing::warn!(target: "graft", "{}: {e}", outside.display());
        }
        let mut plan = Plan::default();
        let mut any = !before.done.is_empty();
        for entry in std::fs::read_dir(old).into_iter().flatten().flatten() {
            let name = entry.file_name();
            if !is_velopacks(&name.to_string_lossy()) {
                any = true;
                let _ = plan.add(entry.path(), entry.path(), outside.join(&name));
            }
        }
        for step in &plan.steps {
            if let Err(b) = moves::take(step) {
                tracing::warn!(target: "graft", "{}: {}", b.path.display(), b.error);
            }
        }
        if !any {
            let _ = std::fs::remove_file(outside.join(RECORD));
            let _ = std::fs::remove_dir(&outside);
        }
    }

    /// The way back after Setup.exe.
    fn take_back(&self, outside: &Path, record: &mut Record) {
        let before = Record::read(outside);
        if !before.done.is_empty() {
            record.done.extend(before.done);
            record.pointed = false;
            if record.write(&self.state).is_err() {
                return;
            }
        }
        let mut steps = Vec::new();
        let mut stays_out: &[&str] = &[];
        if there(&outside.join(PORTABLE_MARKER)) {
            match self.portable_steps(outside, &self.home) {
                Ok(portable) => steps = portable,
                // Two sets of data never become one.
                Err(_) => stays_out = &PORTABLE,
            }
        }
        let mut plan = Plan::default();
        for entry in std::fs::read_dir(outside).into_iter().flatten().flatten() {
            let name = entry.file_name();
            let text = name.to_string_lossy();
            let portable = steps.iter().any(|s| s.from == entry.path());
            if text != RECORD && !portable && !stays_out.contains(&text.as_ref()) {
                let _ = plan.add(self.home.join(&name), entry.path(), self.home.join(&name));
            }
        }
        steps.extend(plan.steps);
        let mut all = true;
        for step in steps {
            match moves::take(&step) {
                // A name was taken: settings follow.
                Ok(()) if step.was != step.to => {
                    record.done.push(step);
                    record.pointed = false;
                }
                Ok(()) => {}
                Err(_) => all = false,
            }
        }
        if all {
            let _ = std::fs::remove_file(outside.join(RECORD));
        }
        remove_empty(outside);
    }
}

/// The folder beside the install folder for the time when that one is deleted.
fn outside(root: &Path) -> Option<PathBuf> {
    let name = root.file_name()?.to_string_lossy();
    Some(root.with_file_name(format!("{name} - {KEPT}")))
}

/// What Velopack puts beside the program's folder.
fn is_velopacks(name: &str) -> bool {
    [
        "current",
        "packages",
        "Update.exe",
        "Graft.exe",
        ".portable",
        ".msi-installed",
        ".dead",
    ]
    .iter()
    .any(|own| own.eq_ignore_ascii_case(name))
}

/// A folder with a Graft in it.
fn is_program(dir: &Path) -> bool {
    dir.join("graft.exe").is_file() || dir.join("python/graft-worker").is_dir()
}

/// The folders in `dir`, links left out.
fn folders(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect()
}

/// Removes `dir` and the folders in it as far as they are empty.
fn remove_empty(dir: &Path) {
    for sub in folders(dir) {
        remove_empty(&sub);
    }
    let _ = std::fs::remove_dir(dir);
}

/// The app has quit and an update is about to be applied: what is the user's leaves the folder it replaces. An
/// error, for the user, means that the update must not happen.
pub fn before_update() -> Result<(), String> {
    match Place::here() {
        Some(place) if cfg!(windows) => place.make_room(),
        _ => Ok(()),
    }
}

/// Why this copy gets no updates although it has an updater.
pub fn updates_off() -> Option<&'static str> {
    let place = Place::here().filter(|_| cfg!(windows))?;
    if place.portable_in_the_way(&place.program) {
        return Some(PORTABLE_STUCK);
    }
    Known::of(&place.program).is_none().then_some(NO_LIST)
}

/// The hook of the new version while the updater still has the old one.
pub fn while_updating() {
    let Some(place) = Place::here() else { return };
    // An install folder that cannot be written to has its packages in the user's profile.
    let profile =
        std::env::var_os("LOCALAPPDATA").map(|p| Path::new(&p).join("graft-app/packages"));
    let temps: Vec<PathBuf> = [Some(place.state.clone()), profile]
        .into_iter()
        .flatten()
        .map(|p| p.join("VelopackTemp"))
        .collect();
    let used = temps
        .iter()
        .position(|t| folders(t).iter().any(|d| is_program(d)));
    place.while_updating(used.map_or(&[], |i| &temps[i..=i]));
}

/// The hook of a fresh install: Setup.exe over an installed Graft has renamed that one to `<folder>.<16 letters>` and
/// deletes it next.
pub fn after_setup() {
    let Some(place) = Place::here() else { return };
    for old in replaced_by_setup(&place.home) {
        place.take_out(&old);
    }
}

fn replaced_by_setup(home: &Path) -> Vec<PathBuf> {
    folders(home.parent().unwrap_or(home))
        .into_iter()
        .filter(|dir| {
            dir.extension().is_some_and(|ext| {
                ext.len() == 16
                    && ext
                        .to_string_lossy()
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric())
                    && home.with_extension(ext) == *dir
            }) && dir.join("Update.exe").is_file()
        })
        .collect()
}

/// The hook of the uninstaller, which deletes the install folder next.
pub fn before_removal() {
    if let Some(place) = Place::here() {
        place.take_out(&place.home);
    }
}

/// Called first in `main`.
pub fn at_start() {
    if let Some(place) = Place::here() {
        place.at_start(|| Layers::discover(&std::env::current_dir().unwrap_or_default()));
    }
}

/// What the app says once after files were moved, or after an update that did not happen.
pub fn take_notice() -> Option<String> {
    Place::here()?.take_notice()
}

/// Linux: removes the copy of the Python side and the examples of one version, in `share`/graft-app. What the user
/// saved in it moves to the data folder first. False: something of it has to stay for now.
pub fn leave_version(old: &Path, share: &Path) -> bool {
    let place = Place::of_versions(share);
    let _lock = place.lock();
    place.settle_and_remove(old, old)
}
