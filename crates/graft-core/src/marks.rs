//! Keep and Reject marks on outputs: what a person, or an agent asked to, thinks of a result. A small JSON file in the
//! UI data folder. A mark changes no file and deletes nothing; it holds for the file as it was when it was marked, so
//! another picture that later gets the same name is not rejected with it.

use crate::{CoreError, EngineEvent, LocalEngine, OutputQuery, OutputsPage, Result, save_folders};
use crate::{ListedOutput, OutputMark, util::lock, util::other};
use graft_engine::records::{self, Records};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

const FILE: &str = "output-marks.json";
/// Marks kept; past it those of files that are gone are forgotten.
const KEEP: usize = 20_000;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Entry {
    mark: OutputMark,
    /// When the file was last written, in milliseconds.
    modified: u64,
}

/// The marks, read once and written after each change.
#[derive(Debug, Default)]
pub struct OutputMarks {
    /// None: kept in memory only.
    file: Option<PathBuf>,
    marks: Mutex<HashMap<PathBuf, Entry>>,
    writing: Mutex<()>,
    /// The title of the workflow of each output that was searched, and when the file was written.
    titles: Mutex<HashMap<PathBuf, (SystemTime, String)>>,
}

fn millis(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

impl OutputMarks {
    pub fn open(ui_dir: &Path) -> Self {
        let file = ui_dir.join(FILE);
        let marks = std::fs::read(&file)
            .ok()
            .and_then(|bytes| match serde_json::from_slice(&bytes) {
                Ok(marks) => Some(marks),
                Err(e) => {
                    tracing::warn!("the marks of outputs cannot be read: {e}");
                    None
                }
            })
            .unwrap_or_default();
        Self {
            file: Some(file),
            marks: Mutex::new(marks),
            writing: Mutex::default(),
            titles: Mutex::default(),
        }
    }

    /// Whether all these words are in the name of the file or the title of its workflow, which is read once.
    fn speaks_of(&self, words: &[String], path: &Path, at: SystemTime, records: &Records) -> bool {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let name = name.to_lowercase();
        if words.iter().all(|w| name.contains(w)) {
            return true;
        }
        let known = lock(&self.titles).get(path).cloned();
        let title = match known.filter(|(then, _)| *then == at) {
            Some((_, title)) => title,
            None => {
                let title = title_of(records, path).to_lowercase();
                lock(&self.titles).insert(path.to_path_buf(), (at, title.clone()));
                title
            }
        };
        words.iter().all(|w| name.contains(w) || title.contains(w))
    }

    /// The mark of the file at `path`, last written at `modified`.
    pub fn get(&self, path: &Path, modified: Option<SystemTime>) -> Option<OutputMark> {
        let entry = lock(&self.marks).get(path).copied()?;
        (modified.map(millis) == Some(entry.modified)).then_some(entry.mark)
    }

    /// The mark given to `path`, whatever became of the file since.
    pub fn given(&self, path: &Path) -> Option<OutputMark> {
        lock(&self.marks).get(path).map(|e| e.mark)
    }

    /// Marks these files (`None` takes their mark away), in memory: [`Self::save`] writes it. A file that is not there is
    /// left out.
    pub fn set(&self, paths: &[PathBuf], mark: Option<OutputMark>) {
        let mut marks = lock(&self.marks);
        for path in paths {
            let written = std::fs::metadata(path).and_then(|m| m.modified());
            match (mark, written) {
                (Some(mark), Ok(at)) => {
                    let modified = millis(at);
                    marks.insert(path.clone(), Entry { mark, modified });
                }
                (Some(_), Err(_)) => {}
                (None, _) => {
                    marks.remove(path);
                }
            }
        }
        if marks.len() > KEEP {
            marks.retain(|path, _| path.exists());
        }
    }

    /// Writes the marks as they are now. Off the UI thread.
    pub fn save(&self) -> std::io::Result<()> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        // The last one to write has the newest marks.
        let _one = lock(&self.writing);
        let sorted: BTreeMap<PathBuf, Entry> = lock(&self.marks)
            .iter()
            .map(|(p, e)| (p.clone(), *e))
            .collect();
        graft_types::fs_util::write_atomic(file, &serde_json::to_vec(&sorted)?)
    }
}

/// The title of the workflow that made this output; empty when nobody knows.
fn title_of(records: &Records, path: &Path) -> String {
    #[derive(Default, Deserialize)]
    struct Run {
        graph: Graph,
    }
    #[derive(Default, Deserialize)]
    struct Graph {
        #[serde(default)]
        meta: Meta,
    }
    #[derive(Default, Deserialize)]
    struct Meta {
        #[serde(default)]
        title: String,
    }
    let text = records::details(Some(records), path).ok().flatten();
    let run = text.and_then(|d| serde_json::from_str::<Run>(&d.text).ok());
    run.unwrap_or_default().graph.meta.title
}

/// What may be an output in `dir`: its files, and the `material.json` of the folder Save material writes.
pub(crate) fn candidates(dir: &Path) -> impl Iterator<Item = PathBuf> {
    let all = std::fs::read_dir(dir).into_iter().flatten().flatten();
    all.map(|e| match e.file_type().is_ok_and(|t| t.is_dir()) {
        true => e.path().join("material.json"),
        false => e.path(),
    })
}

/// The files Graft saved in `dirs`, newest first.
fn saved(records: &Records, dirs: &[PathBuf]) -> Vec<(SystemTime, u64, PathBuf)> {
    let mut found: Vec<_> = dirs
        .iter()
        .flat_map(|dir| candidates(dir))
        .filter_map(|path| {
            let about = std::fs::metadata(&path).ok().filter(|m| m.is_file())?;
            let ours = records::is_output(Some(records), &path, &about);
            ours.then_some((about.modified().ok()?, about.len(), path))
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
    found.dedup_by(|a, b| a.2 == b.2);
    found
}

impl LocalEngine {
    /// The marks, for the Outputs panel.
    pub fn marks(&self) -> &std::sync::Arc<OutputMarks> {
        &self.marks
    }

    /// Marks outputs and tells everyone who shows them. It writes a small file: call it off the UI thread.
    pub fn set_marks(&self, paths: Vec<PathBuf>, mark: Option<OutputMark>) -> Result<()> {
        self.marks.set(&paths, mark);
        self.marks_changed(paths, mark)
    }

    /// Writes marks that were set in [`Self::marks`] and tells the others. Off the UI thread too.
    pub fn marks_changed(&self, paths: Vec<PathBuf>, mark: Option<OutputMark>) -> Result<()> {
        let saved = self.marks.save();
        self.hub.publish(EngineEvent::OutputsMarked { paths, mark });
        saved.map_err(|e| crate::util::io_err("the marks of outputs", e))
    }

    pub(crate) fn output_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = vec![self.outputs_folder()];
        for dir in save_folders::remembered(&self.config.ui_folder()) {
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
        dirs
    }

    pub(crate) async fn page_of_outputs(&self, q: OutputQuery) -> Result<OutputsPage> {
        let (dirs, marks) = (self.output_dirs(), self.marks.clone());
        let records = self.records().clone();
        let words = q.query.unwrap_or_default().to_lowercase();
        let words: Vec<String> = words.split_whitespace().map(str::to_owned).collect();
        let (from, most) = (
            q.offset as usize,
            q.limit.clamp(1, OutputQuery::MOST) as usize,
        );
        let list = move || {
            let mut page = OutputsPage::default();
            for (at, bytes, path) in saved(&records, &dirs) {
                if !marks.speaks_of(&words, &path, at, &records) {
                    continue;
                }
                let mark = marks.get(&path, Some(at));
                match mark {
                    Some(OutputMark::Keep) => page.kept += 1,
                    Some(OutputMark::Reject) => page.rejected += 1,
                    None => page.unmarked += 1,
                }
                if q.mark.is_none_or(|wanted| wanted.takes(mark)) {
                    page.total += 1;
                    if page.total > from && page.outputs.len() < most {
                        let modified = graft_types::fs_util::rfc3339(at);
                        page.outputs.push(ListedOutput {
                            path,
                            bytes,
                            modified,
                            mark,
                        });
                    }
                }
            }
            page
        };
        tokio::task::spawn_blocking(list)
            .await
            .map_err(|e| other(e.to_string()))
    }

    pub(crate) async fn mark_saved(
        &self,
        paths: Vec<PathBuf>,
        mark: Option<OutputMark>,
    ) -> Result<()> {
        let (me, dirs) = (self.me.clone(), self.output_dirs());
        let records = self.records().clone();
        let work = move || {
            let known: std::collections::HashSet<PathBuf> = saved(&records, &dirs)
                .into_iter()
                .map(|(_, _, p)| p)
                .collect();
            if let Some(path) = paths.iter().find(|p| !known.contains(*p)) {
                return Err(CoreError::Other {
                    message: format!(
                        "{} is not a saved output: list_outputs gives their paths. Nothing was marked.",
                        path.display()
                    ),
                });
            }
            match me.upgrade() {
                Some(engine) => engine.set_marks(paths, mark),
                None => Ok(()),
            }
        };
        tokio::task::spawn_blocking(work)
            .await
            .map_err(|e| other(e.to_string()))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, EngineApi, MarkFilter};
    use std::{fs, time::Duration};

    const SIDECAR: &str = ".graft-manifest.json";

    struct Home(PathBuf);

    impl Home {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("graft-marks-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        /// A saved output, `age` seconds old.
        fn output(&self, name: &str, age: u64) -> PathBuf {
            let dir = self.0.join("outputs");
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(name);
            fs::write(&path, name).unwrap();
            fs::write(dir.join(format!("{name}{SIDECAR}")), "{}").unwrap();
            let at = SystemTime::now() - Duration::from_secs(age);
            fs::File::options()
                .write(true)
                .open(&path)
                .and_then(|f| f.set_modified(at))
                .unwrap();
            path
        }
    }

    impl Drop for Home {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn written(path: &Path) -> Option<SystemTime> {
        fs::metadata(path).unwrap().modified().ok()
    }

    /// A rejected picture is deleted and a run saves another under its name: that one is not rejected.
    #[test]
    fn a_mark_holds_for_the_file_it_was_given_to() {
        let home = Home::new("file");
        let path = home.output("a.png", 60);
        let marks = OutputMarks::open(&home.0);
        marks.set(std::slice::from_ref(&path), Some(OutputMark::Reject));
        marks.save().unwrap();
        let again = OutputMarks::open(&home.0);
        assert_eq!(
            again.get(&path, written(&path)),
            Some(OutputMark::Reject),
            "it is there after a restart"
        );
        fs::remove_file(&path).unwrap();
        home.output("a.png", 5);
        assert_eq!(again.get(&path, written(&path)), None);
        // A damaged file is no reason not to start.
        fs::write(home.0.join(FILE), "{").unwrap();
        assert_eq!(OutputMarks::open(&home.0).get(&path, None), None);
    }

    #[test]
    fn an_agent_lists_the_outputs_and_marks_them() {
        let home = Home::new("agent");
        let (old, new) = (home.output("old.png", 90), home.output("new.png", 10));
        fs::write(home.0.join("outputs/mine.txt"), "not saved by Graft").unwrap();
        let config = Config {
            data_dir: home.0.join("data"),
            outputs_dir: home.0.join("outputs"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, true).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let paths = |page: &OutputsPage| -> Vec<PathBuf> {
                page.outputs.iter().map(|o| o.path.clone()).collect()
            };
            let all = engine.list_outputs(OutputQuery::default()).await.unwrap();
            assert_eq!(paths(&all), [new.clone(), old.clone()], "newest first");
            let mark = Some(OutputMark::Keep);
            engine.mark_outputs(vec![old.clone()], mark).await.unwrap();
            let of = |mark, limit| {
                engine.list_outputs(OutputQuery {
                    mark,
                    limit,
                    ..OutputQuery::default()
                })
            };
            let kept = of(Some(MarkFilter::Keep), 50).await.unwrap();
            assert_eq!(
                (paths(&kept), kept.kept, kept.unmarked),
                (vec![old.clone()], 1, 1)
            );
            let rest = of(Some(MarkFilter::Unmarked), 50).await.unwrap();
            assert_eq!(paths(&rest), [new.clone()]);
            let one = of(None, 1).await.unwrap();
            assert_eq!((one.outputs.len(), one.total), (1, 2));
            // One wrong path, and nothing is marked.
            let wrong = vec![new.clone(), home.0.join("outputs/mine.txt")];
            let refused = engine.mark_outputs(wrong, mark).await.unwrap_err();
            assert!(refused.to_string().contains("mine.txt"), "{refused}");
            assert_eq!(engine.marks().get(&new, written(&new)), None);
            engine.mark_outputs(vec![old.clone()], None).await.unwrap();
            assert_eq!(engine.marks().get(&old, written(&old)), None);
            assert!(old.exists() && new.exists(), "a mark deletes nothing");
        });
        rt.block_on(engine.shutdown());
    }
}
