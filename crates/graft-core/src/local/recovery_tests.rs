//! What the recovery folder gives back after each way a session can end, and when its files go.

use super::*;
use crate::{Config, DocSource};
use graft_graph::{EditOp, Origin, Scope, Transaction};
use std::sync::Arc;

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("graft-recovery-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }

    /// A session of its own. Dropping it without `shutdown` is a crash: nothing is written any more.
    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.0.join("data"),
            outputs_dir: self.0.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }

    fn workflow(&self, name: &str) -> PathBuf {
        let path = self.0.join(format!("{name}.graft"));
        fs::write(&path, GraphDoc::new(name).to_json_pretty()).unwrap();
        path
    }

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(self.0.join("data/recovery"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn copy_of(&self, doc: &DocId) -> PathBuf {
        self.0.join(format!("data/recovery/{}{SUFFIX}", doc.0))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open(engine: &LocalEngine, path: &Path) -> DocId {
    let path = path.to_path_buf();
    engine.open(DocSource::Path { path }).unwrap()
}

fn new(engine: &LocalEngine, title: &str) -> DocId {
    let title = title.into();
    engine.open(DocSource::New { title }).unwrap()
}

fn add(engine: &LocalEngine, doc: &DocId, node: &str) {
    let op = EditOp::AddNode {
        scope: Scope::Root,
        id: Some(node.into()),
        ty: "graft.std@1.0/String".parse().unwrap(),
        inputs: Default::default(),
        pos: None,
        title: None,
        props: Default::default(),
    };
    let tx = Transaction {
        ops: vec![op],
        label: None,
        coalesce: None,
    };
    engine.edit(doc, tx, None, Origin::Ui).unwrap();
}

fn nodes(engine: &LocalEngine, doc: &DocId) -> usize {
    engine.graph_of(doc).unwrap().1.nodes.len()
}

/// Sets when a file was written, this long before now.
fn age(path: &Path, by: Duration) {
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(SystemTime::now() - by).unwrap();
}

/// The same file as an alpha wrote it: without the version.
fn as_alpha(path: &Path) {
    let mut file: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    file.as_object_mut().unwrap().remove("graft").unwrap();
    fs::write(path, file.to_string()).unwrap();
}

#[test]
fn a_document_given_up_while_its_copy_is_written_gets_none() {
    let home = Home::new("meanwhile");
    let engine = home.engine();
    let doc = new(&engine, "Untitled");
    add(&engine, &doc, "n_a");
    let taken = |engine: &LocalEngine| {
        let mut table = lock(&engine.docs);
        engine
            .copy_of(&doc, table.docs.get_mut(&doc).unwrap())
            .unwrap()
    };
    let copy = taken(&engine);
    engine.forget_recovery(&doc);
    assert!(!engine.keep(&copy));
    assert_eq!(home.files(), Vec::<String>::new());
    // An edit meanwhile keeps the copy, and the next pass writes the newer state.
    add(&engine, &doc, "n_b");
    let copy = taken(&engine);
    add(&engine, &doc, "n_c");
    assert!(engine.keep(&copy));
    assert_eq!(engine.write_recovery(), 1);
}

const MINUTE: Duration = Duration::from_secs(60);
const DAY: Duration = Duration::from_secs(24 * 3600);

#[test]
fn a_crash_gives_back_a_new_workflow_and_a_changed_one_as_they_were() {
    let home = Home::new("crash");
    let poster = home.workflow("poster");
    let (one, two) = {
        let engine = home.engine();
        let (one, two) = (open(&engine, &poster), new(&engine, "Untitled"));
        let calm = open(&engine, &home.workflow("calm"));
        add(&engine, &one, "n_a");
        add(&engine, &two, "n_b");
        assert_eq!(engine.write_recovery(), 2);
        assert_eq!(engine.write_recovery(), 0, "nothing changed since");
        assert!(!home.copy_of(&calm).exists(), "it has no unsaved changes");
        (one, two)
    };
    // Twice: a second crash before anything was written again loses nothing either.
    for _ in 0..2 {
        let engine = home.engine();
        engine.tidy_recovery(None);
        let found = engine.list_recovery();
        assert_eq!(found.len(), 2);
        for info in &found {
            engine.restore_recovery(&info.id).unwrap();
        }
        let docs = engine.list_docs();
        let of = |id: &DocId| docs.iter().find(|d| d.doc == *id).expect("the same id");
        assert_eq!(of(&one).path.as_deref(), Some(poster.as_path()));
        assert_eq!((of(&one).title.as_str(), of(&one).dirty), ("poster", true));
        assert_eq!((of(&two).path.as_deref(), of(&two).dirty), (None, true));
        assert_eq!((nodes(&engine, &one), nodes(&engine, &two)), (1, 1));
        assert!(engine.list_recovery().is_empty(), "they are open");
        assert_eq!(
            home.files().len(),
            2,
            "the files stay until saved or closed"
        );
    }
    assert!(!fs::read_to_string(&poster).unwrap().contains("String"));
}

#[test]
fn saved_closed_and_given_up_work_does_not_come_back() {
    let home = Home::new("gone");
    let engine = home.engine();
    let docs: Vec<DocId> = ["saved", "closed", "window", "given-up"]
        .iter()
        .map(|name| open(&engine, &home.workflow(name)))
        .collect();
    for doc in &docs {
        add(&engine, doc, "n_a");
    }
    assert_eq!(engine.write_recovery(), 4);
    engine.save(&docs[0], None).unwrap();
    engine.close_document(&docs[1]).unwrap();
    // The window saves by itself and says so; Quit with Discard gives up what is unsaved.
    engine.with_session(&docs[2], |s| s.mark_saved(home.0.join("window.graft")));
    engine.forget_recovery(&docs[2]);
    engine.forget_recovery(&docs[3]);
    assert!(home.files().is_empty());
    engine.write_recovery();
    engine.release_document(&docs[3]).unwrap();
    assert!(home.files().is_empty(), "nor does a later pass write it");
    // An edit after that is new work.
    add(&engine, &docs[2], "n_b");
    assert_eq!(engine.write_recovery(), 1);
}

#[test]
fn a_window_that_goes_without_an_answer_keeps_the_latest_state() {
    let home = Home::new("released");
    let doc = {
        let engine = home.engine();
        let doc = new(&engine, "Untitled");
        add(&engine, &doc, "n_a");
        engine.write_recovery();
        add(&engine, &doc, "n_b");
        engine.release_document(&doc).unwrap();
        assert!(engine.document_ids().is_empty());
        doc
    };
    let engine = home.engine();
    engine.restore_recovery(&doc.0).unwrap();
    assert_eq!(nodes(&engine, &doc), 2);
}

#[test]
fn a_file_saved_later_stays_beside_the_unsaved_work() {
    let home = Home::new("newer");
    let poster = home.workflow("poster");
    fs::write(home.0.join("in.txt"), "input").unwrap();
    let doc = {
        let engine = home.engine();
        let doc = open(&engine, &poster);
        add(&engine, &doc, "n_a");
        engine.write_recovery();
        doc
    };
    age(&home.copy_of(&doc), MINUTE);
    let mut other = GraphDoc::new("poster");
    other.meta.description = "changed elsewhere".into();
    fs::write(&poster, other.to_json_pretty()).unwrap();
    // The second start finds the copy, not the question again.
    for _ in 0..2 {
        let engine = home.engine();
        engine.tidy_recovery(None);
        let found = engine.list_recovery();
        assert_eq!(found.len(), 1);
        engine.restore_recovery(&found[0].id).unwrap();
        let info = &engine.list_docs()[0];
        assert_eq!(
            (info.title.as_str(), &info.path),
            ("poster (recovered)", &None)
        );
        assert!(info.dirty);
        assert_eq!(nodes(&engine, &doc), 1);
    }
    let text = fs::read_to_string(&poster).unwrap();
    assert!(text.contains("changed elsewhere"), "the file is as it was");
}

#[test]
fn a_copy_of_what_was_saved_is_no_unsaved_work() {
    let home = Home::new("same");
    let poster = home.workflow("poster");
    let engine = home.engine();
    let doc = open(&engine, &poster);
    add(&engine, &doc, "n_a");
    engine.write_recovery();
    let saved = engine.graph_of(&doc).unwrap().1.to_json_pretty();
    drop(engine);
    age(&home.copy_of(&doc), MINUTE);
    fs::write(&poster, saved).unwrap();
    let engine = home.engine();
    assert!(engine.list_recovery().is_empty());
    engine.tidy_recovery(None);
    assert!(home.files().is_empty());
}

#[test]
fn a_file_that_cannot_be_read_costs_only_itself() {
    let home = Home::new("broken");
    let doc = {
        let engine = home.engine();
        let doc = new(&engine, "Untitled");
        add(&engine, &doc, "n_a");
        engine.write_recovery();
        doc
    };
    let copy = fs::read_to_string(home.copy_of(&doc)).unwrap();
    let put = |name: &str, text: &str| {
        let path = home.copy_of(&DocId(name.into()));
        fs::write(&path, text).unwrap();
        path
    };
    put("dhalf", &copy[..copy.len() / 2]);
    put("dempty", "");
    let newer = copy.replacen("\"version\":1", "\"version\":99", 1);
    assert_ne!(newer, copy);
    age(&put("dnewer", &newer), 31 * DAY);
    let engine = home.engine();
    engine.tidy_recovery(None);
    let found = engine.list_recovery();
    assert_eq!(found.iter().map(|i| &i.id).collect::<Vec<_>>(), [&doc.0]);
    let left = home.files();
    assert!(left.contains(&format!("dhalf{SUFFIX}")), "kept for 30 days");
    assert!(!left.contains(&format!("dnewer{SUFFIX}")), "and then gone");
}

#[test]
fn files_of_an_alpha_open_when_its_last_session_crashed() {
    let home = Home::new("alpha");
    let docs = {
        let engine = home.engine();
        let docs = ["crashed", "before", "long ago"].map(|t| new(&engine, t));
        for doc in &docs {
            add(&engine, doc, "n_a");
        }
        engine.write_recovery();
        docs
    };
    let [crashed, before, long_ago] = &docs;
    for (doc, by) in [(crashed, MINUTE), (before, DAY), (long_ago, 31 * DAY)] {
        as_alpha(&home.copy_of(doc));
        age(&home.copy_of(doc), by);
    }
    let engine = home.engine();
    engine.tidy_recovery(Some(SystemTime::now() - 2 * MINUTE));
    let found = engine.list_recovery();
    assert_eq!(
        found.iter().map(|i| &i.id).collect::<Vec<_>>(),
        [&crashed.0]
    );
    let set_aside = format!("{}{OLD_SUFFIX}", before.0);
    assert_eq!(
        home.files().len(),
        2,
        "the old one went: {:?}",
        home.files()
    );
    assert!(home.files().contains(&set_aside), "the rest stays");
    engine.restore_recovery(&crashed.0).unwrap();
    drop(engine);
    // It is a file of this version now: the next start opens it whatever happened.
    let engine = home.engine();
    engine.tidy_recovery(None);
    assert_eq!(engine.list_recovery().len(), 1);
}

#[test]
fn an_alpha_that_ended_well_left_nothing_to_open() {
    let home = Home::new("alpha-ended");
    let engine = home.engine();
    let doc = new(&engine, "Untitled");
    add(&engine, &doc, "n_a");
    engine.write_recovery();
    drop(engine);
    as_alpha(&home.copy_of(&doc));
    let engine = home.engine();
    engine.tidy_recovery(None);
    assert!(engine.list_recovery().is_empty());
    assert_eq!(home.files(), [format!("{}{OLD_SUFFIX}", doc.0)]);
}

/// Names that changed since the alphas are migrated as in any file.
#[test]
fn recovered_work_of_an_alpha_is_migrated() {
    let home = Home::new("migrated");
    let engine = home.engine();
    let graph = serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "old",
        "nodes": {"n": {"type": "graft.utils@1.0/Blend", "inputs": {"blend_mode": {"value": "screen"}}}}
    });
    let file = serde_json::json!({
        "format": FORMAT, "doc": "dold", "title": "old", "path": null, "saved_at": rfc3339_now(), "graph": graph
    });
    fs::create_dir_all(engine.recovery_dir()).unwrap();
    fs::write(home.copy_of(&DocId("dold".into())), file.to_string()).unwrap();
    engine.tidy_recovery(Some(SystemTime::now() - MINUTE));
    let doc = engine.restore_recovery("dold").unwrap();
    let graph = engine.graph_of(&doc).unwrap().1;
    let inputs = &graph.nodes.values().next().unwrap().inputs;
    let names: Vec<&str> = inputs.keys().map(|k| k.as_str()).collect();
    assert_eq!(names, ["blend"]);
}

/// A write that fails (a full disk, a folder that cannot be written) leaves the copy from before, and the next
/// pass writes again.
#[cfg(unix)]
#[test]
fn a_failed_write_keeps_the_copy_from_before() {
    use std::os::unix::fs::PermissionsExt;
    let home = Home::new("full");
    let engine = home.engine();
    let doc = new(&engine, "Untitled");
    add(&engine, &doc, "n_a");
    engine.write_recovery();
    let mode = |m: u32| fs::set_permissions(engine.recovery_dir(), PermissionsExt::from_mode(m));
    mode(0o555).unwrap();
    if fs::write(engine.recovery_dir().join("probe"), "").is_ok() {
        return mode(0o755).unwrap(); // root writes anywhere
    }
    add(&engine, &doc, "n_b");
    let written = engine.write_recovery();
    mode(0o755).unwrap();
    assert_eq!(written, 0);
    let there = read_file(&home.copy_of(&doc)).unwrap();
    assert_eq!(there.graph.nodes.len(), 1);
    assert_eq!(home.files().len(), 1, "no half file");
    assert_eq!(engine.write_recovery(), 1);
    assert_eq!(read_file(&home.copy_of(&doc)).unwrap().graph.nodes.len(), 2);
}
