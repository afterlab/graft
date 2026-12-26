//! An agent's rename of a workflow's file: here when no window holds it, through the window's tabs when one does.

use super::*;
use crate::{Config, DocSource};
use std::{fs, sync::Arc};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn home(name: &str) -> (Home, Arc<LocalEngine>) {
    let dir = std::env::temp_dir().join(format!("graft-rename-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    (Home(dir), LocalEngine::start(config, true).unwrap())
}

fn block<T>(f: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f)
}

fn open(engine: &LocalEngine, dir: &Path, name: &str) -> DocId {
    let path = dir.join(format!("{name}.graft"));
    fs::write(&path, GraphDoc::new(name).to_json_pretty()).unwrap();
    engine.open(DocSource::Path { path }).unwrap()
}

#[test]
fn a_saved_workflow_gets_its_file_renamed_and_keeps_its_document() {
    let (h, engine) = home("saved");
    let doc = open(&engine, &h.0, "poster");
    let (_, before) = engine.graph_of(&doc).unwrap();
    let new = block(engine.rename_doc(&doc, "Poster final")).unwrap();
    assert_eq!(new.file_name().unwrap(), "Poster final.graft");
    assert!(new.is_file() && !h.0.join("poster.graft").exists());
    let info = engine
        .list_docs()
        .into_iter()
        .find(|d| d.doc == doc)
        .unwrap();
    assert_eq!(
        info.path.as_deref().map(|p| p.file_name().unwrap()),
        Some(new.file_name().unwrap())
    );
    assert!(!info.dirty);
    assert_eq!(
        engine.graph_of(&doc).unwrap().1,
        before,
        "the document is as it was"
    );
    // Taken names, names no file can have and a workflow with no file are refused.
    fs::write(h.0.join("taken.graft"), "{}").unwrap();
    let taken = block(engine.rename_doc(&doc, "taken"))
        .unwrap_err()
        .to_string();
    assert!(taken.contains("is there already"), "{taken}");
    assert!(block(engine.rename_doc(&doc, "a/b")).is_err());
    let unsaved = engine
        .open(DocSource::Json {
            graph: GraphDoc::new("x"),
        })
        .unwrap();
    let no_file = block(engine.rename_doc(&unsaved, "y"))
        .unwrap_err()
        .to_string();
    assert!(no_file.contains("has no file yet"), "{no_file}");
}

#[test]
fn the_window_that_holds_the_workflow_renames_it_as_its_tab_does() {
    let (h, engine) = home("window");
    let doc = open(&engine, &h.0, "poster");
    let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = asked.clone();
    let mine = doc.clone();
    engine.set_renamer(Arc::new(move |d: DocId, name: String| {
        let (seen, mine) = (seen.clone(), mine.clone());
        Box::pin(async move {
            seen.lock().unwrap().push(name.clone());
            (d == mine).then(|| Ok(PathBuf::from(format!("/renamed/{name}.graft"))))
        })
    }));
    // A second window that holds nothing passes it on.
    engine.set_renamer(Arc::new(|_, _| Box::pin(async { None })));
    let new = block(engine.rename_doc(&doc, "Poster 2")).unwrap();
    assert_eq!(new, PathBuf::from("/renamed/Poster 2.graft"));
    assert_eq!(*asked.lock().unwrap(), ["Poster 2"]);
    assert!(
        h.0.join("poster.graft").is_file(),
        "the window moved it, not the engine"
    );
}
