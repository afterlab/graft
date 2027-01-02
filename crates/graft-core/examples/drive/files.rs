//! Transcripts for several open documents, portable input files and workflow bundles.

use crate::support::*;
use graft_core::*;
use graft_graph::{EditOp, GraphDoc, Origin, Scope, Transaction};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const CORE: &str = "graft.core@1.0";

fn tx(label: &str, ops: Vec<EditOp>) -> Transaction {
    Transaction {
        ops,
        label: Some(label.into()),
        coalesce: None,
    }
}

fn load_image(id: &str, path: &str) -> EditOp {
    EditOp::AddNode {
        scope: Scope::Root,
        id: Some(graft_types::NodeId::new(id)),
        ty: format!("{CORE}/LoadImage").parse().expect("type"),
        inputs: serde_json::from_value(json!({"file": {"value": {"path": path}}})).expect("inputs"),
        pos: Some([0.0, 0.0]),
        title: None,
        props: Default::default(),
    }
}

/// A scratch folder for one scenario, printed as `<tmp>`.
fn scratch(name: &str) -> PathBuf {
    let base = std::env::var_os("GRAFT_SCRATCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("drive-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn hide(text: impl AsRef<str>, dir: &Path) -> String {
    text.as_ref()
        .replace(&dir.to_string_lossy().into_owned(), "<tmp>")
}

fn put(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().expect("parent")).expect("dir");
    std::fs::write(path, bytes).expect("write");
}

/// The `file` constants of every node, as saved.
fn file_values(doc: &GraphDoc) -> Vec<String> {
    doc.nodes
        .iter()
        .filter_map(|(id, n)| {
            n.inputs
                .get(&graft_types::PortName::new("file"))
                .map(|i| format!("{id}: {}", serde_json::to_string(i).unwrap_or_default()))
        })
        .collect()
}

fn tree(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            tree(&p, root, out);
        } else {
            out.push(format!(
                "{} ({} bytes)",
                p.strip_prefix(root).unwrap_or(&p).display(),
                std::fs::metadata(&p).map_or(0, |m| m.len())
            ));
        }
    }
}

fn show_tree(label: &str, dir: &Path, hide_dir: &Path) {
    let mut files = Vec::new();
    tree(dir, dir, &mut files);
    say(format!(
        "{label} {}:",
        hide(dir.display().to_string(), hide_dir)
    ));
    for f in files {
        say(format!("    {f}"));
    }
}

async fn file_diags(engine: &LocalEngine, doc: &DocId) -> Vec<graft_graph::Diagnostic> {
    let all = engine
        .validate(GraphSource::Doc { doc: doc.clone() })
        .await
        .expect("validate")
        .0;
    all.into_iter()
        .filter(|d| d.code.starts_with("file."))
        .collect()
}

fn print_diags(diags: &[graft_graph::Diagnostic], dir: &Path) {
    if diags.is_empty() {
        say("  no file diagnostics");
    }
    for d in diags {
        let fix = d
            .fix
            .as_ref()
            .map(|f| {
                format!(
                    " fix: {:?} {}",
                    f.label.clone().unwrap_or_default(),
                    serde_json::to_string(&f.ops).unwrap_or_default()
                )
            })
            .unwrap_or_default();
        say(hide(
            format!(
                "  {:?} {} {}: {} (hint: {}){fix}",
                d.severity,
                d.code,
                d.node.as_ref().map(ToString::to_string).unwrap_or_default(),
                d.message,
                d.hint.clone().unwrap_or_default()
            ),
            dir,
        ));
    }
}

/// Several documents open at once: each with its own history; active document; close.
pub async fn tabs() {
    let engine = start(config(false), true);
    let a = engine
        .open_document(DocSource::New {
            title: "Tab A".into(),
        })
        .await
        .expect("a");
    let b = engine
        .open_document(DocSource::Json {
            graph: GraphDoc::new("Tab B"),
        })
        .await
        .expect("b");
    let c = engine
        .open_document(DocSource::Path {
            path: repo_root().join("docs/contracts/examples/sdxl-vpred-full.graft"),
        })
        .await
        .expect("c");
    let list = |infos: Vec<DocInfo>| {
        infos
            .iter()
            .map(|i| {
                format!(
                    "{} {:?} rev {} dirty {} active {}",
                    i.doc.0,
                    i.title.chars().take(24).collect::<String>(),
                    i.revision,
                    i.dirty,
                    i.active
                )
            })
            .collect::<Vec<_>>()
    };
    for line in list(engine.list_documents().await.unwrap()) {
        say(format!("open: {line}"));
    }
    let int = |id: &str, v: i64| EditOp::AddNode {
        scope: Scope::Root,
        id: Some(graft_types::NodeId::new(id)),
        ty: "graft.std@1.0/Int".parse().unwrap(),
        inputs: serde_json::from_value(json!({"value": {"value": v}})).unwrap(),
        pos: Some([0.0, 0.0]),
        title: None,
        props: Default::default(),
    };
    engine
        .edit_graph(
            a.clone(),
            tx("A: add n_one", vec![int("n_one", 1)]),
            None,
            Origin::Ui,
        )
        .await
        .expect("edit a");
    engine
        .edit_graph(
            a.clone(),
            tx("A: add n_two", vec![int("n_two", 2)]),
            None,
            Origin::Ui,
        )
        .await
        .expect("edit a");
    engine
        .edit_graph(
            b.clone(),
            tx("B: add n_three", vec![int("n_three", 3)]),
            None,
            Origin::Mcp {
                client: "agent".into(),
            },
        )
        .await
        .expect("edit b");
    let nodes = |doc: &DocId| {
        engine
            .with_session(doc, |s| {
                s.snapshot()
                    .nodes
                    .keys()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    };
    say(format!(
        "A nodes {:?}, B nodes {:?}, C nodes {}",
        nodes(&a),
        nodes(&b),
        nodes(&c).len()
    ));
    engine.undo(a.clone(), Origin::Ui).await.expect("undo a");
    say(format!(
        "after undo in A: A nodes {:?}, B nodes {:?} (B untouched)",
        nodes(&a),
        nodes(&b)
    ));
    say(format!(
        "A can redo: {}, B undo stack: {:?}",
        engine.with_session(&a, |s| s.history().redo.len()).unwrap(),
        engine
            .with_session(&b, |s| s
                .history()
                .labels()
                .iter()
                .map(|(l, _)| l.to_string())
                .collect::<Vec<_>>())
            .unwrap()
    ));
    say(format!(
        "active: {:?} (the last opened)",
        engine.active_document().map(|d| d.0)
    ));
    EngineApi::set_active_document(&*engine, b.clone())
        .await
        .expect("activate b");
    say(format!(
        "after set_active_document(B): {:?}",
        engine.active_document().map(|d| d.0)
    ));
    let again = engine
        .open_document(DocSource::Path {
            path: repo_root().join("docs/contracts/examples/sdxl-vpred-full.graft"),
        })
        .await
        .expect("reopen");
    say(format!(
        "opening C's file again returns the open tab: {} (same: {}), now active: {:?}",
        again.0,
        again == c,
        engine.active_document().map(|d| d.0)
    ));
    EngineApi::close_document(&*engine, c.clone())
        .await
        .expect("close c");
    say(format!(
        "closed C; active now {:?}",
        engine.active_document().map(|d| d.0)
    ));
    for line in list(engine.list_documents().await.unwrap()) {
        say(format!("open: {line}"));
    }
    say(format!(
        "edit on the closed document: {}",
        engine
            .edit_graph(c, tx("x", vec![int("n_x", 0)]), None, Origin::Ui)
            .await
            .unwrap_err()
    ));
    engine.shutdown().await;
}

/// Input files become relative to the document on save; a moved folder still opens complete; missing
/// files get `file.missing` with a Locate action.
pub async fn portable() {
    let t = scratch("portable");
    let engine = start(config(false), true);
    put(&t.join("outside/photo.png"), b"photo bytes");
    put(&t.join("project/pics/cat.png"), b"cat bytes");
    put(&t.join("elsewhere/cat-copy.png"), b"another cat");
    let doc = engine
        .open_document(DocSource::New {
            title: "Portrait".into(),
        })
        .await
        .expect("new");
    let abs = t.join("outside/photo.png").to_string_lossy().into_owned();
    let ops = vec![
        load_image("n_photo", &abs),
        load_image("n_cat", r"pics\cat.png"),
        load_image("n_gone", r"C:\Users\someone\Pictures\gone.png"),
    ];
    engine
        .edit_graph(doc.clone(), tx("Add three images", ops), None, Origin::Ui)
        .await
        .expect("add");
    say("before save (as picked in the UI):");
    for v in file_values(&engine.get_graph(doc.clone()).await.unwrap().1) {
        say(hide(format!("  {v}"), &t));
    }
    let printer = print_events(&engine);
    let saved = engine
        .save_document(doc.clone(), Some(t.join("project/portrait.graft")))
        .await
        .expect("save");
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    printer.abort();
    say(hide(format!("saved {}", saved.display()), &t));
    let on_disk = GraphDoc::load(&std::fs::read_to_string(&saved).unwrap()).unwrap();
    say("saved file values (relative, '/' separators, sha256; never absolute):");
    for v in file_values(&on_disk) {
        say(format!("  {v}"));
    }
    show_tree("document folder", &t.join("project"), &t);
    say("validate:");
    print_diags(&file_diags(&engine, &doc).await, &t);

    say("the user drops gone.png into a folder of the input store; validate offers it as a fix:");
    put(&t.join("project/inputs/dropped/gone.png"), b"gone bytes");
    let diags = file_diags(&engine, &doc).await;
    print_diags(&diags, &t);
    if let Some(fix) = diags.iter().find_map(|d| d.fix.clone()) {
        engine
            .edit_graph(doc.clone(), fix, None, Origin::Ui)
            .await
            .expect("fix");
        say("fix applied; validate:");
        print_diags(&file_diags(&engine, &doc).await, &t);
    }

    say("pics/cat.png is deleted; Locate picks another file:");
    std::fs::remove_file(t.join("project/pics/cat.png")).unwrap();
    print_diags(&file_diags(&engine, &doc).await, &t);
    let target = FileTarget {
        scope: Scope::Root,
        to: "n_cat:file".parse().unwrap(),
        index: None,
    };
    let applied = engine
        .locate_file(
            doc.clone(),
            target,
            t.join("elsewhere/cat-copy.png"),
            Origin::Ui,
        )
        .await
        .expect("locate");
    say(format!(
        "locate applied: revision {}, inputs changed {:?}",
        applied.revision,
        applied
            .changes
            .inputs_changed
            .iter()
            .map(|(_, p)| p.to_string())
            .collect::<Vec<_>>()
    ));
    print_diags(&file_diags(&engine, &doc).await, &t);
    engine
        .save_document(doc.clone(), None)
        .await
        .expect("save again");

    say("the project folder is moved (another machine), then opened:");
    std::fs::rename(t.join("project"), t.join("moved")).unwrap();
    std::fs::remove_dir_all(t.join("outside")).unwrap();
    std::fs::remove_dir_all(t.join("elsewhere")).unwrap();
    let engine2 = start(config(false), true);
    let moved = engine2
        .open_document(DocSource::Path {
            path: t.join("moved/portrait.graft"),
        })
        .await
        .expect("open moved");
    for v in file_values(&engine2.get_graph(moved.clone()).await.unwrap().1) {
        say(format!("  {v}"));
    }
    print_diags(&file_diags(&engine2, &moved).await, &t);
    say("a stored input is edited behind the document's back:");
    let photo = std::fs::read_dir(t.join("moved/inputs"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.join("photo.png").is_file())
        .unwrap()
        .join("photo.png");
    std::fs::write(&photo, b"edited photo").unwrap();
    print_diags(&file_diags(&engine2, &moved).await, &t);
    engine.shutdown().await;
    engine2.shutdown().await;
    say(hide(format!("scratch kept at {}", t.display()), &t));
}

/// Export a workflow with its inputs (zip and folder), import it elsewhere; refusals.
pub async fn bundle() {
    let t = scratch("bundle");
    let engine = start(config(false), true);
    put(&t.join("src/a.png"), b"image a");
    put(&t.join("src/b.png"), b"image b");
    let doc = engine
        .open_document(DocSource::New {
            title: "Bundle me".into(),
        })
        .await
        .expect("new");
    let ops = vec![
        load_image("n_a", &t.join("src/a.png").to_string_lossy()),
        load_image("n_b", &t.join("src/b.png").to_string_lossy()),
        load_image("n_a2", &t.join("src/a.png").to_string_lossy()),
    ];
    engine
        .edit_graph(doc.clone(), tx("Add images", ops), None, Origin::Ui)
        .await
        .expect("add");
    engine
        .save_document(doc.clone(), Some(t.join("work/bundle-me.graft")))
        .await
        .expect("save");
    for (label, target) in [
        ("zip", t.join("out/bundle-me.graft.zip")),
        ("folder", t.join("out/bundle-me-folder")),
    ] {
        let report = engine
            .export_workflow(doc.clone(), target.clone())
            .await
            .expect("export");
        say(hide(
            format!(
                "export ({label}): {} with {} input file(s), {} bytes",
                report.path.display(),
                report.files.len(),
                report.bytes
            ),
            &t,
        ));
        for f in &report.files {
            say(format!(
                "    {} sha256 {}… {} bytes",
                f.path,
                &f.sha256.as_str()[..12],
                f.bytes
            ));
        }
    }
    let mut zip =
        zip::ZipArchive::new(std::fs::File::open(t.join("out/bundle-me.graft.zip")).unwrap())
            .unwrap();
    say(format!(
        "zip entries: {:?}",
        (0..zip.len())
            .map(|i| zip.by_index(i).unwrap().name().unwrap().into_owned())
            .collect::<Vec<_>>()
    ));
    show_tree("folder bundle", &t.join("out/bundle-me-folder"), &t);
    std::fs::remove_dir_all(t.join("src")).unwrap();
    std::fs::remove_dir_all(t.join("work")).unwrap();

    let other = start(config(false), true);
    let opened = other
        .open_document(DocSource::Path {
            path: t.join("out/bundle-me.graft.zip"),
        })
        .await
        .expect("open zip");
    let info = other
        .list_documents()
        .await
        .unwrap()
        .into_iter()
        .find(|i| i.doc == opened)
        .unwrap();
    say(hide(
        format!(
            "File > Open on the zip: unpacked and opened {} ({:?})",
            info.path.clone().unwrap_or_default().display(),
            info.title
        ),
        &t,
    ));
    for v in file_values(&other.get_graph(opened.clone()).await.unwrap().1) {
        say(format!("  {v}"));
    }
    print_diags(&file_diags(&other, &opened).await, &t);
    let again = other
        .import_workflow(t.join("out/bundle-me.graft.zip"), None)
        .await
        .expect("import again");
    let path = other
        .list_documents()
        .await
        .unwrap()
        .into_iter()
        .find(|i| i.doc == again)
        .and_then(|i| i.path)
        .unwrap_or_default();
    say(hide(
        format!(
            "importing the same zip again unpacks next to the first: {}",
            path.display()
        ),
        &t,
    ));
    let folder = other
        .import_workflow(t.join("out/bundle-me-folder"), None)
        .await
        .expect("import folder");
    print_diags(&file_diags(&other, &folder).await, &t);
    say(hide(
        format!(
            "folder bundle opened in place: {:?}",
            other
                .list_documents()
                .await
                .unwrap()
                .into_iter()
                .find(|i| i.doc == folder)
                .and_then(|i| i.path)
        ),
        &t,
    ));

    say("refusals:");
    let evil = t.join("out/evil.graft.zip");
    {
        use std::io::Write;
        let mut w = zip::ZipWriter::new(std::fs::File::create(&evil).unwrap());
        w.start_file(BUNDLE_DOC, zip::write::SimpleFileOptions::default())
            .unwrap();
        w.write_all(b"{}").unwrap();
        w.start_file("../escape.txt", zip::write::SimpleFileOptions::default())
            .unwrap();
        w.write_all(b"x").unwrap();
        w.finish().unwrap();
    }
    say(hide(
        format!(
            "  a zip with ../escape.txt: {}",
            other.import_workflow(evil, None).await.unwrap_err()
        ),
        &t,
    ));
    say(format!(
        "  nothing escaped: {}",
        !t.join("escape.txt").exists()
    ));
    let broken = other
        .open_document(DocSource::New {
            title: "broken".into(),
        })
        .await
        .unwrap();
    other
        .edit_graph(
            broken.clone(),
            tx("Add", vec![load_image("n_x", "inputs/not-there.png")]),
            None,
            Origin::Ui,
        )
        .await
        .unwrap();
    match other
        .export_workflow(broken, t.join("out/broken.graft.zip"))
        .await
    {
        Err(CoreError::Invalid { diagnostics }) => say(format!(
            "  export with a missing input: refused, {:?}",
            diagnostics
                .0
                .iter()
                .map(|d| format!("{} {}", d.code, d.message))
                .collect::<Vec<_>>()
        )),
        other => say(format!("  export with a missing input: {other:?}")),
    }
    say(format!(
        "  no partial zip left: {}",
        !t.join("out/broken.graft.zip").exists()
            && !std::fs::read_dir(t.join("out")).is_ok_and(|mut all| {
                all.any(|e| e.is_ok_and(|e| e.file_name().to_string_lossy().ends_with(".partial")))
            })
    ));
    engine.shutdown().await;
    other.shutdown().await;
    let _: Option<Value> = None;
}
