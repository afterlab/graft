//! Copies, files of other programs, comparing, and closing without losing work.

use super::*;
use crate::{Config, EngineApi, Imported};
use graft_graph::{Origin, Transaction};
use graft_types::AssetBinding;
use serde_json::json;
use std::fs;

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn home(name: &str) -> (Home, Arc<LocalEngine>) {
    let dir = std::env::temp_dir().join(format!("graft-tabs-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        workflows_dir: Some(dir.join("flows")),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    (Home(dir), engine)
}

fn graph(nodes: Value) -> GraphDoc {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "one", "meta": {"title": "Poster"}, "nodes": nodes});
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn open(engine: &LocalEngine, path: &Path) -> DocId {
    let path = path.to_path_buf();
    engine.open(DocSource::Path { path }).unwrap()
}

fn apply(engine: &LocalEngine, doc: &DocId, ops: Value) {
    let tx = Transaction {
        ops: serde_json::from_value(ops).unwrap(),
        label: None,
        coalesce: None,
    };
    engine.edit(doc, tx, None, Origin::Ui).unwrap();
}

fn wait<T>(engine: &LocalEngine, f: impl Future<Output = T>) -> T {
    engine.handle().block_on(f)
}

fn load_image(path: &str) -> Value {
    json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": path}}}})
}

fn words(value: &str) -> Value {
    json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": value}}})
}

/// The path the file input of node `id` has.
fn file_of(engine: &LocalEngine, doc: &DocId, id: &str) -> PathBuf {
    let graph = serde_json::to_value(engine.graph_of(doc).unwrap().1).unwrap();
    let inputs = graph["nodes"][id]["inputs"].as_object().unwrap();
    let path = inputs.values().find_map(|i| i["value"]["path"].as_str());
    PathBuf::from(path.unwrap())
}

/// The name of the port LoadImage takes its file by.
fn image_node(engine: &LocalEngine, path: &str) -> Value {
    let ty = "graft.core@1.0/LoadImage".parse().unwrap();
    let spec = wait(engine, engine.describe_node(ty)).unwrap();
    let port = spec
        .inputs
        .iter()
        .find(|p| p.ty.to_string().starts_with("File"));
    let mut node = load_image(path);
    let file = node["inputs"]
        .as_object_mut()
        .unwrap()
        .remove("file")
        .unwrap();
    node["inputs"][port.unwrap().name.as_str()] = file;
    node
}

#[test]
fn a_copy_is_a_document_of_its_own_and_finds_its_files() {
    let (h, engine) = home("copy");
    let dir = h.0.join("a");
    fs::create_dir_all(dir.join("inputs")).unwrap();
    for name in ["cat.png", "voice.txt"] {
        fs::write(dir.join("inputs").join(name), name).unwrap();
    }
    let mut doc =
        graph(json!({"n_img": image_node(&engine, "inputs/cat.png"), "n_w": words("say @mira")}));
    // An asset that came with the workflow: the library of this PC does not have it.
    let sha = "ab".repeat(32);
    let asset: AssetBinding = serde_json::from_value(
        json!({"id": "0190c0de-0000-7000-8000-000000000001", "version": 1, "kind": "character",
        "files": [{"label": "voice", "kind": "text", "sha256": sha, "path": "inputs/voice.txt"}]}),
    )
    .unwrap();
    doc.assets.insert("mira".into(), asset);
    let path = dir.join("Poster.graft");
    fs::write(&path, doc.to_json_pretty()).unwrap();
    let one = open(&engine, &path);
    apply(
        &engine,
        &one,
        json!([{"op": "set_node_title", "scope": "root", "id": "n_w", "title": "not saved"}]),
    );
    let before = engine.graph_of(&one).unwrap();

    let two = engine.copied(&one).unwrap();
    assert_eq!(
        engine.graph_of(&one).unwrap(),
        before,
        "the original is as it was"
    );
    let info = |id: &DocId| {
        engine
            .list_docs()
            .into_iter()
            .find(|d| d.doc == *id)
            .unwrap()
    };
    let copy = info(&two);
    assert_eq!(
        (copy.title.as_str(), copy.path, copy.dirty, copy.active),
        ("Poster copy", None, true, true)
    );
    let graph = engine.graph_of(&two).unwrap().1;
    assert_ne!(graph.id, before.1.id);
    assert_eq!(
        graph.nodes[&NodeId::new("n_w")].title.as_deref(),
        Some("not saved"),
        "with what was not saved"
    );
    assert_eq!(
        file_of(&engine, &two, "n_img"),
        dir.join("inputs").join("cat.png")
    );
    let voice = graph.assets["mira"].files[0].path.clone().unwrap();
    assert_eq!(PathBuf::from(voice), dir.join("inputs").join("voice.txt"));
    assert_eq!(engine.copied_from(&two), Some(one.clone()));
    assert_eq!(engine.copied_from(&one), None);
    // The next one has the next name, and one of an unsaved document works too.
    let three = engine.copied(&two).unwrap();
    assert_eq!(info(&three).title, "Poster copy 2");

    // Saved in another folder it holds its files there, named from it again.
    let to = h.0.join("b").join("Mine.graft");
    fs::create_dir_all(to.parent().unwrap()).unwrap();
    engine.save(&two, Some(to.clone())).unwrap();
    let saved = fs::read_to_string(&to).unwrap();
    assert!(
        !saved.contains(h.0.file_name().unwrap().to_str().unwrap()),
        "{saved}"
    );
    let saved = GraphDoc::load(&saved).unwrap();
    let voice = saved.assets["mira"].files[0].path.clone().unwrap();
    assert_eq!(
        fs::read_to_string(to.parent().unwrap().join(voice)).unwrap(),
        "voice.txt"
    );

    engine.close_document(&one).unwrap();
    assert_eq!(engine.copied_from(&two), None);
    assert!(matches!(
        engine.copied(&one),
        Err(CoreError::UnknownDocument { .. })
    ));
}

#[test]
fn documents_are_compared_by_what_they_say() {
    let (h, engine) = home("compare");
    let dir = h.0.join("a");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("cat.png"), "cat").unwrap();
    let ckpt = json!({"type": "graft.core@1.0/LoadCheckpoint", "inputs": {"ckpt": {"value": {"name": "a.safetensors", "kind": "checkpoint"}}}});
    let doc = graph(
        json!({"n_img": image_node(&engine, "cat.png"), "n_w": words("old"), "n_gone": words("x"), "n_ckpt": ckpt}),
    );
    let path = dir.join("Poster.graft");
    fs::write(&path, doc.to_json_pretty()).unwrap();
    let one = open(&engine, &path);
    let compare = |doc: &DocId, with| engine.compare(doc, with).unwrap();
    assert!(compare(&one, CompareWith::Saved).changes.is_empty());

    let two = engine.copied(&one).unwrap();
    let with_one = || CompareWith::Doc { doc: one.clone() };
    let same = compare(&two, with_one()).changes;
    assert_eq!(same.other, ["meta"], "only its name: {same:?}");
    assert_eq!(same.nodes(), 0);
    apply(
        &engine,
        &two,
        json!([
            {"op": "set_input", "scope": "root", "to": "n_w:value", "value": "new"},
            {"op": "remove_nodes", "scope": "root", "ids": ["n_gone"]},
            {"op": "add_node", "scope": "root", "id": "n_add", "type": "graft.std@1.0/String"}
        ]),
    );
    for with in [with_one(), CompareWith::File { path: path.clone() }] {
        let found = compare(&two, with);
        assert_eq!(found.revision, engine.graph_revision(&two));
        let c = found.changes;
        let ids = |all: &[graft_graph::NodePlace]| {
            all.iter().map(|n| n.node.to_string()).collect::<Vec<_>>()
        };
        assert_eq!(
            (ids(&c.nodes_added), ids(&c.nodes_removed)),
            (vec!["n_add".into()], vec!["n_gone".into()])
        );
        let change = c
            .inputs_changed
            .iter()
            .find(|i| i.to.to_string() == "n_w:value")
            .unwrap();
        let value = |v: &Option<Input>| serde_json::to_value(v).unwrap()["value"].clone();
        assert_eq!(
            (value(&change.before), value(&change.after)),
            (json!("old"), json!("new"))
        );
        assert!(
            !c.inputs_changed
                .iter()
                .any(|i| i.to.node.as_str() == "n_img"),
            "the same file: {c:?}"
        );
    }
    // The other way round: what leads from the copy to the original.
    assert_eq!(
        compare(&one, CompareWith::Doc { doc: two.clone() })
            .changes
            .nodes_added[0]
            .node
            .as_str(),
        "n_gone"
    );

    // What a save adds to the file is no difference.
    let to = h.0.join("b.graft");
    engine.save(&two, Some(to.clone())).unwrap();
    let mut file: Value = serde_json::from_str(&fs::read_to_string(&to).unwrap()).unwrap();
    let ckpt = &mut file["nodes"]["n_ckpt"]["inputs"]["ckpt"]["value"];
    ckpt["sha256"] = json!("cd".repeat(32));
    ckpt["size"] = json!(12);
    file["requires"] = json!({"plugins": {"graft.core": "^1.0"}});
    fs::write(&to, file.to_string()).unwrap();
    let saved = compare(&two, CompareWith::Saved).changes;
    assert!(saved.is_empty(), "{saved:?}");
    file["nodes"]["n_ckpt"]["inputs"]["ckpt"]["value"]["name"] = json!("b.safetensors");
    fs::write(&to, file.to_string()).unwrap();
    assert_eq!(
        compare(&two, CompareWith::Saved).changes.nodes(),
        1,
        "another model is one"
    );

    let fresh = engine
        .open(DocSource::New {
            title: "New".into(),
        })
        .unwrap();
    let why = |doc: &DocId, with| engine.compare(doc, with).unwrap_err().to_string();
    assert!(why(&fresh, CompareWith::Saved).contains("has no file yet"));
    assert!(
        why(
            &fresh,
            CompareWith::File {
                path: h.0.join("no.graft")
            }
        )
        .contains("no.graft")
    );
    let gone = CompareWith::Doc {
        doc: DocId("d0".into()),
    };
    assert!(why(&fresh, gone).contains("unknown document"));
}

#[test]
fn the_files_of_the_workflows_folder_are_listed_newest_first() {
    let (h, engine) = home("saved");
    assert!(
        wait(&engine, engine.list_workflows()).unwrap().is_empty(),
        "there is no folder yet"
    );
    let flows = h.0.join("flows");
    let project = flows.join("film");
    fs::create_dir_all(project.join(crate::project::OUTPUTS)).unwrap();
    fs::create_dir_all(flows.join(".hidden")).unwrap();
    fs::write(project.join(crate::project::FILE), "{}").unwrap();
    let files = [
        flows.join("Old.graft"),
        project.join("Shot one.graft"),
        flows.join("first release.graft.json"),
        project.join(crate::project::OUTPUTS).join("made.graft"),
        flows.join(".hidden").join("no.graft"),
        flows.join("notes.txt"),
    ];
    for (i, path) in files.iter().enumerate() {
        fs::write(path, "{}").unwrap();
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        let at =
            SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 + 60 * i as u64);
        file.set_modified(at).unwrap();
    }
    let found = wait(&engine, engine.list_workflows()).unwrap();
    let titles: Vec<&str> = found.iter().map(|f| f.title.as_str()).collect();
    assert_eq!(titles, ["first release", "Shot one", "Old"]);
    assert_eq!(found[1].path, files[1]);
    assert!(
        found[2].modified.starts_with("2023-11-14T22:13:20"),
        "{}",
        found[2].modified
    );
}

const COMFY: &str =
    r#"{"last_node_id": 1, "nodes": [{"id": 1, "type": "KSampler"}], "links": [], "version": 0.4}"#;

#[test]
fn files_of_comfyui_are_read_by_the_app() {
    let (h, engine) = home("comfy");
    let path = h.0.join("theirs.json");
    fs::write(&path, COMFY).unwrap();
    let open = |path: &Path| wait(&engine, engine.open_workflow(path.to_path_buf()));
    let docs = || engine.list_docs().len();
    let why = open(&path).unwrap_err().to_string();
    assert!(
        why.contains("ComfyUI") && why.contains("open Graft"),
        "{why}"
    );

    // The first window reads none of these, the second one this file.
    engine.set_importer(Arc::new(|path: PathBuf| {
        Box::pin(async move {
            match path.file_stem()?.to_str()? {
                "theirs" => Some(Ok(Imported {
                    graph: GraphDoc::new("theirs"),
                    left_out: vec!["KSampler (1): no such sampler".into()],
                })),
                "bad" => Some(Err("nothing in it is known".into())),
                _ => None,
            }
        })
    }));
    engine.set_importer(Arc::new(|_| Box::pin(async { None })));
    let opened = open(&path).unwrap();
    assert_eq!(opened.left_out, ["KSampler (1): no such sampler"]);
    let info = engine
        .list_docs()
        .into_iter()
        .find(|d| d.doc == opened.doc)
        .unwrap();
    assert_eq!(
        (info.path, info.dirty),
        (None, true),
        "it is in no file of ours yet"
    );
    let before = docs();
    let bad = h.0.join("bad.json");
    fs::write(&bad, COMFY).unwrap();
    assert!(
        open(&bad)
            .unwrap_err()
            .to_string()
            .contains("nothing in it is known")
    );
    // What nobody reads is refused as before, and a workflow of ours needs no window.
    let other = h.0.join("other.json");
    fs::write(&other, "{\"a\": 1}").unwrap();
    assert!(!open(&other).unwrap_err().to_string().contains("ComfyUI"));
    assert!(open(&h.0.join("gone.graft")).is_err());
    assert_eq!(docs(), before);
    let own = h.0.join("own.graft");
    fs::write(&own, GraphDoc::new("own").to_json_pretty()).unwrap();
    let first = open(&own).unwrap();
    assert!(first.left_out.is_empty());
    assert_eq!(
        open(&own).unwrap().doc,
        first.doc,
        "one that is open is not opened twice"
    );
}

#[test]
fn closing_keeps_what_is_not_saved() {
    let (h, engine) = home("close");
    let path = h.0.join("Poster.graft");
    fs::write(&path, graph(json!({"n_w": words("old")})).to_json_pretty()).unwrap();
    let close = |doc: &DocId| wait(&engine, engine.put_away(doc.clone()));
    let clean = open(&engine, &path);
    assert!(!close(&clean).unwrap().kept);
    assert!(engine.list_recovery().is_empty());
    assert!(matches!(
        close(&clean),
        Err(CoreError::UnknownDocument { .. })
    ));

    let doc = open(&engine, &path);
    apply(
        &engine,
        &doc,
        json!([{"op": "set_input", "scope": "root", "to": "n_w:value", "value": "new"}]),
    );
    let copy = engine.copied(&doc).unwrap();
    let states = [&doc, &copy].map(|d| engine.graph_of(d).unwrap().1);
    for d in [&doc, &copy] {
        assert!(close(d).unwrap().kept);
    }
    assert!(engine.list_docs().is_empty());
    let mut kept: Vec<String> = engine.list_recovery().into_iter().map(|r| r.id).collect();
    kept.sort();
    let mut want = vec![doc.0.clone(), copy.0.clone()];
    want.sort();
    assert_eq!(kept, want);
    for (d, was) in [&doc, &copy].into_iter().zip(states) {
        let back = engine.restore_recovery(&d.0).unwrap();
        assert_eq!(engine.graph_of(&back).unwrap().1, was);
    }

    // What cannot be kept is not closed.
    let other = h.0.join("Other.graft");
    fs::copy(&path, &other).unwrap();
    let doc = open(&engine, &other);
    let in_the_way = engine
        .recovery_dir()
        .join(format!("{}.recovery.json", doc.0));
    fs::create_dir_all(&in_the_way).unwrap();
    apply(
        &engine,
        &doc,
        json!([{"op": "set_input", "scope": "root", "to": "n_w:value", "value": "newer"}]),
    );
    let why = close(&doc).unwrap_err().to_string();
    assert!(why.contains("stays open"), "{why}");
    assert!(engine.list_docs().iter().any(|d| d.doc == doc));
}
