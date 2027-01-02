//! Workflows that came from elsewhere: whoever opens one, the same question comes before its first run, and it reads only
//! inside its own folder until its user chooses a file for it. The user's own workflows go on as they did.

use super::*;
use crate::{
    Config, CoreError, DocId, DocSource, EngineApi as _, FileTarget, GraphSource, RunRequest,
};
use graft_graph::{Diagnostics, EditOp, GraphDoc, Origin, Scope, Transaction};
use graft_types::InPortRef;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

const SITE: &str = "site.example";

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Home {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("graft-elsewhere-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for folder in ["data", "theirs", "private/pictures"] {
            fs::create_dir_all(dir.join(folder)).unwrap();
        }
        let dir = graft_types::fs_util::canonicalize(&dir).unwrap();
        for file in ["key.txt", "pictures/a.png"] {
            fs::write(dir.join("private").join(file), format!("words of {file}")).unwrap();
        }
        Self(dir)
    }

    fn at(&self, path: &str) -> PathBuf {
        self.0.join(path)
    }

    fn text(&self, path: &str) -> String {
        self.at(path).to_str().unwrap().to_owned()
    }

    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.at("data"),
            outputs_dir: self.at("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }

    fn write(&self, path: &str, graph: &Value) -> PathBuf {
        let path = self.at(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, graph.to_string()).unwrap();
        path
    }

    fn picture(&self, path: &str, graph: &Value) -> PathBuf {
        let path = self.at(path);
        let empty = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82";
        fs::write(&path, empty).unwrap();
        graft_engine::png_meta::embed(&path, &[("graft.graph", &graph.to_string())]).unwrap();
        path
    }

    /// Every file under a folder.
    fn files(&self, folder: &str) -> Vec<String> {
        fn walk(dir: &Path, out: &mut Vec<String>) {
            for e in fs::read_dir(dir).into_iter().flatten().flatten() {
                match e.file_type().unwrap().is_dir() {
                    true => walk(&e.path(), out),
                    false => out.push(e.file_name().into_string().unwrap()),
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.at(folder), &mut out);
        out.sort();
        out
    }
}

fn graph(id: &str, nodes: Value) -> Value {
    json!({"format": "graft.graph", "version": 1, "id": id, "nodes": nodes})
}

/// One that sends to a made-up site. Nothing is ever sent here.
fn sending(id: &str, site: &str) -> Value {
    let url = format!("https://{site}/up");
    graph(
        id,
        json!({"send": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url}}}}),
    )
}

fn open(engine: &LocalEngine, path: &Path) -> DocId {
    let path = path.to_path_buf();
    engine.open(DocSource::Path { path }).unwrap()
}

/// This PC saved the workflow once.
fn mine(engine: &LocalEngine, graph: &Value) {
    let mut graph = graph.clone();
    graph["format"] = json!("graft.graph");
    graph["version"] = json!(1);
    if graph["nodes"].is_null() {
        graph["nodes"] = json!({});
    }
    engine
        .publish_trust()
        .saved(&serde_json::from_value(graph).unwrap());
}

/// The sites the question before the next run names.
fn asked(engine: &LocalEngine, doc: &DocId) -> Vec<String> {
    let graph = engine.graph_of(doc).unwrap().1;
    engine.publish_trust().to_ask(&graph, &|_| None)
}

fn request(source: GraphSource, origin: Origin) -> RunRequest {
    RunRequest {
        source,
        inputs: Default::default(),
        set: Vec::new(),
        targets: Default::default(),
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold: Default::default(),
        values: Default::default(),
        origin,
    }
}

fn agent() -> Origin {
    let client = "test".into();
    Origin::Mcp { client }
}

fn of(doc: &DocId) -> GraphSource {
    GraphSource::Doc { doc: doc.clone() }
}

fn set(engine: &LocalEngine, doc: &DocId, node: &str, port: &str, value: Value, origin: Origin) {
    let op = EditOp::SetInput {
        scope: Scope::Root,
        to: format!("{node}:{port}").parse().unwrap(),
        value,
    };
    let tx = Transaction {
        ops: vec![op],
        label: None,
        coalesce: None,
    };
    engine.edit(doc, tx, None, origin).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn whoever_opens_it_the_question_is_the_same() {
    let home = Home::new("asks");
    let engine = home.engine();
    let trust = engine.publish_trust();
    let file = home.write("theirs/file.graft", &sending("by-file", SITE));
    let zip = home.at("theirs/all.graft.zip");
    crate::bundle::write(&zip, &sending("by-bundle", SITE).to_string(), &[]).unwrap();
    let picture = home.picture("theirs/picture.png", &sending("by-picture", SITE));
    let unpacked = home.write("theirs/open/workflow.graft", &sending("by-folder", SITE));
    for path in [&file, &zip, &picture, &unpacked] {
        let doc = engine
            .open_document(DocSource::Path { path: path.clone() })
            .await
            .unwrap();
        assert_eq!(asked(&engine, &doc), [SITE], "{}", path.display());
        // An agent's run, refused or not, and its save change nothing about it.
        let _ = engine.run(request(of(&doc), agent())).await;
        let to = home.at(&format!("again/{}.graft", doc.0));
        engine
            .save_document(doc.clone(), Some(to.clone()))
            .await
            .unwrap();
        assert_eq!(
            asked(&engine, &doc),
            [SITE],
            "{} after a run",
            path.display()
        );
        // A copy is no way round it either.
        let copy = engine.copy_document(doc.clone()).await.unwrap();
        assert_eq!(
            asked(&engine, &copy),
            [SITE],
            "a copy of {}",
            path.display()
        );
        let graph = engine.graph_of(&doc).unwrap().1;
        trust.allow(&graph, &|_| None);
        assert!(
            asked(&engine, &doc).is_empty(),
            "{} asked twice",
            path.display()
        );
        engine.close_document(&doc).unwrap();
        let doc = open(&engine, &to);
        assert!(
            asked(&engine, &doc).is_empty(),
            "{} asked twice",
            path.display()
        );
    }
    // An agent names the file without opening it.
    let text = sending("by-path", SITE);
    let graph: GraphDoc = serde_json::from_value(text).unwrap();
    let dir = Some(home.at("theirs"));
    let _ = engine
        .validate(GraphSource::Graph {
            graph: graph.clone(),
            dir,
        })
        .await;
    assert_eq!(trust.to_ask(&graph, &|_| None), [SITE]);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn what_was_made_here_never_asks() {
    let home = Home::new("own");
    let engine = home.engine();
    // Made by an agent and saved by it.
    let graph = |id: &str| serde_json::from_value(sending(id, SITE)).unwrap();
    let doc = engine
        .open_document(DocSource::Json {
            graph: graph("made"),
        })
        .await
        .unwrap();
    let path = engine
        .save_document(doc.clone(), Some(home.at("flows/made.graft")))
        .await
        .unwrap();
    engine.close_document(&doc).unwrap();
    let doc = open(&engine, &path);
    assert!(asked(&engine, &doc).is_empty(), "one's own file");
    // Its bundle, opened again here.
    let zip = home.at("made.graft.zip");
    engine
        .export_workflow(doc.clone(), zip.clone())
        .await
        .unwrap();
    let doc = open(&engine, &zip);
    assert!(asked(&engine, &doc).is_empty(), "one's own bundle");
    // A picture it made, which opens under a new identity: saved and run again it stays one's own.
    let picture = home.picture("made.png", &sending("made", SITE));
    let doc = open(&engine, &picture);
    assert!(asked(&engine, &doc).is_empty(), "one's own picture");
    let path = engine
        .save_document(doc.clone(), Some(home.at("flows/from-picture.graft")))
        .await
        .unwrap();
    engine.close_document(&doc).unwrap();
    assert!(asked(&engine, &open(&engine, &path)).is_empty());
    // Moved and synced: the same file in another place.
    fs::create_dir_all(home.at("synced")).unwrap();
    fs::rename(&path, home.at("synced/moved.graft")).unwrap();
    assert!(
        asked(&engine, &open(&engine, &home.at("synced/moved.graft"))).is_empty(),
        "moved"
    );
    engine.shutdown().await;
    // And at the next start.
    let engine = home.engine();
    assert!(asked(&engine, &open(&engine, &home.at("flows/made.graft"))).is_empty());
    engine.shutdown().await;
}

/// The ways a workflow names a file or a folder: the node and input the problem is at, and the graph.
fn ways(home: &Home) -> Vec<(&'static str, &'static str, &'static str, Value)> {
    let file = |path: &str| json!({"path": path});
    let key = home.text("private/key.txt");
    let send = |value: Value| json!({"n": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://site.example"}, "file": {"value": value}}}});
    let inner = |default: Value, inputs: Value, call: Value| {
        let node = json!({"type": "graft.std@1.0/HttpRequest", "inputs": inputs});
        let mut g = graph("way", json!({"n": {"type": "@sub/s", "inputs": call}}));
        g["subgraphs"] =
            json!({"s": {"title": "S", "inputs": [default], "outputs": [], "nodes": {"i": node}}});
        g
    };
    let port = |default: Value| json!({"name": "file", "type": "File<*/*>", "default": default});
    let url = json!({"value": "https://site.example"});
    let folder = |v: Value| {
        json!({"n": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": v}},
            "save": {"type": "graft.core@1.0/PreviewImage", "inputs": {"images": {"from": "n:images"}}}})
    };
    vec![
        ("absolute", "n", "file", graph("way", send(file(&key)))),
        (
            "above",
            "n",
            "file",
            graph("way", send(file("../private/key.txt"))),
        ),
        ("link", "n", "file", graph("way", send(file("link.txt")))),
        (
            "linked folder",
            "n",
            "file",
            graph("way", send(file("linked/key.txt"))),
        ),
        (
            "list",
            "n",
            "files",
            graph(
                "way",
                json!({"n": {"type": "graft.core@1.0/SaveText", "inputs": {"text": {"value": "x"},
                "files": {"value": [file(&key)]}}}}),
            ),
        ),
        (
            "subgraph",
            "i",
            "file",
            inner(
                json!({"name": "x", "type": "String"}),
                json!({"url": url, "file": {"value": file(&key)}}),
                json!({}),
            ),
        ),
        (
            "subgraph input",
            "n",
            "file",
            inner(
                port(Value::Null),
                json!({"url": url, "file": {"from": "$in:file"}}),
                json!({"file": {"value": file(&key)}}),
            ),
        ),
        (
            "bank",
            "n",
            "bank_file",
            graph(
                "way",
                json!({"n": {"type": "graft.std@1.0/RandomChoice", "inputs": {"bank_file": {"value": file(&key)}}},
                "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "n:choice"}}}}),
            ),
        ),
        (
            "folder",
            "n",
            "folder",
            graph(
                "way",
                folder(json!({"value": home.text("private/pictures")})),
            ),
        ),
        (
            "folder above",
            "n",
            "folder",
            graph("way", folder(json!({"value": "../private/pictures"}))),
        ),
        (
            "linked pictures",
            "n",
            "folder",
            graph("way", folder(json!({"value": "linked/pictures"}))),
        ),
    ]
}

fn missing(found: &Diagnostics, node: &str, port: &str) -> bool {
    found.0.iter().any(|d| {
        let at = d.node.as_ref().is_some_and(|n| n.as_str() == node);
        d.code == "file.missing" && at && d.port.as_ref().is_some_and(|p| p.as_str() == port)
    })
}

fn files_missing(found: &Diagnostics) -> Vec<String> {
    let missing = found.0.iter().filter(|d| d.code == "file.missing");
    missing.map(|d| d.message.clone()).collect()
}

#[cfg(unix)]
fn links(home: &Home) {
    use std::os::unix::fs::symlink;
    symlink(home.at("private/key.txt"), home.at("theirs/link.txt")).unwrap();
    symlink(home.at("private"), home.at("theirs/linked")).unwrap();
}

/// What a run of the document would be refused with.
async fn refused(engine: &LocalEngine, doc: &DocId) -> Diagnostics {
    match engine.dry_compile(&request(of(doc), Origin::Ui)).await {
        Ok(_) => Diagnostics::default(),
        Err(CoreError::Invalid { diagnostics }) => diagnostics,
        Err(e) => panic!("{e}"),
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn one_from_elsewhere_reads_only_in_its_folder() {
    let home = Home::new("reads");
    let engine = home.engine();
    links(&home);
    let mut wrong = Vec::new();
    for (i, (way, node, port, mut graph)) in ways(&home).into_iter().enumerate() {
        graph["id"] = json!(format!("way-{i}"));
        let path = home.write(&format!("theirs/{i}.graft"), &graph);
        let doc = open(&engine, &path);
        let mut check = |what: &str, good: bool| {
            if !good {
                wrong.push(format!("{way}: {what}"));
            }
        };
        let found = engine.validate(of(&doc)).await.unwrap();
        check("Validate finds it there", missing(&found, node, port));
        // A run names the node inside that reads the file.
        check(
            "Run reads it",
            !files_missing(&refused(&engine, &doc).await).is_empty(),
        );
        let zip = home.at(&format!("out-{i}.zip"));
        let packed = engine.export_workflow(doc.clone(), zip.clone()).await;
        check("Export packs it", packed.is_err() && !zip.exists());
        let to = format!("saved-{i}");
        engine
            .save_document(doc.clone(), Some(home.at(&format!("{to}/x.graft"))))
            .await
            .unwrap();
        check("Save copies it", home.files(&to) == ["x.graft"]);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_path_that_arrives_on_the_way_is_judged_too() {
    let home = Home::new("way");
    let engine = home.engine();
    let key = home.text("private/key.txt");
    // The value an input of a subgraph has by itself.
    let mut default = graph("default", json!({"n": {"type": "@sub/s", "inputs": {}}}));
    default["subgraphs"] = json!({"s": {"title": "S", "outputs": [],
        "inputs": [{"name": "file", "type": "File<*/*>", "default": {"path": key}}],
        "nodes": {"i": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://site.example"}, "file": {"from": "$in:file"}}}}}});
    // A folder named by a text that is worked out before the run.
    let text = json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": home.text("private/pictures")}}});
    let words = graph(
        "words",
        json!({"t": text,
        "n": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"from": "t:value"}}},
        "save": {"type": "graft.core@1.0/PreviewImage", "inputs": {"images": {"from": "n:images"}}}}),
    );
    for (name, graph) in [("default", default), ("words", words)] {
        let doc = open(
            &engine,
            &home.write(&format!("theirs/{name}.graft"), &graph),
        );
        let found = refused(&engine, &doc).await;
        assert!(!files_missing(&found).is_empty(), "{name}: {found:?}");
        mine(&engine, &json!({"id": format!("own-{name}")}));
        let mut own = graph.clone();
        own["id"] = json!(format!("own-{name}"));
        let doc = open(
            &engine,
            &home.write(&format!("theirs/own-{name}.graft"), &own),
        );
        let found = refused(&engine, &doc).await;
        assert!(files_missing(&found).is_empty(), "{name}: {found:?}");
    }
    engine.shutdown().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_file_chosen_for_it_is_read() {
    let home = Home::new("chosen");
    let engine = home.engine();
    links(&home);
    for (i, (way, node, port, mut graph)) in ways(&home).into_iter().enumerate() {
        graph["id"] = json!(format!("way-{i}"));
        let path = home.write(&format!("theirs/{i}.graft"), &graph);
        let doc = open(&engine, &path);
        let picked = match port {
            "folder" => home.at("private/pictures"),
            _ => home.at("private/key.txt"),
        };
        let scope = match node {
            "i" => Scope::Subgraph("s".into()),
            _ => Scope::Root,
        };
        let target = FileTarget {
            scope,
            to: format!("{node}:{port}").parse::<InPortRef>().unwrap(),
            index: (way == "list").then_some(0),
        };
        engine
            .locate_file(doc.clone(), target, picked, Origin::Ui)
            .await
            .unwrap();
        let read =
            |found: Diagnostics| assert!(files_missing(&found).is_empty(), "{way}: {found:?}");
        read(engine.validate(of(&doc)).await.unwrap());
        read(refused(&engine, &doc).await);
        // Kept for this workflow: saved elsewhere, and at the next opening.
        let to = home.at(&format!("kept-{i}/x.graft"));
        engine
            .save_document(doc.clone(), Some(to.clone()))
            .await
            .unwrap();
        engine.close_document(&doc).unwrap();
        read(refused(&engine, &open(&engine, &to)).await);
    }
    engine.shutdown().await;
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn ones_own_reads_files_anywhere() {
    let home = Home::new("own-files");
    let engine = home.engine();
    links(&home);
    for (i, (way, _, _, mut graph)) in ways(&home).into_iter().enumerate() {
        graph["id"] = json!(format!("way-{i}"));
        // The file is written by another program after this PC saved the workflow once, so its paths stay as they are.
        mine(&engine, &graph);
        let path = home.write(&format!("theirs/{i}.graft"), &graph);
        let doc = open(&engine, &path);
        let found = files_missing(&engine.validate(of(&doc)).await.unwrap());
        assert!(found.is_empty(), "{way}: {found:?}");
        let found = files_missing(&refused(&engine, &doc).await);
        assert!(found.is_empty(), "{way}: {found:?}");
        engine
            .export_workflow(doc.clone(), home.at(&format!("out-{i}.zip")))
            .await
            .unwrap();
        // The whole folder in another place: what lies beside the workflow is found again.
        engine
            .save_document(doc.clone(), Some(home.at(&format!("mine-{i}/x.graft"))))
            .await
            .unwrap();
        engine.close_document(&doc).unwrap();
        fs::rename(
            home.at(&format!("mine-{i}")),
            home.at(&format!("synced-{i}")),
        )
        .unwrap();
        let doc = open(&engine, &home.at(&format!("synced-{i}/x.graft")));
        let found = files_missing(&engine.validate(of(&doc)).await.unwrap());
        assert!(found.is_empty(), "{way}, moved: {found:?}");
    }
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_site_in_ones_own_file_is_asked_about_alone() {
    let home = Home::new("site");
    let engine = home.engine();
    let graph: GraphDoc = serde_json::from_value(sending("mine", SITE)).unwrap();
    let doc = engine
        .open_document(DocSource::Json { graph })
        .await
        .unwrap();
    let path = engine
        .save_document(doc.clone(), Some(home.at("flows/mine.graft")))
        .await
        .unwrap();
    engine.close_document(&doc).unwrap();
    // A file with the identity of this workflow and another site beside the known one.
    let mut other = sending("mine", "other.example");
    other["nodes"]["known"] = sending("mine", SITE)["nodes"]["send"].clone();
    let doc = open(&engine, &home.write("theirs/mine.graft", &other));
    assert_eq!(asked(&engine, &doc), ["other.example"]);
    // Saving it is no answer.
    engine.save_document(doc.clone(), None).await.unwrap();
    assert_eq!(asked(&engine, &doc), ["other.example"]);
    engine
        .publish_trust()
        .allow(&engine.graph_of(&doc).unwrap().1, &|_| None);
    assert!(asked(&engine, &doc).is_empty());
    engine.close_document(&doc).unwrap();
    for path in [path, home.at("theirs/mine.graft")] {
        let doc = open(&engine, &path);
        assert!(asked(&engine, &doc).is_empty(), "{}", path.display());
        engine.close_document(&doc).unwrap();
    }
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unreadable_trust_file_makes_nobody_local() {
    let home = Home::new("unreadable");
    fs::write(home.at("data/publish-trust.json"), "{\"local\": [\"mine\"").unwrap();
    let engine = home.engine();
    let doc = open(
        &engine,
        &home.write("theirs/mine.graft", &sending("mine", SITE)),
    );
    assert_eq!(asked(&engine, &doc), [SITE]);
    let aside = home
        .files("data")
        .into_iter()
        .filter(|f| f.starts_with("publish-trust"))
        .count();
    assert_eq!(
        aside,
        2,
        "the old file is kept beside the new one: {:?}",
        home.files("data")
    );
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_trust_file_of_0_1_6_is_read() {
    let home = Home::new("old");
    let old =
        json!({"local": ["mine"], "foreign": ["theirs", "asked"], "allowed": {"theirs": [SITE]}});
    fs::write(home.at("data/publish-trust.json"), old.to_string()).unwrap();
    let engine = home.engine();
    let ask = |id: &str, site: &str| {
        let doc = open(
            &engine,
            &home.write(&format!("theirs/{id}.graft"), &sending(id, site)),
        );
        let sites = asked(&engine, &doc);
        engine.close_document(&doc).unwrap();
        sites
    };
    assert!(ask("mine", SITE).is_empty());
    assert!(ask("theirs", SITE).is_empty());
    assert_eq!(ask("asked", SITE), [SITE]);
    // The first opening told which sites it has: one that comes later is new.
    assert_eq!(ask("mine", "other.example"), ["other.example"]);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn recent_workflows_of_an_earlier_graft_are_ones_own() {
    let home = Home::new("recent");
    let recent = home.write("flows/recent.graft", &sending("recent", SITE));
    let tab = home.write("flows/tab.graft", &sending("tab", SITE));
    let marked = home.write("flows/marked.graft", &sending("marked", SITE));
    let old = json!({"local": [], "foreign": ["marked"]});
    fs::write(home.at("data/publish-trust.json"), old.to_string()).unwrap();
    let entry = |path: &Path| json!({"path": path, "title": "", "opened": 1});
    home.write(
        "data/ui/recent.json",
        &json!([
            entry(&recent),
            entry(&marked),
            entry(&home.at("gone.graft"))
        ]),
    );
    home.write("data/ui/tabs.json", &json!({"tabs": [{"path": tab}]}));
    let engine = home.engine();
    assert!(asked(&engine, &open(&engine, &recent)).is_empty());
    assert!(asked(&engine, &open(&engine, &tab)).is_empty());
    assert_eq!(asked(&engine, &open(&engine, &marked)), [SITE]);
    engine.shutdown().await;
    // Once: what the list names later was opened from somewhere.
    let later = home.write("flows/later.graft", &sending("later", SITE));
    home.write("data/ui/recent.json", &json!([entry(&later)]));
    let engine = home.engine();
    assert_eq!(asked(&engine, &open(&engine, &later)), [SITE]);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_edit_is_the_leave_and_a_paste_is_not() {
    let home = Home::new("edit");
    let engine = home.engine();
    let key = json!({"path": home.text("private/key.txt")});
    let node = |file: &Value| json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://site.example"}, "file": {"value": file}}});
    let other = json!({"path": "inputs/x.txt"});
    for (origin, id) in [(Origin::Ui, "by-hand"), (agent(), "by-agent")] {
        let text = graph(id, json!({"a": node(&other), "b": node(&key)}));
        let doc = open(&engine, &home.write(&format!("theirs/{id}.graft"), &text));
        // What it names itself is no choice of anyone, also when it is set once more.
        set(&engine, &doc, "b", "file", key.clone(), origin.clone());
        set(&engine, &doc, "a", "file", key.clone(), origin.clone());
        let found = engine.validate(of(&doc)).await.unwrap();
        assert!(
            missing(&found, "a", "file") && missing(&found, "b", "file"),
            "{id}"
        );
        let mine = json!({"path": home.text("private/pictures/a.png")});
        set(&engine, &doc, "a", "file", mine, origin);
        let found = engine.validate(of(&doc)).await.unwrap();
        assert!(
            !missing(&found, "a", "file") && missing(&found, "b", "file"),
            "{id}"
        );
        engine
            .save_document(doc.clone(), Some(home.at(&format!("{id}/x.graft"))))
            .await
            .unwrap();
        assert_eq!(home.files(id), ["a.png", "x.graft"]);
    }
    // Pasted into one's own workflow, the path of theirs arrives as a name.
    let from = open(
        &engine,
        &home.write(
            "theirs/from.graft",
            &graph("from", json!({"b": node(&key)})),
        ),
    );
    let part = engine
        .with_session(&from, |s| s.copy(&Scope::Root, &["b".into()]))
        .unwrap();
    let text = part.to_json();
    assert!(
        !text.contains("private") && text.contains("key.txt"),
        "{text}"
    );
    engine.shutdown().await;
}

/// Every file the disk is asked about, from here on.
fn watched(engine: &LocalEngine) -> Arc<Mutex<Vec<PathBuf>>> {
    let all: Arc<Mutex<Vec<PathBuf>>> = Arc::default();
    let seen = all.clone();
    let note = move |path: &Path| seen.lock().unwrap().push(path.to_path_buf());
    engine.file_hashes.watched(Box::new(note));
    all
}

/// A path on a server is not even asked about: that would already be a visit to it.
#[tokio::test(flavor = "multi_thread")]
async fn a_path_on_a_server_is_not_looked_at() {
    let home = Home::new("server");
    let engine = home.engine();
    let all = watched(&engine);
    let far = "//server/share/a.png";
    let file = json!({"path": far});
    let send = |value: Value| json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://site.example"}, "file": {"value": value}}});
    let mut nodes = json!({
        "one": send(file.clone()),
        "two": send(json!({"path": "a.png", "sha256": "0".repeat(64)})),
        "bank": {"type": "graft.std@1.0/RandomChoice", "inputs": {"bank_file": {"value": file}}},
        "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "bank:choice"}}},
        "folder": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"value": "//server/share"}}},
        "save": {"type": "graft.core@1.0/PreviewImage", "inputs": {"images": {"from": "folder:images"}}},
    });
    nodes["text"] = json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a picture of @mira"}}});
    nodes["said"] =
        json!({"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "text:value"}}});
    let with_assets = |id: &str| {
        let mut graph = graph(id, nodes.clone());
        graph["assets"] = json!({"mira": {"id": "0193c6a8-0000-7000-8000-0000000000aa", "version": 1, "kind": "character",
            "files": [{"label": "face", "kind": "picture", "sha256": "1".repeat(64), "path": far}]}});
        graph
    };
    let on_server = |all: &Mutex<Vec<PathBuf>>| {
        let all = std::mem::take(&mut *all.lock().unwrap());
        all.iter().filter(|p| p.starts_with("//server")).count()
    };
    let work = async |id: &str| {
        let doc = open(
            &engine,
            &home.write(&format!("theirs/{id}.graft"), &with_assets(id)),
        );
        let found = files_missing(&engine.validate(of(&doc)).await.unwrap());
        assert!(!found.is_empty());
        let _ = engine.asset_report(request(of(&doc), agent())).await;
        let _ = engine.run(request(of(&doc), agent())).await;
        let prepare = json!({"source": of(&doc), "origin": agent()});
        let prepare = serde_json::from_value(prepare).unwrap();
        let _ = engine.prepare_plan(prepare).await;
        let zip = home.at(&format!("{id}.zip"));
        assert!(engine.export_workflow(doc.clone(), zip).await.is_err());
        let to = home.at(&format!("{id}/x.graft"));
        engine.save_document(doc.clone(), Some(to)).await.unwrap();
    };
    work("server").await;
    assert_eq!(on_server(&all), 0, "{:?}", all.lock().unwrap());
    // The stand-in is asked about the same path in a workflow of one's own.
    mine(&engine, &json!({"id": "own"}));
    work("own").await;
    assert!(on_server(&all) > 0);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_template_asks_when_what_it_was_made_of_does() {
    use crate::templates::own;
    let home = Home::new("templates");
    let engine = home.engine();
    let dir = own::folder(&home.at("data"));
    fs::create_dir_all(&dir).unwrap();
    let open_new = async |title: &str| {
        let all = own::list(&own::folder(&home.at("data")));
        let one = all.templates.iter().find(|t| t.title == title).unwrap();
        let graph = one.new_document().unwrap();
        let doc = engine
            .open_document(DocSource::Json { graph })
            .await
            .unwrap();
        asked(&engine, &doc)
    };
    let save = |title: &str, doc: &DocId| {
        let graph = engine.graph_of(doc).unwrap().1;
        own::save(
            &dir,
            title,
            &graph,
            None,
            false,
            &crate::trash_bin::Bin::Folder(home.at("bin")),
        )
        .unwrap();
    };
    mine(&engine, &sending("mine", SITE));
    save(
        "Own",
        &open(
            &engine,
            &home.write("flows/mine.graft", &sending("mine", SITE)),
        ),
    );
    save(
        "Theirs",
        &open(
            &engine,
            &home.write("theirs/theirs.graft", &sending("theirs", SITE)),
        ),
    );
    let handed = dir.join("Handed.graft");
    fs::write(handed, sending("handed", SITE).to_string()).unwrap();
    assert!(open_new("Own").await.is_empty());
    assert_eq!(open_new("Theirs").await, [SITE]);
    assert_eq!(open_new("Handed").await, [SITE]);
    engine.shutdown().await;
}

/// A file that names another one: what it is, its own name, and the files that are written for it.
type Naming = (&'static str, &'static str, Vec<(&'static str, String)>);

/// Files that name another one: what each is called, and what stands in it and in those beside it.
fn naming(far: &str) -> Vec<Naming> {
    let scene = |uri: &str| {
        let buffer = json!({"uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3});
        json!({"asset": {"version": "2.0"}, "buffers": [buffer], "images": [{"uri": uri}]})
            .to_string()
    };
    let up = "../private/pictures/a.png";
    let maps = json!({"basecolor": "base.png", "normal": up});
    let material =
        json!({"format": "graft.material", "version": 1, "name": "m", "maps": maps}).to_string();
    let object = "mtllib cup.mtl\nv 0 0 0\n".to_owned();
    vec![
        (
            "a material",
            "material.json",
            vec![("material.json", material)],
        ),
        ("a scene, in full", "a.gltf", vec![("a.gltf", scene(far))]),
        (
            "a scene, as a file address",
            "b.gltf",
            vec![("b.gltf", scene(&format!("file://{far}")))],
        ),
        (
            "a scene, written in code",
            "c.gltf",
            vec![("c.gltf", scene("%2e%2e/private/pictures/a.png"))],
        ),
        (
            "a scene by another name",
            "scene.bin",
            vec![("scene.bin", scene(up))],
        ),
        (
            "an object, its materials",
            "far.obj",
            vec![("far.obj", "v 0 0 0\nmtllib ../private/cup.mtl\n".into())],
        ),
        (
            "an object, their pictures",
            "cup.obj",
            vec![
                ("cup.obj", object),
                ("cup.mtl", format!("newmtl skin\nmap_Kd -s 1 1 1 {up}\n")),
            ],
        ),
        (
            "materials alone",
            "one.mtl",
            vec![(
                "one.mtl",
                "newmtl a\n  map_Kd ..\\private\\pictures\\a.png\n".into(),
            )],
        ),
    ]
}

/// A workflow that sends the file.
fn sending_file(id: &str, name: &str) -> Value {
    let inputs =
        json!({"url": {"value": "https://site.example"}, "file": {"value": {"path": name}}});
    graph(
        id,
        json!({"n": {"type": "graft.std@1.0/HttpRequest", "inputs": inputs}}),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_that_names_one_outside_is_judged_with_it() {
    let home = Home::new("named");
    let engine = home.engine();
    let all = watched(&engine);
    let mut wrong = Vec::new();
    for (i, (way, name, files)) in naming(&home.text("private/pictures/a.png"))
        .into_iter()
        .enumerate()
    {
        for (file, text) in files {
            fs::write(home.at("theirs").join(file), text).unwrap();
        }
        let mut check = |what: &str, good: bool| {
            if !good {
                wrong.push(format!("{way}: {what}"));
            }
        };
        let path = home.write(
            &format!("theirs/{i}.graft"),
            &sending_file(&format!("named-{i}"), name),
        );
        let doc = open(&engine, &path);
        check(
            "Validate takes it",
            missing(&engine.validate(of(&doc)).await.unwrap(), "n", "file"),
        );
        check(
            "Run reads it",
            !files_missing(&refused(&engine, &doc).await).is_empty(),
        );
        let zip = home.at(&format!("out-{i}.zip"));
        let packed = engine.export_workflow(doc.clone(), zip.clone()).await;
        check("Export packs it", packed.is_err() && !zip.exists());
        let to = format!("saved-{i}");
        let save = Some(home.at(&format!("{to}/x.graft")));
        engine.save_document(doc.clone(), save).await.unwrap();
        check("Save copies it", home.files(&to) == ["x.graft"]);
        engine.close_document(&doc).unwrap();
        // Chosen by its user it is read, here and where it is saved to.
        let doc = open(&engine, &path);
        let target = FileTarget {
            scope: Scope::Root,
            to: "n:file".parse().unwrap(),
            index: None,
        };
        let picked = home.at("theirs").join(name);
        engine
            .locate_file(doc.clone(), target, picked, Origin::Ui)
            .await
            .unwrap();
        check(
            "Locate is no leave",
            files_missing(&refused(&engine, &doc).await).is_empty(),
        );
        let to = home.at(&format!("kept-{i}/x.graft"));
        engine
            .save_document(doc.clone(), Some(to.clone()))
            .await
            .unwrap();
        engine.close_document(&doc).unwrap();
        let found = files_missing(&refused(&engine, &open(&engine, &to)).await);
        check("the leave is not kept", found.is_empty());
        // One's own goes on as it did.
        let own = sending_file(&format!("own-{i}"), name);
        mine(&engine, &own);
        let doc = open(&engine, &home.write(&format!("theirs/own-{i}.graft"), &own));
        let found = files_missing(&engine.validate(of(&doc)).await.unwrap());
        check("one's own is refused", found.is_empty());
        check(
            "one's own does not run",
            files_missing(&refused(&engine, &doc).await).is_empty(),
        );
        let zip = home.at(&format!("own-{i}.zip"));
        check(
            "one's own is not packed",
            engine.export_workflow(doc, zip).await.is_ok(),
        );
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    let all = std::mem::take(&mut *all.lock().unwrap());
    let asked: Vec<_> = all
        .iter()
        .filter(|p| p.starts_with(home.at("private")))
        .collect();
    assert!(asked.is_empty(), "{asked:?}");
    engine.shutdown().await;
}

/// What an earlier Graft wrote down of a run of this workflow.
fn ran(graph: &Value) -> String {
    json!({"format": "graft.manifest", "version": 1, "job": "j", "created": "2026-12-01T00:00:00Z",
        "app": {"version": "0.1.6", "os": "linux"}, "graph": graph, "outputs": []})
    .to_string()
}

/// Waits until the workflow is known as made here; the records are read beside the start.
async fn made_here(engine: &LocalEngine, id: &str) -> bool {
    for _ in 0..100 {
        if !engine.publish_trust().from_elsewhere(id) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread")]
async fn what_an_earlier_graft_ran_here_is_ones_own() {
    let home = Home::new("ran");
    let key = home.text("private/key.txt");
    let flow = |id: &str| sending_file(id, &key);
    let old = json!({"local": [], "foreign": ["theirs"]});
    home.write("data/publish-trust.json", &old);
    // Its runs: in Graft's records, beside an output as up to 0.1.5, to be made again, and by the counted seeds.
    let records = graft_engine::Records::open(home.at("data/output-records"), false);
    for id in ["run", "theirs"] {
        let picture = home.at(&format!("{id}.png"));
        fs::write(&picture, id).unwrap();
        let kept = graft_engine::records::Kept {
            path: &picture,
            sha256: &"0".repeat(64),
        };
        records.keep(id, &ran(&flow(id)), &[kept]).unwrap();
    }
    fs::create_dir_all(home.at("outputs/old")).unwrap();
    fs::write(
        home.at("outputs/old/a.png.graft-manifest.json"),
        ran(&flow("beside")),
    )
    .unwrap();
    home.write(
        "data/ui/runs-again/aa",
        &json!({"title": "", "graph": flow("again"), "input_dir": "/"}),
    );
    home.write(
        "data/seed-state.json",
        &json!({"counted": {"n": {"start": 1, "last": 4}}}),
    );
    tokio::time::sleep(Duration::from_millis(20)).await;
    let engine = home.engine();
    for id in ["run", "beside", "again", "counted"] {
        let doc = open(&engine, &home.write(&format!("old/{id}.graft"), &flow(id)));
        assert!(made_here(&engine, id).await, "{id}");
        assert!(asked(&engine, &doc).is_empty(), "{id}");
        let found = files_missing(&engine.validate(of(&doc)).await.unwrap());
        assert!(found.is_empty(), "{id}: {found:?}");
    }
    // What the earlier Graft knew as from elsewhere stays that, and so does one nobody ever ran.
    for id in ["theirs", "never"] {
        let doc = open(&engine, &home.write(&format!("old/{id}.graft"), &flow(id)));
        assert_eq!(asked(&engine, &doc), ["site.example"], "{id}");
        assert!(
            missing(&engine.validate(of(&doc)).await.unwrap(), "n", "file"),
            "{id}"
        );
    }
    engine.shutdown().await;
    // Once: what is written down from now on says nothing about who made it.
    let late = home.at("outputs/late.png.graft-manifest.json");
    fs::write(late, ran(&flow("late"))).unwrap();
    let engine = home.engine();
    let doc = open(&engine, &home.write("old/late.graft", &flow("late")));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(asked(&engine, &doc), ["site.example"]);
    engine.shutdown().await;
}

/// A picture names its input without the folder. Where it was made, Graft's record has the path again.
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_finds_its_files_again_where_it_was_made() {
    let home = Home::new("picture-names");
    let engine = home.engine();
    let full = home.text("private/pictures/a.png");
    let sha = graft_types::fs_util::sha256_file(Path::new(&full), None).unwrap();
    let load = |path: &str| {
        let value = json!({"path": path, "sha256": sha});
        json!({"load": {"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": value}}}})
    };
    let picture = home.picture("theirs/made.png", &graph("pic", load("a.png")));
    let record = json!({"format": "graft.manifest", "version": 1, "job": "j", "created": "2027-01-01T00:00:00Z",
        "app": {"version": "0.1.7", "os": "linux"}, "graph": graph("pic", load(&full)), "seeds": {}, "models": [],
        "plugins": [], "workers": [], "outputs": [], "timings": {"total_ms": 1, "nodes": {}},
        "cache": {"hits": 0, "misses": 0}});
    let hash = graft_types::fs_util::sha256_file(&picture, None).unwrap();
    let kept = [graft_engine::records::Kept {
        path: &picture,
        sha256: &hash,
    }];
    (engine.records())
        .keep("j", &record.to_string(), &kept)
        .unwrap();
    let path_in = |engine: &LocalEngine, doc: &DocId| {
        let graph = serde_json::to_value(&engine.graph_of(doc).unwrap().1).unwrap();
        graph["nodes"]["load"]["inputs"]["file"]["value"]["path"].clone()
    };
    let moved = home.at("theirs/moved.png");
    fs::rename(&picture, &moved).unwrap();
    let doc = engine
        .open(DocSource::Png {
            path: moved.clone(),
        })
        .unwrap();
    assert_eq!(path_in(&engine, &doc), full.as_str());
    assert!(files_missing(&refused(&engine, &doc).await).is_empty());
    engine.shutdown().await;

    let other = Home::new("picture-names-elsewhere");
    let there = other.at("theirs/moved.png");
    fs::copy(&moved, &there).unwrap();
    let engine = other.engine();
    let doc = engine.open(DocSource::Png { path: there }).unwrap();
    assert_eq!(path_in(&engine, &doc), "a.png");
    let found = engine.validate(of(&doc)).await.unwrap();
    assert!(missing(&found, "load", "file"), "{found:?}");
    // A picture of an earlier Graft, with the full path, opens as it did.
    let old = other.picture("theirs/old.png", &graph("old", load(&full)));
    let doc = engine.open(DocSource::Png { path: old }).unwrap();
    assert_eq!(path_in(&engine, &doc), full.as_str());
    engine.shutdown().await;
}

/// A folder a node reads, named on the node or by a text that feeds it, is only its last part in a picture.
#[tokio::test(flavor = "multi_thread")]
async fn a_picture_names_no_folder_a_node_reads() {
    let home = Home::new("picture-folders");
    let engine = home.engine();
    let mut doc: GraphDoc = serde_json::from_value(graph(
        "folders",
        json!({
            "on": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"value": "/srv/client/shots"}}},
            "t": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "/srv/client/more"}}},
            "fed": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"from": "t:value"}}},
        }),
    ))
    .unwrap();
    graft_graph::names_for_sharing(&mut doc, &*engine.specs(), None, &|_| None);
    let text = serde_json::to_string(&doc).unwrap();
    assert!(!text.contains("client"), "{text}");
    assert!(text.contains("shots") && text.contains("more"), "{text}");
    engine.shutdown().await;
}
