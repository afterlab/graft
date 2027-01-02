//! The workflow inside a picture names files without their folders; Graft's own record keeps them.

use crate::{
    CacheMode, JobId, JobSpec, JobStatus, StorageLimits,
    holding::tests::{Bench, own, plugin, spec as spec_of},
    png_meta,
    runtime::Runtime,
    storage::tests::{folder, node, plan, runtime},
};
use graft_types::{ConstValue, FileRef, NodeSpec, PortName};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn spec() -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Save", "version": "1.0", "title": "", "category": "t", "inputs": [], "output_node": true,
        "outputs": [{"name": "picture", "ty": "File<image/png>"}],
        "implementations": [{"worker": "rust", "entry": "t.shared"}]
    }))
    .unwrap()
}

fn save_node() -> &'static graft_std::RustNode {
    static NODE: std::sync::LazyLock<graft_std::RustNode> =
        std::sync::LazyLock::new(|| graft_std::RustNode {
            spec: spec(),
            run: |ctx, _| {
                let temp = ctx.temp_dir.expect("a session folder");
                let out = temp.ancestors().nth(3).unwrap().join("outputs");
                std::fs::create_dir_all(&out)?;
                let picture = out.join("p.png");
                let mut png = png::Encoder::new(std::fs::File::create(&picture)?, 1, 1);
                png.set_color(png::ColorType::Grayscale);
                let mut png = png.write_header().unwrap();
                png.write_image_data(&[7]).unwrap();
                png.finish().unwrap();
                let file = ConstValue::File(FileRef {
                    path: picture.to_string_lossy().into_owned(),
                    sha256: None,
                });
                Ok([(PortName::new("picture"), graft_std::RValue::Const(file))].into())
            },
            want: None,
        });
    &NODE
}

/// A workflow that was never saved: its files are named in full.
fn unsaved(dir: &Path) -> (Value, PathBuf, PathBuf) {
    let mine = dir.join("client-of-mine");
    std::fs::create_dir_all(&mine).unwrap();
    for name in ["face.png", "other.png", "woman.png"] {
        std::fs::write(mine.join(name), name).unwrap();
    }
    let full = |name: &str| mine.join(name).to_string_lossy().into_owned();
    let home = std::env::home_dir().expect("a home folder");
    let note = home.join("secret-project").join("notes");
    let doc = json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {
        "load": {"type": "t@1.0/Any", "inputs": {"image": {"value": {"path": full("face.png")}}}},
        "many": {"type": "t@1.0/Any", "inputs": {"images": {"value": [{"path": full("other.png")}]}}},
        "text": {"type": "t@1.0/Any", "inputs": {"value": {"value": note.to_string_lossy()}}},
    }, "assets": {"mira": {"id": "a1", "version": 1, "kind": "character", "files": [
        {"label": "front", "kind": "picture", "sha256": "ab".repeat(32), "path": full("woman.png")}
    ]}}});
    (doc, mine, note)
}

/// Runs the workflow once; the picture it saved.
async fn save(dir: &Path, doc: &Value, given: &Value) -> (Runtime, PathBuf) {
    let rt = runtime(
        dir,
        StorageLimits {
            keep_free: 0,
            ..StorageLimits::default()
        },
    );
    rt.set_rust_nodes(|entry| (entry == "t.shared").then(save_node));
    let mut made = plan(vec![node("save", spec(), "t.shared", Some(1))]);
    made.resolved = serde_json::from_value(doc.clone()).unwrap();
    let job = rt.enqueue(JobSpec {
        job: JobId::fresh(),
        title: String::new(),
        compile: Box::new(move || Ok(made)),
        priority: 0,
        cache: CacheMode::Use,
        input_dir: None,
        outputs_dir: None,
        batch: None,
        doc: None,
        files: Vec::new(),
        holding: Default::default(),
        by: None,
        values: [("load:image".to_owned(), given.clone())].into(),
        shown: Default::default(),
    });
    let end = rt.wait(&job).await.unwrap();
    assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
    let picture = end.outputs[0].path.clone();
    (rt, picture)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_picture_names_files_without_their_folders() {
    let dir = folder("shared");
    let (doc, mine, note) = unsaved(&dir);
    let given = doc["nodes"]["load"]["inputs"]["image"]["value"].clone();
    let (_rt, picture) = save(&dir, &doc, &given).await;
    let chunks = png_meta::read_text_chunks(&picture).unwrap();
    for key in ["graft.graph", "graft.manifest"] {
        let text = &chunks[key];
        for folder in [&mine, &note] {
            let folder = folder.parent().unwrap().file_name().unwrap();
            let folder = folder.to_str().unwrap();
            assert!(!text.contains(folder), "{key} names a folder: {text}");
        }
        assert!(!text.contains("client-of-mine"), "{key}: {text}");
    }
    let graph: Value = serde_json::from_str(&chunks["graft.graph"]).unwrap();
    let face = &graph["nodes"]["load"]["inputs"]["image"]["value"];
    assert_eq!(face["path"], "face.png");
    let sha = graft_types::fs_util::sha256_file(&mine.join("face.png"), None).unwrap();
    assert_eq!(face["sha256"], sha.as_str());
    let other = &graph["nodes"]["many"]["inputs"]["images"]["value"][0];
    assert_eq!(other["path"], "other.png");
    assert_eq!(graph["nodes"]["text"]["inputs"]["value"]["value"], "notes");
}

/// A worker writes files that carry the workflow too (video, WebP, JPEG): it is given the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_worker_is_given_no_folder_to_write_into_a_file() {
    let words = json!({"inputs": [{"name": "value", "ty": "String"}]});
    let words = plugin("acme.n", vec![spec_of("Note", words)]);
    let bench = Bench::new("sink", vec![own(), words]);
    let home = std::env::home_dir().expect("a home folder");
    let note = home.join("secret-project").join("notes");
    let doc = json!({"format": "graft.graph", "version": 1, "id": "g", "nodes": {
        "note": {"type": "acme.n@1.0/Note", "inputs": {"value": {"value": note.to_string_lossy()}}},
        "save": {"type": "acme.t@1.0/Save", "inputs": {}},
    }});
    bench.run(&doc, Default::default()).await;
    let ran = crate::lock(&bench.ran);
    let sink = ran[0].sink.as_ref().expect("an output node");
    for text in [&sink.graph_json, &sink.manifest_json] {
        assert!(!text.contains("secret-project"), "{text}");
        assert!(text.contains("\"notes\""), "{text}");
    }
}
