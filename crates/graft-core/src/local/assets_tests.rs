//! The library through `engine.assets()`, as every client sees it.

use super::*;
use crate::{AssetsExt, Config, CoreError, EngineApi};
use graft_types::{AssetEdit, AssetError, AssetKind, AssetQuery, FileInput, NewAsset};
use std::{fs, path::PathBuf, sync::Arc};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn home(name: &str) -> (Home, Arc<LocalEngine>) {
    let dir = std::env::temp_dir().join(format!("graft-assets-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    // The disk of a test machine may have less than Graft leaves free.
    engine.asset_library().set_keep_free(0);
    (Home(dir), engine)
}

fn block<T>(f: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(f)
}

fn text(h: &Home, name: &str) -> FileInput {
    let path = h.0.join(name);
    fs::write(&path, format!("the text of {name}")).unwrap();
    FileInput::path(path)
}

#[test]
fn an_asset_is_made_found_edited_and_taken_back() {
    let (h, engine) = home("calls");
    let events = engine.stream();
    block(async {
        let assets = engine.assets();
        let new = NewAsset {
            name: "mira".into(),
            kind: Some(AssetKind::Character),
            files: vec![text(&h, "intro.txt")],
            description: "a woman with a green raincoat".into(),
            ..NewAsset::default()
        };
        let made = assets.add(new.clone()).await.unwrap().asset;
        // The first one says that the library was read.
        loop {
            if let EngineEvent::AssetsChanged { ids } = events.recv().await.unwrap()
                && !ids.is_empty()
            {
                assert_eq!(ids, std::slice::from_ref(&made.id));
                break;
            }
        }
        let again = assets.add(new).await.unwrap_err();
        assert!(matches!(
            again,
            CoreError::Asset { problem: AssetError::NameTaken { free, .. } } if free == "mira_2"
        ));
        let edit = AssetEdit {
            name: Some("Mira old".into()),
            ..AssetEdit::default()
        };
        let renamed = assets.edit(made.id.clone(), made.rev, edit).await.unwrap();
        assert!(!renamed.new_version);
        assert_eq!(renamed.asset.name, "Mira_old");
        assert!(assets.find("mira").await.unwrap().is_none());
        assets.undo(vec![renamed.undo.unwrap()]).await.unwrap();
        assert_eq!(assets.find("@MIRA").await.unwrap().unwrap().id, made.id);
        let found = AssetQuery {
            text: "raincoat".into(),
            ..AssetQuery::default()
        };
        assert_eq!(assets.list(found).await.unwrap().total, 1);
        assets.delete(vec![made.id.clone()]).await.unwrap();
        assert!(assets.names().await.unwrap().is_empty());
        assets.restore(vec![made.id]).await.unwrap();
        assert_eq!(assets.names().await.unwrap()[0].labels, ["intro"]);
    });
}

#[test]
fn another_graft_on_the_same_folder_is_seen_without_asking() {
    let (h, engine) = home("watch");
    let events = engine.stream();
    let other = graft_assets::Library::new(graft_assets::Options {
        keep_free: 0,
        ..graft_assets::Options::new(h.0.join("data").join("assets"), h.0.join("thumbs"))
    });
    other.load();
    let new = NewAsset {
        name: "tom".into(),
        files: vec![text(&h, "tom.txt")],
        ..NewAsset::default()
    };
    let id = other.add(new).unwrap().asset.id;
    let seen = async {
        loop {
            if let EngineEvent::AssetsChanged { ids } = events.recv().await.unwrap()
                && ids.contains(&id)
            {
                break;
            }
        }
    };
    engine.handle().block_on(async {
        tokio::time::timeout(std::time::Duration::from_secs(30), seen)
            .await
            .expect("the change was not seen");
    });
    assert_eq!(engine.asset_library().find("Tom").unwrap().id, id);
}

#[test]
fn open_and_saved_workflows_that_use_an_asset_are_named() {
    let (h, engine) = home("uses");
    let id = AssetId::new(format!("as_{}", "0".repeat(32)));
    let graph = |title: &str, version: u32| {
        let mut g = serde_json::to_value(graft_graph::GraphDoc::new(title)).unwrap();
        g["assets"] = serde_json::json!({"mira": {"id": id, "version": version, "kind": "character", "files": []}});
        g.to_string()
    };
    let dir = engine.workflows_folder();
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("rain.graft"), graph("Untitled", 2)).unwrap();
    fs::write(dir.join("snow.graft"), graph("Untitled", 1)).unwrap();
    let path = dir.join("snow.graft");
    engine.open(crate::DocSource::Path { path }).unwrap();
    let uses = block(engine.assets().used_by(id.clone())).unwrap();
    let shown: Vec<_> = uses
        .iter()
        .map(|u| (u.title.as_str(), u.version, u.doc.is_some()))
        .collect();
    assert_eq!(shown, [("snow", 1, true), ("rain", 2, false)]);
    drop(h);
}

#[test]
fn an_asset_points_to_an_installed_lora_by_what_it_is() {
    let (h, engine) = home("lora");
    let header = serde_json::json!({
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight":
            {"dtype": "F32", "shape": [1, 2048], "data_offsets": [0, 8192]},
        "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_down.weight":
            {"dtype": "F32", "shape": [1, 1280], "data_offsets": [8192, 13312]},
    })
    .to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend([0; 13312]);
    let dir = h.0.join("data").join("models").join("loras").join("mine");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("Mira.safetensors"), &bytes).unwrap();
    engine.handle().block_on(engine.scan_models()).unwrap();
    // A Character card has the file name only.
    let lora = engine.asset_lora("mira.safetensors").unwrap();
    assert_eq!((lora.family.as_str(), lora.strength), ("sdxl", 1.0));
    let sha = graft_types::fs_util::sha256_file(&dir.join("Mira.safetensors"), None).unwrap();
    assert_eq!(lora.sha256.as_str(), sha);
    assert_eq!(engine.asset_lora(&lora.name), Some(lora));
    assert_eq!(engine.asset_lora("nobody.safetensors"), None);
}

#[test]
fn the_library_leaves_the_free_space_of_the_storage_setting() {
    let (h, engine) = home("reserve");
    let add = || {
        block(engine.assets().add(NewAsset {
            name: "mira".into(),
            files: vec![text(&h, "mira.txt")],
            ..NewAsset::default()
        }))
    };
    let leave = |keep_free| {
        let limits = crate::StorageLimits {
            keep_free,
            ..engine.storage_limits()
        };
        engine.handle().block_on(engine.set_storage_limits(limits));
    };
    leave(1 << 60);
    let refused = add().unwrap_err();
    assert!(
        matches!(
            refused,
            CoreError::Asset {
                problem: AssetError::NoRoom { .. }
            }
        ),
        "{refused}"
    );
    leave(0);
    add().unwrap();
}

/// Z-Image with this prompt; nothing of it is installed.
fn prompt(text: &str) -> graft_graph::GraphDoc {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/templates/zimage-turbo.graft"
    );
    let mut doc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    for node in doc["nodes"].as_object_mut().unwrap().values_mut() {
        if node["type"]
            .as_str()
            .unwrap()
            .ends_with("/TextEncodeZImage")
        {
            node["inputs"]["text"] = serde_json::json!({"value": text});
        }
    }
    serde_json::from_value(doc).unwrap()
}

fn set_text(text: &str) -> graft_graph::Transaction {
    let op =
        serde_json::json!({"op": "set_input", "scope": "root", "to": "n_pos:text", "value": text});
    graft_graph::Transaction {
        ops: vec![serde_json::from_value(op).unwrap()],
        label: None,
        coalesce: None,
    }
}

fn request(source: crate::GraphSource) -> crate::RunRequest {
    serde_json::from_value(serde_json::json!({"source": source, "origin": graft_graph::Origin::Ui}))
        .unwrap()
}

#[test]
fn a_name_is_bound_by_the_edit_that_writes_it_and_the_report_says_what_it_becomes() {
    let (h, engine) = home("names");
    block(async {
        let assets = engine.assets();
        let add = |name: &str| {
            let files = vec![FileInput::path(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../examples/input/mask.png"
            ))];
            let (name, description) = (name.to_owned(), "a woman with short grey hair".to_owned());
            assets.add(NewAsset {
                name,
                description,
                kind: Some(AssetKind::Character),
                files,
                ..NewAsset::default()
            })
        };
        let mira = add("mira").await.unwrap().asset.id;
        // What an old workflow writes stays text, whoever has an asset of that name.
        let doc = engine
            .open_document(crate::DocSource::Json {
                graph: prompt("mail ann@mira.example, @mira"),
            })
            .await
            .unwrap();
        let of = |doc: &DocId| crate::GraphSource::Doc { doc: doc.clone() };
        assert!(engine.graph_of(&doc).unwrap().1.assets.is_empty());
        assert_eq!(
            engine.asset_report(request(of(&doc))).await.unwrap(),
            Default::default()
        );

        engine
            .edit(&doc, set_text("@Mira walks"), None, graft_graph::Origin::Ui)
            .unwrap();
        let graph = engine.graph_of(&doc).unwrap().1;
        assert_eq!(graph.assets["mira"].id, mira);
        let report = engine.asset_report(request(of(&doc))).await.unwrap();
        assert_eq!(report.prompts[0].text, "@Mira walks");
        assert_eq!(report.prompts[0].sent, "a woman with short grey hair walks");

        // One undo step; a name that is gone from the text is gone from the file.
        engine
            .undo(doc.clone(), graft_graph::Origin::Ui)
            .await
            .unwrap();
        assert!(engine.graph_of(&doc).unwrap().1.assets.is_empty());
        engine
            .redo(doc.clone(), graft_graph::Origin::Ui)
            .await
            .unwrap();
        engine
            .edit(&doc, set_text("nobody"), None, graft_graph::Origin::Ui)
            .unwrap();
        let path = h.0.join("walk.graft");
        engine
            .save_document(doc.clone(), Some(path.clone()))
            .await
            .unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("mira"));

        // A value given for one run names assets too, and the workflow stays as it is.
        let mut once = request(of(&doc));
        once.set = vec![("n_pos:text".into(), serde_json::json!("@mira, given"))];
        let report = engine.asset_report(once).await.unwrap();
        assert_eq!(
            report.prompts[0].sent,
            "a woman with short grey hair, given"
        );
        let kept = serde_json::to_string(&engine.graph_of(&doc).unwrap().1).unwrap();
        assert!(kept.contains("nobody") && !kept.contains("given"));

        // Deleted for good: the workflow says so and does not run.
        engine
            .edit(&doc, set_text("@mira"), None, graft_graph::Origin::Ui)
            .unwrap();
        fs::remove_dir_all(h.0.join("data/assets/items")).unwrap();
        engine.asset_library().refresh().unwrap();
        let report = engine.asset_report(request(of(&doc))).await.unwrap();
        assert_eq!(report.prompts[0].names[0].notes[0].code, "asset.missing");
    });
}

#[test]
fn a_workflow_is_exported_with_its_assets_or_with_their_fingerprints() {
    let (h, engine) = home("export");
    let (_other, elsewhere) = home("export-elsewhere");
    block(async {
        let picture = FileInput::path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/input/mask.png"
        ));
        let new = NewAsset {
            name: "mira".into(),
            kind: Some(AssetKind::Character),
            files: vec![picture],
            called: "the woman".into(),
            description: "a woman with short grey hair".into(),
            ..NewAsset::default()
        };
        engine.assets().add(new).await.unwrap();
        let doc = engine
            .open_document(crate::DocSource::Json { graph: prompt("") })
            .await
            .unwrap();
        engine
            .edit(
                &doc,
                set_text("@mira walks, @mira stops"),
                None,
                graft_graph::Origin::Ui,
            )
            .unwrap();
        let export = |name: &str, assets| {
            let opts = crate::ExportOptions {
                assets,
                ..Default::default()
            };
            engine.export_workflow_with(doc.clone(), h.0.join(name), opts)
        };
        let refused = export("no.zip", None).await.unwrap_err().to_string();
        assert!(refused.contains("(@mira)"), "{refused}");

        // With them it runs on a PC that has none of them, with the same words.
        let report = export("with.zip", Some(true)).await.unwrap();
        assert!(
            report.files[1].path.starts_with("inputs/")
                && report.files[1].path.ends_with("/mira-mask.png"),
            "{report:?}"
        );
        let there = elsewhere
            .import_workflow(h.0.join("with.zip"), Some(h.0.join("there")))
            .await
            .unwrap();
        let source = crate::GraphSource::Doc { doc: there.clone() };
        let sent = elsewhere
            .asset_report(request(source.clone()))
            .await
            .unwrap()
            .prompts
            .remove(0);
        assert_eq!(
            sent.sent,
            "a woman with short grey hair walks, the woman stops"
        );
        assert!(sent.names[0].asset.from_workflow);
        // Saved in another folder it takes them along.
        elsewhere
            .save_document(there, Some(h.0.join("moved/walk.graft")))
            .await
            .unwrap();
        assert!(h.0.join("moved").join(&report.files[1].path).is_file());

        // One that is left out travels like that too, whatever the others do.
        let opts = crate::ExportOptions {
            assets: Some(true),
            leave_assets: vec!["mira".into()],
            ..Default::default()
        };
        let target = h.0.join("left");
        let report = engine.export_workflow_with(doc.clone(), target.clone(), opts);
        assert_eq!(report.await.unwrap().files.len(), 1);
        let written = std::fs::read_to_string(target.join("workflow.graft")).unwrap();
        assert!(!written.contains("short grey hair"), "{written}");

        // Without them nothing but the fingerprint travels, and the run says what is missing.
        let report = export("without", Some(false)).await.unwrap();
        assert_eq!(report.files.len(), 1);
        let text = fs::read_to_string(h.0.join("without/workflow.graft")).unwrap();
        assert!(
            !text.contains("grey hair")
                && !text.contains("the woman")
                && !text.contains("mask.png"),
            "{text}"
        );
        let there = elsewhere
            .import_workflow(h.0.join("without"), None)
            .await
            .unwrap();
        let sent = elsewhere
            .asset_report(request(crate::GraphSource::Doc { doc: there }))
            .await
            .unwrap();
        assert_eq!(sent.prompts[0].names[0].notes[0].code, "asset.missing");
    });
}

/// A run: the text of the asset is what is shown, the manifest says which asset it was, and its last use is written down.
#[test]
fn a_run_writes_down_what_it_used() {
    let (h, engine) = home("used");
    block(async {
        let assets = engine.assets();
        let add = |name: &str| {
            let new = NewAsset {
                name: name.into(),
                kind: Some(AssetKind::Text),
                files: vec![text(&h, "intro.txt")],
                ..NewAsset::default()
            };
            assets.add(new)
        };
        let intro = add("intro").await.unwrap().asset.id;
        let other = add("other").await.unwrap().asset.id;
        // The copies in the library are not read again for their fingerprint.
        let library = engine.asset_library();
        let file = library.get(&intro).unwrap().versions[0].files[0].clone();
        let FileState::Ready { path } = library.file_state(&file) else {
            panic!("the copy is there");
        };
        assert_eq!(library.known_hash(&path), Some(file.sha256.clone()));

        let table = |name: &str| serde_json::json!(library.bind(name).unwrap().1);
        let doc = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "t",
            "assets": {"intro": table("intro"), "other": table("other")},
            "nodes": {
                "n_asset": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "intro"}}},
                "n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "n_asset:text"}}}
            }
        });
        let graph = serde_json::from_value(doc).unwrap();
        let used = |id: &AssetId| library.get(id).unwrap().used;
        assert_eq!(used(&intro), None);
        let jobs = engine
            .run(request(crate::GraphSource::Graph { graph }))
            .await
            .unwrap();
        let end = engine.wait_job(&jobs[0]).await.unwrap();
        assert_eq!(
            end.outputs[0].text.as_deref(),
            Some("the text of intro.txt")
        );
        assert!(used(&intro).is_some() && used(&other).is_none());
        let manifest = fs::read_to_string(&end.outputs[0].manifest).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&manifest).unwrap();
        assert_eq!(manifest["assets"].as_array().unwrap().len(), 1);
        assert_eq!(manifest["assets"][0]["id"], intro.to_string());
        assert_eq!(
            manifest["assets"][0]["files"][0]["sha256"],
            file.sha256.to_string()
        );
    });
}
