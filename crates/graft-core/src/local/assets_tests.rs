//! The library through `engine.assets()`, as every client sees it.

use super::*;
use crate::{AssetsExt, Config, CoreError};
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
