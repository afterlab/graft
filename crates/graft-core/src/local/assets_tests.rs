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
    (Home(dir), LocalEngine::start(config, true).unwrap())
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
        assert!(matches!(
            events.recv().await.unwrap(),
            EngineEvent::AssetsChanged { ids } if ids == [made.id.clone()]
        ));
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
