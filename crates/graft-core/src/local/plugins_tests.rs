//! Plugins added and removed while the engine runs: who shares whose environment, and what the plugin list says.

use crate::{
    Config, LocalEngine,
    plugins::{PluginInfo, ReloadOptions},
};
use serde_json::json;
use std::path::{Path, PathBuf};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-plugins-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("packs")).unwrap();
        Self(dir)
    }

    fn start(&self) -> std::sync::Arc<LocalEngine> {
        let data_dir = self.0.join("data");
        let config = Config {
            outputs_dir: data_dir.join("outputs"),
            data_dir,
            plugin_dirs: vec![self.0.join("packs")],
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }

    /// A plugin of the group `torch` that needs and locks one version of torch.
    fn plugin(&self, name: &str, requires: &[&str], range: &str, locked: &str) {
        let dir = self.0.join("packs").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let requires: serde_json::Map<_, _> = requires
            .iter()
            .map(|r| (r.to_string(), json!("^0.1")))
            .collect();
        let manifest = json!({
            "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "", "sdk": ">=0.1, <0.2",
            "requires": requires, "nodes": [], "manifest_hash": "",
            "environment": {"kind": "python", "python": "3.13", "group": "torch"}
        });
        let lock = format!(
            "version = 1\n[[package]]\nname = \"x\"\nversion = \"0\"\nsource = {{ virtual = \".\" }}\ndependencies = [{{ name = \"torch\" }}]\n\
             [[package]]\nname = \"torch\"\nversion = \"{locked}\"\nsource = {{ registry = \"https://pypi.org/simple\" }}\n"
        );
        let write =
            |file: &str, text: String| std::fs::write(Path::new(&dir).join(file), text).unwrap();
        write("graft-plugin.json", manifest.to_string());
        write(
            "pyproject.toml",
            format!("[project]\nname = \"x\"\ndependencies = [\"torch{range}\"]\n"),
        );
        write("uv.lock", lock);
    }
}

fn info(engine: &LocalEngine, name: &str) -> PluginInfo {
    let infos = engine.plugin_infos();
    infos.into_iter().find(|p| p.name == name).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn plugins_added_while_graft_runs_join_the_plugin_they_require_or_say_why_not() {
    let home = Home::new("live");
    home.plugin("graft.core", &[], ">=2.9", "2.9.1");
    let engine = home.start();
    let env = |name: &str| info(&engine, name).environment.map(|e| e.id);
    let alone = env("graft.core").unwrap();
    let reload = || {
        engine.reload(ReloadOptions {
            regenerate: false,
            ..Default::default()
        })
    };

    home.plugin("acme.depth", &["graft.core"], ">=2.8", "2.8.0");
    home.plugin("acme.old", &["graft.core"], "<2.9", "2.8.0");
    home.plugin("acme.on_old", &["acme.old"], "", "2.8.0");
    let report = reload().await.unwrap();
    assert!(info(&engine, "acme.depth").active);
    assert_eq!(env("acme.depth"), env("graft.core"));
    assert_ne!(env("graft.core").unwrap(), alone);
    let said = "disabled: it needs torch <2.9, and Graft has torch 2.9.1.";
    let old = info(&engine, "acme.old");
    assert!(
        !old.active && old.issues.iter().any(|i| i.message.starts_with(said)),
        "{old:?}"
    );
    assert!(!info(&engine, "acme.on_old").active);
    assert!(report.issues.iter().any(|i| i.message.starts_with(said)));

    // Its author allows Graft's version: it is back, and the one that needs it.
    home.plugin("acme.old", &["graft.core"], "<3", "2.8.0");
    reload().await.unwrap();
    assert!(info(&engine, "acme.old").active && info(&engine, "acme.on_old").active);
    assert_eq!(env("acme.on_old"), env("graft.core"));

    // Without them Graft's own environment is the one it was.
    for name in ["acme.depth", "acme.old", "acme.on_old"] {
        std::fs::remove_dir_all(home.0.join("packs").join(name)).unwrap();
    }
    reload().await.unwrap();
    assert_eq!(env("graft.core").unwrap(), alone);
    engine.shutdown().await;
}

/// The same at a start, where the reason must be there before anyone asks.
#[test]
fn a_start_turns_off_what_cannot_run_beside_graft() {
    let home = Home::new("start");
    home.plugin("graft.core", &[], ">=2.9", "2.9.1");
    home.plugin("acme.old", &["graft.core"], "<2.9", "2.8.0");
    let engine = home.start();
    assert!(!info(&engine, "acme.old").active);
    assert_eq!(engine.environments().len(), 1);
    assert_eq!(engine.registry().disabled().len(), 1);
}
