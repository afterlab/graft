//! How often the disk is asked and written.

use super::*;
use crate::models::{RootLayout, declared::ASKED};
use graft_types::{DeclaredModel, PluginName};
use std::fs;

fn registry(name: &str, files: usize) -> (PathBuf, ModelRegistry) {
    let dir = std::env::temp_dir().join(format!("graft-work-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("models")).unwrap();
    for n in 0..files {
        fs::write(
            dir.join(format!("models/{n}.safetensors")),
            format!("model {n}"),
        )
        .unwrap();
    }
    let reg = open(&dir);
    reg.scan().unwrap();
    (dir, reg)
}

fn open(dir: &Path) -> ModelRegistry {
    let root = ModelRoot {
        path: dir.join("models"),
        layout: RootLayout::Flat,
        read_only: true,
    };
    ModelRegistry::open(vec![root], dir.join("index.json")).unwrap()
}

fn declared(n: usize) -> DeclaredEntry {
    let model: DeclaredModel = serde_json::from_value(serde_json::json!({
        "id": format!("m{n}"), "title": "M", "kind": "lora",
        "source": {"type": "hugging_face", "repo": "acme/m", "revision": "0123456"},
        "files": [{"path": format!("m{n}.safetensors"), "url": "https://example.invalid/m",
                   "sha256": format!("{n:064x}"), "size": 1_000_000 + n}]
    }))
    .expect("a declared model");
    let plugin: PluginName = serde_json::from_value(serde_json::json!("test.pack")).unwrap();
    DeclaredEntry::new(plugin, model)
}

#[test]
fn asking_what_is_installed_does_not_ask_the_disk_about_other_files() {
    let (dir, reg) = registry("asked", 1500);
    let before = ASKED.get();
    for n in 0..249 {
        assert!(reg.installed(&declared(n)).is_none());
    }
    assert_eq!(ASKED.get() - before, 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hashing_writes_the_index_now_and_then_and_loses_nothing() {
    let (dir, reg) = registry("writes", 500);
    let before = reg.inner.writes.load(Ordering::Relaxed);
    let since = Instant::now();
    let never = AtomicBool::new(false);
    assert_eq!(reg.hash_pending(2, &never, &|_| {}).hashed, 500);
    reg.close();
    let writes = reg.inner.writes.load(Ordering::Relaxed) - before;
    let most = 2 + since.elapsed().as_secs() as usize / 5;
    assert!(writes <= most, "{writes} writes");
    assert_eq!(open(&dir).scan().unwrap().pending_hash, 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn closing_writes_what_was_hashed_since_the_last_write() {
    let (dir, reg) = registry("close", 100);
    let never = AtomicBool::new(false);
    reg.hash_pending(1, &never, &|p| {
        if p.done == 60 {
            reg.close();
        }
    });
    let left = open(&dir).scan().unwrap().pending_hash;
    assert!(left <= 40, "{left} have to be read again");
    let _ = fs::remove_dir_all(&dir);
}
