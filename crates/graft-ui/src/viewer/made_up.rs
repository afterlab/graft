//! For tests: a clip of a made-up run, with what made it nowhere, in a details file, or in Graft's records alone.

use graft_engine::manifest::sidecar_path;
use graft_engine::records::{Kept, Records};
use serde_json::json;
use std::path::PathBuf;

pub(crate) struct Made {
    dir: PathBuf,
    pub film: PathBuf,
    pub records: Records,
    manifest: String,
}

impl Made {
    /// Nobody knows yet what made it.
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-made-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let film = dir.join("film.mp4");
        std::fs::write(&film, "film").unwrap();
        let prompt = json!({"type": "graft.core@1.0/EncodePrompt", "inputs": {"text": {"value": "a red kettle"}}});
        let manifest = json!({
            "format": "graft.manifest", "version": 1, "job": "j1", "created": "2026-12-30T10:00:00Z",
            "app": {"version": "0.1.5", "os": "linux"},
            "graph": {"format": "graft.graph", "version": 1, "id": "g", "nodes": {"n_1": prompt}},
            "seeds": {"n_1": 7}, "models": [], "plugins": [], "workers": [], "outputs": [],
            "timings": {"total_ms": 1, "nodes": {}}, "cache": {"hits": 0, "misses": 1}
        });
        let records = Records::open(dir.join("records"), false);
        Made { film, records, manifest: manifest.to_string(), dir }
    }

    /// As with the switch on, and as older versions left it.
    pub fn beside(&self) {
        std::fs::write(sidecar_path(&self.film), &self.manifest).unwrap();
    }

    /// As with the switch off.
    pub fn only_kept(&self) {
        let _ = std::fs::remove_file(sidecar_path(&self.film));
        let file = Kept { path: &self.film, sha256: "00" };
        self.records.keep("j1", &self.manifest, &[file]).unwrap();
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
