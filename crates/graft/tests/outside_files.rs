//! `graft run <file>` reads what the workflow names without a question, and says what lies outside its folder.

use std::{
    path::PathBuf,
    process::{Command, Stdio},
};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Home {
    /// The exit code, what it printed and what it said on stderr.
    fn graft(&self, args: &[&str]) -> (i32, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_graft"))
            .args(args)
            .current_dir(&self.0)
            .env("GRAFT_DATA_DIR", self.0.join("d"))
            .env("GRAFT_OUTPUT_DIR", self.0.join("outputs"))
            .env("GRAFT_DEV_CONFIG", self.0.join("config.toml"))
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        (
            out.status.code().unwrap(),
            text(&out.stdout),
            text(&out.stderr),
        )
    }
}

#[test]
fn a_run_from_the_command_line_says_which_files_outside_it_reads() {
    let dir = std::env::temp_dir().join(format!("go{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("flows")).unwrap();
    let h = Home(std::fs::canonicalize(&dir).unwrap());
    std::fs::write(h.0.join("config.toml"), "").unwrap();
    let (near, far) = (h.0.join("flows/near.txt"), h.0.join("far.txt"));
    std::fs::write(&near, "from near").unwrap();
    std::fs::write(&far, "from far").unwrap();
    let load = |path: &str| serde_json::json!({"type": "graft.std@1.0/RandomChoice", "inputs": {"bank_file": {"value": {"path": path}}}});
    let show = |from: &str| serde_json::json!({"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": from}}});
    std::fs::write(
        h.0.join("flows/theirs.graft"),
        serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000f1",
            "nodes": {
                "n1": load("near.txt"), "n2": show("n1:choice"),
                "n3": load(far.to_str().unwrap()), "n4": show("n3:choice"),
            }
        })
        .to_string(),
    )
    .unwrap();
    let (code, out, err) = h.graft(&["run", "flows/theirs.graft", "--headless"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(
        out.contains("from near") && out.contains("from far"),
        "{out}"
    );
    let said = format!("reads outside the workflow's folder: {}", far.display());
    assert!(err.contains(&said), "{err}");
    assert!(!err.contains("near.txt"), "{err}");
    // The app opens the same file as one from elsewhere, and `validate` says what it will.
    let (_, out, err) = h.graft(&["validate", "flows/theirs.graft"]);
    assert!(
        out.contains("far.txt") && !out.contains("near.txt"),
        "{out}\n{err}"
    );
}
