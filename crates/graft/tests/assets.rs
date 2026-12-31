//! `graft assets …` on a library of its own: what it prints, what it asks and how it ends.

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Home {
    fn new(name: &str) -> Self {
        // Short: the engine's socket is in it, and a socket's path may have some 100 letters.
        let dir = std::env::temp_dir().join(format!("gs{name}{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.toml"), "").unwrap();
        Self(dir)
    }

    fn file(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).unwrap();
        name.to_owned()
    }

    /// The exit code, what it printed and what it said on stderr. Nobody is at the keyboard.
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
        let text = |b: &[u8]| String::from_utf8_lossy(b).trim_end().to_owned();
        (
            out.status.code().unwrap(),
            text(&out.stdout),
            text(&out.stderr),
        )
    }

    fn ok(&self, args: &[&str]) -> String {
        let (code, out, err) = self.graft(args);
        assert_eq!(code, 0, "{args:?}: {err}");
        out
    }
}

#[test]
fn a_library_from_the_command_line() {
    let h = Home::new("a");
    assert_eq!(h.ok(&["assets", "list"]), "no assets");
    let (story, more) = (
        h.file("story.txt", "She drives."),
        h.file("b.txt", "At night."),
    );
    let made = h.ok(&[
        "assets",
        "add",
        &story,
        "--name",
        "@mira",
        "--label",
        "life",
        "--kind",
        "character",
        "--description",
        "a driver",
        "--tag",
        "film",
    ]);
    assert_eq!(made, "made @mira  character  1 text  film  a driver");
    assert_eq!(
        h.ok(&["assets", "list", "driver", "--kind", "character"]),
        "@mira  character  1 text  film  a driver"
    );
    assert_eq!(h.ok(&["assets", "list", "--tag", "day"]), "no assets");
    let edited = h.ok(&[
        "assets",
        "edit",
        "mira",
        "--rename",
        "mira_holm",
        "--add",
        &more,
        "--label",
        "night",
        "--tag",
        "",
    ]);
    assert_eq!(edited, "@mira_holm  character  2 texts  a driver");
    let shown = h.ok(&["assets", "show", "Mira_Holm"]);
    for part in [
        "name         @mira_holm",
        "version      2 of 2",
        "life  ",
        "night  ",
    ] {
        assert!(shown.contains(part), "{part}: {shown}");
    }

    // As JSON, with where the files are.
    let json: serde_json::Value =
        serde_json::from_str(&h.ok(&["assets", "show", "mira_holm", "--json"])).unwrap();
    let file = json["files"][0]["state"]["path"].as_str().unwrap();
    assert_eq!(std::fs::read_to_string(file).unwrap(), "She drives.");
    let list: serde_json::Value =
        serde_json::from_str(&h.ok(&["assets", "list", "--json"])).unwrap();
    assert_eq!(
        (&list["total"], &list["assets"][0]["name"]),
        (&1.into(), &"mira_holm".into())
    );

    // What is lost is asked about; with nobody to answer nothing happens.
    for args in [
        &["assets", "edit", "mira_holm", "--remove", "night"][..],
        &[
            "assets",
            "edit",
            "mira_holm",
            "--add",
            &more,
            "--label",
            "life",
        ],
        &["assets", "delete", "mira_holm"],
    ] {
        let (code, _, err) = h.graft(args);
        assert_eq!(code, 3, "{err}");
        assert!(err.contains("nothing was changed"), "{err}");
    }
    assert_eq!(
        h.ok(&["assets", "edit", "mira_holm", "--remove", "night", "-y"]),
        "@mira_holm  character  1 text  a driver"
    );

    // To another computer.
    h.ok(&["assets", "export", "mira_holm", "-o", "out.assets.zip"]);
    let other = Home::new("b");
    let zip = h.0.join("out.assets.zip");
    let taken = other.ok(&["assets", "import", zip.to_str().unwrap()]);
    assert_eq!(
        taken,
        "@mira_holm  character  1 text  a driver\ntook in 1 asset"
    );

    assert_eq!(
        h.ok(&["assets", "delete", "mira_holm", "-y"]),
        "deleted @mira_holm; it waits 30 days in Deleted"
    );
    assert_eq!(h.ok(&["assets", "list"]), "no assets");
}

/// What names become is said by the check, and an export wants to know about their files.
#[test]
fn a_workflow_with_names_is_checked_and_exported() {
    let h = Home::new("n");
    let story = h.file("private story.txt", "She drives.");
    h.ok(&[
        "assets",
        "add",
        &story,
        "--name",
        "mira",
        "--label",
        "life",
        "--description",
        "a driver",
    ]);
    let shown: serde_json::Value =
        serde_json::from_str(&h.ok(&["assets", "show", "mira", "--json"])).unwrap();
    let (asset, now) = (&shown["asset"], &shown["asset"]["versions"][0]);
    let graph = serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "names", "meta": {"title": "Names"},
        "nodes": {
            "hers": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}},
            "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "hers:text"}}},
        },
        "assets": {"mira": {"id": asset["id"], "version": 1, "kind": asset["kind"], "files": [
            {"label": "life", "kind": "text", "sha256": now["files"][0]["sha256"]},
        ]}},
    });
    let graph = h.file("names.graft", &graph.to_string());
    assert_eq!(
        h.ok(&["validate", &graph]),
        "ok: no diagnostics\n@mira in hers: life (text)"
    );
    // For scripts it is the list of problems alone, as before.
    assert_eq!(h.ok(&["validate", &graph, "--json"]), "[]");

    // A run takes a name on the command line too.
    let mut empty: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(h.0.join(&graph)).unwrap()).unwrap();
    empty.as_object_mut().unwrap().remove("assets");
    empty["nodes"]["hers"]["inputs"] = serde_json::json!({});
    let empty = h.file("empty.graft", &empty.to_string());
    let ran = h.ok(&["run", &empty, "--json", "--set", "hers:asset=mira"]);
    assert!(ran.contains("She drives."), "{ran}");

    let (code, _, err) = h.graft(&["graph", "export", &graph, "no.zip"]);
    assert_eq!(code, 1);
    assert!(
        err.contains("uses @mira. --assets include") && err.contains("--assets leave-out"),
        "{err}"
    );
    assert!(!h.0.join("no.zip").exists());
    let without = h.ok(&[
        "graph",
        "export",
        &graph,
        "without",
        "--assets",
        "leave-out",
    ]);
    assert!(without.contains("0 input file(s)"), "{without}");
    let with = h.ok(&["graph", "export", &graph, "with", "--assets", "include"]);
    assert!(with.contains("1 input file(s)"), "{with}");
    let text = |dir: &str| std::fs::read_to_string(h.0.join(dir).join("workflow.graft")).unwrap();
    assert!(text("with").contains("a driver") && !text("without").contains("a driver"));
}

#[test]
fn a_mistake_is_said_and_has_its_exit_code() {
    let h = Home::new("c");
    let file = h.file("a.txt", "a");
    h.ok(&["assets", "add", &file, "--name", "mira"]);
    let gone = Path::new("gone.txt");
    for (args, code, says) in [
        (
            &["assets", "show", "mirra"][..],
            1,
            "no asset called @mirra; did you mean @mira?",
        ),
        (&["assets", "add", &file, "--name", "Mira"], 1, "Mira_2"),
        (
            &["assets", "add", &file, "--name", "x", "--kind", "plant"],
            4,
            "plant",
        ),
        (
            &[
                "assets", "add", &file, "--name", "x", "--label", "a", "--label", "b",
            ],
            4,
            "more --label",
        ),
        (
            &["assets", "add", gone.to_str().unwrap(), "--name", "x"],
            1,
            "gone.txt",
        ),
        (&["assets", "add", "--name", "x"], 4, "Usage"),
        (&["assets", "edit", "mira"], 4, "nothing to change"),
        (
            &["assets", "edit", "mira", "--remove", "z"],
            4,
            "has no file z; it has a",
        ),
    ] {
        let (got, out, err) = h.graft(args);
        assert_eq!(got, code, "{args:?}: {err}");
        assert!(err.contains(says) && out.is_empty(), "{args:?}: {err}");
    }
}
