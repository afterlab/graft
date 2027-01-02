use crate::*;
use graft_engine::{OutputKind, records::Kept};
use graft_graph::Origin;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-results-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        Self(dir)
    }

    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.0.join("data"),
            outputs_dir: self.0.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }

    /// A file a run of an earlier session saved, with its record.
    fn saved(&self, engine: &LocalEngine, job: &str, name: &str, manifest: Value) -> PathBuf {
        let path = self.0.join("outputs").join(name);
        std::fs::write(&path, name).unwrap();
        let sha = graft_types::fs_util::sha256_file(&path, None).unwrap();
        let kept = [Kept {
            path: &path,
            sha256: &sha,
        }];
        let records = engine.records();
        records.keep(job, &manifest.to_string(), &kept).unwrap();
        path
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The record of a run as 0.1.5 wrote it: without `values` and without the names of cached nodes.
fn record(job: &str, file: &str, source: &Path) -> Value {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "g", "meta": {"title": "Fox in snow"}, "nodes": {
        "words": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a red fox"}}},
        "join": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "words:value"}, "separator": {"value": "; "},
            "prompt": {"from": "words:value"}, "picture": {"value": {"path": source}}}},
        "save": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "join:value"}}},
        "other": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "not behind it"}}},
    }});
    json!({
        "format": "graft.manifest", "version": 1, "job": job, "created": "2027-01-01T00:00:00Z",
        "app": {"version": "0.1.5", "os": "linux"}, "graph": graph, "seeds": {"join": 7, "other": 8},
        "models": [{"name": "fox.safetensors", "kind": "checkpoint"}], "plugins": [], "workers": [],
        "outputs": [{"node": "save", "port": "text", "index": 2, "file": file, "sha256": ""}],
        "timings": {"total_ms": 1234, "nodes": {"join": 1000, "other": 5}}, "cache": {"hits": 0, "misses": 2},
    })
}

fn find(engine: &Arc<LocalEngine>, of: &[&str], details: bool) -> Result<Vec<FoundResult>> {
    let req = ResultFind {
        of: of.iter().map(|o| o.parse().unwrap()).collect(),
        details,
        origin: Origin::Ui,
    };
    engine.handle().block_on(engine.find_results(req))
}

fn run(engine: &Arc<LocalEngine>, text: &str, origin: Origin) -> JobId {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ab",
    "meta": {"title": "Words"}, "nodes": {
        "words": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": text}}},
        "one": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:value"}}},
        "two": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:value"}}},
    }});
    let request = RunRequest {
        source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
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
    };
    engine.handle().block_on(async {
        let job = engine.run(request).await.unwrap().remove(0);
        engine.wait_job(&job).await.unwrap();
        job
    })
}

#[test]
fn a_result_of_the_session_is_found_by_every_name() {
    let home = Home::new("session");
    let engine = home.engine();
    let none = find(&engine, &["output:1"], false).unwrap_err().to_string();
    assert!(none.contains("no result"), "{none}");
    let agent = Origin::Mcp {
        client: "helper".into(),
    };
    let first = run(&engine, "first", Origin::Ui);
    run(&engine, "second", agent);
    let text = |of: &[&str]| -> Vec<String> {
        let found = find(&engine, of, false).unwrap();
        found
            .iter()
            .map(|f| f.output.text.clone().unwrap())
            .collect()
    };
    assert_eq!(text(&["output:1", "output:3"]), ["second", "first"]);
    assert_eq!(text(&[&first.0]), ["first", "first"]);
    let of_node = format!("{}/two:text", first.0);
    let found = find(&engine, &[&of_node, "output:1"], false).unwrap();
    assert_eq!(found[0].output.node, "two");
    assert_eq!(found[0].of.to_string(), of_node);
    assert_eq!(
        (found[0].by.clone(), found[1].by.as_deref()),
        (None, Some("helper"))
    );
    let made = found[1].made.as_ref().unwrap();
    assert_eq!(made.workflow, "Words");
    assert!(made.settings.is_empty() && made.node_ms.is_empty());
    // By its path, also over another way to the same folder.
    let path = &found[0].output.path;
    let round = path
        .parent()
        .unwrap()
        .join("..")
        .join(path.parent().unwrap().file_name().unwrap());
    let round = round.join(path.file_name().unwrap());
    assert_eq!(
        text(&[path.to_str().unwrap(), round.to_str().unwrap()]),
        ["first"; 2]
    );
    // One wrong name refuses all.
    for (wrong, why) in [
        ("output:9", "output:1 to output:4"),
        ("jnobody", "jnobody"),
        (&format!("{}/words", first.0), "these nodes have: one, two"),
    ] {
        let said = find(&engine, &["output:1", wrong], false).unwrap_err();
        assert!(said.to_string().contains(why), "{said}");
    }
    // A preview that made room is told as gone, and what made it is still known.
    std::fs::remove_file(path).unwrap();
    let gone = find(&engine, &[&of_node], false).unwrap();
    assert!(gone[0].output.removed && gone[0].made.is_some());
}

#[test]
fn a_saved_output_of_an_earlier_session_says_what_made_it() {
    let home = Home::new("saved");
    let engine = home.engine();
    let source = home.saved(
        &engine,
        "j0",
        "source.png",
        record("j0", "source.png", Path::new("")),
    );
    let path = home.saved(&engine, "j1", "fox.png", record("j1", "fox.png", &source));
    let found = find(&engine, &[path.to_str().unwrap()], true).unwrap();
    let [one] = found.as_slice() else {
        panic!("{found:?}");
    };
    let o = &one.output;
    assert_eq!(
        (o.job.0.as_str(), o.node.as_str(), o.port.as_str(), o.index),
        ("j1", "save", "text", 2)
    );
    assert_eq!(
        (o.mime.as_str(), o.kind, o.bytes),
        ("image/png", OutputKind::Saved, 7)
    );
    assert!(o.manifest.is_file());
    let made = one.made.as_ref().unwrap();
    assert_eq!((made.workflow.as_str(), made.run_ms), ("Fox in snow", 1234));
    assert_eq!(made.prompts.len(), 1);
    assert_eq!(
        (made.prompts[0].node.as_str(), made.prompts[0].text.as_str()),
        ("words", "a red fox")
    );
    // Only what is behind it, and only what is not as it comes.
    assert_eq!(made.seeds.keys().collect::<Vec<_>>(), ["join"]);
    assert_eq!(made.node_ms.keys().collect::<Vec<_>>(), ["join"]);
    assert_eq!(made.settings["join:separator"], "; ");
    assert!(
        !made
            .settings
            .keys()
            .any(|k| k.starts_with("words") || k.starts_with("other"))
    );
    assert_eq!(made.models, ["fox.safetensors"]);
    assert_eq!(made.sources.len(), 1);
    assert_eq!(
        (
            made.sources[0].path.file_name(),
            made.sources[0].port.as_str()
        ),
        (source.file_name(), "picture")
    );
    // By its run, too, and by the node in it.
    for name in ["j1", "j1/save"] {
        assert_eq!(
            find(&engine, &[name], false).unwrap()[0].output.node,
            "save"
        );
    }
    // Renamed by the user: it is still the same.
    let moved = path.with_file_name("renamed.png");
    std::fs::rename(&path, &moved).unwrap();
    let found = find(&engine, &[moved.to_str().unwrap()], false).unwrap();
    assert_eq!(found[0].output.job.0, "j1");
}

#[test]
fn no_other_file_can_be_opened() {
    let home = Home::new("other");
    let engine = home.engine();
    let path = home.saved(
        &engine,
        "j1",
        "fox.png",
        record("j1", "fox.png", Path::new("")),
    );
    let outside = home.0.join("fox.png");
    std::fs::copy(&path, &outside).unwrap();
    let mine = home.0.join("outputs/mine.txt");
    std::fs::write(&mine, "not of Graft").unwrap();
    let over = home.0.join("outputs/../fox.png");
    let words = |p: &Path| {
        let said = find(&engine, &[p.to_str().unwrap()], false)
            .unwrap_err()
            .to_string();
        said.replace(p.to_str().unwrap(), "FILE")
    };
    let nothing = words(&home.0.join("nothing.png"));
    for path in [
        &outside,
        &mine,
        &over,
        &home.0.join("data/model-index.json"),
    ] {
        // Whether it is there is not told either.
        assert_eq!(words(path), nothing, "{}", path.display());
    }
}

#[test]
fn outputs_are_found_by_words_and_in_pages() {
    let home = Home::new("words");
    let engine = home.engine();
    for (i, name) in ["a.png", "b.png", "c.png"].iter().enumerate() {
        let job = format!("j{i}");
        let mut made = record(&job, name, Path::new(""));
        if i == 2 {
            made["graph"]["meta"]["title"] = json!("Sea");
        }
        let path = home.saved(&engine, &job, name, made);
        let at = std::time::SystemTime::now() - std::time::Duration::from_secs(60 - i as u64 * 10);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(at).unwrap();
    }
    let ask = |query: &str, offset, limit| {
        let q = OutputQuery {
            query: Some(query.into()),
            offset,
            limit,
            ..OutputQuery::default()
        };
        let page = engine.handle().block_on(engine.list_outputs(q)).unwrap();
        let name = |o: &ListedOutput| o.path.file_name().unwrap().to_str().unwrap().to_owned();
        (
            page.outputs.iter().map(name).collect::<Vec<_>>(),
            page.total,
        )
    };
    assert_eq!(
        ask("SNOW fox", 0, 50),
        (vec!["b.png".into(), "a.png".into()], 2)
    );
    assert_eq!(ask("fox a.png", 0, 50), (vec!["a.png".into()], 1));
    assert_eq!(ask("sea", 0, 50), (vec!["c.png".into()], 1));
    assert_eq!(ask("", 1, 1), (vec!["b.png".into()], 3));
    assert_eq!(ask("", 3, 5), (vec![], 3));
    assert_eq!(ask("wolf", 0, 50), (vec![], 0));
}

/// Graft keeps the details of the newest 200 runs at hand; those of the others are read from disk.
#[test]
fn a_result_by_its_path_reads_the_details_of_its_run_only() {
    let home = Home::new("by-path");
    let engine = home.engine();
    let first = run(&engine, "first", Origin::Ui);
    let graph = json!({"format": "graft.graph", "version": 1, "id": "many", "nodes": {
        "words": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "again"}}},
        "one": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:value"}}},
    }});
    let request = RunRequest {
        source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
        inputs: Default::default(),
        set: Vec::new(),
        targets: Default::default(),
        count: 230,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold: Default::default(),
        values: Default::default(),
        origin: Origin::Ui,
    };
    engine.handle().block_on(async {
        for job in engine.run(request).await.unwrap() {
            engine.wait_job(&job).await.unwrap();
        }
    });
    let path = find(&engine, &[&format!("{}/one:text", first.0)], false).unwrap()[0]
        .output
        .path
        .clone();
    let reads = |path: &Path| {
        super::READ.set(0);
        let found = engine.at_path(path).is_ok();
        (found, super::READ.get())
    };
    let (found, read) = reads(&path);
    assert!(found && read <= 1, "{read} read");
    assert_eq!(reads(&home.0.join("nothing.png")), (false, 0));
}
