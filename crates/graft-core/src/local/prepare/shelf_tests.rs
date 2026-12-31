//! The models on this PC with real files: who uses them, copies, and the way to the trash and back.

use super::*;
use crate::{InstalledModels, Kept, TrashModels, installed::beside};
use graft_registry::ModelRoot;
use std::collections::BTreeSet;

struct Shelf {
    home: Home,
    engine: Arc<LocalEngine>,
}

/// Two models with one part, a LoRA of the person's own with its notes, and a folder that is only read.
async fn shelf(name: &str) -> Shelf {
    let mut home = Home::new(name);
    let with_part = json!({"needs": ["codec"]});
    home.model("one", "diffusion_model", "net", 900, with_part.clone())
        .model("two", "diffusion_model", "net", 300, with_part)
        .model("codec", "vae", "net", 100, json!({}));
    home.pack(|m| {
        let card = |id: &str| json!({"id": id, "title": format!("Net {id}"), "maker": "Example Lab", "section": "video",
            "summary": "Tests", "versions": [{"label": "fp8", "models": [id]}]});
        m["cards"] = json!([card("one"), card("two")]);
    });
    let own = home.dir.join("data/models");
    let put = |path: PathBuf, body: Vec<u8>| {
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
        std::fs::write(path, body).expect("a file");
    };
    for (kind, id, len) in [
        ("diffusion_model", "one", 900),
        ("diffusion_model", "two", 300),
        ("vae", "codec", 100),
    ] {
        put(
            own.join(format!("{kind}/test.pack/{id}.safetensors")),
            weights(id, len),
        );
    }
    put(own.join("loras/mine.safetensors"), weights("mine", 40));
    put(own.join("loras/mine.json"), b"{}".to_vec());
    put(own.join("loras/mine.preview.png"), b"x".to_vec());
    put(
        home.dir.join("read/loras/copy.safetensors"),
        weights("mine", 40),
    );
    // The same name, another content.
    put(
        home.dir.join("read/other/mine.safetensors"),
        weights("else", 40),
    );
    let mut config = home.config();
    config.models.roots = vec![ModelRoot {
        path: home.dir.join("read"),
        layout: Default::default(),
        read_only: true,
    }];
    let engine = LocalEngine::start(config, false).expect("an engine");
    engine.use_trash_folder(home.dir.join("bin"));
    engine.scan_models().await.expect("a scan");
    let shelf = Shelf { home, engine };
    shelf.hashed().await;
    shelf
}

impl Shelf {
    async fn hashed(&self) {
        let until = Instant::now() + Duration::from_secs(30);
        while self.engine.models().hash_state().files_left > 0 {
            assert!(Instant::now() < until, "the files are not hashed");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn read(&self) -> InstalledModels {
        self.engine.installed_models().await.expect("the models")
    }

    async fn trash(&self, files: &[&Path], origin: Origin) -> crate::Result<crate::TrashReport> {
        let files = files.iter().map(|p| p.to_path_buf()).collect();
        let req = TrashModels {
            files,
            title: String::new(),
            origin,
        };
        EngineApi::trash_models(&*self.engine, req).await
    }
}

fn at(all: &InstalledModels, end: &str) -> usize {
    let mut files = all.files.iter();
    let found = files.position(|f| f.path.ends_with(end));
    found.unwrap_or_else(|| panic!("no {end} in {:?}", all.files))
}

fn saved(name: &str, model: &str) -> GraphDoc {
    let mut g = graph(json!({}));
    g.meta.title = name.into();
    let value = json!({"name": model, "kind": "diffusion_model"});
    let mut text = serde_json::to_value(&g).expect("a graph");
    text["nodes"]["n_load"]["inputs"]["file"] = json!({"value": value});
    GraphDoc::load(&text.to_string()).expect("a graph")
}

#[tokio::test(flavor = "multi_thread")]
async fn models_are_joined_to_their_cards_and_copies_are_found_by_content() {
    let s = shelf("shelf-join").await;
    let all = s.read().await;
    let titles: Vec<&str> = all.models.iter().map(|m| m.title.as_str()).collect();
    assert_eq!(titles, ["Net one", "Net two"]);
    let codec = at(&all, "codec.safetensors");
    assert_eq!(all.models[0].own, [at(&all, "one.safetensors")]);
    assert_eq!(
        (all.models[0].parts.as_slice(), all.shared(0)),
        ([codec].as_slice(), 1)
    );
    assert_eq!(all.models[0].versions, ["fp8"]);
    assert_eq!(all.files[codec].title, "The codec");
    // The two files called "mine" are not copies; "mine" and "copy" are.
    assert_eq!(all.same.len(), 1);
    let mut copies = vec![
        at(&all, "models/loras/mine.safetensors"),
        at(&all, "copy.safetensors"),
    ];
    copies.sort_by_key(|f| all.files[*f].path.clone());
    assert_eq!(all.same[0].files, copies);
    assert_eq!(all.bytes, all.files.iter().map(|f| f.bytes).sum::<u64>());
    s.engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_goes_to_the_trash_with_what_lies_beside_it_and_comes_back() {
    let s = shelf("shelf-trash").await;
    let all = s.read().await;
    let mine = all.files[at(&all, "models/loras/mine.safetensors")]
        .path
        .clone();
    let body = std::fs::read(&mine).expect("the file");
    let report = s.trash(&[&mine], Origin::Ui).await.expect("moved");
    let moved = report.moved.expect("something moved");
    assert_eq!((moved.title.as_str(), moved.files[0].len()), ("mine", 3));
    assert!(!mine.exists() && !mine.with_extension("json").exists());
    let after = s.read().await;
    assert_eq!(after.trash, [moved.clone()]);
    assert!(after.files.iter().all(|f| f.path != mine));
    // A new file of the same name is never written over.
    std::fs::write(&mine, b"new").expect("a file");
    EngineApi::restore_models(&*s.engine, moved.id.clone())
        .await
        .expect_err("in its place");
    std::fs::remove_file(&mine).expect("removed");
    EngineApi::restore_models(&*s.engine, moved.id.clone())
        .await
        .expect("restored");
    assert_eq!(std::fs::read(&mine).expect("the file"), body);
    assert!(mine.with_extension("preview.png").exists());
    let back = s.read().await;
    assert!(back.trash.is_empty() && back.files.iter().any(|f| f.path == mine));
    EngineApi::restore_models(&*s.engine, moved.id)
        .await
        .expect_err("it is back already");
    s.engine.shutdown().await;
}

/// Whoever asks: folders that are only read, ComfyUI's, and links.
#[tokio::test(flavor = "multi_thread")]
async fn what_graft_keeps_never_moves() {
    let s = shelf("shelf-kept").await;
    let own = s.home.dir.join("data/models");
    #[cfg(unix)]
    {
        let away = s.home.dir.join("away");
        std::fs::create_dir_all(&away).expect("a folder");
        std::fs::write(away.join("far.safetensors"), weights("far", 60)).expect("a file");
        std::os::unix::fs::symlink(
            away.join("far.safetensors"),
            own.join("loras/far.safetensors"),
        )
        .expect("a link");
        std::os::unix::fs::symlink(&away, own.join("linked")).expect("a link");
        s.engine.scan_models().await.expect("a scan");
        s.hashed().await;
        let all = s.read().await;
        for f in all
            .files
            .iter()
            .filter(|f| f.name.ends_with("far.safetensors"))
        {
            assert_eq!(f.kept, Some(Kept::Link), "{}", f.name);
            let stayed = s
                .trash(&[&f.path], Origin::Ui)
                .await
                .expect("an answer")
                .stayed;
            assert_eq!(stayed[0].why, Kept::Link.why());
        }
    }
    let all = s.read().await;
    let copy = all.files[at(&all, "copy.safetensors")].clone();
    assert_eq!(copy.kept, Some(Kept::ReadOnly));
    let report = s.trash(&[&copy.path], Origin::Ui).await.expect("an answer");
    assert!(report.moved.is_none() && copy.path.exists());
    assert_eq!(report.stayed[0].why, Kept::ReadOnly.why());
    // Graft's download folder is one of ComfyUI's: also what Graft may write to is left alone.
    std::fs::create_dir_all(own.join("checkpoints")).expect("a folder");
    std::fs::write(own.join("checkpoints/put_checkpoints_here"), b"").expect("a file");
    let all = s.read().await;
    let one = all.files[at(&all, "one.safetensors")].clone();
    assert_eq!(one.kept, Some(Kept::ComfyUi));
    let report = s.trash(&[&one.path], Origin::Ui).await.expect("an answer");
    assert!(report.moved.is_none() && one.path.exists());
    // The folder of a ComfyUI is told by its name too, whatever the list says.
    let theirs = ModelRoot {
        path: s.home.dir.join("ComfyUI/models"),
        layout: Default::default(),
        read_only: false,
    };
    assert_eq!(crate::local::folder_kept(&theirs), Some(Kept::ComfyUi));
    // A path outside the model folders is nothing to delete.
    let other = s.home.dir.join("data/network.toml");
    let report = s.trash(&[&other], Origin::Ui).await.expect("an answer");
    assert!(report.moved.is_none() && other.exists());
    s.engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_asks_the_person_first() {
    let s = shelf("shelf-agent").await;
    let mine = s.home.dir.join("data/models/loras/mine.safetensors");
    let events = s.engine.subscribe();
    let engine = s.engine.clone();
    let answers = tokio::spawn(async move {
        for yes in [false, true] {
            let req = loop {
                if let EngineEvent::ApprovalRequested { req } =
                    events.recv().await.expect("an event")
                {
                    break req;
                }
            };
            assert!(
                req.summary.starts_with("Move mine to the trash ("),
                "{}",
                req.summary
            );
            // The question is in the queue a moment after the event.
            let answer = || match yes {
                true => ApprovalDecision::Approved { remember: true },
                false => ApprovalDecision::Denied { reason: None },
            };
            while !engine.resolve_approval(&req.id, answer()) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(!engine.remembers(&req.kind), "each time anew");
        }
    });
    let agent = || Origin::Mcp {
        client: "test".into(),
    };
    s.trash(&[&mine], agent()).await.expect_err("denied");
    assert!(mine.exists());
    let report = s.trash(&[&mine], agent()).await.expect("allowed");
    assert!(report.moved.is_some() && !mine.exists());
    answers.await.expect("the answers");
    s.engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn workflows_and_runs_that_use_a_model_are_named() {
    let s = shelf("shelf-uses").await;
    let (engine, dir) = (&s.engine, s.home.dir.join("flows"));
    engine.set_workflows_folder(dir.clone());
    std::fs::create_dir_all(dir.join("films")).expect("a folder");
    let one = "diffusion_model/test.pack/one.safetensors";
    std::fs::write(
        dir.join("films/rain.graft"),
        saved("x", one).to_json_pretty(),
    )
    .expect("a file");
    std::fs::write(dir.join("snow.graft"), saved("y", one).to_json_pretty()).expect("a file");
    std::fs::write(
        dir.join("template.graft"),
        graph(json!({})).to_json_pretty(),
    )
    .expect("a file");
    let path = dir.join("snow.graft");
    engine
        .open_document(DocSource::Path { path })
        .await
        .expect("open");
    let all = s.read().await;
    let file = &all.files[at(&all, "one.safetensors")];
    let used: Vec<(&str, bool)> = file
        .used_by
        .iter()
        .map(|u| (u.title.as_str(), u.doc.is_some()))
        .collect();
    assert_eq!(
        used,
        [("y", true), ("rain", false)],
        "open ones first, each once"
    );
    assert!(all.files[at(&all, "two.safetensors")].used_by.is_empty());
    assert_eq!((file.last_used_ms, file.in_run), (None, false));

    // A run that waits for a web page, in a workflow that names the model.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("an address"));
    let run = saved("Run", "diffusion_model/test.pack/two.safetensors");
    let mut run = serde_json::to_value(&run).expect("a graph");
    run["nodes"].as_object_mut().expect("nodes").remove("n_out");
    run["nodes"]["n_send"] = json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url},
        "method": {"value": "GET"}, "body": {"value": "none"}, "path": {"value": "/x"}}});
    let request = json!({"source": {"kind": "graph", "graph": run}, "origin": Origin::Ui});
    let request = serde_json::from_value(request).expect("a request");
    let job = engine.run(request).await.expect("queued").remove(0);
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        let all = s.read().await;
        let two = &all.files[at(&all, "two.safetensors")];
        if two.in_run && two.last_used_ms.is_some() && all.hashing.held {
            break;
        }
        assert!(Instant::now() < until, "{two:?} {:?}", all.hashing);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    engine.cancel(job).await.expect("cancelled");
    drop(listener);
    loop {
        let all = s.read().await;
        if !all.hashing.held && !all.files[at(&all, "two.safetensors")].in_run {
            break;
        }
        assert!(Instant::now() < until, "still held");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    engine.shutdown().await;
    // The record is there after a restart.
    let log = std::fs::read_to_string(s.home.dir.join("data/model-use.json")).expect("the record");
    assert!(log.contains("two.safetensors") && !log.contains("one.safetensors"));
}

#[test]
fn what_lies_beside_a_model_is_only_what_is_known_to_belong_to_it() {
    let dir = std::env::temp_dir().join(format!("graft-beside-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let names = [
        "a.safetensors",
        "a.json",
        "a.civitai.info",
        "a.preview.webp",
        "a.txt",
        "ab.json",
        "b.safetensors",
        "b.ckpt",
        "b.json",
    ];
    for name in names {
        std::fs::write(dir.join(name), b"x").expect("a file");
    }
    let all: Vec<PathBuf> = ["a.safetensors", "b.safetensors", "b.ckpt"]
        .map(|n| dir.join(n))
        .to_vec();
    let of = |name: &str| -> BTreeSet<String> {
        let found = beside(&dir.join(name), &all).into_iter();
        found
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    };
    let want = ["a.civitai.info", "a.json", "a.preview.webp"].map(str::to_owned);
    assert_eq!(of("a.safetensors"), want.into());
    assert!(of("b.safetensors").is_empty(), "the notes are of both");
    std::fs::remove_dir_all(&dir).expect("removed");
}
