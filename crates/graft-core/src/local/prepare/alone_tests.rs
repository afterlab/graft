//! Models downloaded without a workflow, and one file wanted from several places.

use super::*;
use crate::{
    DownloadRequest, DownloadWhat, ModelDownloadRequest,
    sources::{Host, ResolvedFile, ResolvedModel},
};

const PART: usize = 2 << 20;

fn declared(id: &str) -> DownloadRequest {
    let what = DownloadWhat::Declared {
        plugin: "test.pack".into(),
        model: id.into(),
    };
    DownloadRequest::new(format!("The {id}"), what)
}

/// A file of the server as a link says it: with its hash, or as a plain web link.
fn link(home: &Home, name: &str, hashed: bool) -> ResolvedModel {
    let body = lock(&home.files.files)[name].clone();
    let url = std::fs::read_to_string(home.dir.join("data/network.toml")).expect("settings");
    let url = url.split('"').nth(1).expect("the server");
    ResolvedModel {
        key: format!("web:{name}"),
        title: name.to_owned(),
        host: Host::Web,
        source: "example.com".into(),
        page: None,
        license: None,
        gated: false,
        files: vec![ResolvedFile {
            name: name.to_owned(),
            folder: "loras".into(),
            size: body.len() as u64,
            sha256: hashed.then(|| graft_types::fs_util::hex(&Sha256::digest(&body))),
            url: format!("{url}/{name}"),
            origin: None,
        }],
    }
}

fn big(home: &mut Home) {
    home.model("net", "diffusion_model", "net", 3 << 20, json!({}));
    home.files.hold("net.safetensors", PART);
}

fn now(engine: &LocalEngine, id: &str) -> Preparation {
    engine.preparation(id).expect("it is in the list")
}

async fn half(engine: &LocalEngine, id: &str) {
    until("half of it", || {
        (now(engine, id).done_bytes >= 1 << 20).then_some(())
    })
    .await;
}

async fn settled(engine: &LocalEngine, id: &str) -> Preparation {
    until("the file is let go", || {
        Some(now(engine, id)).filter(|p| !p.stopping)
    })
    .await
}

fn starts(home: &Home, name: &str) -> Vec<usize> {
    let asked = lock(&home.files.asked);
    let of = asked.iter().filter(|(n, _)| n == name);
    of.map(|(_, at)| *at).collect()
}

fn part(home: &Home) -> PathBuf {
    home.dir
        .join("data/models/diffusion_model/test.pack/.net.safetensors.download/file.part")
}

/// The library and a workflow want one file: the server is asked once, both show it, and pausing or cancelling one
/// leaves the other what it waits for.
#[tokio::test(flavor = "multi_thread")]
async fn two_places_that_want_one_file_share_its_download() {
    let mut home = Home::new("share");
    big(&mut home);
    home.model("decoder", "vae", "net", 300, json!({}));
    let engine = home.engine().await;
    let doc = opened(&engine, graph(json!({})));
    let flow = engine.prepare(clicked(&doc)).await.expect("it begins");
    let alone = engine.start_download(declared("net")).expect("it begins");
    assert_ne!(flow.id, alone.id);
    half(&engine, &flow.id).await;
    half(&engine, &alone.id).await;
    // Asked for once more, it is the same one.
    let again = engine.start_download(declared("net")).expect("the same");
    assert_eq!(again.id, alone.id);

    engine
        .control_preparation(&flow.id, PrepareAction::Pause)
        .expect("pause");
    settled(&engine, &flow.id).await;
    assert_eq!(now(&engine, &alone.id).state, PrepareState::Downloading);
    engine
        .control_preparation(&flow.id, PrepareAction::Cancel)
        .expect("cancel");
    let gone = settled(&engine, &flow.id).await;
    assert_eq!(gone.removed_bytes, 0, "the other one still wants it");
    assert!(part(&home).is_file());
    home.files.release();
    assert_eq!(over(&engine, &alone.id).await.state, PrepareState::Done);
    assert!(home.installed("net"));
    assert_eq!(starts(&home, "net.safetensors"), [0]);
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn pause_resume_and_cancel_say_what_is_on_the_disk() {
    let mut home = Home::new("alone");
    big(&mut home);
    let engine = home.engine().await;
    let plan = engine.plan_download(&declared("net")).expect("a plan");
    assert_eq!(plan.downloads.len(), 1);
    assert!(plan.free_bytes.is_some() && plan.download_bytes > 3 << 20);
    let p = engine.start_download(declared("net")).expect("it begins");
    half(&engine, &p.id).await;
    let paused = engine
        .control_preparation(&p.id, PrepareAction::Pause)
        .expect("pause");
    assert_eq!(paused.state, PrepareState::Paused);
    home.files.release();
    let here = settled(&engine, &p.id).await.done_bytes;
    assert_eq!(here, part(&home).metadata().expect("the part").len());
    // What is left is what is asked for the next time.
    let left = engine.plan_download(&declared("net")).expect("a plan");
    assert_eq!(left.download_bytes + here, plan.download_bytes);

    home.files.hold("net.safetensors", PART + (1 << 19));
    engine
        .control_preparation(&p.id, PrepareAction::Resume)
        .expect("resume");
    until("the rest is asked for", || {
        (starts(&home, "net.safetensors").len() == 2).then_some(())
    })
    .await;
    assert_eq!(starts(&home, "net.safetensors")[1] as u64, here);
    engine
        .control_preparation(&p.id, PrepareAction::Cancel)
        .expect("cancel");
    home.files.release();
    let gone = settled(&engine, &p.id).await;
    assert!(gone.removed_bytes >= here, "{gone:?}");
    assert!(!part(&home).exists() && !home.installed("net"));
    engine.shutdown().await;
}

/// Closed in the middle, a link goes on where it was; a finished one is still in the list, until it is cleared.
#[tokio::test(flavor = "multi_thread")]
async fn a_link_goes_on_after_a_restart_and_the_finished_stay_in_the_list() {
    let mut home = Home::new("link");
    big(&mut home);
    home.model("small", "lora", "net", 60, json!({}));
    home.pack(|m| m["models"] = json!([]));
    let engine = home.engine().await;
    let ask = |name: &str| DownloadRequest::new(name, DownloadWhat::Link(link(&home, name, true)));
    let small = engine
        .start_download(ask("small.safetensors"))
        .expect("it begins");
    assert_eq!(over(&engine, &small.id).await.state, PrepareState::Done);
    let p = engine
        .start_download(ask("net.safetensors"))
        .expect("it begins");
    half(&engine, &p.id).await;
    let closing = engine.clone();
    let closed = tokio::spawn(async move { closing.shutdown().await });
    home.files.release();
    closed.await.expect("closed");
    drop(engine);

    let engine = home.engine().await;
    let titles: Vec<String> = (engine.preparations().into_iter())
        .map(|p| p.title)
        .collect();
    assert_eq!(titles, ["small.safetensors", "net.safetensors"]);
    let done = over(&engine, &p.id).await;
    assert_eq!(done.state, PrepareState::Done, "{done:?}");
    assert!(done.ended_ms.is_some() && done.problems.is_empty());
    let from = starts(&home, "net.safetensors");
    assert!(from.len() == 2 && from[1] >= 1 << 20, "{from:?}");
    let file = home.dir.join("data/models/loras/net.safetensors");
    assert_eq!(
        std::fs::read(file).expect("the file"),
        lock(&home.files.files)["net.safetensors"]
    );
    engine.clear_downloads();
    assert!(engine.preparations().is_empty());
    engine.shutdown().await;
}

/// One download that cannot be read does not take the others with it, and the list says once which one is lost.
#[tokio::test(flavor = "multi_thread")]
async fn an_unreadable_download_leaves_the_others_and_is_named() {
    let mut home = Home::new("unread");
    home.model("small", "lora", "net", 60, json!({}));
    home.pack(|m| m["models"] = json!([]));
    let engine = home.engine().await;
    let what = DownloadWhat::Link(link(&home, "small.safetensors", true));
    let p = engine
        .start_download(DownloadRequest::new("small", what))
        .expect("it begins");
    over(&engine, &p.id).await;
    engine.shutdown().await;
    drop(engine);
    let list = home.dir.join("data/prepare.json");
    let text = std::fs::read(&list).expect("the list");
    let mut kept: serde_json::Value = serde_json::from_slice(&text).expect("a list");
    let mut strange = kept[0].clone();
    strange["shown"]["title"] = json!("Of tomorrow");
    strange["shown"]["state"] = json!("dreaming");
    kept.as_array_mut().expect("a list").insert(0, strange);
    std::fs::write(&list, kept.to_string()).expect("the list");

    let titles = |engine: &LocalEngine| -> Vec<(String, bool)> {
        let all = engine.preparations().into_iter();
        all.map(|p| (p.title, p.problems.is_empty())).collect()
    };
    let engine = home.engine().await;
    let small = ("small".to_owned(), true);
    assert_eq!(
        titles(&engine),
        [("Of tomorrow".to_owned(), false), small.clone()]
    );
    let copy = std::fs::read_to_string(home.dir.join("data/prepare.unread.json"));
    assert!(copy.expect("a copy").contains("dreaming"));
    engine.shutdown().await;
    drop(engine);
    // A file that is no list at all is said too, and nothing stops the start.
    let engine = home.engine().await;
    assert_eq!(titles(&engine), [small]);
    engine.shutdown().await;
    drop(engine);
    std::fs::write(&list, "[{").expect("the list");
    let engine = home.engine().await;
    assert_eq!(titles(&engine), [("Earlier downloads".to_owned(), false)]);
    engine.shutdown().await;
}

/// A list written before 0.1.5 has no times: such a download shows none, and not the time of the start.
#[tokio::test(flavor = "multi_thread")]
async fn a_download_that_ended_before_times_were_kept_has_none() {
    let mut home = Home::new("untimed");
    home.model("small", "lora", "net", 60, json!({}));
    home.pack(|m| m["models"] = json!([]));
    let engine = home.engine().await;
    let what = DownloadWhat::Link(link(&home, "small.safetensors", true));
    let p = engine
        .start_download(DownloadRequest::new("small", what))
        .expect("it begins");
    assert!(over(&engine, &p.id).await.ended_ms.is_some());
    engine.shutdown().await;
    drop(engine);
    let list = home.dir.join("data/prepare.json");
    let text = std::fs::read(&list).expect("the list");
    let mut kept: serde_json::Value = serde_json::from_slice(&text).expect("a list");
    let shown = kept[0]["shown"].as_object_mut().expect("a download");
    shown.remove("ended_ms").expect("its time");
    std::fs::write(&list, kept.to_string()).expect("the list");

    let engine = home.engine().await;
    assert_eq!(engine.preparations()[0].ended_ms, None);
    // Nor does a later change of it bring one.
    let again = engine.change(&p.id, true, |_| {}).expect("it is there");
    assert_eq!((again.state, again.ended_ms), (PrepareState::Done, None));
    engine.shutdown().await;
}

/// A file in the right place with the right size and another content, and one that ends early.
#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_or_cut_file_is_not_installed_and_is_replaced() {
    let mut home = Home::new("wrong");
    two_files(&mut home);
    let whole = lock(&home.files.files)["net.safetensors"].clone();
    let mut wrong = whole.clone();
    *wrong.last_mut().expect("a byte") ^= 1;
    let place = home.dir.join("data/models").join(FILE);
    let cut = home.dir.join("data/models").join(VAE);
    for (path, body) in [(&place, &wrong[..]), (&cut, &whole[..200])] {
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("the folder");
        std::fs::write(path, body).expect("a file");
    }
    let engine = home.engine().await;
    engine.scan_models().await.expect("a scan");
    let info = |id: &str| {
        let mut all = engine.declared_models().into_iter();
        all.find(|d| d.model.id == id).expect("declared")
    };
    until("the file is hashed", || {
        info("net").installed.is_none().then_some(())
    })
    .await;
    assert_eq!(info("net").plan.download_bytes, whole.len() as u64);
    assert!(info("decoder").installed.is_none(), "it ends early");
    for id in ["net", "decoder"] {
        let p = engine.start_download(declared(id)).expect("it begins");
        assert_eq!(over(&engine, &p.id).await.state, PrepareState::Done);
        assert!(info(id).installed.is_some());
    }
    assert_eq!(std::fs::read(&place).expect("the file"), whole);
    engine.shutdown().await;
}

/// What the server sends is another file: it is not kept, and nothing says it is here.
#[tokio::test(flavor = "multi_thread")]
async fn a_server_with_another_file_installs_nothing() {
    let mut home = Home::new("other");
    two_files(&mut home);
    let other = weights("xyz", 4000);
    lock(&home.files.files).insert("net.safetensors".into(), other);
    let engine = home.engine().await;
    let p = engine.start_download(declared("net")).expect("it begins");
    let p = over(&engine, &p.id).await;
    assert_eq!(p.state, PrepareState::Failed);
    let said = &p.files[0].problem.as_ref().expect("a reason").message;
    assert!(said.contains("was not kept"), "{said}");
    assert!(!home.installed("net") && !part(&home).exists());
    engine.shutdown().await;
}

/// Graft leaves the reserve of the queue free, and counts what the running downloads will still take.
#[tokio::test(flavor = "multi_thread")]
async fn the_reserve_and_the_running_downloads_are_counted() {
    let mut home = Home::new("reserve");
    big(&mut home);
    home.model("decoder", "vae", "net", 300, json!({}));
    let engine = home.engine().await;
    let limits = engine.storage_limits();
    let keep = |bytes| graft_engine::StorageLimits {
        keep_free: bytes,
        ..limits
    };
    engine.set_storage_limits(keep(1 << 60)).await;
    let blocked = engine.plan_download(&declared("net")).expect("a plan");
    let blocked = blocked.blocked.expect("no room beside the reserve");
    assert_eq!(blocked.help, PrepareHelp::DownloadFolder);
    assert!(
        blocked.message.contains("Graft leaves"),
        "{}",
        blocked.message
    );
    assert!(engine.start_download(declared("net")).is_err());
    assert!(engine.preparations().is_empty() && lock(&home.files.asked).is_empty());

    engine.set_storage_limits(keep(0)).await;
    let p = engine.start_download(declared("net")).expect("it begins");
    half(&engine, &p.id).await;
    let other = engine.plan_download(&declared("decoder")).expect("a plan");
    let left = now(&engine, &p.id);
    assert!(other.promised_bytes > 0 && other.promised_bytes <= left.total_bytes - (1 << 20));
    // The same file is not counted twice.
    let same = engine.plan_download(&declared("net")).expect("a plan");
    assert_eq!(same.promised_bytes, 0);
    home.files.release();
    over(&engine, &p.id).await;
    engine.shutdown().await;
}

/// Terms are the user's to accept: the server is not even asked, and the sentence says where to go.
#[tokio::test(flavor = "multi_thread")]
async fn a_gated_model_says_what_to_do_and_asks_nobody() {
    let mut home = Home::new("alone-gated");
    two_files(&mut home);
    home.models[0]["gated"] = json!(true);
    let engine = home.engine().await;
    let plan = engine.offer_download(&declared("net")).await;
    assert!(plan.expect("a plan").downloads[0].needs_token);
    let p = engine.start_download(declared("net")).expect("it begins");
    let p = over(&engine, &p.id).await;
    let problem = p.files[0].problem.as_ref().expect("a reason");
    let page = "https://huggingface.co/test/files".to_owned();
    assert!(problem.message.contains(&page) && problem.message.contains("Preferences > Models"));
    assert_eq!(problem.help, PrepareHelp::Token { page });
    assert!(lock(&home.files.asked).is_empty());
    std::fs::write(home.dir.join("data/test-token"), "t").expect("a token");
    let plan = engine.offer_download(&declared("net")).await;
    assert!(!plan.expect("a plan").downloads[0].needs_token);
    engine
        .control_preparation(&p.id, PrepareAction::Resume)
        .expect("retry");
    until("it is here", || home.installed("net").then_some(())).await;
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn those_of_one_line_come_one_after_the_other() {
    let mut home = Home::new("line");
    big(&mut home);
    home.model("decoder", "vae", "net", 300, json!({}));
    let engine = home.engine().await;
    let ask = |id: &str| DownloadRequest {
        line: Some("one".into()),
        ..declared(id)
    };
    let first = engine.start_download(ask("net")).expect("it begins");
    let second = engine.start_download(ask("decoder")).expect("it waits");
    half(&engine, &first.id).await;
    assert_eq!(
        now(&engine, &second.id).files[0].state,
        PrepareFileState::Waiting
    );
    assert!(starts(&home, "decoder.safetensors").is_empty());
    // Pausing the first lets the next one go.
    engine
        .control_preparation(&first.id, PrepareAction::Pause)
        .expect("pause");
    home.files.release();
    assert_eq!(over(&engine, &second.id).await.state, PrepareState::Done);
    assert_eq!(now(&engine, &first.id).state, PrepareState::Paused);
    engine.shutdown().await;
}

/// The order is that of the calls, whichever task the computer begins first.
#[tokio::test]
async fn a_line_keeps_the_order_of_the_calls() {
    let home = Home::new("line-order");
    let engine = home.engine().await;
    let first = engine.stand_in_line("one");
    let mut second = engine.stand_in_line("one");
    let mut third = engine.stand_in_line("one");
    let held = first.await;
    let soon = Duration::from_millis(20);
    assert!(tokio::time::timeout(soon, &mut third).await.is_err());
    assert!(tokio::time::timeout(soon, &mut second).await.is_err());
    drop(held);
    assert!(tokio::time::timeout(soon, &mut third).await.is_err());
    drop(second.await);
    third.await;
    engine.shutdown().await;
}

/// An agent's `download_models` is in the same list, and Pause there ends its wait with what arrived kept.
#[tokio::test(flavor = "multi_thread")]
async fn an_agents_download_is_in_the_list() {
    let mut home = Home::new("agent");
    big(&mut home);
    let engine = home.engine().await;
    let ask = |engine: &Arc<LocalEngine>| {
        let engine = engine.clone();
        let req = ModelDownloadRequest {
            plugin: "test.pack".into(),
            model: Some("net".into()),
            origin: Origin::Ui,
            approvals: Vec::new(),
            asked: true,
        };
        tokio::spawn(async move { engine.download_models(req).await })
    };
    let first = ask(&engine);
    let id = until("it is in the list", || {
        engine.preparations().first().map(|p| p.id.clone())
    })
    .await;
    half(&engine, &id).await;
    engine
        .cancel_model_download("test.pack".into(), "net".into())
        .await
        .expect("stopped");
    home.files.release();
    let report = first.await.expect("no panic").expect("a report");
    let error = report.outcomes[0].error.as_ref().expect("it was stopped");
    assert_eq!(error.kind, graft_registry::download::ErrorKind::Cancelled);
    assert_eq!(now(&engine, &id).state, PrepareState::Paused);
    let report = ask(&engine).await.expect("no panic").expect("a report");
    assert!(
        report.outcomes[0]
            .path
            .as_ref()
            .is_some_and(|p| p.is_file())
    );
    assert_eq!(engine.preparations().len(), 1);
    engine.shutdown().await;
}

/// "Change folder…" after the disk was full: it goes on in the new folder and leaves nothing in the old one.
#[tokio::test(flavor = "multi_thread")]
async fn another_download_folder_takes_the_unfinished_ones_along() {
    let mut home = Home::new("moved");
    big(&mut home);
    let engine = home.engine().await;
    let p = engine.start_download(declared("net")).expect("it begins");
    half(&engine, &p.id).await;
    engine
        .control_preparation(&p.id, PrepareAction::Pause)
        .expect("pause");
    home.files.release();
    settled(&engine, &p.id).await;
    let folder = home.dir.join("elsewhere");
    std::fs::create_dir_all(&folder).expect("a folder");
    engine.set_download_folder(folder.clone());
    engine
        .control_preparation(&p.id, PrepareAction::Resume)
        .expect("resume");
    assert_eq!(over(&engine, &p.id).await.state, PrepareState::Done);
    assert!(folder.join(FILE).is_file() && !part(&home).exists());
    engine.shutdown().await;
}

/// A link to a file a pack declares goes where the pack looks for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_link_to_a_declared_file_is_that_model() {
    let mut home = Home::new("same");
    two_files(&mut home);
    let engine = home.engine().await;
    let ask = DownloadRequest::new(
        "x",
        DownloadWhat::Link(link(&home, "net.safetensors", true)),
    );
    let p = engine.start_download(ask).expect("it begins");
    assert_eq!(over(&engine, &p.id).await.state, PrepareState::Done);
    assert!(home.installed("net"));
    engine.shutdown().await;
}
