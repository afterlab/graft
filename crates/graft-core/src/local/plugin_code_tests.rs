//! Where the code of a git plugin comes from: its repository, or, only after a question that says so, a copy in a bundle.

use super::*;
use crate::{
    Config, GraphSource, PluginSync,
    approval_policy::{ApprovalMode, ApprovalRow},
    gitsrc::git,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        // What is in the store is read-only.
        let _ = store::remove_entry(&self.0);
    }
}

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-code-{name}-{}", std::process::id()));
        let _ = store::remove_entry(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        self.0.join("data")
    }

    /// An engine whose settings allow all that a setting can allow.
    fn start(&self, headless: bool) -> Arc<LocalEngine> {
        let config = Config {
            outputs_dir: self.data().join("outputs"),
            data_dir: self.data(),
            plugin_dirs: vec![self.0.join("packs")],
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, headless).unwrap();
        let mut policy = engine.approval_policy();
        for row in ApprovalRow::ALL {
            policy.set(row, ApprovalMode::Allow);
        }
        engine.set_approval_policy(policy);
        engine
    }

    /// The files of a plugin whose one Python file is `file`.
    fn code(&self, folder: &str, file: &str) -> PathBuf {
        let dir = self.0.join(folder);
        fs::create_dir_all(&dir).unwrap();
        let manifest = json!({
            "manifest_version": 1, "name": "known.plugin", "version": "1.0.0", "title": "Known", "license": "",
            "sdk": ">=0.1, <0.2", "requires": {}, "nodes": [], "manifest_hash": ""
        });
        fs::write(dir.join("graft-plugin.json"), manifest.to_string()).unwrap();
        fs::write(dir.join(file), "x = 1\n").unwrap();
        dir
    }

    /// The repository `known/plugin` with `author.py`, as a server gives it out; its commit.
    fn repository(&self) -> (PathBuf, String) {
        let work = self.code("work", "author.py");
        let bare = self.0.join("served").join("known").join("plugin");
        fs::create_dir_all(bare.parent().unwrap()).unwrap();
        let run =
            |args: &[&str], dir: &Path| git::run(args, Some(dir), git::LOCAL_TIMEOUT).unwrap();
        run(&["init", "--quiet"], &work);
        run(&["add", "--all"], &work);
        let who = ["-c", "user.name=t", "-c", "user.email=t@example.com"];
        let commit = [
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "one",
        ];
        run(&[&who[..], &commit[..]].concat(), &work);
        run(
            &["clone", "--quiet", "--bare", ".", &bare.to_string_lossy()],
            &work,
        );
        run(&["update-server-info"], &bare);
        (bare, run(&["rev-parse", "HEAD"], &work))
    }

    /// A bundle `nice.graft.zip` that brings `bundle.py` as the code of `source` at `commit`.
    fn bundle(&self, source: &str, commit: &str) -> (PathBuf, String) {
        let code = self.code("copy", "bundle.py");
        let hash = store::content_hash(&code).unwrap();
        let src = GitSource::parse(source).unwrap();
        let inside = format!(
            "{}@{commit}",
            format!("{}/{}", src.host, src.path).replace(':', "_")
        );
        let files = ["graft-plugin.json", "bundle.py"]
            .map(|f| (format!("plugins/{inside}/{f}"), code.join(f)));
        let zip = self.0.join("nice.graft.zip");
        crate::bundle::write(
            &zip,
            &workflow(source, commit, None, Some(&hash)).to_string(),
            &files,
        )
        .unwrap();
        (zip, hash)
    }
}

fn workflow(source: &str, commit: &str, url: Option<&str>, hash: Option<&str>) -> Value {
    let mut pin = json!({"source": source, "version": commit, "commit": commit});
    if let Some(url) = url {
        pin["url"] = url.into();
    }
    if let Some(hash) = hash {
        pin["hash"] = hash.into();
    }
    json!({"format": "graft.graph", "version": 1, "id": "w", "nodes": {}, "requires": {"plugins": {"known.plugin": pin}}})
}

/// A git server on this computer: it gives out the files of bare repositories. Gone when dropped.
struct Server {
    port: u16,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn start(root: PathBuf, port: u16) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let over = stop.clone();
        let thread = std::thread::spawn(move || {
            while !over.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => answer(stream, &root),
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        Self {
            port,
            stop,
            thread: Some(thread),
        }
    }

    fn source(&self) -> String {
        format!("127.0.0.1:{}/known/plugin", self.port)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.thread.take().unwrap().join();
    }
}

fn answer(mut stream: TcpStream, root: &Path) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let (mut head, mut byte) = (Vec::new(), [0]);
    while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).is_ok_and(|n| n == 1) {
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let path = head.split(' ').nth(1).unwrap_or("/");
    let path = path.split('?').next().unwrap_or("/");
    let file = path
        .split('/')
        .filter(|s| !s.is_empty())
        .fold(root.to_path_buf(), |p, s| p.join(s));
    let (status, body) = match fs::read(file) {
        Ok(body) => ("200 OK", body),
        Err(_) => ("404 Not Found", Vec::new()),
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(&body));
}

fn sync(source: GraphSource, origin: Origin) -> PluginSync {
    PluginSync {
        graph: source,
        approved: true,
        origin,
    }
}

/// The report of a sync and the questions that came up, each answered with `yes`.
async fn synced(
    engine: &Arc<LocalEngine>,
    graph: GraphSource,
    yes: bool,
) -> (crate::SyncReport, Vec<ApprovalRequest>) {
    let own = engine.clone();
    let task = tokio::spawn(async move { own.sync_plugins_req(sync(graph, Origin::Ui)).await });
    let mut asked = Vec::new();
    while !task.is_finished() {
        for req in engine.pending_approvals() {
            let decision = match yes {
                true => ApprovalDecision::Approved { remember: true },
                false => ApprovalDecision::Denied { reason: None },
            };
            engine.resolve_approval(&req.id, decision);
            asked.push(req);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    (task.await.unwrap().unwrap(), asked)
}

/// Which of the two files the active plugin has.
fn active(engine: &LocalEngine) -> Option<&'static str> {
    let infos = engine.plugin_infos();
    let root = infos
        .into_iter()
        .find(|p| p.name == "known.plugin" && p.active)?
        .root?;
    ["author.py", "bundle.py"]
        .into_iter()
        .find(|f| root.join(f).is_file())
}

fn add(source: &str, commit: &str) -> AddPlugin {
    AddPlugin {
        version: Some(commit.into()),
        commit: Some(commit.into()),
        origin: Origin::Ui,
        ..AddPlugin::new(source)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn opening_a_bundle_puts_nothing_into_the_plugin_store() {
    let home = Home::new("open");
    let engine = home.start(true);
    let (zip, _) = home.bundle("github.com/known/plugin", &"12".repeat(20));
    engine.import_bundle(&zip, None).unwrap();
    assert!(
        home.0.join("nice").join("plugins").is_dir(),
        "the copy stays beside the workflow"
    );
    for folder in ["store", "from-bundles"] {
        assert!(
            !home.data().join("plugins").join(folder).exists(),
            "{folder}"
        );
    }
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plugin_a_bundle_brings_is_installed_from_its_repository() {
    let home = Home::new("repo");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let (zip, _) = home.bundle(&server.source(), &commit);
    let engine = home.start(false);
    let doc = engine.import_bundle(&zip, None).unwrap();
    let (report, asked) = synced(&engine, GraphSource::Doc { doc }, true).await;
    assert!(asked.is_empty() && report.failed.is_empty(), "{report:?}");
    assert_eq!(active(&engine), Some("author.py"));
    assert!(report.remaining.needs.is_empty());
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn with_no_repository_the_copy_of_a_bundle_needs_a_yes_of_its_own() {
    let home = Home::new("gone");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let (source, port) = (server.source(), server.port);
    let (zip, _) = home.bundle(&source, &commit);
    drop(server);
    let engine = home.start(false);
    let doc = engine.import_bundle(&zip, None).unwrap();
    let graph = || GraphSource::Doc { doc: doc.clone() };

    let (report, asked) = synced(&engine, graph(), false).await;
    assert_eq!(asked.len(), 1, "no setting answers it: {report:?}");
    let question = serde_json::to_value(&asked[0]).unwrap();
    assert_eq!(question["kind"]["kind"], "install_from_bundle");
    let says = format!("This code comes from the bundle nice, not from {source}");
    assert!(asked[0].summary.contains(&says), "{}", asked[0].summary);
    assert!(
        report.failed.len() == 1 && active(&engine).is_none(),
        "{report:?}"
    );

    // A yes holds once, also when it was to be remembered.
    for _ in 0..2 {
        let (report, asked) = synced(&engine, graph(), true).await;
        assert_eq!(asked.len(), 1);
        assert!(
            report.failed.is_empty() && report.remaining.needs.is_empty(),
            "{report:?}"
        );
        assert_eq!(active(&engine), Some("bundle.py"));
        let lock = fs::read_to_string(lock::lock_path(&home.data())).unwrap();
        let lock: Value = serde_json::from_str(&lock).unwrap();
        assert_eq!(lock["plugins"]["known.plugin"]["bundle"], "nice");
        engine.remove_git_plugin("known.plugin").await.unwrap();
    }
    assert!(engine.remembered_approvals().is_empty());

    // An install by repository and commit knows nothing of that copy.
    assert!(engine.add_plugin_from(add(&source, &commit)).await.is_err());
    let _server = Server::start(home.0.join("served"), port);
    engine.add_plugin_from(add(&source, &commit)).await.unwrap();
    assert_eq!(active(&engine), Some("author.py"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_the_app_the_copy_of_a_bundle_is_refused() {
    let home = Home::new("headless");
    let (zip, _) = home.bundle("127.0.0.1:9/known/plugin", &"12".repeat(20));
    let engine = home.start(true);
    let doc = engine.import_bundle(&zip, None).unwrap();
    for origin in [Origin::Cli, Origin::Ui, Origin::Mcp { client: "x".into() }] {
        let report = engine
            .sync_plugins_req(sync(GraphSource::Doc { doc: doc.clone() }, origin))
            .await
            .unwrap();
        assert!(report.installed.is_empty() && active(&engine).is_none());
        let why = &report.failed[0].1;
        assert!(
            why.contains("the bundle nice") && why.contains("in the Graft app"),
            "{why}"
        );
    }
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_entry_of_unknown_origin_is_fetched_anew_at_its_next_install() {
    let home = Home::new("anew");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let src = GitSource::parse(&server.source()).unwrap();
    // As a Graft before 0.1.7 left it: a folder, and nothing that says who brought it.
    let entry = store::entry_dir(&home.data(), &src, &commit);
    fs::create_dir_all(entry.parent().unwrap()).unwrap();
    fs::rename(home.code("copy", "bundle.py"), &entry).unwrap();
    let engine = home.start(true);
    engine
        .add_plugin_from(add(&server.source(), &commit))
        .await
        .unwrap();
    assert_eq!(active(&engine), Some("author.py"));
    // What was fetched once is there without the server.
    drop(server);
    engine.remove_git_plugin("known.plugin").await.unwrap();
    engine
        .add_plugin_from(add(&src.id(), &commit))
        .await
        .unwrap();
    assert_eq!(active(&engine), Some("author.py"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn files_an_active_plugin_runs_are_not_changed_under_it() {
    let home = Home::new("runs");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let src = GitSource::parse(&server.source()).unwrap();
    let entry = store::entry_dir(&home.data(), &src, &commit);
    fs::create_dir_all(entry.parent().unwrap()).unwrap();
    fs::rename(home.code("copy", "bundle.py"), &entry).unwrap();
    let lock = json!({"format": "graft.plugins-lock", "version": 1, "plugins": {"known.plugin": {
        "source": src.id(), "version": "main", "commit": commit, "hash": store::content_hash(&entry).unwrap(),
        "installed": "2026-12-01T00:00:00Z"
    }}});
    fs::write(lock::lock_path(&home.data()), lock.to_string()).unwrap();
    let engine = home.start(true);
    let again = || AddPlugin {
        replace: true,
        ..add(&server.source(), &commit)
    };
    let why = engine
        .add_plugin_from(again())
        .await
        .unwrap_err()
        .to_string();
    assert!(why.contains("graft plugin remove known.plugin"), "{why}");
    assert_eq!(active(&engine), Some("bundle.py"));
    engine.remove_git_plugin("known.plugin").await.unwrap();
    engine.add_plugin_from(again()).await.unwrap();
    assert_eq!(active(&engine), Some("author.py"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_that_is_not_what_the_workflow_records_is_not_offered() {
    let home = Home::new("other");
    let (zip, _) = home.bundle("127.0.0.1:9/known/plugin", &"12".repeat(20));
    let engine = home.start(false);
    let doc = engine.import_bundle(&zip, None).unwrap();
    let copy = home
        .0
        .join("nice/plugins/127.0.0.1_9/known")
        .join(format!("plugin@{}", "12".repeat(20)));
    fs::write(copy.join("more.py"), "x = 2\n").unwrap();
    let (report, asked) = synced(&engine, GraphSource::Doc { doc }, true).await;
    assert!(asked.is_empty(), "{asked:?}");
    assert!(report.failed[0].1.contains(store::OTHER_COPY), "{report:?}");
    engine.shutdown().await;
}

/// The window hands the workflow over without its folder. What nothing uses any more goes with the unused versions.
#[tokio::test(flavor = "multi_thread")]
async fn code_of_a_bundle_is_found_for_an_open_workflow_and_goes_when_nothing_uses_it() {
    let home = Home::new("unused");
    let (zip, _) = home.bundle("127.0.0.1:9/known/plugin", &"12".repeat(20));
    let engine = home.start(false);
    let doc = engine.import_bundle(&zip, None).unwrap();
    let graph = GraphSource::graph(engine.graph_of(&doc).unwrap().1);
    let (report, asked) = synced(&engine, graph, true).await;
    assert!(asked.len() == 1 && report.failed.is_empty(), "{report:?}");
    let shown = engine
        .plugin_infos()
        .into_iter()
        .find_map(|p| p.source)
        .unwrap();
    assert_eq!(
        shown.place(),
        "the bundle nice, not 127.0.0.1:9/known/plugin"
    );

    // A bundle made of it carries the same files under the same name.
    let requires = engine.graph_of(&doc).unwrap().1.requires;
    let files = engine.vendor_files(&requires).unwrap();
    let folder = format!("plugins/127.0.0.1_9/known/plugin@{}", "12".repeat(20));
    let names: Vec<_> = files.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        ["bundle.py", "graft-plugin.json"].map(|f| format!("{folder}/{f}"))
    );

    let unused = |apply| engine.plugin_gc_run(apply, Origin::Ui);
    assert!(
        unused(false).await.unwrap().entries.is_empty(),
        "an active plugin runs it"
    );
    engine.remove_git_plugin("known.plugin").await.unwrap();
    assert!(
        unused(false).await.unwrap().entries.is_empty(),
        "an open workflow records it"
    );
    engine.close_document(&doc).unwrap();
    let gone = unused(true).await.unwrap();
    assert_eq!(
        gone.entries[0].source,
        "127.0.0.1:9/known/plugin (from the bundle nice)"
    );
    let left = fs::read_dir(store::bundle_root(&home.data()))
        .unwrap()
        .count();
    assert_eq!(left, 0, "nor is the note beside it left");
    engine.shutdown().await;
}

#[test]
fn an_address_is_one_git_fetches_from() {
    let source = "github.com/known/plugin";
    for url in [
        "https://other.example/x",
        "git@other.example:x/y",
        "file:///srv/x",
        "ssh://git@other.example/x/y",
    ] {
        let src = GitSource::parse_with_url(source, Some(url)).unwrap();
        assert_eq!(
            (src.install_arg().as_str(), src.id().as_str()),
            (url, source)
        );
        assert!(!src.store_rel("c").starts_with("github.com"), "{url}");
    }
    for url in [
        "known/plugin",
        "/srv/known/plugin",
        "C:/known/plugin",
        "other.example/x",
    ] {
        assert!(
            GitSource::parse_with_url(source, Some(url)).is_err(),
            "{url}"
        );
    }
    // A folder on this computer that names another address is fetched from there too.
    let file = GitSource::parse_with_url("file:///srv/x", Some("https://other.example/x")).unwrap();
    assert_eq!(file.install_arg(), "https://other.example/x");
    assert_eq!(
        GitSource::parse("file:///srv/x").unwrap().install_arg(),
        "file:///srv/x"
    );
}

/// The request an agent's sync of `graph` raises.
async fn question(engine: &Arc<LocalEngine>, graph: Value) -> ApprovalRequest {
    let mut policy = engine.approval_policy();
    policy.set(ApprovalRow::AgentActions, ApprovalMode::Ask);
    engine.set_approval_policy(policy);
    let graph = GraphSource::graph(serde_json::from_value(graph).unwrap());
    let (own, origin) = (engine.clone(), Origin::Mcp { client: "x".into() });
    let task = tokio::spawn(async move { own.sync_plugins_req(sync(graph, origin)).await });
    loop {
        if let Some(req) = engine.pending_approvals().pop() {
            engine.resolve_approval(&req.id, ApprovalDecision::Approved { remember: false });
            task.await.unwrap().unwrap();
            return req;
        }
        assert!(!task.is_finished(), "{:?}", task.await);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plugin_fetched_from_another_address_goes_by_that_address() {
    let home = Home::new("address");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let engine = home.start(false);
    let url = format!("http://{}", server.source());
    let asked = question(
        &engine,
        workflow("github.com/known/plugin", &commit, Some(&url), None),
    )
    .await;
    let shown = asked.details["plugins"][0].clone();
    assert!(
        asked.summary.contains(&server.source()),
        "{}",
        asked.summary
    );
    assert!(!asked.summary.contains("github.com"), "{}", asked.summary);
    assert!(
        shown["source"].as_str().unwrap().contains(&server.source()),
        "{shown}"
    );
    assert!(
        shown["unsafe_capabilities"].is_array(),
        "what it can do was read there: {shown}"
    );
    let store = home.data().join("plugins").join("store");
    assert!(
        !store.join("github.com").exists(),
        "nothing lies under the name it only claims"
    );
    let host = format!("127.0.0.1_{}", server.port);
    assert!(
        store
            .join(host)
            .join("known")
            .join(format!("plugin@{commit}"))
            .is_dir()
    );
    assert_eq!(active(&engine), Some("author.py"));
    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_plugin_at_its_usual_address_goes_by_its_name_as_before() {
    let home = Home::new("usual");
    let (_, commit) = home.repository();
    let server = Server::start(home.0.join("served"), 0);
    let engine = home.start(false);
    let asked = question(&engine, workflow(&server.source(), &commit, None, None)).await;
    let short: String = commit.chars().take(12).collect();
    assert_eq!(
        asked.summary,
        format!("{} {short} (commit {commit})", server.source())
    );
    assert_eq!(asked.details["plugins"][0]["source"], server.source());
    engine.shutdown().await;
}

/// A plugin that a Graft before 0.1.7 put under the name its workflow claimed.
#[test]
fn a_plugin_installed_before_stays_active_where_it_is() {
    let home = Home::new("before");
    let (commit, code) = ("12".repeat(20), home.code("copy", "bundle.py"));
    let hash = store::content_hash(&code).unwrap();
    let plugins = home.data().join("plugins");
    let entry = plugins
        .join("store/github.com/known")
        .join(format!("plugin@{commit}"));
    fs::create_dir_all(entry.parent().unwrap()).unwrap();
    fs::rename(code, &entry).unwrap();
    let lock = json!({"format": "graft.plugins-lock", "version": 1, "plugins": {"known.plugin": {
        "source": "github.com/known/plugin", "url": "https://other.example/x", "version": "v1.0.0",
        "commit": commit, "hash": hash, "installed": "2026-12-01T00:00:00Z"
    }}});
    fs::write(plugins.join("plugins.lock"), lock.to_string()).unwrap();
    let engine = home.start(true);
    assert_eq!(active(&engine), Some("bundle.py"));
}
