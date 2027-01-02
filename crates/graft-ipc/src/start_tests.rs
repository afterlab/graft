//! Starting the app while the Graft before is ending, against endpoints that behave like one.

use crate::{
    client::handshake_at,
    endpoint::{endpoint_for, token_path},
    handover::{Takeover, request_at},
    lock::{self, Acquired, EngineLock, LockInfo},
    messages::*,
    server::listen,
    token,
};
use graft_protocol::framing::{read_frame_async, write_frame_async};
use interprocess::local_socket::{tokio::Listener, tokio::prelude::*};
use std::{
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const SOON: Duration = Duration::from_millis(300);
const WAIT: Duration = Duration::from_secs(10);

/// A data folder with an endpoint of its own, as an explicit `GRAFT_DATA_DIR` gives one.
struct Data {
    dir: PathBuf,
    endpoint: String,
}

impl Data {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("run")).unwrap();
        let endpoint = endpoint_for(&dir, true, None, "test");
        Self { dir, endpoint }
    }

    fn lock(&self) -> EngineLock {
        match lock::try_acquire(&self.dir, &info()).unwrap() {
            Acquired::Held(lock) => lock,
            Acquired::Busy(_) => panic!("the lock is taken"),
        }
    }

    async fn request(&self, start_wait: Duration) -> io::Result<Takeover> {
        request_at(&self.endpoint, &self.dir, "test", WAIT, start_wait).await
    }
}

impl Drop for Data {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn info() -> LockInfo {
    LockInfo {
        pid: 4242,
        headless: false,
        client: "test".into(),
    }
}

/// Lets clients in and drops them, reading their `hello` first or not (the client sees a close or a reset).
async fn drop_clients(listener: &Listener, read_first: bool) {
    loop {
        let stream = listener.accept().await.unwrap();
        if read_first {
            let _ = read_frame_async::<_, ClientMsg>(&mut &stream, MAX_FRAME).await;
        }
    }
}

/// Answers like a running app whose token is the one in the token file.
async fn serve(listener: Listener, dir: PathBuf) {
    while let Ok(stream) = listener.accept().await {
        let hello = read_frame_async::<_, ClientMsg>(&mut &stream, MAX_FRAME).await;
        let Ok(Some(ClientMsg::Hello { token: given, .. })) = hello else {
            continue;
        };
        if token::read(&dir).unwrap().as_deref() == Some(&given) {
            let welcome = ServerMsg::Welcome {
                version: IPC_VERSION,
                headless: false,
            };
            write_frame_async(&mut &stream, &welcome).await.unwrap();
            let _ = read_frame_async::<_, ClientMsg>(&mut &stream, MAX_FRAME).await;
        }
    }
}

async fn ends_while_dropping(tag: &str, read_first: bool) {
    let data = Data::new(tag);
    token::create(&data.dir).unwrap();
    let (listener, lock) = (
        listen(&data.endpoint, Duration::ZERO).await.unwrap(),
        data.lock(),
    );
    let ending = tokio::spawn(async move {
        let _ = tokio::time::timeout(SOON, drop_clients(&listener, read_first)).await;
        drop(listener);
        tokio::time::sleep(SOON).await;
        drop(lock);
    });
    let started = Instant::now();
    let found = data.request(WAIT).await.unwrap();
    assert!(matches!(found, Takeover::NoEngine), "{found:?}");
    assert!(started.elapsed() >= SOON * 2, "the lock was still held");
    ending.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_graft_that_breaks_connections_and_goes_is_waited_for() {
    ends_while_dropping("reset", false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_graft_that_closes_connections_and_goes_is_waited_for() {
    ends_while_dropping("close", true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_token_that_is_not_there_yet_is_waited_for() {
    let data = Data::new("token");
    let listener = listen(&data.endpoint, Duration::ZERO).await.unwrap();
    tokio::spawn(serve(listener, data.dir.clone()));
    let dir = data.dir.clone();
    let late = tokio::spawn(async move {
        tokio::time::sleep(SOON).await;
        token::create(&dir).unwrap();
    });
    let found = data.request(WAIT).await.unwrap();
    assert!(matches!(found, Takeover::AppRunning), "{found:?}");
    late.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_living_graft_and_none_at_all_are_answers_at_once() {
    let data = Data::new("alive");
    let started = Instant::now();
    assert!(matches!(
        data.request(WAIT).await.unwrap(),
        Takeover::NoEngine
    ));
    token::create(&data.dir).unwrap();
    let _lock = data.lock();
    let listener = listen(&data.endpoint, Duration::ZERO).await.unwrap();
    tokio::spawn(serve(listener, data.dir.clone()));
    assert!(matches!(
        data.request(WAIT).await.unwrap(),
        Takeover::AppRunning
    ));
    // The same for the lock: a second app does not wait for one that answers.
    let busy = lock::acquire(&data.dir, &info(), &data.endpoint, WAIT).await;
    assert!(matches!(busy.unwrap(), Acquired::Busy(_)));
    assert!(started.elapsed() < WAIT / 2, "{:?}", started.elapsed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_wrong_token_is_refused_and_a_graft_that_never_ends_is_named() {
    let data = Data::new("refused");
    token::create(&data.dir).unwrap();
    let _lock = data.lock();
    let listener = listen(&data.endpoint, Duration::ZERO).await.unwrap();
    tokio::spawn(serve(listener, data.dir.clone()));
    let wrong = handshake_at(&data.endpoint, &data.dir, "test", Some("no")).await;
    let refused = wrong.err().expect("a wrong token is refused");
    assert_eq!(refused.kind(), io::ErrorKind::PermissionDenied);

    // The server of this one knows another token than the file says, for as long as it runs.
    let other = Data::new("other");
    let _lock = other.lock();
    std::fs::write(token_path(&other.dir), "stale").unwrap();
    let listener = listen(&other.endpoint, Duration::ZERO).await.unwrap();
    tokio::spawn(serve(listener, data.dir.clone()));
    let error = other.request(SOON).await.unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    let said = error.to_string();
    assert!(said.contains("pid 4242"), "{said}");
    assert!(said.contains("wrong token"), "{said}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_lock_is_waited_for_only_when_asked() {
    let data = Data::new("lock");
    let lock = data.lock();
    let take = |wait| {
        let (dir, endpoint): (&Path, &str) = (&data.dir, &data.endpoint);
        async move { lock::acquire(dir, &info(), endpoint, wait).await.unwrap() }
    };
    assert!(matches!(take(Duration::ZERO).await, Acquired::Busy(_)));
    let ending = tokio::spawn(async move {
        tokio::time::sleep(SOON).await;
        drop(lock);
    });
    assert!(matches!(take(WAIT).await, Acquired::Held(_)));
    ending.await.unwrap();
}

/// On Windows the pipe's name stays taken while a client of the engine before is connected.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_endpoint_is_taken_again_once_the_last_client_is_gone() {
    let data = Data::new("again");
    token::create(&data.dir).unwrap();
    let listener = listen(&data.endpoint, Duration::ZERO).await.unwrap();
    let (stream, client) = tokio::join!(
        listener.accept(),
        interprocess::local_socket::tokio::Stream::connect(
            crate::endpoint::socket_name(&data.endpoint).unwrap()
        )
    );
    let connected = (stream.unwrap(), client.unwrap());
    drop(listener);
    let ending = tokio::spawn(async move {
        tokio::time::sleep(SOON).await;
        drop(connected);
    });
    let started = Instant::now();
    let _again = listen(&data.endpoint, WAIT).await.unwrap();
    assert_eq!(cfg!(windows), started.elapsed() >= SOON / 2);
    ending.await.unwrap();
}

/// Two unsaved documents of one workflow, and one whose id reads like a path: each gets a recovery copy of its own, in
/// the recovery folder.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_handover_keeps_every_unsaved_document_in_its_own_file() {
    use crate::server::{IpcServer, ServeOptions};
    use graft_core::{Config, DocSource, EngineApi, LocalEngine, graph::GraphDoc};

    let data = Data::new("names");
    let config = Config {
        data_dir: data.dir.clone(),
        outputs_dir: data.dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let mut graph = GraphDoc::new("twice");
    let mut outside = GraphDoc::new("outside");
    outside.id = "../../escaped".into();
    for graph in [graph.clone(), std::mem::replace(&mut graph, outside)] {
        let open = DocSource::Json { graph };
        engine.open_document(open).await.unwrap();
    }
    let mut again = GraphDoc::new("twice");
    again.id = engine_graph_id(&engine).await;
    engine
        .open_document(DocSource::Json { graph: again })
        .await
        .unwrap();
    let options = ServeOptions {
        headless: true,
        ..ServeOptions::default()
    };
    let server = IpcServer::serve_with(engine.clone(), data.dir.clone(), options)
        .await
        .unwrap();
    let taken = crate::handover::request(&data.dir, "test", WAIT)
        .await
        .unwrap();
    let Takeover::HandedOver(report) = taken else {
        panic!("{taken:?}")
    };
    let folder = crate::endpoint::recovery_dir(&data.dir);
    let kept: Vec<PathBuf> = report
        .documents
        .iter()
        .map(|d| d.recovery.clone().unwrap())
        .collect();
    assert_eq!(kept.len(), 3, "{report:?}");
    let mut names = std::collections::BTreeSet::new();
    for path in &kept {
        assert_eq!(path.parent(), Some(folder.as_path()), "{path:?}");
        assert!(path.is_file(), "{path:?}");
        names.insert(path.clone());
    }
    assert_eq!(names.len(), 3, "{kept:?}");
    server.shutdown().await;

    async fn engine_graph_id(engine: &std::sync::Arc<LocalEngine>) -> String {
        for info in engine.list_documents().await.unwrap() {
            let (_, graph) = engine.get_graph(info.doc).await.unwrap();
            if graph.meta.title == "twice" {
                return graph.id;
            }
        }
        panic!("not open")
    }
}
