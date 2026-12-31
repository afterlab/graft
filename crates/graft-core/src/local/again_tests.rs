//! Runs that are made again, against a small web server: every run asks for a path its random seed draws.

use super::*;
use crate::{Config, EngineApi as _, GraphSource, RunRequest};
use graft_engine::JobStatus;
use serde_json::json;
use std::{
    io::{Read as _, Write as _},
    net::TcpListener,
    sync::atomic::{AtomicU16, Ordering},
};

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-again-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }

    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.0.join("data"),
            outputs_dir: self.0.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Answers every request with `status` (0: not before it changes) and writes down the paths asked for.
struct Server {
    url: String,
    status: Arc<AtomicU16>,
    paths: Arc<Mutex<Vec<String>>>,
}

impl Server {
    fn start(status: u16) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = Server {
            url: format!("http://{}", listener.local_addr().unwrap()),
            status: Arc::new(AtomicU16::new(status)),
            paths: Arc::default(),
        };
        let (status, paths) = (server.status.clone(), server.paths.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (mut stream, status, paths) = (stream.unwrap(), status.clone(), paths.clone());
                std::thread::spawn(move || {
                    let mut head = [0; 4096];
                    let n = stream.read(&mut head).unwrap_or(0);
                    let head = String::from_utf8_lossy(&head[..n]).into_owned();
                    let path = head.split(' ').nth(1).unwrap_or_default().to_owned();
                    lock(&paths).push(path);
                    let mut now = status.load(Ordering::SeqCst);
                    while now == 0 {
                        std::thread::sleep(Duration::from_millis(5));
                        now = status.load(Ordering::SeqCst);
                    }
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {now} X\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                    );
                });
            }
        });
        server
    }

    /// The paths asked for since the last call, sorted.
    fn asked(&self) -> Vec<String> {
        let mut paths = std::mem::take(&mut *lock(&self.paths));
        paths.sort();
        paths
    }

    fn request(&self, count: u32) -> RunRequest {
        let ten = "{0|1|2|3|4|5|6|7|8|9}".repeat(6);
        let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000aa",
            "meta": {"title": "Portrait"},
            "nodes": {
                "n_path": {"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": format!("/{ten}")}}},
                "n_send": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": self.url},
                    "method": {"value": "GET"}, "body": {"value": "none"}, "path": {"from": "n_path:text"}}}}});
        RunRequest {
            source: GraphSource::Graph {
                graph: serde_json::from_value(graph).unwrap(),
            },
            inputs: Default::default(),
            set: Vec::new(),
            targets: Default::default(),
            count,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            origin: Origin::Ui,
        }
    }
}

fn wait(engine: &Arc<LocalEngine>, jobs: &[JobId]) -> Vec<JobStatus> {
    let ended = async {
        let mut all = Vec::new();
        for job in jobs {
            all.push(engine.wait_job(job).await.unwrap().status);
        }
        all
    };
    engine.handle().block_on(ended)
}

#[test]
fn failed_runs_go_again_with_their_seeds_in_the_next_session() {
    let (home, server) = (Home::new("failed"), Server::start(500));
    let engine = home.engine();
    let jobs = (engine.handle()).block_on(engine.run(server.request(3)));
    let jobs = jobs.unwrap();
    assert_eq!(wait(&engine, &jobs), [JobStatus::Failed; 3]);
    let kept: Vec<KeptRun> = (jobs.iter())
        .map(|j| engine.keep_run(j).unwrap().expect("this engine queued it"))
        .collect();
    let first = server.asked();
    assert_eq!(first.len(), 3);
    // The batch's workflow is one file, the seeds are each run's own.
    let files = std::fs::read_dir(engine.kept_dir()).unwrap().count();
    assert_eq!(files, 1);
    assert!(kept[0].request == kept[1].request && kept[0].seeds != kept[1].seeds);
    drop(engine);

    server.status.store(200, Ordering::SeqCst);
    let engine = home.engine();
    let again = (engine.handle()).block_on(engine.run_again(kept.clone()));
    let again = again.unwrap();
    assert_eq!(wait(&engine, &again), [JobStatus::Succeeded; 3]);
    assert_eq!(server.asked(), first);

    // A kept workflow the history names stays, and a new one that it does not name yet as well.
    engine.forget_kept_runs(&BTreeSet::new());
    assert_eq!(std::fs::read_dir(engine.kept_dir()).unwrap().count(), 1);
    let gone = KeptRun {
        request: "00ff".into(),
        ..Default::default()
    };
    let refused = (engine.handle()).block_on(engine.run_again(vec![kept[0].clone(), gone]));
    assert!(refused.unwrap_err().to_string().contains("not kept"));
    assert!(server.asked().is_empty(), "nothing was queued");
}

#[test]
fn cancelled_runs_come_back_with_the_seeds_they_had() {
    let (home, server) = (Home::new("back"), Server::start(0));
    let engine = home.engine();
    let jobs = (engine.handle()).block_on(engine.run(server.request(3)));
    let jobs = jobs.unwrap();
    while lock(&server.paths).is_empty() {
        std::thread::sleep(Duration::from_millis(5));
    }
    engine.cancel_runs(&jobs);
    server.status.store(200, Ordering::SeqCst);
    assert_eq!(wait(&engine, &jobs), [JobStatus::Cancelled; 3]);
    let first = server.asked();

    let back = engine.bring_back(&jobs);
    let (old, new): (Vec<JobId>, Vec<JobId>) = back.into_iter().unzip();
    assert_eq!(old, jobs);
    assert_eq!(wait(&engine, &new), [JobStatus::Succeeded; 3]);
    // A cancelled run whose request was answered all the same finds that answer in the cache and does not ask again. New
    // seeds would ask for other paths.
    let paths: BTreeSet<String> = first.into_iter().chain(server.asked()).collect();
    assert_eq!(paths.len(), 3, "{paths:?}");
    assert!(engine.bring_back(&jobs).is_empty(), "once only");
}
