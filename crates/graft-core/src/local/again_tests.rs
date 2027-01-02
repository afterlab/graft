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
        self.start(true)
    }

    /// The engine of the app, which keeps the person's runs for the next start.
    fn app(&self) -> Arc<LocalEngine> {
        self.start(false)
    }

    fn start(&self, headless: bool) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.0.join("data"),
            outputs_dir: self.0.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, headless).unwrap()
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
                    // A client that is killed can go before it has asked.
                    if !path.is_empty() {
                        lock(&paths).push(path);
                    }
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
            source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
            inputs: Default::default(),
            set: Vec::new(),
            targets: Default::default(),
            count,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            hold: Default::default(),
            values: Default::default(),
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

fn held(engine: &LocalEngine) -> Vec<JobId> {
    engine.held_runs().into_iter().map(|r| r.job).collect()
}

/// Resumes what is held, as the app does.
fn resume(engine: &Arc<LocalEngine>) -> Vec<JobId> {
    let jobs = held(engine);
    (engine.handle().block_on(engine.prepare_back(&jobs, None))).unwrap();
    let back = engine.bring_back(&jobs);
    assert!(engine.bring_back(&jobs).is_empty(), "once only");
    back.into_iter().map(|(_, new)| new).collect()
}

/// Waits until the server was asked `n` times and the last answer is written.
fn until_asked(server: &Server, n: usize) {
    let since = std::time::Instant::now();
    while lock(&server.paths).len() < n {
        assert!(since.elapsed().as_secs() < 60, "{:?}", lock(&server.paths));
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Closes the app, and waits until nothing of the engine is left: the next one has the same session folder here.
fn quit(engine: Arc<LocalEngine>) {
    engine.handle().block_on(engine.shutdown());
    let left = Arc::downgrade(&engine.journal);
    drop(engine);
    while left.upgrade().is_some() {
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(50));
}

/// What the check before it showed is known of a run from the start.
#[test]
fn a_run_that_waits_says_what_it_will_run() {
    let (home, server) = (Home::new("outline"), Server::start(200));
    let engine = home.engine();
    engine.pause_queue(false);
    let jobs = (engine.handle()).block_on(engine.run(server.request(2)));
    for job in jobs.unwrap() {
        let nodes = engine.runtime.snapshot(&job).unwrap().nodes;
        assert!(nodes.contains_key("n_send"), "{nodes:?}");
    }
}

/// Stop holds a batch; it comes back whole after the app was closed: the same seeds, the same places.
#[test]
fn held_runs_come_back_after_a_restart() {
    let (home, server) = (Home::new("held"), Server::start(0));
    let engine = home.app();
    let jobs = (engine.handle()).block_on(engine.run(server.request(5)));
    let jobs = jobs.unwrap();
    until_asked(&server, 1);
    // The one that goes and the two that are compiled behind it have their seeds; the others draw theirs later.
    let ready = |j: &JobId| lock(&engine.runs)[j].seeds.is_some();
    while !jobs[..3].iter().all(ready) {
        std::thread::sleep(Duration::from_millis(2));
    }
    engine.hold_runs(&jobs);
    server.status.store(200, Ordering::SeqCst);
    assert_eq!(wait(&engine, &jobs), [JobStatus::Cancelled; 5]);
    assert_eq!(held(&engine), jobs);
    let seeds: Vec<Seeds> = (jobs.iter())
        .map(|j| engine.journal.held(j).unwrap().seeds)
        .collect();
    quit(engine);
    let first = server.asked();

    let engine = home.app();
    let runs = engine.held_runs();
    assert_eq!(held(&engine), jobs);
    assert_eq!(
        runs[4].batch.as_ref().map(|b| (b.index, b.total)),
        Some((5, 5))
    );
    assert_eq!(runs[0].place.title, "Portrait");
    std::thread::sleep(Duration::from_millis(200));
    assert!(server.asked().is_empty(), "nothing starts by itself");
    // A run that has ended is not in the list any more, and one whose answer is in the cache ends at once: none starts
    // until the seeds were read.
    engine.pause_queue(false);
    let new = resume(&engine);
    let now: Vec<Seeds> = (new.iter())
        .map(|j| {
            let runs = lock(&engine.runs);
            runs[j]
                .seeds
                .as_deref()
                .map(plain_seeds)
                .unwrap_or_default()
        })
        .collect();
    assert!(engine.handle().block_on(engine.resume_queue()).is_none());
    assert!(seeds[..3].iter().all(|s| !s.is_empty()) && now == seeds);
    assert!(seeds[3..].iter().all(|s| s.is_empty()));
    assert_eq!(wait(&engine, &new), [JobStatus::Succeeded; 5]);
    let paths: BTreeSet<String> = first.into_iter().chain(server.asked()).collect();
    assert_eq!(paths.len(), 5, "{paths:?}");
    assert!(engine.held_runs().is_empty());
    // The end of the last run reaches the journal a moment after the job.
    let request = || {
        let files = std::fs::read_dir(engine.journal.dir().unwrap()).unwrap();
        let mut names = files.flatten().map(|e| e.file_name());
        names.any(|n| n.to_string_lossy().ends_with(".json"))
    };
    let since = std::time::Instant::now();
    while request() {
        assert!(since.elapsed().as_secs() < 10);
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Closing the app while runs go: they are there at the next start. An agent's runs are its own business.
#[test]
fn closing_keeps_the_runs_that_go_and_wait() {
    let (home, server) = (Home::new("closing"), Server::start(0));
    let engine = home.app();
    let mine = (engine.handle()).block_on(engine.run(server.request(3)));
    let mine = mine.unwrap();
    let agent = RunRequest {
        origin: Origin::Cli,
        ..server.request(2)
    };
    let others = (engine.handle()).block_on(engine.run(agent)).unwrap();
    assert!(engine.kept_open(&mine[2]).is_some() && engine.kept_open(&others[1]).is_none());
    engine.cancel_runs(&mine[2..]);
    wait(&engine, &mine[2..]);
    quit(engine);
    assert_eq!(held(&home.app()), mine[..2], "the third was removed");
}

/// A held run whose workflow cannot run now stays held.
#[test]
fn a_refused_resume_leaves_the_runs_held() {
    let (home, server) = (Home::new("refused"), Server::start(0));
    let engine = home.app();
    let jobs = (engine.handle()).block_on(engine.run(server.request(2)));
    let jobs = jobs.unwrap();
    engine.hold_runs(&jobs);
    server.status.store(200, Ordering::SeqCst);
    wait(&engine, &jobs);
    quit(engine);
    let dir = home.0.join("data/ui/open-runs");
    let request = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path());
    let request = request.filter(|p| p.extension().is_some_and(|e| e == "json"));
    let request = request.collect::<Vec<_>>().remove(0);
    let text = std::fs::read_to_string(&request).unwrap();
    std::fs::write(
        &request,
        text.replace("std@1.0/HttpRequest", "std@1.0/Gone"),
    )
    .unwrap();

    let engine = home.app();
    let said = engine.handle().block_on(engine.prepare_back(&jobs, None));
    assert!(said.is_err());
    assert!(engine.bring_back(&jobs).is_empty());
    assert_eq!(held(&engine), jobs);
    std::fs::write(&request, text).unwrap();
    server.status.store(200, Ordering::SeqCst);
    let new = resume(&engine);
    assert_eq!(wait(&engine, &new), [JobStatus::Succeeded; 2]);
}

const CHILD: &str = "GRAFT_TEST_ENGINE";

/// The process `killed_at_any_moment` kills: queues runs or resumes them, and ends when all have.
#[test]
fn an_engine_to_kill() {
    let Ok(what) = std::env::var(CHILD) else {
        return;
    };
    let what: Vec<&str> = what.split('|').collect();
    let [home, url, first] = what[..] else {
        panic!("{what:?}");
    };
    // Not removed when it ends: the next one goes on there.
    let home = std::mem::ManuallyDrop::new(Home(home.into()));
    let engine = home.app();
    let jobs = match first {
        "0" => {
            let server = Server {
                url: url.into(),
                status: Arc::default(),
                paths: Arc::default(),
            };
            (engine.handle().block_on(engine.run(server.request(40)))).unwrap()
        }
        _ => resume(&engine),
    };
    std::fs::write(home.0.join("ready"), b"").unwrap();
    wait(&engine, &jobs);
    engine.handle().block_on(engine.shutdown());
    std::process::exit(0);
}

/// The app is killed again and again in the middle of a batch. No run is lost, none goes on by itself, and only the run
/// that was going at the kill is made again.
#[test]
fn killed_at_any_moment() {
    let (home, server) = (Home::new("killed"), Server::start(200));
    let ready = home.0.join("ready");
    let mut kills = 0;
    for turn in 0.. {
        assert!(turn < 60, "it never ends: {:?}", server.paths);
        let _ = std::fs::remove_file(&ready);
        let what = format!("{}|{}|{turn}", home.0.display(), server.url);
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["an_engine_to_kill", "--test-threads=1"])
            .env(CHILD, what)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let since = std::time::Instant::now();
        while !ready.exists() {
            assert!(
                child.try_wait().unwrap().is_none(),
                "it ended before its runs"
            );
            assert!(since.elapsed().as_secs() < 60);
            std::thread::sleep(Duration::from_micros(500));
        }
        // From the moment the runs are queued to some runs later. Each round waits longer: how many runs a computer makes
        // in this time is its own business, and in the end all of them are made.
        let longer = 1 << (turn / 7);
        let after = [0, 3, 11, 1, 27, 7, 45][turn % 7] * longer;
        std::thread::sleep(Duration::from_millis(after));
        if let Some(end) = child.try_wait().unwrap() {
            assert!(end.success());
            break;
        }
        child.kill().unwrap();
        child.wait().unwrap();
        kills += 1;
    }
    let asked = server.asked();
    let paths: BTreeSet<&String> = asked.iter().collect();
    assert_eq!(paths.len(), 40, "every run, with the seed it had");
    assert!(
        asked.len() <= 40 + kills,
        "{} for {kills} kills",
        asked.len()
    );
    assert!(kills > 2, "{kills}");
    assert!(held(&home.app()).is_empty());
}

/// As [`Server::request`], with a seed that counts up from 5.
fn counting(server: &Server, count: u32) -> RunRequest {
    let mut request = server.request(count);
    let GraphSource::Graph { graph, .. } = &mut request.source else {
        unreachable!("a graph was given")
    };
    let mut file = serde_json::to_value(&*graph).unwrap();
    file["nodes"]["n_path"]["inputs"]["seed"] = json!({"value": {"mode": "increment", "value": 5}});
    *graph = serde_json::from_value(file).unwrap();
    // A run that is made again asks again.
    request.cache = graft_engine::CacheMode::Off;
    request
}

/// The seed each of these runs was compiled with, once it is there.
fn seeds_of(engine: &LocalEngine, jobs: &[JobId]) -> Vec<u64> {
    let since = std::time::Instant::now();
    loop {
        let found: Option<Vec<u64>> = (jobs.iter())
            .map(|j| {
                let runs = lock(&engine.runs);
                let seeds = runs.get(j)?.seeds.as_deref().map(plain_seeds)?;
                seeds.into_values().next()
            })
            .collect();
        if let Some(found) = found {
            return found;
        }
        assert!(since.elapsed().as_secs() < 60, "no seeds");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Stops and holds these; the request that is out is answered, and the server stays silent again.
fn hold_all(engine: &Arc<LocalEngine>, server: &Server, jobs: &[JobId]) {
    engine.hold_runs(jobs);
    server.status.store(200, Ordering::SeqCst);
    assert_eq!(wait(engine, jobs), vec![JobStatus::Cancelled; jobs.len()]);
    server.status.store(0, Ordering::SeqCst);
}

/// Stop holds a run with its seed: the runs started before it is resumed count past it.
#[test]
fn a_stopped_run_keeps_its_seed_from_the_runs_after_it() {
    let (home, server) = (Home::new("held-seed"), Server::start(0));
    let engine = home.app();
    let jobs = (engine.handle()).block_on(engine.run(counting(&server, 3)));
    let jobs = jobs.unwrap();
    until_asked(&server, 1);
    let held_seeds = seeds_of(&engine, &jobs);
    hold_all(&engine, &server, &jobs);

    let more = (engine.handle()).block_on(engine.run(counting(&server, 1)));
    let more = more.unwrap();
    let mut all = seeds_of(&engine, &more);
    server.status.store(200, Ordering::SeqCst);
    assert_eq!(wait(&engine, &more), [JobStatus::Succeeded]);

    server.status.store(0, Ordering::SeqCst);
    let back = resume(&engine);
    let resumed = seeds_of(&engine, &back);
    server.status.store(200, Ordering::SeqCst);
    assert_eq!(wait(&engine, &back), [JobStatus::Succeeded; 3]);
    assert_eq!(resumed, held_seeds);
    all.extend(resumed);
    all.sort();
    assert_eq!(all, [5, 6, 7, 8]);
}

/// Held runs that are given up, or resumed and then cancelled before they start, leave no hole in the count.
#[test]
fn held_runs_that_never_start_give_their_seeds_back() {
    for resumed in [false, true] {
        let tag = format!("held-gone-{resumed}");
        let (home, server) = (Home::new(&tag), Server::start(0));
        let engine = home.app();
        let jobs = (engine.handle()).block_on(engine.run(counting(&server, 3)));
        let jobs = jobs.unwrap();
        until_asked(&server, 1);
        assert_eq!(seeds_of(&engine, &jobs), [5, 6, 7]);
        // The first one goes on; the two compiled behind it are held.
        engine.hold_runs(&jobs[1..]);
        wait(&engine, &jobs[1..]);
        if resumed {
            // Cancelled again before they were made ready.
            engine.pause_queue(false);
            let back = resume(&engine);
            engine.cancel_runs(&back);
            assert_eq!(wait(&engine, &back), [JobStatus::Cancelled; 2]);
            assert!(engine.handle().block_on(engine.resume_queue()).is_none());
        } else {
            engine.let_go(&jobs[1..]);
        }
        let more = (engine.handle()).block_on(engine.run(counting(&server, 1)));
        let more = more.unwrap();
        assert_eq!(seeds_of(&engine, &more), [6], "resumed: {resumed}");
        server.status.store(200, Ordering::SeqCst);
        wait(&engine, &jobs[..1]);
        wait(&engine, &more);
    }
}
