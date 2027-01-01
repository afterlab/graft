//! The picker's and the first screen's logic over a real engine and the real downloader, with a file server on this PC
//! and files of a few megabytes in place of the models: pause, restart, resume, cancel, several in a row, a download and
//! the Python parts that each fail once, a wrong file, the choice kept.

use core::prelude::v1::test;
use gpui_kit::{AppContext as _, Entity, TestAppContext};
use graft_assistant::Assistant;
use graft_assistant::fake::Fake;
use graft_assistant::models::{self, Choice, Pc};
use graft_core::download as installer;
use graft_core::host::Card;
use graft_core::sources::{Host, ResolvedFile, ResolvedModel};
use graft_core::{Config, EngineApi as _, LocalEngine, SetupFailure};
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use super::hub::{Dl, Hub, HubEvent, Parts, Python, key_of};
use crate::bridge::EngineBridge;

const A: &str = "qwen3.5-4b";
const B: &str = "qwen3.5-9b";

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ---- a file server on this PC -------------------------------------------------------------------------------------

/// Sends one file. It can hold after some bytes until released, and answer with a status of its choice.
struct Server {
    body: Vec<u8>,
    stop: Mutex<Option<usize>>,
    released: Condvar,
    status: Mutex<u16>,
    starts: Mutex<Vec<usize>>,
}

fn serve() -> (Arc<Server>, String) {
    // Over a megabyte: the downloader tells how far it is every megabyte, and a pause is noticed then.
    let body = (0..3_000_000u32).map(|i| (i * 31 % 251) as u8).collect();
    let server = Arc::new(Server {
        body,
        stop: Mutex::new(None),
        released: Condvar::new(),
        status: Mutex::new(200),
        starts: Mutex::new(Vec::new()),
    });
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!(
        "http://{}/model.gguf",
        listener.local_addr().expect("address")
    );
    let me = server.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let me = me.clone();
            std::thread::spawn(move || drop(me.answer(stream)));
        }
    });
    (server, url)
}

impl Server {
    fn answer(&self, mut stream: std::net::TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut from = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line
                .to_ascii_lowercase()
                .trim()
                .strip_prefix("range: bytes=")
            {
                from = v.trim_end_matches('-').parse().unwrap_or(0);
            }
        }
        lock(&self.starts).push(from);
        let status = *lock(&self.status);
        if status != 200 {
            return write!(
                stream,
                "HTTP/1.1 {status} No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
        }
        let rest = &self.body[from..];
        let line = if from > 0 {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        write!(
            stream,
            "HTTP/1.1 {line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            rest.len()
        )?;
        let at = lock(&self.stop).map_or(rest.len(), |s| s.saturating_sub(from));
        stream.write_all(&rest[..at])?;
        stream.flush()?;
        let mut stop = lock(&self.stop);
        while stop.is_some() {
            stop = self.released.wait(stop).expect("the lock");
        }
        drop(stop);
        stream.write_all(&rest[at..])
    }

    fn hold_at(&self, bytes: usize) {
        *lock(&self.stop) = Some(bytes);
    }

    fn release(&self) {
        *lock(&self.stop) = None;
        self.released.notify_all();
    }
}

/// The model of the list, fetched from the file server: its own folder and name, a few megabytes.
fn tiny(server: &Arc<Server>, url: &str) -> Rc<dyn Fn(&models::Model) -> ResolvedModel> {
    let sha256 = format!("{:x}", Sha256::digest(&server.body));
    let (size, url) = (server.body.len() as u64, url.to_owned());
    Rc::new(move |m| ResolvedModel {
        key: key_of(&m.id),
        title: m.title.clone(),
        host: Host::Web,
        source: "127.0.0.1".into(),
        page: None,
        license: None,
        gated: false,
        files: vec![ResolvedFile {
            name: m.file.path.clone(),
            folder: m.folder(),
            size,
            sha256: Some(sha256.clone()),
            url: url.clone(),
            origin: None,
        }],
    })
}

/// The Python parts without a network: nothing is missing, and a setup that is asked for succeeds at once.
pub(super) struct NoSetup;

impl Parts for NoSetup {
    fn plan(
        &self,
        _: Arc<LocalEngine>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<graft_core::SetupPlan>> + Send>>
    {
        Box::pin(async { None })
    }

    fn start(
        &self,
        engine: &LocalEngine,
    ) -> tokio::task::JoinHandle<Result<Vec<graft_core::EnvInfo>, SetupFailure>> {
        engine.handle().spawn(async { Ok(Vec::new()) })
    }
}

// ---- the rig --------------------------------------------------------------------------------------------------------

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Rig {
    hub: Entity<Hub>,
    engine: Arc<LocalEngine>,
    assistant: Assistant,
    bridge: Entity<EngineBridge>,
    server: Arc<Server>,
    url: String,
    kept: Rc<Mutex<Vec<Choice>>>,
    chosen: Rc<Mutex<usize>>,
    _dir: Dir,
}

fn pc(gib: u64) -> Pc {
    let card = Card {
        name: "NVIDIA GeForce RTX 4090".into(),
        total: gib << 30,
    };
    Pc::with(if gib == 0 { Vec::new() } else { vec![card] }, 64 << 30)
}

fn rig(name: &str, gib: u64, cx: &mut TestAppContext) -> Rig {
    let dir = std::env::temp_dir().join(format!("graft-models-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a temporary folder");
    let dir = Dir(dir);
    let config = Config {
        data_dir: dir.0.clone(),
        outputs_dir: dir.0.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, false).expect("an engine");
    cx.executor().allow_parking();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::models::downloads::install(cx);
    });
    let events = engine.subscribe();
    let bridge = cx.new(|cx| EngineBridge::new(Some(engine.clone()), Some(events), cx));
    cx.update(|cx| crate::models::downloads::attach(&bridge, cx));
    let (server, url) = serve();
    let assistant = Assistant::scripted(engine.clone(), Fake::new(Vec::new())).on(pc(gib));
    let (hub, kept, chosen) = new_hub(&bridge, &assistant, &server, &url, cx);
    Rig {
        hub,
        engine,
        assistant,
        bridge,
        server,
        url,
        kept,
        chosen,
        _dir: dir,
    }
}

type Seen = (Entity<Hub>, Rc<Mutex<Vec<Choice>>>, Rc<Mutex<usize>>);

fn new_hub(
    bridge: &Entity<EngineBridge>,
    assistant: &Assistant,
    server: &Arc<Server>,
    url: &str,
    cx: &mut TestAppContext,
) -> Seen {
    let hub = cx.new(|cx| Hub::new(bridge.clone(), Some(assistant.clone()), cx));
    let (kept, chosen) = (Rc::new(Mutex::new(Vec::new())), Rc::new(Mutex::new(0)));
    let (record, count) = (kept.clone(), chosen.clone());
    hub.update(cx, |h, _| {
        h.parts = Rc::new(NoSetup);
        h.resolver = tiny(server, url);
        h.keep = Rc::new(move |choice| {
            lock(&record).push(choice.clone());
            Ok(())
        });
    });
    cx.update(|cx| {
        cx.subscribe(&hub, move |_, e: &HubEvent, _| {
            if matches!(e, HubEvent::Chosen) {
                *lock(&count) += 1
            }
        })
        .detach();
    });
    hub.update(cx, |h, cx| h.look(cx));
    (hub, kept, chosen)
}

/// Lets the window and the downloads work until `ready` says so (20 s at most).
fn until(cx: &mut TestAppContext, what: &str, mut ready: impl FnMut(&mut TestAppContext) -> bool) {
    let start = Instant::now();
    loop {
        cx.run_until_parked();
        if ready(cx) {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "no end to: {what}"
        );
        std::thread::sleep(Duration::from_millis(15));
    }
}

fn dl(rig: &Rig, id: &str, cx: &mut TestAppContext) -> Dl {
    rig.hub.read_with(cx, |h, cx| h.dl(id, cx))
}

/// The file the server stands in for, as the downloader knows it.
fn file_of(rig: &Rig, id: &str) -> ResolvedFile {
    let model = models::model(id).expect("a model of the list");
    tiny(&rig.server, &rig.url)(model).files.remove(0)
}

/// The two files of a model of the list, as they are on disk when it is installed: the right sizes, no content.
fn install_by_size(rig: &Rig, id: &str) {
    let model = models::model(id).expect("a model of the list");
    let dir = rig.engine.download_folder().join(model.folder());
    std::fs::create_dir_all(&dir).expect("its folder");
    for f in [&model.file, &model.pictures] {
        let file = std::fs::File::create(dir.join(&f.path)).expect("a file");
        file.set_len(f.size).expect("a sparse file");
    }
}

// ---- tests ----------------------------------------------------------------------------------------------------------

#[gpui_kit::test]
fn pause_keeps_the_part_a_restart_finds_it_and_resume_goes_on_from_there(cx: &mut TestAppContext) {
    let rig = rig("pause", 24, cx);
    rig.server.hold_at(1_500_000);
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    until(
        cx,
        "a megabyte arrived",
        |cx| matches!(dl(&rig, A, cx), Dl::Running { done, .. } if done >= 1 << 20),
    );
    rig.hub.update(cx, |h, cx| h.pause(A, cx));
    rig.server.release();
    until(cx, "paused", |cx| {
        matches!(dl(&rig, A, cx), Dl::Paused { .. })
    });
    let (dir, file) = (rig.engine.download_folder(), file_of(&rig, A));
    let kept = installer::partial_bytes(&file, &dir);
    assert!((1 << 20..3_000_000).contains(&kept), "kept {kept}");
    assert!(!installer::in_place(&file, &dir));

    // Graft is closed and opened again: a new downloader and a new hub. What is left on disk is the part file.
    cx.update(|cx| {
        crate::models::downloads::install(cx);
        crate::models::downloads::attach(&rig.bridge, cx);
    });
    let (again, ..) = new_hub(&rig.bridge, &rig.assistant, &rig.server, &rig.url, cx);
    until(cx, "the folders were looked at", |cx| {
        again.read_with(cx, |h, _| h.kept.contains_key(A))
    });
    let paused = again.read_with(cx, |h, cx| h.dl(A, cx));
    assert!(
        matches!(paused, Dl::Paused { done, .. } if done == kept),
        "{paused:?}"
    );

    again.update(cx, |h, cx| h.download(A, cx));
    until(cx, "the file is whole", |_| {
        installer::in_place(&file, &dir)
    });
    let path = installer::destination(&file, &dir);
    assert_eq!(std::fs::read(path).expect("the file"), rig.server.body);
    let starts = lock(&rig.server.starts).clone();
    assert_eq!(
        starts,
        [0, kept as usize],
        "the second request asks for the rest only"
    );
    assert_eq!(
        installer::partial_bytes(&file, &dir),
        0,
        "nothing is left behind"
    );
}

#[gpui_kit::test]
fn cancel_removes_the_part_and_the_row(cx: &mut TestAppContext) {
    let rig = rig("cancel", 24, cx);
    rig.server.hold_at(1_500_000);
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    until(
        cx,
        "a megabyte arrived",
        |cx| matches!(dl(&rig, A, cx), Dl::Running { done, .. } if done >= 1 << 20),
    );
    rig.hub.update(cx, |h, cx| h.cancel(A, cx));
    rig.server.release();
    let (dir, file) = (rig.engine.download_folder(), file_of(&rig, A));
    until(cx, "the row is gone", |cx| dl(&rig, A, cx) == Dl::Idle);
    assert_eq!(
        installer::partial_bytes(&file, &dir),
        0,
        "the part file went with it"
    );
    assert!(rig.hub.read_with(cx, |h, _| !h.kept.contains_key(A)));
    // And a new download starts from the first byte.
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    until(cx, "whole", |_| installer::in_place(&file, &dir));
    assert_eq!(lock(&rig.server.starts).last(), Some(&0));
}

#[gpui_kit::test]
fn several_downloads_come_one_after_the_other(cx: &mut TestAppContext) {
    let rig = rig("queue", 24, cx);
    rig.server.hold_at(1_500_000);
    rig.hub.update(cx, |h, cx| {
        h.download(A, cx);
        h.download(B, cx);
    });
    until(cx, "the first asked the server", |_| {
        lock(&rig.server.starts).len() == 1
    });
    assert_eq!(
        dl(&rig, B, cx),
        Dl::Waiting,
        "the second waits for the first"
    );
    assert_eq!(
        lock(&rig.server.starts).len(),
        1,
        "it has not asked the server"
    );
    rig.server.release();
    let (dir, a, b) = (
        rig.engine.download_folder(),
        file_of(&rig, A),
        file_of(&rig, B),
    );
    until(cx, "both are whole", |_| {
        installer::in_place(&a, &dir) && installer::in_place(&b, &dir)
    });
    assert_eq!(lock(&rig.server.starts).len(), 2);
}

#[gpui_kit::test]
fn a_download_that_fails_says_why_and_retry_goes_again(cx: &mut TestAppContext) {
    let rig = rig("failed", 24, cx);
    *lock(&rig.server.status) = 404;
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    until(cx, "it failed", |cx| {
        matches!(dl(&rig, A, cx), Dl::Failed(_))
    });
    let Dl::Failed(why) = dl(&rig, A, cx) else {
        unreachable!()
    };
    assert!(why.contains("404") || why.contains("gone"), "{why}");
    *lock(&rig.server.status) = 200;
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    let (dir, file) = (rig.engine.download_folder(), file_of(&rig, A));
    until(cx, "whole", |_| installer::in_place(&file, &dir));
}

#[gpui_kit::test]
fn not_enough_room_is_said_with_both_numbers_and_nothing_starts(cx: &mut TestAppContext) {
    let rig = rig("room", 24, cx);
    // A file larger than any disk.
    let small = tiny(&rig.server, &rig.url);
    rig.hub.update(cx, |h, _| {
        h.resolver = Rc::new(move |m| {
            let mut model = small(m);
            model.files[0].size = 1 << 60;
            model
        });
    });
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    let Dl::Failed(why) = dl(&rig, A, cx) else {
        panic!("{:?}", dl(&rig, A, cx))
    };
    assert!(why.contains("needed") && why.contains("free"), "{why}");
    assert!(
        lock(&rig.server.starts).is_empty(),
        "the server was not asked"
    );
}

#[gpui_kit::test]
fn the_python_parts_and_the_model_each_fail_once_and_retry_repeats_only_what_failed(
    cx: &mut TestAppContext,
) {
    let rig = rig("setup", 24, cx);
    install_by_size(&rig, A);
    rig.hub.update(cx, |h, cx| h.look_at_files(cx));
    until(cx, "the model is seen", |cx| {
        rig.hub.read_with(cx, |h, _| h.here.contains(A))
    });
    // Python is on its way, and fails.
    rig.hub.update(cx, |h, cx| {
        h.python = Python::Running {
            done: 0,
            total: 1 << 20,
        };
        h.set_up_and_start(A, cx);
    });
    assert_eq!(
        rig.assistant.choice(),
        Choice::Recommended,
        "nothing is started before both are here"
    );
    let failure = SetupFailure {
        kind: graft_core::FailureKind::Other,
        title: "No connection".into(),
        hint: "Check the network and retry".into(),
        detail: String::new(),
    };
    rig.hub
        .update(cx, |h, cx| h.python_done(Ok(Err(failure)), cx));
    let failed = rig.hub.read_with(cx, |h, _| h.python.clone());
    assert!(matches!(failed, Python::Failed { ref title, .. } if title == "No connection"));
    assert_eq!(rig.assistant.choice(), Choice::Recommended);
    assert_eq!(
        rig.hub
            .read_with(cx, |h, _| h.starting().map(str::to_owned))
            .as_deref(),
        Some(A)
    );
    assert_eq!(
        dl(&rig, A, cx),
        Dl::Idle,
        "the model is kept, not fetched again"
    );
    assert!(lock(&rig.server.starts).is_empty());
    // Retry: only Python goes again (the model is here), and the model answers.
    rig.hub.update(cx, |h, cx| h.retry(A, cx));
    until(cx, "the model is chosen", |_| {
        rig.assistant.choice() == Choice::Listed(A.into())
    });
    assert!(
        lock(&rig.server.starts).is_empty(),
        "the model was not downloaded again"
    );
    assert_eq!(
        *lock(&rig.kept),
        [Choice::Listed(A.into())],
        "and it is kept"
    );
    assert_eq!(
        rig.hub.read_with(cx, |h, _| h.python.clone()),
        Python::Ready
    );
    assert_eq!(*lock(&rig.chosen), 1, "the panel was told once");
}

#[gpui_kit::test]
fn a_file_that_is_no_language_model_is_refused_in_words_and_changes_nothing(
    cx: &mut TestAppContext,
) {
    let rig = rig("file", 24, cx);
    let notes = rig.engine.download_folder().join("notes.txt");
    std::fs::create_dir_all(notes.parent().expect("a folder")).expect("it");
    std::fs::write(&notes, "hello").expect("a file");
    let said = graft_core::language_model(&notes).map(|_| ());
    rig.hub
        .update(cx, |h, cx| h.file_checked(notes.clone(), said, cx));
    let said = rig
        .hub
        .read_with(cx, |h, _| h.said.clone())
        .expect("a sentence");
    assert!(
        said.contains("notes.txt") && said.contains("no language model"),
        "{said}"
    );
    assert_eq!(rig.assistant.choice(), Choice::Recommended);
    assert!(lock(&rig.kept).is_empty() && *lock(&rig.chosen) == 0);
}

#[gpui_kit::test]
fn a_choice_reaches_the_assistant_the_config_and_the_panel(cx: &mut TestAppContext) {
    let rig = rig("choice", 24, cx);
    rig.hub.update(cx, |h, cx| {
        h.use_choice(Choice::Listed("gemma-4-12b".into()), cx)
    });
    assert_eq!(rig.assistant.choice(), Choice::Listed("gemma-4-12b".into()));
    assert_eq!(*lock(&rig.kept), [Choice::Listed("gemma-4-12b".into())]);
    assert_eq!(*lock(&rig.chosen), 1);
    // The user's own file, and a program of their own.
    let file = PathBuf::from("/models/mine.gguf");
    rig.hub
        .update(cx, |h, cx| h.use_choice(Choice::File(file.clone()), cx));
    assert_eq!(rig.assistant.choice(), Choice::File(file));
    assert_eq!(*lock(&rig.chosen), 2);
}

#[gpui_kit::test]
fn the_first_screen_offers_what_the_card_runs_and_nothing_without_a_card(cx: &mut TestAppContext) {
    let big = rig("card", 24, cx);
    until(cx, "the PC was asked", |cx| {
        big.hub.read_with(cx, |h, _| h.pc.is_some())
    });
    let target = big
        .hub
        .read_with(cx, |h, _| h.target().map(|m| m.id.clone()));
    assert_eq!(target.as_deref(), Some("qwen3.8-27b"));
    let badged = |rig: &Rig, cx: &mut TestAppContext| {
        rig.hub.read_with(cx, |h, _| {
            let (pc, model) = (h.pc.as_ref().expect("the PC"), h.target().expect("a model"));
            super::first::recommended_here(pc, model)
        })
    };
    assert!(badged(&big, cx), "the recommended model says so");
    // A model the user named in the list is the one offered, and it is not called recommended.
    big.assistant.use_model(Choice::Listed(B.into()));
    assert_eq!(
        big.hub
            .read_with(cx, |h, _| h.target().map(|m| m.id.clone()))
            .as_deref(),
        Some(B)
    );
    assert!(
        !badged(&big, cx),
        "the chosen model is not the recommended one"
    );

    let none = rig("no-card", 0, cx);
    until(cx, "the PC was asked", |cx| {
        none.hub.read_with(cx, |h, _| h.pc.is_some())
    });
    assert!(
        none.hub.read_with(cx, |h, _| h.target().is_none()),
        "no card, no model to offer"
    );
    none.assistant.use_model(Choice::Listed(B.into()));
    assert!(
        none.hub.read_with(cx, |h, _| h.target().is_none()),
        "nor the one chosen on a PC with a card"
    );
}

/// A press on a row that is not here, by the mouse or Enter, starts nothing: up to 33 GB hang on it. Its button does.
#[gpui_kit::test]
fn only_the_download_button_starts_a_download(cx: &mut TestAppContext) {
    let rig = rig("row", 24, cx);
    until(cx, "the PC was asked", |cx| {
        rig.hub.read_with(cx, |h, _| h.pc.is_some())
    });
    let away = rig.hub.read_with(cx, |h, cx| {
        let mut all = h.items(None, cx).into_iter();
        let is = |i: &super::list::Item| i.pick == super::list::Pick::Listed(A.into());
        all.find(is).expect("it is listed")
    });
    rig.hub.update(cx, |h, cx| h.pick(&away, cx));
    cx.run_until_parked();
    assert_eq!(dl(&rig, A, cx), Dl::Idle);
    assert!(rig.engine.preparations().is_empty());
    assert_eq!(rig.assistant.choice(), Choice::Recommended);
    rig.hub.update(cx, |h, cx| h.download(A, cx));
    assert_ne!(dl(&rig, A, cx), Dl::Idle);
}
