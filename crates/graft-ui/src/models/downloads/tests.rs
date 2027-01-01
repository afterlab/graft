//! The one download path, pressed through a real window: a server on this PC sends small files, nothing comes from the
//! network.

use super::*;
use crate::bridge::EngineBridge;
use crate::models::ModelsPanel;
use crate::models::demo;
use crate::models::words::Press;
use crate::widgets::text_button;
use core::prelude::v1::test;
use graft_core::sources::{Host, ResolvedFile, ResolvedModel};
use graft_core::{Config, DownloadRequest, DownloadWhat, EngineApi as _, LocalEngine};
use graft_types::LicenseTerms;
use std::io::{BufRead as _, Write as _};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const NAME: &str = "words.bin";

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

struct Bench<'a> {
    engine: Arc<LocalEngine>,
    bridge: Entity<EngineBridge>,
    asked: Arc<AtomicUsize>,
    url: String,
    cx: &'a mut VisualTestContext,
    _dir: Dir,
}

/// A window with the Models panel and the dialogs over it.
struct Root(Entity<ModelsPanel>);

impl Render for Root {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .relative()
            .size_full()
            .child(self.0.clone())
            .children(crate::dialog::layer(window, cx))
    }
}

/// Sends a megabyte to everyone, and counts them.
fn serve() -> (Arc<AtomicUsize>, String) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    let asked = Arc::new(AtomicUsize::new(0));
    let count = asked.clone();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            count.fetch_add(1, Ordering::Relaxed);
            let mut lines = std::io::BufReader::new(stream.try_clone().expect("a copy")).lines();
            while lines.next().is_some_and(|l| l.is_ok_and(|l| !l.is_empty())) {}
            let body = vec![b'a'; 1 << 20];
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .ok();
            stream.write_all(&body).ok();
        }
    });
    (asked, url)
}

fn bench<'a>(name: &str, cx: &'a mut TestAppContext) -> Bench<'a> {
    let dir = std::env::temp_dir().join(format!("graft-dl-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).expect("a folder");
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
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let events = engine.subscribe();
    let bridge = cx.new(|cx| EngineBridge::new(Some(engine.clone()), Some(events), cx));
    let (_, cx) =
        cx.add_window_view(|_, cx| Root(cx.new(|cx| ModelsPanel::new(bridge.clone(), cx))));
    let (asked, url) = serve();
    Bench {
        engine,
        bridge,
        asked,
        url,
        cx,
        _dir: dir,
    }
}

impl Bench<'_> {
    fn link(&self, terms: LicenseTerms) -> DownloadRequest {
        let model = ResolvedModel {
            key: "web:words".into(),
            title: "Words".into(),
            host: Host::Web,
            source: "example.com".into(),
            page: None,
            license: Some(demo::licence(terms)),
            gated: false,
            files: vec![ResolvedFile {
                name: NAME.into(),
                folder: "loras".into(),
                size: 1 << 20,
                sha256: None,
                url: format!("{}/{NAME}", self.url),
                origin: None,
            }],
        };
        DownloadRequest::new("Words", DownloadWhat::Link(model))
    }

    fn until(&mut self, what: &str, mut ready: impl FnMut(&mut Self) -> bool) {
        let start = Instant::now();
        loop {
            self.cx.run_until_parked();
            if ready(self) {
                return;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "no {what}");
            std::thread::sleep(Duration::from_millis(15));
        }
    }

    fn sees(&mut self, what: &'static str) -> bool {
        self.cx.run_until_parked();
        self.cx.debug_bounds(what).is_some()
    }

    fn click(&mut self, what: &'static str) {
        self.cx.run_until_parked();
        let at = self.cx.debug_bounds(what);
        let at = at.unwrap_or_else(|| panic!("{what} is not drawn"));
        self.cx.simulate_click(at.center(), Modifiers::none());
    }

    fn here(&self) -> bool {
        let dir = self.engine.download_folder();
        dir.join("loras").join(NAME).is_file()
    }
}

/// H6: a free licence starts at the first press, one with limits asks once, and nothing is fetched before the answer.
#[gpui_kit::test]
fn a_licence_with_limits_is_the_only_question(cx: &mut TestAppContext) {
    let mut b = bench("ask", cx);
    let req = b.link(LicenseTerms::Limits);
    b.cx.update(|window, cx| download(req.clone(), window, cx));
    b.until("question", |b| b.sees("download-main"));
    assert_eq!(b.asked.load(Ordering::Relaxed), 0);
    b.click("download-cancel");
    assert!(!b.sees("download-main"));
    let listed = b.bridge.read_with(b.cx, |x, _| x.downloads().len());
    assert_eq!((listed, b.asked.load(Ordering::Relaxed)), (0, 0));

    b.cx.update(|window, cx| download(req, window, cx));
    b.until("question", |b| b.sees("download-main"));
    b.click("download-main");
    b.until("file", |b| b.here());
    b.until("end", |b| {
        b.bridge
            .read_with(b.cx, |x, _| x.downloads()[0].state == PrepareState::Done)
    });
    // It stands in the list of the downloads until Clear list.
    let listed = b.bridge.read_with(b.cx, |x, _| x.downloads().len());
    assert_eq!(listed, 1);
    b.cx.update(|_, cx| clear(cx));
    let listed = b.bridge.read_with(b.cx, |x, _| x.downloads().len());
    assert!(listed == 0 && b.here());

    std::fs::remove_file(b.engine.download_folder().join("loras").join(NAME)).expect("removed");
    let free = b.link(LicenseTerms::Free);
    b.cx.update(|window, cx| download(free, window, cx));
    b.until("file", |b| {
        assert!(!b.sees("download-main"), "nothing to ask");
        b.here()
    });
}

/// H3: the list does not move away under the pointer; a download that begins elsewhere shows at the top.
#[gpui_kit::test]
fn the_list_stays_under_the_pointer(cx: &mut TestAppContext) {
    for over in [true, false] {
        let mut b = bench(if over { "stays" } else { "shows" }, cx);
        // Low enough that the list is longer than the window.
        b.cx.simulate_resize(size(px(320.0), px(260.0)));
        let shelf = b.cx.update(|_, cx| crate::models::shelf::of(&b.bridge, cx));
        b.until("library", |b| shelf.read_with(b.cx, |s, _| s.quiet()));
        let all = crate::models::library::installed::tests::some();
        let cards = crate::models::library::catalog::tests::all();
        shelf.update(b.cx, |s, cx| s.preset(cards, all, cx));
        b.cx.run_until_parked();
        let at = if over {
            point(px(60.), px(60.))
        } else {
            point(px(-5.), px(-5.))
        };
        b.cx.simulate_mouse_move(at, None, Modifiers::none());
        let row = "side-model:p/photo";
        let before = b.cx.debug_bounds(row).expect("it is drawn").top();
        let (p, _) = demo::downloads(0).swap_remove(0);
        b.engine.show_preparation(p);
        b.until("download", |b| {
            b.bridge.read_with(b.cx, |x, _| !x.downloads().is_empty())
        });
        for _ in 0..3 {
            b.cx.update(|window, _| window.refresh());
            b.cx.run_until_parked();
        }
        let after = b.cx.debug_bounds(row).map(|r| r.top());
        let moved = after.is_none_or(|after| (after - before).abs() > px(1.0));
        assert_eq!(moved, !over, "{before:?} {after:?}");
    }
}

/// Cancel throws half a file away, so it asks; with nothing here it does not.
#[gpui_kit::test]
fn cancel_asks_only_when_something_has_come(cx: &mut TestAppContext) {
    let mut b = bench("cancel", cx);
    for (at, asks) in [(4, true), (2, false)] {
        let (p, _) = demo::downloads(0).swap_remove(at);
        b.cx.update(|window, cx| press(&p, &Press::Cancel, window, cx));
        assert_eq!(b.sees("ask-main"), asks, "{}", p.title);
        if asks {
            b.click("ask-cancel");
        }
    }
}

/// M2, M3: a row reads the list, so it follows a download and is itself again after it.
#[gpui_kit::test]
fn a_row_follows_its_download(cx: &mut TestAppContext) {
    let b = bench("row", cx);
    let states = [
        (PrepareState::Downloading, true),
        (PrepareState::Paused, true),
        (PrepareState::Failed, true),
        (PrepareState::Cancelled, false),
        (PrepareState::Done, false),
    ];
    let (mut p, _) = demo::downloads(0).swap_remove(4);
    let (plugin, model) = (p.files[0].plugin.clone(), p.files[0].model.clone());
    for (state, shown) in states {
        p.state = state;
        p.id = format!("{state:?}");
        b.engine.clear_downloads();
        b.engine.show_preparation(p.clone());
        b.cx.run_until_parked();
        b.bridge.update(b.cx, |x, cx| x.refresh_downloads(cx));
        let only = b.cx.read(|cx| live(&plugin, &model, cx));
        assert_eq!(
            only.is_some_and(|l| l.download.id == p.id),
            shown,
            "{state:?}"
        );
        // The next state replaces this one.
        b.engine
            .control_preparation(&p.id, graft_core::PrepareAction::Cancel)
            .ok();
        b.engine.clear_downloads();
    }
}

/// The row of a download whose record could not be read has no files, and is listed all the same.
#[test]
fn a_lost_download_is_listed_with_its_reason() {
    let (mut p, _) = demo::downloads(0).swap_remove(4);
    p.files.clear();
    p.python = None;
    p.state = PrepareState::Cancelled;
    p.problems = vec!["Graft could not read it.".to_owned()];
    let all = [p];
    let (open, over) = super::sorted(&all);
    assert!(open.is_empty() && over.len() == 1);
    assert_eq!(
        crate::models::words::standing(over[0]).line,
        "Graft could not read it."
    );
}

struct Buttons(Rc<std::cell::Cell<u32>>);

impl Render for Buttons {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let press = |by: u32| {
            let n = self.0.clone();
            move |_: &ClickEvent, _: &mut Window, _: &mut App| n.set(n.get() + by)
        };
        let kind = crate::widgets::ButtonKind::Primary;
        div()
            .child(text_button("words-off", "Off", false, false).on_click(press(100)))
            .child(crate::widgets::button("frame-off", "Off", kind, false).on_click(press(100)))
            .child(text_button("words-on", "On", false, true).on_click(press(1)))
    }
}

/// H4: a button that looks disabled is disabled, whatever its caller put on it.
#[gpui_kit::test]
fn a_disabled_button_does_nothing(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
    });
    let pressed = Rc::new(std::cell::Cell::new(0));
    let (_, cx) = cx.add_window_view(|_, _| Buttons(pressed.clone()));
    cx.run_until_parked();
    for name in ["words-off", "frame-off", "words-on"] {
        let at = cx.debug_bounds(name).expect("drawn").center();
        cx.simulate_click(at, Modifiers::none());
    }
    assert_eq!(pressed.get(), 1);
}

#[test]
fn the_running_ones_come_first_and_the_last_finished_leads_its_list() {
    let all: Vec<Preparation> = demo::downloads(0).into_iter().map(|(p, _)| p).collect();
    let (open, over) = sorted(&all);
    assert!(
        open[..4]
            .iter()
            .all(|p| p.state == PrepareState::Downloading)
    );
    assert_eq!(over[0].title, "Z-Image Turbo");
    assert_eq!(open.len() + over.len(), all.len());
}
