//! The one download path, pressed through a real window: a server on this PC sends small files, nothing comes from the
//! network.

use super::*;
use crate::bridge::EngineBridge;
use crate::models::demo;
use crate::models::panel::{Line, ModelsPanel, Page};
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
    panel: Entity<ModelsPanel>,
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
    let mut panel = None;
    let (_, cx) = cx.add_window_view(|_, cx| {
        let view = cx.new(|cx| ModelsPanel::new(bridge.clone(), cx));
        panel = Some(view.clone());
        Root(view)
    });
    let (asked, url) = serve();
    Bench {
        engine,
        bridge,
        panel: panel.expect("made with the window"),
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
    // It stands in the panel's list until Clear list; what was on screen stayed where it was.
    b.panel.update(b.cx, |p, cx| {
        p.list.scroll_to(ListOffset::default());
        cx.notify();
    });
    b.click("downloads-clear");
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
        let b = bench(if over { "stays" } else { "shows" }, cx);
        b.cx.run_until_parked();
        let at = if over {
            point(px(60.), px(60.))
        } else {
            point(px(-5.), px(-5.))
        };
        b.cx.simulate_mouse_move(at, None, Modifiers::none());
        let (p, _) = demo::downloads(0).swap_remove(0);
        b.engine.show_preparation(p);
        let start = Instant::now();
        while b.bridge.read_with(b.cx, |x, _| x.downloads().is_empty()) {
            assert!(start.elapsed() < Duration::from_secs(20), "no event");
            b.cx.run_until_parked();
            std::thread::sleep(Duration::from_millis(5));
        }
        b.cx.run_until_parked();
        let top = b.panel.read_with(b.cx, |p, _| {
            assert!(
                p.lines
                    .contains(&Line::Body(crate::models::panel::Group::Downloads))
            );
            p.list.logical_scroll_top().item_ix
        });
        assert_eq!(top > 0, over);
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

/// H7: Down goes into the list, Return folds and opens, Escape clears the search before it leaves.
#[gpui_kit::test]
fn the_panel_works_with_the_keyboard(cx: &mut TestAppContext) {
    let b = bench("keys", cx);
    let search = b.panel.update_in(b.cx, |p, window, cx| {
        let search = p.search_state(window, cx);
        window.focus(&search.read(cx).focus_handle(cx), cx);
        search
    });
    b.cx.run_until_parked();
    assert_eq!(b.panel.read_with(b.cx, |p, _| p.cursor), None);
    b.cx.simulate_keystrokes("down");
    let (at, before) = b.panel.read_with(b.cx, |p, _| (p.cursor, p.lines.len()));
    let first = b.panel.read_with(b.cx, |p, _| {
        p.lines
            .iter()
            .position(|l| matches!(l, Line::Heading { .. }))
    });
    assert_eq!(at, first, "the first heading");
    b.cx.simulate_keystrokes("enter");
    let after = b.panel.read_with(b.cx, |p, _| p.lines.len());
    assert!(after < before, "it folded: {before} to {after}");
    b.cx.simulate_keystrokes("space up");
    let typing = search.read_with(b.cx, |s, cx| s.focus_handle(cx));
    b.cx.update(|window, _| assert!(typing.is_focused(window), "Up leads back to the search"));

    b.cx.simulate_input("anima");
    assert_eq!(b.panel.read_with(b.cx, |p, _| p.query.clone()), "anima");
    b.cx.simulate_keystrokes("escape");
    b.panel.read_with(b.cx, |p, _| {
        assert!(p.query.is_empty() && p.page == Page::List);
    });
    b.cx.update(|window, _| assert!(typing.is_focused(window), "the first Escape stays"));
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
