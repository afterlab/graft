//! The user's own templates on the Start page: where they stand, what finds them, and that hundreds cost nothing.

use gpui_kit::TestAppContext;
use graft_core::templates::own::{self, Own, OwnList};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

use super::tests::{Dir, page};
use crate::bridge::EngineBridge;

fn made(dir: &Dir, name: &str, about: &str) -> Own {
    Own {
        path: dir.0.join("templates").join(format!("{name}.graft")),
        title: name.into(),
        description: about.into(),
        tags: Vec::new(),
        models: Vec::new(),
        files: Vec::new(),
        picture: None,
        saved: SystemTime::now(),
    }
}

fn list(templates: Vec<Own>, broken: Vec<own::Broken>) -> OwnList {
    OwnList { templates, broken }
}

#[gpui_kit::test]
fn they_stand_before_grafts_own(cx: &mut TestAppContext) {
    let dir = Dir::new("yours");
    let mut p = page(&dir, cx);
    assert!(p.at("start-how").is_some(), "how to make one");
    assert!(p.at("start-yours").is_none(), "no group without one");
    let broken = own::Broken {
        path: PathBuf::from("x.graft"),
        title: "Torn".into(),
        why: "it ends too early".into(),
    };
    let mine = vec![made(&dir, "Kiosk", "for the winter fair"), made(&dir, "Poster", "")];
    p.start.update(p.cx, |s, cx| s.know_yours(list(mine, vec![broken]), cx));
    p.draw();
    assert!(p.at("start-how").is_none());
    let (own, graft) = (p.at("template yours/Kiosk").unwrap(), p.at("start-all").unwrap());
    assert!(own.top() < graft.top());
    let found = |p: &mut super::tests::Page, query: &str| {
        let query = query.to_owned();
        p.start.update(p.cx, |s, cx| s.look_for(&query, cx));
        p.start.read_with(p.cx, |s, cx| s.found_yours(cx).iter().map(|t| t.title.clone()).collect::<Vec<_>>())
    };
    assert_eq!(found(&mut p, "winter kiosk"), ["Kiosk"]);
    assert_eq!(found(&mut p, "poster"), ["Poster"]);
    assert!(found(&mut p, "nothing like it").is_empty());
}

/// Five hundred are listed a part at a time: the page draws as fast as with a few.
#[gpui_kit::test]
fn hundreds_are_drawn_a_part_at_a_time(cx: &mut TestAppContext) {
    let dir = Dir::new("yours-many");
    let mut p = page(&dir, cx);
    let many = (0..500).map(|i| made(&dir, &format!("t{i}"), "a description")).collect();
    p.start.update(p.cx, |s, cx| s.know_yours(list(many, Vec::new()), cx));
    let clock = |p: &mut super::tests::Page| {
        let started = Instant::now();
        p.draw();
        started.elapsed()
    };
    let home = clock(&mut p);
    assert!(p.at("template yours/t0").is_some() && p.at("template yours/t30").is_none());
    p.start.update_in(p.cx, |s, window, cx| s.show_yours(window, cx));
    let all = clock(&mut p);
    assert!(p.at("template yours/t59").is_some() && p.at("template yours/t60").is_none());
    assert!(p.at("start-more").is_some());
    eprintln!("500 templates: the page {home:?}, Yours {all:?}");
    assert!(home < Duration::from_secs(5) && all < Duration::from_secs(10), "{home:?} {all:?}");
}

/// Without an engine there is no folder, and nothing fails.
#[gpui_kit::test]
fn without_an_engine_there_are_none(cx: &mut TestAppContext) {
    use gpui_kit::AppContext as _;
    let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
    let yours = cx.update(|cx| super::yours::of(&bridge, cx));
    yours.update(cx, |y, cx| y.reload(cx));
    cx.run_until_parked();
    assert!(yours.read_with(cx, |y, _| y.is_empty() && y.dir().is_none()));
}
