//! The Start page in a window: what it recommends, what the keyboard reaches, and that nothing on it is a dead end.

use gpui_kit::{
    AppContext as _, Entity, KeyUpEvent, Keystroke, Pixels, TestAppContext, VisualTestContext, px, size,
};
use gpui_kit::component::Root;
use graft_core::{CardModel, CardVersionInfo, Fit, ModelCardInfo, PreparePlan, PreparePython};
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use super::first::{Step, Steps, choices, key_of, recommended};
use super::sections::Section;
use super::templates::templates;
use super::{RecentStore, StartEvent, StartScreen};
use crate::bridge::EngineBridge;

fn card(id: &str, template: &str, fit: Fit) -> ModelCardInfo {
    ModelCardInfo {
        plugin: "graft-core".into(),
        id: id.into(),
        title: id.to_uppercase(),
        maker: "Somebody".into(),
        section: "pictures".into(),
        summary: "Photos and pictures".into(),
        tags: Vec::new(),
        pick: true,
        versions: vec![CardVersionInfo {
            label: "int8".into(),
            models: vec![CardModel {
                plugin: "graft-core".into(),
                model: id.into(),
                title: id.into(),
                bytes: 8 << 30,
                left_bytes: 8 << 30,
                installed: None,
                downloading: false,
                needs_token: false,
                license: None,
                page: None,
            }],
            parts: Vec::new(),
            template: Some(template.into()),
            bytes: 8 << 30,
            download_bytes: 8 << 30,
            card_bytes: 10 << 30,
            fit,
            why: "the best that fits your card".into(),
            by_hand: false,
            installed: false,
            missing: Vec::new(),
        }],
        recommended: 0,
        extras: Vec::new(),
        installed: false,
        ready: false,
        downloading: false,
        needs_token: false,
        license: None,
        terms: None,
    }
}

fn library(fit: Fit) -> Vec<ModelCardInfo> {
    vec![
        card("sd-1-5", "sd15-text-to-image", if fit == Fit::Slower { Fit::Fits } else { fit }),
        card("qwen-image-edit", "qwen-image-edit", fit),
        card("sdxl", "sdxl-text-to-image", fit),
        card("z-image-turbo", "zimage-turbo", fit),
    ]
}

#[test]
fn the_first_model_is_one_this_pc_holds() {
    let all = templates();
    let of = |name: &str| all.iter().find(|t| t.name == name).map(|t| Section::of(&t.tags));
    let pick = |cards: &[ModelCardInfo]| recommended(&choices(cards, &of)).map(|c| c.id.clone()).unwrap();
    assert_eq!(pick(&library(Fit::Fits)), "z-image-turbo");
    assert_eq!(pick(&library(Fit::Slower)), "sd-1-5", "a small card: the one that fits it");
    let mut none = library(Fit::NoCard);
    none[0].versions[0].fit = Fit::Processor;
    assert_eq!(pick(&none), "sd-1-5", "no card: the one that runs without");
    let mut one = library(Fit::Fits);
    one[2].ready = true;
    assert_eq!(pick(&one), "sdxl", "what is here needs no download");
    let mut gated = library(Fit::Fits);
    gated[3].needs_token = true;
    assert_eq!(pick(&gated), "sdxl", "nobody new has a token");
    let cards = library(Fit::Fits);
    assert_eq!(choices(&cards, &of).len(), 3, "a model that edits pictures needs one first");
}

#[test]
fn the_steps_say_what_is_still_to_come() {
    let mut plan = PreparePlan::default();
    let done = Steps { python: Step::Done, model: Step::Done };
    assert_eq!(Steps::of_plan(&plan), done);
    plan.python = Some(PreparePython { bytes: 7, ..Default::default() });
    assert_eq!(Steps::of_plan(&plan).python, Step::Open(7));
}

pub(super) struct Dir(pub(super) PathBuf);

impl Dir {
    pub(super) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-start-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) struct Page<'a> {
    pub(super) start: Entity<StartScreen>,
    heard: Rc<RefCell<Vec<StartEvent>>>,
    pub(super) cx: &'a mut VisualTestContext,
}

pub(super) fn page<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> Page<'a> {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
    let store = RecentStore::in_dir(&dir.0);
    let mut made = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let start = cx.new(|cx| StartScreen::new(bridge, store, cx));
        made = Some(start.clone());
        Root::new(start, window, cx)
    });
    let start = made.unwrap();
    let heard = Rc::new(RefCell::new(Vec::new()));
    let ears = heard.clone();
    cx.update(|_, cx| cx.subscribe(&start, move |_, e: &StartEvent, _| ears.borrow_mut().push(e.clone())).detach());
    let mut page = Page { start, heard, cx };
    page.size(1600.0, 1000.0);
    page.start.update_in(page.cx, |s, window, cx| {
        s.refresh(cx);
        window.focus(&s.focus, cx);
    });
    page.draw();
    page
}

impl Page<'_> {
    pub(super) fn draw(&mut self) {
        for _ in 0..3 {
            self.cx.run_until_parked();
            self.cx.update(|window, _| window.refresh());
        }
        self.cx.run_until_parked();
    }

    fn size(&mut self, w: f32, h: f32) {
        self.cx.simulate_resize(size(px(w), px(h)));
        self.draw();
    }

    fn key(&mut self, key: &'static str) {
        self.cx.simulate_keystrokes(key);
        let keystroke = Keystroke::parse(key).unwrap();
        self.cx.simulate_event(KeyUpEvent { keystroke });
        self.draw();
    }

    pub(super) fn at(&mut self, id: &'static str) -> Option<gpui_kit::Bounds<Pixels>> {
        self.cx.debug_bounds(id)
    }

    fn has_keyboard(&mut self, card: &str) -> bool {
        let part = self.start.update(self.cx, |s, cx| s.follow.part(card.to_owned(), cx));
        self.cx.update(|window, _| part.is_focused(window))
    }

    fn opened(&self) -> Option<String> {
        match self.heard.borrow().last() {
            Some(StartEvent::Open { graph, .. } | StartEvent::First { graph, .. }) => Some(graph.meta.title.clone()),
            _ => None,
        }
    }
}

fn workflow(dir: &Dir, name: &str) -> PathBuf {
    let all = templates();
    let path = dir.0.join(format!("{name}.graft"));
    std::fs::write(&path, all[0].graph.to_json_pretty()).unwrap();
    graft_types::docfile::canonical(path)
}

#[gpui_kit::test]
fn the_last_workflow_is_the_first_card_and_opens_by_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("recent");
    let store = RecentStore::in_dir(&dir.0);
    let (old, new) = (workflow(&dir, "old"), workflow(&dir, "new"));
    store.push(&old, "");
    store.push(&new, "");
    let mut p = page(&dir, cx);
    let first = format!("recent {}", new.display());
    let second = format!("recent {}", old.display());
    for _ in 0..30 {
        if p.has_keyboard(&first) {
            break;
        }
        p.key("tab");
    }
    assert!(p.has_keyboard(&first), "Tab reaches it");
    p.key("right");
    assert!(p.has_keyboard(&second), "the arrows go on");
    p.key("left");
    p.key("enter");
    let heard = p.heard.borrow();
    assert!(matches!(heard.last(), Some(StartEvent::Open { source: Some(s), .. }) if *s == new), "{heard:?}");
}

#[gpui_kit::test]
fn a_search_finds_what_it_says_and_escape_goes_back(cx: &mut TestAppContext) {
    let dir = Dir::new("search");
    let mut p = page(&dir, cx);
    let field = p.at("input").or(p.at("start-open")).unwrap();
    assert!(field.size.width > px(0.0));
    let search = p.start.update_in(p.cx, |s, window, cx| s.search_field(window, cx));
    p.start.update_in(p.cx, |_, window, cx| search.update(cx, |s, cx| s.focus(window, cx)));
    p.cx.simulate_input("clone voice");
    p.draw();
    let found: Vec<String> = p.start.read_with(p.cx, |s, _| s.found().iter().map(|t| t.name.clone()).collect());
    assert!(found.contains(&"qwen3-tts-clone".to_owned()) && found.len() < 10, "{found:?}");
    assert!(p.at("template qwen3-tts-clone").is_some());
    // Escape empties the field first, and closes the page after that.
    p.key("escape");
    assert!(p.heard.borrow().is_empty());
    assert!(p.at("start-all").is_some(), "the whole page again");
    p.key("escape");
    assert!(matches!(p.heard.borrow().last(), Some(StartEvent::Dismissed)));
    p.cx.simulate_input("sdxl text to image");
    p.draw();
    p.key("enter");
    assert_eq!(p.opened().as_deref(), Some("SDXL text to image"), "Enter takes the best match");
}

#[gpui_kit::test]
fn somebody_new_gets_one_way_to_a_picture(cx: &mut TestAppContext) {
    let dir = Dir::new("first");
    let mut p = page(&dir, cx);
    p.start.update(p.cx, |s, cx| s.know(library(Fit::Fits), cx));
    p.draw();
    assert!(p.at("first-model").is_some() || p.at("first-wait").is_some());
    // Without an engine nothing can be found out; with a plan the card says how much comes.
    let key = key_of(&library(Fit::Fits)[3]);
    let plan = PreparePlan {
        python: Some(PreparePython { bytes: 1 << 30, ..Default::default() }),
        download_bytes: 9 << 30,
        ..Default::default()
    };
    p.start.update(p.cx, |s, cx| s.know_plan(key.clone(), Ok(plan), cx));
    p.draw();
    assert!(p.at("first-get").is_some());
    // Everything is here: the button goes on to the workflow.
    p.start.update(p.cx, |s, cx| s.know_plan(key.clone(), Ok(PreparePlan::default()), cx));
    p.draw();
    let open = p.at("first-open").unwrap();
    p.cx.simulate_click(open.center(), Default::default());
    assert_eq!(p.opened().as_deref(), Some("Z-Image Turbo text to image"));
    assert!(matches!(p.heard.borrow().last(), Some(StartEvent::First { write: true, .. })), "with the cursor in the prompt");
    // What went wrong is no dead end either.
    p.start.update(p.cx, |s, cx| s.know_plan(key, Err("no".into()), cx));
    p.draw();
    assert!(p.at("first-open").is_some());
    let not_now = p.at("first-not-now").unwrap();
    p.cx.simulate_click(not_now.center(), Default::default());
    p.draw();
    assert!(p.at("first-open").is_none());
    assert!(RecentStore::in_dir(&dir.0).no_first_picture(), "and it stays away");
}

#[gpui_kit::test]
fn the_page_fits_every_window(cx: &mut TestAppContext) {
    let dir = Dir::new("sizes");
    let mut p = page(&dir, cx);
    for (w, h, nav) in [(1600.0, 1000.0, true), (1100.0, 700.0, true), (560.0, 600.0, false), (400.0, 500.0, false)] {
        p.size(w, h);
        assert_eq!(p.at("start-docs").is_some(), nav, "{w}");
        for id in ["start-open", "start-new", "start-all"] {
            let b = p.at(id).unwrap();
            assert!(b.left() >= px(0.0) && b.right() <= px(w), "{id} at {w}: {b:?}");
        }
        let cards: Vec<_> = p.start.read_with(p.cx, |s, _| s.templates.iter().map(|t| format!("template {}", t.name)).collect());
        let widest = cards.into_iter().filter_map(|c| p.at(c.leak())).map(|b| b.right()).fold(px(0.0), Pixels::max);
        assert!(widest > px(0.0) && widest <= px(w), "{w}: {widest:?}");
    }
}

#[gpui_kit::test]
fn good_first_choices_have_one_of_each_kind_and_no_3d(cx: &mut TestAppContext) {
    let dir = Dir::new("picks");
    let p = page(&dir, cx);
    let mut cards = library(Fit::Fits);
    for (id, template) in [("trellis-2", "trellis2-image-to-3d"), ("whisper", "whisper-subtitles"), ("kokoro", "kokoro-speech")] {
        cards.push(card(id, template, Fit::Fits));
    }
    p.start.update(p.cx, |s, cx| s.know(cards, cx));
    let picks: Vec<String> = p.start.read_with(p.cx, |s, cx| s.picks(cx).iter().map(|t| t.name.clone()).collect());
    assert_eq!(picks[..3], ["sd15-text-to-image", "qwen-image-edit", "whisper-subtitles"]);
    assert!(!picks.contains(&"zimage-turbo".to_owned()), "the card over them has it");
    assert!(!picks.iter().any(|p| p.contains("3d")), "{picks:?}");
}

#[test]
fn the_last_workflows_fill_whole_rows() {
    let shown: Vec<usize> = (1..=8).map(super::cards::recent_shown).collect();
    assert_eq!(shown, [4, 4, 6, 4, 5, 6, 7, 8]);
}
