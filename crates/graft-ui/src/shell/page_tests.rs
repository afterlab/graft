//! The pages in the tab row, through the real window.

use gpui_kit::{Entity, KeyUpEvent, Keystroke, TestAppContext, VisualTestContext, px, size};

use super::Shell;
use super::layout_tests::{Dir, open};
use crate::actions;
use crate::models::library::{LibraryView, Place, catalog};

fn start<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> (Entity<Shell>, &'a mut VisualTestContext) {
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    cx.run_until_parked();
    (shell, cx)
}

/// The row as it reads, the one on screen in brackets.
fn row(shell: &Entity<Shell>, cx: &mut VisualTestContext) -> String {
    let tabs = shell.read_with(cx, |s, cx| s.all_tabs(cx));
    let names = tabs.iter().map(|t| match t.active {
        true => format!("[{}]", t.title),
        false => t.title.clone(),
    });
    names.collect::<Vec<_>>().join(" ")
}

#[gpui_kit::test]
fn the_library_opens_in_a_tab_over_the_canvas(cx: &mut TestAppContext) {
    let dir = Dir::new("page-tab");
    let (shell, cx) = start(&dir, cx);
    cx.dispatch_action(actions::ShowModelLibrary);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "Untitled [Model library]");
    let place = cx.debug_bounds("side-discover").expect("it is drawn");
    assert!(place.size.width > px(100.0));
}

/// Start's first picture opens its workflow while it downloads and again when it is ready: that is one tab.
#[gpui_kit::test]
fn the_first_picture_has_one_tab(cx: &mut TestAppContext) {
    use crate::start::StartEvent;
    let dir = Dir::new("page-first");
    let (shell, cx) = start(&dir, cx);
    let start = shell.read_with(cx, |s, _| s.start.clone());
    let graph = || {
        let all = graft_core::templates::templates();
        let t = all
            .iter()
            .find(|t| t.name == "zimage-turbo")
            .expect("the template");
        std::sync::Arc::new(t.new_document())
    };
    let first = |write, cx: &mut VisualTestContext| {
        let graph = graph();
        start.update(cx, |_, cx| cx.emit(StartEvent::First { graph, write }));
        cx.run_until_parked();
    };
    first(false, cx);
    let once = row(&shell, cx);
    assert!(once.contains("[Z-Image Turbo text to image]"), "{once}");
    shell.update(cx, |s, cx| s.set_start(true, cx));
    first(true, cx);
    assert_eq!(row(&shell, cx), once, "the open tab, no second one");
    // A template that is opened on purpose is a new one.
    let graph = graph();
    start.update(cx, |_, cx| {
        cx.emit(StartEvent::Open {
            graph,
            source: None,
        })
    });
    cx.run_until_parked();
    assert_ne!(row(&shell, cx), once);
}

/// The library with a few cards, at a place.
fn library<'a>(
    dir: &Dir,
    place: Place,
    cx: &'a mut TestAppContext,
) -> (
    Entity<Shell>,
    Entity<LibraryView>,
    &'a mut VisualTestContext,
) {
    let (shell, cx) = start(dir, cx);
    cx.dispatch_action(actions::ShowModelLibrary);
    cx.run_until_parked();
    let view = shell
        .read_with(cx, |s, _| s.library())
        .expect("the library");
    view.update_in(cx, |v, window, cx| {
        v.show_catalog(catalog::tests::all(), cx);
        v.go(place, window, cx);
    });
    cx.run_until_parked();
    (shell, view, cx)
}

fn place(view: &Entity<LibraryView>, cx: &mut VisualTestContext) -> Place {
    view.read_with(cx, |v, _| v.place().clone())
}

#[gpui_kit::test]
fn a_page_is_a_tab_like_the_others(cx: &mut TestAppContext) {
    let dir = Dir::new("page-tabs");
    let (shell, cx) = start(&dir, cx);
    cx.dispatch_action(actions::ShowModelLibrary);
    cx.dispatch_action(actions::ShowModelLibrary);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "Untitled [Model library]", "there is one");
    cx.dispatch_action(actions::NextWorkflow);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "[Untitled] Model library");
    cx.dispatch_action(actions::NextWorkflow);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "Untitled [Model library]");
    cx.dispatch_action(actions::CloseWorkflow);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "[Untitled]", "the workflow under it stays");
}

#[gpui_kit::test]
fn a_new_workflow_comes_in_front_of_the_library(cx: &mut TestAppContext) {
    let dir = Dir::new("page-new");
    let (shell, _, cx) = library(&dir, Place::Discover, cx);
    cx.dispatch_action(actions::NewDocument);
    cx.run_until_parked();
    let row = row(&shell, cx);
    assert!(
        row.contains("Model library") && !row.contains("[Model library]"),
        "{row}"
    );
    assert!(
        cx.debug_bounds("side-discover").is_none(),
        "the canvas is seen again"
    );
}

#[gpui_kit::test]
fn the_keyboard_walks_the_cards_and_comes_back_to_the_one_it_left(cx: &mut TestAppContext) {
    let dir = Dir::new("page-keys");
    let (_shell, view, cx) = library(&dir, Place::Section("pictures"), cx);
    let first = view.read_with(cx, |v, _| v.at_card());
    for _ in 0..12 {
        if view.update_in(cx, |v, window, cx| v.on_a_card(window, cx)) {
            break;
        }
        cx.simulate_keystrokes("tab");
    }
    assert!(
        view.update_in(cx, |v, window, cx| v.on_a_card(window, cx)),
        "Tab comes to the cards"
    );
    cx.simulate_keystrokes("right");
    let second = view.read_with(cx, |v, _| v.at_card());
    assert_ne!(first, second);
    cx.simulate_keystrokes("enter");
    let keystroke = Keystroke::parse("enter").unwrap();
    cx.simulate_event(KeyUpEvent { keystroke });
    cx.run_until_parked();
    assert_eq!(place(&view, cx), Place::Card(second.clone().unwrap()));
    assert!(
        cx.debug_bounds("version-0").is_some(),
        "its sizes are listed"
    );
    cx.simulate_keystrokes("escape");
    cx.run_until_parked();
    assert_eq!(place(&view, cx), Place::Section("pictures"));
    assert_eq!(view.read_with(cx, |v, _| v.at_card()), second);
    assert!(view.update_in(cx, |v, window, cx| v.on_a_card(window, cx)));
}

#[gpui_kit::test]
fn typing_searches_and_an_empty_field_goes_back(cx: &mut TestAppContext) {
    let dir = Dir::new("page-search");
    let (_shell, view, cx) = library(&dir, Place::Section("video"), cx);
    cx.simulate_keystrokes("ctrl-f");
    cx.simulate_input("song");
    cx.run_until_parked();
    assert_eq!(place(&view, cx), Place::Search);
    assert!(cx.debug_bounds("card-p/choir").is_some());
    assert!(cx.debug_bounds("card-p/clip").is_none());
    cx.simulate_keystrokes("escape");
    cx.run_until_parked();
    assert_eq!(place(&view, cx), Place::Section("video"));
}

/// A short page has nothing to scroll: no bar stands beside it.
#[gpui_kit::test]
fn a_short_page_does_not_scroll(cx: &mut TestAppContext) {
    let dir = Dir::new("page-short");
    let (_shell, view, cx) = library(&dir, Place::Downloads, cx);
    assert_eq!(view.read_with(cx, |v, _| v.room_to_scroll()), px(0.0));
}

/// Eighty-four cards with pictures: those in view are read, the others when one comes to them.
#[gpui_kit::test]
fn only_pictures_in_view_are_read(cx: &mut TestAppContext) {
    let dir = Dir::new("page-pictures");
    let (_shell, view, cx) = library(&dir, Place::Section("video"), cx);
    let ids = graft_core::library_art::library_art().into_keys();
    let cards: Vec<_> = ids
        .map(|id| catalog::tests::info(&id, &id, "video", false, "free"))
        .collect();
    let count = cards.len();
    assert!(count > 80, "{count}");
    let all = catalog::Catalog::new(cards, Vec::new(), None, Default::default());
    view.update(cx, |v, cx| v.show_catalog(all, cx));
    cx.run_until_parked();
    let (held, bytes) = cx.update(|_, cx| crate::gallery::pictures::held(cx));
    assert!((8..=20).contains(&held), "{held} of {count}");
    assert!(bytes < 16 << 20, "{bytes}");
}

/// The start page lies over the canvas, where it is seen, and leads to the library.
#[gpui_kit::test]
fn the_start_page_is_seen_and_opens_the_library(cx: &mut TestAppContext) {
    let dir = Dir::new("page-start");
    let (shell, cx) = start(&dir, cx);
    cx.dispatch_action(actions::ShowStart);
    cx.run_until_parked();
    let row_of = cx
        .debug_bounds("start-page Model library")
        .expect("it is drawn");
    assert!(row_of.bottom() < px(1000.0), "{row_of:?}");
    cx.simulate_click(row_of.center(), Default::default());
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "Untitled [Model library]");
}

/// On a narrow start page both pages are links among the chips, and each opens its own.
#[gpui_kit::test]
fn the_links_of_a_narrow_start_page_open_their_pages(cx: &mut TestAppContext) {
    let dir = Dir::new("page-start-narrow");
    let (shell, cx) = start(&dir, cx);
    cx.simulate_resize(size(px(640.0), px(1000.0)));
    for (title, tabs) in [
        ("Assets", "Untitled [Assets]"),
        ("Model library", "Untitled Assets [Model library]"),
    ] {
        cx.dispatch_action(actions::ShowStart);
        cx.run_until_parked();
        let selector = ["start-page Assets", "start-page Model library"]
            .into_iter()
            .find(|s| s.ends_with(title))
            .unwrap();
        let link = cx.debug_bounds(selector).expect("it is drawn");
        cx.simulate_click(link.center(), Default::default());
        cx.run_until_parked();
        assert_eq!(row(&shell, cx), tabs);
    }
}

/// Installed: Space chooses a line, Escape and the trail lead back from the page of a file.
#[gpui_kit::test]
fn installed_works_with_the_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("page-installed");
    let (_shell, view, cx) = library(&dir, Place::Installed, cx);
    let all = crate::models::library::installed::tests::some();
    view.update(cx, |v, cx| v.show_installed(catalog::tests::all(), all, cx));
    cx.run_until_parked();
    assert!(cx.debug_bounds("installed-model:p/photo").is_some());
    for _ in 0..16 {
        if view.update_in(cx, |v, window, cx| v.on_a_card(window, cx)) {
            break;
        }
        cx.simulate_keystrokes("tab");
    }
    cx.simulate_keystrokes("space");
    cx.run_until_parked();
    assert!(
        cx.debug_bounds("installed-trash-chosen").is_some(),
        "the bar of what is chosen"
    );
    cx.simulate_keystrokes("space down down enter");
    cx.run_until_parked();
    assert!(cx.debug_bounds("installed-trash-chosen").is_none());
    let at = place(&view, cx);
    assert_eq!(
        at,
        Place::File("/models/checkpoints/mine.safetensors".into())
    );
    cx.simulate_keystrokes("escape");
    cx.run_until_parked();
    assert_eq!(place(&view, cx), Place::Installed);
    let on = view.read_with(cx, |v, _| v.at_card());
    assert_eq!(
        on.as_deref(),
        Some("file:/models/checkpoints/mine.safetensors")
    );
}

/// The library is a tab again in the next session, where it was, in front only when it was in front.
#[gpui_kit::test]
fn the_library_comes_back_where_it_was(cx: &mut TestAppContext) {
    let dir = Dir::new("page-again");
    let file = "/models/loras/style.safetensors";
    for (to, shown) in [
        (Place::Section("video"), true),
        (Place::File(file.into()), false),
    ] {
        let mut next = cx.clone();
        let (shell, _, cx) = library(&dir, Place::Discover, cx);
        shell.update_in(cx, |s, window, cx| {
            s.restore_tabs(cx);
            s.show_library(Some(to.clone()), window, cx);
        });
        if !shown {
            cx.dispatch_action(actions::NextWorkflow);
            cx.run_until_parked();
        }
        shell.update(cx, |s, cx| s.write_tabs(cx));
        let (shell, cx) = start(&dir, &mut next);
        let front = shell.update_in(cx, |s, window, cx| {
            s.restore_tabs(cx);
            s.restore_pages(window, cx)
        });
        cx.run_until_parked();
        assert_eq!(front, shown);
        let view = shell.read_with(cx, |s, _| s.library()).expect("its tab");
        assert_eq!(place(&view, cx), to);
        let row = row(&shell, cx);
        assert_eq!(row.contains("[Model library]"), shown, "{row}");
    }
}

#[test]
fn every_place_reads_back_as_itself() {
    let places = [
        Place::Discover,
        Place::Picks,
        Place::Section("music"),
        Place::Installed,
        Place::Downloads,
        Place::Card("p/a:b".into()),
        Place::File("/a:b/c d".into()),
    ];
    for place in places {
        assert_eq!(Place::parse(&place.saved()), Some(place));
    }
    assert_eq!(Place::parse("a section of a newer Graft"), None);
}
