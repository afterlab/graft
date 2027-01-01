//! The Models panel: its parts, that it draws only when something in it changed, and the keyboard.

use super::*;
use crate::models::library::catalog::tests::all as cards;
use crate::models::library::installed::tests::some;
use core::prelude::v1::test;
use graft_core::{Residency, Tier};
use graft_engine::{MemoryState, ResidentModel};

/// Draws the panel as the sidebar does: again only when it asks for it.
struct Dock(Entity<ModelsPanel>);

impl Render for Dock {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let whole = StyleRefinement::default().size_full();
        div()
            .size_full()
            .child(AnyView::from(self.0.clone()).cached(whole))
    }
}

struct Bench<'a> {
    bridge: Entity<EngineBridge>,
    panel: Entity<ModelsPanel>,
    cx: &'a mut VisualTestContext,
}

fn bench(cx: &mut TestAppContext) -> Bench<'_> {
    cx.update(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
    let mut panel = None;
    let given = bridge.clone();
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| ModelsPanel::new(given, cx));
        panel = Some(view.clone());
        let dock = cx.new(|_| Dock(view));
        gpui_kit::component::Root::new(dock, window, cx)
    });
    cx.simulate_resize(size(px(320.0), px(900.0)));
    cx.run_until_parked();
    Bench {
        bridge,
        panel: panel.expect("made with the window"),
        cx,
    }
}

impl Bench<'_> {
    fn stock(&mut self, all: graft_core::InstalledModels) {
        let shelf = self.cx.update(|_, cx| shelf::of(&self.bridge, cx));
        shelf.update(self.cx, |s, cx| s.preset(cards(), all, cx));
        self.cx.run_until_parked();
    }

    fn plan(&mut self) -> Vec<Part> {
        self.panel.read_with(self.cx, |p, cx| p.plan(cx))
    }

    fn sees(&mut self, what: &'static str) -> bool {
        self.cx.debug_bounds(what).is_some()
    }

    fn memory(&mut self, bytes: u64) {
        let model = ResidentModel {
            env: "e".into(),
            key: "k".into(),
            label: "checkpoints/mine.safetensors (UNet)".into(),
            arch: None,
            tier: Tier::Gpu,
            bytes,
            in_use: false,
            residency: Residency::Auto,
        };
        let state = MemoryState {
            models: vec![model],
            ..Default::default()
        };
        self.bridge.update(self.cx, |b, cx| b.set_memory(state, cx));
        self.cx.run_until_parked();
    }
}

#[gpui_kit::test]
fn its_parts_follow_what_there_is(cx: &mut TestAppContext) {
    let mut b = bench(cx);
    assert_eq!(b.plan(), [Part::Reading]);
    b.stock(Default::default());
    assert_eq!(b.plan(), [Part::First], "nothing is installed");
    b.stock(some());
    assert_eq!(b.plan(), [Part::Last, Part::New]);
    let first = b.panel.read_with(b.cx, |p, cx| p.items(cx)[0]);
    assert_eq!(first, Item::File(3), "the one used last, whatever it is");
    assert!(b.sees("side-model:p/photo") && b.sees("side-file:/models/loras/style.safetensors"));
    b.cx.update(|_, cx| downloads::need(&["base.safetensors", "vae.safetensors"], cx));
    b.cx.run_until_parked();
    assert_eq!(b.plan(), [Part::Needs, Part::Last, Part::New]);
    assert!(b.sees("needs-card"));
}

/// One second line of a model as wide as its panel leaves it.
struct Line(Pixels);

impl Render for Line {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let line = about_line("Music and sound", "7B fp8, 8.7 GB and Python".into());
        div().w(self.0).child(line)
    }
}

/// The size is never cut, and "and Python" goes before the kind of the model does.
#[gpui_kit::test]
fn a_narrow_panel_keeps_the_size_and_the_kind(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
    });
    let (view, cx) = cx.add_window_view(|_, _| Line(px(600.0)));
    let mut line = |width: Pixels| {
        view.update(cx, |l, cx| {
            l.0 = width;
            cx.notify()
        });
        cx.run_until_parked();
        ["about-kind", "about-size", "about-rest"].map(|n| cx.debug_bounds(n).expect(n))
    };
    let [_, whole, rest] = line(px(600.0));
    assert_eq!(rest.top(), whole.top(), "there is room for all of it");
    // Too narrow for "and Python" alone: the kind has the room it frees.
    let all = rest.right() - whole.left();
    let (gap, tight) = (theme::px_space(tk::Space::S), whole.size.width);
    let [kind, size, rest] = line(all + gap + px(60.0));
    assert!(rest.top() > size.top(), "it wrapped out of sight");
    assert!(kind.size.width > px(60.0), "{kind:?}");
    assert_eq!(size.size.width, tight);
    // Narrower still, the kind is cut and the size is not.
    let width = tight + gap + px(20.0);
    let [kind, size, _] = line(width);
    assert_eq!((size.size.width, size.right()), (tight, width));
    assert!(kind.right() <= size.left(), "{kind:?} {size:?}");
}

#[gpui_kit::test]
fn a_search_finds_what_is_here_and_what_could_be(cx: &mut TestAppContext) {
    let mut b = bench(cx);
    b.stock(some());
    let search = b.panel.update_in(b.cx, |p, window, cx| {
        let search = p.search_state(window, cx);
        window.focus(&search.read(cx).focus_handle(cx), cx);
        search
    });
    b.cx.simulate_input("choir");
    b.cx.run_until_parked();
    assert_eq!(b.plan(), [Part::Offered]);
    assert!(b.sees("new-p/choir"));
    b.cx.simulate_keystrokes("escape");
    b.cx.run_until_parked();
    let empty = search.read_with(b.cx, |s, _| s.value().is_empty());
    assert!(empty, "the first Escape clears the search");
    assert_eq!(b.plan(), [Part::Last, Part::New]);
    // Down goes from the search to the first model, and Up back.
    let typing = search.read_with(b.cx, |s, cx| s.focus_handle(cx));
    b.cx.simulate_keystrokes("down");
    assert!(!b.cx.update(|window, _| typing.is_focused(window)));
    b.cx.simulate_keystrokes("up");
    assert!(b.cx.update(|window, _| typing.is_focused(window)));
}

/// The bridge has news many times a second while a workflow runs; the panel draws when its own words change.
#[gpui_kit::test]
fn news_of_other_things_does_not_draw_it(cx: &mut TestAppContext) {
    let mut b = bench(cx);
    b.stock(some());
    b.memory(1 << 30);
    let draws = |b: &mut Bench| b.panel.read_with(b.cx, |p, _| p.draws);
    let before = draws(&mut b);
    for step in 0..20 {
        // The size of what is loaded moves, a line of the log comes: nothing the panel shows.
        b.memory((1 << 30) + step);
        b.bridge.update(b.cx, |_, cx| cx.notify());
        b.cx.run_until_parked();
    }
    assert_eq!(draws(&mut b), before);
    let state = MemoryState::default();
    b.bridge.update(b.cx, |x, cx| x.set_memory(state, cx));
    b.cx.run_until_parked();
    assert!(draws(&mut b) > before, "what is in memory is shown");
}

/// What is inside an open heading stands under its name, and the arrow keys go in and out as in every tree.
#[gpui_kit::test]
fn the_models_stand_inside_their_heading(cx: &mut TestAppContext) {
    let mut b = bench(cx);
    b.stock(some());
    let at = |b: &mut Bench, what: &'static str| b.cx.debug_bounds(what).expect(what);
    let (heading, row) = (
        at(&mut b, "models:Used last"),
        at(&mut b, "side-model:p/photo"),
    );
    assert_eq!(row.left() - heading.left(), rows::step());
    assert_eq!(row.right(), heading.right(), "the sizes stay in one column");
    let head = b.panel.read_with(b.cx, |p, _| p.heads[&Fold::Last].clone());
    b.cx.update(|window, cx| window.focus(&head, cx));
    b.cx.simulate_keystrokes("right");
    assert!(
        !b.cx.update(|window, _| head.is_focused(window)),
        "to the first row"
    );
    b.cx.simulate_keystrokes("left");
    assert!(
        b.cx.update(|window, _| head.is_focused(window)),
        "back to the heading"
    );
    b.cx.simulate_keystrokes("left");
    b.cx.run_until_parked();
    assert!(!b.sees("side-model:p/photo"), "closed");
    assert!(b.sees("models:Used last"));
    b.cx.simulate_keystrokes("right");
    b.cx.run_until_parked();
    assert!(b.sees("side-model:p/photo"));
}

/// The way to the library is under the search, also in the narrowest panel at twice the size.
#[gpui_kit::test]
fn the_library_button_is_at_the_top(cx: &mut TestAppContext) {
    let mut b = bench(cx);
    b.stock(some());
    for width in [320.0, tk::size(tk::Size::PanelMinWidth)] {
        b.cx.simulate_resize(size(px(width), px(700.0)));
        b.cx.run_until_parked();
        let button = b.cx.debug_bounds("models-library").expect("the button");
        let first =
            b.cx.debug_bounds("models:Used last")
                .expect("the first heading");
        assert!(button.bottom() <= first.top());
        assert!(button.left() >= px(0.0) && button.right() <= px(width));
    }
}
