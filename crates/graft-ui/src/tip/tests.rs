//! A tooltip never stands over what opened after it, and none opens for what lies behind.

use super::{Tooltip, popover};
use crate::dialog::{self, Ask};
use crate::popup;
use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, Context, InteractiveElement as _, IntoElement, Modifiers, ParentElement as _,
    Pixels, Point, Render, StatefulInteractiveElement as _, Styled as _, TestAppContext,
    VisualTestContext, Window, div, point, px,
};
use std::time::Duration;

/// A button with a tooltip at the top left, a second one under a panel that can be shown, and the dialogs.
#[derive(Default)]
struct Page {
    panel: bool,
}

fn tipped(name: &'static str) -> gpui_kit::Stateful<gpui_kit::Div> {
    div()
        .id(name)
        .debug_selector(move || name.into())
        .absolute()
        .size(px(30.0))
        .tooltip(move |window, cx| {
            Tooltip::element(move |_, _| {
                div()
                    .debug_selector(move || format!("{name}-tip"))
                    .child(name)
            })
            .build(window, cx)
        })
}

impl Render for Page {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let panel = self.panel.then(|| {
            div()
                .absolute()
                .left(px(0.0))
                .top(px(100.0))
                .w(px(300.0))
                .h(px(200.0))
                .occlude()
                .child(popover("panel-mark"))
                .child(tipped("inside").left(px(100.0)).top(px(50.0)))
        });
        div()
            .relative()
            .size_full()
            .child(tipped("behind").left(px(10.0)).top(px(10.0)))
            .child(tipped("under").left(px(10.0)).top(px(110.0)))
            .children(panel)
            .children(popup::overlay(cx))
            .children(dialog::layer(window, cx))
    }
}

struct Test<'a> {
    page: gpui_kit::Entity<Page>,
    cx: &'a mut VisualTestContext,
}

fn page(cx: &mut TestAppContext) -> Test<'_> {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
    });
    let mut page = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|_| Page::default());
        page = Some(view.clone());
        Root::new(view, window, cx)
    });
    Test {
        page: page.unwrap(),
        cx,
    }
}

impl Test<'_> {
    fn draw(&mut self) {
        for _ in 0..3 {
            self.cx.run_until_parked();
            self.cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
        }
    }

    fn at(&mut self, name: &'static str) -> Point<Pixels> {
        self.draw();
        self.cx.debug_bounds(name).unwrap().center()
    }

    fn point_at(&mut self, at: Point<Pixels>) {
        self.cx.simulate_mouse_move(at, None, Modifiers::default());
        self.draw();
    }

    fn wait(&mut self) {
        self.cx.executor().advance_clock(Duration::from_secs(2));
        self.draw();
    }

    fn hover(&mut self, at: Point<Pixels>) {
        // Off it first, or a tooltip that is already up stays as it was.
        self.point_at(point(px(600.0), px(600.0)));
        self.point_at(at);
        self.point_at(at + point(px(1.0), px(0.0)));
        self.wait();
    }

    fn shown(&mut self, tip: &'static str) -> bool {
        self.draw();
        self.cx.debug_bounds(tip).is_some()
    }

    fn ask(&mut self) {
        self.cx.update(|window, cx| {
            dialog::confirm(Ask::new("Remove it?", "Remove"), window, cx, |_, _| {})
        });
        self.draw();
    }

    fn close(&mut self) {
        self.cx.update(|window, cx| dialog::close(window, cx));
        self.draw();
        self.draw();
    }
}

#[gpui_kit::test]
fn a_dialog_closes_the_tooltip_and_none_opens_behind_it(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let behind = t.at("behind");
    t.hover(behind);
    assert!(t.shown("behind-tip"));

    t.ask();
    assert!(!t.shown("behind-tip"), "it stayed over the dialog");
    t.hover(behind);
    assert!(!t.shown("behind-tip"), "one opened behind the dialog");

    t.close();
    t.hover(behind);
    assert!(t.shown("behind-tip"), "tooltips are back once it closed");
}

#[gpui_kit::test]
fn a_tooltip_on_its_way_does_not_open_over_a_dialog(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let behind = t.at("behind");
    t.point_at(behind);
    t.ask();
    t.wait();
    assert!(!t.shown("behind-tip"));
}

#[gpui_kit::test]
fn a_menu_closes_the_tooltip(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let behind = t.at("behind");
    t.hover(behind);
    t.cx.update(|window, cx| {
        let items = vec![popup::Item::new("One", |_, _| {})];
        popup::open(items, point(px(200.0), px(20.0)), window, cx)
    });
    t.draw();
    assert!(!t.shown("behind-tip"));
    t.hover(behind);
    assert!(!t.shown("behind-tip"));
}

#[gpui_kit::test]
fn beside_a_popover_tooltips_open_and_under_it_none(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let (behind, under) = (t.at("behind"), t.at("under"));
    t.hover(under);
    assert!(t.shown("under-tip"));

    t.page.update(t.cx, |p, cx| {
        p.panel = true;
        cx.notify();
    });
    assert!(!t.shown("under-tip"), "it stayed over the popover");
    t.hover(behind);
    assert!(t.shown("behind-tip"), "the rest of the window stays in use");
    let inside = t.at("inside");
    t.hover(inside);
    assert!(t.shown("inside-tip"), "the popover's own tooltips open");
}

/// The kit's tooltip is built in one place, which keeps it out from under what opens.
#[gpui_kit::test]
fn no_tooltip_is_built_past_tip(_: &mut TestAppContext) {
    fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                sources(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    let kit = concat!("component::", "tooltip");
    let past: Vec<String> = files
        .iter()
        .filter(|p| std::fs::read_to_string(p).unwrap().contains(kit))
        .map(|p| {
            p.strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        // The viewer's two are on buttons of the full view, which open nothing.
        .filter(|name| name != "tip.rs" && name != "viewer/render.rs")
        .collect();
    assert!(past.is_empty(), "use crate::tip::Tooltip in {past:?}");
}
