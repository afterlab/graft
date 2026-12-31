use super::{Item, Line, PickList, dropdown};
use gpui_kit::{
    AppContext as _, Bounds, Context, Entity, FocusHandle, InteractiveElement as _, IntoElement,
    Keystroke, Modifiers, ParentElement as _, Pixels, Point, Render, ScrollDelta, ScrollEvent,
    Styled as _, TestAppContext, TouchPhase, VisualTestContext, Window, div, point, px, size,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

type Picks = Rc<RefCell<Vec<Option<usize>>>>;

/// A view that keeps an open list, as every user of it does.
struct Host {
    focus: FocusHandle,
    list: Option<Entity<PickList>>,
}

impl Render for Host {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .track_focus(&self.focus)
            .children(self.list.clone())
    }
}

const WINDOW: (f32, f32) = (1000.0, 700.0);

fn window(cx: &mut TestAppContext) -> (Entity<Host>, &mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
    });
    let mut host = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| Host {
            focus: cx.focus_handle(),
            list: None,
        });
        host = Some(view.clone());
        gpui_kit::component::Root::new(view, window, cx)
    });
    cx.simulate_resize(size(px(WINDOW.0), px(WINDOW.1)));
    let host = host.unwrap();
    cx.update(|window, cx| window.focus(&host.read(cx).focus.clone(), cx));
    cx.run_until_parked();
    (host, cx)
}

fn show(
    host: &Entity<Host>,
    items: Vec<Item>,
    top: f32,
    cx: &mut VisualTestContext,
) -> (Entity<PickList>, Picks) {
    let picks = Picks::default();
    let trigger = Bounds::new(point(px(100.0), px(top)), size(px(160.0), px(24.0)));
    let (heard, keeper) = (picks.clone(), host.downgrade());
    let list = cx.update(|window, cx| {
        let list = PickList::open("Options", items, trigger, window, cx, move |row, _, cx| {
            heard.borrow_mut().push(row);
            keeper
                .update(cx, |h, cx| {
                    h.list = None;
                    cx.notify();
                })
                .ok();
        });
        host.update(cx, |h, cx| {
            h.list = Some(list.clone());
            cx.notify();
        });
        list
    });
    settle(cx);
    (list, picks)
}

fn settle(cx: &mut VisualTestContext) {
    for _ in 0..3 {
        cx.update(|window, _| window.refresh());
        cx.run_until_parked();
    }
}

fn named(n: usize) -> Vec<Item> {
    (0..n).map(|i| Item::new(format!("Option {i}"))).collect()
}

fn frame(cx: &mut VisualTestContext) -> Bounds<Pixels> {
    cx.debug_bounds("pick-list").expect("the list is on screen")
}

/// The row is on screen, inside the list.
fn visible(i: usize, cx: &mut VisualTestContext) -> bool {
    let list = frame(cx);
    // Leaked names: the lookup wants a static one.
    let name: &'static str = Box::leak(format!("pick-row-{i}").into_boxed_str());
    cx.debug_bounds(name)
        .is_some_and(|r| r.top() >= list.top() && r.bottom() <= list.bottom())
}

fn wheel(at: Point<Pixels>, lines: f32, cx: &mut VisualTestContext) {
    cx.simulate_event(ScrollEvent {
        position: at,
        delta: ScrollDelta::Lines(point(0.0, lines)),
        modifiers: Modifiers::default(),
        touch_phase: TouchPhase::Moved,
        source: Default::default(),
    });
    settle(cx);
}

fn inside(b: Bounds<Pixels>) {
    assert!(
        b.top() >= px(0.0)
            && b.bottom() <= px(WINDOW.1)
            && b.left() >= px(0.0)
            && b.right() <= px(WINDOW.0),
        "{b:?} leaves the window"
    );
}

#[gpui_kit::test]
fn the_last_of_many_rows_is_reached_by_wheel_and_by_every_key(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    for top in [20.0, 340.0, 660.0] {
        let (_, picks) = show(&host, named(200), top, cx);
        inside(frame(cx));
        assert!(visible(0, cx) && !visible(199, cx));
        let middle = frame(cx).center();
        wheel(middle, -1000.0, cx);
        assert!(visible(199, cx), "by the wheel, trigger at {top}");
        let last = cx.debug_bounds("pick-row-199").unwrap().center();
        cx.simulate_click(last, Modifiers::default());
        settle(cx);
        assert_eq!(picks.take(), [Some(199)]);
        for keys in [
            "end",
            "up",
            "pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown pagedown",
        ] {
            let (list, picks) = show(&host, named(200), top, cx);
            cx.simulate_keystrokes(keys);
            settle(cx);
            assert_eq!(
                list.read_with(cx, |l, _| l.lit_item()),
                Some(199),
                "by {keys}"
            );
            assert!(visible(199, cx), "by {keys}, trigger at {top}");
            cx.simulate_keystrokes("enter");
            settle(cx);
            assert_eq!(picks.take(), [Some(199)]);
        }
    }
}

#[gpui_kit::test]
fn it_opens_where_there_is_room_and_on_the_row_in_use(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    let mut items = named(200);
    items[120].on = true;
    let (list, _) = show(&host, items.clone(), 600.0, cx);
    assert!(frame(cx).bottom() <= px(600.0), "above its trigger");
    assert!(visible(120, cx));
    assert_eq!(list.read_with(cx, |l, _| l.lit_item()), Some(120));
    cx.simulate_keystrokes("escape");
    show(&host, items, 40.0, cx);
    assert!(frame(cx).top() >= px(64.0), "below its trigger");
    assert!(visible(120, cx));
    cx.simulate_keystrokes("escape");
    // A short list goes below as long as it fits.
    show(&host, named(3), 560.0, cx);
    assert!(frame(cx).top() >= px(584.0));
    inside(frame(cx));
}

#[gpui_kit::test]
fn only_the_rows_in_view_are_built(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    let built = Rc::new(RefCell::new(std::collections::HashSet::new()));
    let items = (0..5000)
        .map(|i| {
            let built = built.clone();
            Item::new(format!("Model {i}")).lead(move |_, _| {
                built.borrow_mut().insert(i);
                div().into_any_element()
            })
        })
        .collect();
    show(&host, items, 40.0, cx);
    assert!(
        built.borrow().len() < 40,
        "{} rows built",
        built.borrow().len()
    );
    cx.simulate_keystrokes("end");
    settle(cx);
    assert!(built.borrow().contains(&4999) && built.borrow().len() < 80);
}

#[gpui_kit::test]
fn typing_filters_a_long_list_and_jumps_in_a_short_one(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    let mut items = named(40);
    items[33] = Item::new("Karras").detail("sigma").words("noise schedule");
    items[7] = Item::new("My karras");
    let (list, picks) = show(&host, items.clone(), 40.0, cx);
    cx.simulate_input("karr");
    settle(cx);
    // The one that starts with it comes first.
    assert_eq!(
        list.read_with(cx, |l, _| (l.lit_item(), l.lines.len())),
        (Some(33), 2)
    );
    cx.simulate_keystrokes("enter");
    settle(cx);
    assert_eq!(picks.take(), [Some(33)]);
    let (list, picks) = show(&host, items, 40.0, cx);
    cx.simulate_input("schedule noise");
    settle(cx);
    assert_eq!(
        list.read_with(cx, |l, _| l.lit_item()),
        Some(33),
        "by its other words"
    );
    cx.simulate_input(" nothing");
    settle(cx);
    assert!(list.read_with(cx, |l, _| l.is_empty()));
    cx.simulate_keystrokes("enter escape");
    settle(cx);
    assert_eq!(picks.take(), [None], "nothing to pick, then closed");

    let names = ["Euler", "Heun", "DPM", "DDIM", "Euler a"];
    let (list, picks) = show(&host, names.map(Item::new).to_vec(), 40.0, cx);
    assert!(list.read_with(cx, |l, _| l.filter.is_none()));
    cx.simulate_keystrokes("d d");
    assert_eq!(
        list.read_with(cx, |l, _| l.lit_item()),
        Some(3),
        "the same letter goes on to the next"
    );
    list.update(cx, |l, _| l.typed = Default::default());
    cx.simulate_keystrokes("e u l e r space a");
    assert_eq!(
        list.read_with(cx, |l, _| l.lit_item()),
        Some(4),
        "a space inside a word being typed picks nothing"
    );
    list.update(cx, |l, _| l.typed = Default::default());
    cx.simulate_keystrokes("h");
    list.update(cx, |l, _| l.typed = Default::default());
    cx.simulate_keystrokes("space");
    settle(cx);
    assert_eq!(picks.take(), [Some(1)]);
}

#[gpui_kit::test]
fn groups_have_titles_and_what_cannot_be_picked_is_passed_over(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    let items = vec![
        Item::new("Ada").group("Characters"),
        Item::new("Bo").group("Characters").enabled(false),
        Item::new("Rain").group("Sounds"),
    ];
    let (list, picks) = show(&host, items, 40.0, cx);
    assert_eq!(
        list.read_with(cx, |l, _| l.lines.clone()),
        [
            Line::Title(0),
            Line::Row(0),
            Line::Row(1),
            Line::Title(2),
            Line::Row(2)
        ]
    );
    cx.simulate_keystrokes("down");
    assert_eq!(list.read_with(cx, |l, _| l.lit_item()), Some(2));
    let bo = cx.debug_bounds("pick-row-1").unwrap().center();
    cx.simulate_click(bo, Modifiers::default());
    settle(cx);
    assert!(picks.borrow().is_empty());
    cx.simulate_keystrokes("down enter");
    settle(cx);
    assert_eq!(picks.take(), [Some(0)]);
}

#[gpui_kit::test]
fn closing_gives_the_keyboard_back_and_is_heard_once(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    for close in ["escape", "tab"] {
        let (_, picks) = show(&host, named(30), 40.0, cx);
        assert!(!cx.update(|window, cx| host.read(cx).focus.is_focused(window)));
        cx.simulate_keystrokes(close);
        settle(cx);
        assert!(cx.update(|window, cx| host.read(cx).focus.is_focused(window)));
        assert_eq!(picks.take(), [None]);
    }
    let (_, picks) = show(&host, named(30), 40.0, cx);
    cx.simulate_click(point(px(900.0), px(600.0)), Modifiers::default());
    settle(cx);
    assert_eq!(picks.take(), [None], "by a press beside it");
}

/// A list beside a text field: the field keeps the keyboard and passes its keys on.
#[gpui_kit::test]
fn beside_a_text_it_follows_what_is_typed(cx: &mut TestAppContext) {
    let (host, cx) = window(cx);
    let picks = Picks::default();
    let heard = picks.clone();
    let list = cx.update(|_, cx| {
        let at = Bounds::new(point(px(300.0), px(650.0)), size(px(1.0), px(18.0)));
        let list = PickList::beside_text("Assets", named(200), at, cx, move |row, _, _| {
            heard.borrow_mut().push(row)
        });
        host.update(cx, |h, cx| {
            h.list = Some(list.clone());
            cx.notify();
        });
        list
    });
    settle(cx);
    inside(frame(cx));
    assert!(cx.update(|window, cx| host.read(cx).focus.is_focused(window)));
    list.update(cx, |l, cx| l.set_query("19", cx));
    settle(cx);
    assert_eq!(list.read_with(cx, |l, _| l.lines.len()), 12);
    let mut key = |k: &'static str| {
        let stroke = Keystroke::parse(k).unwrap();
        cx.update(|window, cx| list.update(cx, |l, cx| l.key(&stroke, window, cx)))
    };
    assert!(key("down"));
    assert!(
        !key("x") && !key("ctrl-z") && !key("home"),
        "the field's own keys"
    );
    assert!(key("tab"));
    settle(cx);
    assert_eq!(picks.take().len(), 1);
    assert!(cx.update(|window, cx| host.read(cx).focus.is_focused(window)));
}

/// A button that opens the list.
struct ButtonView(Rc<Cell<usize>>);

impl Render for ButtonView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (now, view) = (self.0.clone(), cx.entity().downgrade());
        let items = (0..200)
            .map(|i| Item::new(format!("Option {i}")).on(i == now.get()))
            .collect();
        div()
            .size_full()
            .flex()
            .flex_col()
            .justify_end()
            .items_end()
            .child(div().debug_selector(|| "button".into()).child(dropdown(
                "choice",
                "Choice",
                items,
                move |i, _, cx| {
                    now.set(i);
                    view.update(cx, |_, cx| cx.notify()).ok();
                },
            )))
    }
}

#[gpui_kit::test]
fn the_dropdown_button_opens_picks_and_closes(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
    });
    let now = Rc::new(Cell::new(3));
    let given = now.clone();
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|_| ButtonView(given));
        gpui_kit::component::Root::new(view, window, cx)
    });
    cx.simulate_resize(size(px(WINDOW.0), px(WINDOW.1)));
    settle(cx);
    let button = cx.debug_bounds("button").unwrap().center();
    cx.simulate_click(button, Modifiers::default());
    settle(cx);
    inside(frame(cx));
    cx.simulate_keystrokes("end enter");
    settle(cx);
    assert_eq!(now.get(), 199);
    assert!(cx.debug_bounds("pick-list").is_none());
    // A second click on the button closes it.
    let button = cx.debug_bounds("button").unwrap().center();
    cx.simulate_click(button, Modifiers::default());
    settle(cx);
    assert!(visible(199, cx));
    cx.simulate_click(button, Modifiers::default());
    settle(cx);
    assert!(cx.debug_bounds("pick-list").is_none());
}
