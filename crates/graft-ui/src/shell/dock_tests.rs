//! Dockable panels, driven through the real shell: tabs dragged between the regions in any order, the tabs' menus
//! and the header keys, the drop places of closed regions, the arrangement kept across a restart and every window
//! size class, layouts of 0.1.0 to 0.1.3, the Assistant turned off and on, and what follows a panel to its region.

use gpui_kit::component::dock::DockPlacement::{self, Bottom, Center, Left, Right};
use gpui_kit::{
    Bounds, Entity, Modifiers, MouseButton, Pixels, Point, TestAppContext, VisualTestContext,
    point, px, size,
};

use super::Shell;
use super::layout_tests::{Dir, open, regions};
use crate::arrangement::{self, Arrangement, PanelMove};
use crate::frame::region_name;
use crate::layout_store::LayoutStore;
use crate::panels::PanelKind::{self, *};

/// Layouts as 0.1.0 to 0.1.2 (version 5) and 0.1.3 (version 6) write them: every region at a size and open
/// state of its own in each size class.
const V5: &str = include_str!("layout_v5.json");
const V6: &str = include_str!("layout_v6.json");

const WIDE: (f32, f32) = (1600.0, 1000.0);
const MEDIUM: (f32, f32) = (1200.0, 900.0);
const NARROW: (f32, f32) = (1000.0, 800.0);

fn resize(cx: &mut VisualTestContext, (w, h): (f32, f32)) {
    cx.simulate_resize(size(px(w), px(h)));
    cx.run_until_parked();
    draw(cx);
}

fn draw(cx: &mut VisualTestContext) {
    cx.update(|window, cx| window.draw(cx).clear(cx));
}

/// The shell in a wide window.
fn wide<'a>(
    dir: &Dir,
    cx: &'a mut TestAppContext,
) -> (
    Entity<Shell>,
    super::layout_tests::Events,
    &'a mut VisualTestContext,
) {
    let (shell, events, cx) = open(&dir.0, cx);
    resize(cx, WIDE);
    (shell, events, cx)
}

/// The tabs of each region (left, right, bottom): where the arrangement has them, checked against the live
/// layout of every region that is built.
fn tabs(shell: &Entity<Shell>, cx: &mut VisualTestContext) -> [Vec<PanelKind>; 3] {
    shell.read_with(cx, |s, cx| {
        let area = s.area().read(cx);
        [Left, Right, Bottom].map(|r| {
            let wanted: Vec<PanelKind> = s.arrangement().tabs(r).collect();
            if area.has_dock(r) {
                assert_eq!(
                    arrangement::live_tabs(area, r, &s.panels),
                    wanted,
                    "{r:?} on screen"
                );
            }
            wanted
        })
    })
}

fn shown(
    shell: &Entity<Shell>,
    at: DockPlacement,
    cx: &mut VisualTestContext,
) -> Option<PanelKind> {
    shell.read_with(cx, |s, cx| s.shown_panel(at, cx))
}

fn show(shell: &Entity<Shell>, kind: PanelKind, cx: &mut VisualTestContext) {
    shell.update_in(cx, |s, window, cx| s.show_panel(kind, window, cx));
    cx.run_until_parked();
    draw(cx);
}

fn moved(shell: &Entity<Shell>, kind: PanelKind, to: PanelMove, cx: &mut VisualTestContext) {
    shell.update_in(cx, |s, window, cx| s.move_panel(kind, to, window, cx));
    cx.run_until_parked();
    draw(cx);
}

/// Where the element of a debug selector was drawn last.
fn drawn(cx: &mut VisualTestContext, name: &str) -> Option<Bounds<Pixels>> {
    // The selector of a test names an element for as long as the test runs.
    let name: &'static str = Box::leak(name.to_owned().into_boxed_str());
    cx.debug_bounds(name)
}

fn found(cx: &mut VisualTestContext, name: &str) -> Bounds<Pixels> {
    drawn(cx, name).unwrap_or_else(|| panic!("{name} is not drawn"))
}

fn tab(kind: PanelKind) -> String {
    format!("panel-tab {}", kind.name())
}

/// Press on `from`, move past the drag threshold and on to `to`, release there: the way a hand drags.
fn drag(cx: &mut VisualTestContext, from: Point<Pixels>, to: Point<Pixels>) {
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    for at in [from + point(px(12.0), px(4.0)), to, to] {
        cx.simulate_mouse_move(at, MouseButton::Left, Modifiers::default());
    }
    cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    draw(cx);
}

fn drag_tab(cx: &mut VisualTestContext, kind: PanelKind, onto: &str) {
    let (from, to) = (found(cx, &tab(kind)).center(), found(cx, onto).center());
    drag(cx, from, to);
}

fn dock_size(shell: &Entity<Shell>, region: DockPlacement, cx: &mut VisualTestContext) -> f32 {
    shell.read_with(cx, |s, cx| {
        s.area().read(cx).dock_size(region).map_or(0.0, f32::from)
    })
}

#[gpui_kit::test]
fn a_tab_is_dragged_to_any_region_in_any_order(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-drag");
    let (shell, _events, cx) = wide(&dir, cx);
    for kind in [Workflows, Outputs, Queue] {
        show(&shell, kind, cx);
    }
    assert_eq!(regions(&shell, cx), [true; 3]);

    // Onto a tab of another region: before it, and it shows there.
    drag_tab(cx, Assistant, &tab(Workflows));
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Assistant, Workflows, Templates],
            vec![Outputs, Models],
            vec![Queue, Log]
        ]
    );
    assert_eq!(shown(&shell, Left, cx), Some(Assistant));
    // Onto a region: after its last tab.
    drag_tab(cx, Log, &format!("region-content {}", region_name(Right)));
    assert_eq!(tabs(&shell, cx)[1], [Outputs, Models, Log]);
    assert_eq!(shown(&shell, Right, cx), Some(Log));
    // Onto the room after a header's tabs.
    drag_tab(cx, Workflows, &format!("panel-end {}", region_name(Bottom)));
    assert_eq!(tabs(&shell, cx)[2], [Queue, Workflows]);
    // Within its own region.
    drag_tab(cx, Log, &tab(Outputs));
    assert_eq!(tabs(&shell, cx)[1], [Log, Outputs, Models]);
    drag_tab(cx, Queue, &tab(Models));
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Assistant, Templates],
            vec![Log, Outputs, Queue, Models],
            vec![Workflows]
        ]
    );
    assert_eq!(regions(&shell, cx), [true; 3]);

    // A region left with no tab closes, and has nothing to open.
    drag_tab(cx, Workflows, &tab(Templates));
    assert_eq!(tabs(&shell, cx)[0], [Assistant, Workflows, Templates]);
    assert!(tabs(&shell, cx)[2].is_empty());
    assert_eq!(regions(&shell, cx), [true, true, false]);
    shell.update_in(cx, |s, window, cx| s.toggle(Bottom, window, cx));
    assert_eq!(
        regions(&shell, cx),
        [true, true, false],
        "an empty region stays closed"
    );
    let (on, checked) = shell.read_with(cx, |s, cx| {
        s.menu_state(&crate::actions::ToggleBottomPanel, cx)
    });
    assert_eq!(
        (on, checked),
        (false, Some(false)),
        "View > Bottom Panel is off"
    );

    // So it is after a restart, the empty region too.
    shell.update(cx, |s, cx| s.write_layout(cx));
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Assistant, Workflows, Templates],
            vec![Log, Outputs, Queue, Models],
            vec![]
        ]
    );
    assert_eq!(regions(&shell, cx), [true, true, false]);
    drag_tab(cx, Log, &tab(Assistant));
    assert_eq!(tabs(&shell, cx)[0], [Log, Assistant, Workflows, Templates]);

    // The graph stays in the middle.
    let center = shell.read_with(cx, |s, cx| {
        let area = s.area().read(cx);
        let tree = area.layout(Center).expect("the workspace");
        tree.panels().count()
    });
    assert_eq!(center, 1);
}

#[gpui_kit::test]
fn a_closed_region_shows_its_drop_place_while_a_tab_is_dragged(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-closed");
    let (shell, _events, cx) = wide(&dir, cx);
    show(&shell, Outputs, cx);
    assert_eq!(regions(&shell, cx), [false, true, false]);
    let places = |cx: &mut VisualTestContext| {
        [Left, Right, Bottom].map(|r| drawn(cx, &format!("drop-place {}", region_name(r))))
    };
    assert_eq!(places(cx), [None; 3], "no drop places without a drag");

    // While the Models tab is held over the canvas, the two closed regions show where it could go.
    let from = found(cx, &tab(Models)).center();
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    for at in [from + point(px(12.0), px(4.0)), point(px(700.0), px(400.0))] {
        cx.simulate_mouse_move(at, MouseButton::Left, Modifiers::default());
    }
    draw(cx);
    let [left, right, bottom] = places(cx);
    let (left, bottom) = (left.expect("the left one"), bottom.expect("the bottom one"));
    assert!(
        right.is_none(),
        "the open region takes the tab in its header and content"
    );
    assert!(left.size.height > px(500.0) && left.left() < px(1.0));
    let sidebar = dock_size(&shell, Right, cx);
    assert!(
        (f32::from(bottom.right()) - (1600.0 - sidebar)).abs() < 1.0,
        "the bottom one ends at the open sidebar"
    );
    let to = bottom.center();
    cx.simulate_mouse_move(to, MouseButton::Left, Modifiers::default());
    cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    draw(cx);
    assert_eq!(tabs(&shell, cx)[2], [Queue, Log, Models]);
    assert_eq!(shown(&shell, Bottom, cx), Some(Models));
    assert_eq!(regions(&shell, cx), [false, true, true]);
    assert_eq!(places(cx), [None; 3], "gone with the drag");

    // A drag given up anywhere leaves none behind.
    let from = found(cx, &tab(Outputs)).center();
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    for at in [
        from + point(px(12.0), px(4.0)),
        from + point(px(30.0), px(30.0)),
    ] {
        cx.simulate_mouse_move(at, MouseButton::Left, Modifiers::default());
    }
    draw(cx);
    assert!(places(cx)[0].is_some());
    cx.simulate_mouse_up(
        point(px(700.0), px(400.0)),
        MouseButton::Left,
        Modifiers::default(),
    );
    cx.run_until_parked();
    draw(cx);
    assert_eq!(places(cx), [None; 3]);
    assert_eq!(
        tabs(&shell, cx)[1],
        [Outputs, Assistant],
        "and moves nothing"
    );
}

fn press(label: &str, cx: &mut VisualTestContext) -> bool {
    let done = cx.update(|window, cx| crate::popup::press(label, window, cx));
    cx.run_until_parked();
    draw(cx);
    done
}

fn header_focused(
    shell: &Entity<Shell>,
    region: DockPlacement,
    cx: &mut VisualTestContext,
) -> bool {
    let keys = shell.read_with(cx, |s, _| s.header_keys.clone());
    cx.update(|window, cx| keys.header_focused(region, window, cx))
}

/// Press a tab and hold it over `to`, as a hand does before letting go.
fn hold(cx: &mut VisualTestContext, kind: PanelKind, to: Point<Pixels>) {
    let from = found(cx, &tab(kind)).center();
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    for at in [from + point(px(12.0), px(4.0)), to, to] {
        cx.simulate_mouse_move(at, MouseButton::Left, Modifiers::default());
    }
    draw(cx);
}

fn let_go(cx: &mut VisualTestContext, at: Point<Pixels>) {
    cx.simulate_mouse_up(at, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    draw(cx);
}

#[gpui_kit::test]
fn a_line_shows_where_a_dragged_tab_lands(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-line");
    let (shell, _events, cx) = wide(&dir, cx);
    show(&shell, Workflows, cx);
    show(&shell, Outputs, cx);
    assert!(
        drawn(cx, "panel-landing").is_none(),
        "no line without a drag"
    );
    // Over a tab: in the gap before it.
    let (models, outputs) = (found(cx, &tab(Models)), found(cx, &tab(Outputs)));
    hold(cx, Assistant, models.center());
    let line = found(cx, "panel-landing");
    assert!(
        line.left() > outputs.right() && line.right() < models.left(),
        "{line:?} between {outputs:?} and {models:?}"
    );
    // Over the first tab of the region at the window's edge: before it, and none of the line is cut off.
    let first = found(cx, &tab(Workflows));
    let room = found(cx, &format!("panel-tabs {}", region_name(Left)));
    cx.simulate_mouse_move(first.center(), MouseButton::Left, Modifiers::default());
    draw(cx);
    let line = found(cx, "panel-landing");
    assert!(
        line.left() >= room.left() && line.right() <= first.left(),
        "{line:?} before {first:?}"
    );
    // Over another region's content: after its last tab.
    let content = found(cx, &format!("region-content {}", region_name(Left)));
    let templates = found(cx, &tab(Templates));
    cx.simulate_mouse_move(content.center(), MouseButton::Left, Modifiers::default());
    draw(cx);
    let line = found(cx, "panel-landing");
    assert!(
        line.left() > templates.right() && line.top() < templates.bottom(),
        "{line:?} after {templates:?}"
    );
    // Over the canvas: no line, and none after the drop.
    cx.simulate_mouse_move(
        point(px(800.0), px(500.0)),
        MouseButton::Left,
        Modifiers::default(),
    );
    draw(cx);
    assert!(drawn(cx, "panel-landing").is_none());
    cx.simulate_mouse_move(content.center(), MouseButton::Left, Modifiers::default());
    let_go(cx, content.center());
    assert!(drawn(cx, "panel-landing").is_none());
    assert_eq!(tabs(&shell, cx)[0], [Workflows, Templates, Assistant]);
}

#[gpui_kit::test]
fn the_tab_menu_moves_a_panel_from_the_keyboard_or_the_pointer(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-menu");
    let (shell, _events, cx) = wide(&dir, cx);
    show(&shell, Outputs, cx);
    let keys = shell.read_with(cx, |s, _| s.header_keys.clone());
    cx.update(|window, cx| keys.focus_header(Right, window, cx));
    draw(cx);
    // The ring goes to the Assistant, the menu key opens its menu.
    cx.simulate_keystrokes("right right menu");
    assert!(!press("Move to Right Sidebar", cx), "its own region is off");
    assert!(!press("Move Right", cx), "the last tab goes no further");
    assert!(press("Move to Left Sidebar", cx));
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Workflows, Templates, Assistant],
            vec![Outputs, Models],
            vec![Queue, Log]
        ]
    );
    assert_eq!(shown(&shell, Left, cx), Some(Assistant));
    assert_eq!(regions(&shell, cx), [true, true, false]);
    assert!(
        header_focused(&shell, Left, cx),
        "the keyboard went along, the ring on it"
    );
    cx.simulate_keystrokes("menu");
    assert!(press("Move Left", cx));
    assert_eq!(tabs(&shell, cx)[0], [Workflows, Assistant, Templates]);
    cx.simulate_keystrokes("menu");
    assert!(press("Move Right", cx));
    assert_eq!(tabs(&shell, cx)[0], [Workflows, Templates, Assistant]);
    cx.simulate_keystrokes("menu");
    assert!(press("Move to Bottom Panel", cx));
    assert_eq!(tabs(&shell, cx)[2], [Queue, Log, Assistant]);
    assert_eq!(regions(&shell, cx), [true, true, true]);
    assert!(header_focused(&shell, Bottom, cx));
    // Enter shows the tab under the ring.
    cx.simulate_keystrokes("home enter");
    draw(cx);
    assert_eq!(shown(&shell, Bottom, cx), Some(Queue));
    assert!(
        header_focused(&shell, Bottom, cx),
        "the header keeps the keyboard"
    );

    // A right click opens the same menu, under the header.
    let models = found(cx, &tab(Models));
    cx.simulate_mouse_down(models.center(), MouseButton::Right, Modifiers::default());
    cx.run_until_parked();
    let menu = cx
        .update(|_, cx| crate::popup::open_rect(cx))
        .expect("a menu is open");
    assert!(menu.top() >= models.bottom(), "{menu:?} under {models:?}");
    assert!(press("Move to Left Sidebar", cx));
    assert_eq!(tabs(&shell, cx)[0], [Workflows, Templates, Models]);
    assert_eq!(tabs(&shell, cx)[1], [Outputs]);
    assert!(
        !header_focused(&shell, Left, cx),
        "a pointer's menu leaves the keyboard where it was"
    );
}

#[gpui_kit::test]
fn the_tab_key_reaches_a_region_header(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-tab-key");
    let (shell, _events, cx) = wide(&dir, cx);
    show(&shell, Log, cx);
    let reached = (0..60).any(|_| {
        cx.update(|window, cx| window.focus_next(cx));
        header_focused(&shell, Bottom, cx)
    });
    assert!(
        reached,
        "the bottom panel's header is a stop of the Tab key"
    );
}

#[gpui_kit::test]
fn the_arrangement_is_kept_for_every_size_class_and_across_a_restart(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-keep");
    let (shell, _events, cx) = wide(&dir, cx);
    let set_size = |shell: &Entity<Shell>, region, size: f32, cx: &mut VisualTestContext| {
        shell.update_in(cx, |s, window, cx| {
            s.area()
                .update(cx, |a, cx| a.set_dock_size(region, px(size), window, cx))
        });
        cx.run_until_parked();
    };
    // Each size class has sizes and open regions of its own.
    show(&shell, Outputs, cx);
    set_size(&shell, Right, 420.0, cx);
    resize(cx, MEDIUM);
    show(&shell, Queue, cx);
    set_size(&shell, Right, 330.0, cx);
    resize(cx, NARROW);
    show(&shell, Workflows, cx);
    resize(cx, WIDE);
    assert_eq!(dock_size(&shell, Right, cx), 420.0);

    moved(&shell, Assistant, PanelMove::To(Left, Some(Workflows)), cx);
    moved(&shell, Log, PanelMove::To(Right, Some(Outputs)), cx);
    moved(&shell, Templates, PanelMove::To(Bottom, None), cx);
    let want = [
        vec![Assistant, Workflows],
        vec![Log, Outputs, Models],
        vec![Queue, Templates],
    ];
    assert_eq!(tabs(&shell, cx), want);
    resize(cx, MEDIUM);
    assert_eq!(tabs(&shell, cx), want, "the same in the medium window");
    assert_eq!(dock_size(&shell, Right, cx), 330.0, "with its own sizes");
    assert_eq!(regions(&shell, cx), [false, true, true]);
    resize(cx, NARROW);
    assert_eq!(tabs(&shell, cx), want, "and in the narrow one");
    assert_eq!(
        regions(&shell, cx),
        [true, true, true],
        "it kept what was open when it first came"
    );
    assert_eq!(shown(&shell, Left, cx), Some(Workflows));
    resize(cx, WIDE);
    shell.update(cx, |s, cx| s.write_layout(cx));
    let saved = LayoutStore::in_data_dir(&dir.0).load();
    assert_eq!(saved.arrangement.tabs(Left).collect::<Vec<_>>(), want[0]);

    // A restart.
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert_eq!(tabs(&shell, cx), want);
    assert_eq!(dock_size(&shell, Right, cx), 420.0);
    assert_eq!(shown(&shell, Left, cx), Some(Assistant));
    resize(cx, MEDIUM);
    assert_eq!(tabs(&shell, cx), want);
    assert_eq!(dock_size(&shell, Right, cx), 330.0);

    // Reset Layout returns to the default.
    cx.dispatch_action(crate::actions::ResetLayout);
    cx.run_until_parked();
    draw(cx);
    let home = Arrangement::default();
    assert_eq!(
        tabs(&shell, cx),
        [Left, Right, Bottom].map(|r| home.tabs(r).collect::<Vec<_>>())
    );
    assert_eq!(regions(&shell, cx), [false; 3]);
    show(&shell, Assistant, cx);
    assert_eq!(shown(&shell, Right, cx), Some(Assistant));
}

#[gpui_kit::test]
fn layouts_of_0_1_0_to_0_1_3_open_with_every_panel_where_it_was(cx: &mut TestAppContext) {
    let home = Arrangement::default();
    let home = [Left, Right, Bottom].map(|r| home.tabs(r).collect::<Vec<_>>());
    // 0.1.3.
    let dir = Dir::new("dock-v6");
    std::fs::write(LayoutStore::in_data_dir(&dir.0).path(), V6).expect("written");
    let (shell, _events, cx) = wide(&dir, cx);
    assert_eq!(tabs(&shell, cx), home);
    assert_eq!(regions(&shell, cx), [false, true, true]);
    assert_eq!(shown(&shell, Right, cx), Some(Assistant));
    assert_eq!(shown(&shell, Bottom, cx), Some(Queue));
    let sizes = |shell: &Entity<Shell>, cx: &mut VisualTestContext| {
        [Left, Right, Bottom].map(|r| dock_size(shell, r, cx))
    };
    assert_eq!(sizes(&shell, cx), [296.0, 452.0, 228.0]);
    resize(cx, MEDIUM);
    assert_eq!(regions(&shell, cx), [false, true, false]);
    assert_eq!(shown(&shell, Right, cx), Some(Models));
    assert_eq!(sizes(&shell, cx)[1..], [371.0, 210.0]);
    resize(cx, NARROW);
    assert_eq!(regions(&shell, cx), [true, false, false]);
    assert_eq!(shown(&shell, Left, cx), Some(Templates));
    assert_eq!(sizes(&shell, cx)[0], 244.0);
    assert_eq!(tabs(&shell, cx), home);
    shell.update(cx, |s, cx| s.write_layout(cx));
    let saved = LayoutStore::in_data_dir(&dir.0).load();
    assert_eq!(saved.version, crate::layout_store::LAYOUT_VERSION);
    assert_eq!(saved.arrangement, Arrangement::default());

    // 0.1.0 to 0.1.2: the Assistant is a tab more, after Models.
    let dir = Dir::new("dock-v5");
    std::fs::write(LayoutStore::in_data_dir(&dir.0).path(), V5).expect("written");
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert_eq!(tabs(&shell, cx), home);
    assert_eq!(regions(&shell, cx), [true, true, false]);
    assert_eq!(shown(&shell, Left, cx), Some(Templates));
    assert_eq!(shown(&shell, Right, cx), Some(Models));
    assert_eq!(sizes(&shell, cx), [318.0, 404.0, 241.0]);
    resize(cx, MEDIUM);
    assert_eq!(regions(&shell, cx), [false, true, false]);
    assert_eq!(shown(&shell, Right, cx), Some(Outputs));
    assert_eq!(sizes(&shell, cx)[..2], [262.0, 336.0]);
}

#[gpui_kit::test]
fn a_panel_missing_from_the_arrangement_goes_home_and_an_unknown_one_gives_the_default(
    cx: &mut TestAppContext,
) {
    let dir = Dir::new("dock-missing");
    let path = LayoutStore::in_data_dir(&dir.0).path().to_path_buf();
    let file = serde_json::json!({"version": 7, "arrangement": {"left": ["graft.log", "graft.workflows"],
        "right": ["graft.outputs"], "bottom": ["graft.queue"]}});
    std::fs::write(&path, file.to_string()).expect("written");
    let (shell, _events, cx) = wide(&dir, cx);
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Log, Workflows, Templates],
            vec![Outputs, Models, Assistant],
            vec![Queue]
        ]
    );
    show(&shell, Log, cx);
    assert_eq!(shown(&shell, Left, cx), Some(Log));
    shell.update(cx, |s, cx| s.write_layout(cx));

    // A name this build does not know: the default layout, every region closed.
    let mut saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("saved")).expect("json");
    saved["arrangement"]["left"][0] = "graft.frames".into();
    std::fs::write(&path, saved.to_string()).expect("written");
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    let home = Arrangement::default();
    assert_eq!(
        tabs(&shell, cx),
        [Left, Right, Bottom].map(|r| home.tabs(r).collect::<Vec<_>>())
    );
    assert_eq!(regions(&shell, cx), [false; 3]);
}

#[gpui_kit::test]
fn the_assistant_turned_off_is_absent_and_comes_back_where_it_was(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-assistant");
    let (shell, _events, cx) = wide(&dir, cx);
    show(&shell, Queue, cx);
    moved(&shell, Assistant, PanelMove::To(Bottom, Some(Log)), cx);
    assert_eq!(tabs(&shell, cx)[2], [Queue, Assistant, Log]);
    shell.update(cx, |s, cx| s.write_layout(cx));

    crate::panels::set_assistant(false);
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert_eq!(
        tabs(&shell, cx),
        [
            vec![Workflows, Templates],
            vec![Outputs, Models],
            vec![Queue, Log]
        ]
    );
    assert!(drawn(cx, &tab(Assistant)).is_none());
    assert!(drawn(cx, "panel-button graft.assistant").is_none());
    moved(&shell, Log, PanelMove::To(Left, None), cx);
    assert_eq!(tabs(&shell, cx)[2], [Queue]);
    shell.update(cx, |s, cx| s.write_layout(cx));

    crate::panels::set_assistant(true);
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert_eq!(tabs(&shell, cx)[2], [Queue, Assistant], "back in its place");
    assert_eq!(tabs(&shell, cx)[0], [Workflows, Templates, Log]);
    assert_eq!(regions(&shell, cx), [true, false, true]);
    show(&shell, Assistant, cx);
    assert_eq!(shown(&shell, Bottom, cx), Some(Assistant));
}

/// A layout file where the panels are not at their homes yet, none of its regions built.
fn arranged(dir: &Dir, left: &[&str], right: &[&str], bottom: &[&str]) {
    let file = serde_json::json!({"version": 7, "arrangement": {"left": left, "right": right, "bottom": bottom}});
    std::fs::write(LayoutStore::in_data_dir(&dir.0).path(), file.to_string()).expect("written");
}

#[gpui_kit::test]
fn what_shows_a_panel_follows_it_to_its_region(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-follow");
    arranged(
        &dir,
        &["graft.workflows", "graft.templates", "graft.outputs"],
        &["graft.models", "graft.queue"],
        &["graft.log", "graft.assistant"],
    );
    let (shell, events, cx) = wide(&dir, cx);
    assert_eq!(regions(&shell, cx), [false; 3]);
    // The first output opens the region Outputs is in; its job opens nothing (the Run widget tells how it goes).
    events
        .try_send(super::layout_tests::output())
        .expect("sent");
    cx.run_until_parked();
    draw(cx);
    assert_eq!(regions(&shell, cx), [true, false, false]);
    assert_eq!(shown(&shell, Left, cx), Some(Outputs));
    show(&shell, Queue, cx);
    assert_eq!(regions(&shell, cx), [true, true, false]);
    assert_eq!(shown(&shell, Right, cx), Some(Queue));
    shell.update_in(cx, |s, window, cx| s.toggle(Right, window, cx));
    // A Window menu item's shortcut.
    cx.simulate_keystrokes("ctrl-4");
    draw(cx);
    assert_eq!(shown(&shell, Bottom, cx), Some(Log));
    // Ctrl+I shows the Assistant where it is (closing that region from its box: assistant::tests).
    cx.simulate_keystrokes("ctrl-i");
    draw(cx);
    assert_eq!(shown(&shell, Bottom, cx), Some(Assistant));
    shell.update_in(cx, |s, window, cx| s.toggle(Bottom, window, cx));
    cx.run_until_parked();
    assert_eq!(regions(&shell, cx), [true, false, false]);
    // The status bar's buttons stand in the group of their region: the left sidebar's at the left end, the
    // bottom panel's and the right sidebar's at the right end.
    let button = |kind: PanelKind, cx: &mut VisualTestContext| {
        found(cx, &format!("panel-button {}", kind.name()))
    };
    let (outputs, workflows) = (button(Outputs, cx), button(Workflows, cx));
    let (assistant, models, queue) = (button(Assistant, cx), button(Models, cx), button(Queue, cx));
    assert!(
        workflows.left() < outputs.left() && outputs.right() < px(400.0),
        "{outputs:?}"
    );
    assert!(
        px(1000.0) < assistant.left()
            && assistant.left() < models.left()
            && models.left() < queue.left()
    );
    cx.simulate_click(models.center(), Modifiers::default());
    cx.run_until_parked();
    draw(cx);
    assert_eq!(shown(&shell, Right, cx), Some(Models));
    cx.simulate_click(outputs.center(), Modifiers::default());
    cx.run_until_parked();
    assert_eq!(
        regions(&shell, cx),
        [false, true, false],
        "it closes the region that shows it"
    );
    // The header buttons of the panel shown, in the header of its region.
    show(&shell, Log, cx);
    assert!(
        found(cx, &format!("region-actions {}", region_name(Bottom)))
            .size
            .width
            > px(0.0)
    );
    show(&shell, Assistant, cx);
    show(&shell, Queue, cx);
    assert_eq!(
        found(cx, &format!("region-actions {}", region_name(Right)))
            .size
            .width,
        px(0.0)
    );
}

#[gpui_kit::test]
fn the_assistant_opens_wider_in_whichever_sidebar_it_is(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-wider");
    arranged(
        &dir,
        &["graft.assistant", "graft.workflows", "graft.templates"],
        &["graft.outputs", "graft.models"],
        &["graft.queue", "graft.log"],
    );
    let (shell, _events, cx) = wide(&dir, cx);
    cx.simulate_keystrokes("ctrl-i");
    draw(cx);
    assert_eq!(shown(&shell, Left, cx), Some(Assistant));
    let width = shell.read_with(cx, |_, _| {
        crate::theme::px_size(graft_tokens::Size::ChatPanelWidth)
    });
    assert!(dock_size(&shell, Left, cx) >= f32::from(width) - 0.5);
    assert!(dock_size(&shell, Left, cx) > graft_tokens::dock::SIDEBAR_WIDTH);
}

/// A layout of a 4K window in a smaller one: the panel gives way, the canvas stays, and the width comes back, also when
/// the smaller window was the one that saved it.
#[gpui_kit::test]
fn a_width_of_a_large_window_waits_for_one(cx: &mut TestAppContext) {
    const LARGE: (f32, f32) = (3840.0, 2100.0);
    const DESK: (f32, f32) = (1896.0, 1000.0);
    let dir = Dir::new("dock-large");
    let (shell, _events, cx) = wide(&dir, cx);
    resize(cx, LARGE);
    show(&shell, Workflows, cx);
    show(&shell, Outputs, cx);
    show(&shell, Queue, cx);
    let line = found(cx, "region-content Right Sidebar").left();
    drag(
        cx,
        point(line - px(1.0), px(900.0)),
        point(px(3840.0 - 1240.0), px(900.0)),
    );
    let asked = dock_size(&shell, Right, cx);
    assert!((asked - 1240.0).abs() < 2.0, "{asked}");
    let left = dock_size(&shell, Left, cx);
    shell.update_in(cx, |s, window, cx| {
        let area = s.area().clone();
        area.update(cx, |a, cx| a.set_dock_size(Bottom, px(900.0), window, cx));
    });
    resize(cx, DESK);
    let canvas = |shell: &Entity<Shell>, cx: &mut VisualTestContext| {
        DESK.0 - dock_size(shell, Left, cx) - dock_size(shell, Right, cx)
    };
    assert!(canvas(&shell, cx) >= DESK.0 * 0.4 - 1.0);
    assert_eq!(dock_size(&shell, Left, cx), left, "the wide one gives way");
    assert!((dock_size(&shell, Bottom, cx) - 600.0).abs() < 1.0);
    // Closed and opened again, it is still the same wish.
    for _ in 0..2 {
        shell.update_in(cx, |s, window, cx| s.toggle(Right, window, cx));
        cx.run_until_parked();
    }
    assert!(canvas(&shell, cx) >= DESK.0 * 0.4 - 1.0);
    shell.update(cx, |s, cx| s.write_layout(cx));
    resize(cx, LARGE);
    assert_eq!(dock_size(&shell, Right, cx), asked);
    assert_eq!(dock_size(&shell, Bottom, cx), 900.0);

    // The small window's session ended; the next one begins small and grows.
    let mut next = cx.cx.clone();
    let (shell, _events, cx) = wide(&dir, &mut next);
    assert!(dock_size(&shell, Right, cx) < 960.0);
    resize(cx, LARGE);
    assert_eq!(dock_size(&shell, Right, cx), asked);
    // What is dragged in the small window is the new wish.
    resize(cx, DESK);
    let line = found(cx, "region-content Right Sidebar").left();
    drag(
        cx,
        point(line - px(1.0), px(300.0)),
        point(px(DESK.0 - 500.0), px(300.0)),
    );
    resize(cx, LARGE);
    let now = dock_size(&shell, Right, cx);
    assert!((now - 500.0).abs() < 2.0, "{now}");
}

/// No tab's name is cut: with too little room the others become icons, and the log's search keeps its width.
#[gpui_kit::test]
fn narrow_panels_keep_their_names_and_their_search(cx: &mut TestAppContext) {
    let dir = Dir::new("dock-names");
    arranged(
        &dir,
        &["graft.workflows"],
        &[
            "graft.outputs",
            "graft.models",
            "graft.log",
            "graft.templates",
            "graft.queue",
            "graft.assistant",
        ],
        &[],
    );
    let (shell, _events, cx) = wide(&dir, cx);
    let kinds = [Outputs, Models, Log, Templates, Queue, Assistant];
    for (width, active) in [(240.0, Assistant), (240.0, Log), (900.0, Assistant)] {
        show(&shell, active, cx);
        shell.update_in(cx, |s, window, cx| {
            let area = s.area().clone();
            area.update(cx, |a, cx| a.set_dock_size(Right, px(width), window, cx));
        });
        for _ in 0..3 {
            cx.run_until_parked();
            draw(cx);
        }
        let end = found(cx, &format!("region-actions {}", region_name(Right))).left();
        let icon = crate::theme::px_size(graft_tokens::Size::Icon);
        for kind in kinds {
            let tab = found(cx, &tab(kind));
            assert!(tab.right() <= end, "{kind:?} at {width}: {tab:?} {end:?}");
            assert_eq!(tab.size.width > icon, width > 800.0, "{kind:?} at {width}");
        }
        if active == Log {
            let search = found(cx, "panel-search").size.width;
            let least = crate::theme::scaled(graft_tokens::dock::SEARCH_MIN);
            assert!(search >= least, "{search:?}");
        }
    }
}
