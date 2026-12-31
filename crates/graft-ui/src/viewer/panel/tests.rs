//! The panel as a person uses it: files in a folder, runs that finish, keys and clicks.

// By name: gpui's own `test` attribute comes with a glob import.
use gpui_kit::{
    AppContext as _, Bounds, Entity, Focusable as _, Modifiers, MouseButton, MouseDownEvent, MouseUpEvent, Pixels, Point,
    TestAppContext, VisualTestContext, point, px, size,
};
use graft_core::EngineEvent;
use graft_engine::{JobId, JobStatus, OutputRecord, RunEvent};
use std::path::{Path, PathBuf};

use super::{OutputsPanel, ViewMode, folders};
use crate::bridge::EngineBridge;
use crate::viewer::item::{self, Thumb};
use crate::viewer::options::ViewerOptions;
use crate::{opener, popup, snack};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-panel-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(graft_types::fs_util::canonicalize(&dir).unwrap())
    }

    /// Pictures `names`, the first the newest.
    fn pictures(self, names: &[&str]) -> Self {
        for (age, name) in names.iter().enumerate() {
            self.picture(name, 64, 48, age as u64);
        }
        self
    }

    fn picture(&self, name: &str, w: u32, h: u32, age: u64) -> PathBuf {
        let path = self.0.join(name);
        image::RgbImage::from_pixel(w, h, image::Rgb([90, 140, 200])).save(&path).unwrap();
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(60 + age * 60);
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type Feed = async_channel::Sender<EngineEvent>;

/// The panel over `dir` in a window, its files listed.
fn open(dir: &Path, cx: &mut TestAppContext) -> (Entity<OutputsPanel>, Feed, &'static mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::viewer::install_keys(cx);
    });
    opener::launched();
    let (feed, events) = async_channel::unbounded();
    let outputs = dir.to_path_buf();
    let (panel, cx) = cx.add_window_view(|_, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
        OutputsPanel::with(ViewerOptions { outputs_dir: Some(outputs), ..Default::default() }, bridge, cx)
    });
    // A context that lives as long as the test.
    let cx: &'static mut VisualTestContext = Box::leak(Box::new(cx.clone()));
    cx.simulate_resize(size(px(420.0), px(900.0)));
    settle(cx);
    cx.update(|window, cx| {
        let focus = panel.focus_handle(cx);
        window.focus(&focus, cx);
    });
    settle(cx);
    (panel, feed, cx)
}

/// Runs what waits and draws, until nothing changes any more.
fn settle(cx: &mut VisualTestContext) {
    for _ in 0..4 {
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }
    cx.run_until_parked();
}

fn names(panel: &Entity<OutputsPanel>, cx: &mut VisualTestContext) -> Vec<String> {
    panel.read_with(cx, |p, _| p.items.iter().map(|i| i.name.clone()).collect())
}

fn selected(panel: &Entity<OutputsPanel>, cx: &mut VisualTestContext) -> Option<String> {
    panel.read_with(cx, |p, _| p.selected(p.a).map(|i| i.name.clone()))
}

fn id_of(panel: &Entity<OutputsPanel>, name: &str, cx: &mut VisualTestContext) -> u64 {
    panel.read_with(cx, |p, _| p.items.iter().find(|i| i.name == name).unwrap().id)
}

fn place(name: String, cx: &mut VisualTestContext) -> Bounds<Pixels> {
    // The tests ask for a handful of names.
    let name: &'static str = Box::leak(name.into_boxed_str());
    cx.debug_bounds(name).unwrap_or_else(|| panic!("no {name}"))
}

fn tile(panel: &Entity<OutputsPanel>, name: &str, cx: &mut VisualTestContext) -> Point<Pixels> {
    let id = id_of(panel, name, cx);
    place(format!("output-{id}"), cx).center()
}

/// Presses and lets go `times` times in one place, as quick clicks do.
fn clicks(at: Point<Pixels>, times: usize, cx: &mut VisualTestContext) {
    for click_count in 1..=times {
        cx.simulate_event(MouseDownEvent { position: at, click_count, button: MouseButton::Left, ..Default::default() });
        cx.simulate_event(MouseUpEvent { position: at, click_count, button: MouseButton::Left, ..Default::default() });
    }
    settle(cx);
}

/// A run that saved `path` ends.
fn finish_run(feed: &Feed, job: &str, path: &Path, cx: &mut VisualTestContext) {
    let record: OutputRecord = serde_json::from_value(serde_json::json!({
        "job": job, "node": "n_1", "port": "image", "index": 0, "kind": "saved", "path": path, "mime": "image/png",
        "bytes": 100, "width": 64, "height": 48, "duration_ms": null, "manifest": item::sidecar_of(path)
    }))
    .unwrap();
    let run = RunEvent::JobFinished { job: JobId(job.into()), status: JobStatus::Succeeded, outputs: vec![record], error: None };
    feed.send_blocking(EngineEvent::Run { run }).unwrap();
    settle(cx);
}

#[gpui_kit::test]
fn a_finished_run_shows_its_output_only_when_nothing_is_going_on(cx: &mut TestAppContext) {
    let dir = Dir::new("follow").pictures(&["a.png", "b.png"]);
    let (panel, feed, cx) = open(&dir.0, cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("a.png"), "the newest shows");
    finish_run(&feed, "j1", &dir.picture("c.png", 64, 48, 0), cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("c.png"), "the view was as it was left");

    // Zoomed in.
    panel.update(cx, |p, cx| p.zoom_by(2.0, cx));
    finish_run(&feed, "j2", &dir.picture("d.png", 64, 48, 0), cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("c.png"));
    let button = place("new-output".into(), cx).center();
    clicks(button, 1, cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("d.png"));
    assert!(cx.debug_bounds("new-output").is_none(), "seen: the button goes");

    // Comparing.
    let a = id_of(&panel, "a.png", cx);
    panel.update(cx, |p, cx| p.select_b(a, cx));
    finish_run(&feed, "j3", &dir.picture("e.png", 64, 48, 0), cx);
    panel.read_with(cx, |p, _| assert_eq!((p.mode, p.b.is_some(), p.new_output.is_some()), (ViewMode::Wipe, true, true)));
    assert_eq!(selected(&panel, cx).as_deref(), Some("d.png"));

    // An older output was chosen.
    cx.simulate_keystrokes("escape");
    settle(cx);
    let old = tile(&panel, "b.png", cx);
    clicks(old, 1, cx);
    finish_run(&feed, "j4", &dir.picture("f.png", 64, 48, 0), cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"));
    assert!(cx.debug_bounds("new-output").is_some());
}

#[gpui_kit::test]
fn a_mask_stays_until_it_is_saved_or_cleared(cx: &mut TestAppContext) {
    let dir = Dir::new("mask").pictures(&["a.png", "b.png"]);
    let (panel, feed, cx) = open(&dir.0, cx);
    let paint = |panel: &Entity<OutputsPanel>, cx: &mut VisualTestContext| {
        panel.update(cx, |p, cx| {
            p.mask_edit(
                |m| {
                    m.begin_stroke(20.0, 20.0);
                    m.end_stroke();
                },
                cx,
            )
        });
    };
    let covered = |panel: &Entity<OutputsPanel>, cx: &mut VisualTestContext| panel.read_with(cx, |p, _| p.mask().map(|m| m.coverage_percent()));
    panel.update(cx, |p, cx| p.set_mode(ViewMode::Mask, cx));
    settle(cx);
    paint(&panel, cx);
    let painted = covered(&panel, cx).unwrap();
    assert!(painted > 0.0);

    finish_run(&feed, "j1", &dir.picture("c.png", 64, 48, 0), cx);
    assert_eq!((selected(&panel, cx).as_deref(), covered(&panel, cx)), (Some("a.png"), Some(painted)), "a run takes no mask away");

    let (b, a) = (id_of(&panel, "b.png", cx), id_of(&panel, "a.png", cx));
    panel.update(cx, |p, cx| p.select_a(b, cx));
    settle(cx);
    assert_eq!(covered(&panel, cx), Some(0.0), "b has a mask of its own");
    panel.update(cx, |p, cx| p.select_a(a, cx));
    settle(cx);
    assert_eq!(covered(&panel, cx), Some(painted), "the mask of a is as it was");
    panel.read_with(cx, |p, _| assert_eq!(p.masks.len(), 1, "an empty mask is not kept"));

    cx.simulate_keystrokes("ctrl-z");
    assert_eq!(covered(&panel, cx), Some(0.0));
    cx.simulate_keystrokes("ctrl-shift-z");
    assert_eq!(covered(&panel, cx), Some(painted));

    panel.update(cx, |p, cx| p.save_mask(cx));
    cx.simulate_keystrokes("escape");
    settle(cx);
    panel.read_with(cx, |p, _| assert!(p.masks.is_empty() && p.mode == ViewMode::Single, "saved and left"));
}

#[gpui_kit::test]
fn a_deleted_output_comes_back_and_the_question_is_about_the_one_shown(cx: &mut TestAppContext) {
    let dir = Dir::new("delete").pictures(&["a.png", "b.png", "c.png"]);
    std::fs::write(item::sidecar_of(&dir.0.join("b.png")), b"{}").unwrap();
    let (panel, _feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("delete");
    panel.read_with(cx, |p, _| assert_eq!(p.confirm_delete, p.a));
    cx.simulate_keystrokes("right");
    settle(cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"));
    panel.read_with(cx, |p, _| assert_eq!(p.confirm_delete, None, "another output: the question goes"));

    cx.simulate_keystrokes("delete escape");
    panel.read_with(cx, |p, _| assert_eq!(p.confirm_delete, None));
    assert_eq!(names(&panel, cx).len(), 3);

    cx.simulate_keystrokes("delete enter");
    settle(cx);
    assert_eq!(names(&panel, cx), ["a.png", "c.png"]);
    assert!(!dir.0.join("b.png").exists() && !item::sidecar_of(&dir.0.join("b.png")).exists());
    let (text, buttons) = cx.update(|_, cx| snack::shown(cx)).unwrap();
    assert_eq!((text.as_str(), buttons.as_slice()), ("Moved b.png to the trash.", &["Undo".to_owned()][..]));
    assert!(cx.update(|window, cx| snack::press("Undo", window, cx)));
    settle(cx);
    assert_eq!(names(&panel, cx), ["a.png", "b.png", "c.png"], "in its old place");
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"));
    assert!(item::sidecar_of(&dir.0.join("b.png")).exists());

    cx.simulate_keystrokes("delete enter");
    settle(cx);
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(names(&panel, cx).len(), 3, "Ctrl+Z too");
}

#[gpui_kit::test]
fn a_double_click_opens_the_file_once_and_a_drag_does_not(cx: &mut TestAppContext) {
    let dir = Dir::new("double").pictures(&["a.png", "b.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let at = tile(&panel, "b.png", cx);
    clicks(at, 1, cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"), "the first click selects at once");
    assert!(opener::launched().is_empty());
    let at = tile(&panel, "a.png", cx);
    clicks(at, 5, cx);
    assert_eq!(opener::launched(), [dir.0.join("a.png")], "a thumbnail, once for a row of clicks");

    // The large picture.
    let view = panel.read_with(cx, |p, _| p.bounds.get().center());
    let b = id_of(&panel, "b.png", cx);
    panel.update(cx, |p, cx| p.select_a(b, cx));
    settle(cx);
    clicks(view, 2, cx);
    assert_eq!(opener::launched(), [dir.0.join("b.png")]);
    // A second press that moves pans.
    let down = |click_count| MouseDownEvent { position: view, click_count, button: MouseButton::Left, ..Default::default() };
    let moved = view + point(px(40.0), px(0.0));
    cx.simulate_event(down(2));
    cx.simulate_mouse_move(moved, MouseButton::Left, Modifiers::default());
    cx.simulate_event(MouseUpEvent { position: moved, click_count: 2, button: MouseButton::Left, ..Default::default() });
    assert!(opener::launched().is_empty());
    panel.read_with(cx, |p, _| assert!(p.xform.pan.0 > 30.0));

    let a = id_of(&panel, "a.png", cx);
    panel.update(cx, |p, cx| p.select_a(a, cx));
    cx.simulate_keystrokes("o");
    assert_eq!(opener::launched(), [dir.0.join("a.png")], "the key too");
}

#[gpui_kit::test]
fn the_menu_of_a_thumbnail_has_the_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("menu").pictures(&["a.png", "b.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let at = tile(&panel, "b.png", cx);
    cx.simulate_mouse_down(at, MouseButton::Right, Modifiers::default());
    cx.simulate_mouse_up(at, MouseButton::Right, Modifiers::default());
    let panel_has_it = cx.update(|window, cx| panel.focus_handle(cx).is_focused(window));
    assert!(!panel_has_it, "the press that opened the menu left the keyboard with it");
    let (b, menu) = (id_of(&panel, "b.png", cx), cx.update(|_, cx| popup::current(cx)));
    panel.read_with(cx, |p, _| assert_eq!(p.menu_for, menu.map(|m| (b, m)), "and its thumbnail is outlined"));
    assert_eq!(selected(&panel, cx).as_deref(), Some("a.png"));
    assert!(cx.update(|window, cx| popup::press("Delete…", window, cx)));
    settle(cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"), "the question is under its picture");
}

#[gpui_kit::test]
fn the_switcher_lists_what_the_pair_can_show(cx: &mut TestAppContext) {
    use ViewMode::*;
    let dir = Dir::new("modes").pictures(&["a.png", "b.jpg", "c.png"]);
    for (i, name) in ["one.wav", "two.wav", "one.mp4", "two.mp4", "cup.glb"].iter().enumerate() {
        std::fs::write(dir.0.join(name), b"x").unwrap();
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(3600 * (i as u64 + 1));
        std::fs::File::options().write(true).open(dir.0.join(name)).unwrap().set_modified(time).unwrap();
    }
    let (panel, _feed, cx) = open(&dir.0, cx);
    let mut pair = |a: &str, b: &str| {
        let (a, b) = (id_of(&panel, a, cx), id_of(&panel, b, cx));
        panel.update(cx, |p, cx| {
            p.back_to_single(cx);
            p.select_a(a, cx);
            p.select_b(b, cx);
            (p.modes(), p.mode)
        })
    };
    assert_eq!(pair("a.png", "b.jpg"), (vec![Single, Side, Wipe, Difference, Onion, Manifest], Wipe));
    assert_eq!(pair("one.mp4", "two.mp4"), (vec![Single, Side, Wipe, Manifest], Wipe));
    assert_eq!(pair("one.wav", "two.wav"), (vec![Single, Side, Manifest], Side));
    assert_eq!(pair("a.png", "one.wav"), (vec![Single, Manifest], Manifest));
    // A mode the next pair has not is left.
    pair("a.png", "c.png");
    let clip = id_of(&panel, "one.mp4", cx);
    panel.update(cx, |p, cx| {
        p.set_mode(Difference, cx);
        assert!(p.shows_pixels(), "zoom works in the comparison");
        p.select_a(clip, cx);
        assert_eq!(p.mode, Manifest);
    });
}

/// A large picture is read at the size it is shown; its whole size only when the person zooms in, and the next one while
/// they go through the list. Its thumbnail stands in until then.
#[gpui_kit::test]
fn a_large_picture_is_read_as_fine_as_it_is_shown(cx: &mut TestAppContext) {
    let dir = Dir::new("sharp");
    for (age, name) in ["a.png", "b.png", "c.png", "d.png"].iter().enumerate() {
        dir.picture(name, 3000, 2000, age as u64);
    }
    let (panel, _feed, cx) = open(&dir.0, cx);
    let level = |name: &str, cx: &mut VisualTestContext| {
        let id = id_of(&panel, name, cx);
        panel.read_with(cx, |p, _| p.pixels_of(Some(id)).map(|l| l.level()))
    };
    assert!(level("a.png", cx).is_some_and(|l| l > 0), "{:?}", level("a.png", cx));
    assert_eq!(level("b.png", cx), None, "nobody asked for it");
    panel.read_with(cx, |p, _| {
        let held = p.pixels_of(p.a).unwrap().bytes();
        assert!(held < 3000 * 2000 * 4 / 2, "{held} bytes");
        assert_eq!(p.zoom_percent(), Some((f32::from(p.bounds.get().size.width) / 30.0).round() as u32), "of the file's own size");
    });
    cx.simulate_keystrokes("1");
    settle(cx);
    assert_eq!(level("a.png", cx), Some(0), "every pixel at 100 %");
    let b = id_of(&panel, "b.png", cx);
    // Before anything is read: the thumbnail, at the size of the file.
    cx.update(|_, cx| {
        panel.update(cx, |p, cx| {
            p.step_selection(super::Step::By(1), cx);
            let there = p.picture(p.item(b).unwrap()).unwrap();
            assert_eq!((there.dims, there.loaded.is_none(), there.thumb.is_some()), ((3000, 2000), true, true));
        })
    });
    settle(cx);
    assert!(level("b.png", cx).is_some_and(|l| l > 0) && level("c.png", cx).is_some(), "and the next one ahead");
    assert_eq!(level("d.png", cx), None);
    cx.simulate_keystrokes("end");
    settle(cx);
    assert_eq!((level("a.png", cx), level("b.png", cx)), (None, None), "what is left behind is given back");
}

/// Every output is in the list; only the rows on screen get thumbnails; the keys walk through all of it.
#[gpui_kit::test]
fn a_long_list_is_whole_and_makes_only_the_thumbnails_on_screen(cx: &mut TestAppContext) {
    let dir = Dir::new("long");
    let one = dir.picture("one.png", 8, 8, 0);
    for i in 0..1500 {
        std::fs::copy(&one, dir.0.join(format!("out_{i:05}.png"))).unwrap();
    }
    let (panel, _feed, cx) = open(&dir.0, cx);
    assert_eq!(names(&panel, cx).len(), 1501);
    let made = |cx: &mut VisualTestContext| panel.read_with(cx, |p, _| p.items.iter().filter(|i| matches!(i.thumb, Thumb::Ready(_))).count());
    let first = made(cx);
    assert!((4..200).contains(&first), "{first} thumbnails");
    let columns = panel.read_with(cx, |p, _| p.grid_shape.0);
    cx.simulate_keystrokes("home down");
    let at = |cx: &mut VisualTestContext| panel.read_with(cx, |p, _| p.items.iter().position(|i| Some(i.id) == p.a));
    assert_eq!(at(cx), Some(columns), "a row down");
    cx.simulate_keystrokes("up up");
    assert_eq!(at(cx), Some(0));
    cx.simulate_keystrokes("end");
    settle(cx);
    assert_eq!(at(cx), Some(1500));
    let id = panel.read_with(cx, |p, _| p.a.unwrap());
    let shown = place(format!("output-{id}"), cx);
    assert!(shown.bottom() <= px(900.0), "the selection is in view: {shown:?}");
    assert!(made(cx) < 400);
    panel.update(cx, |p, _| {
        p.query = "00777".into();
        assert_eq!(p.visible().count(), 1, "the search finds the old ones");
    });
}

/// Thumbnails are given back once there are more than the memory should hold.
#[gpui_kit::test]
fn thumbnails_off_screen_are_released(cx: &mut TestAppContext) {
    let dir = Dir::new("held");
    let one = dir.picture("one.png", 8, 8, 0);
    for i in 0..700 {
        std::fs::copy(&one, dir.0.join(format!("out_{i:05}.png"))).unwrap();
    }
    let (panel, _feed, cx) = open(&dir.0, cx);
    for _ in 0..60 {
        cx.simulate_keystrokes("pagedown");
        settle(cx);
    }
    panel.read_with(cx, |p, _| {
        let ready = p.items.iter().filter(|i| i.thumb.image().is_some()).count();
        assert!(ready <= 400 && ready == p.held, "{ready} held, {} counted", p.held);
        assert!(p.items.iter().any(|i| matches!(i.thumb, Thumb::Unseen)));
    });
}

#[test]
fn the_outputs_of_every_project_are_listed_too() {
    let dir = std::env::temp_dir().join(format!("graft-outputs-dirs-{}", std::process::id()));
    let (ui, outputs, shoot) = (dir.join("ui"), dir.join("outputs"), dir.join("shoot"));
    std::fs::create_dir_all(&outputs).unwrap();
    let project = graft_core::project::create(&shoot, "").unwrap();
    graft_core::project::register(&ui, &project.path).unwrap();
    std::fs::write(outputs.join("a.png"), b"x").unwrap();
    std::fs::write(shoot.join("outputs/b.png"), b"x").unwrap();
    let mut names: Vec<_> = item::scan_dirs(&folders(Some(outputs), Some(&ui)))
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["a.png", "b.png"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_save_nodes_own_folder_lists_what_graft_wrote_there() {
    let dir = std::env::temp_dir().join(format!("graft-outputs-own-{}", std::process::id()));
    let (ui, outputs, own) = (dir.join("ui"), dir.join("outputs"), dir.join("own"));
    for d in [&ui, &outputs, &own] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(ui.join("output-folders.json"), serde_json::to_vec(&[&own, &outputs]).unwrap()).unwrap();
    let (saved, mine) = (own.join("graft_00001.png"), own.join("holiday.png"));
    for path in [&saved, &item::sidecar_of(&saved), &mine, &outputs.join("a.png")] {
        std::fs::write(path, b"x").unwrap();
    }
    let mut found = item::scan_dirs(&folders(Some(outputs.clone()), Some(&ui)));
    found.sort();
    assert_eq!(found, [outputs.join("a.png"), saved]);
    std::fs::remove_dir_all(&dir).unwrap();
}
