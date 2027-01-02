//! The panel as a person uses it: files in a folder, runs that finish, keys and clicks.

// By name: gpui's own `test` attribute comes with a glob import.
use gpui_kit::{
    AppContext as _, Bounds, Context, Entity, Focusable as _, IntoElement, KeyUpEvent, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseUpEvent, Pixels, Point,
    ParentElement as _, Render, Styled as _, TestAppContext, VisualTestContext, Window, div, point, px, size,
};
use graft_core::{EngineEvent, OutputMark};
use graft_engine::{JobId, JobStatus, OutputRecord, RunEvent};
use std::path::{Path, PathBuf};

use super::{OutputsPanel, ViewMode, folders};
use crate::bridge::EngineBridge;
use crate::viewer::item::{self, Thumb};
use crate::viewer::options::ViewerOptions;
use crate::{dialog, opener, popup, snack};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        // Two tests may choose one name, and run beside each other.
        static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("graft-panel-{name}-{}-{n}", std::process::id()));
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

/// The question on screen: its title and what it says.
fn asked(cx: &mut VisualTestContext) -> Option<(String, Vec<String>)> {
    cx.update(|window, cx| dialog::asked(window, cx))
}

/// A key on the question; a button is pressed when the key comes up.
fn answer(key: &'static str, cx: &mut VisualTestContext) {
    cx.simulate_keystrokes(key);
    cx.simulate_event(KeyUpEvent { keystroke: Keystroke::parse(key).unwrap() });
    settle(cx);
}

/// An output that goes while it is asked about takes its question along; of several, the others are still asked about.
#[gpui_kit::test]
fn the_question_follows_the_outputs_it_is_about(cx: &mut TestAppContext) {
    let dir = Dir::new("gone").pictures(&["a.png", "b.png", "c.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("ctrl-a delete");
    settle(cx);
    assert_eq!(asked(cx).unwrap().0, "Delete 3 outputs?");
    let forget = |name: &str, cx: &mut VisualTestContext| {
        let id = id_of(&panel, name, cx);
        panel.update(cx, |p, cx| p.delete(vec![id], cx));
        settle(cx);
    };
    forget("a.png", cx);
    assert_eq!(asked(cx).unwrap().0, "Delete 2 outputs?");
    forget("b.png", cx);
    assert_eq!(asked(cx).unwrap().0, "Delete c.png?");
    forget("c.png", cx);
    assert!(asked(cx).is_none(), "nothing is left to ask about");
}

/// The panel in a window that gives way to its full view, as the shell's does.
struct Stage(Entity<OutputsPanel>);

impl Render for Stage {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let full = self.0.read(cx).full();
        let panel = if full.is_none() { Some(self.0.clone()) } else { None };
        div().relative().size_full().children(full).children(panel).children(dialog::layer(window, cx))
    }
}

/// The panel over `dir` in a window, its files listed.
fn open(dir: &Path, cx: &mut TestAppContext) -> (Entity<OutputsPanel>, Feed, &'static mut VisualTestContext) {
    open_with(None, dir, cx)
}

fn open_with(engine: Option<std::sync::Arc<graft_core::LocalEngine>>, dir: &Path, cx: &mut TestAppContext) -> (Entity<OutputsPanel>, Feed, &'static mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::viewer::install_keys(cx);
    });
    opener::launched();
    let (feed, events) = async_channel::unbounded();
    let outputs = dir.to_path_buf();
    let (window, cx) = cx.add_window_view(|_, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(engine, Some(events), cx));
        Stage(cx.new(|cx| OutputsPanel::with(ViewerOptions { outputs_dir: Some(outputs), ..Default::default() }, bridge, cx)))
    });
    let panel = window.read_with(cx, |w, _| w.0.clone());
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
fn a_deleted_output_comes_back_and_the_question_names_it(cx: &mut TestAppContext) {
    let dir = Dir::new("delete").pictures(&["a.png", "b.png", "c.png"]);
    std::fs::write(item::sidecar_of(&dir.0.join("b.png")), b"{}").unwrap();
    let (panel, _feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("right delete");
    settle(cx);
    let (title, text) = asked(cx).expect("a question");
    assert_eq!(title, "Delete b.png?");
    assert!(text[0].starts_with("It goes to the trash with the files saved with it."), "its details file: {text:?}");
    let (ask, window) = (place("ask".into(), cx), cx.update(|window, _| window.viewport_size()));
    assert!((ask.center().x - window.width / 2.0).abs() < px(1.0) && (ask.center().y - window.height / 2.0).abs() < px(1.0), "{ask:?} in {window:?}");
    let b = id_of(&panel, "b.png", cx);
    let picture = place(format!("asked-output-{b}"), cx);
    assert!(ask.contains(&picture.origin) && ask.contains(&picture.bottom_right()), "its picture is in it: {picture:?}");
    cx.simulate_keystrokes("right");
    settle(cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"), "keys stay in the question");

    answer("escape", cx);
    assert!(asked(cx).is_none());
    assert_eq!(names(&panel, cx).len(), 3);

    cx.simulate_keystrokes("delete");
    settle(cx);
    answer("enter", cx);
    assert_eq!(names(&panel, cx), ["a.png", "c.png"]);
    assert!(!dir.0.join("b.png").exists() && !item::sidecar_of(&dir.0.join("b.png")).exists());
    let (text, buttons) = cx.update(|_, cx| snack::shown(cx)).unwrap();
    assert_eq!((text.as_str(), buttons.as_slice()), ("Moved b.png to the trash.", &["Undo".to_owned()][..]));
    assert!(cx.update(|window, cx| snack::press("Undo", window, cx)));
    settle(cx);
    assert_eq!(names(&panel, cx), ["a.png", "b.png", "c.png"], "in its old place");
    assert_eq!(selected(&panel, cx).as_deref(), Some("b.png"));
    assert!(item::sidecar_of(&dir.0.join("b.png")).exists());

    cx.simulate_keystrokes("delete");
    settle(cx);
    answer("enter", cx);
    assert_eq!(names(&panel, cx).len(), 2);
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(names(&panel, cx).len(), 3, "Ctrl+Z too");

    // One that nothing lies beside: the question speaks of no other files.
    let c = id_of(&panel, "c.png", cx);
    panel.update(cx, |p, cx| p.select_a(c, cx));
    settle(cx);
    cx.simulate_keystrokes("delete");
    settle(cx);
    let (title, text) = asked(cx).expect("a question");
    assert!(title == "Delete c.png?" && text[0].starts_with("It goes to the trash. "), "{text:?}");
    answer("escape", cx);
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
    assert_eq!(asked(cx).unwrap().0, "Delete b.png?");
    assert_eq!(selected(&panel, cx).as_deref(), Some("a.png"), "what is on screen stays");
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

fn mark_of(panel: &Entity<OutputsPanel>, name: &str, cx: &mut VisualTestContext) -> Option<OutputMark> {
    panel.read_with(cx, |p, _| p.items.iter().find(|i| i.name == name).unwrap().mark)
}

fn chosen(panel: &Entity<OutputsPanel>, cx: &mut VisualTestContext) -> Vec<String> {
    panel.read_with(cx, |p, _| p.items.iter().filter(|i| p.chosen.contains(&i.id)).map(|i| i.name.clone()).collect())
}

fn click_with(at: Point<Pixels>, modifiers: Modifiers, cx: &mut VisualTestContext) {
    cx.simulate_click(at, modifiers);
    settle(cx);
}

fn ctrl_click(at: Point<Pixels>, cx: &mut VisualTestContext) {
    let ctrl = cx.update(|_, cx| Modifiers::secondary_key(cx));
    click_with(at, ctrl, cx);
}

/// A night's pictures, gone through with the keyboard alone: looked at large, kept or rejected, and only then the
/// rejected ones deleted, after a question, with a way back.
#[gpui_kit::test]
fn a_night_of_pictures_is_reviewed_with_the_keyboard(cx: &mut TestAppContext) {
    use OutputMark::{Keep, Reject};
    let all: Vec<String> = (0..8).map(|n| format!("{n}.png")).collect();
    let dir = Dir::new("review").pictures(&all.iter().map(String::as_str).collect::<Vec<_>>());
    let (panel, _feed, cx) = open(&dir.0, cx);
    let full = |cx: &mut VisualTestContext| panel.read_with(cx, |p, _| p.full().is_some());
    cx.simulate_keystrokes("space");
    settle(cx);
    assert!(full(cx), "Space opens the picture over the window");
    cx.simulate_keystrokes("k x x right k");
    settle(cx);
    let marks: Vec<_> = all.iter().map(|n| mark_of(&panel, n, cx)).collect();
    assert_eq!(marks, [Some(Keep), Some(Reject), Some(Reject), None, Some(Keep), None, None, None]);
    assert_eq!(selected(&panel, cx).as_deref(), Some("5.png"), "each goes on to the next");
    assert_eq!(names(&panel, cx).len(), 8, "a rejected one is still there");
    assert!(all.iter().all(|n| dir.0.join(n).exists()));

    // One too many: back on it, without its mark.
    cx.simulate_keystrokes("x ctrl-z");
    settle(cx);
    assert_eq!((selected(&panel, cx).as_deref(), mark_of(&panel, "5.png", cx)), (Some("5.png"), None));
    // At the end it stays, and says so.
    cx.simulate_keystrokes("end k k k");
    settle(cx);
    assert_eq!((selected(&panel, cx).as_deref(), mark_of(&panel, "7.png", cx)), (Some("7.png"), Some(Keep)));
    panel.read_with(cx, |p, _| assert!(p.notice.as_ref().unwrap().text.contains("3 kept, 2 rejected, 3 to go")));

    cx.simulate_keystrokes("space");
    settle(cx);
    assert!(!full(cx), "and Space closes it");
    assert_eq!(selected(&panel, cx).as_deref(), Some("7.png"), "at the same picture");

    let tab = place("mark-rejected".into(), cx).center();
    clicks(tab, 1, cx);
    let shown = panel.read_with(cx, |p, _| p.visible().map(|(_, i)| i.name.clone()).collect::<Vec<_>>());
    assert_eq!(shown, ["1.png", "2.png"]);
    assert_eq!(selected(&panel, cx).as_deref(), Some("1.png"), "the view shows one of them");
    let clear = place("trash-rejected".into(), cx).center();
    clicks(clear, 1, cx);
    assert_eq!(names(&panel, cx).len(), 8, "it asks first");
    cx.simulate_keystrokes("x k escape");
    settle(cx);
    assert_eq!((names(&panel, cx).len(), mark_of(&panel, "1.png", cx)), (8, Some(Reject)), "no key but Enter answers it");
    clicks(clear, 1, cx);
    settle(cx);
    assert_eq!(asked(cx).unwrap().0, "Delete 2 outputs?");
    answer("enter", cx);
    assert_eq!(names(&panel, cx), ["0.png", "3.png", "4.png", "5.png", "6.png", "7.png"]);
    assert!(!dir.0.join("1.png").exists() && !dir.0.join("2.png").exists());
    assert_eq!(cx.update(|_, cx| snack::shown(cx)).unwrap().0, "Moved 2 outputs to the trash.");
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(names(&panel, cx), all, "all of them, where they were");
    assert_eq!(mark_of(&panel, "2.png", cx), Some(Reject), "with their marks");
}

/// A run that ends meanwhile adds its picture and takes nothing away, and one that gets the name of a rejected picture
/// is not rejected.
#[gpui_kit::test]
fn a_new_picture_does_not_disturb_the_review(cx: &mut TestAppContext) {
    let dir = Dir::new("meanwhile").pictures(&["a.png", "b.png", "c.png"]);
    let (panel, feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("space right x");
    settle(cx);
    finish_run(&feed, "j1", &dir.picture("d.png", 64, 48, 0), cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("c.png"));
    assert!(panel.read_with(cx, |p, _| p.full().is_some() && p.new_output.is_some()));
    std::fs::remove_file(dir.0.join("b.png")).unwrap();
    finish_run(&feed, "j2", &dir.picture("b.png", 64, 48, 30), cx);
    assert_eq!(mark_of(&panel, "b.png", cx), None);
}

#[gpui_kit::test]
fn several_are_chosen_as_in_a_file_manager(cx: &mut TestAppContext) {
    let all = ["a.png", "b.png", "c.png", "d.png", "e.png"];
    let dir = Dir::new("several").pictures(&all);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let at = |name: &str, cx: &mut VisualTestContext| tile(&panel, name, cx);
    let (b, d) = (at("b.png", cx), at("d.png", cx));
    clicks(b, 1, cx);
    click_with(d, Modifiers::shift(), cx);
    assert_eq!(chosen(&panel, cx), ["b.png", "c.png", "d.png"]);
    assert_eq!(selected(&panel, cx).as_deref(), Some("d.png"));
    assert!(cx.debug_bounds("choice-bar").is_some());
    let c = at("c.png", cx);
    ctrl_click(c, cx);
    assert_eq!(chosen(&panel, cx), ["b.png", "d.png"]);
    clicks(b, 1, cx);
    assert!(chosen(&panel, cx).is_empty(), "a click is one again");

    // Two by Ctrl+click are compared, as ever; the third makes it a choice.
    ctrl_click(c, cx);
    panel.read_with(cx, |p, _| assert_eq!((p.mode, p.b.is_some()), (ViewMode::Wipe, true)));
    ctrl_click(d, cx);
    panel.read_with(cx, |p, _| assert_eq!((p.mode, p.b), (ViewMode::Single, None)));
    assert_eq!(chosen(&panel, cx), ["b.png", "c.png", "d.png"]);

    cx.simulate_keystrokes("x");
    settle(cx);
    assert_eq!(all.map(|n| mark_of(&panel, n, cx).is_some()), [false, true, true, true, false]);
    cx.simulate_keystrokes("ctrl-z escape");
    settle(cx);
    assert_eq!(all.map(|n| mark_of(&panel, n, cx).is_some()), [false; 5], "one step for all of them");
    assert!(chosen(&panel, cx).is_empty());

    cx.simulate_keystrokes("home shift-right shift-right");
    settle(cx);
    assert_eq!(chosen(&panel, cx), ["a.png", "b.png", "c.png"]);
    cx.simulate_keystrokes("shift-left");
    settle(cx);
    assert_eq!(chosen(&panel, cx), ["a.png", "b.png"]);
    cx.simulate_keystrokes("ctrl-a");
    settle(cx);
    assert_eq!(chosen(&panel, cx), all);
    cx.simulate_keystrokes("ctrl-shift-c");
    let copied = cx.update(|_, cx| cx.read_from_clipboard()).unwrap().text().unwrap();
    assert_eq!(copied.lines().count(), 5);

    // The menu of one of them is about all.
    let at = at("c.png", cx);
    cx.simulate_mouse_down(at, MouseButton::Right, Modifiers::default());
    cx.simulate_mouse_up(at, MouseButton::Right, Modifiers::default());
    assert!(cx.update(|window, cx| popup::press("Delete 5…", window, cx)));
    settle(cx);
    let (title, text) = asked(cx).expect("a question");
    assert_eq!(title, "Delete 5 outputs?");
    assert!(text[0].starts_with("They go to the trash"), "{text:?}");
    answer("escape", cx);
    assert_eq!((names(&panel, cx).len(), chosen(&panel, cx).len()), (5, 5), "no is no");
}

/// A pair is compared: the question names A, and both can go.
#[gpui_kit::test]
fn of_two_compared_the_question_says_which(cx: &mut TestAppContext) {
    let dir = Dir::new("pair").pictures(&["a.png", "b.png", "c.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let b = tile(&panel, "b.png", cx);
    ctrl_click(b, cx);
    cx.simulate_keystrokes("delete");
    settle(cx);
    let (title, text) = asked(cx).expect("a question");
    assert_eq!((title.as_str(), text[1].as_str()), ("Delete a.png?", "You compare it with b.png."));
    let both = place("ask-both".into(), cx).center();
    clicks(both, 1, cx);
    assert_eq!(names(&panel, cx), ["c.png"]);
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(names(&panel, cx), ["a.png", "b.png", "c.png"]);
}

#[gpui_kit::test]
fn outputs_lie_under_their_days(cx: &mut TestAppContext) {
    use crate::viewer::arrange::{Grouping, Row};
    let dir = Dir::new("days").pictures(&["a.png", "b.png"]);
    dir.picture("old1.png", 64, 48, 60 * 24 * 40);
    dir.picture("old2.png", 64, 48, 60 * 24 * 40 + 1);
    let (panel, _feed, cx) = open(&dir.0, cx);
    panel.update(cx, |p, cx| p.set_grouping(Grouping::Day, cx));
    settle(cx);
    let heads = panel.update(cx, |p, _| p.shelf().rows.iter().filter(|r| matches!(r, Row::Head { .. })).count());
    // Just after midnight the two new ones may be of two days.
    assert!((2..=4).contains(&heads), "{heads}");
    let old = id_of(&panel, "old1.png", cx);
    let heading = place(format!("outputs-group-{old}"), cx).center();
    clicks(heading, 1, cx);
    assert_eq!(chosen(&panel, cx), ["old1.png", "old2.png"]);
    cx.simulate_keystrokes("escape home down down down down");
    settle(cx);
    assert_eq!(selected(&panel, cx).as_deref(), Some("old1.png"), "down goes over the headings");
}

#[gpui_kit::test]
fn outputs_move_to_a_folder_and_back(cx: &mut TestAppContext) {
    let dir = Dir::new("move").pictures(&["a.png", "b.png", "c.png"]);
    let there = Dir::new("move-to");
    let (panel, _feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("k home shift-right");
    settle(cx);
    let ids = panel.update(cx, |p, _| p.targets());
    panel.update(cx, |p, cx| p.send(ids.clone(), there.0.clone(), false, cx));
    settle(cx);
    assert_eq!(names(&panel, cx).len(), 3, "a copy leaves them here");
    assert!(there.0.join("a.png").exists() && there.0.join("b.png").exists());
    panel.update(cx, |p, cx| p.send(ids, there.0.clone(), true, cx));
    settle(cx);
    assert_eq!((names(&panel, cx), selected(&panel, cx).as_deref()), (vec!["c.png".to_owned()], Some("c.png")));
    assert!(there.0.join("a-2.png").exists() && !dir.0.join("a.png").exists());
    panel.read_with(cx, |p, _| assert_eq!(p.marks.given(&there.0.join("a-2.png")), Some(OutputMark::Keep), "the mark goes along"));
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(names(&panel, cx), ["a.png", "b.png", "c.png"]);
    assert_eq!(mark_of(&panel, "a.png", cx), Some(OutputMark::Keep));
    assert!(!there.0.join("a-2.png").exists());
}

/// The picture is copied without the workflow its file carries.
#[gpui_kit::test]
fn the_picture_goes_to_the_clipboard(cx: &mut TestAppContext) {
    let dir = Dir::new("copy").pictures(&["a.png", "b.png"]);
    let (_panel, _feed, cx) = open(&dir.0, cx);
    cx.simulate_keystrokes("ctrl-c");
    settle(cx);
    let item = cx.update(|_, cx| cx.read_from_clipboard()).unwrap();
    let Some(gpui_kit::ClipboardEntry::Image(copied)) = item.entries().first() else { panic!("no picture") };
    let picture = image::load_from_memory(&copied.bytes).unwrap();
    assert_eq!((picture.width(), picture.height()), (64, 48));
}

/// What an agent marks shows at once.
#[gpui_kit::test]
fn marks_from_elsewhere_show(cx: &mut TestAppContext) {
    let dir = Dir::new("agent").pictures(&["a.png", "b.png"]);
    let (panel, feed, cx) = open(&dir.0, cx);
    let (paths, mark) = (vec![dir.0.join("b.png")], Some(OutputMark::Reject));
    panel.read_with(cx, |p, _| p.marks.set(&paths, mark));
    feed.send_blocking(EngineEvent::OutputsMarked { paths, mark }).unwrap();
    settle(cx);
    assert_eq!((mark_of(&panel, "a.png", cx), mark_of(&panel, "b.png", cx)), (None, mark));
}

/// A large picture is read at the size it is shown; its whole size only when the person zooms in, and the next one while
/// they go through the list. Its thumbnail stands in until then.
#[gpui_kit::test]
fn a_large_picture_is_read_as_fine_as_it_is_shown(cx: &mut TestAppContext) {
    let _alone = crate::viewer::overlay::ONE_TEST.lock().unwrap_or_else(|e| e.into_inner());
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
    let mut names: Vec<_> = item::scan_dirs(None, &folders(Some(outputs), Some(&ui)))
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
    let mut found = item::scan_dirs(None, &folders(Some(outputs.clone()), Some(&ui)));
    found.sort();
    assert_eq!(found, [outputs.join("a.png"), saved]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a run of this version leaves: the files, and Graft's own record of them.
fn saved_run(engine: &graft_core::LocalEngine, job: &str, files: &[&PathBuf]) {
    let hashes: Vec<String> = files.iter().map(|f| graft_types::fs_util::sha256_file(f, None).unwrap()).collect();
    let text = serde_json::json!({
        "format": "graft.manifest", "version": 1, "job": job, "created": "", "app": {"version": "", "os": ""},
        "graph": {"format": "graft.graph", "version": 1, "id": "g", "nodes": {"n_1": {"type": "graft.core@1.0/EncodePrompt", "inputs": {"text": {"value": format!("the prompt of {job}")}}}}},
        "seeds": {"n_1": 7}, "models": [], "plugins": [], "workers": [], "outputs": [], "timings": {"total_ms": 1, "nodes": {}}, "cache": {"hits": 0, "misses": 0}
    });
    let kept: Vec<_> = files.iter().zip(&hashes).map(|(path, sha256)| graft_engine::records::Kept { path, sha256 }).collect();
    engine.records().keep(job, &text.to_string(), &kept).unwrap();
}

fn engine_in(dir: &Path) -> std::sync::Arc<graft_core::LocalEngine> {
    let config = graft_core::Config { data_dir: dir.join("data"), outputs_dir: dir.join("out"), ..graft_core::Config::defaults() };
    graft_core::LocalEngine::start(config, true).unwrap()
}

fn job_of(panel: &Entity<OutputsPanel>, name: &str, cx: &mut VisualTestContext) -> Option<String> {
    let id = id_of(panel, name, cx);
    panel.update(cx, |p, cx| p.select_a(id, cx));
    settle(cx);
    panel.read_with(cx, |p, _| {
        let item = p.item(id).unwrap();
        assert!(item.is_read());
        item.manifest().map(|m| m.job.clone())
    })
}

/// The details of an output without a file beside it: shown, and taken along when it is moved, brought back, thrown away and
/// brought back again.
#[gpui_kit::test]
fn an_output_keeps_its_details_without_a_file_beside_it(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    let (dir, there) = (Dir::new("records"), Dir::new("records-to"));
    let engine = engine_in(&dir.0);
    let out = Dir(dir.0.join("out"));
    let (film, text) = (out.0.join("film.mp4"), out.0.join("words.txt"));
    std::fs::write(&film, "film").unwrap();
    std::fs::write(&text, "words").unwrap();
    std::fs::write(out.0.join("mine.wav"), "mine").unwrap();
    saved_run(&engine, "j1", &[&film, &text]);
    let (panel, _feed, cx) = open_with(Some(engine), &out.0, cx);
    let mut listed = names(&panel, cx);
    listed.sort();
    assert_eq!(listed, ["film.mp4", "mine.wav", "words.txt"], "a text is listed because Graft saved it");
    assert_eq!(job_of(&panel, "film.mp4", cx).as_deref(), Some("j1"));
    assert_eq!(job_of(&panel, "words.txt", cx).as_deref(), Some("j1"));
    assert_eq!(job_of(&panel, "mine.wav", cx), None);
    let graph = panel.read_with(cx, |p, _| p.items.iter().find(|i| i.name == "film.mp4").unwrap().graph.clone());
    assert!(graft_graph::GraphDoc::load(&graph.expect("Open Workflow needs it")).is_ok());
    // The question does not speak of files that are not there.
    panel.read_with(cx, |p, _| assert!(p.items.iter().all(|i| !i.company)));

    let id = id_of(&panel, "film.mp4", cx);
    panel.update(cx, |p, cx| p.send(vec![id], there.0.clone(), true, cx));
    settle(cx);
    assert!(there.0.join("film.mp4").is_file() && !film.exists());
    let moved = item::read_details(panel.read_with(cx, |p, cx| p.records(cx)).as_deref(), &there.0.join("film.mp4"), "video/mp4");
    assert!(matches!(moved.manifest, item::ManifestState::Loaded(_)));
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(job_of(&panel, "film.mp4", cx).as_deref(), Some("j1"));
    let id = id_of(&panel, "film.mp4", cx);
    panel.update(cx, |p, cx| p.delete(vec![id], cx));
    settle(cx);
    assert!(!film.exists());
    cx.simulate_keystrokes("ctrl-z");
    settle(cx);
    assert_eq!(job_of(&panel, "film.mp4", cx).as_deref(), Some("j1"));
}

/// The list hears of a clip while its run goes on, and the run's record is written at its end.
#[gpui_kit::test]
fn a_clip_has_its_details_once_its_run_is_done(cx: &mut TestAppContext) {
    cx.executor().allow_parking();
    let dir = Dir::new("records-run");
    let engine = engine_in(&dir.0);
    let out = Dir(dir.0.join("out"));
    let (panel, feed, cx) = open_with(Some(engine.clone()), &out.0, cx);
    let film = out.0.join("film.mp4");
    std::fs::write(&film, "film").unwrap();
    let record: OutputRecord = serde_json::from_value(serde_json::json!({
        "job": "j1", "node": "n_1", "port": "video", "index": 0, "kind": "saved", "path": film, "mime": "video/mp4",
        "bytes": 4, "width": null, "height": null, "duration_ms": null, "manifest": ""
    }))
    .unwrap();
    let run = RunEvent::NodeOutputs { job: JobId("j1".into()), node: "n_1".into(), outputs: vec![record.clone()] };
    feed.send_blocking(EngineEvent::Run { run }).unwrap();
    settle(cx);
    saved_run(&engine, "j1", &[&film]);
    let run = RunEvent::JobFinished { job: JobId("j1".into()), status: JobStatus::Succeeded, outputs: vec![record], error: None };
    feed.send_blocking(EngineEvent::Run { run }).unwrap();
    settle(cx);
    assert_eq!(job_of(&panel, "film.mp4", cx).as_deref(), Some("j1"));
}

/// The panel above a place that takes dropped files, as the canvas does.
struct Dropper {
    panel: Entity<OutputsPanel>,
    dropped: std::rc::Rc<std::cell::RefCell<Vec<PathBuf>>>,
}

impl Render for Dropper {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        use gpui_kit::{ExternalPaths, InteractiveElement as _};
        let dropped = self.dropped.clone();
        let zone = div()
            .debug_selector(|| "drop-zone".into())
            .h(px(60.0))
            .w_full()
            .flex_none()
            .on_drop(move |paths: &ExternalPaths, _, _| dropped.borrow_mut().extend_from_slice(paths.paths()));
        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .child(div().h(px(840.0)).flex_none().child(self.panel.clone()))
            .child(zone)
            .children(dialog::layer(window, cx))
    }
}

/// With thousands chosen no list of files is made while the panel is drawn: one is made for a drag that begins. A drag,
/// Keep and Delete are about the same files, and no output is looked for one by one.
#[gpui_kit::test]
fn thousands_chosen_cost_no_list_in_a_draw(cx: &mut TestAppContext) {
    const MANY: usize = 5000;
    let dir = Dir::new("many");
    let first = dir.picture("0000.png", 8, 8, 0);
    for n in 1..MANY {
        std::fs::copy(&first, dir.0.join(format!("{n:04}.png"))).unwrap();
    }
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::viewer::install_keys(cx);
    });
    opener::launched();
    let (_feed, events) = async_channel::unbounded::<EngineEvent>();
    let (outputs, dropped) = (dir.0.clone(), std::rc::Rc::<std::cell::RefCell<Vec<PathBuf>>>::default());
    let into = dropped.clone();
    let (window, cx) = cx.add_window_view(|_, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
        let panel = cx.new(|cx| OutputsPanel::with(ViewerOptions { outputs_dir: Some(outputs), ..Default::default() }, bridge, cx));
        Dropper { panel, dropped: into }
    });
    let panel = window.read_with(cx, |w, _| w.panel.clone());
    let cx: &mut VisualTestContext = cx;
    cx.simulate_resize(size(px(420.0), px(900.0)));
    settle(cx);
    cx.update(|window, cx| {
        let focus = panel.focus_handle(cx);
        window.focus(&focus, cx);
    });
    cx.simulate_keystrokes("ctrl-a");
    settle(cx);
    let all = panel.update(cx, |p, _| {
        assert_eq!(p.chosen.len(), MANY);
        let targets = p.targets();
        targets.iter().map(|id| p.items.iter().find(|i| i.id == *id).unwrap().path.clone()).collect::<Vec<_>>()
    });
    let counts = |cx: &mut VisualTestContext| panel.read_with(cx, |p, _| (p.counts.lists.get(), p.counts.lookups.get()));
    let zero = |cx: &mut VisualTestContext| panel.read_with(cx, |p, _| (p.counts.lists.set(0), p.counts.lookups.set(0)));

    zero(cx);
    panel.update(cx, |_, cx| cx.notify());
    settle(cx);
    assert_eq!(counts(cx).0, 0, "lists of files made in a draw");

    // A drag of one of them takes them all.
    let name = panel.read_with(cx, |p, _| p.items[1].name.clone());
    let from = tile(&panel, &name, cx);
    let to = place("drop-zone".into(), cx).center();
    cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    cx.simulate_mouse_move(point(from.x + px(20.0), from.y), Some(MouseButton::Left), Modifiers::default());
    cx.run_until_parked();
    cx.simulate_mouse_move(to, Some(MouseButton::Left), Modifiers::default());
    cx.run_until_parked();
    cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    assert!(*dropped.borrow() == all, "{} files dropped, {MANY} chosen", dropped.borrow().len());
    assert!(counts(cx).0 <= 1, "{} lists for one drag", counts(cx).0);
    panel.read_with(cx, |p, _| assert_eq!(p.chosen.len(), MANY, "the drag changes no choice"));

    // Keep is of the same files.
    zero(cx);
    panel.update(cx, |p, cx| p.mark(Some(OutputMark::Keep), cx));
    settle(cx);
    panel.read_with(cx, |p, _| assert!(p.items.iter().all(|i| i.mark == Some(OutputMark::Keep))));
    assert!(counts(cx).1 < 100, "{} outputs looked up to mark", counts(cx).1);

    // Delete asks about the same files, and takes their places from a map.
    zero(cx);
    let paths = panel.update(cx, |p, _| {
        let ids = p.targets();
        p.paths_of(&ids)
    });
    assert!(paths == all);
    assert!(counts(cx).1 < 100, "{} outputs looked up for their files", counts(cx).1);
    zero(cx);
    cx.simulate_keystrokes("delete");
    settle(cx);
    assert_eq!(asked(cx).unwrap().0, format!("Delete {MANY} outputs?"));
    assert!(counts(cx).1 < 100, "{} outputs looked up to ask", counts(cx).1);
    answer("escape", cx);
}

/// A mouse move over the picture draws the panel again only when something shown follows the pointer.
#[gpui_kit::test]
fn a_move_of_the_mouse_draws_only_what_follows_it(cx: &mut TestAppContext) {
    use crate::viewer::{overlay, scopes};
    let _alone = overlay::ONE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Dir::new("move").pictures(&["a.png", "b.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let centre = panel.read_with(cx, |p, _| p.bounds.get().center());
    let asked = std::rc::Rc::new(std::cell::Cell::new(0));
    let into = asked.clone();
    let _watch = cx.update(|_, cx| cx.observe(&panel, move |_, _| into.set(into.get() + 1)));
    let drawn = |cx: &mut VisualTestContext| {
        cx.run_until_parked();
        asked.get()
    };
    // Moves over the picture, and how often the panel asked to be drawn for them.
    let moves = |held: Option<MouseButton>, cx: &mut VisualTestContext| {
        cx.simulate_mouse_move(centre, held, Modifiers::default());
        cx.run_until_parked();
        let before = drawn(cx);
        for n in 1..=5 {
            cx.simulate_mouse_move(point(centre.x + px(n as f32 * 3.0), centre.y + px(2.0)), held, Modifiers::default());
            cx.run_until_parked();
        }
        drawn(cx) - before
    };
    assert_eq!(moves(None, cx), 0, "nothing follows the pointer");

    cx.simulate_mouse_down(centre, MouseButton::Left, Modifiers::default());
    cx.run_until_parked();
    assert!(moves(Some(MouseButton::Left), cx) >= 5, "a picture being dragged");
    cx.simulate_mouse_up(centre, MouseButton::Left, Modifiers::default());
    settle(cx);
    assert_eq!(moves(None, cx), 0, "let go");

    panel.update(cx, |p, cx| p.set_mode(ViewMode::Mask, cx));
    settle(cx);
    assert!(moves(None, cx) >= 5, "the ring of the brush");
    panel.update(cx, |p, cx| p.set_mode(ViewMode::Single, cx));
    settle(cx);

    overlay::show(true);
    scopes::set(scopes::Scopes { readout: true, ..Default::default() });
    panel.update(cx, |_, cx| cx.notify());
    settle(cx);
    assert!(moves(None, cx) >= 5, "the readout of the pixel under the pointer");
    // The other scopes are of the whole picture.
    scopes::set(scopes::Scopes { histogram: true, ..Default::default() });
    panel.update(cx, |_, cx| cx.notify());
    settle(cx);
    assert_eq!(moves(None, cx), 0, "a histogram does not follow the pointer");
    scopes::set(scopes::Scopes::default());
    overlay::show(false);
}

/// Undo of a delete or a move of many puts them back in one walk of the list, not one for each.
#[gpui_kit::test]
fn many_outputs_come_back_in_one_pass(cx: &mut TestAppContext) {
    let dir = Dir::new("back").pictures(&["a.png", "z.png"]);
    let (panel, _feed, cx) = open(&dir.0, cx);
    let back: Vec<_> = panel.read_with(cx, |p, _| {
        let pattern = p.items[1].clone();
        (0..600)
            .map(|n| {
                let mut item = pattern.clone();
                item.name = format!("{n:03}.png");
                item.path = dir.0.join(&item.name);
                item.thumb = Thumb::Absent;
                (item.id, item.seq) = (1000 + n, pattern.seq + 1 + n as i64);
                std::fs::write(&item.path, b"x").unwrap();
                item
            })
            .collect()
    });
    let before = panel.read_with(cx, |p, _| p.counts.lookups.get());
    panel.update(cx, |p, cx| p.put_back(back.clone(), cx));
    let after = panel.read_with(cx, |p, _| p.counts.lookups.get());
    assert!(after - before < 20, "{} look-ups for {} outputs", after - before, back.len());
    // A second time they are there already: still one walk, and none twice.
    panel.update(cx, |p, cx| p.put_back(back.clone(), cx));
    let again = panel.read_with(cx, |p, _| p.counts.lookups.get());
    assert!(again - after < 20, "{} look-ups", again - after);
    let listed = names(&panel, cx);
    assert_eq!(listed.len(), 602);
    assert_eq!((listed[0].as_str(), listed[1].as_str(), listed[2].as_str(), listed[601].as_str()), ("a.png", "z.png", "000.png", "599.png"));
    assert_eq!(selected(&panel, cx).as_deref(), Some("000.png"), "the first of them shows");
}
