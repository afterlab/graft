//! The window's regions, driven through the real shell: the toggles and panel buttons, a region missing
//! from a saved layout, a layout of an earlier version, and Outputs opening by itself once.

use std::path::{Path, PathBuf};

use gpui_kit::component::Root;
use gpui_kit::component::dock::DockPlacement::{self, Bottom, Left, Right};
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::EngineEvent;
use graft_engine::{JobId, JobStatus, OutputKind, OutputRecord, RunEvent};

use super::Shell;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::{LAYOUT_VERSION, LayoutStore};
use crate::panels::PanelKind;

/// A layout as 0.1.0-alpha.2 and alpha.3 wrote it: both sidebars open, Outputs at the bottom.
const ALPHA_2: &str = include_str!("layout_alpha2.json");

/// A layout as 0.1.0-alpha.4 writes it, every region open at a size the user gave it.
const ALPHA_4: &str = include_str!("layout_alpha4.json");

/// A data folder of its own for one test, removed at the end.
pub(super) struct Dir(pub(super) PathBuf);

impl Dir {
    pub(super) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-shell-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("ui")).expect("a temporary folder");
        Dir(dir)
    }

    fn layout(&self) -> PathBuf {
        LayoutStore::in_data_dir(&self.0).path().to_path_buf()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) type Events = async_channel::Sender<EngineEvent>;

/// The shell in a test window, without an engine: its events are the test's.
pub(super) fn open<'a>(
    data: &Path,
    cx: &'a mut TestAppContext,
) -> (Entity<Shell>, Events, &'a mut VisualTestContext) {
    let (send, events) = async_channel::unbounded();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let mut shell = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
        let store = LayoutStore::in_data_dir(data);
        let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.run_until_parked();
    (shell.expect("the window made its shell"), send, cx)
}

/// Which regions are open: left, right, bottom.
pub(super) fn regions(shell: &Entity<Shell>, cx: &mut VisualTestContext) -> [bool; 3] {
    shell.read_with(cx, |s, cx| {
        [Left, Right, Bottom].map(|r| s.region_open(r, cx))
    })
}

/// The full view of an output fills the window from the menu, closed panel or not, and makes way for a panel asked for.
#[gpui_kit::test]
fn the_full_view_covers_the_panels_and_makes_way(cx: &mut TestAppContext) {
    let dir = Dir::new("full-view");
    let picture = dir.0.join("a.png");
    image::RgbImage::new(32, 32).save(&picture).unwrap();
    let (shell, _events, cx) = open(&dir.0, cx);
    let draw = |cx: &mut VisualTestContext| {
        for _ in 0..3 {
            cx.run_until_parked();
            cx.update(|window, cx| window.draw(cx).clear(cx));
        }
    };
    let outputs = shell.read_with(cx, |s, _| s.panels.outputs().clone());
    outputs.update(cx, |o, cx| o.show_file(picture, cx));
    draw(cx);
    let is_full = |cx: &mut VisualTestContext| outputs.read_with(cx, |o, _| o.full().is_some());
    let toggle = |cx: &mut VisualTestContext| {
        cx.dispatch_action(crate::actions::ToggleFullView);
        draw(cx);
    };
    cx.update(|window, cx| shell.update(cx, |s, cx| s.focus_canvas(window, cx)));
    draw(cx);
    toggle(cx);
    let covers = cx.debug_bounds("outputs-full").expect("the full view");
    let window = cx.update(|window, _| window.viewport_size());
    assert_eq!(covers.size.width, window.width);
    toggle(cx);
    assert!(!is_full(cx) && cx.debug_bounds("outputs-full").is_none());
    let keyboard = cx.update(|window, cx| window.focused(cx).is_some());
    assert!(keyboard, "the keyboard is somewhere on screen");
    toggle(cx);
    cx.update(|window, cx| shell.update(cx, |s, cx| s.show_panel(PanelKind::Queue, window, cx)));
    draw(cx);
    assert!(!is_full(cx), "another panel was asked for");
}

fn shown(
    shell: &Entity<Shell>,
    at: DockPlacement,
    cx: &mut VisualTestContext,
) -> Option<PanelKind> {
    shell.read_with(cx, |s, cx| s.shown_panel(at, cx))
}

fn press(shell: &Entity<Shell>, kind: PanelKind, cx: &mut VisualTestContext) {
    shell.update_in(cx, |s, window, cx| s.press_panel(kind, window, cx));
    cx.run_until_parked();
}

fn toggle(shell: &Entity<Shell>, region: DockPlacement, cx: &mut VisualTestContext) {
    shell.update_in(cx, |s, window, cx| s.toggle(region, window, cx));
    cx.run_until_parked();
}

/// A job that saved one file (of a kind no viewer thread decodes).
pub(super) fn output() -> EngineEvent {
    let job = JobId("job".into());
    let file = OutputRecord {
        job: job.clone(),
        node: "save".into(),
        port: "files".into(),
        index: 0,
        path: "result.bin".into(),
        mime: "application/octet-stream".into(),
        bytes: 1,
        width: None,
        height: None,
        duration_ms: None,
        kind: OutputKind::Saved,
        manifest: "result.bin.graft-manifest.json".into(),
        meta: Default::default(),
        text: None,
        removed: false,
    };
    EngineEvent::Run {
        run: RunEvent::JobFinished {
            job,
            status: JobStatus::Succeeded,
            outputs: vec![file],
            error: None,
        },
    }
}

#[gpui_kit::test]
fn the_toggles_and_the_panel_buttons(cx: &mut TestAppContext) {
    let dir = Dir::new("toggles");
    let (shell, _events, cx) = open(&dir.0, cx);
    assert_eq!(
        regions(&shell, cx),
        [false; 3],
        "a fresh start is the canvas alone"
    );
    for (i, region) in [Left, Right, Bottom].into_iter().enumerate() {
        let mut only = [false; 3];
        only[i] = true;
        toggle(&shell, region, cx);
        assert_eq!(regions(&shell, cx), only);
        toggle(&shell, region, cx);
        assert_eq!(regions(&shell, cx), [false; 3]);
    }

    press(&shell, PanelKind::Templates, cx);
    assert_eq!(shown(&shell, Left, cx), Some(PanelKind::Templates));
    press(&shell, PanelKind::Workflows, cx);
    assert_eq!(
        shown(&shell, Left, cx),
        Some(PanelKind::Workflows),
        "the region switches"
    );
    press(&shell, PanelKind::Workflows, cx);
    assert_eq!(
        regions(&shell, cx),
        [false; 3],
        "the panel it shows closes it"
    );
    press(&shell, PanelKind::Log, cx);
    press(&shell, PanelKind::Outputs, cx);
    assert_eq!(shown(&shell, Bottom, cx), Some(PanelKind::Log));
    assert_eq!(regions(&shell, cx), [false, true, true]);
}

#[gpui_kit::test]
fn the_regions_come_back(cx: &mut TestAppContext) {
    let dir = Dir::new("restore");
    let (shell, _events, cx) = open(&dir.0, cx);
    press(&shell, PanelKind::Templates, cx);
    press(&shell, PanelKind::Log, cx);
    shell.update(cx, |s, cx| s.write_layout(cx));

    let mut next = cx.cx.clone();
    let (shell, _events, cx) = open(&dir.0, &mut next);
    assert_eq!(regions(&shell, cx), [true, false, true]);
    assert_eq!(shown(&shell, Left, cx), Some(PanelKind::Templates));
    assert_eq!(shown(&shell, Bottom, cx), Some(PanelKind::Log));
}

#[gpui_kit::test]
fn a_region_missing_from_a_saved_layout_still_opens(cx: &mut TestAppContext) {
    let dir = Dir::new("missing");
    let (shell, _events, cx) = open(&dir.0, cx);
    shell.update(cx, |s, cx| s.write_layout(cx));
    let text = std::fs::read_to_string(dir.layout()).expect("the saved layout");
    let mut saved: serde_json::Value = serde_json::from_str(&text).expect("json");
    for class in ["wide", "medium", "narrow"] {
        if let Some(layout) = saved[class].as_object_mut() {
            for region in ["left_dock", "right_dock", "bottom_dock"] {
                layout.remove(region);
            }
        }
    }
    std::fs::write(dir.layout(), saved.to_string()).expect("written");

    let mut next = cx.cx.clone();
    let (shell, _events, cx) = open(&dir.0, &mut next);
    assert_eq!(regions(&shell, cx), [false; 3]);
    for region in [Left, Right, Bottom] {
        toggle(&shell, region, cx);
    }
    assert_eq!(regions(&shell, cx), [true; 3]);
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Outputs));
}

#[gpui_kit::test]
fn a_layout_of_an_earlier_version_gets_the_new_default(cx: &mut TestAppContext) {
    let dir = Dir::new("upgrade");
    std::fs::write(dir.layout(), ALPHA_2).expect("written");
    let (shell, _events, cx) = open(&dir.0, cx);
    assert_eq!(regions(&shell, cx), [false; 3]);
    press(&shell, PanelKind::Workflows, cx);
    assert_eq!(shown(&shell, Left, cx), Some(PanelKind::Workflows));
    shell.update(cx, |s, cx| s.write_layout(cx));
    let saved = LayoutStore::in_data_dir(&dir.0).load();
    assert_eq!(saved.version, LAYOUT_VERSION);
}

#[gpui_kit::test]
fn a_layout_of_alpha_4_opens_without_loss(cx: &mut TestAppContext) {
    let dir = Dir::new("alpha4");
    std::fs::write(dir.layout(), ALPHA_4).expect("written");
    let (shell, _events, cx) = open(&dir.0, cx);
    assert_eq!(regions(&shell, cx), [true; 3]);
    assert_eq!(
        shown(&shell, Left, cx),
        Some(PanelKind::Workflows),
        "Frames, which it showed, is gone"
    );
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Outputs));
    assert_eq!(shown(&shell, Bottom, cx), Some(PanelKind::Log));
    press(&shell, PanelKind::Models, cx);
    assert_eq!(
        shown(&shell, Right, cx),
        Some(PanelKind::Models),
        "the new tab"
    );
    let restored = shell.update(cx, |s, cx| s.restore_tabs(cx));
    assert_eq!(restored, 0, "it knows no open workflows yet");
    cx.run_until_parked();
    shell.update(cx, |s, cx| s.write_layout(cx));
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.layout()).expect("the saved layout"))
            .expect("json");
    let sizes =
        ["left_dock", "right_dock", "bottom_dock"].map(|d| saved["wide"][d]["size"].clone());
    assert_eq!(sizes, [342.0, 411.0, 233.0].map(serde_json::Value::from));
}

/// A layout as 0.1.0 wrote it: sizes, what is open and the shown panels stay, and the Assistant is a tab more.
#[gpui_kit::test]
fn a_layout_of_0_1_0_only_gains_the_assistant(cx: &mut TestAppContext) {
    let dir = Dir::new("v010");
    let (shell, _events, cx) = open(&dir.0, cx);
    press(&shell, PanelKind::Templates, cx);
    press(&shell, PanelKind::Models, cx);
    shell.update(cx, |s, cx| s.write_layout(cx));
    let text = std::fs::read_to_string(dir.layout()).expect("the saved layout");
    let mut old: serde_json::Value = serde_json::from_str(&text).expect("json");
    old["version"] = 5.into();
    old["wide"]["version"] = 5.into();
    old["wide"]["right_dock"]["size"] = 377.0.into();
    let tabs = &mut old["wide"]["right_dock"]["panel"]["children"];
    let tabs = tabs.as_array_mut().expect("the tabs");
    tabs.retain(|t| t["panel_name"] != "graft.assistant");
    assert_eq!(tabs.len(), 2, "Outputs and Models");
    std::fs::write(dir.layout(), old.to_string()).expect("written");

    let mut next = cx.cx.clone();
    let (shell, _events, cx) = open(&dir.0, &mut next);
    assert_eq!(regions(&shell, cx), [true, true, false]);
    assert_eq!(shown(&shell, Left, cx), Some(PanelKind::Templates));
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Models));
    shell.update(cx, |s, cx| s.write_layout(cx));
    let text = std::fs::read_to_string(dir.layout()).expect("the saved layout");
    let new: serde_json::Value = serde_json::from_str(&text).expect("json");
    assert_eq!(new["wide"]["right_dock"]["size"], 377.0);
    press(&shell, PanelKind::Assistant, cx);
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Assistant));
}

#[gpui_kit::test]
fn outputs_opens_by_itself_once(cx: &mut TestAppContext) {
    let dir = Dir::new("outputs");
    let (shell, events, cx) = open(&dir.0, cx);
    events.try_send(output()).expect("sent");
    cx.run_until_parked();
    assert_eq!(
        shown(&shell, Right, cx),
        Some(PanelKind::Outputs),
        "the first output opens it"
    );

    toggle(&shell, Right, cx);
    events.try_send(output()).expect("sent");
    cx.run_until_parked();
    assert!(!regions(&shell, cx)[1], "closed by hand, it stays closed");
    shell.update(cx, |s, cx| s.write_layout(cx));

    let mut next = cx.cx.clone();
    let (shell, events, cx) = open(&dir.0, &mut next);
    events.try_send(output()).expect("sent");
    cx.run_until_parked();
    assert!(!regions(&shell, cx)[1], "nor in the next session");
}

/// Models is a tab beside Outputs: nothing opens it by itself, and an output does not take its place.
#[gpui_kit::test]
fn models_is_a_tab_of_the_right_sidebar(cx: &mut TestAppContext) {
    let dir = Dir::new("models");
    let (shell, events, cx) = open(&dir.0, cx);
    cx.dispatch_action(crate::actions::ShowModels);
    cx.run_until_parked();
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Models));
    events.try_send(output()).expect("sent");
    cx.run_until_parked();
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Models));
    press(&shell, PanelKind::Models, cx);
    assert!(!regions(&shell, cx)[1], "its button closes the sidebar");
    events.try_send(output()).expect("sent");
    cx.run_until_parked();
    assert_eq!(shown(&shell, Right, cx), Some(PanelKind::Outputs));
}

/// The Templates panel starts with every model group folded; the group of the workflow on screen is open, and folds
/// again when a workflow of another group comes on screen.
#[gpui_kit::test]
fn the_templates_panel_opens_the_group_of_the_open_workflow(cx: &mut TestAppContext) {
    let dir = Dir::new("templates");
    let (shell, _events, cx) = open(&dir.0, cx);
    let groups = |cx: &mut VisualTestContext| {
        shell.read_with(cx, |s, cx| s.panels.templates().read(cx).open_groups(cx))
    };
    let show = |title: &str, cx: &mut VisualTestContext| {
        let doc = serde_json::json!({"format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d78",
            "meta": {"title": title}, "nodes": {}});
        let doc = serde_json::from_value(doc).expect("a graph");
        shell.update(cx, |s, cx| {
            s.panels
                .graph()
                .update(cx, |g, cx| g.open_workflow(doc, None, cx))
        });
        cx.run_until_parked();
    };
    assert!(groups(cx).is_empty(), "{:?}", groups(cx));
    show("FLUX.1 dev text to image", cx);
    assert_eq!(groups(cx), ["FLUX.1"]);
    show("Wan 2.1 text to video", cx);
    assert_eq!(groups(cx), ["Wan"]);
    show("Something of my own", cx);
    assert!(groups(cx).is_empty(), "{:?}", groups(cx));
}

#[gpui_kit::test]
fn the_models_button_counts_what_the_workflow_misses(cx: &mut TestAppContext) {
    let dir = Dir::new("models-count");
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.update(|_, cx| crate::models::need(&["base.safetensors", "vae.safetensors"], cx));
    shell.update(cx, |_, cx| cx.notify());
    cx.run_until_parked();
    let missing = shell.read_with(cx, |s, cx| {
        crate::models::status(s.bridge.read(cx), cx).missing
    });
    assert_eq!(missing, 2, "and the status bar drew it");
    assert!(
        !regions(&shell, cx)[1],
        "the right sidebar does not open by itself"
    );
}

#[gpui_kit::test]
fn the_status_bar_says_that_the_queue_waits_for_disk_space(cx: &mut TestAppContext) {
    let data = Dir::new("paused");
    let (shell, events, cx) = open(&data.0, cx);
    let storage = |paused: bool| EngineEvent::Storage {
        state: graft_engine::StorageState {
            paused: paused.then(|| graft_engine::QueuePause {
                reason: graft_engine::PauseReason::DiskSpace,
                message: "Paused: disk space.".into(),
                folder: "/data".into(),
                free: 1,
                needed: 2,
                fault: None,
            }),
            ..Default::default()
        },
        removed: Vec::new(),
    };
    let mut send = |event| {
        events.try_send(event).expect("the bridge listens");
        cx.run_until_parked();
        cx.debug_bounds("status-paused")
    };
    // Nothing waits: nothing to say.
    assert!(send(storage(true)).is_none());
    let queued = RunEvent::JobQueued {
        job: JobId("a".into()),
        batch: None,
    };
    let item = send(EngineEvent::Run { run: queued }).expect("a job waits");
    let tab = |cx: &gpui_kit::VisualTestContext| {
        shell.read_with(cx, |s, cx| {
            s.panels.graph().read(cx).workflows()[0].activity
        })
    };
    assert_eq!(tab(cx), crate::canvas::TabActivity::Paused);
    cx.simulate_click(item.center(), gpui_kit::Modifiers::none());
    cx.run_until_parked();
    assert_eq!(shown(&shell, Bottom, cx), Some(PanelKind::Queue));
    events.try_send(storage(false)).expect("the bridge listens");
    cx.run_until_parked();
    assert!(cx.debug_bounds("status-paused").is_none());
    assert_eq!(tab(cx), crate::canvas::TabActivity::Queued);
}

/// The status bar and the title bar are drawn again when they say something else, not for every event.
#[gpui_kit::test]
fn the_shell_draws_again_only_for_what_it_shows(cx: &mut TestAppContext) {
    let dir = Dir::new("redraw");
    let (shell, events, cx) = open(&dir.0, cx);
    let job = JobId("job".into());
    let drawn = std::rc::Rc::new(std::cell::Cell::new(0));
    let (count, watched) = (drawn.clone(), shell.clone());
    let _watch = cx.update(|_, cx| cx.observe(&watched, move |_, _| count.set(count.get() + 1)));
    let say = |cx: &mut VisualTestContext, run: RunEvent| {
        events
            .try_send(EngineEvent::Run { run })
            .expect("the bridge listens");
        cx.run_until_parked();
        drawn.replace(0)
    };
    let step = |step: u32| RunEvent::NodeProgress {
        job: job.clone(),
        node: "n".into(),
        step,
        total: 8,
        activity: String::new(),
        message: None,
    };
    let log = |message: &str| RunEvent::Log {
        level: "info".into(),
        source: "worker".into(),
        message: message.into(),
    };
    say(cx, log("the first event"));
    say(cx, RunEvent::JobStarted { job: job.clone() });
    assert!(say(cx, step(1)) > 0, "the bar says the step");
    assert_eq!(say(cx, log("hello")), 0);
    let preview = RunEvent::NodePreview {
        job: job.clone(),
        node: "n".into(),
        step: 1,
        width: 1,
        height: 1,
        rgb: vec![9; 3],
    };
    assert_eq!(say(cx, preview), 0);
    assert!(say(cx, step(2)) > 0, "the bar says the next step");
}
