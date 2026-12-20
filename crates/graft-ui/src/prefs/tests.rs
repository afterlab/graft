//! Preferences as a window of its own: one instance that goes with the main window, fields that apply at once,
//! the search, and the rows something else replaces.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::{Config, LocalEngine, config::Layers};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{Field, Open, Page, PrefsWindow};
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;
use crate::shell::Shell;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-prefs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("ui")).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn shell<'a>(dir: &Path, engine: Option<Arc<LocalEngine>>, cx: &'a mut TestAppContext) -> (Entity<Shell>, &'a mut VisualTestContext) {
    // The keychain and the engine answer from threads of their own.
    cx.executor().allow_parking();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let mut shell = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let (_, events) = async_channel::unbounded();
        let bridge = cx.new(|cx| EngineBridge::new(engine, Some(events), cx));
        let view = cx.new(|cx| Shell::new(bridge, LayoutStore::in_data_dir(dir), CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.run_until_parked();
    (shell.unwrap(), cx)
}

/// Only the Preferences view, over the config files of `layers`.
fn prefs<'a>(dir: &Path, engine: Option<Arc<LocalEngine>>, layers: Layers, cx: &'a mut TestAppContext) -> (Entity<PrefsWindow>, &'a mut VisualTestContext) {
    let (shell, cx) = shell(dir, engine, cx);
    let (bridge, canvas) = shell.read_with(cx, |s, _| (s.bridge.clone(), s.panels.graph().clone()));
    let mut prefs = None;
    let (_, cx) = cx.cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| PrefsWindow::new(bridge, canvas, layers, window, cx));
        prefs = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.run_until_parked();
    (prefs.unwrap(), cx)
}

#[gpui_kit::test]
fn one_window_that_goes_with_the_main_one(cx: &mut TestAppContext) {
    let dir = Dir::new("window");
    let (shell, cx) = shell(&dir.0, None, cx);
    let windows = |cx: &mut VisualTestContext| cx.update(|_, cx| cx.windows().len());
    let show = |page, cx: &mut VisualTestContext| {
        shell.update_in(cx, |s, window, cx| s.show_prefs(page, window, cx));
        cx.run_until_parked();
    };
    let page = |cx: &mut VisualTestContext| {
        let view = shell.read_with(cx, |s, _| match &s.prefs {
            Some(Open::Window(_, view)) => view.upgrade(),
            _ => None,
        });
        view.map(|v| v.read_with(cx, |p, cx| p.settings.read(cx).selected_index()))
    };
    show(Page::Models, cx);
    assert_eq!((windows(cx), page(cx)), (2, Some(Page::Models.index())));
    show(Page::Approvals, cx);
    assert_eq!((windows(cx), page(cx)), (2, Some(Page::Approvals.index())), "the same window shows the other page");
    assert_eq!(Page::Approvals.index().page_ix, Page::Agents.index().page_ix);

    cx.update(|window, _| window.remove_window());
    cx.run_until_parked();
    assert_eq!(cx.cx.update(|cx| cx.windows().len()), 0);
}

#[gpui_kit::test]
fn a_folder_typed_in_is_used_and_kept_and_a_refused_one_is_not(cx: &mut TestAppContext) {
    let dir = Dir::new("folder");
    let file = dir.0.join("config.toml");
    let layers = Layers { user_file: Some(file.clone()), ..Default::default() };
    let engine = LocalEngine::start(Config { data_dir: dir.0.join("data"), outputs_dir: dir.0.join("before"), ..Config::defaults() }, true).unwrap();
    let (view, cx) = prefs(&dir.0, Some(engine.clone()), layers, cx);
    let enter_in = |field: Field, row: &str, text: &str, cx: &mut VisualTestContext| {
        view.update_in(cx, |p, window, cx| {
            p.fields[&field].update(cx, |s, cx| s.set_value(text.to_owned(), window, cx));
            p.said.clear();
            p.commit(field, true, cx);
        });
        for _ in 0..500 {
            cx.run_until_parked();
            if let Some((said, _)) = view.read_with(cx, |p, _| p.said.get(row).cloned()) {
                return said;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the row said nothing");
    };
    let enter = |text: &str, cx: &mut VisualTestContext| enter_in(Field::Outputs, "outputs-folder", text, cx);
    let chosen = dir.0.join("My Outputs");
    assert!(enter(&format!("\"{}\"", chosen.display()), cx).starts_with("Saved."));
    assert_eq!(engine.outputs_folder(), chosen);
    assert!(std::fs::read_to_string(&file).unwrap().contains("My Outputs"));
    let field = view.read_with(cx, |p, cx| p.text(Field::Outputs, cx));
    assert_eq!(field, chosen.display().to_string(), "the field shows the folder in use");

    let flows = dir.0.join("My Workflows");
    assert!(enter_in(Field::Workflows, "workflows-folder", &flows.display().to_string(), cx).starts_with("Saved."));
    assert_eq!(engine.workflows_folder(), flows);
    assert!(std::fs::read_to_string(&file).unwrap().contains("My Workflows"));

    assert!(!enter("not/absolute", cx).starts_with("Saved."));
    assert_eq!(engine.outputs_folder(), chosen);
    // Changed somewhere else: the field follows.
    let other = dir.0.join("Other");
    engine.set_outputs_folder(other.clone());
    view.update(cx, |p, cx| p.follow_folders(cx));
    cx.run_until_parked();
    assert_eq!(view.read_with(cx, |p, cx| p.text(Field::Outputs, cx)), other.display().to_string());
}

#[gpui_kit::test]
fn old_environments_are_listed_and_removed_only_after_the_question(cx: &mut TestAppContext) {
    let dir = Dir::new("old-envs");
    let old = dir.0.join("data/e/0000aaaa");
    std::fs::create_dir_all(old.join(".venv")).unwrap();
    std::fs::write(old.join("graft-env.json"), "{}").unwrap();
    std::fs::write(old.join("pyproject.toml"), "[project]\ndescription = \"Graft environment 0000aaaa (group torch): graft.core. Generated; do not edit.\"\n").unwrap();
    let engine = LocalEngine::start(Config { data_dir: dir.0.join("data"), outputs_dir: dir.0.join("out"), ..Config::defaults() }, true).unwrap();
    assert!(!engine.environments().is_empty());
    let (view, cx) = prefs(&dir.0, Some(engine), Layers::default(), cx);
    let wait = |until: fn(&PrefsWindow) -> bool, cx: &mut VisualTestContext| {
        for _ in 0..500 {
            cx.run_until_parked();
            if view.read_with(cx, |p, _| until(p)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the environments did not change");
    };
    wait(|p| p.old_envs.len() == 1, cx);
    view.update(cx, |p, cx| p.confirm_old_envs(true, cx));
    cx.run_until_parked();
    assert!(old.is_dir(), "asked, not removed");
    view.update(cx, |p, cx| p.remove_old_envs(cx));
    wait(|p| p.old_envs.is_empty(), cx);
    assert!(!old.exists());
    let said = view.read_with(cx, |p, _| p.said[super::python::OLD_ENVS].0.clone());
    assert!(said.starts_with("Removed 1 environment,"), "{said}");
}

#[gpui_kit::test]
fn the_search_goes_to_the_page_with_the_setting(cx: &mut TestAppContext) {
    let dir = Dir::new("search");
    let (view, cx) = prefs(&dir.0, None, Layers::default(), cx);
    for (query, page) in [("noodle", Page::Canvas), ("output folder", Page::General), ("COMFYUI", Page::Models), ("telemetry", Page::Network), ("zoom", Page::Appearance)] {
        view.update_in(cx, |p, window, cx| p.settings.update(cx, |s, cx| s.set_query(query, window, cx)));
        cx.run_until_parked();
        let shown = view.read_with(cx, |p, cx| p.settings.read(cx).selected_index().page_ix);
        assert_eq!(Page::LIST[shown], page, "{query}");
    }
}

#[test]
fn a_row_says_what_replaces_its_setting() {
    let dir = Dir::new("replaced");
    let dev = dir.0.join("dev.toml");
    std::fs::write(&dev, "[workers]\nattention = \"sdpa\"\n").unwrap();
    let why = super::store::overrides(&Layers { dev_file: Some(dev), ..Default::default() });
    assert!(why["attention"].contains("dev.toml"));
    assert!(!why.contains_key("compile") && !why.contains_key("download-folder"));
}
