//! Preferences as a window of its own: one instance that goes with the main window; a choice is saved at once and says so;
//! what is typed is saved only by the dialog's Save; questions before anything is lost; the search over every page.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, KeyUpEvent, Keystroke, Modifiers, TestAppContext, VisualTestContext, px, size};
use graft_core::{Config, LocalEngine, config::Layers};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::general::Folder;
use super::memory::Memory;
use super::storage::Limit;
use super::{Open, Page, PrefsWindow, details};
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::dialog;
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

/// A PC without a keychain: the rows say it, and the Log does not open for it, for nothing was asked that failed.
#[gpui_kit::test]
fn a_look_at_the_keychain_is_no_error_in_the_log(cx: &mut TestAppContext) {
    let dir = Dir::new("keychain");
    let (view, cx) = prefs(&dir.0, None, Layers::default(), cx);
    view.update(cx, |p, cx| p.keychain_is_silent(cx));
    let errors = view.read_with(cx, |p, cx| {
        let b = p.bridge.read(cx);
        (0..b.log_len()).filter_map(|i| b.log_line(i)).filter(|l| l.source == "models").map(|l| l.severity).collect::<Vec<_>>()
    });
    assert!(!errors.is_empty() && !errors.contains(&crate::bridge::Severity::Error), "{errors:?}");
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
        view.map(|v| v.read_with(cx, |p, _| p.page))
    };
    show(Page::Models, cx);
    assert_eq!((windows(cx), page(cx)), (2, Some(Page::Models)));
    show(Page::Approvals, cx);
    assert_eq!((windows(cx), page(cx)), (2, Some(Page::Agents)), "the same window shows the other page");

    cx.update(|window, _| window.remove_window());
    cx.run_until_parked();
    assert_eq!(cx.cx.update(|cx| cx.windows().len()), 0);
}

struct Test<'a> {
    view: Entity<PrefsWindow>,
    engine: Option<Arc<LocalEngine>>,
    file: PathBuf,
    cx: &'a mut VisualTestContext,
}

/// The window with an engine and a config file of its own.
fn whole<'a>(dir: &Path, cx: &'a mut TestAppContext) -> Test<'a> {
    let file = dir.join("config.toml");
    let layers = Layers { user_file: Some(file.clone()), ..Default::default() };
    let engine = LocalEngine::start(Config { data_dir: dir.join("data"), outputs_dir: dir.join("before"), ..Config::defaults() }, true).unwrap();
    let (view, cx) = prefs(dir, Some(engine.clone()), layers, cx);
    cx.simulate_resize(size(px(1000.0), px(4000.0)));
    let mut t = Test { view, engine: Some(engine), file, cx };
    t.draw();
    t
}

impl Test<'_> {
    fn draw(&mut self) {
        self.cx.run_until_parked();
        self.cx.update(|window, cx| window.draw(cx).clear(cx));
        self.cx.run_until_parked();
    }

    /// Engine and keychain answer from their own threads: waits until it is so.
    fn until(&mut self, what: &str, is: impl Fn(&PrefsWindow) -> bool) {
        for _ in 0..500 {
            self.draw();
            if self.view.read_with(self.cx, |p, _| is(p)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("never came: {what}");
    }

    fn until_closed(&mut self) {
        for _ in 0..500 {
            self.draw();
            if !self.asks() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the dialog stayed open: {:?}", self.problem());
    }

    fn click(&mut self, selector: &'static str) {
        let at = self.cx.debug_bounds(selector).unwrap_or_else(|| panic!("{selector} is not on screen")).center();
        self.cx.simulate_click(at, Modifiers::default());
        self.draw();
    }

    fn key(&mut self, key: &'static str) {
        self.cx.simulate_keystrokes(key);
        self.cx.simulate_event(KeyUpEvent { keystroke: Keystroke::parse(key).unwrap() });
        self.draw();
    }

    fn show(&mut self, page: Page) {
        self.view.update_in(self.cx, |p, window, cx| p.show_page(page, window, cx));
        self.draw();
    }

    fn search(&mut self, words: &str) {
        self.view.update_in(self.cx, |p, window, cx| p.search.update(cx, |s, cx| s.set_value(words.to_owned(), window, cx)));
        self.draw();
    }

    fn asks(&mut self) -> bool {
        self.cx.update(|window, cx| dialog::is_open(window, cx))
    }

    fn type_in(&mut self, field: &'static str, text: &str) {
        let form = self.cx.update(|window, cx| dialog::top_form(window, cx)).expect("an open form");
        form.update_in(self.cx, |f, window, cx| f.type_in(field, text, window, cx));
        self.draw();
    }

    fn turn(&mut self, field: &'static str) {
        let form = self.cx.update(|window, cx| dialog::top_form(window, cx)).expect("an open form");
        form.update_in(self.cx, |f, _, cx| f.turn(field, cx));
        self.draw();
    }

    fn problem(&mut self) -> Option<String> {
        let form = self.cx.update(|window, cx| dialog::top_form(window, cx))?;
        form.read_with(self.cx, |f, _| f.problem().map(|p| p.text.to_string()))
    }

    fn until_refused(&mut self) -> String {
        for _ in 0..500 {
            self.draw();
            if let Some(why) = self.problem() {
                return why;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the dialog refused nothing");
    }

    fn says_saved(&mut self, row: &str) -> bool {
        self.view.read_with(self.cx, |p, _| p.fresh.contains_key(row))
    }

    fn config(&self) -> String {
        std::fs::read_to_string(&self.file).unwrap_or_default()
    }
}

#[gpui_kit::test]
fn a_folder_is_saved_by_the_dialog_and_by_nothing_else(cx: &mut TestAppContext) {
    let dir = Dir::new("folder");
    let mut t = whole(&dir.0, cx);
    let engine = t.engine.clone().unwrap();
    let change = |t: &mut Test, folder: Folder| {
        t.view.update_in(t.cx, |p, window, cx| p.change_folder(folder, window, cx));
        t.draw();
    };
    // Typed and left with Cancel: asked, discarded, and no folder is made.
    change(&mut t, Folder::Outputs);
    let half = dir.0.join("Half typ");
    t.type_in("folder", &half.display().to_string());
    t.key("escape");
    assert!(t.asks(), "what was typed is not lost without a question");
    t.click("form-discard-typed");
    assert!(!t.asks());
    assert_eq!(engine.outputs_folder(), dir.0.join("before"));
    assert!(!half.exists() && t.config().is_empty());

    // Quotes around a pasted path are fine.
    let chosen = dir.0.join("My Outputs");
    change(&mut t, Folder::Outputs);
    t.type_in("folder", &format!("\"{}\"", chosen.display()));
    t.click("form-main");
    t.until_closed();
    assert_eq!(engine.outputs_folder(), chosen);
    assert!(t.config().contains("My Outputs"));
    assert!(t.says_saved("outputs-folder"));

    let flows = dir.0.join("My Workflows");
    change(&mut t, Folder::Workflows);
    t.type_in("folder", &flows.display().to_string());
    t.click("form-main");
    t.until_closed();
    assert_eq!(engine.workflows_folder(), flows);
    assert!(t.config().contains("My Workflows"));

    // Refused: the dialog stays and says why.
    change(&mut t, Folder::Outputs);
    t.type_in("folder", "not/absolute");
    t.click("form-main");
    assert!(!t.until_refused().is_empty());
    assert!(t.asks());
    assert_eq!(engine.outputs_folder(), chosen);
}

#[gpui_kit::test]
fn a_choice_is_saved_at_once_says_so_and_goes_back(cx: &mut TestAppContext) {
    let dir = Dir::new("limits");
    let mut t = whole(&dir.0, cx);
    let engine = t.engine.clone().unwrap();
    t.show(Page::Storage);
    t.view.update(t.cx, |p, cx| p.set_limit(Limit::KeepFree, 50_000_000_000, cx));
    t.until("the engine's answer", |p| p.storage.as_ref().is_some_and(|s| s.keep_free == 50_000_000_000));
    assert_eq!(engine.storage_limits().keep_free, 50_000_000_000);
    assert!(t.config().contains("keep_free_gb = 50"), "{}", t.config());
    assert!(t.says_saved("storage-free"));
    // "Saved" goes by itself.
    t.cx.executor().advance_clock(graft_tokens::timing::SAVED_NOTE * 2);
    t.draw();
    assert!(!t.says_saved("storage-free"));
    // Reset Page… names the setting and asks.
    t.click("prefs-reset-page");
    assert!(t.asks());
    assert_eq!(engine.storage_limits().keep_free, 50_000_000_000, "asked, not reset");
    t.click("ask-main");
    t.until("the default", |p| p.limits.keep_free == graft_core::StorageLimits::default().keep_free);
}

/// Two questions about the storage: the answer to the first comes last and is old by then. What the bridge had before
/// is no news either.
#[gpui_kit::test]
fn an_older_answer_does_not_replace_a_newer_one(cx: &mut TestAppContext) {
    let dir = Dir::new("answers");
    let mut t = whole(&dir.0, cx);
    t.until("the first answer", |p| p.storage.is_some() && p.storage_heard == p.storage_asked);
    let state = |keep_free| graft_core::StorageState { keep_free, ..Default::default() };
    let (late, answer) = async_channel::bounded::<()>(1);
    t.view.update(t.cx, |p, cx| {
        let slow = async move {
            answer.recv().await.ok();
            state(1)
        };
        p.ask_storage(slow, |_, state, _| state, cx);
        p.ask_storage(async move { state(2) }, |_, state, _| state, cx);
    });
    t.until("the newer answer", |p| p.storage.as_ref().is_some_and(|s| s.keep_free == 2));
    let (told, heard) = async_channel::bounded(1);
    t.view.update(t.cx, |p, cx| {
        late.try_send(()).unwrap();
        p.ask_storage(async move { state(2) }, |_, state, _| state, cx);
        // The older answer is on its way before this one.
        crate::rt::call(cx, async { std::thread::sleep(std::time::Duration::from_millis(100)) }, move |_, (), _| assert!(told.try_send(()).is_ok()));
    });
    while heard.try_recv().is_err() {
        t.draw();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    t.view.update(t.cx, |p, cx| p.bridge.update(cx, |_, cx| cx.notify()));
    t.draw();
    assert_eq!(t.view.read_with(t.cx, |p, _| p.storage.as_ref().unwrap().keep_free), 2);
}

/// The memory limits needed the settings file before.
#[gpui_kit::test]
fn the_memory_limits_are_settings(cx: &mut TestAppContext) {
    let dir = Dir::new("memory");
    let mut t = whole(&dir.0, cx);
    let engine = t.engine.clone().unwrap();
    t.show(Page::Performance);
    t.view.update(t.cx, |p, cx| p.set_memory(Memory::Results, Some(3000), cx));
    assert!(t.says_saved("memory-results"));
    let state = crate::rt::spawn(async move { engine.model_state().await }).recv_blocking().unwrap().unwrap();
    assert_eq!(state.results.ram_limit, 3000 << 20, "it holds at once");
    t.view.update(t.cx, |p, cx| {
        p.set_memory(Memory::Models, Some(0), cx);
        p.set_worker("memory_mode", "sequential_offload", cx);
    });
    let text = t.config();
    assert!(text.contains("memory_mb = 3000") && text.contains("ram_budget_mb = 0") && text.contains("memory_mode = \"sequential_offload\""), "{text}");
    // Back to Automatic: the key goes, so a later default is followed.
    t.view.update(t.cx, |p, cx| p.set_memory(Memory::Results, None, cx));
    assert!(!t.config().contains("memory_mb"), "{}", t.config());
}

#[gpui_kit::test]
fn a_change_that_cannot_be_written_does_not_say_saved(cx: &mut TestAppContext) {
    let dir = Dir::new("unwritable");
    let mut t = whole(&dir.0, cx);
    // A folder stands where the file should be.
    std::fs::create_dir_all(t.file.join("in the way")).unwrap();
    t.view.update(t.cx, |p, cx| p.set_worker("attention", "sdpa", cx));
    t.draw();
    assert!(!t.says_saved("attention"));
    let said = t.view.read_with(t.cx, |p, _| p.said["attention"].0.clone());
    assert_eq!(said, super::NOT_SAVED);
}

#[gpui_kit::test]
fn a_variable_is_added_renamed_and_refused_in_the_dialog(cx: &mut TestAppContext) {
    let dir = Dir::new("variables");
    let mut t = whole(&dir.0, cx);
    let vars = t.engine.clone().unwrap().variables();
    t.show(Page::Variables);
    t.click("Add Variable…");
    t.type_in("name", "1BAD");
    t.click("form-main");
    assert!(t.until_refused().contains("no digit first"));
    t.type_in("name", "BASE_URL");
    t.type_in("value", "http://localhost:1234");
    t.click("form-main");
    t.until_closed();
    assert_eq!(vars.list().unwrap()[0].value.as_deref(), Some("http://localhost:1234"));
    assert!(t.says_saved("var-BASE_URL"));
    t.until("the list", |p| matches!(&p.vars, Some(Ok(v)) if v.len() == 1));

    // A new name moves the variable; the old one does not stay behind.
    let old = vars.list().unwrap().remove(0);
    t.view.update_in(t.cx, |p, window, cx| p.ask_variable(Some(old), String::new(), window, cx));
    t.type_in("name", "SERVER");
    t.click("form-main");
    t.until_closed();
    let names: Vec<String> = vars.list().unwrap().into_iter().map(|v| v.name).collect();
    assert_eq!(names, ["SERVER"]);

    // A secret needs a site before anything is stored.
    t.view.update_in(t.cx, |p, window, cx| p.ask_variable(None, "API_KEY".into(), window, cx));
    t.draw();
    t.turn("secret");
    t.type_in("value", "x");
    t.click("form-main");
    assert!(t.until_refused().contains("at least one site"));
    assert_eq!(vars.list().unwrap().len(), 1);
}

#[gpui_kit::test]
fn a_page_works_by_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("keyboard");
    let mut t = whole(&dir.0, cx);
    let list = t.view.read_with(t.cx, |p, _| p.list.clone());
    t.cx.update(|window, cx| window.focus(&list, cx));
    t.draw();
    t.key("down");
    t.key("down");
    assert_eq!(t.view.read_with(t.cx, |p, _| p.page), Page::Canvas);
    t.key("end");
    assert_eq!(t.view.read_with(t.cx, |p, _| p.page), Page::Keys);
    t.key("home");
    assert_eq!(t.view.read_with(t.cx, |p, _| p.page), Page::General);
    // Escape clears the search before it closes the window.
    t.search("folder");
    t.key("escape");
    assert_eq!(t.view.read_with(t.cx, |p, cx| p.query(cx)), "");
    assert_eq!(t.cx.update(|_, cx| cx.windows().len()), 2);
}

#[gpui_kit::test]
fn tab_brings_the_setting_it_reaches_into_view(cx: &mut TestAppContext) {
    let dir = Dir::new("follow");
    let mut t = whole(&dir.0, cx);
    t.cx.simulate_resize(size(px(900.0), px(420.0)));
    t.draw();
    let scroll = t.view.read_with(t.cx, |p, _| p.follow.scroll.clone());
    assert_eq!(scroll.offset().y, px(0.0));
    let last = t.view.update(t.cx, |p, cx| p.follow.part("updates", cx));
    for _ in 0..40 {
        t.key("tab");
        if t.cx.update(|window, cx| last.contains_focused(window, cx)) {
            break;
        }
    }
    assert!(t.cx.update(|window, cx| last.contains_focused(window, cx)), "Tab reaches the last row");
    t.draw();
    assert!(scroll.offset().y < px(0.0), "and the page follows");
}

#[gpui_kit::test]
fn the_window_does_not_close_over_something_typed(cx: &mut TestAppContext) {
    let dir = Dir::new("close");
    let mut t = whole(&dir.0, cx);
    t.view.update_in(t.cx, |p, window, cx| p.change_folder(Folder::Outputs, window, cx));
    t.draw();
    assert!(!t.cx.update(|window, cx| dialog::holds_window(window, cx)), "nothing typed yet");
    t.type_in("folder", "/somewhere/else");
    assert!(t.cx.update(|window, cx| dialog::holds_window(window, cx)));
    t.draw();
    t.click("form-keep");
    assert!(t.asks());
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
    view.update_in(cx, |p, window, cx| p.ask_remove_old_envs(window, cx));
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
    let mut t = whole(&dir.0, cx);
    let queries = [
        ("noodle", Page::Canvas),
        ("output folder", Page::General),
        ("COMFYUI", Page::Models),
        ("telemetry", Page::Network),
        ("text size", Page::Appearance),
        ("disk space", Page::Storage),
        ("add variable", Page::Variables),
        ("xformers", Page::Performance),
        ("ffprobe", Page::Python),
        ("civitai key", Page::Models),
    ];
    for (query, page) in queries {
        t.search(query);
        let found = t.view.update(t.cx, |p, cx| p.found(cx).into_iter().map(|(p, _)| p).collect::<Vec<_>>());
        assert!(found.contains(&page), "{query}: {found:?}");
    }
    t.search("no setting is called this");
    assert!(t.view.update(t.cx, |p, cx| p.found(cx).is_empty()));
    // A click on a page leaves the search.
    t.click("prefs-Canvas");
    assert_eq!(t.view.read_with(t.cx, |p, cx| (p.page, p.query(cx))), (Page::Canvas, String::new()));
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

/// Every setting that waits for a restart is named, not only the one changed last.
#[gpui_kit::test]
fn the_bar_names_all_that_waits_for_a_restart(cx: &mut TestAppContext) {
    let dir = Dir::new("restart");
    let mut t = whole(&dir.0, cx);
    t.show(Page::Performance);
    let bar = |t: &mut Test| t.view.read_with(t.cx, |p, cx| p.waits_for_restart(cx));
    t.view.update(t.cx, |p, cx| p.set_worker("attention", "sdpa", cx));
    t.draw();
    assert_eq!(bar(&mut t), None, "no Python runs: the next one reads it");
    t.view.update(t.cx, |p, cx| {
        p.python_on = true;
        p.set_worker("compile", "full", cx);
    });
    t.draw();
    assert_eq!(bar(&mut t).as_deref(), Some("Attention and Compile models"));
    t.view.update(t.cx, |p, cx| p.set_memory(Memory::Models, Some(8000), cx));
    assert_eq!(bar(&mut t).as_deref(), Some("Attention, Compile models and Models kept in RAM"));
    assert!(t.cx.debug_bounds("prefs-restart").is_some());
    // The bar stays on the other pages.
    t.show(Page::General);
    assert!(t.cx.debug_bounds("prefs-restart").is_some());
}

/// Find an Action offers every setting that is always there, and none that is not.
#[gpui_kit::test]
fn every_setting_is_in_the_index(cx: &mut TestAppContext) {
    let dir = Dir::new("index");
    let (view, cx) = prefs(&dir.0, None, Layers::default(), cx);
    // Rows for what the user has, and the page of the shortcuts: found through their page.
    let own = |page: Page, id: &str| page == Page::Keys || ["variables", "var-", "folder-", "env-", "remembered", "old-env"].iter().any(|p| id.starts_with(p));
    let rows: Vec<(Page, String)> = view.update(cx, |p, cx| {
        let on = |page: Page| p.sections(page, cx).into_iter().filter(|s| s.title != super::network::HOSTS_TITLE).flat_map(|s| s.rows).filter(move |r| !own(page, &r.id)).map(move |r| (page, r.title.to_string()));
        Page::LIST.into_iter().flat_map(on).collect()
    });
    let listed = |page: Page, title: &str| super::SETTINGS.iter().any(|(p, t, _)| (*p, *t) == (page, title));
    let missing: Vec<_> = rows.iter().filter(|(p, t)| !listed(*p, t)).collect();
    let gone: Vec<_> = super::SETTINGS.iter().filter(|(p, t, _)| !rows.iter().any(|(page, title)| (page, title.as_str()) == (p, *t))).collect();
    assert!(missing.is_empty() && gone.is_empty(), "not listed: {missing:#?}\nlisted but not there: {gone:#?}");
}

/// Off until it is asked for; on at once for the next run, kept in the config file, and back with Reset.
#[gpui_kit::test]
fn a_details_file_beside_each_output_is_a_switch(cx: &mut TestAppContext) {
    let dir = Dir::new("details");
    let mut t = whole(&dir.0, cx);
    let engine = t.engine.clone().unwrap();
    t.show(Page::General);
    assert!(!engine.details_file());
    let press = |t: &mut Test, control: &str| {
        let row = t.view.update(t.cx, |p, cx| p.general_page(cx).into_iter().flat_map(|s| s.rows).find(|r| r.id == details::SWITCH).unwrap());
        assert_eq!(row.resets().is_some(), control == "reset");
        match control {
            "reset" => t.view.update_in(t.cx, |p, window, cx| row.resets().unwrap()(p, window, cx)),
            _ => t.view.update(t.cx, |p, cx| p.set_details_file(true, cx)),
        }
        t.draw();
    };
    press(&mut t, "switch");
    assert!(engine.details_file() && t.says_saved(details::SWITCH));
    assert!(t.config().contains("[outputs]") && t.config().contains("details_file = true"), "{}", t.config());
    press(&mut t, "reset");
    assert!(!engine.details_file() && t.config().contains("details_file = false"));
}

/// Nothing goes without a yes; then the files go, the outputs stay, and the row says what was done.
#[gpui_kit::test]
fn old_details_files_are_tidied_up_after_a_question(cx: &mut TestAppContext) {
    let dir = Dir::new("tidy");
    let mut t = whole(&dir.0, cx);
    let engine = t.engine.clone().unwrap();
    t.show(Page::General);
    let look = |t: &mut Test| {
        t.view.update_in(t.cx, |p, window, cx| p.look_for_details(window, cx));
        t.draw();
    };
    let said = |t: &mut Test| t.view.read_with(t.cx, |p, _| p.said.get(details::TIDY).map(|(text, _)| text.clone()).unwrap_or_default());
    look(&mut t);
    t.until("an answer", |p| p.tidying.is_none());
    assert!(!t.asks() && said(&mut t).contains("none"), "{}", said(&mut t));

    let film = engine.outputs_folder().join("film.mp4");
    std::fs::create_dir_all(engine.outputs_folder()).unwrap();
    std::fs::write(&film, "film").unwrap();
    let sha = graft_types::fs_util::sha256_file(&film, None).unwrap();
    let text = format!(
        r#"{{"format": "graft.manifest", "version": 1, "job": "j1", "created": "", "app": {{"version": "", "os": ""}}, "graph": {{}}, "seeds": {{}},
        "models": [], "plugins": [], "workers": [], "outputs": [{{"node": "n", "port": "p", "index": 0, "file": "film.mp4", "sha256": "{sha}"}}],
        "timings": {{"total_ms": 1, "nodes": {{}}}}, "cache": {{"hits": 0, "misses": 0}}}}"#
    );
    let beside = graft_engine::manifest::sidecar_path(&film);
    std::fs::write(&beside, &text).unwrap();
    look(&mut t);
    t.until("the question", |p| p.tidying.is_none());
    assert!(t.asks());
    t.key("escape");
    assert!(!t.asks() && beside.exists(), "no is no");
    look(&mut t);
    t.until("the question", |p| p.tidying.is_none());
    t.click("ask-main");
    t.until("the end", |p| p.tidying.is_none() && p.said.contains_key(details::TIDY));
    assert!(said(&mut t).starts_with("Moved 1 details file"), "{}", said(&mut t));
    assert!(film.is_file() && !beside.exists());
    let kept = graft_engine::records::details(Some(engine.records()), &film).unwrap().unwrap();
    assert_eq!(kept.text, text);
}
