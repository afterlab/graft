//! Templates of the user's own through the real window and a real engine: saving one changes nothing about the workflow,
//! what opens from one is a new workflow, and the file itself is only written by Edit Template.

use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, Entity, Focusable as _, TestAppContext, VisualTestContext, px, size,
};
use graft_core::templates::own;
use graft_core::{Config, LocalEngine};
use graft_graph::GraphDoc;
use graft_types::docfile;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::Shell;
use super::layout_tests::Dir;
use crate::actions;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView, WorkflowInfo};
use crate::dialog;
use crate::layout_store::LayoutStore;
use crate::start::save_template::SaveTemplate;
use crate::start::yours::{self, Yours};
use crate::{popup, snack};

struct App<'a> {
    shell: Entity<Shell>,
    canvas: Entity<CanvasView>,
    yours: Entity<Yours>,
    /// The folder of the templates.
    own: PathBuf,
    /// The user's folder of workflows.
    work: PathBuf,
    cx: &'a mut VisualTestContext,
}

fn app<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> App<'a> {
    std::fs::write(dir.0.join("network.toml"), "offline = true\n").unwrap();
    let work = docfile::canonical(dir.0.clone()).join("work");
    std::fs::create_dir_all(&work).unwrap();
    let config = Config {
        data_dir: dir.0.clone(),
        network_file: Some(dir.0.join("network.toml")),
        outputs_dir: dir.0.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).expect("an engine");
    cx.executor().allow_parking();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let mut made = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let (_, events) = async_channel::unbounded();
        let bridge = cx.new(|cx| EngineBridge::new(Some(engine), Some(events), cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let options = CanvasOptions::default();
        let view = cx.new(|cx| Shell::new(bridge.clone(), store, options, window, cx));
        made = Some((view.clone(), yours::of(&bridge, cx)));
        Root::new(view, window, cx)
    });
    let (shell, yours) = made.unwrap();
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
    let own = own::folder(&dir.0);
    App {
        shell,
        canvas,
        yours,
        own,
        work,
        cx,
    }
}

fn doc(title: &str, text: &str) -> GraphDoc {
    let node = json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": text}}});
    serde_json::from_value(
        json!({"format": "graft.graph", "version": 1, "id": title, "meta": {"title": title},
        "nodes": {"n_text": node}, "layout": {"root": {"nodes": {"n_text": {"pos": [0, 0]}}}}}),
    )
    .unwrap()
}

impl App<'_> {
    fn draw(&mut self) {
        for _ in 0..4 {
            self.cx.run_until_parked();
            self.cx.update(|window, _| window.refresh());
        }
        self.cx.run_until_parked();
    }

    fn act(
        &mut self,
        f: impl FnOnce(&mut Shell, &mut gpui_kit::Window, &mut gpui_kit::Context<Shell>),
    ) {
        self.shell.update_in(self.cx, f);
        self.draw();
    }

    fn file(&mut self, name: &str, graph: &GraphDoc) -> PathBuf {
        let path = self.work.join(format!("{name}.graft"));
        std::fs::write(&path, graph.to_json_pretty()).unwrap();
        path
    }

    fn open_file(&mut self, path: &Path) {
        let path = path.to_path_buf();
        self.act(move |s, w, cx| s.open_file(path, w, cx));
    }

    fn tab(&mut self) -> WorkflowInfo {
        let all = self.canvas.read_with(self.cx, |c, _| c.workflows());
        all.into_iter().find(|t| t.active).expect("a tab")
    }

    fn graph(&mut self) -> GraphDoc {
        let uid = self.tab().uid;
        self.canvas
            .read_with(self.cx, |c, _| (*c.doc_of(uid).unwrap()).clone())
    }

    fn edit(&mut self) {
        let there = self
            .canvas
            .update_in(self.cx, |v, window, cx| v.focus_a_field(window, cx));
        assert!(there, "a card with a field is on screen");
        self.cx.run_until_parked();
        self.cx.simulate_input("b");
        self.draw();
    }

    fn action(&mut self, action: impl gpui_kit::Action) {
        self.cx.dispatch_action(action);
        self.draw();
    }

    fn modal(&mut self) -> Option<Entity<SaveTemplate>> {
        self.cx.update(|window, cx| dialog::top_view(window, cx))
    }

    /// The dialog's name, picture, problem, and the template it would replace.
    fn says(&mut self) -> (String, Option<PathBuf>, Option<String>, Option<String>) {
        let modal = self.modal().expect("the dialog");
        modal.read_with(self.cx, |m, cx| m.state(cx))
    }

    fn fill(&mut self, name: &str, about: &str) {
        let modal = self.modal().expect("the dialog");
        modal.update_in(self.cx, |m, window, cx| m.fill(name, about, window, cx));
        self.draw();
    }

    fn save(&mut self, replace: bool) {
        let modal = self.modal().expect("the dialog");
        modal.update_in(self.cx, |m, window, cx| m.save(replace, window, cx));
        self.draw();
    }

    /// Save as Template… of the workflow on screen, under this name.
    fn template(&mut self, name: &str) {
        self.action(actions::SaveAsTemplate);
        self.fill(name, "");
        self.save(false);
        assert!(self.modal().is_none(), "{:?}", self.says());
    }

    fn titles(&mut self) -> Vec<String> {
        let list = self.yours.read_with(self.cx, |y, _| y.list().clone());
        list.templates.iter().map(|t| t.title.clone()).collect()
    }

    fn own_named(&mut self, title: &str) -> own::Own {
        let list = self.yours.read_with(self.cx, |y, _| y.list().clone());
        list.templates
            .iter()
            .find(|t| t.title == title)
            .unwrap()
            .clone()
    }

    /// Chooses from the right-click menu of a template.
    fn choose(&mut self, title: &str, item: &str) {
        let (yours, own) = (self.yours.clone(), self.own_named(title));
        let down = self.cx.update(|window, cx| {
            let (again, it) = (yours.clone(), own.clone());
            let open = move |w: &mut gpui_kit::Window, cx: &mut gpui_kit::App| {
                yours::open(&again, &it, false, w, cx)
            };
            let items = yours::menu(&yours, &own, open);
            let rows = items.iter().filter(|i| !i.label().is_empty());
            let at = rows.take_while(|i| i.label() != item).count();
            popup::open(items, Default::default(), window, cx);
            at + 1
        });
        self.draw();
        for _ in 0..down {
            self.cx.simulate_keystrokes("down");
        }
        self.cx.simulate_keystrokes("enter");
        self.draw();
    }

    fn snack(&mut self) -> Option<(String, Vec<String>)> {
        self.cx.update(|_, cx| snack::shown(cx))
    }
}

#[gpui_kit::test]
fn saving_one_takes_the_canvas_and_leaves_the_workflow_alone(cx: &mut TestAppContext) {
    let dir = Dir::new("own-save");
    let mut a = app(&dir, cx);
    let path = a.file("poster", &doc("poster", "a"));
    a.open_file(&path);
    a.edit();
    let (before, graph) = (a.tab(), a.graph());
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(before.dirty && !before.template);
    a.action(actions::SaveAsTemplate);
    assert_eq!(a.says().0, "poster", "the name is filled in");
    a.fill("House poster", "for the winter fair");
    a.save(false);
    assert!(a.modal().is_none());
    let after = a.tab();
    assert_eq!(
        (
            after.uid,
            after.title,
            after.path,
            after.dirty,
            after.template
        ),
        (before.uid, before.title, before.path, true, false)
    );
    assert_eq!(a.graph(), graph);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        text,
        "its file too"
    );
    let only: Vec<_> = std::fs::read_dir(&a.work).unwrap().collect();
    assert_eq!(only.len(), 1, "nothing new among the user's workflows");
    // What is on the canvas is in it, the unsaved change too.
    let t = a.own_named("House poster");
    assert_eq!(t.description, "for the winter fair");
    assert_eq!(t.new_document().unwrap().nodes, graph.nodes);
    let (said, acts) = a.snack().unwrap();
    assert!(said.contains("House poster") && acts == ["Open"], "{said}");
    let pressed = a.cx.update(|window, cx| snack::press("Open", window, cx));
    assert!(pressed);
    a.draw();
    let new = a.tab();
    assert_eq!((new.title.as_str(), new.path), ("House poster", None));
}

#[gpui_kit::test]
fn what_opens_from_one_is_a_new_workflow_and_save_asks_for_a_place(cx: &mut TestAppContext) {
    let dir = Dir::new("own-open");
    let mut a = app(&dir, cx);
    let path = a.file("poster", &doc("poster", "a"));
    a.open_file(&path);
    a.template("Poster");
    let file = a.own.join("Poster.graft");
    let text = std::fs::read_to_string(&file).unwrap();
    a.choose("Poster", "Open");
    let new = a.tab();
    assert_eq!(
        (new.title.as_str(), new.path, new.template),
        ("Poster", None, false)
    );
    a.edit();
    a.action(actions::SaveDocument);
    assert!(a.cx.did_prompt_for_new_path(), "Save asks for a place");
    let (to, asked) = (
        a.work.join("mine.graft"),
        std::rc::Rc::new(std::cell::RefCell::new(PathBuf::new())),
    );
    let (put, seen) = (to.clone(), asked.clone());
    a.cx.simulate_new_path_selection(move |dir| {
        *seen.borrow_mut() = dir.to_path_buf();
        Some(put)
    });
    a.draw();
    assert!(
        !asked.borrow().starts_with(&a.own),
        "not among the templates"
    );
    assert_eq!(a.tab().path, Some(to));
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        text,
        "the template is as it was"
    );
}

#[gpui_kit::test]
fn edit_template_opens_the_file_and_the_tab_says_so(cx: &mut TestAppContext) {
    let dir = Dir::new("own-edit");
    let mut a = app(&dir, cx);
    let path = a.file("poster", &doc("poster", "a"));
    a.open_file(&path);
    a.template("Poster");
    a.choose("Poster", "Edit Template");
    let tab = a.tab();
    assert_eq!(tab.path, Some(a.own.join("Poster.graft")));
    assert!(tab.template && tab.folder.as_deref() == Some("template"));
    let start = a.shell.read_with(a.cx, |s, _| s.start.clone());
    let recent = start.read_with(a.cx, |s, _| {
        s.recent()
            .iter()
            .map(|r| r.path.clone())
            .collect::<Vec<_>>()
    });
    assert!(recent.iter().all(|p| !p.starts_with(&a.own)), "{recent:?}");
    // Save As of anything does not begin among the templates.
    let dirs = a
        .canvas
        .read_with(a.cx, |c, _| (c.workflow_dir(), c.save_dir(tab.uid)));
    assert!(
        !dirs.0.starts_with(&a.own) && !dirs.1.starts_with(&a.own),
        "{dirs:?}"
    );
    a.edit();
    a.action(actions::SaveDocument);
    assert!(!a.cx.did_prompt_for_new_path());
    let text = a
        .own_named("Poster")
        .new_document()
        .unwrap()
        .to_json_pretty();
    assert!(text.contains("ab") || text.contains("ba"), "{text}");
    // Another description and name: the open tab goes along and stays saved.
    a.choose("Poster", "Rename and Description…");
    let form =
        a.cx.update(|window, cx| dialog::top_form(window, cx))
            .expect("the form");
    form.update_in(a.cx, |f, window, cx| {
        f.type_in("name", "Big poster", window, cx);
        f.type_in("about", "two metres", window, cx);
        f.save(window, cx);
    });
    a.draw();
    let tab = a.tab();
    assert_eq!(
        (tab.title.as_str(), tab.dirty, tab.template),
        ("Big poster", false, true)
    );
    assert_eq!(a.own_named("Big poster").description, "two metres");
    assert_eq!(a.graph().meta.description, "two metres");
    assert_eq!(a.titles(), ["Big poster"]);
}

#[gpui_kit::test]
fn a_taken_name_asks_and_a_bad_one_says_why(cx: &mut TestAppContext) {
    let dir = Dir::new("own-taken");
    let mut a = app(&dir, cx);
    let (one, two) = (doc("one", "first"), doc("two", "second"));
    let (one, two) = (a.file("one", &one), a.file("two", &two));
    a.open_file(&one);
    a.template("Poster");
    a.open_file(&two);
    a.action(actions::SaveAsTemplate);
    for bad in ["", "CON", "a/b", "what?"] {
        a.fill(bad, "");
        a.save(false);
        assert!(a.says().2.is_some(), "{bad:?}");
    }
    a.fill("poster", "");
    a.save(false);
    assert_eq!(a.says().3.as_deref(), Some("Poster"), "it asks");
    let has = |a: &mut App, text: &str| {
        let all = std::fs::read_dir(&a.own).unwrap().flatten();
        all.filter(|e| e.path().extension().is_some_and(|x| x == "graft"))
            .map(|e| std::fs::read_to_string(e.path()).unwrap())
            .all(|t| t.contains(text))
    };
    assert!(has(&mut a, "first"), "nothing was replaced yet");
    a.save(true);
    assert!(a.modal().is_none() && has(&mut a, "second"));
    assert_eq!(a.titles(), ["poster"]);
}

#[gpui_kit::test]
fn the_picture_is_the_newest_result_another_file_or_none(cx: &mut TestAppContext) {
    let dir = Dir::new("own-picture");
    let mut a = app(&dir, cx);
    let path = a.file("poster", &doc("poster", "a"));
    a.open_file(&path);
    let newest = a.work.join("made.png");
    image::RgbImage::new(2000, 1000).save(&newest).unwrap();
    let other = a.work.join("other.jpg");
    image::RgbImage::new(64, 64).save(&other).unwrap();
    let start = a.shell.read_with(a.cx, |s, _| s.start.clone());
    let (of, made) = (docfile::canonical(&path), newest.clone());
    start.update(a.cx, |s, cx| s.made(&of, &made, cx));
    a.draw();
    a.action(actions::SaveAsTemplate);
    assert_eq!(
        a.says().1.as_ref(),
        Some(&newest),
        "the newest picture is filled in"
    );
    a.fill("Wide", "");
    a.save(false);
    let kept = a.own_named("Wide").picture.unwrap();
    assert_eq!(kept, a.own.join("Wide.png"));
    assert_eq!(image::image_dimensions(&kept).unwrap(), (720, 360), "small");
    for (name, picture) in [("Other", Some(other)), ("None", None)] {
        a.action(actions::SaveAsTemplate);
        let modal = a.modal().unwrap();
        let pick = picture.clone();
        modal.update(a.cx, |m, cx| m.pick(pick, cx));
        a.draw();
        a.fill(name, "");
        a.save(false);
        assert_eq!(
            a.own_named(name).picture.is_some(),
            picture.is_some(),
            "{name}"
        );
    }
    // One that is no picture is said, and nothing of it is kept.
    a.action(actions::SaveAsTemplate);
    let modal = a.modal().unwrap();
    modal.update(a.cx, |m, cx| m.pick(Some(path.clone()), cx));
    a.draw();
    let (_, picture, problem, _) = a.says();
    assert!(picture.is_none() && problem.unwrap().contains("poster.graft"));
}

#[gpui_kit::test]
fn files_beside_the_workflow_are_found_from_the_template(cx: &mut TestAppContext) {
    let dir = Dir::new("own-files");
    let mut a = app(&dir, cx);
    image::RgbImage::new(8, 8)
        .save(a.work.join("in.png"))
        .unwrap();
    let load = json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": "in.png"}}}});
    let mut graph = doc("poster", "a");
    graph.nodes.insert(
        graft_types::NodeId::new("n_load"),
        serde_json::from_value(load).unwrap(),
    );
    let path = a.file("poster", &graph);
    // From the Workflows panel, without opening it.
    a.action(actions::SaveFileAsTemplate { path: path.clone() });
    a.save(false);
    let new = a.own_named("poster").new_document().unwrap();
    let full = serde_json::to_string(&a.work.join("in.png").to_string_lossy()).unwrap();
    assert!(
        new.to_json_pretty().contains(&full),
        "{}",
        new.to_json_pretty()
    );
    let kept = std::fs::read_to_string(&path).unwrap();
    assert!(
        kept.contains("\"in.png\""),
        "the workflow names it as before"
    );
}

#[gpui_kit::test]
fn the_trash_asks_and_undo_brings_it_back(cx: &mut TestAppContext) {
    let dir = Dir::new("own-trash");
    let mut a = app(&dir, cx);
    let path = a.file("poster", &doc("poster", "a"));
    a.open_file(&path);
    a.template("Poster");
    let file = a.own.join("Poster.graft");
    a.choose("Poster", "Move to Trash");
    let asked = a.cx.update(|window, cx| dialog::asked(window, cx)).unwrap();
    assert!(asked.0.contains("Poster") && file.exists());
    let at = a.cx.debug_bounds("ask-main").expect("the button").center();
    a.cx.simulate_click(at, Default::default());
    a.draw();
    assert!(!file.exists() && a.titles().is_empty());
    if graft_core::trash_bin::UNDO {
        let pressed = a.cx.update(|window, cx| snack::press("Undo", window, cx));
        assert!(pressed);
        a.draw();
        assert!(file.exists());
        assert_eq!(a.titles(), ["Poster"]);
    }
}

/// The panel's first group: open by itself, with the broken files named; gone with the last one.
#[gpui_kit::test]
fn the_panel_lists_them_first(cx: &mut TestAppContext) {
    let dir = Dir::new("own-panel");
    let mut a = app(&dir, cx);
    let panel = a.shell.read_with(a.cx, |s, _| s.panels.templates().clone());
    a.act(|s, w, cx| s.show_panel(crate::panels::PanelKind::Templates, w, cx));
    assert!(
        a.cx.debug_bounds("templates-how").is_some(),
        "how to make one"
    );
    let groups = |a: &mut App| panel.read_with(a.cx, |p, cx| p.open_groups(cx));
    assert!(!groups(&mut a).contains(&"Yours"));
    std::fs::create_dir_all(&a.own).unwrap();
    std::fs::write(a.own.join("By hand.graft"), doc("x", "a").to_json_pretty()).unwrap();
    std::fs::write(a.own.join("Broken.graft"), "{").unwrap();
    a.yours.update(a.cx, |y, cx| y.reload(cx));
    a.draw();
    assert_eq!(groups(&mut a), ["Yours"]);
    assert!(a.cx.debug_bounds("templates-how").is_none());
    let rows = panel.read_with(a.cx, |p, cx| p.rows(cx));
    assert_eq!(rows[..3], ["Yours (2)", "By hand", "Broken"], "{rows:?}");
    // Looking at one leaves the keyboard in the list: F2 there is the template's.
    let list = panel.read_with(a.cx, |p, cx| p.focus_handle(cx));
    a.cx.update(|window, cx| window.focus(&list, cx));
    let graph = Arc::new(a.own_named("By hand").new_document().unwrap());
    let name = yours::key(&a.own_named("By hand"));
    a.action(actions::OpenTemplate {
        graph,
        name,
        preview: true,
    });
    assert!(a.tab().preview && a.cx.update(|window, _| list.is_focused(window)));
    a.cx.simulate_keystrokes("f2");
    a.draw();
    let form = a.cx.update(|window, cx| dialog::top_form(window, cx));
    assert!(form.is_some(), "Rename and Description");
}

/// The engine's graphs are cloned for it: nothing of the template is shared with the tab it came from.
#[gpui_kit::test]
fn a_workflow_that_was_never_saved_can_be_one(cx: &mut TestAppContext) {
    let dir = Dir::new("own-unsaved");
    let mut a = app(&dir, cx);
    let graph = Arc::new(doc("Kettle: red?", "a"));
    a.act(move |s, _, cx| s.open_graph(graph, None, cx));
    a.action(actions::SaveAsTemplate);
    assert_eq!(a.says().0, "Kettle- red-", "a name every system takes");
    a.save(false);
    assert_eq!(a.titles(), ["Kettle- red-"]);
    assert!(a.tab().path.is_none());
}
