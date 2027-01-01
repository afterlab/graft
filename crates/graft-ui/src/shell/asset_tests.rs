//! The Assets tab through the real window with an engine: every action by keyboard, what a screen reader is told, saving,
//! deleting and taking back, thousands of assets.

use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, Entity, KeyUpEvent, Keystroke, TestAppContext, VisualTestContext, px, size,
};
use graft_core::{AssetsExt as _, Config, EngineApi as _, LocalEngine};
use graft_types::{
    Asset, AssetCounts, AssetEdit, AssetId, AssetKind, AssetList, AssetSummary, FileInput, NewAsset,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod results;

use super::Shell;
use super::layout_tests::Dir;
use crate::actions;
use crate::assets_tab::{AssetsView, Place, dialog, import, picker};
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;
use crate::{popup, snack};

pub(super) struct Lib<'a> {
    pub engine: Arc<LocalEngine>,
    pub shell: Entity<Shell>,
    view: Entity<AssetsView>,
    pub dir: PathBuf,
    pub cx: &'a mut VisualTestContext,
}

/// The nodes of the accessibility tree as "Role name" with what else a reader says.
pub(super) fn spoken(cx: &mut VisualTestContext) -> Vec<String> {
    let tree = cx.update(|window, _| window.debug_a11y_tree_json());
    let tree: serde_json::Value = serde_json::from_str(&tree.expect("a tree")).expect("JSON");
    let nodes = tree["nodes"].as_object().expect("nodes").values();
    let line = |n: &serde_json::Value| {
        let a = &n["aria"];
        let role = a["role"].as_str().unwrap_or_default();
        let of = |key: &str| a[key].as_str().unwrap_or_default().to_owned();
        format!("{role} {}{}", of("label"), of("value"))
    };
    nodes.map(line).collect()
}

/// Nothing of the window keeps the engine once the app is gone: neither a page, nor a chat, nor a task.
#[test]
fn the_engine_goes_with_the_app() {
    let dir = Dir::new("engine-goes");
    let mut cx = TestAppContext::single();
    let engine = {
        let lib = Lib::start(&dir, &["tom"], &mut cx);
        lib.cx.dispatch_action(actions::ShowAssistant);
        lib.cx.run_until_parked();
        Arc::downgrade(&lib.engine)
    };
    // What was asked of the engine meanwhile is answered: an answer nobody takes any more stays with its task.
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(50));
        cx.run_until_parked();
    }
    cx.quit();
    drop(cx);
    let began = Instant::now();
    while engine.strong_count() > 0 {
        let held = engine.strong_count();
        assert!(began.elapsed().as_secs() < 30, "{held} still hold it");
        std::thread::sleep(Duration::from_millis(20));
    }
}

impl<'a> Lib<'a> {
    pub fn start(dir: &Dir, names: &[&str], cx: &'a mut TestAppContext) -> Self {
        Self::start_with(dir, names, Vec::new(), cx)
    }

    /// With the node packs in `packs` read too (their manifests; nothing runs them).
    pub fn start_with(
        dir: &Dir,
        names: &[&str],
        packs: Vec<PathBuf>,
        cx: &'a mut TestAppContext,
    ) -> Self {
        std::fs::write(dir.0.join("network.toml"), "offline = true\n").expect("settings");
        let config = Config {
            data_dir: dir.0.clone(),
            network_file: Some(dir.0.join("network.toml")),
            outputs_dir: dir.0.join("out"),
            workflows_dir: Some(dir.0.join("flows")),
            plugin_dirs: packs,
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, true).expect("an engine");
        for name in names {
            let file = dir.0.join(format!("{name}.txt"));
            std::fs::write(&file, format!("words of {name}")).expect("a file");
            let new = NewAsset {
                name: (*name).to_owned(),
                files: vec![FileInput::path(file)],
                ..NewAsset::default()
            };
            engine.asset_library().add(new).expect("an asset");
        }
        cx.executor().allow_parking();
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
        });
        let (mut shell, own) = (None, engine.clone());
        let (_, cx) = cx.add_window_view(|window, cx| {
            let events = own.subscribe();
            let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
            let store = LayoutStore::in_data_dir(&dir.0);
            let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        let shell = shell.expect("the window made its shell");
        cx.simulate_resize(size(px(1600.0), px(1000.0)));
        cx.dispatch_action(actions::ShowAssets);
        cx.run_until_parked();
        let view = shell.read_with(cx, |s, _| s.assets()).expect("the tab");
        let mut lib = Self {
            engine,
            shell,
            view,
            dir: dir.0.clone(),
            cx,
        };
        let count = names.len();
        lib.until("the list", |v| v.names().len() == count);
        lib
    }

    #[track_caller]
    pub fn wait(&mut self, what: &str, is: impl Fn(&mut Self) -> bool) {
        let began = Instant::now();
        loop {
            self.cx.run_until_parked();
            if is(self) {
                return;
            }
            assert!(began.elapsed().as_secs() < 30, "never came: {what}");
            std::thread::sleep(Duration::from_millis(5));
            self.cx.executor().advance_clock(Duration::from_millis(50));
        }
    }

    #[track_caller]
    fn until(&mut self, what: &str, is: impl Fn(&AssetsView) -> bool) {
        self.wait(what, |s| s.view.read_with(s.cx, |v, _| is(v)));
    }

    /// Presses and lets go, as a hand does.
    pub fn keys(&mut self, keys: &'static str) {
        for key in keys.split(' ') {
            self.cx.simulate_keystrokes(key);
            let keystroke = Keystroke::parse(key).expect("a key");
            self.cx.simulate_event(KeyUpEvent { keystroke });
            self.cx.run_until_parked();
        }
    }

    /// The keyboard on the first card.
    fn on_the_first(&mut self) {
        self.view.update_in(self.cx, |v, window, cx| {
            window.focus(&v.focus, cx);
            v.go_to_first(window, cx);
        });
        self.cx.run_until_parked();
    }

    fn at(&mut self) -> String {
        let id = self.view.read_with(self.cx, |v, _| v.at()).expect("a card");
        self.asset(&id).name
    }

    fn asset(&self, id: &str) -> Asset {
        let all = self.engine.asset_library();
        all.get(&AssetId::new(id)).expect("the asset")
    }

    pub fn named(&self, name: &str) -> Asset {
        self.engine.asset_library().find(name).expect("the asset")
    }

    fn there(&self, name: &str) -> bool {
        self.engine.asset_library().find(name).is_some()
    }

    fn place(&mut self) -> Place {
        self.view.read_with(self.cx, |v, _| v.place.clone())
    }

    pub fn said(&mut self) -> Option<(String, Vec<String>)> {
        self.cx.update(|_, cx| snack::shown(cx))
    }

    #[track_caller]
    pub fn until_said(&mut self, text: &str) -> Vec<String> {
        self.wait(text, |s| {
            s.said().is_some_and(|(said, _)| said.contains(text))
        });
        self.said().expect("a message").1
    }

    pub fn press(&mut self, label: &str) {
        assert!(self.cx.update(|window, cx| snack::press(label, window, cx)));
        self.cx.run_until_parked();
    }

    pub fn menu(&mut self, label: &str) {
        let pressed = self.cx.update(|window, cx| popup::press(label, window, cx));
        assert!(pressed, "no {label} in the menu");
        self.cx.run_until_parked();
    }

    pub fn hears(&mut self, line: &str) -> bool {
        spoken(self.cx).iter().any(|l| l.contains(line))
    }
}

#[gpui_kit::test]
fn every_action_has_a_key(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-keys");
    let mut lib = Lib::start(&dir, &["tom", "mira", "harbour", "lamp"], cx);
    // The tab has come up and has the keyboard: an arrow goes to the cards.
    lib.view
        .update_in(lib.cx, |v, window, cx| window.focus(&v.focus, cx));
    lib.keys("down");
    lib.view
        .update_in(lib.cx, |v, window, cx| assert!(v.on_a_card(window, cx)));
    let first = lib.at();
    lib.keys("right");
    let second = lib.at();
    assert_ne!(first, second);
    lib.keys("left");
    assert_eq!(lib.at(), first);
    lib.keys("end home");
    assert_eq!(lib.at(), first);
    // A letter goes to the name that begins with it.
    lib.keys("m");
    assert_eq!(lib.at(), "mira");
    // Space selects, Enter opens, Escape comes back to the same card.
    lib.keys("space");
    assert_eq!(lib.view.read_with(lib.cx, |v, _| v.ticks.len()), 1);
    assert!(lib.cx.debug_bounds("assets-bar").is_some());
    lib.keys("ctrl-a");
    assert_eq!(lib.view.read_with(lib.cx, |v, _| v.ticks.len()), 4);
    lib.keys("escape");
    assert_eq!(lib.view.read_with(lib.cx, |v, _| v.ticks.len()), 0);
    lib.keys("enter");
    let mira = lib.named("mira").id;
    assert_eq!(lib.place(), Place::Asset(mira.clone(), None));
    lib.until("its page", |v| v.data.is_some());
    lib.keys("escape");
    assert_eq!((lib.place(), lib.at()), (Place::All, "mira".to_owned()));
    lib.view.update_in(lib.cx, |v, window, cx| {
        assert!(v.on_a_card(window, cx), "the keyboard is on the card again")
    });
    // The menu has what the mouse has.
    lib.keys("menu");
    lib.menu("Duplicate");
    lib.until_said("Made @mira_2");
    lib.until("the copy", |v| v.names().len() == 5);
    lib.keys("escape");
    // The search, and back out of it.
    lib.keys("/");
    lib.cx.simulate_input("harb");
    lib.until("what was found", |v| v.names() == ["harbour"]);
    lib.keys("escape");
    lib.until("all again", |v| v.names().len() == 5);
}

#[gpui_kit::test]
fn what_is_deleted_comes_back(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-delete");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    lib.on_the_first();
    lib.keys("m delete");
    let actions = lib.until_said("Deleted @mira.");
    assert_eq!(actions, ["Undo"]);
    lib.until("it is gone", |v| v.names() == ["tom"]);
    assert!(!lib.there("mira"));
    assert_eq!(lib.at(), "tom", "the keyboard went on");
    lib.press("Undo");
    lib.until("it is back", |v| v.names().len() == 2);
    // The page Deleted restores it too.
    lib.on_the_first();
    lib.keys("m delete");
    lib.until_said("Deleted @mira.");
    lib.view
        .update_in(lib.cx, |v, window, cx| v.go(Place::Deleted, window, cx));
    lib.until("Deleted", |v| v.names() == ["mira"]);
    lib.on_the_first();
    lib.keys("menu");
    lib.menu("Restore");
    lib.until_said("Restored @mira.");
    assert!(lib.there("mira"));
}

/// What the Edit menu has for the canvas works here too: Ctrl+Z takes the last change back, also when its message has gone,
/// and Ctrl+V adds a copied picture.
#[gpui_kit::test]
fn undo_and_paste_have_their_keys(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-undo-keys");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    lib.on_the_first();
    lib.keys("m delete");
    lib.until_said("Deleted @mira.");
    lib.until("it is gone", |v| v.names() == ["tom"]);
    lib.cx.update(|_, cx| snack::hide(cx));
    lib.keys("ctrl-z");
    lib.until("it is back", |v| v.names().len() == 2);
    // Once: there is nothing more to take back.
    lib.keys("ctrl-z");
    assert!(lib.there("mira") && lib.there("tom"));

    let png = include_bytes!("../../../../assets/icon.png").to_vec();
    let image = gpui_kit::Image::from_bytes(gpui_kit::ImageFormat::Png, png);
    lib.cx
        .write_to_clipboard(gpui_kit::ClipboardItem::new_image(&image));
    lib.keys("ctrl-v");
    lib.wait("the picture in the dialog", |s| {
        s.cx.debug_bounds("asset-row-0").is_some()
    });
}

/// The question names the workflows; an open one takes the newer version in one undo step.
#[gpui_kit::test]
fn an_open_workflow_is_asked_about_and_updated(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-flows");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    let tom = lib.named("tom");
    lib.cx
        .update(|window, cx| crate::assets_tab::use_in_workflow(tom.id.clone(), window, cx));
    lib.until_said("Added @tom to the workflow.");
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    let version = |lib: &mut Lib| {
        let users = canvas.read_with(lib.cx, |c, _| c.asset_users(&tom.id));
        users.iter().map(|u| u.version).collect::<Vec<_>>()
    };
    assert_eq!(version(&mut lib), [1]);
    let shown = lib
        .shell
        .read_with(lib.cx, |s, _| s.pages.shown().is_some());
    assert!(!shown, "Use goes to the workflow");
    lib.cx.dispatch_action(actions::ShowAssets);
    // Edit in the dialog: one Save is one version, and the workflow keeps the one it has.
    let id = tom.id.clone();
    lib.cx
        .update(|window, cx| dialog::edit(id, window, cx, |_, _, _| {}));
    lib.wait("the dialog", |s| {
        s.cx.update(|window, cx| dialog::top(window, cx).is_some())
    });
    let view = lib
        .cx
        .update(|window, cx| dialog::top(window, cx))
        .expect("the dialog");
    view.update_in(lib.cx, |d, window, cx| {
        d.draft.description = "A tall man".into();
        d.save(window, cx);
    });
    let actions = lib.until_said("Saved as version 2. 1 open workflow uses version 1.");
    assert_eq!(actions, ["Update It", "Undo"]);
    assert_eq!(version(&mut lib), [1]);
    lib.press("Update It");
    assert_eq!(version(&mut lib), [2]);
    lib.cx.dispatch_action(actions::ShowGraph);
    lib.cx.dispatch_action(actions::Undo);
    lib.cx.run_until_parked();
    assert_eq!(version(&mut lib), [1], "one undo step");
    lib.cx.dispatch_action(actions::ShowAssets);
    // It is asked for before it goes.
    lib.on_the_first();
    lib.keys("delete");
    lib.wait("the question", |s| s.hears("Delete @tom?"));
    assert!(lib.there("tom"));
    assert!(lib.hears("cannot run"), "the workflow is named");
    lib.keys("escape");
    assert!(lib.there("tom"));
}

#[gpui_kit::test]
fn a_reader_is_told_what_a_card_is(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-reader");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    lib.cx.simulate_accessibility_activation();
    lib.on_the_first();
    lib.keys("m space");
    lib.cx.run_until_parked();
    let all = spoken(lib.cx);
    let has = |what: &str| all.iter().any(|l| l == what);
    for line in [
        "Main Assets",
        "Grid All assets",
        "Heading All assets",
        "Cell mira, text, 1 file, selected",
        "Cell tom, text, 1 file",
        "CheckBox Select @mira",
        "Button Use @mira",
        "Button More for @mira",
        "Status 1 selected",
        "Button Assets",
    ] {
        assert!(has(line), "{line} is not in {all:#?}");
    }
    // Its page says in words what it shows.
    lib.keys("enter");
    lib.until("its page", |v| v.data.is_some());
    for line in [
        "Heading @mira",
        "Text · 1 file, 13 B · version 1",
        "mira. words of mira",
        "Write @mira. @mira in any prompt sends the file",
        "No workflow uses it yet.",
    ] {
        assert!(lib.hears(line), "{line} is not said");
    }
    lib.keys("escape");
    // The dialog has its title, and an error is said with its field.
    let id = lib.named("mira").id;
    lib.cx
        .update(|window, cx| dialog::edit(id, window, cx, |_, _, _| {}));
    lib.wait("the dialog", |s| s.hears("Edit @mira"));
    let view = lib
        .cx
        .update(|window, cx| dialog::top(window, cx))
        .expect("the dialog");
    view.update(lib.cx, |d, cx| {
        d.draft.name = "tom".into();
        cx.notify();
    });
    lib.cx.run_until_parked();
    assert!(lib.hears("Name. There is an asset @tom already. @tom_2 is free."));
}

/// Four files of a character are one asset in one step; the names come from the files.
#[gpui_kit::test]
fn four_files_are_one_asset(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-four");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let files = ["pavel_face", "pavel_body", "pavel_side", "pavel_voice"].map(|name| {
        let file = lib.dir.join(format!("{name}.txt"));
        std::fs::write(&file, name).expect("a file");
        file
    });
    lib.view.update_in(lib.cx, |v, window, cx| {
        v.add_files(files.to_vec(), false, window, cx)
    });
    lib.wait("the dialog", |s| {
        let view = s.cx.update(|window, cx| dialog::top(window, cx));
        view.is_some_and(|v| v.read_with(s.cx, |d, _| d.draft.rows.len() == 4))
    });
    let view = lib
        .cx
        .update(|window, cx| dialog::top(window, cx))
        .expect("the dialog");
    view.read_with(lib.cx, |d, _| assert_eq!(d.draft.name, "pavel"));
    // Without a mouse: from the row the keyboard is in, Alt+Down moves the file, and Alt+Up brings it back.
    let order = |lib: &mut Lib| {
        view.read_with(lib.cx, |d, _| {
            let labels = d.draft.rows.iter().map(|r| r.label.clone());
            labels.collect::<Vec<_>>()
        })
    };
    let was = order(&mut lib);
    let mut steps = 0;
    while order(&mut lib) == was && steps < 12 {
        lib.keys("tab alt-down");
        steps += 1;
    }
    assert_eq!(order(&mut lib), ["body", "face", "side", "voice"]);
    lib.keys("alt-up");
    assert_eq!(order(&mut lib), was);
    for _ in 0..steps {
        lib.keys("shift-tab");
    }
    // Its name was there from the start: Enter in the field saves.
    lib.keys("enter");
    let actions = lib.until_said("Saved. Write @pavel in any prompt.");
    assert_eq!(actions, ["Undo"]);
    let labels: Vec<String> = lib
        .named("pavel")
        .now()
        .expect("a version")
        .files
        .iter()
        .map(|f| f.label.clone())
        .collect();
    assert_eq!(labels, ["face", "body", "side", "voice"]);
    lib.until("it is in the list", |v| v.names().len() == 2);
    lib.press("Undo");
    lib.until("it is gone", |v| v.names() == ["tom"]);
}

/// Files from outside, by the ways a user has: dropped on the list, chosen in the system's dialog, dropped on the dialog.
#[gpui_kit::test]
fn files_come_in_by_dropping_and_by_choosing(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-outside");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let files = ["ines_face", "ines_body", "ines_side"].map(|name| {
        let file = lib.dir.join(format!("{name}.png"));
        let picture = image::RgbImage::from_pixel(40, 30, image::Rgb([20, 90, 160]));
        picture.save(&file).expect("a picture");
        file
    });
    let drop_at = |lib: &mut Lib, position, file: &PathBuf| {
        let paths = gpui_kit::ExternalPaths(vec![file.clone()].into());
        lib.cx
            .simulate_event(gpui_kit::FileDropEvent::Entered { position, paths });
        lib.cx
            .simulate_event(gpui_kit::FileDropEvent::Pending { position });
        lib.cx
            .simulate_event(gpui_kit::FileDropEvent::Submit { position });
        lib.cx.run_until_parked();
    };
    let rows = |s: &mut Lib| {
        let view = s.cx.update(|window, cx| dialog::top(window, cx));
        view.map_or(0, |v| v.read_with(s.cx, |d, _| d.draft.rows.len()))
    };
    // On the list: the dialog opens with it.
    drop_at(&mut lib, gpui_kit::point(px(900.0), px(600.0)), &files[0]);
    lib.wait("the dropped one", |s| rows(s) == 1);
    // "Add files…" opens the system's dialog.
    let row = lib.cx.debug_bounds("asset-add-files").expect("the button");
    lib.cx
        .simulate_click(row.center(), gpui_kit::Modifiers::none());
    lib.cx.run_until_parked();
    assert!(lib.cx.did_prompt_for_paths(), "the system's dialog");
    let chosen = files[1].clone();
    lib.cx.simulate_path_prompt_response(move |asked| {
        assert!(asked.multiple && asked.files);
        Some(vec![chosen])
    });
    lib.wait("the chosen one", |s| rows(s) == 2);
    // On the dialog, wherever it lands.
    drop_at(&mut lib, gpui_kit::point(px(800.0), px(500.0)), &files[2]);
    lib.wait("the one dropped on the dialog", |s| rows(s) == 3);
    let view = lib.cx.update(|window, cx| dialog::top(window, cx));
    let view = view.expect("the dialog");
    view.update_in(lib.cx, |d, window, cx| d.save(window, cx));
    lib.until_said("Saved. Write @ines in any prompt.");
    let asset = lib.named("ines");
    let now = asset.now().expect("a version");
    let labels: Vec<&str> = now.files.iter().map(|f| f.label.as_str()).collect();
    assert_eq!(labels, ["face", "body", "side"]);
    // Graft keeps copies: the files of the user may go.
    for file in &files {
        std::fs::remove_file(file).expect("gone");
    }
    for file in &now.files {
        let state = lib.engine.asset_library().file_state(file);
        assert!(matches!(state, graft_types::FileState::Ready { path } if path.is_file()));
    }
}

/// A tag for several at once, taken back at once; what a file holds comes in under another name beside what is here.
#[gpui_kit::test]
fn tags_and_a_file_of_assets(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-tags");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    lib.cx.simulate_accessibility_activation();
    lib.on_the_first();
    lib.keys("ctrl-a menu");
    lib.menu("Add Tag…");
    lib.cx.simulate_input("rain film, lead");
    lib.keys("enter");
    lib.until_said("Tagged");
    let tags = |lib: &Lib, name: &str| lib.named(name).tags;
    assert_eq!(tags(&lib, "tom"), ["rain film", "lead"]);
    assert_eq!(tags(&lib, "mira"), ["rain film", "lead"]);
    lib.press("Undo");
    lib.wait("no tags", |s| {
        tags(s, "tom").is_empty() && tags(s, "mira").is_empty()
    });

    let (file, ids) = (
        lib.dir.join("two.assets.zip"),
        ["tom", "mira"].map(|n| lib.named(n).id),
    );
    let (assets, here) = (lib.engine.assets(), lib.engine.handle());
    let export = assets.export(ids.to_vec(), file.clone(), false);
    here.block_on(export).expect("a file");
    let gone = assets.delete(vec![lib.named("mira").id]);
    here.block_on(gone).expect("deleted");
    lib.cx.update(|window, cx| import::open(file, window, cx));
    lib.wait("what is in it", |s| {
        s.hears("two.assets.zip holds 2 assets.")
    });
    assert!(lib.hears("Import @tom, you have it already"));
    assert!(lib.hears("Import @mira, brings back your deleted @mira"));
    assert!(lib.hears("Button Import 1 asset"));
    lib.keys("enter");
    lib.until_said("Imported");
    assert!(lib.there("tom") && lib.there("mira"));
}

/// A card held over the tab of a workflow brings it on screen; dropped there it is a node.
#[gpui_kit::test]
fn a_card_is_dragged_into_a_workflow(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-drag");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let tom = lib.named("tom").id;
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    let id = &*format!("asset-{}", tom.as_str()).leak();
    let card = lib.cx.debug_bounds(id).expect("the card").center();
    let workspace = lib
        .shell
        .read_with(lib.cx, |s, _| s.panels.workspace().clone());
    let uid = canvas.read_with(lib.cx, |c, _| c.workflows()[0].uid);
    let tab = workspace.read_with(lib.cx, |w, _| w.tab_place(uid).expect("drawn"));
    let tab = tab.center();
    let (left, none) = (gpui_kit::MouseButton::Left, gpui_kit::Modifiers::none());
    lib.cx.simulate_mouse_down(card, left, none);
    for at in [card + gpui_kit::point(px(9.0), px(9.0)), tab] {
        lib.cx.simulate_mouse_move(at, left, none);
        lib.cx.run_until_parked();
    }
    let hidden = |lib: &mut Lib| {
        lib.shell
            .read_with(lib.cx, |s, _| s.pages.shown().is_some())
    };
    assert!(hidden(&mut lib), "not yet");
    lib.cx.executor().advance_clock(Duration::from_millis(500));
    lib.cx.run_until_parked();
    assert!(!hidden(&mut lib), "its workflow came on screen");
    let middle = gpui_kit::point(px(700.0), px(500.0));
    lib.cx.simulate_mouse_move(middle, left, none);
    lib.cx.simulate_mouse_up(middle, left, none);
    lib.cx.run_until_parked();
    let users = canvas.read_with(lib.cx, |c, _| c.asset_users(&tom));
    assert_eq!(users.len(), 1);
}

/// A chosen asset comes to who asked, by keyboard alone.
#[gpui_kit::test]
fn the_picker_gives_the_first_that_was_found(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-pick");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    let got = std::rc::Rc::new(std::cell::RefCell::new(None));
    let to = got.clone();
    lib.cx.update(|window, cx| {
        picker::choose("Choose a text", None, window, cx, move |id, _, _| {
            *to.borrow_mut() = Some(id);
        })
    });
    lib.wait("the list", |s| s.cx.debug_bounds("picker-grid").is_some());
    lib.cx.simulate_input("mir");
    std::thread::sleep(Duration::from_millis(100));
    lib.wait("what was found", |s| {
        let view =
            s.cx.update(|window, cx| picker::top(window, cx))
                .expect("the picker");
        view.read_with(s.cx, |p, _| p.order().len() == 1)
    });
    lib.keys("enter");
    lib.wait("the answer", |_| got.borrow().is_some());
    assert_eq!(*got.borrow(), Some(lib.named("mira").id));

    // And from there to the tab, where one is made.
    let shown = |cx: &mut VisualTestContext, shell: &Entity<Shell>| {
        shell.read_with(cx, |s, _| s.pages.shown().is_some())
    };
    let away = lib
        .cx
        .debug_bounds("assets-button")
        .expect("the button")
        .center();
    lib.cx.simulate_click(away, Default::default());
    lib.cx.run_until_parked();
    assert!(!shown(lib.cx, &lib.shell));
    lib.cx
        .update(|window, cx| picker::choose("Choose a text", None, window, cx, |_, _, _| {}));
    lib.cx.run_until_parked();
    let button = lib
        .cx
        .debug_bounds("pick-asset-open")
        .expect("Open Assets")
        .center();
    lib.cx.simulate_click(button, Default::default());
    lib.cx.run_until_parked();
    assert!(shown(lib.cx, &lib.shell));
    assert!(
        !lib.cx
            .update(|window, cx| crate::dialog::is_open(window, cx))
    );
}

/// A file that stays where it is and was moved away: the page says so and finds it again.
#[gpui_kit::test]
fn a_file_that_is_gone_is_said(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-gone");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    let file = lib.dir.join("far.txt");
    std::fs::write(&file, "far away").expect("a file");
    let id = lib.named("tom").id;
    let edit = AssetEdit {
        files: Some(vec![FileInput::of(graft_types::FileSource::Path {
            path: file.clone(),
            link: true,
        })]),
        ..AssetEdit::default()
    };
    lib.engine
        .asset_library()
        .edit(&id, lib.named("tom").rev, edit)
        .expect("a link");
    std::fs::remove_file(&file).expect("moved away");
    lib.view.update_in(lib.cx, |v, window, cx| {
        v.go(Place::Asset(id, None), window, cx)
    });
    lib.until("its page", |v| v.data.is_some());
    lib.wait("Find file", |s| s.hears("Button Find file…"));
}

fn many(n: usize) -> AssetList {
    let one = |i: usize| AssetSummary {
        name: format!("asset_{i:04}"),
        id: AssetId::new(format!("a{i:05}")),
        rev: 1,
        kind: AssetKind::Text,
        tags: vec!["rain film".into()],
        made: String::new(),
        changed: String::new(),
        used: None,
        deleted: None,
        versions: 1,
        current: 1,
        called: String::new(),
        description: String::new(),
        loras: Vec::new(),
        files: Vec::new(),
    };
    AssetList {
        total: n,
        assets: (0..n).map(one).collect(),
        counts: AssetCounts {
            all: n,
            ..AssetCounts::default()
        },
        damaged: Vec::new(),
    }
}

/// Only the cards in view are drawn, wherever one is in the list, and what plays does not draw the page.
#[gpui_kit::test]
fn five_thousand_assets_are_not_drawn_at_once(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-many");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.view.update(lib.cx, |v, cx| v.show_list(many(5000), cx));
    lib.cx.run_until_parked();
    assert!(lib.cx.debug_bounds("asset-a00000").is_some());
    assert!(lib.cx.debug_bounds("asset-a04999").is_none());
    // The scrollbar knows them all, also after the window took another width.
    lib.cx.simulate_resize(size(px(1500.0), px(1000.0)));
    lib.wait("the height of all rows", |s| {
        let list = s.view.read_with(s.cx, |v, _| v.grid.list.clone());
        list.max_offset_for_scrollbar().y > px(100_000.0)
    });
    lib.on_the_first();
    lib.keys("end");
    assert!(lib.cx.debug_bounds("asset-a04999").is_some());
    assert!(lib.cx.debug_bounds("asset-a00000").is_none());
    lib.keys("pageup pageup home pagedown");
    assert!(lib.cx.debug_bounds("asset-a04999").is_none());
    let drawn = |lib: &mut Lib| lib.view.read_with(lib.cx, |v, _| v.drawn);
    let before = drawn(&mut lib);
    let stage = lib.view.read_with(lib.cx, |v, _| v.stage.clone());
    for _ in 0..20 {
        stage.update(lib.cx, |_, cx| cx.notify());
        lib.cx.run_until_parked();
    }
    assert_eq!(
        drawn(&mut lib),
        before,
        "a frame of a film draws the film only"
    );
}

/// The tab is there again in the next session: its list, its sorting and the page that was open; a page of an asset that is
/// gone meanwhile gives its list.
#[gpui_kit::test]
fn the_tab_comes_back_where_it_was(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-again");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    let id = lib.named("mira").id;
    let again = |lib: &mut Lib| {
        lib.shell.update_in(lib.cx, |s, window, cx| {
            s.write_tabs(cx);
            s.pages = Default::default();
            s.restore_tabs(cx);
            assert!(s.restore_pages(window, cx), "it was on screen");
        });
        lib.view = (lib.shell.read_with(lib.cx, |s, _| s.assets())).expect("the tab");
    };
    lib.shell.update(lib.cx, |s, cx| s.restore_tabs(cx));
    lib.view.update_in(lib.cx, |v, window, cx| {
        let list = Place::Kind(AssetKind::Text);
        let (sort, page) = (graft_types::AssetSort::Name, Some((id.clone(), Some(1))));
        v.come_back(crate::assets_tab::Kept { sort, list, page }, window, cx)
    });
    let kept = lib.view.read_with(lib.cx, |v, _| v.kept());
    again(&mut lib);
    assert_eq!(lib.view.read_with(lib.cx, |v, _| v.kept()), kept);
    assert_eq!(lib.place(), Place::Asset(id.clone(), Some(1)));
    lib.until("its page", |v| v.data.is_some());
    lib.keys("escape");
    assert_eq!(lib.place(), Place::Kind(AssetKind::Text));
    lib.until("the list by name", |v| v.names() == ["mira", "tom"]);
    // The page of an asset that is not there any more.
    lib.view.update_in(lib.cx, |v, window, cx| {
        v.go(
            Place::Asset(AssetId::new(format!("as_{}", "0".repeat(32))), None),
            window,
            cx,
        )
    });
    again(&mut lib);
    lib.until("the list instead", |v| v.names() == ["mira", "tom"]);
    assert_eq!(lib.place(), Place::Kind(AssetKind::Text));
}

/// Assets has a button like the panels beside it: one press opens it, the next leads back.
#[gpui_kit::test]
fn the_button_opens_the_tab_and_leads_back(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-button");
    let lib = Lib::start(&dir, &["tom"], cx);
    let shown =
        |cx: &mut VisualTestContext| lib.shell.read_with(cx, |s, _| s.pages.shown().is_some());
    for now in [false, true] {
        let button = lib.cx.debug_bounds("assets-button").expect("the button");
        lib.cx.simulate_click(button.center(), Default::default());
        lib.cx.run_until_parked();
        assert_eq!(shown(lib.cx), now);
    }
}
