//! N7: results become assets wherever they show, and file fields take from them.

use gpui_kit::{Focusable as _, Modifiers, TestAppContext};
use graft_core::{EngineApi as _, GraphSource, JobStatus, RunRequest, StoragePart};
use graft_engine::{JobId, OutputRecord, RunEvent};
use serde_json::json;
use std::path::PathBuf;

use super::{Dir, Lib};
use crate::{
    actions,
    assets_tab::{dialog, picker},
};

impl Lib<'_> {
    /// A real run whose result is a temporary preview, as a preview node leaves one.
    fn preview(&mut self, text: &str) -> OutputRecord {
        let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ab",
            "nodes": {"n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": text}}}}});
        let request = RunRequest {
            source: GraphSource::Graph {
                graph: serde_json::from_value(graph).expect("a graph"),
            },
            inputs: Default::default(),
            set: Vec::new(),
            targets: Default::default(),
            count: 1,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            origin: graft_core::graph::Origin::Cli,
        };
        let engine = self.engine.clone();
        let job = engine
            .handle()
            .block_on(engine.run(request))
            .expect("queued")[0]
            .clone();
        let began = std::time::Instant::now();
        loop {
            let now = engine.job_snapshot(&job).expect("the engine queued it");
            if now.status == JobStatus::Succeeded {
                return now.outputs[0].clone();
            }
            assert!(began.elapsed().as_secs() < 30, "the run never ended");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn clear_temporary(&mut self) {
        let engine = self.engine.clone();
        engine
            .handle()
            .block_on(engine.clear_storage_part(StoragePart::Temp));
    }

    fn the_dialog(&mut self) -> gpui_kit::Entity<dialog::AssetDialog> {
        self.wait("the dialog", |s| {
            s.cx.update(|window, cx| dialog::top(window, cx).is_some())
        });
        self.wait("its files", |s| {
            let view =
                s.cx.update(|window, cx| dialog::top(window, cx))
                    .expect("open");
            view.read_with(s.cx, |d, _| !d.draft.rows.is_empty())
        });
        self.cx
            .update(|window, cx| dialog::top(window, cx))
            .expect("open")
    }

    fn save_dialog(&mut self) {
        let view = self.the_dialog();
        view.update_in(self.cx, |d, window, cx| d.save(window, cx));
        self.wait("saved and closed", |s| {
            s.cx.update(|window, cx| dialog::top(window, cx).is_none())
        });
    }

    /// The preview is the selected output of the Outputs panel, with the keyboard on it.
    fn show_in_outputs(&mut self, path: &PathBuf) {
        let outputs = self
            .shell
            .read_with(self.cx, |s, _| s.panels.outputs().clone());
        self.cx.dispatch_action(actions::ShowGraph);
        self.cx.dispatch_action(actions::ShowOutputs);
        outputs.update(self.cx, |p, cx| p.show_file(path.clone(), cx));
        outputs.update_in(self.cx, |p, window, cx| {
            window.focus(&p.focus_handle(cx), cx)
        });
        self.cx.run_until_parked();
    }
}

fn canvas_of(lib: &mut Lib) -> gpui_kit::Entity<crate::canvas::CanvasView> {
    lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone())
}

fn text_of(lib: &Lib, name: &str, file: usize) -> String {
    let asset = lib.named(name);
    let file = &asset.now().expect("a version").files[file];
    let engine = lib.engine.asset_library();
    match engine.file_state(file) {
        graft_types::FileState::Ready { path } => std::fs::read_to_string(path).expect("the copy"),
        other => panic!("{other:?}"),
    }
}

/// The preview is held while the dialog is open: a clean-up takes nothing before the library has its copy, and takes it
/// afterwards, and the asset stays whole.
#[gpui_kit::test]
fn a_temporary_preview_is_saved_whole(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-preview");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let other = lib.preview("nothing holds this one");
    let shown = lib.preview("a harbour at dusk");
    lib.show_in_outputs(&shown.path);
    lib.keys("menu");
    lib.menu("Save as Asset…");
    lib.the_dialog();
    lib.clear_temporary();
    assert!(!other.path.exists(), "the clean-up ran");
    assert!(shown.path.exists(), "the dialog holds its file");
    lib.save_dialog();
    lib.until_said("Saved. Write @text in any prompt.");
    // The viewer goes on to another output; nothing holds the first then.
    let next = lib.preview("another one");
    lib.show_in_outputs(&next.path);
    lib.clear_temporary();
    assert!(!shown.path.exists(), "let go again");
    assert_eq!(text_of(&lib, "text", 0), "a harbour at dusk");
    // Undo takes the asset away.
    lib.press("Undo");
    lib.wait("gone", |s| !s.there("text"));
}

#[gpui_kit::test]
fn a_result_is_added_to_an_asset_and_taken_back(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-add-to");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let shown = lib.preview("a second view");
    lib.show_in_outputs(&shown.path);
    lib.keys("menu");
    lib.menu("@tom");
    lib.save_dialog();
    lib.until_said("Saved as version 2.");
    assert_eq!(lib.named("tom").now().expect("a version").files.len(), 2);
    lib.press("Undo");
    lib.wait("back", |s| s.named("tom").current == 1);
    // "Choose…" asks which.
    lib.show_in_outputs(&shown.path);
    lib.keys("menu");
    lib.menu("Choose…");
    lib.wait("the picker", |s| {
        s.cx.update(|window, cx| picker::top(window, cx).is_some())
    });
    lib.wait("tom in it", |s| {
        let view =
            s.cx.update(|window, cx| picker::top(window, cx))
                .expect("open");
        view.read_with(s.cx, |p, _| !p.order().is_empty())
    });
    lib.keys("enter");
    lib.the_dialog();
}

/// The menu of a node that showed a result, and the file field of a loader.
#[gpui_kit::test]
fn a_node_saves_its_result(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-node");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let record = lib.preview("words on a node");
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ac",
        "nodes": {"n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "words on a node"}}}}});
    let doc = graft_graph::GraphDoc::load(&graph.to_string()).expect("a workflow");
    lib.cx.dispatch_action(actions::OpenGraph {
        graph: std::sync::Arc::new(doc),
    });
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    canvas.update(lib.cx, |c, cx| {
        let event = RunEvent::NodeOutputs {
            job: JobId("j1".into()),
            node: "n_show".into(),
            outputs: vec![record.clone()],
        };
        c.on_run_event(&event, None, cx);
    });
    let rows = canvas.update_in(lib.cx, |c, window, cx| c.node_menu_on("n_show", window, cx));
    assert!(rows.contains(&"Save as Asset…".into()), "{rows:?}");
    let under = canvas.update_in(lib.cx, |c, window, cx| {
        c.press_row("Add to Asset", window, cx)
    });
    assert_eq!(under, ["@tom", "", "Choose…"]);
    canvas.update_in(lib.cx, |c, window, cx| c.node_menu_on("n_show", window, cx));
    canvas.update_in(lib.cx, |c, window, cx| {
        c.press_row("Save as Asset…", window, cx)
    });
    lib.save_dialog();
    let names: Vec<String> = lib
        .engine
        .asset_library()
        .names()
        .expect("loaded")
        .into_iter()
        .map(|n| n.name)
        .collect();
    assert!(names.contains(&"text".to_owned()), "{names:?}");
    assert_eq!(text_of(&lib, "text", 0), "words on a node");
}

#[gpui_kit::test]
fn a_loader_takes_the_file_of_an_asset(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-field");
    let packs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let mut lib = Lib::start_with(&dir, &["tom"], vec![packs], cx);
    // A picture for the loader to take.
    let png = dir.0.join("face.png");
    image::RgbaImage::from_pixel(8, 8, image::Rgba([200, 80, 40, 255]))
        .save(&png)
        .expect("a picture");
    let new = graft_types::NewAsset {
        name: "mira".into(),
        files: vec![graft_types::FileInput::path(png)],
        ..Default::default()
    };
    lib.engine.asset_library().add(new).expect("an asset");
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ad",
        "nodes": {"n_load": {"type": "graft.core@1.1/LoadImage", "inputs": {}}},
        "layout": {"root": {"nodes": {"n_load": {"pos": [0, 0]}}}}});
    let doc = graft_graph::GraphDoc::load(&graph.to_string()).expect("a workflow");
    lib.cx.dispatch_action(actions::OpenGraph {
        graph: std::sync::Arc::new(doc),
    });
    lib.cx.run_until_parked();
    lib.cx.dispatch_action(actions::FitView);
    lib.cx.run_until_parked();
    lib.cx.update(|window, _| window.refresh());
    lib.cx.run_until_parked();
    let found = ["loader-from-assets", "from-assets-0-0", "media-host"]
        .map(|s| (s, lib.cx.debug_bounds(s).is_some()));
    let text = canvas_of(&mut lib).read_with(lib.cx, |c, _| c.written_now());
    assert!(found[0].1, "{found:?} {text}");
    let at = lib
        .cx
        .debug_bounds("loader-from-assets")
        .expect("drawn")
        .center();
    lib.cx.simulate_click(at, Modifiers::default());
    lib.wait("the picker", |s| {
        s.cx.update(|window, cx| picker::top(window, cx).is_some())
    });
    lib.wait("tom in it", |s| {
        let view =
            s.cx.update(|window, cx| picker::top(window, cx))
                .expect("open");
        view.read_with(s.cx, |p, _| !p.order().is_empty())
    });
    lib.keys("enter");
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    lib.wait("the field holds it", |s| {
        canvas
            .read_with(s.cx, |c, _| c.written_now())
            .contains("face.png")
    });
}
