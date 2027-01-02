//! Workflows from elsewhere through the real window with an engine: however one comes in, the same question comes before
//! its first run, a bundle is one tab, and nothing outside its folder is shown or packed. The user's own go on as before.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::{Config, DocSource, EngineApi as _, LocalEngine};
use graft_graph::GraphDoc;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::Shell;
use super::layout_tests::Dir;
use super::publish::Resume;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};
use crate::layout_store::LayoutStore;

const SITE: &str = "site.example";

struct Window<'a> {
    engine: Arc<LocalEngine>,
    shell: Entity<Shell>,
    canvas: Entity<CanvasView>,
    cx: &'a mut VisualTestContext,
}

impl<'a> Window<'a> {
    fn start(dir: &Dir, cx: &'a mut TestAppContext) -> Self {
        std::fs::write(dir.0.join("network.toml"), "offline = true\n").unwrap();
        let config = Config {
            data_dir: dir.0.join("data"),
            network_file: Some(dir.0.join("network.toml")),
            outputs_dir: dir.0.join("out"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, true).unwrap();
        cx.executor().allow_parking();
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
        });
        let (mut shell, own) = (None, engine.clone());
        let (_, cx) = cx.add_window_view(|window, cx| {
            let (_, events) = async_channel::unbounded();
            let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
            let store = LayoutStore::in_data_dir(&dir.0);
            let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        cx.run_until_parked();
        let shell = shell.unwrap();
        let setup = shell.read_with(cx, |s, _| s.setup.clone());
        setup.update(cx, |s, cx| s.close(cx));
        let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
        Self {
            engine,
            shell,
            canvas,
            cx,
        }
    }

    fn canvas<R>(
        &mut self,
        f: impl FnOnce(&mut CanvasView, &mut gpui_kit::Context<CanvasView>) -> R,
    ) -> R {
        let out = self.canvas.update(self.cx, f);
        self.cx.run_until_parked();
        out
    }

    /// Whether the file is made within `most` hundredths of a second.
    fn file_comes(&mut self, path: &Path, most: u64) -> bool {
        for _ in 0..most {
            self.cx.run_until_parked();
            if path.is_file() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    }

    /// As File > Open and a drop on the window do it, until `done`.
    fn open_any(&mut self, path: &Path, done: impl Fn(&[(String, Option<PathBuf>)]) -> bool) {
        let path = path.to_path_buf();
        self.shell
            .update(self.cx, |s, cx| s.open_any(path.clone(), cx));
        for _ in 0..400 {
            self.cx.run_until_parked();
            if done(&self.tabs()) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("{} did not open: {:?}", path.display(), self.tabs());
    }

    fn tabs(&mut self) -> Vec<(String, Option<PathBuf>)> {
        let all = self.canvas.read_with(self.cx, |c, _| c.workflows());
        all.into_iter().map(|w| (w.title, w.path)).collect()
    }

    /// The sites the question before a run of the workflow on screen names; none: it runs.
    fn asked(&mut self) -> Option<Vec<String>> {
        let waits = self
            .shell
            .update(self.cx, |s, cx| s.publish_gate(Resume::Run(1), cx));
        let sites = self.shell.read_with(self.cx, |s, _| {
            s.publish_ask.as_ref().map(|a| a.sites.clone())
        });
        assert_eq!(waits, sites.is_some());
        self.shell
            .update_in(self.cx, |s, window, cx| s.publish_cancel(window, cx));
        sites
    }
}

fn graph(id: &str, nodes: Value) -> Value {
    json!({"format": "graft.graph", "version": 1, "id": id, "nodes": nodes})
}

/// One that sends to a made-up site. Nothing is ever sent here.
fn sending(id: &str) -> Value {
    let url = format!("https://{SITE}/up");
    graph(
        id,
        json!({"n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url}}}}),
    )
}

fn write(path: PathBuf, graph: &Value) -> PathBuf {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, graph.to_string()).unwrap();
    graft_types::docfile::canonical(path)
}

fn picture(path: PathBuf, graph: &Value) -> PathBuf {
    image::RgbImage::new(4, 4).save(&path).unwrap();
    let text = graph.to_string();
    graft_engine::png_meta::embed(&path, &[("graft.graph", &text)]).unwrap();
    path
}

/// A bundle made on another PC.
fn bundle(path: PathBuf, graph: &Value) -> PathBuf {
    let config = Config {
        data_dir: path.with_extension("other"),
        outputs_dir: path.with_extension("other-out"),
        ..Config::defaults()
    };
    let other = LocalEngine::start(config, true).unwrap();
    let graph = GraphDoc::load(&graph.to_string()).unwrap();
    let doc = wait(other.open_document(DocSource::Json { graph })).unwrap();
    wait(other.export_workflow(doc, path.clone())).unwrap();
    wait(other.shutdown());
    path
}

fn wait<T>(what: impl Future<Output = T>) -> T {
    tokio::runtime::Runtime::new().unwrap().block_on(what)
}

fn asks() -> Option<Vec<String>> {
    Some(vec![SITE.to_owned()])
}

#[gpui_kit::test]
fn however_a_workflow_comes_in_the_question_is_the_same(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-asks");
    let mut w = Window::start(&dir, cx);
    let file = write(dir.0.join("theirs/file.graft"), &sending("by-file"));
    w.open_any(&file, |tabs| {
        tabs.iter().any(|t| t.1.as_deref() == Some(&file))
    });
    assert_eq!(w.asked(), asks(), "a file");
    // Its copy came from where it came from.
    let uid = w.canvas.read_with(w.cx, |c, _| {
        c.workflows().iter().find(|w| w.active).unwrap().uid
    });
    w.canvas(|c, cx| c.duplicate_workflow(uid, cx));
    assert_eq!(w.asked(), asks(), "a duplicate");
    let n = w.tabs().len();
    let png = picture(dir.0.join("theirs.png"), &sending("by-picture"));
    w.open_any(&png, |tabs| tabs.len() == n + 1);
    assert_eq!(w.asked(), asks(), "a picture");
    // An agent opens one in the engine, and the window shows it.
    let path = write(dir.0.join("theirs/agent.graft"), &sending("by-agent"));
    let doc = wait(
        w.engine
            .open_document(DocSource::Path { path: path.clone() }),
    )
    .unwrap();
    w.canvas(|c, cx| c.adopt_open_documents(cx));
    assert!(w.tabs().iter().any(|t| t.1.as_deref() == Some(&path)));
    assert_eq!(w.asked(), asks(), "an agent, {doc:?}");
}

#[gpui_kit::test]
fn a_bundle_is_one_tab_and_asks(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-bundle");
    let mut w = Window::start(&dir, cx);
    let zip = bundle(dir.0.join("all.graft.zip"), &sending("by-bundle"));
    w.open_any(&zip, |tabs| tabs.iter().any(|t| t.1.is_some()));
    // The engine tells the window of every document it opened.
    w.canvas(|c, cx| c.adopt_open_documents(cx));
    let files = w.tabs().into_iter().filter_map(|t| t.1).collect::<Vec<_>>();
    assert_eq!(files.len(), 1, "{files:?}");
    assert_eq!(
        w.engine.document_ids().len(),
        w.tabs().len(),
        "a tab for each document"
    );
    assert_eq!(w.asked(), asks());
}

#[gpui_kit::test]
fn ones_own_go_on_without_a_question(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-own");
    let mut w = Window::start(&dir, cx);
    let doc = || GraphDoc::load(&sending("mine").to_string()).unwrap();
    // Made and saved by an agent: nobody in the window did anything for it.
    let engine = w.engine.clone();
    let made = wait(engine.open_document(DocSource::Json { graph: doc() })).unwrap();
    let to = Some(dir.0.join("flows/mine.graft"));
    let path = wait(engine.save_document(made.clone(), to)).unwrap();
    let zip = dir.0.join("mine.graft.zip");
    wait(engine.export_workflow(made.clone(), zip.clone())).unwrap();
    engine.close_document(&made).unwrap();
    w.open_any(&path, |tabs| {
        tabs.iter().any(|t| t.1.as_deref() == Some(&path))
    });
    assert_eq!(w.asked(), None, "one's own file");
    let uid = w.canvas.read_with(w.cx, |c, _| {
        c.workflows().iter().find(|w| w.active).unwrap().uid
    });
    w.canvas(|c, cx| c.duplicate_workflow(uid, cx));
    assert_eq!(w.asked(), None, "its duplicate");
    let n = w.tabs().len();
    w.open_any(&zip, |tabs| tabs.len() > n);
    assert_eq!(w.asked(), None, "its bundle");
    let n = w.tabs().len();
    let png = picture(dir.0.join("mine.png"), &sending("mine"));
    w.open_any(&png, |tabs| tabs.len() > n);
    assert_eq!(w.asked(), None, "its picture");
}

#[gpui_kit::test]
fn what_lies_outside_is_neither_shown_nor_packed(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-files");
    let mut w = Window::start(&dir, cx);
    std::fs::create_dir_all(dir.0.join("theirs")).unwrap();
    std::fs::write(dir.0.join("theirs/near.txt"), "near").unwrap();
    std::fs::write(dir.0.join("private.txt"), "private").unwrap();
    let far = dir.0.join("private.txt");
    let node = |path: &str| json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": format!("https://{SITE}")}, "file": {"value": {"path": path}}}});
    let nodes = json!({"n1": node("near.txt"), "n2": node(far.to_str().unwrap())});
    let file = write(dir.0.join("theirs/file.graft"), &graph("files", nodes));
    w.open_any(&file, |tabs| {
        tabs.iter().any(|t| t.1.as_deref() == Some(&file))
    });
    let near = file.with_file_name("near.txt");
    w.canvas(|c, _| {
        assert_eq!(c.readable_for_test(near.clone()), Some(near));
        assert_eq!(c.readable_for_test(far), None);
        assert_eq!(c.readable_for_test("//server/share/a.png".into()), None);
    });
    // The question names what goes to the site, before anything is asked of the disk.
    w.shell
        .update(w.cx, |s, cx| assert!(s.publish_gate(Resume::Run(1), cx)));
    let files = w
        .shell
        .read_with(w.cx, |s, _| s.publish_ask.as_ref().unwrap().files.join(" "));
    assert!(
        files.contains("near.txt") && files.contains("private.txt"),
        "{files}"
    );
    w.shell
        .update_in(w.cx, |s, window, cx| s.publish_cancel(window, cx));
    // Export says that a file is not there instead of packing it.
    let zip = dir.0.join("out.zip");
    crate::docops::preset_export_target(zip.clone());
    w.shell
        .update_in(w.cx, |s, window, cx| s.export_workflow(window, cx));
    assert!(!w.file_comes(&zip, 100));
    // With only files beside it, it is packed with them.
    let file = write(
        dir.0.join("theirs/whole.graft"),
        &graph("whole", json!({"n1": node("near.txt")})),
    );
    w.open_any(&file, |tabs| {
        tabs.iter().any(|t| t.1.as_deref() == Some(&file))
    });
    w.shell
        .update_in(w.cx, |s, window, cx| s.export_workflow(window, cx));
    assert!(w.file_comes(&zip, 400));
    let to = dir.0.join("unpacked");
    wait(w.engine.import_workflow(zip, Some(to.clone()))).unwrap();
    let inputs = std::fs::read_dir(to.join("inputs")).unwrap().flatten();
    let packed: Vec<PathBuf> = inputs.map(|e| e.path().join("near.txt")).collect();
    assert_eq!(packed.len(), 1);
    assert_eq!(std::fs::read_to_string(&packed[0]).unwrap(), "near");
}

#[gpui_kit::test]
fn a_folder_is_chosen_for_it_and_read_from_then_on(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-folder");
    let mut w = Window::start(&dir, cx);
    let pictures = dir.0.join("pictures");
    std::fs::create_dir_all(&pictures).unwrap();
    std::fs::write(pictures.join("a.png"), "a picture").unwrap();
    let text = pictures.to_str().unwrap();
    let nodes = json!({"n1": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"value": text}}}});
    let file = write(dir.0.join("theirs/file.graft"), &graph("folder", nodes));
    w.open_any(&file, |tabs| {
        tabs.iter().any(|t| t.1.as_deref() == Some(&file))
    });
    let inside = pictures.join("a.png");
    let read = inside.clone();
    w.canvas(|c, _| assert_eq!(c.readable_for_test(read), None));
    w.canvas(|c, cx| c.locate_for_test("n1", "folder", cx));
    w.cx.simulate_path_prompt_response(|asked| {
        assert!(asked.directories && !asked.files, "a folder is asked for");
        Some(vec![pictures.clone()])
    });
    for _ in 0..400 {
        w.cx.run_until_parked();
        if w.canvas(|c, _| c.readable_for_test(inside.clone()))
            .is_some()
        {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("it is not read after it was chosen");
}

#[gpui_kit::test]
fn a_workflow_moved_in_graft_reads_what_lay_beside_it(cx: &mut TestAppContext) {
    let dir = Dir::new("elsewhere-moved");
    let mut w = Window::start(&dir, cx);
    let file = write(
        dir.0.join("theirs/file.graft"),
        &graph(
            "moved",
            json!({"n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"file": {"value": {"path": "near.txt"}}}}}),
        ),
    );
    let near = file.with_file_name("near.txt");
    std::fs::write(&near, "near").unwrap();
    std::fs::create_dir_all(dir.0.join("flows")).unwrap();
    let to = graft_types::docfile::canonical(dir.0.join("flows")).join("file.graft");
    w.canvas(|c, cx| c.move_files(&file, &to, cx)).unwrap();
    for _ in 0..400 {
        w.cx.run_until_parked();
        if std::fs::read_to_string(&to).is_ok_and(|t| t.contains("theirs")) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    w.open_any(&to, |tabs| tabs.iter().any(|t| t.1.as_deref() == Some(&to)));
    w.canvas(|c, _| assert_eq!(c.readable_for_test(near.clone()), Some(near)));
}
