//! The Workflows tree over real folders: what it lists, opening and closing folders, naming, moving, the search
//! and the opened folders.

use gpui_kit::{
    AppContext as _, Context, Entity, IntoElement, Render, TestAppContext, VisualTestContext,
    Window,
};
use std::path::{Path, PathBuf};

use super::WorkflowsPanel;
use super::panel::Pick;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};

/// A folder of its own for one test, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-tree-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a folder");
        Dir(graft_types::docfile::canonical(&dir))
    }

    /// A workflow file at a path below the folder.
    fn flow(&self, path: &str) -> PathBuf {
        let path = self.0.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("made");
        let name = graft_types::docfile::stem(&path).expect("a name");
        std::fs::write(&path, graft_graph::GraphDoc::new(&name).to_json_pretty()).expect("written");
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Root(Entity<WorkflowsPanel>);

impl Render for Root {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.0.clone()
    }
}

struct Tree<'a> {
    panel: Entity<WorkflowsPanel>,
    graph: Entity<CanvasView>,
    cx: &'a mut VisualTestContext,
}

impl<'a> Tree<'a> {
    /// The panel with `dir/flows` as the workflows folder.
    fn new(dir: &Dir, cx: &'a mut TestAppContext) -> Self {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
        });
        let (ui, own) = (dir.0.join("ui"), dir.0.join("flows"));
        let mut made = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
            let graph = cx.new(|cx| CanvasView::with_engine(CanvasOptions::default(), None, cx));
            let panel = cx.new(|cx| {
                let mut panel = WorkflowsPanel::new(bridge, graph.clone(), cx);
                panel.stand_in(ui, own, cx);
                panel
            });
            made = Some((panel.clone(), graph));
            let root = cx.new(|_| Root(panel));
            gpui_kit::component::Root::new(root, window, cx)
        });
        cx.run_until_parked();
        let (panel, graph) = made.expect("made");
        Self { panel, graph, cx }
    }

    fn act(
        &mut self,
        f: impl FnOnce(&mut WorkflowsPanel, &mut Window, &mut Context<WorkflowsPanel>),
    ) {
        self.panel.update_in(self.cx, f);
        self.cx.run_until_parked();
    }

    fn drawn(&mut self) -> Vec<String> {
        self.panel.read_with(self.cx, |p, _| p.drawn())
    }

    fn keys(&mut self, keys: &str) {
        for key in keys.split(' ') {
            let key = key.to_owned();
            self.act(move |p, window, cx| {
                p.key(&key, window, cx);
            });
        }
    }

    fn selected(&mut self) -> Option<Pick> {
        self.panel.read_with(self.cx, |p, _| p.selected.clone())
    }

    /// Types `name` in the open name field and presses Enter.
    fn name(&mut self, name: &str) {
        self.act(|p, window, cx| {
            let input = p
                .rename
                .as_ref()
                .expect("the name field is open")
                .input
                .clone();
            input.update(cx, |i, cx| i.set_value(name.to_owned(), window, cx));
            p.finish_rename(true, true, window, cx);
        });
    }

    fn said(&mut self) -> Option<String> {
        self.graph.read_with(self.cx, |g, _| g.notice_text())
    }
}

fn tree(path: &Path) -> Option<Pick> {
    Some(Pick::Tree(path.to_path_buf()))
}

#[gpui_kit::test]
fn an_empty_start_says_where_workflows_go(cx: &mut TestAppContext) {
    let dir = Dir::new("empty");
    let mut t = Tree::new(&dir, cx);
    assert_eq!(t.drawn(), ["v flows", "  Workflows you save appear here."]);
    assert!(!dir.0.join("flows").exists(), "it is not made by looking");
}

#[gpui_kit::test]
fn folders_open_and_close_and_only_workflows_show(cx: &mut TestAppContext) {
    let dir = Dir::new("folders");
    for path in [
        "flows/b.graft",
        "flows/A.graft.json",
        "flows/shots/day 1/one.graft",
        "flows/shots/two.graft",
    ] {
        dir.flow(path);
    }
    std::fs::write(dir.0.join("flows/picture.png"), "x").unwrap();
    std::fs::create_dir(dir.0.join("flows/.git")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.0.join("flows"), dir.0.join("flows/loop")).unwrap();
    let mut t = Tree::new(&dir, cx);
    assert_eq!(t.drawn(), ["v flows", "  > shots", "  A", "  b"]);
    // The keys of a file tree.
    t.keys("down down right");
    assert_eq!(
        t.drawn(),
        [
            "v flows",
            "  v shots",
            "    > day 1",
            "    two",
            "  A",
            "  b"
        ]
    );
    t.keys("right right right");
    assert_eq!(
        t.selected(),
        tree(&dir.0.join("flows/shots/day 1/one.graft"))
    );
    t.keys("left left");
    assert_eq!(
        t.drawn(),
        [
            "v flows",
            "  v shots",
            "    > day 1",
            "    two",
            "  A",
            "  b"
        ]
    );
    t.keys("left left");
    assert_eq!(t.drawn(), ["v flows", "  > shots", "  A", "  b"]);
    // What was open is open again in the next window.
    t.keys("right");
    let mut next = t.cx.cx.clone();
    let mut t = Tree::new(&dir, &mut next);
    assert_eq!(
        t.drawn(),
        [
            "v flows",
            "  v shots",
            "    > day 1",
            "    two",
            "  A",
            "  b"
        ]
    );
}

#[gpui_kit::test]
fn the_workflow_on_screen_is_shown_in_its_folder(cx: &mut TestAppContext) {
    let dir = Dir::new("current");
    let one = dir.flow("flows/shots/one.graft");
    let mut t = Tree::new(&dir, cx);
    let path = one.clone();
    t.act(move |p, _, cx| p.set_current(Some(path), cx));
    assert_eq!(t.drawn(), ["v flows", "  v shots", "    one"]);
    assert_eq!(t.selected(), tree(&one));
    t.act(|p, _, cx| p.set_current(None, cx));
    assert_eq!(
        t.drawn(),
        ["v flows", "  > shots"],
        "closed again: nobody opened it"
    );
}

#[gpui_kit::test]
fn files_and_folders_are_made_named_copied_and_moved(cx: &mut TestAppContext) {
    let dir = Dir::new("files");
    let poster = dir.flow("flows/poster.graft");
    let flows = dir.0.join("flows");
    let mut t = Tree::new(&dir, cx);
    let into = flows.clone();
    t.act(move |p, window, cx| p.new_folder(&into, window, cx));
    t.name("client a");
    assert_eq!(t.drawn(), ["v flows", "  > client a", "  poster"]);
    assert_eq!(t.selected(), tree(&flows.join("client a")));

    // A name that is there is refused, and the field stays open.
    let copied = poster.clone();
    t.act(move |p, _, cx| p.duplicate(&copied, cx));
    t.keys("f2");
    t.name("poster");
    assert!(
        t.said().is_some_and(|s| s.contains("is there already")),
        "{:?}",
        t.said()
    );
    t.name("a/b");
    assert!(
        t.said().is_some_and(|s| s.contains("cannot hold")),
        "{:?}",
        t.said()
    );
    t.name("flyer");
    assert_eq!(
        t.drawn(),
        ["v flows", "  > client a", "  flyer", "  poster"]
    );

    // Dropped on a folder; the open workflow goes along.
    let opened = poster.clone();
    t.graph
        .update(t.cx, |g, cx| g.open_workflow_path(opened, cx));
    let (to, from) = (flows.join("client a"), poster.clone());
    t.act(move |p, _, cx| p.drop_into(&to, &from, cx));
    assert_eq!(
        t.drawn(),
        ["v flows", "  v client a", "    poster", "  flyer"]
    );
    let path = t.graph.read_with(t.cx, |g, _| g.current_file().0);
    assert_eq!(path, Some(flows.join("client a").join("poster.graft")));
    // A folder with all in it, open as it was.
    t.keys("left f2");
    t.name("client b");
    assert_eq!(
        t.drawn(),
        ["v flows", "  v client b", "    poster", "  flyer"]
    );
    let path = t.graph.read_with(t.cx, |g, _| g.current_file().0);
    assert_eq!(path, Some(flows.join("client b").join("poster.graft")));
}

#[gpui_kit::test]
fn a_search_looks_into_closed_folders(cx: &mut TestAppContext) {
    let dir = Dir::new("search");
    for path in [
        "flows/poster.graft",
        "flows/shots/day 1/poster wide.graft",
        "flows/shots/clip.graft",
    ] {
        dir.flow(path);
    }
    let mut t = Tree::new(&dir, cx);
    t.act(|p, _, cx| p.set_query("Poster", cx));
    let wide = Path::new("flows")
        .join("shots")
        .join("day 1")
        .display()
        .to_string();
    assert_eq!(
        t.drawn(),
        ["poster (flows)".to_owned(), format!("poster wide ({wide})")]
    );
    t.act(|p, _, cx| p.set_query("shots clip", cx));
    assert_eq!(t.drawn().len(), 1, "a folder's name counts too");
    t.act(|p, _, cx| p.set_query("", cx));
    assert_eq!(t.drawn(), ["v flows", "  > shots", "  poster"]);
}

#[gpui_kit::test]
fn opened_folders_join_the_tree_and_removing_one_deletes_nothing(cx: &mut TestAppContext) {
    let dir = Dir::new("opened");
    let file = dir.flow("client/a.graft");
    let client = dir.0.join("client");
    let mut t = Tree::new(&dir, cx);
    let add = client.clone();
    t.act(move |p, _, cx| p.open_folder(&add, cx));
    let both = [
        "v flows",
        "  Workflows you save appear here.",
        "v client",
        "  a",
    ];
    assert_eq!(t.drawn(), both);
    // The folder keeps the outputs of its workflows, or not.
    for on in [true, false] {
        let root = client.clone();
        t.act(move |p, _, cx| p.keep_outputs(&root, on, cx));
        let outputs = graft_core::project::outputs_dir(&client);
        assert_eq!(outputs, on.then(|| client.join("outputs")));
    }
    let gone = client.clone();
    t.act(move |p, _, cx| p.forget_folder(&gone, cx));
    assert_eq!(t.drawn(), both[..2]);
    assert!(file.is_file());
}
