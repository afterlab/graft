//! A canvas in a test window, driven with the pointer as a person would.

use super::geometry;
use super::model::{Side, Socket};
use super::view::{CanvasOptions, CanvasView};
use super::viewport::Viewport;
use crate::editor::Catalog;
use gpui_kit::component::Root;
use gpui_kit::{App, AppContext as _, Context, Entity, Modifiers, MouseButton, Pixels, Point, TestAppContext, VisualTestContext, Window, point, px, size};
use graft_graph::GraphDoc;
use std::sync::Arc;

pub(super) struct Stage<'a> {
    pub view: Entity<CanvasView>,
    pub cx: &'a mut VisualTestContext,
}

impl<'a> Stage<'a> {
    pub fn open(doc: GraphDoc, catalog: Option<Arc<Catalog>>, cx: &'a mut TestAppContext) -> Self {
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
        });
        let mut view = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let canvas = cx.new(|cx| CanvasView::with_engine(CanvasOptions::default(), None, cx));
            view = Some(canvas.clone());
            Root::new(cx.new(|_| crate::dialog::Under(canvas.into())), window, cx)
        });
        cx.simulate_resize(size(px(1600.0), px(1000.0)));
        let mut stage = Stage { view: view.unwrap(), cx };
        stage.view.update(stage.cx, |v, cx| {
            if let Some(catalog) = catalog {
                v.editor.set_catalog(catalog);
            }
            v.open_workflow(doc, None, cx);
            v.settings.show_grid = false;
            v.settings.minimap = false;
        });
        stage.settle();
        stage
    }

    pub fn settle(&mut self) {
        self.view.update(self.cx, |_, cx| cx.notify());
        self.cx.run_until_parked();
    }

    /// The view with its centre at graph point `center`.
    pub fn look(&mut self, center: [f32; 2], zoom: f32) {
        self.view.update(self.cx, |v, _| {
            v.pending_fit = false;
            v.auto_fit = None;
            v.viewport = Viewport { center: point(center[0], center[1]), zoom };
        });
        self.settle();
    }

    pub fn act<R>(&mut self, f: impl FnOnce(&mut CanvasView, &mut Window, &mut Context<CanvasView>) -> R) -> R {
        let out = self.view.update_in(self.cx, f);
        self.settle();
        out
    }

    pub fn doc(&self) -> GraphDoc {
        self.view.read_with(self.cx, |v, _| (*v.editor.doc()).clone())
    }

    /// The row `name` on one side of card `node`.
    #[track_caller]
    pub fn row(&self, node: &str, side: Side, name: &str) -> Socket {
        self.view.read_with(self.cx, |v, _| {
            let graph = v.shared.graph.borrow();
            let ix = graph.find(node).unwrap_or_else(|| panic!("no card {node}"));
            let rows: Vec<_> = graph.nodes[ix as usize].ports().filter(|(s, ..)| *s == side).map(|(_, i, p)| (i, p.name.to_string())).collect();
            let at = rows.iter().find(|(_, n)| n == name).unwrap_or_else(|| panic!("no row {name} on {node}: {rows:?}")).0;
            Socket { node: ix, side, index: at as u16 }
        })
    }

    /// The names of the rows on one side of card `node`.
    pub fn rows(&self, node: &str, side: Side) -> Vec<String> {
        self.view.read_with(self.cx, |v, _| {
            let graph = v.shared.graph.borrow();
            graph.nodes[graph.find(node).unwrap() as usize].ports().filter(|(s, ..)| *s == side).map(|(.., p)| p.name.to_string()).collect()
        })
    }

    fn screen(&self, f: impl Fn(&super::model::CanvasNode) -> Point<f32>, node: u32) -> Point<Pixels> {
        self.view.read_with(self.cx, |v, _| {
            let graph = v.shared.graph.borrow();
            v.viewport.to_screen(f(&graph.nodes[node as usize]), v.shared.bounds.get().unwrap())
        })
    }

    /// Where the dot of a socket is on screen.
    pub fn dot(&self, s: Socket) -> Point<Pixels> {
        self.screen(|n| geometry::socket_anchor(n, s.side, s.index as usize), s.node)
    }

    /// Moves the view so a row is in its middle (a tall card's lower rows can be out of view).
    pub fn show(&mut self, s: Socket) {
        let at = self.view.read_with(self.cx, |v, _| {
            let graph = v.shared.graph.borrow();
            geometry::row_rect(&graph.nodes[s.node as usize], s.side, s.index as usize).map(|r| r.center())
        });
        if let Some(at) = at {
            let zoom = self.view.read_with(self.cx, |v, _| v.viewport.zoom);
            self.look([at.x, at.y], zoom);
        }
    }

    /// The middle of a row's label line.
    pub fn line(&self, s: Socket) -> Point<Pixels> {
        self.screen(|n| geometry::row_rect(n, s.side, s.index as usize).unwrap().center(), s.node)
    }

    /// The remove button of a row.
    pub fn cross(&self, s: Socket) -> Point<Pixels> {
        self.screen(|n| geometry::remove_rect(n, s.side, s.index as usize).expect("a remove button").center(), s.node)
    }

    pub fn hover(&mut self, at: Point<Pixels>) {
        self.cx.simulate_mouse_move(at, None, Modifiers::default());
        self.settle();
    }

    pub fn click(&mut self, at: Point<Pixels>) {
        self.hover(at);
        self.cx.simulate_mouse_down(at, MouseButton::Left, Modifiers::default());
        self.cx.simulate_mouse_up(at, MouseButton::Left, Modifiers::default());
        self.settle();
    }

    pub fn drag(&mut self, from: Point<Pixels>, to: Point<Pixels>) {
        self.hover(from);
        self.cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
        for i in 1..=6 {
            let t = i as f32 / 6.0;
            let at = point(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t);
            self.cx.simulate_mouse_move(at, Some(MouseButton::Left), Modifiers::default());
            self.cx.run_until_parked();
        }
        self.cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
        self.settle();
    }

    pub fn undo(&mut self) {
        self.act(|v, _, cx| v.undo(cx));
    }

    pub fn redo(&mut self) {
        self.act(|v, _, cx| v.redo(cx));
    }
}

/// What a test of the whole window does with its canvas.
impl CanvasView {
    /// Puts the cursor into the first field on screen (as a click on it does); false without one.
    pub(crate) fn focus_a_field(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let rows: Vec<_> = {
            let graph = self.shared.graph.borrow();
            let nodes = graph.nodes.iter().enumerate();
            nodes.flat_map(|(n, node)| (0..node.inputs.len()).map(move |i| (n as u32, i as u16))).collect()
        };
        rows.into_iter().any(|key| {
            self.widgets.focus(key, window, cx);
            self.widgets.focused_key(window, cx).is_some()
        })
    }

    /// The node in the middle, close enough for its controls, with the cursor in its text `port`.
    pub(crate) fn write_in(&mut self, node: &str, port: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        self.show_text(node, port, 1.0);
        let key = self.text_key(node, port);
        self.widgets.focus(key, window, cx);
        cx.notify();
        self.widgets.focused_key(window, cx) == Some(key)
    }

    pub(crate) fn text_key(&self, node: &str, port: &str) -> super::controls::Key {
        let graph = self.shared.graph.borrow();
        let ix = graph.find(node).expect("the node");
        let row = graph.nodes[ix as usize].inputs.iter().position(|r| r.port.name.as_ref() == port).expect("the input");
        (ix, row as u16)
    }

    /// The text in the middle, at this zoom.
    pub(crate) fn show_text(&mut self, node: &str, port: &str, zoom: f32) {
        let key = self.text_key(node, port);
        let at = super::geometry::control_rect(&self.shared.graph.borrow().nodes[key.0 as usize], key.1 as usize);
        self.viewport.zoom = zoom;
        self.viewport.center = at.center();
        self.pending_fit = false;
    }

    /// The larger editor on the field with the cursor.
    pub(crate) fn enlarge(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.open_large_prompt(None, window, cx);
    }

    /// A node that takes a whole asset, wired to the Asset node `from` when that names one.
    pub(crate) fn reference_for_test(&mut self, from: &str, cx: &mut Context<Self>) -> String {
        use graft_graph::{EditOp, Input};
        use graft_types::{NodeId, OutPortRef, PortName};
        let id = NodeId::new("n_takes");
        let from = OutPortRef { node: NodeId::new(from), port: PortName::new("asset") };
        let wired = (!from.node.as_str().is_empty()).then(|| (PortName::new("asset"), Input::Link { from }));
        let add = EditOp::AddNode {
            scope: graft_graph::Scope::Root,
            id: Some(id.clone()),
            ty: "graft.core@1.0/MiniMaxH3AssetReference".parse().expect("a type"),
            inputs: wired.into_iter().collect(),
            pos: Some([0.0, -600.0]),
            title: None,
            props: Default::default(),
        };
        self.transact(graft_graph::Transaction { ops: vec![add], ..Default::default() }, cx).expect("the node");
        id.to_string()
    }

    /// The asset for the first input of a node that takes one, as its picker gives it.
    pub(crate) fn give_for_test(&mut self, node: &str, asset: &graft_types::AssetId, cx: &mut Context<Self>) {
        let target = super::events::InputTarget { node: node.to_owned().into(), port: "asset".into() };
        self.give_asset(&target, asset, cx);
    }

    /// Takes the nodes away that load a file.
    pub(crate) fn drop_loaders_for_test(&mut self, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let loads = |n: &graft_graph::Node| n.inputs.contains_key(&graft_types::PortName::new("file")) && n.ty.to_string().contains("/Load") && !n.ty.to_string().contains("Encoder");
        let gone = doc.nodes.iter().filter(|(_, n)| loads(n)).map(|(id, _)| id.clone());
        let ops = vec![graft_graph::EditOp::RemoveNodes { scope: graft_graph::Scope::Root, ids: gone.collect(), reconnect: false }];
        self.transact(graft_graph::Transaction { ops, ..Default::default() }, cx);
    }

    /// Looks at the names again, as after a change of the library.
    pub(crate) fn ask_again(&mut self, cx: &mut Context<Self>) {
        self.named = Default::default();
        self.ask_names(cx);
    }

    /// Everything the canvas knows about the workflow on screen.
    pub(crate) fn projected(&self) -> String {
        format!("{:#?}", self.shared.graph.borrow().nodes)
    }

    /// Looks at the whole workflow anew.
    pub(crate) fn project_anew(&mut self, cx: &mut Context<Self>) {
        self.refresh(cx);
    }

    /// The text as the field with the cursor holds it, and whether an input method is at work in it.
    pub(crate) fn field_for_test(&self, window: &Window, cx: &App) -> (String, bool) {
        let key = self.widgets.focused_key(window, cx).expect("a field has the cursor");
        let Some(super::controls::WidgetState::Area(s)) = self.widgets.state(key) else { panic!("the field holds no text") };
        let s = s.read(cx);
        (s.value().to_string(), s.is_composing())
    }

    /// What an input method writes into the field with the cursor: letters that may still change, or the final ones.
    pub(crate) fn compose_for_test(&mut self, text: &str, done: bool, window: &mut Window, cx: &mut Context<Self>) {
        use gpui_kit::EntityInputHandler as _;
        let key = self.widgets.focused_key(window, cx).expect("a field has the cursor");
        let Some(super::controls::WidgetState::Area(s)) = self.widgets.state(key) else { panic!("the field holds no text") };
        s.update(cx, |s, cx| match done {
            true => s.replace_text_in_range(None, text, window, cx),
            false => s.replace_and_mark_text_in_range(None, text, None, window, cx),
        });
    }

    /// The outputs of a node by their names, the inputs it shows, its title, and the lines under wired inputs.
    pub(crate) fn card_of(&self, node: &str) -> (Vec<String>, Vec<String>, String, Vec<String>) {
        let graph = self.shared.graph.borrow();
        let node = &graph.nodes[graph.find(node).expect("the node") as usize];
        let outputs = node.outputs.iter().map(|p| p.label.to_string()).collect();
        let inputs = node.inputs.iter().map(|r| r.port.name.to_string()).collect();
        let notes = node.inputs.iter().filter_map(|r| r.note.as_ref().map(ToString::to_string)).collect();
        (outputs, inputs, node.title.to_string(), notes)
    }

    /// What stands under a text about its names.
    pub(crate) fn chips_of(&self, node: &str, port: &str) -> Option<std::rc::Rc<super::names::Names>> {
        let key = self.text_key(node, port);
        self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].named.clone()
    }

    /// Types a whole text into the field that has the cursor; no frame is drawn in between.
    pub(crate) fn type_for_test(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        let key = self.widgets.focused_key(window, cx).expect("a field has the cursor");
        match self.widgets.state(key) {
            Some(super::controls::WidgetState::Area(s)) => s.update(cx, |s, cx| {
                s.set_value(text.to_owned(), window, cx);
                cx.emit(gpui_kit::component::input::InputEvent::Change);
            }),
            Some(super::controls::WidgetState::Input(s)) => s.update(cx, |s, cx| {
                s.set_value(text.to_owned(), window, cx);
                cx.emit(gpui_kit::component::input::InputEvent::Change);
            }),
            _ => panic!("the field holds no text"),
        }
    }

    /// The workflow on screen.
    pub(crate) fn shown_doc(&self) -> Arc<GraphDoc> {
        self.editor.doc()
    }

    /// Adds a text node to the workflow on screen.
    pub(crate) fn add_a_text_for_test(&mut self, cx: &mut Context<Self>) {
        let op = graft_graph::EditOp::AddNode {
            scope: graft_graph::Scope::Root,
            id: None,
            ty: "graft.std@1.0/String".parse().expect("a type"),
            inputs: Default::default(),
            pos: None,
            title: None,
            props: Default::default(),
        };
        let tx = graft_graph::Transaction { ops: vec![op], label: None, coalesce: None };
        self.apply_to(self.editor.uid(), tx, cx).expect("an edit");
    }

    pub(crate) fn nodes_for_test(&self, uid: u64) -> usize {
        self.doc_of(uid).map_or(0, |d| d.nodes.len())
    }

    pub(crate) fn notice_for_test(&self) -> Option<String> {
        self.notice.as_ref().map(|n| n.to_string())
    }

    /// Where the view is, and a way to put it elsewhere.
    pub(crate) fn view_for_test(&mut self, to: Option<[f32; 2]>) -> [f32; 2] {
        if let Some([x, y]) = to {
            self.viewport.center = gpui_kit::point(x, y);
        }
        [self.viewport.center.x, self.viewport.center.y]
    }

    pub(crate) fn show_for_test(&mut self, scope: graft_graph::Scope, cx: &mut Context<Self>) {
        self.show_scope(scope, cx);
    }
}
