//! The activity look of nodes while a workflow runs and after it ran: what the view hands the
//! element each frame (`Activity`), and the view's side of it (revealing a node, naming the
//! running one, the failure issues the cards show). Painting is in `activity_paint`, the edge
//! indicator in `activity_edge`.

use gpui_kit::*;
use leaxer_graph::{Item, Scope, SelectOp};
use leaxer_types::NodeId;
use leaxer_tokens::activity::ActivityPhase;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use super::geometry;
use super::model::Issue;
use super::runinfo::Visual;
use super::view::CanvasView;

/// The nodes with something to show, by index in the view-model, for one run-log and graph generation.
#[derive(Default)]
pub struct Activity {
    pub nodes: HashMap<u32, Visual>,
    /// The node being executed now.
    pub active: Option<u32>,
}

impl Activity {
    pub fn running(&self) -> bool {
        self.nodes.values().any(|v| v.phase == ActivityPhase::Running)
    }
}

/// The node being executed, as the status bar and the queue name it.
#[derive(Clone, Debug)]
pub struct ActiveNode {
    pub path: String,
    pub title: SharedString,
}

impl CanvasView {
    /// The activity of the nodes in view (rebuilt only when a run event or the graph changed).
    pub(super) fn activity(&mut self) -> Rc<Activity> {
        let key = (self.runs.generation(), self.shared.generation.get(), self.editor.scope().is_root());
        if let Some((k, a)) = &self.activity_cache {
            if *k == key {
                return a.clone();
            }
        }
        let mut activity = Activity::default();
        // Node paths are the engine's; inside a subgraph they carry a prefix this view does not know.
        if key.2 {
            let graph = self.shared.graph.borrow();
            for (ix, node) in graph.nodes.iter().enumerate() {
                if let Some(v) = self.runs.visual(&node.id, node.call.is_some()) {
                    activity.nodes.insert(ix as u32, v);
                }
            }
            activity.active = self.runs.active().and_then(|path| graph.find(path.split('/').next().unwrap_or(path)));
        }
        let activity = Rc::new(activity);
        self.activity_cache = Some((key, activity.clone()));
        activity
    }

    /// The failures of the latest run as issues, merged into the validation issues the cards show
    /// (the message, the engine's one-click fix and "Show in log" come with the issue band).
    pub(super) fn issues_with_failures(&self) -> HashMap<String, Vec<Issue>> {
        let mut issues = self.issue_cache.1.clone();
        if !self.editor.scope().is_root() {
            return issues;
        }
        for (path, failure) in self.runs.failures() {
            let node = path.split('/').next().unwrap_or(path).to_owned();
            let list = issues.entry(node).or_default();
            list.insert(0, Issue { error: true, message: failure.message.clone(), port: None, fix: failure.fix.clone() });
        }
        issues
    }

    /// The title of the node an engine path names (a group for a node inside it), if this graph has it.
    pub fn run_node_title(&self, path: &str) -> Option<SharedString> {
        let graph = self.shared.graph.borrow();
        let ix = graph.find(path.split('/').next().unwrap_or(path))?;
        Some(graph.nodes[ix as usize].title.clone())
    }

    /// The node being executed now, if this graph has it.
    pub fn active_node(&self) -> Option<ActiveNode> {
        let path = self.runs.active()?;
        Some(ActiveNode { path: path.to_owned(), title: self.run_node_title(path).unwrap_or_else(|| path.to_owned().into()) })
    }

    /// Preview images the run log replaced: the element releases them from the GPU atlas.
    pub(super) fn take_retired_previews(&mut self) -> Vec<Arc<RenderImage>> {
        let retired = self.runs.take_retired();
        if self.options.probe && !retired.is_empty() {
            println!("preview images released {} (alive {})", retired.len(), self.runs.previews_alive());
        }
        retired
    }

    /// The nodes a run of this graph executes: every output node and everything upstream of one
    /// (muted and bypassed nodes do not run). The engine reports a node when it starts, so the
    /// canvas marks these as queued when the job starts.
    pub(super) fn pending_nodes(&self) -> Vec<String> {
        let graph = self.shared.graph.borrow();
        let mut seen = vec![false; graph.nodes.len()];
        let mut stack: Vec<u32> = (0..graph.nodes.len() as u32).filter(|i| graph.nodes[*i as usize].output && !graph.nodes[*i as usize].dimmed).collect();
        while let Some(n) = stack.pop() {
            if std::mem::replace(&mut seen[n as usize], true) {
                continue;
            }
            stack.extend(graph.wires.iter().filter(|w| w.to.0 == n).map(|w| w.from.0));
        }
        graph.nodes.iter().zip(&seen).filter(|(n, s)| **s && !n.dimmed && !super::project::is_fixed(&n.id)).map(|(n, _)| n.id.to_string()).collect()
    }

    /// Centre the view on a node (zooming in when it is too small to read) and select it.
    pub fn reveal_node(&mut self, path: &str, cx: &mut Context<Self>) {
        if !self.editor.scope().is_root() {
            return;
        }
        let ix = self.shared.graph.borrow().find(path.split('/').next().unwrap_or(path));
        let (Some(ix), Some(canvas)) = (ix, self.shared.bounds.get()) else { return };
        let r = geometry::node_bounds(&self.shared.graph.borrow().nodes[ix as usize]);
        self.viewport.center = r.center();
        self.viewport.zoom = self.viewport.zoom.max(leaxer_tokens::activity::REVEAL_MIN_ZOOM);
        // Zoom out again when the node would not fit the canvas.
        let fits = |z: f32| r.size.width * z <= f32::from(canvas.size.width) && r.size.height * z <= f32::from(canvas.size.height);
        while !fits(self.viewport.zoom) && self.viewport.zoom > leaxer_tokens::zoom::LOD_COMPACT {
            self.viewport.zoom *= 0.9;
        }
        let id = self.shared.graph.borrow().nodes[ix as usize].id.to_string();
        self.select(SelectOp::Set(vec![Item::Node(Scope::Root, NodeId::new(id.as_str()))]), cx);
    }
}
