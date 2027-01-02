//! The activity look of nodes while a workflow runs and after it ran: what the view hands the
//! element each frame (`Activity`), and the view's side of it (revealing a node, naming the
//! running one, the failure issues the cards show). Painting is in `activity_paint`, the edge
//! indicator in `activity_edge`, the engine's node paths against the document in `runpaths`.
//!
//! Every workflow has its own run log; the canvas reads the one of the workflow on screen. The nodes
//! of a group scope run under the call chain's path (`group/inner`), so each scope maps its nodes
//! through the prefixes of the groups that contain it.

use gpui_kit::*;
use graft_types::{NodeId, NodeSpec, Type, TypeExpr, Writes};
use graft_tokens::activity::ActivityPhase;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use super::model::Issue;
use super::runinfo::Visual;
use super::runpaths;
use super::view::CanvasView;

/// The nodes with something to show, by index in the view-model, for one run-log and graph generation.
#[derive(Default)]
pub struct Activity {
    pub nodes: HashMap<u32, Visual>,
    /// The node being executed now (a group while a node inside it runs).
    pub active: Option<u32>,
}

impl Activity {
    pub fn is_running(&self, node: u32) -> bool {
        self.nodes.get(&node).is_some_and(|v| v.phase == ActivityPhase::Running)
    }

    pub fn running(&self) -> impl Iterator<Item = u32> {
        self.nodes.iter().filter(|(_, v)| v.phase == ActivityPhase::Running).map(|(ix, _)| *ix)
    }
}

pub(super) fn join(prefix: &str, id: &str) -> String {
    if prefix.is_empty() { id.to_owned() } else { format!("{prefix}/{id}") }
}

/// An output node that puts pictures into the user's folder: what a preview shows is not listed in Outputs.
fn saves_pictures(spec: &NodeSpec) -> bool {
    fn picture(ty: &Type) -> bool {
        match ty {
            Type::Image | Type::Mask => true,
            Type::List(of) => picture(of),
            Type::File(mime) => mime.as_str().starts_with("image/"),
            _ => false,
        }
    }
    let takes = |ty: &TypeExpr| matches!(ty, TypeExpr::Concrete(ty) if picture(ty));
    spec.output_node && spec.writes != Some(Writes::Session) && spec.inputs.iter().any(|port| takes(&port.ty))
}

impl CanvasView {
    /// The engine path prefixes the nodes of the scope on screen run under.
    pub(super) fn run_prefixes(&self) -> Vec<String> {
        runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope())
    }

    /// The activity of the nodes in view (rebuilt only when a run event, the graph or the scope changed).
    pub(super) fn activity(&mut self) -> Rc<Activity> {
        let key = (self.runs.generation(), self.shared.generation.get(), self.editor.scope().clone());
        if let Some((k, a)) = &self.activity_cache
            && *k == key {
                return a.clone();
            }
        let prefixes = self.run_prefixes();
        let mut activity = Activity::default();
        {
            let graph = self.shared.graph.borrow();
            for (ix, node) in graph.nodes.iter().enumerate().filter(|(_, n)| !super::project::is_fixed(&n.id)) {
                let paths: Vec<String> = prefixes.iter().map(|p| join(p, &node.id)).collect();
                if let Some(v) = self.runs.visual_any(&paths, node.call.is_some()) {
                    activity.nodes.insert(ix as u32, v);
                }
            }
            activity.active = self
                .runs
                .active()
                .and_then(|path| runpaths::locate(&prefixes, graph.nodes.iter().map(|n| &*n.id), path))
                .and_then(|id| graph.find(id));
        }
        let activity = Rc::new(activity);
        self.activity_cache = Some((key, activity.clone()));
        activity
    }

    /// A node without a media slot that has a run preview (the Sampler's live and final latent) shows it in its
    /// card under the rows, at the card's width; the node grows by it and pushes the nodes under it clear.
    pub(super) fn sync_previews(&mut self) {
        let activity = self.activity();
        let graph = self.shared.graph.clone();
        let mut graph = graph.borrow_mut();
        let mut changed = false;
        for (ix, node) in graph.nodes.iter_mut().enumerate().filter(|(_, n)| n.media.is_none()) {
            let want = activity.nodes.get(&(ix as u32)).and_then(|v| v.preview.as_ref()).map_or(0.0, |p| super::geometry::preview_height(node, p.width, p.height));
            if (node.preview - want).abs() > 0.5 {
                node.preview = want;
                super::rows::relayout(node);
                changed = true;
            }
        }
        if !changed {
            return;
        }
        if !matches!(self.gesture, super::gesture::Gesture::Move(_) | super::gesture::Gesture::Resize(_)) {
            super::clearance::keep_clear(&mut graph);
        }
        drop(graph);
        self.reindex();
    }

    /// The failures and warnings of the latest run as issues, merged into the validation issues the cards show
    /// (compactly: a slim title accent, the message and the one-click fix in the hover card, the fix in the node menu too).
    pub(super) fn issues_with_failures(&self) -> HashMap<String, Vec<Issue>> {
        let mut issues = self.issue_cache.1.clone();
        for (node, list) in self.files.issues() {
            issues.entry(node.clone()).or_default().extend(list.iter().cloned());
        }
        let prefixes = self.run_prefixes();
        let ids: Vec<String> = self.shared.graph.borrow().nodes.iter().map(|n| n.id.to_string()).collect();
        for (path, failure) in self.runs.failures() {
            let Some(node) = runpaths::locate(&prefixes, ids.iter().map(String::as_str), path) else { continue };
            let list = issues.entry(node.to_owned()).or_default();
            list.insert(0, Issue { error: true, message: failure.message.clone(), port: None, fix: failure.fix.clone(), kind: super::model::IssueKind::Runtime, locate: None, download: None, install: false });
        }
        for (path, told) in self.runs.warnings() {
            let Some(node) = runpaths::locate(&prefixes, ids.iter().map(String::as_str), path) else { continue };
            let list = issues.entry(node.to_owned()).or_default();
            list.extend(told.iter().map(|m| Issue { error: false, message: m.clone(), port: None, fix: None, kind: super::model::IssueKind::Warned, locate: None, download: None, install: false }));
        }
        issues
    }

    /// Random seed fields show the seed their node's last run used; the document keeps its own value.
    pub(super) fn show_run_seeds(&self, graph: &mut super::model::CanvasGraph) {
        use super::model::{SEED_MAX, SeedMode, Value, WidgetKind};
        let prefixes = self.run_prefixes();
        for node in &mut graph.nodes {
            let paths: Vec<String> = prefixes.iter().map(|p| join(p, &node.id)).collect();
            let Some(seed) = self.runs.get_any(&paths).and_then(|r| r.seed) else { continue };
            for row in node.inputs.iter_mut().filter(|r| matches!(r.widget, Some(WidgetKind::Seed)) && r.seed_mode == SeedMode::Random && !r.linked) {
                row.value = Value::Int(seed.min(SEED_MAX as u64) as i64);
            }
        }
    }

    /// The run records of the node `id` of the scope on screen (under every path it can have).
    pub(super) fn node_run(&self, id: &str) -> Option<super::runinfo::NodeRun> {
        let paths: Vec<String> = self.run_prefixes().iter().map(|p| join(p, id)).collect();
        self.runs.get_any(&paths).cloned()
    }

    /// The title of the node `path` of job `job`, in the workflow that job runs.
    pub fn job_node_title(&self, job: &graft_engine::JobId, path: &str) -> Option<SharedString> {
        let live = match self.owners.owner(job).and_then(|uid| self.doc_of(uid)) {
            Some(doc) => runpaths::title_of(&doc, self.editor.catalog(), path).map(Into::into),
            // A job another client started (MCP) has no owner: the first open workflow that has the node.
            None => self.open_docs().find_map(|doc| runpaths::title_of(&doc, self.editor.catalog(), path)).map(Into::into),
        };
        // A node deleted after the run keeps the name the Queue showed for it.
        self.owners.title(job, path, live)
    }

    /// Whether the workflow job `job` runs saves pictures: an output node that runs takes one.
    pub fn job_saves_pictures(&self, job: &graft_engine::JobId) -> bool {
        let Some(doc) = self.tab_of_job(job).and_then(|uid| self.doc_of(uid)) else { return false };
        let catalog = self.editor.catalog();
        runpaths::pending_paths(&doc, catalog).iter().any(|path| {
            let node = runpaths::resolve(&doc, path).map(|(_, _, node)| node);
            node.and_then(|n| catalog.resolve(&n.ty)).is_some_and(|spec| saves_pictures(&spec))
        })
    }

    /// Preview images the run logs replaced or dropped: the element releases them from the GPU atlas.
    pub(super) fn take_retired_previews(&mut self) -> Vec<Arc<RenderImage>> {
        let mut retired = self.runs.take_retired();
        retired.append(&mut self.parked_retired);
        #[cfg(feature = "dev")]
        if self.options.harness.probe && !retired.is_empty() {
            self.harness.released += retired.len();
            println!("preview images to release {} (queued so far {}, held by run logs {})", retired.len(), self.harness.released, self.alive_previews());
        }
        retired
    }

    /// Preview images the workflows hold now (the atlas should hold no more than these).
    #[cfg(feature = "dev")]
    pub fn alive_previews(&self) -> usize {
        self.runs.previews_alive() + self.flows_previews()
    }

    /// Centre the view on a node of the workflow on screen and select it. A node inside a group
    /// opens the group's scope first; the view zooms in to at least a readable level.
    pub fn reveal_node(&mut self, path: &str, cx: &mut Context<Self>) {
        let Some((scope, id, _)) = runpaths::resolve(&self.editor.doc(), path).map(|(s, i, n)| (s, i, n.ty.clone())) else { return };
        if self.editor.scope() != &scope {
            self.cancel_gesture(cx);
            self.editor.open_scope(scope);
            self.refresh(cx);
        }
        self.show_node(&NodeId::new(id.as_str()), cx);
    }

    /// Show the node `path` of job `job`: switches to the workflow the job runs (or ran) when it is another tab.
    /// Of a job of an earlier session only the nodes are known: the first open workflow that has the node shows it.
    pub fn reveal_job_node(&mut self, job: &graft_engine::JobId, path: &str, cx: &mut Context<Self>) {
        let has = |uid: &u64| self.doc_of(*uid).is_some_and(|doc| runpaths::resolve(&doc, path).is_some());
        let uid = self.owners.ran_in(job).filter(has).or_else(|| self.open_uids().find(has));
        let Some(tab) = uid.and_then(|uid| self.tab_of(uid)) else {
            self.notice("The workflow with that node is not open.");
            cx.notify();
            return;
        };
        self.activate_workflow(tab, cx);
        self.reveal_node(path, cx);
    }
}

#[cfg(test)]
mod tests {
    use super::{NodeSpec, saves_pictures};
    use serde_json::json;

    #[test]
    fn only_a_node_that_saves_pictures_promises_one() {
        let node = |output: bool, writes: &str, ty: &str| -> NodeSpec {
            let spec = json!({"id": "N", "version": "1.0", "title": "", "category": "t", "implementations": [], "output_node": output, "writes": writes,
                "inputs": [{"name": "name", "ty": "String"}, {"name": "in", "ty": ty}]});
            serde_json::from_value(spec).expect("a node")
        };
        for ty in ["Image", "Mask", "List<Image>", "File<image/svg+xml>"] {
            assert!(saves_pictures(&node(true, "user", ty)), "{ty}");
        }
        for ty in ["String", "Audio", "Video", "File<text/plain>"] {
            assert!(!saves_pictures(&node(true, "user", ty)), "{ty}");
        }
        assert!(!saves_pictures(&node(true, "session", "Image")), "a preview");
        assert!(!saves_pictures(&node(false, "user", "Image")), "no output");
    }
}
