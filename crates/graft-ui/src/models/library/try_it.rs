//! Try it: what is missing is downloaded the usual way, then the workflow of the card's own picture opens in a new tab with
//! those files in it. A model without a shot of its own opens its template.

use gpui_kit::*;
use graft_core::{
    CardModel, CardVersionInfo, DownloadRequest, DownloadWhat, GraphSource, PrepareRequest,
    PrepareState,
};
use graft_graph::{GraphDoc, Origin};
use std::{collections::BTreeSet, sync::Arc};

use super::catalog::{Entry, Opens};
use crate::actions::OpenPrepared;
use crate::bridge::Severity;
use crate::models::downloads;
use crate::shell::Shell;

/// The button of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Press {
    /// Everything is here.
    Open,
    Try,
    /// No workflow takes it: its files alone.
    Download,
}

impl Press {
    pub fn of(e: &Entry, version: &CardVersionInfo) -> Option<Self> {
        let here = version.download_bytes == 0 || is_ready(e, version);
        match (e.opens(version).is_some(), here) {
            (true, true) => Some(Self::Open),
            (true, false) => Some(Self::Try),
            (false, true) => None,
            (false, false) => Some(Self::Download),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Try => "Try it",
            Self::Download => "Download",
        }
    }
}

/// The recommended version runs with a file of the user's own.
fn is_ready(e: &Entry, version: &CardVersionInfo) -> bool {
    std::ptr::eq(e.best(), version) && e.is_ready()
}

fn document(opens: &Opens) -> Option<GraphDoc> {
    let template = |name: &str| {
        let all = graft_core::templates::templates();
        Some(all.iter().find(|t| t.name == name)?.new_document())
    };
    match opens {
        Opens::Shot(art) => art.new_document(),
        Opens::Template(name) => template(name),
    }
}

/// The title of what opens.
pub(crate) fn title(opens: &Opens) -> Option<String> {
    match opens {
        Opens::Shot(art) if !art.title.is_empty() => Some(art.title.clone()),
        opens => Some(document(opens)?.meta.title),
    }
}

/// The button of version `at` was pressed.
pub(crate) fn start(e: &Arc<Entry>, at: usize, window: &mut Window, cx: &mut App) {
    let Some(version) = e.info.versions.get(at) else {
        return;
    };
    let opens = e.opens(version);
    match (Press::of(e, version), &opens) {
        (Some(Press::Download), _) => files(e, version, window, cx),
        (Some(_), Some(opens)) => open(e, version, opens, window, cx),
        _ => {}
    }
}

/// A template of the page's list, with version `at`.
pub(crate) fn template(e: &Arc<Entry>, at: usize, name: String, window: &mut Window, cx: &mut App) {
    if let Some(version) = e.info.versions.get(at) {
        open(e, version, &Opens::Template(name), window, cx);
    }
}

fn open(e: &Entry, version: &CardVersionInfo, opens: &Opens, window: &mut Window, cx: &mut App) {
    match request(e, version, opens) {
        Some(req) => downloads::prepare(req, e.info.title.clone(), window, cx),
        None => downloads::say(
            format!("The workflow of {} cannot be read.", e.info.title),
            cx,
        ),
    }
}

/// What Try it asks for: the workflow with this version's files, and Python for it.
pub(super) fn request(
    e: &Entry,
    version: &CardVersionInfo,
    opens: &Opens,
) -> Option<PrepareRequest> {
    let graph = document(opens)?;
    // With a file of the user's own the version's does not have to come.
    let instead = match is_ready(e, version) && !version.installed {
        true => Vec::new(),
        false => (version.models.iter())
            .map(|m| (m.plugin.clone(), m.model.clone()))
            .collect(),
    };
    Some(PrepareRequest {
        source: GraphSource::Graph { graph },
        origin: Origin::Ui,
        skip: Vec::new(),
        instead,
        then_run: false,
        turn: None,
        approvals: Vec::new(),
        asked: true,
        card: Some(e.key.to_string()),
    })
}

/// The files of a version, as one download.
fn files(e: &Entry, version: &CardVersionInfo, window: &mut Window, cx: &mut App) {
    let what = version.models.iter().chain(&version.parts);
    let what: Vec<DownloadWhat> = what
        .filter(|m| m.installed.is_none())
        .map(declared)
        .collect();
    download(e.info.title.clone(), e.key.to_string(), what, window, cx);
}

fn declared(m: &CardModel) -> DownloadWhat {
    DownloadWhat::Declared {
        plugin: m.plugin.clone(),
        model: m.model.clone(),
    }
}

/// One of the files that work well with a model.
pub(crate) fn add(e: &Entry, m: &CardModel, window: &mut Window, cx: &mut App) {
    let what = vec![declared(m)];
    download(m.title.clone(), e.key.to_string(), what, window, cx);
}

fn download(
    title: String,
    card: String,
    what: Vec<DownloadWhat>,
    window: &mut Window,
    cx: &mut App,
) {
    let Some(first) = what.first().cloned() else {
        return;
    };
    let req = DownloadRequest {
        what,
        card: Some(card),
        ..DownloadRequest::new(title, first)
    };
    downloads::download(req, window, cx);
}

/// What was asked for in this session and is not open yet.
#[derive(Default)]
struct Asked(BTreeSet<String>);

impl Global for Asked {}

/// A preparation of the library began.
pub(crate) fn asked(id: &str, cx: &mut App) {
    cx.default_global::<Asked>().0.insert(id.to_owned());
}

/// The workflow of a finished preparation, its files filled in; none for models alone.
fn workflow(id: &str, cx: &App) -> Option<GraphDoc> {
    downloads::engine(cx)?.prepared_workflow(id)
}

impl Shell {
    /// The workflow of a finished preparation: its tab when it is open still, else a new one.
    pub(crate) fn open_prepared(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(uid) = self.prepared_tab(id, cx) {
            return self.show_workflow(uid, window, cx);
        }
        if let Some(graph) = workflow(id, cx) {
            self.focus_canvas(window, cx);
            self.open_graph(Arc::new(graph), None, cx);
        }
    }

    /// The open tab of a preparation's workflow.
    fn prepared_tab(&self, id: &str, cx: &App) -> Option<u64> {
        let p = self
            .bridge
            .read(cx)
            .downloads()
            .iter()
            .find(|p| p.id == id)?;
        let canvas = self.panels.graph().read(cx);
        let same = |uid: &u64| {
            canvas
                .doc_of(*uid)
                .is_some_and(|d| d.id.to_string() == p.graph)
        };
        let mut tabs = self.all_tabs(cx).into_iter().map(|t| t.uid);
        tabs.find(same)
            .or_else(|| self.tab_like(&workflow(id, cx)?, cx))
    }

    /// The open tab of a shipped workflow that was opened before: no file, and the same nodes under the same title,
    /// whatever is set or written in them. The one in front comes first.
    pub(crate) fn tab_like(&self, graph: &GraphDoc, cx: &App) -> Option<u64> {
        let canvas = self.panels.graph().read(cx);
        let same = |doc: &GraphDoc| {
            doc.meta.title == graph.meta.title
                && doc.nodes.len() == graph.nodes.len()
                && (graph.nodes.iter())
                    .all(|(id, n)| doc.nodes.get(id).is_some_and(|d| d.ty == n.ty))
        };
        let mut tabs = self.all_tabs(cx);
        tabs.sort_by_key(|t| !t.active);
        let mut tabs = tabs.into_iter().filter(|t| t.path.is_none());
        tabs.find(|t| canvas.doc_of(t.uid).is_some_and(|d| same(&d)))
            .map(|t| t.uid)
    }

    /// The cards say so while the models they miss are being downloaded.
    pub(crate) fn follow_models(&mut self, cx: &mut Context<Self>) {
        let coming = downloads::coming(self.bridge.read(cx), cx).is_some();
        self.panels
            .graph()
            .update(cx, |c, cx| c.set_coming(coming, cx));
    }

    /// The files of something tried are here: its workflow opens. Somebody who went on with another one is told
    /// instead, and opens it when they like.
    pub(crate) fn open_tried(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let waits = cx.default_global::<Asked>().0.clone();
        if waits.is_empty() {
            return;
        }
        let over: Vec<(String, String, PrepareState)> = (self.bridge.read(cx).downloads().iter())
            .filter(|p| waits.contains(&p.id))
            .filter(|p| matches!(p.state, PrepareState::Done | PrepareState::Cancelled))
            .map(|p| (p.id.clone(), p.title.clone(), p.state))
            .collect();
        for (id, title, state) in over {
            cx.default_global::<Asked>().0.remove(&id);
            if state != PrepareState::Done || workflow(&id, cx).is_none() {
                continue;
            }
            let open = OpenPrepared { id };
            match self.pages.shown().is_some() {
                // After this update, which the action would come back to.
                true => window.defer(cx, move |window, cx| {
                    window.dispatch_action(Box::new(open), cx)
                }),
                false => {
                    // Nothing to open when it is what one looks at.
                    let active = self.panels.graph().read(cx).active_uid();
                    let front = !self.start_open && self.prepared_tab(&open.id, cx) == Some(active);
                    let action = crate::snack::Action::new("Open", move |window, cx| {
                        window.dispatch_action(Box::new(open.clone()), cx)
                    });
                    let actions = if front { Vec::new() } else { vec![action] };
                    let text = format!("“{title}” is ready");
                    crate::snack::show(Severity::Info, text, actions, cx);
                }
            }
        }
    }
}
