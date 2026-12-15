//! The panel's state: what is on disk, the search, the selection and what opening does.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use std::{path::PathBuf, sync::Arc};

use super::scan::{self, Flow, Source};
use crate::bridge::{EngineBridge, Severity};
use crate::panels::PanelKind;
use crate::start::templates::{Template, templates};

/// What is selected: a template by name, or a workflow file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    Template(String),
    Workflow(PathBuf),
}

/// One line of the list.
pub(super) enum Line {
    Heading(&'static str),
    Entry {
        pick: Pick,
        title: String,
        /// The tooltip: what it is, and what it needs or where it is.
        about: String,
    },
}

pub struct WorkflowsPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    templates: Vec<Template>,
    flows: Vec<Flow>,
    pub(super) loading: bool,
    query: String,
    search: Option<Entity<InputState>>,
    pub(super) selected: Option<Pick>,
    pub(super) scroll: UniformListScrollHandle,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for WorkflowsPanel {}

impl WorkflowsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            templates: templates(),
            flows: Vec::new(),
            loading: false,
            query: String::new(),
            search: None,
            selected: None,
            scroll: UniformListScrollHandle::new(),
            subscriptions: Vec::new(),
        };
        panel.reload(cx);
        panel
    }

    /// Read the recent files and the examples folder again (off the UI thread).
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        let ui_dir = self
            .bridge
            .read(cx)
            .engine()
            .map(|e| e.config.data_dir.join("ui"));
        self.loading = true;
        cx.spawn(async move |this, cx| {
            let flows = cx
                .background_executor()
                .spawn(async move { scan::load(ui_dir.as_deref()) })
                .await;
            this.update(cx, |panel, cx| {
                panel.loading = false;
                panel.flows = flows;
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    pub(super) fn select(&mut self, pick: Pick, cx: &mut Context<Self>) {
        self.selected = Some(pick);
        cx.notify();
    }

    fn matches(&self, key: &str) -> bool {
        self.query.split_whitespace().all(|w| key.contains(w))
    }

    /// The list as it is drawn: the user's recent workflows, the examples, then the templates, each group
    /// under a heading when anything in it matches the search.
    pub(super) fn lines(&self) -> Vec<Line> {
        let mut lines = Vec::new();
        let files = |source: Source| {
            self.flows
                .iter()
                .filter(move |f| f.source == source && self.matches(&f.key()))
                .map(|f| Line::Entry {
                    pick: Pick::Workflow(f.path.clone()),
                    title: f.title.clone(),
                    about: about(&f.description, &f.path.display().to_string()),
                })
                .collect::<Vec<_>>()
        };
        let templates = self
            .templates
            .iter()
            .filter(|t| {
                let key = format!(
                    "{} {} {} {}",
                    t.title,
                    t.description,
                    t.tags.join(" "),
                    t.needs.join(" ")
                );
                self.matches(&key.to_lowercase())
            })
            .map(|t| {
                let needs = match t.needs.as_slice() {
                    [] => String::new(),
                    needs => format!("Needs: {}", needs.join(", ")),
                };
                Line::Entry {
                    pick: Pick::Template(t.name.clone()),
                    title: t.title.clone(),
                    about: about(&t.description, &needs),
                }
            })
            .collect::<Vec<_>>();
        for (heading, entries) in [
            ("Recent", files(Source::Recent)),
            ("Examples", files(Source::Example)),
            ("Templates", templates),
        ] {
            if !entries.is_empty() {
                lines.push(Line::Heading(heading));
                lines.extend(entries);
            }
        }
        lines
    }

    /// Move the selection by one entry (arrow keys).
    pub(super) fn step(&mut self, by: isize, cx: &mut Context<Self>) {
        let lines = self.lines();
        let picks: Vec<(usize, &Pick)> = lines
            .iter()
            .enumerate()
            .filter_map(|(ix, l)| match l {
                Line::Entry { pick, .. } => Some((ix, pick)),
                Line::Heading(_) => None,
            })
            .collect();
        if picks.is_empty() {
            return;
        }
        let at = picks
            .iter()
            .position(|(_, p)| Some(*p) == self.selected.as_ref());
        let next = match at {
            Some(at) => (at as isize + by).clamp(0, picks.len() as isize - 1) as usize,
            None => 0,
        };
        let (ix, pick) = (picks[next].0, picks[next].1.clone());
        self.scroll.scroll_to_item(ix, ScrollStrategy::Nearest);
        self.select(pick, cx);
    }

    /// The search field, made on first render (it needs a window).
    pub(super) fn search_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search workflows"));
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.query = state.read(cx).value().to_string().to_lowercase();
                    cx.notify();
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    fn note(&self, severity: Severity, text: String, cx: &mut Context<Self>) {
        self.bridge
            .update(cx, |b, cx| b.note(severity, "workflows", text, cx));
    }

    /// A new workflow from a template (model slots filled from the installed files) or the file as it is.
    pub(super) fn open(&mut self, pick: &Pick, window: &mut Window, cx: &mut Context<Self>) {
        match pick {
            Pick::Template(name) => {
                let Some(template) = self.templates.iter().find(|t| &t.name == name) else {
                    return;
                };
                let models = self
                    .bridge
                    .read(cx)
                    .engine()
                    .map(|e| e.models().list(&graft_registry::ModelQuery::default()))
                    .unwrap_or_default();
                let graph = Arc::new(template.instantiate(&models));
                window.dispatch_action(Box::new(crate::actions::OpenGraph { graph }), cx);
            }
            Pick::Workflow(path) => {
                window.dispatch_action(
                    Box::new(crate::actions::OpenRecent { path: path.clone() }),
                    cx,
                );
            }
        }
    }

    /// The file manager at a workflow file.
    pub(super) fn reveal(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        match graft_types::fs_util::canonicalize(path) {
            Ok(path) => cx.reveal_path(&path),
            Err(e) => self.note(
                Severity::Error,
                format!("Cannot show {}: {e}", path.display()),
                cx,
            ),
        }
    }
}

impl Focusable for WorkflowsPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for WorkflowsPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Workflows.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for WorkflowsPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Workflows.title()
    }
}

fn about(description: &str, detail: &str) -> String {
    match (description.is_empty(), detail.is_empty()) {
        (true, _) => detail.to_owned(),
        (_, true) => description.to_owned(),
        _ => format!("{description}\n{detail}"),
    }
}
