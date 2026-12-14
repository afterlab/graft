//! The library's state: the tab, the search, the tag filter, the selection and what Open does.

use gpui_kit::component::dock::{BasePanel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use std::{path::PathBuf, sync::Arc};

use super::scan::{self, Flow};
use crate::bridge::{EngineBridge, Severity};
use crate::start::templates::{Template, templates};

/// The persisted panel name; never change it.
pub const NAME: &str = "graft.sidebar.library";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Templates,
    Workflows,
    Projects,
}

/// What is selected: a template by name, or a workflow file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    Template(String),
    Workflow(PathBuf),
    Project(PathBuf),
}

pub struct LibraryPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    pub(super) tab: Tab,
    pub(super) templates: Vec<Template>,
    pub(super) flows: Vec<Flow>,
    pub(super) projects: Vec<graft_core::project::Project>,
    /// The Workflows tab shows only this project's files.
    pub(super) project: Option<PathBuf>,
    pub(super) loading: bool,
    pub(super) query: String,
    pub(super) tag: Option<String>,
    pub(super) search: Option<Entity<InputState>>,
    pub(super) selected: Option<Pick>,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for LibraryPanel {}

impl LibraryPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            tab: Tab::Templates,
            templates: templates(),
            flows: Vec::new(),
            projects: Vec::new(),
            project: None,
            loading: false,
            query: String::new(),
            tag: None,
            search: None,
            selected: None,
            subscriptions: Vec::new(),
        };
        panel.reload(cx);
        panel
    }

    /// Read the recent files and the examples folder again (off the UI thread).
    pub(super) fn reload(&mut self, cx: &mut Context<Self>) {
        let ui_dir = self
            .bridge
            .read(cx)
            .engine()
            .map(|e| e.config.data_dir.join("ui"));
        self.loading = true;
        cx.spawn(async move |this, cx| {
            let (flows, projects) = cx
                .background_executor()
                .spawn(async move { scan::load(ui_dir.as_deref()) })
                .await;
            this.update(cx, |panel, cx| {
                panel.loading = false;
                panel.flows = flows;
                panel.projects = projects;
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    pub(super) fn set_tab(&mut self, tab: Tab, cx: &mut Context<Self>) {
        if self.tab != tab {
            self.tab = tab;
            self.tag = None;
            self.selected = None;
            self.project = None;
            if tab != Tab::Templates {
                self.reload(cx);
            }
            cx.notify();
        }
    }

    pub(super) fn set_tag(&mut self, tag: Option<String>, cx: &mut Context<Self>) {
        self.tag = tag;
        cx.notify();
    }

    pub(super) fn select(&mut self, pick: Pick, cx: &mut Context<Self>) {
        self.selected = Some(pick);
        cx.notify();
    }

    pub(super) fn matches(&self, key: &str, tags: &[String]) -> bool {
        self.query.split_whitespace().all(|w| key.contains(w))
            && self.tag.as_ref().is_none_or(|t| tags.contains(t))
    }

    pub(super) fn visible_templates(&self) -> Vec<&Template> {
        self.templates
            .iter()
            .filter(|t| {
                let key = format!(
                    "{} {} {} {}",
                    t.title,
                    t.description,
                    t.tags.join(" "),
                    t.needs.join(" ")
                )
                .to_lowercase();
                self.matches(&key, &t.tags)
            })
            .collect()
    }

    pub(super) fn visible_flows(&self) -> Vec<&Flow> {
        self.flows
            .iter()
            .filter(|f| self.project.as_ref().is_none_or(|p| f.path.starts_with(p)))
            .filter(|f| self.matches(&f.key(), &f.tags))
            .collect()
    }

    /// The tags of the current tab's entries, most used first (at most a dozen).
    pub(super) fn tags(&self) -> Vec<String> {
        let lists: Vec<&[String]> = match self.tab {
            Tab::Templates => self.templates.iter().map(|t| t.tags.as_slice()).collect(),
            Tab::Workflows => self.flows.iter().map(|f| f.tags.as_slice()).collect(),
            Tab::Projects => Vec::new(),
        };
        let mut counts: Vec<(String, usize)> = Vec::new();
        for tag in lists.into_iter().flatten() {
            match counts.iter_mut().find(|(t, _)| t == tag) {
                Some((_, n)) => *n += 1,
                None => counts.push((tag.clone(), 1)),
            }
        }
        counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        counts.into_iter().take(12).map(|(t, _)| t).collect()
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
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search the library"));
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
            .update(cx, |b, cx| b.note(severity, "library", text, cx));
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
            Pick::Project(path) => self.show_project(path.clone(), cx),
            Pick::Workflow(path) => {
                window.dispatch_action(
                    Box::new(crate::actions::OpenRecent { path: path.clone() }),
                    cx,
                );
            }
        }
    }

    /// The Workflows tab narrowed to one project's files.
    pub(super) fn show_project(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.tab = Tab::Workflows;
        self.tag = None;
        self.selected = None;
        self.project = Some(path);
        cx.notify();
    }

    /// Makes a folder chosen in the system dialog a project (its outputs folder is made) and lists it.
    pub(super) fn add_project(&mut self, cx: &mut Context<Self>) {
        let Some(ui_dir) = self
            .bridge
            .read(cx)
            .engine()
            .map(|e| e.config.data_dir.join("ui"))
        else {
            return;
        };
        let picked = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Use as project".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else {
                return;
            };
            let Some(root) = paths.into_iter().next() else {
                return;
            };
            let made = graft_core::project::create(&root, "")
                .and_then(|p| graft_core::project::register(&ui_dir, &p.path).map(|()| p));
            this.update(cx, |panel, cx| match made {
                Ok(p) => {
                    panel.note(
                        Severity::Info,
                        format!(
                            "Project {} is ready: outputs go to {}",
                            p.name,
                            p.path.join(graft_core::project::OUTPUTS).display()
                        ),
                        cx,
                    );
                    panel.reload(cx);
                }
                Err(e) => panel.note(
                    Severity::Error,
                    format!("Cannot make {} a project: {e}", root.display()),
                    cx,
                ),
            })
            .ok();
        })
        .detach();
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

impl Focusable for LibraryPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for LibraryPanel {
    fn panel_name(&self) -> &'static str {
        NAME
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl gpui_kit::component::dock::Panel for LibraryPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some("Library".into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        "Library"
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }
}
