//! The panel's state: what is on disk, the search, the folded groups, the selection and what opening does.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::project::{self, Project};
use std::{path::PathBuf, sync::Arc};

use super::families;
use super::folds::{self, Folds};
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
    Heading(Group),
    Entry {
        pick: Pick,
        title: String,
        /// The tooltip: what it is, and what it needs or where it is.
        about: String,
    },
}

/// A heading: it folds what is under it away.
#[derive(Clone, Debug)]
pub(super) struct Group {
    /// What the fold is remembered under.
    pub key: String,
    pub title: String,
    pub count: usize,
    pub open: bool,
    /// The project folder the group stands for.
    pub project: Option<PathBuf>,
}

pub struct WorkflowsPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    templates: Vec<Template>,
    flows: Vec<Flow>,
    projects: Vec<Project>,
    folds: Folds,
    /// The workflow on screen (its file, or the title of one that has none), and the group held open for it.
    current: Option<(Option<PathBuf>, String)>,
    shown: Option<String>,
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
        let folds = Folds::load(ui_dir(&bridge, cx));
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            templates: templates(),
            flows: Vec::new(),
            projects: Vec::new(),
            folds,
            current: None,
            shown: None,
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

    /// Read the recent files, the projects and the examples folder again (off the UI thread).
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        let ui_dir = ui_dir(&self.bridge, cx);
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
                panel.show_current(cx);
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

    /// The list as it is drawn.
    pub(super) fn lines(&self) -> Vec<Line> {
        list(
            &self.flows,
            &self.projects,
            &self.templates,
            &|group| self.shown.as_deref() == Some(group) || self.folds.is_open(group),
            &self.query,
        )
    }

    /// The titles of the groups that are open.
    #[cfg(test)]
    pub fn open_groups(&self) -> Vec<String> {
        let open = |l: Line| match l {
            Line::Heading(g) if g.open => Some(g.title),
            _ => None,
        };
        self.lines().into_iter().filter_map(open).collect()
    }

    /// Fold or unfold a group. A search shows all it finds, so it leaves the folds alone.
    pub(super) fn fold(&mut self, group: &Group, cx: &mut Context<Self>) {
        if self.query.trim().is_empty() {
            if self.shown.as_deref() == Some(group.key.as_str()) {
                self.shown = None;
            }
            self.folds.set(&group.key, !group.open);
            cx.notify();
        }
    }

    /// The workflow on screen changed (another tab, a file opened): its line is selected, its group held open and
    /// scrolled into view. What the user folded comes back with the next workflow.
    pub fn set_current(&mut self, path: Option<PathBuf>, title: String, cx: &mut Context<Self>) {
        let current = Some((path, title));
        if self.current == current {
            return;
        }
        self.current = current;
        if !self.show_current(cx) && self.current.as_ref().is_some_and(|(p, _)| p.is_some()) {
            self.reload(cx); // a file opened for the first time
        }
    }

    /// Whether the workflow on screen is in the list.
    fn show_current(&mut self, cx: &mut Context<Self>) -> bool {
        let Some((path, title)) = &self.current else {
            return false;
        };
        let pick = match path {
            Some(path) => Some(Pick::Workflow(path.clone())),
            // A new workflow from a template has the template's title until it is saved.
            None => self
                .templates
                .iter()
                .find(|t| t.title == *title)
                .map(|t| Pick::Template(t.name.clone())),
        };
        let all = list(&self.flows, &self.projects, &self.templates, &|_| true, "");
        self.shown = pick.as_ref().and_then(|p| group_of(&all, p));
        if self.shown.is_none() {
            return false;
        }
        self.selected = pick;
        if self.query.trim().is_empty()
            && let Some(ix) = self.lines().iter().position(
                |l| matches!(l, Line::Entry { pick, .. } if Some(pick) == self.selected.as_ref()),
            )
        {
            self.scroll.scroll_to_item(ix, ScrollStrategy::Center);
        }
        cx.notify();
        true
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
                    this.scroll.scroll_to_item(0, ScrollStrategy::Top);
                    if this.query.is_empty() {
                        this.show_current(cx);
                    }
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

    /// A new workflow from a template (model slots filled from the installed files) or the file as it is: in the
    /// preview tab, or in a tab that stays.
    pub(super) fn open(
        &mut self,
        pick: &Pick,
        preview: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
                let name = name.clone();
                window.dispatch_action(
                    Box::new(crate::actions::OpenTemplate {
                        graph,
                        name,
                        preview,
                    }),
                    cx,
                );
            }
            Pick::Workflow(path) if preview => {
                let path = path.clone();
                window.dispatch_action(Box::new(crate::actions::PreviewWorkflow { path }), cx);
            }
            Pick::Workflow(path) => {
                window.dispatch_action(
                    Box::new(crate::actions::OpenRecent { path: path.clone() }),
                    cx,
                );
            }
        }
    }

    /// Makes a folder chosen in the system dialog a project (its outputs folder is made) and lists it.
    pub(super) fn add_project(&mut self, cx: &mut Context<Self>) {
        let Some(ui_dir) = ui_dir(&self.bridge, cx) else {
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
            let made = project::create(&root, "")
                .and_then(|p| project::register(&ui_dir, &p.path).map(|()| p));
            this.update(cx, |panel, cx| match made {
                Ok(p) => {
                    let text = format!(
                        "Project {} is ready: outputs go to {}",
                        p.name,
                        p.path.join(project::OUTPUTS).display()
                    );
                    panel.note(Severity::Info, text, cx);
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

/// Where the interface keeps its files.
fn ui_dir(bridge: &Entity<EngineBridge>, cx: &App) -> Option<PathBuf> {
    let engine = bridge.read(cx).engine()?;
    Some(engine.config.data_dir.join("ui"))
}

/// The key of the group `pick` stands in (the first one that has it).
fn group_of(lines: &[Line], pick: &Pick) -> Option<String> {
    let mut group = None;
    for line in lines {
        match line {
            Line::Heading(g) => group = Some(&g.key),
            Line::Entry { pick: p, .. } if p == pick => return group.cloned(),
            Line::Entry { .. } => {}
        }
    }
    None
}

/// The user's own workflows first (recent files, then each project's), then the shipped ones by model family,
/// the technical tests last. Templates and examples of a family stand together, by title. A group with nothing
/// in it is left out, but an empty project stays unless a search is on: its heading is the way to its folder.
fn list(
    flows: &[Flow],
    projects: &[Project],
    templates: &[Template],
    is_open: &dyn Fn(&str) -> bool,
    query: &str,
) -> Vec<Line> {
    let words: Vec<&str> = query.split_whitespace().collect();
    let found = |title: &str, key: &str| {
        let title = title.to_lowercase();
        words.iter().all(|w| key.contains(w) || title.contains(w))
    };
    let mut lines = Vec::new();
    let mut add = |key: String, title: String, project: Option<PathBuf>, entries: Vec<Line>| {
        if entries.is_empty() && (project.is_none() || !words.is_empty()) {
            return;
        }
        let open = !words.is_empty() || is_open(&key);
        lines.push(Line::Heading(Group {
            key,
            title,
            count: entries.len(),
            open,
            project,
        }));
        if open {
            lines.extend(entries);
        }
    };
    let file = |f: &Flow| Line::Entry {
        pick: Pick::Workflow(f.path.clone()),
        title: match &f.folder {
            Some(folder) => format!("{} ({folder})", f.title),
            None => f.title.clone(),
        },
        about: about(&f.description, &f.path.display().to_string()),
    };
    let files = |title: &str, source: Source| -> Vec<Line> {
        flows
            .iter()
            .filter(|f| f.source == source && found(title, &f.key()))
            .map(file)
            .collect()
    };
    let own = "Your Workflows";
    add(
        folds::OWN.into(),
        own.into(),
        None,
        files(own, Source::Recent),
    );
    for p in projects {
        let entries = files(&p.name, Source::Project(p.path.clone()));
        let key = format!("{}{}", folds::PROJECT, p.path.display());
        add(
            key,
            format!("Project: {}", p.name),
            Some(p.path.clone()),
            entries,
        );
    }
    for group in families::all() {
        let of = |tags: &[String]| families::named(tags).unwrap_or(families::OTHER) == group;
        let shipped = flows
            .iter()
            .filter(|f| f.source == Source::Example && of(&f.tags) && found(group, &f.key()))
            .map(|f| (&f.title, file(f)));
        let starters = templates
            .iter()
            .filter(|t| of(&t.tags) && found(group, &template_key(t)))
            .map(|t| {
                let needs = match t.needs.as_slice() {
                    [] => String::new(),
                    needs => format!("Needs: {}", needs.join(", ")),
                };
                let line = Line::Entry {
                    pick: Pick::Template(t.name.clone()),
                    title: t.title.clone(),
                    about: about(&t.description, &needs),
                };
                (&t.title, line)
            });
        let mut entries: Vec<(&String, Line)> = starters.chain(shipped).collect();
        entries.sort_by_cached_key(|(title, _)| title.to_lowercase());
        let entries = entries.into_iter().map(|(_, line)| line).collect();
        add(group.to_owned(), group.to_owned(), None, entries);
    }
    lines
}

/// The lower-case text the search looks in.
fn template_key(t: &Template) -> String {
    let (tags, needs) = (t.tags.join(" "), t.needs.join(" "));
    format!("{} {} {tags} {needs}", t.title, t.description).to_lowercase()
}

fn about(description: &str, detail: &str) -> String {
    match (description.is_empty(), detail.is_empty()) {
        (true, _) => detail.to_owned(),
        (_, true) => description.to_owned(),
        _ => format!("{description}\n{detail}"),
    }
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{
        Flow, Folds, Line, PathBuf, Pick, Project, Source, families, group_of, list, templates,
    };

    fn flow(title: &str, tags: &[&str], source: Source) -> Flow {
        Flow {
            path: PathBuf::from(format!("{title}.graft")),
            title: title.into(),
            description: String::new(),
            tags: tags.iter().map(|t| (*t).to_owned()).collect(),
            source,
            folder: None,
        }
    }

    /// Each line as text: a heading with its count, an entry indented.
    fn drawn(lines: &[Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| match l {
                Line::Heading(g) => format!("{} {}", g.title, g.count),
                Line::Entry { title, .. } => format!("  {title}"),
            })
            .collect()
    }

    #[test]
    fn own_work_comes_first_then_the_folded_families_then_the_tests() {
        let shoot = PathBuf::from("shoot");
        let project = |name: &str, path: &str| Project {
            name: name.into(),
            path: path.into(),
        };
        let flows = [
            flow("Round trip", &["vae", "wan"], Source::Example),
            flow("Wan clip", &["wan", "video"], Source::Example),
            flow("Portrait", &["sdxl"], Source::Example),
            flow("Shot 1", &[], Source::Project(shoot)),
            flow("Mine", &["wan"], Source::Recent),
        ];
        let projects = [project("Shoot", "shoot"), project("Empty", "empty")];
        let mut folds = Folds::default();
        let list =
            |folds: &Folds, query: &str| list(&flows, &projects, &[], &|g| folds.is_open(g), query);
        let lines = |folds: &Folds, query: &str| drawn(&list(folds, query));
        assert_eq!(
            lines(&folds, ""),
            [
                "Your Workflows 1",
                "  Mine",
                "Project: Shoot 1",
                "  Shot 1",
                "Project: Empty 0",
                "SDXL 1",
                "Wan 1",
                "Technical Tests 1"
            ]
        );
        folds.set("Wan", true);
        assert!(lines(&folds, "").contains(&"  Wan clip".to_owned()));
        folds.set("Wan", false);
        // The group of a workflow, to hold it open while the workflow is on screen.
        let open = super::list(&flows, &projects, &[], &|_| true, "");
        let of = |file: &str| group_of(&open, &Pick::Workflow(PathBuf::from(file)));
        assert_eq!(of("Wan clip.graft").as_deref(), Some("Wan"));
        assert_eq!(of("Shot 1.graft").as_deref(), Some("project:shoot"));
        assert_eq!(of("gone.graft"), None);
        // A search looks into folded groups too, and finds a group by its name.
        assert_eq!(
            lines(&folds, "wan"),
            [
                "Your Workflows 1",
                "  Mine",
                "Wan 1",
                "  Wan clip",
                "Technical Tests 1",
                "  Round trip"
            ]
        );
        assert_eq!(
            lines(&folds, "technical"),
            ["Technical Tests 1", "  Round trip"]
        );
        assert_eq!(lines(&folds, "shoot"), ["Project: Shoot 1", "  Shot 1"]);
    }

    #[test]
    fn the_templates_stand_with_their_family() {
        let lines = list(&[], &[], &templates(), &|_| true, "");
        let titles: Vec<String> = drawn(&lines);
        let at = |t: &str| titles.iter().position(|l| l.trim().starts_with(t));
        assert!(at("SDXL text to image") > at("SDXL "));
        assert!(
            !titles.iter().any(|t| t.starts_with(families::OTHER)),
            "{titles:?}"
        );
    }
}
