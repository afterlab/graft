//! The Start page: its state, what it opens, and how its parts stand. Under [`tk::start::NARROW`] the list of sections
//! at the left becomes a row of chips over the page.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::library_art::CardArt;
use graft_core::templates::own::Own;
use graft_core::{EngineApi as _, ModelCardInfo, PrepareState};
use graft_graph::GraphDoc;
use graft_tokens as tk;
use std::collections::{BTreeMap, HashMap};
use std::{path::PathBuf, sync::Arc};

use super::cards::{columns, grid, heading, link_text, recent_shown};
use super::faces::{Faces, Outline, outline};
use super::first::{First, template_of};
use super::recent::{Recent, RecentStore};
use super::sections::Section;
use super::templates::{Template, templates};
use super::yours::{self, Yours};
use crate::actions::{self, ctx};
use crate::bridge::EngineBridge;
use crate::editor::{MAX_GRAPH_BYTES, read_bounded};
use crate::follow::Follow;
use crate::icons::{Icon, icon};
use crate::pages::PageKind;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, with_icon};

/// The template for a first look: small, and every machine can run it.
const FIRST: &str = "sdxl-text-to-image";
/// About how many templates the page offers under the last workflows.
const PICKS: usize = 8;
/// How many of the user's own a list draws at first, and how many more at a time.
const YOURS: usize = 60;

/// What the user chose on the start screen.
#[derive(Clone, Debug)]
pub enum StartEvent {
    /// The workflow of the first picture: its tab when it is open, else a new one. `write`: with the cursor in the prompt.
    First { graph: Arc<GraphDoc>, write: bool },
    /// Open this graph as a new document (`source` is its file when it came from one).
    Open { graph: Arc<GraphDoc>, source: Option<PathBuf> },
    /// A workflow bundle or a PNG with a workflow: the shell opens it as File > Open does.
    OpenFile { path: PathBuf },
    /// The screen was closed without a choice.
    Dismissed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Home,
    Yours,
    All,
    One(Section),
}

/// What the model library knows of the templates.
#[derive(Default)]
pub(super) struct Library {
    pub cards: Vec<ModelCardInfo>,
    pub art: BTreeMap<String, CardArt>,
    /// The card of each template, and whether it is the template the card is tried with.
    by_template: HashMap<String, (usize, bool)>,
}

#[derive(Clone, Copy)]
pub(super) struct Known<'a> {
    pub card: &'a ModelCardInfo,
    pub own: bool,
}

impl Library {
    fn new(cards: Vec<ModelCardInfo>, art: BTreeMap<String, CardArt>, templates: &[Template]) -> Self {
        let mut by_template = HashMap::new();
        for t in templates {
            let own = cards.iter().position(|c| template_of(c) == Some(t.name.as_str()));
            // Another workflow with the same models needs the same files.
            let like = || {
                cards.iter().position(|c| {
                    let other = template_of(c).and_then(|n| templates.iter().find(|t| t.name == n));
                    other.is_some_and(|o| !o.models.is_empty() && o.models == t.models)
                })
            };
            if let Some(ix) = own.or_else(like) {
                by_template.insert(t.name.clone(), (ix, own.is_some()));
            }
        }
        Self { cards, art, by_template }
    }

    pub fn of(&self, template: &str) -> Option<Known<'_>> {
        let (ix, own) = self.by_template.get(template)?;
        Some(Known { card: &self.cards[*ix], own: *own })
    }
}

pub struct StartScreen {
    pub(super) bridge: Entity<EngineBridge>,
    pub(super) templates: Vec<Template>,
    /// The templates of the user's own.
    pub(super) yours: Entity<Yours>,
    /// What the search looks through for each of them, in their order.
    yours_words: Vec<String>,
    /// How many of them a list draws.
    yours_shown: usize,
    pub(super) outlines: HashMap<String, Outline>,
    pub(super) recent: Vec<Recent>,
    pub(super) store: RecentStore,
    pub(super) library: Library,
    pub(super) first: First,
    pub(super) faces: Faces,
    pub(super) follow: Follow,
    pub(super) focus: FocusHandle,
    view: View,
    search: Option<Entity<InputState>>,
    query: String,
    notice: Option<String>,
    /// The page is on screen.
    open: bool,
    width: Pixels,
    /// Its downloads as they were drawn last, to hear only of theirs.
    downloads: Vec<(String, PrepareState, u64)>,
    /// Python was still to be set up when the page looked last.
    python_open: bool,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<StartEvent> for StartScreen {}

impl StartScreen {
    pub fn new(bridge: Entity<EngineBridge>, store: RecentStore, cx: &mut Context<Self>) -> Self {
        let recent = store.load();
        let templates = templates();
        let outlines = templates.iter().map(|t| (t.name.clone(), outline(&t.graph))).collect();
        let yours = yours::of(&bridge, cx);
        let subscriptions = vec![
            cx.observe(&bridge, |this, _, cx| this.bridge_changed(cx)),
            cx.observe(&yours, |this, _, cx| this.yours_changed(cx)),
        ];
        let yours_words = yours.read(cx).list().templates.iter().map(yours::words).collect();
        Self {
            bridge,
            templates,
            yours,
            yours_words,
            yours_shown: YOURS,
            outlines,
            recent,
            store,
            library: Library::default(),
            first: First::default(),
            faces: Faces::default(),
            follow: Follow::default(),
            focus: cx.focus_handle(),
            view: View::Home,
            search: None,
            query: String::new(),
            notice: None,
            open: false,
            width: Pixels::ZERO,
            downloads: Vec::new(),
            python_open: false,
            subscriptions,
        }
    }

    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus
    }

    /// The page comes on screen: the list and what is installed are read again.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.open = true;
        self.recent = self.store.load();
        self.notice = None;
        self.yours.update(cx, |y, cx| y.reload(cx));
        self.load(cx);
        cx.notify();
    }

    fn yours_changed(&mut self, cx: &mut Context<Self>) {
        let (list, dir) = {
            let yours = self.yours.read(cx);
            (yours.list().clone(), yours.dir().map(std::path::Path::to_path_buf))
        };
        self.yours_words = list.templates.iter().map(yours::words).collect();
        if let Some(dir) = dir {
            self.faces.forget_in(&dir, cx);
        }
        cx.notify();
    }

    /// A new workflow from a template of the user's own.
    pub(super) fn open_yours(&mut self, own: &Own, cx: &mut Context<Self>) {
        match self.yours.read(cx).new_document(own, cx) {
            Ok(graph) => cx.emit(StartEvent::Open { graph: Arc::new(graph), source: None }),
            Err(e) => self.say(e, cx),
        }
    }

    /// It goes: its pictures are let go.
    pub fn closed(&mut self, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.open) {
            self.faces.clear(cx);
        }
    }

    fn load(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        self.python_open = engine.needs_env_setup();
        let known = !self.library.art.is_empty();
        let read = async move {
            let cards = engine.list_model_cards().await.unwrap_or_else(|e| {
                tracing::warn!("no model library for the Start page: {e}");
                Vec::new()
            });
            let art = match known {
                true => None,
                false => tokio::task::spawn_blocking(graft_core::library_art::library_art).await.ok(),
            };
            (cards, art)
        };
        crate::rt::call(cx, read, |this, (cards, art), cx| {
            let art = art.unwrap_or_else(|| std::mem::take(&mut this.library.art));
            this.library = Library::new(cards, art, &this.templates);
            this.forget_plan();
            this.plan_first(cx);
            cx.notify();
        });
    }

    /// The library as a test gives it.
    #[cfg(test)]
    pub fn know(&mut self, cards: Vec<ModelCardInfo>, cx: &mut Context<Self>) {
        self.library = Library::new(cards, BTreeMap::new(), &self.templates);
        cx.notify();
    }

    /// The user's own templates as a test gives them.
    #[cfg(test)]
    pub(super) fn know_yours(&mut self, list: graft_core::templates::own::OwnList, cx: &mut Context<Self>) {
        self.yours.update(cx, |y, cx| y.know(list, cx));
    }

    #[cfg(test)]
    pub(super) fn look_for(&mut self, query: &str, cx: &mut Context<Self>) {
        self.query = query.to_owned();
        cx.notify();
    }

    #[cfg(test)]
    pub(super) fn show_yours(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.go(View::Yours, window, cx);
    }

    #[cfg(test)]
    pub fn search_field(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        self.search_state(window, cx)
    }

    fn bridge_changed(&mut self, cx: &mut Context<Self>) {
        if !self.open {
            return;
        }
        // A setup or a small update that ended by itself: its size is no longer to come.
        let python_open = self.python_left(cx);
        if python_open != self.python_open {
            self.load(cx);
        }
        let all = self.bridge.read(cx).downloads().iter();
        let now: Vec<_> = all.map(|p| (p.id.clone(), p.state, p.done_bytes)).collect();
        if now == self.downloads {
            return;
        }
        // Something ended: what is installed, and what is still to come, is another now.
        let over = |all: &[(String, PrepareState, u64)]| all.iter().filter(|(_, s, _)| s.is_over()).count();
        if over(&now) != over(&self.downloads) {
            self.load(cx);
        }
        self.downloads = now;
        cx.notify();
    }

    pub(super) fn python_left(&self, cx: &App) -> bool {
        self.bridge.read(cx).engine().is_some_and(|e| e.needs_env_setup())
    }

    fn models(&self, cx: &App) -> Vec<graft_registry::ModelEntry> {
        self.bridge.read(cx).engine().map(|e| e.models().list(&graft_registry::ModelQuery::default())).unwrap_or_default()
    }

    /// The workflow the tour shows when none is open: a picture from words.
    pub fn first_example(&self, cx: &App) -> Option<GraphDoc> {
        let first = self.templates.iter().find(|t| t.name == FIRST).or(self.templates.first())?;
        Some(first.instantiate(&self.models(cx)))
    }

    pub(super) fn open_template(&mut self, name: &str, cx: &mut Context<Self>) {
        if let Some(graph) = self.from_template(name, cx) {
            cx.emit(StartEvent::Open { graph, source: None });
        }
    }

    pub(super) fn from_template(&self, name: &str, cx: &Context<Self>) -> Option<Arc<GraphDoc>> {
        let template = self.templates.iter().find(|t| t.name == name)?;
        Some(Arc::new(template.instantiate(&self.models(cx))))
    }

    fn open_blank(&mut self, cx: &mut Context<Self>) {
        let id = uuid::Uuid::now_v7();
        let text = format!(r#"{{"format":"graft.graph","version":1,"id":"{id}","nodes":{{}}}}"#);
        match GraphDoc::load(&text) {
            Ok(graph) => cx.emit(StartEvent::Open { graph: Arc::new(graph), source: None }),
            Err(e) => self.say(format!("Could not make an empty workflow: {e}"), cx),
        }
    }

    /// Read a graph file the user picked: bounded, parsed, remembered.
    pub fn open_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let path = graft_types::docfile::canonical(path);
        let loaded = read_bounded(&path, MAX_GRAPH_BYTES, "a workflow").and_then(|text| GraphDoc::load(&text).map_err(|e| format!("{}: {e}", path.display())));
        match loaded {
            Ok(graph) => {
                let title = if graph.meta.title.is_empty() { graft_types::docfile::stem(&path).unwrap_or_else(|| "Untitled".to_owned()) } else { graph.meta.title.clone() };
                self.push_recent(&path, &title, cx);
                cx.emit(StartEvent::Open { graph: Arc::new(graph), source: Some(path) });
            }
            Err(e) => self.say(format!("Could not open the workflow. {}", crate::plain::trouble(&e).text), cx),
        }
    }

    fn open_dialog(&mut self, cx: &mut Context<Self>) {
        let chosen = crate::file_dialog::open_files(crate::file_dialog::Purpose::OpenWorkflow, false, &self.last_dir(), cx);
        cx.spawn(async move |this, cx| {
            if let Some(path) = chosen.await.and_then(|paths| paths.into_iter().next()) {
                let other = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("png"));
                this.update(cx, |screen, cx| if other { cx.emit(StartEvent::OpenFile { path }) } else { screen.open_path(path, cx) }).ok();
            }
        })
        .detach();
    }

    /// The folder of the newest recent workflow, else the home folder (the Open dialog starts there).
    fn last_dir(&self) -> PathBuf {
        self.recent.first().and_then(|r| r.path.parent().map(std::path::Path::to_path_buf)).or_else(super::templates::examples_dir).or_else(std::env::home_dir).unwrap_or_default()
    }

    /// The recent workflows, newest first (File > Open Recent lists them too).
    pub fn recent(&self) -> &[Recent] {
        &self.recent
    }

    /// A graph file was opened or saved: put it first in the recent list.
    pub fn remember(&mut self, path: &std::path::Path, title: &str, cx: &mut Context<Self>) {
        let title = if title.is_empty() { graft_types::docfile::stem(path).unwrap_or_else(|| "Untitled".to_owned()) } else { title.to_owned() };
        self.push_recent(path, &title, cx);
        cx.notify();
    }

    /// A template that is being changed is no workflow to go on with.
    fn push_recent(&mut self, path: &std::path::Path, title: &str, cx: &App) {
        if !self.yours.read(cx).holds(&graft_types::docfile::canonical(path)) {
            self.recent = self.store.push(path, title);
        }
    }

    /// Workflow files went to another place: the recent list follows.
    pub fn files_moved(&mut self, from: &std::path::Path, to: &std::path::Path, cx: &mut Context<Self>) {
        self.recent = self.store.moved(from, to);
        cx.notify();
    }

    /// A run of the workflow at `path` made this picture.
    pub fn made(&mut self, path: &std::path::Path, picture: &std::path::Path, cx: &mut Context<Self>) {
        self.recent = self.store.made(path, picture);
        cx.notify();
    }

    pub(super) fn want_face(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.faces.want(path, cx, |this, path, face, cx| {
            this.faces.put(path, face, cx);
            cx.notify();
        });
    }

    fn say(&mut self, text: String, cx: &mut Context<Self>) {
        self.notice = Some(text);
        cx.notify();
    }

    // ---- the page ------------------------------------------------------------------------------

    fn go(&mut self, view: View, window: &mut Window, cx: &mut Context<Self>) {
        self.view = view;
        self.yours_shown = YOURS;
        self.clear_search(window, cx);
        self.follow.scroll.set_offset(Point::default());
        cx.notify();
    }

    /// The search field, made on first render (it needs a window).
    fn search_state(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search templates"));
        self.subscriptions.push(cx.subscribe(&state, |this, state, event: &InputEvent, cx| match event {
            InputEvent::Change => {
                this.query = state.read(cx).value().to_lowercase();
                this.yours_shown = YOURS;
                this.follow.scroll.set_offset(Point::default());
                cx.notify();
            }
            // Enter takes the best match.
            InputEvent::PressEnter { .. } if !this.query.trim().is_empty() => {
                if let Some(own) = this.found_yours(cx).into_iter().next() {
                    this.open_yours(&own, cx);
                } else if let Some(name) = this.found().first().map(|t| t.name.clone()) {
                    this.open_template(&name, cx);
                }
            }
            _ => {}
        }));
        self.search = Some(state.clone());
        state
    }

    fn clear_search(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(search) = self.search.clone().filter(|_| !self.query.is_empty()) else {
            return false;
        };
        search.update(cx, |s, cx| s.set_value("", window, cx));
        self.query.clear();
        cx.notify();
        true
    }

    /// The templates with every word of the search, the one called just that first, then those with all of them in the title.
    pub(super) fn found(&self) -> Vec<&Template> {
        let words: Vec<&str> = self.query.split_whitespace().collect();
        let has = |text: &str| words.iter().all(|w| text.contains(w));
        let mut found: Vec<&Template> = self.templates.iter().filter(|t| has(&t.key())).collect();
        let whole = words.join(" ");
        found.sort_by_key(|t| {
            let title = t.title.to_lowercase();
            (title != whole, !title.starts_with(&whole), !has(&title))
        });
        found
    }

    /// The same of the user's own; the newest first where nothing else tells them apart.
    pub(super) fn found_yours(&self, cx: &App) -> Vec<Own> {
        let words: Vec<&str> = self.query.split_whitespace().collect();
        let has = |text: &str| words.iter().all(|w| text.contains(w));
        let all = self.yours.read(cx).list().templates.iter().zip(&self.yours_words);
        let mut found: Vec<&Own> = all.filter(|(_, text)| has(text)).map(|(t, _)| t).collect();
        let whole = words.join(" ");
        found.sort_by_key(|t| {
            let title = t.title.to_lowercase();
            (title != whole, !title.starts_with(&whole), !has(&title))
        });
        found.into_iter().cloned().collect()
    }

    /// Good templates to begin with: one of each section in turn, never 3D.
    pub(super) fn picks(&self, cx: &App) -> Vec<&Template> {
        let sections: Vec<Section> = Section::ALL.into_iter().filter(|s| *s != Section::Models3d).collect();
        let mut by_section: Vec<Vec<&Template>> = vec![Vec::new(); sections.len()];
        // The card over them has its model already.
        let first = self.first_shown(cx).then(|| self.first_card()).flatten().map(|c| c.id.as_str());
        for card in self.library.cards.iter().filter(|c| c.pick && Some(c.id.as_str()) != first) {
            let template = template_of(card).and_then(|n| self.templates.iter().find(|t| t.name == n));
            if let Some(t) = template
                && let Some(ix) = sections.iter().position(|s| *s == Section::of(&t.tags))
            {
                by_section[ix].push(t);
            }
        }
        // One of each section, then the second of each.
        let most = by_section.iter().map(Vec::len).max().unwrap_or(0);
        let turns = (0..most).flat_map(|n| by_section.iter().filter_map(move |s| s.get(n).copied()));
        turns.collect()
    }

    fn sections(&self) -> Vec<(Section, usize)> {
        let count = |s: Section| self.templates.iter().filter(|t| Section::of(&t.tags) == s).count();
        Section::ALL.into_iter().map(|s| (s, count(s))).filter(|(_, n)| *n > 0).collect()
    }

    fn nav_row(&self, id: SharedString, glyph: Icon, label: &'static str, on: bool) -> Stateful<Div> {
        let selector = id.clone();
        div()
            .id(id)
            .debug_selector(move || selector.to_string())
            .role(Role::Button)
            .aria_label(label)
            .aria_selected(on)
            .tab_index(0)
            .flex_none()
            .h(theme::px_size(tk::Size::ListRow))
            .px(theme::px_space(tk::Space::S))
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(transparent_black())
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .cursor_pointer()
            .when(on, |d| d.bg(theme::hsla(tk::selection_wash())))
            .when(!on, |d| d.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal)))))
            .child(icon(glyph, tk::Size::Icon, if on { tk::ColorRole::Foreground } else { tk::ColorRole::Muted }))
            .child(div().flex_1().min_w_0().truncate().child(label))
    }

    fn nav(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let searching = !self.query.trim().is_empty();
        let on = |v: View| !searching && self.view == v;
        let rule = || div().flex_none().h(theme::px_size(tk::Size::Hairline)).m(theme::px_space(tk::Space::S)).bg(theme::color(tk::ColorRole::Border));
        let sections = self.sections().into_iter().map(|(s, n)| {
            self.nav_row(format!("start-section {}", s.title()).into(), s.icon(), s.title(), on(View::One(s)))
                .pl(theme::px_space(tk::Space::Xl))
                .when(!on(View::One(s)), |d| d.text_color(theme::color(tk::ColorRole::Muted)))
                .aria_label(SharedString::from(format!("{}, {n} templates", s.title())))
                .child(div().flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(n.to_string()))
                .on_click(cx.listener(move |this, _, window, cx| this.go(View::One(s), window, cx)))
        });
        let count = self.yours.read(cx).list().templates.len();
        let mine = (!self.yours.read(cx).is_empty()).then(|| {
            self.nav_row("start-yours".into(), Icon::Star, "Yours", on(View::Yours))
                .pl(theme::px_space(tk::Space::Xl))
                .when(!on(View::Yours), |d| d.text_color(theme::color(tk::ColorRole::Muted)))
                .aria_label(SharedString::from(format!("Yours, {count} templates of your own")))
                .child(div().flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(count.to_string()))
                .on_click(cx.listener(|this, _, window, cx| this.go(View::Yours, window, cx)))
        });
        let pages: Vec<_> = PageKind::ALL
            .into_iter()
            .map(|page| {
                let action = page.action();
                self.nav_row(format!("start-page {}", page.title()).into(), page.icon(), page.title(), false)
                    .on_click(move |_, window, cx| window.dispatch_action(action.boxed_clone(), cx))
            })
            .collect();
        let go = |id: &'static str, glyph, label, action: Box<dyn Action>| {
            self.nav_row(id.into(), glyph, label, false).on_click(move |_, window, cx| window.dispatch_action(action.boxed_clone(), cx))
        };
        let ask = crate::panels::PanelKind::Assistant.enabled().then(|| {
            let ask = actions::AskAssistant { text: String::new(), nodes: Vec::new() };
            go("start-assistant", Icon::Chat, "Ask the Assistant…", Box::new(ask))
        });
        let agents = actions::ShowPreferences { page: crate::prefs::Page::Agents };
        div()
            .id("start-nav")
            .role(Role::Navigation)
            .aria_label("Start")
            .w(theme::scaled(tk::library::SIDE_WIDTH))
            .h_full()
            .flex_none()
            .flex()
            .flex_col()
            .p(theme::px_space(tk::Space::S))
            .pt(theme::px_space(tk::Space::M))
            .overflow_y_scroll()
            .bg(theme::color(tk::ColorRole::Surface))
            .border_r_1()
            .border_color(theme::color(tk::ColorRole::Divider))
            .child(self.nav_row("start-home".into(), Icon::Frame, "Start", on(View::Home)).on_click(cx.listener(|this, _, window, cx| this.go(View::Home, window, cx))))
            .children(mine)
            .children(sections)
            .when(!pages.is_empty(), |d| d.child(rule()).children(pages))
            .child(div().flex_1().min_h(theme::px_space(tk::Space::L)))
            .children(ask)
            .child(go("start-agent", Icon::Plug, "Connect an AI agent…", Box::new(agents)))
            .child(go("start-tour", Icon::Info, "Take the tour", Box::new(crate::help::ShowTour)))
            .child(go("start-docs", Icon::OpenExternal, "Documentation", Box::new(actions::OpenDocumentation)))
    }

    /// The same sections over a narrow page.
    fn chips(&self, cx: &mut Context<Self>) -> Div {
        let searching = !self.query.trim().is_empty();
        let chip = |label: &'static str, view: View, cx: &mut Context<Self>| {
            let on = !searching && self.view == view;
            div()
                .id(SharedString::from(format!("start-chip {label}")))
                .role(Role::Button)
                .aria_label(label)
                .aria_selected(on)
                .tab_index(0)
                .h(theme::px_size(tk::Size::Control))
                .px(theme::px_space(tk::Space::M))
                .flex()
                .items_center()
                .rounded(theme::px_radius(tk::Radius::Full))
                .border_1()
                .border_color(theme::color(if on { tk::ColorRole::Accent } else { tk::ColorRole::BorderHover }))
                .when(on, |d| d.bg(theme::hsla(tk::selection_wash())))
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
                .cursor_pointer()
                .child(label)
                .on_click(cx.listener(move |this, _, window, cx| this.go(view, window, cx)))
        };
        let mut row = div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xs)).child(chip("Start", View::Home, cx));
        if !self.yours.read(cx).is_empty() {
            row = row.child(chip("Yours", View::Yours, cx));
        }
        for (s, _) in self.sections() {
            row = row.child(chip(s.title(), View::One(s), cx));
        }
        for page in PageKind::ALL {
            let action = page.action();
            let open = link_text(format!("start-page {}", page.title()), page.title(), tk::ColorRole::AccentHover);
            let open = crate::widgets::with_icon(open, page.icon(), tk::ColorRole::AccentHover);
            row = row.child(open.on_click(move |_, window, cx| window.dispatch_action(action.boxed_clone(), cx)));
        }
        row
    }

    fn header(&mut self, narrow: bool, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let new = self.recent.is_empty();
        let count = |n: usize| if n == 1 { "1 template".to_owned() } else { format!("{n} templates") };
        let query = self.query.trim();
        let mine = self.yours.read(cx).list().templates.len();
        let (title, about) = match self.view {
            _ if !query.is_empty() => ("Templates", format!("{} with “{query}”.", count(self.found().len() + self.found_yours(cx).len()))),
            View::Home if new => ("Welcome to Graft", "Pictures, video, music and speech, made on this PC.".to_owned()),
            View::Home => ("Start", "Your last workflows, and templates for new ones.".to_owned()),
            View::Yours => ("Yours", format!("{} of your own, the newest first.", count(mine))),
            View::All => ("Templates", format!("{}, by what they make.", count(self.templates.len() + mine))),
            View::One(s) => (s.title(), format!("{}.", count(self.templates.iter().filter(|t| Section::of(&t.tags) == s).count()))),
        };
        let search = self.search_state(window, cx);
        let field = div()
            .id("start-search")
            // Escape in the field clears it; in an empty one it goes on, and closes the page.
            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if event.keystroke.key == "escape" && this.clear_search(window, cx) {
                    cx.stop_propagation();
                }
            }))
            .map(|d| if narrow { d.w_full() } else { d.w(theme::scaled(tk::start::SEARCH)) })
            .child(Input::new(&search).large().rounded(theme::px_radius(tk::Radius::Medium)).prefix(icon(Icon::Search, tk::Size::IconSmall, tk::ColorRole::Faint)));
        let (wide, field) = if narrow { (None, Some(field)) } else { (Some(field), None) };
        let words = div()
            .flex_1()
            .min_w(theme::scaled(tk::start::RECENT))
            .child(div().id("start-title").role(Role::Heading).type_role(tk::TypeRole::PageTitle).child(title))
            .child(div().id("start-about").role(Role::Status).aria_label(SharedString::from(about.clone())).text_color(theme::color(tk::ColorRole::Muted)).child(about));
        // As tall as the search field.
        let tall = theme::px_size(tk::Size::ListRow);
        let buttons = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .children(wide)
            .child(button("start-open", "Open…", ButtonKind::Secondary, true).h(tall).on_click(cx.listener(|this, _, _, cx| this.open_dialog(cx))))
            .child(
                with_icon(button("start-new", "New workflow", ButtonKind::Secondary, true), Icon::Plus, tk::ColorRole::Foreground)
                    .h(tall)
                    .on_click(cx.listener(|this, _, _, cx| this.open_blank(cx))),
            );
        div()
            .flex()
            .flex_wrap()
            .items_start()
            .gap(theme::px_space(tk::Space::M))
            .child(words)
            .child(buttons)
            .children(field)
    }

    fn cards<'a>(&self, name: &'static str, all: impl IntoIterator<Item = &'a Template>, width: Pixels, window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let (cols, each) = columns(width, tk::start::CARD);
        let cards: Vec<_> = all.into_iter().map(|t| self.template_card(t, (cols, each), window, cx)).collect();
        grid(name, cols).children(cards)
    }

    /// Cards of the user's own templates: the first `most`.
    fn yours_cards(&self, name: &'static str, all: &[Own], most: usize, width: Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let (cols, each) = columns(width, tk::start::CARD);
        let cards: Vec<_> = all.iter().take(most).map(|t| self.yours_card(t, (cols, each), cx)).collect();
        grid(name, cols).children(cards)
    }

    /// All of `all`, a part at a time.
    fn yours_part(&self, all: &[Own], width: Pixels, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let mut parts = vec![self.yours_cards("Templates of your own", all, self.yours_shown, width, cx).into_any_element()];
        let left = all.len().saturating_sub(self.yours_shown);
        if left > 0 {
            let more = button("start-more", format!("Show {} more", left.min(YOURS)), ButtonKind::Secondary, true).on_click(cx.listener(|this, _, _, cx| {
                this.yours_shown += YOURS;
                cx.notify();
            }));
            parts.push(div().flex().child(more).into_any_element());
        }
        parts
    }

    /// The files in the folder that are no templates, each with the reason.
    fn broken_lines(&self, cx: &App) -> Vec<AnyElement> {
        let list = self.yours.read(cx).list().clone();
        let line = |b: &graft_core::templates::own::Broken| {
            let text = SharedString::from(format!("“{}” is no template Graft can read: {}", b.title, b.why));
            let menu = (self.yours.clone(), b.clone());
            div()
                .id(SharedString::from(format!("broken {}", b.title)))
                .role(Role::Note)
                .aria_label(text.clone())
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(icon(Icon::Warning, tk::Size::IconSmall, tk::ColorRole::Warn))
                .child(div().min_w_0().child(text))
                .on_mouse_down(MouseButton::Right, move |e, window, cx| {
                    let (yours, b) = &menu;
                    crate::popup::open(yours::file_items(yours, &b.path, &b.title), e.position, window, cx);
                })
                .into_any_element()
        };
        list.broken.iter().map(line).collect()
    }

    /// How to have templates of one's own, while there are none.
    fn how_to_have_yours(&self, cx: &App) -> Option<AnyElement> {
        const HOW: &str = "Your own workflows can be templates too: right-click a workflow's tab and choose Save as Template…";
        let line = || div().id("start-how").debug_selector(|| "start-how".into()).role(Role::Note).aria_label(HOW).text_color(theme::color(tk::ColorRole::Muted)).child(HOW);
        self.yours.read(cx).is_empty().then(|| line().into_any_element())
    }

    fn home(&mut self, width: Pixels, window: &Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let mut parts: Vec<AnyElement> = Vec::new();
        if !self.recent.is_empty() {
            let (cols, _) = columns(width, tk::start::RECENT);
            // One row of a wide page, two of a narrow one; the panel lists them all.
            let shown = recent_shown(cols);
            let cards: Vec<_> = self.recent.iter().take(shown).map(|r| self.recent_card(r, cols, cx)).collect();
            let all = link_text("start-workflows", "All workflows", tk::ColorRole::AccentHover)
                .on_click(|_, window, cx| window.dispatch_action(Box::new(actions::ShowWorkflows), cx));
            parts.push(heading("Go on with", Some(all)).into_any_element());
            parts.push(grid("Last workflows", cols).children(cards).into_any_element());
        }
        let list = self.yours.read(cx).list().clone();
        if !list.templates.is_empty() {
            let (cols, _) = columns(width, tk::start::CARD);
            let all = link_text("start-all-yours", "All of yours", tk::ColorRole::AccentHover)
                .on_click(cx.listener(|this, _, window, cx| this.go(View::Yours, window, cx)));
            let most = cols.max(2);
            parts.push(heading("Yours", (list.templates.len() > most).then_some(all)).into_any_element());
            parts.push(self.yours_cards("Templates of your own", &list.templates, most, width, cx).into_any_element());
        }
        if self.first_shown(cx) {
            parts.extend(self.first_picture(width, window, cx).map(IntoElement::into_any_element));
        }
        let all = link_text("start-all", format!("All {} templates", self.templates.len() + list.templates.len()), tk::ColorRole::AccentHover)
            .on_click(cx.listener(|this, _, window, cx| this.go(View::All, window, cx)));
        let mut picks = self.picks(cx);
        // Whole rows.
        let (cols, _) = columns(width, tk::start::CARD);
        let rows = picks.len().min(PICKS.next_multiple_of(cols)) / cols;
        picks.truncate((rows * cols).max(cols));
        if picks.is_empty() {
            // The library is not read yet, or there is no engine: the plain list is there at once.
            let some = self.templates.iter().filter(|t| t.tags.iter().any(|t| t == "starter")).take(PICKS);
            parts.push(heading("Templates", Some(all)).into_any_element());
            parts.push(self.cards("Templates to begin with", some, width, window, cx).into_any_element());
        } else {
            parts.push(heading("Good first choices", Some(all)).into_any_element());
            parts.push(self.cards("Templates to begin with", picks, width, window, cx).into_any_element());
        }
        parts.extend(self.how_to_have_yours(cx));
        parts
    }

    fn listing(&self, width: Pixels, window: &Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        if !self.query.trim().is_empty() {
            let (found, mine) = (self.found(), self.found_yours(cx));
            if found.is_empty() && mine.is_empty() {
                let clear = button("start-clear", "Clear the search", ButtonKind::Secondary, true)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.clear_search(window, cx);
                    }));
                let none = div()
                    .flex()
                    .flex_col()
                    .items_start()
                    .gap(theme::px_space(tk::Space::M))
                    .child("No template has all of these words. Try fewer, or the name of a model.")
                    .child(clear);
                return vec![none.into_any_element()];
            }
            let mut parts = Vec::new();
            if !mine.is_empty() {
                parts.push(heading("Yours", None).into_any_element());
                parts.extend(self.yours_part(&mine, width, cx));
            }
            if !found.is_empty() {
                // One heading only says something beside the other.
                parts.extend((!mine.is_empty()).then(|| heading("From Graft", None).into_any_element()));
                parts.push(self.cards("Templates found", found, width, window, cx).into_any_element());
            }
            return parts;
        }
        let list = self.yours.read(cx).list().clone();
        let of = |s: Section| self.templates.iter().filter(move |t| Section::of(&t.tags) == s);
        match self.view {
            View::One(s) => vec![self.cards(s.title(), of(s), width, window, cx).into_any_element()],
            View::Yours => {
                let mut parts = self.yours_part(&list.templates, width, cx);
                parts.extend(self.broken_lines(cx));
                parts.extend(self.how_to_have_yours(cx));
                parts
            }
            _ => {
                let mut parts = Vec::new();
                if !self.yours.read(cx).is_empty() {
                    parts.push(heading("Yours", None).into_any_element());
                    parts.extend(self.yours_part(&list.templates, width, cx));
                    parts.extend(self.broken_lines(cx));
                }
                for (s, _) in self.sections() {
                    parts.push(heading(s.title(), None).into_any_element());
                    parts.push(self.cards(s.title(), of(s), width, window, cx).into_any_element());
                }
                parts.extend(self.how_to_have_yours(cx));
                parts
            }
        }
    }
}

impl Render for StartScreen {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let narrow = self.width < theme::scaled(tk::start::NARROW);
        let nav = if narrow { Pixels::ZERO } else { theme::scaled(tk::library::SIDE_WIDTH) };
        let pad = theme::px_space(if narrow { tk::Space::L } else { tk::Space::Xxl });
        let width = (self.width - nav - pad * 2.0).min(theme::scaled(tk::start::CONTENT_MAX)).max(px(1.0));
        let header = self.header(narrow, window, cx);
        let parts = match self.view {
            View::Home if self.query.trim().is_empty() => self.home(width, window, cx),
            _ => self.listing(width, window, cx),
        };
        let notice = self.notice.clone().map(|text| {
            let text = SharedString::from(text);
            div().id("start-notice").role(Role::Alert).aria_label(text.clone()).text_color(theme::color(tk::ColorRole::Error)).child(text)
        });
        let body = div()
            .w(width)
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .py(theme::px_space(tk::Space::Xl))
            .child(header)
            .when(narrow, |d| d.child(self.chips(cx)))
            .children(notice)
            .children(parts);
        let view = cx.entity().downgrade();
        let drawn = self.width;
        // How wide the page is decides how it stands: known after its first layout.
        let measure = canvas(
            move |bounds, window, cx| {
                if bounds.size.width != drawn {
                    window.defer(cx, move |_, cx| {
                        view.update(cx, |this, cx| {
                            this.width = bounds.size.width;
                            cx.notify();
                        })
                        .ok();
                    });
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0();
        div()
            .id("start-screen")
            .key_context(ctx::START)
            .track_focus(&self.focus)
            .role(Role::Main)
            .aria_label("Start")
            .absolute()
            .inset_0()
            .flex()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .occlude()
            .on_key_down(cx.listener(|_, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "escape" {
                    cx.emit(StartEvent::Dismissed);
                }
            }))
            .child(measure)
            .when(!narrow, |d| d.child(self.nav(cx)))
            .child(
                div()
                    .id("start-body")
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .px(pad)
                    .overflow_y_scroll()
                    .track_scroll(&self.follow.scroll)
                    .child(body),
            )
    }
}
