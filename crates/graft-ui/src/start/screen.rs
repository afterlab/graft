//! The start screen view: new, open, recent graphs and the template cards.

use gpui_kit::*;
use graft_graph::GraphDoc;
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

use super::recent::{Recent, RecentStore};
use super::templates::{Template, templates};
use crate::actions::ctx;
use crate::bridge::EngineBridge;
use crate::editor::{MAX_GRAPH_BYTES, read_bounded};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, section_title, text_button};

/// What the user chose on the start screen.
#[derive(Clone, Debug)]
pub enum StartEvent {
    /// Open this graph as a new document (`source` is its file when it came from one).
    Open { graph: Arc<GraphDoc>, source: Option<PathBuf> },
    /// A workflow bundle or a PNG with a workflow: the shell opens it as File > Open does.
    OpenFile { path: PathBuf },
    /// "Connect an AI agent…": Preferences > Agents and Approvals (the command and configurations to copy).
    ConnectAgent,
    /// The screen was closed without a choice.
    Dismissed,
}

pub struct StartScreen {
    bridge: Entity<EngineBridge>,
    templates: Vec<Template>,
    recent: Vec<Recent>,
    store: RecentStore,
    notice: Option<(bool, String)>,
    focus: FocusHandle,
}

impl EventEmitter<StartEvent> for StartScreen {}

impl StartScreen {
    pub fn new(bridge: Entity<EngineBridge>, store: RecentStore, cx: &mut Context<Self>) -> Self {
        let recent = store.load();
        Self { bridge, templates: templates(), recent, store, notice: None, focus: cx.focus_handle() }
    }

    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus
    }

    /// Re-read the recent list (the screen is shown again after opening something).
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.recent = self.store.load();
        self.notice = None;
        cx.notify();
    }

    fn models(&self, cx: &App) -> Vec<graft_registry::ModelEntry> {
        self.bridge.read(cx).engine().map(|e| e.models().list(&graft_registry::ModelQuery::default())).unwrap_or_default()
    }

    fn open_template(&mut self, ix: usize, cx: &mut Context<Self>) {
        let Some(template) = self.templates.get(ix) else { return };
        let graph = template.instantiate(&self.models(cx));
        cx.emit(StartEvent::Open { graph: Arc::new(graph), source: None });
    }

    fn open_blank(&mut self, cx: &mut Context<Self>) {
        let id = uuid::Uuid::now_v7();
        let text = format!(r#"{{"format":"graft.graph","version":1,"id":"{id}","nodes":{{}}}}"#);
        match GraphDoc::load(&text) {
            Ok(graph) => cx.emit(StartEvent::Open { graph: Arc::new(graph), source: None }),
            Err(e) => self.say(false, format!("Could not make an empty graph: {e}"), cx),
        }
    }

    /// Read a graph file the user picked: bounded, parsed, remembered.
    pub fn open_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let path = graft_types::docfile::canonical(path);
        let loaded = read_bounded(&path, MAX_GRAPH_BYTES, "a graph").and_then(|text| GraphDoc::load(&text).map_err(|e| format!("{}: {e}", path.display())));
        match loaded {
            Ok(graph) => {
                let title = if graph.meta.title.is_empty() { graft_types::docfile::stem(&path).unwrap_or_else(|| "Graph".to_owned()) } else { graph.meta.title.clone() };
                self.recent = self.store.push(&path, &title);
                cx.emit(StartEvent::Open { graph: Arc::new(graph), source: Some(path) });
            }
            Err(e) => self.say(false, format!("Could not open the graph: {e}"), cx),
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
        let title = if title.is_empty() { graft_types::docfile::stem(path).unwrap_or_else(|| "Graph".to_owned()) } else { title.to_owned() };
        self.recent = self.store.push(path, &title);
        cx.notify();
    }

    /// Workflow files went to another place: the recent list follows.
    pub fn files_moved(&mut self, from: &std::path::Path, to: &std::path::Path, cx: &mut Context<Self>) {
        self.recent = self.store.moved(from, to);
        cx.notify();
    }

    fn say(&mut self, ok: bool, text: String, cx: &mut Context<Self>) {
        self.notice = Some((ok, text));
        cx.notify();
    }

    fn card(&self, ix: usize, t: &Template, cx: &mut Context<Self>) -> Stateful<Div> {
        let tags = t.tags.iter().fold(div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xxs)), |d, tag| d.child(chip(crate::display::tag(tag), tk::ColorRole::Muted)));
        div()
            .id(("template", ix))
            .w(theme::px_size(tk::Size::StartCardWidth))
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .cursor_pointer()
            .hover(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_click(cx.listener(move |this, _, _, cx| this.open_template(ix, cx)))
            .child(div().type_role(tk::TypeRole::Title).child(t.title.clone()))
            .child(div().text_color(theme::color(tk::ColorRole::Muted)).child(t.description.clone()))
            .children((!t.needs.is_empty()).then(|| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child(format!("Needs: {}", t.needs.join(", ")))))
            .child(tags)
    }
}

impl Render for StartScreen {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let cards = (0..self.templates.len()).fold(div().flex().flex_wrap().gap(theme::px_space(tk::Space::M)), |d, ix| {
            let card = self.card(ix, &self.templates[ix].clone(), cx);
            d.child(card)
        });
        let mut recent = div().flex().flex_col().gap(theme::px_space(tk::Space::Xxs));
        if self.recent.is_empty() {
            recent = recent.child(div().text_color(theme::color(tk::ColorRole::Faint)).child("Graphs you open appear here."));
        }
        for (ix, r) in self.recent.iter().enumerate() {
            let path = r.path.clone();
            recent = recent.child(
                div()
                    .id(("recent", ix))
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .px(theme::px_space(tk::Space::S))
                    .h(theme::px_size(tk::Size::ListRow))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
                    .on_click(cx.listener(move |this, _, _, cx| this.open_path(path.clone(), cx)))
                    .child(icon(Icon::Tree, tk::Size::IconSmall, tk::ColorRole::Muted))
                    .child(div().flex_none().child(super::templates::display_name(Some(&r.path), &r.title, super::templates::is_shipped(&r.path))))
                    .child(div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child(r.path.display().to_string())),
            );
        }
        let notice = self.notice.clone().map(|(ok, text)| {
            div().text_color(theme::color(if ok { tk::ColorRole::Ok } else { tk::ColorRole::Error })).child(text)
        });
        let body = div()
            .id("start-body")
            .w_full()
            .max_w(theme::px_size(tk::Size::StartContentMax))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .p(theme::px_space(tk::Space::Xl))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(icon(Icon::Brand, tk::Size::IconLarge, tk::ColorRole::Foreground))
                    .child(div().type_role(tk::TypeRole::Title).child("Start"))
                    .child(div().flex_1())
                    .child(text_button("start-new", "New graph", false, true).on_click(cx.listener(|this, _, _, cx| this.open_blank(cx))))
                    .child(text_button("start-open", "Open...", false, true).on_click(cx.listener(|this, _, _, cx| this.open_dialog(cx))))
                    .child(text_button("start-close", "Close", false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(StartEvent::Dismissed)))),
            )
            .children(crate::panels::PanelKind::Assistant.enabled().then(|| {
                div()
                    .id("start-assistant")
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .cursor_pointer()
                    .on_click(|_, window, cx| crate::assistant::ask(crate::assistant::Ask::blank(), window, cx))
                    .child(icon(Icon::Chat, tk::Size::IconSmall, tk::ColorRole::Accent))
                    .child(div().flex_none().text_color(theme::color(tk::ColorRole::Accent)).child("Ask the Assistant…"))
                    .child(div().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().text_color(theme::color(tk::ColorRole::Muted)).child("Describe what you want in plain words. It runs on this PC and sends nothing anywhere."))
            }))
            .child(
                div()
                    .id("start-library")
                    .debug_selector(|| "start-library".into())
                    .role(Role::Button)
                    .aria_label("Browse the Model library")
                    .tab_index(0)
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border_1()
                    .border_color(transparent_black())
                    .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
                    .cursor_pointer()
                    .on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::ShowModelLibrary), cx))
                    .child(icon(Icon::Stack, tk::Size::IconSmall, tk::ColorRole::Accent))
                    .child(div().flex_none().text_color(theme::color(tk::ColorRole::Accent)).child("Browse the Model library…"))
                    .child(div().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().text_color(theme::color(tk::ColorRole::Muted)).child("Models for pictures, video, music and speech. Try one with one press.")),
            )
            .child(
                div()
                    .id("start-agent")
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .cursor_pointer()
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(StartEvent::ConnectAgent)))
                    .child(icon(Icon::Plug, tk::Size::IconSmall, tk::ColorRole::Accent))
                    .child(div().flex_none().text_color(theme::color(tk::ColorRole::Accent)).child("Connect an AI agent…"))
                    .child(div().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().text_color(theme::color(tk::ColorRole::Muted)).child("Claude Code, Codex or any MCP client can build, edit and run graphs in this window.")),
            )
            .children(notice)
            .child(section_title("Templates"))
            .child(cards)
            .child(section_title("Recent"))
            .child(recent);
        div()
            .id("start-screen")
            .key_context(ctx::START)
            .track_focus(&self.focus)
            .absolute()
            .inset_0()
            .flex()
            .justify_center()
            // The body keeps its own height; stretched to the window's it left nothing to scroll.
            .items_start()
            .overflow_y_scroll()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .occlude()
            .on_key_down(cx.listener(|_, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "escape" {
                    cx.emit(StartEvent::Dismissed);
                }
            }))
            .child(body)
    }
}
