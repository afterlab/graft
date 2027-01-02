//! The Templates panel: the starter templates and the shipped examples in one folded group for each model family,
//! the technical tests last, with one search. Opening one makes a new workflow.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::templates::own::{Own, OwnList};
use graft_tokens as tk;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use super::families;
use super::folds::Folds;
use super::scan::{self, Example};
use crate::bridge::EngineBridge;
use crate::canvas::CanvasView;
use crate::icons::Icon;
use crate::panels::PanelKind;
use crate::popup::{self, Item};
use crate::rows;
use crate::start::templates::{Template, needs_of, templates};
use crate::start::yours::{self, Yours};
use crate::theme::{self, StyledExt};
use crate::widgets::message;

/// The group of the user's own templates, the first one.
const YOURS: &str = "Yours";

/// What is selected: a template by name, or an example by its file.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pick {
    Group(&'static str),
    /// One of the user's own, by its file; or a file there that is none.
    Own(PathBuf),
    Broken(PathBuf),
    Template(String),
    Example(PathBuf),
}

/// One line of the list.
enum Line {
    Heading {
        group: &'static str,
        count: usize,
        open: bool,
    },
    Entry {
        pick: Pick,
        title: String,
        /// The tooltip: what it is, and what it needs or where it is.
        about: String,
    },
}

impl Line {
    fn pick(&self) -> Pick {
        match self {
            Line::Heading { group, .. } => Pick::Group(group),
            Line::Entry { pick, .. } => pick.clone(),
        }
    }

    /// Whether the line is open, when it folds.
    fn open(&self) -> Option<bool> {
        match self {
            Line::Heading { open, .. } => Some(*open),
            Line::Entry { .. } => None,
        }
    }
}

pub struct TemplatesPanel {
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    graph: Entity<CanvasView>,
    templates: Vec<Template>,
    yours: Entity<Yours>,
    examples: Vec<Example>,
    /// Where the selected row was drawn: the menu of the keyboard opens there.
    row_at: Rc<Cell<Point<Pixels>>>,
    folds: Folds,
    /// The title of the workflow on screen, and the group held open for it.
    current: String,
    shown: Option<&'static str>,
    query: String,
    search: Option<Entity<InputState>>,
    selected: Option<Pick>,
    /// The line that was clicked: its description stays away while the pointer rests on it.
    opened: Option<Pick>,
    scroll: UniformListScrollHandle,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for TemplatesPanel {}

impl TemplatesPanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        graph: Entity<CanvasView>,
        cx: &mut Context<Self>,
    ) -> Self {
        let ui_dir = bridge.read(cx).engine().map(|e| e.config.ui_folder());
        let yours = yours::of(&bridge, cx);
        let follow = cx.observe(&yours, |this: &mut Self, _, cx| {
            this.show_current(cx);
            cx.notify();
        });
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            graph,
            yours,
            row_at: Rc::default(),
            templates: templates(),
            examples: Vec::new(),
            folds: Folds::load(ui_dir),
            current: String::new(),
            shown: None,
            query: String::new(),
            search: None,
            selected: None,
            opened: None,
            scroll: UniformListScrollHandle::new(),
            subscriptions: vec![follow],
        };
        panel.reload(cx);
        panel
    }

    /// Reads the examples folder (off the UI thread).
    fn reload(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let examples = cx
                .background_executor()
                .spawn(async { scan::examples() })
                .await;
            this.update(cx, |panel, cx| {
                panel.examples = examples;
                panel.show_current(cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn lines(&self, cx: &App) -> Vec<Line> {
        // Graft's groups begin folded, the user's own open.
        let open =
            |group: &str| self.shown == Some(group) || self.folds.is_open(group, group == YOURS);
        self.every_line(&open, &self.query, cx)
    }

    fn every_line(&self, open: &dyn Fn(&str) -> bool, query: &str, cx: &App) -> Vec<Line> {
        let mut lines = own_lines(self.yours.read(cx).list(), open, query);
        lines.extend(list(&self.examples, &self.templates, open, query));
        lines
    }

    fn own(&self, path: &Path, cx: &App) -> Option<Own> {
        let list = self.yours.read(cx).list();
        list.templates.iter().find(|t| t.path == path).cloned()
    }

    /// What the list shows.
    #[cfg(test)]
    pub(crate) fn rows(&self, cx: &App) -> Vec<String> {
        let text = |line: Line| match line {
            Line::Heading { group, count, .. } => format!("{group} ({count})"),
            Line::Entry { title, .. } => title,
        };
        self.lines(cx).into_iter().map(text).collect()
    }

    /// The titles of the groups that are open.
    #[cfg(test)]
    pub fn open_groups(&self, cx: &App) -> Vec<&'static str> {
        let open = |l: Line| match l {
            Line::Heading {
                group, open: true, ..
            } => Some(group),
            _ => None,
        };
        self.lines(cx).into_iter().filter_map(open).collect()
    }

    /// Fold or unfold a group. A search shows all it finds, so it leaves the folds alone.
    fn fold(&mut self, group: &'static str, open: bool, cx: &mut Context<Self>) {
        if self.query.trim().is_empty() {
            if self.shown == Some(group) {
                self.shown = None;
            }
            self.folds.set(group, !open);
            cx.notify();
        }
    }

    /// The workflow on screen changed. One made from a template has the template's title until it is saved: its
    /// line is selected, its group held open and scrolled into view.
    pub fn set_current(&mut self, path: Option<PathBuf>, title: String, cx: &mut Context<Self>) {
        let title = if path.is_some() { String::new() } else { title };
        if self.current != title {
            self.current = title;
            self.show_current(cx);
        }
    }

    fn show_current(&mut self, cx: &mut Context<Self>) {
        let all = self.every_line(&|_| true, "", cx);
        let mut group = None;
        let mut found = None;
        for line in all {
            match line {
                Line::Heading { group: g, .. } => group = Some(g),
                Line::Entry { pick, title, .. } if title == self.current => {
                    found = Some(pick);
                    break;
                }
                Line::Entry { .. } => {}
            }
        }
        self.shown = group.filter(|_| found.is_some());
        cx.notify();
        if found.is_none() {
            return;
        }
        self.selected = found;
        if self.query.trim().is_empty() {
            let at = |l: &Line| matches!(l, Line::Entry { pick, .. } if Some(pick) == self.selected.as_ref());
            if let Some(ix) = self.lines(cx).iter().position(at) {
                self.scroll.scroll_to_item(ix, ScrollStrategy::Center);
            }
        }
    }

    /// Move the selection by one line (arrow keys).
    fn step(&mut self, by: isize, cx: &mut Context<Self>) {
        let picks: Vec<Pick> = self.lines(cx).iter().map(Line::pick).collect();
        let at = picks.iter().position(|p| Some(p) == self.selected.as_ref());
        let last = picks.len().saturating_sub(1);
        let next = at.map_or(0, |at| at.saturating_add_signed(by).min(last));
        if let Some(pick) = picks.into_iter().nth(next) {
            self.scroll.scroll_to_item(next, ScrollStrategy::Nearest);
            self.selected = Some(pick);
            cx.notify();
        }
    }

    /// Right and Left, as in every tree.
    fn turn(&mut self, key: &str, cx: &mut Context<Self>) {
        let lines = self.lines(cx);
        let at = lines.iter().position(|l| Some(l.pick()) == self.selected);
        let Some(at) = at else { return };
        match (rows::turn(key, lines[at].open()), &lines[at]) {
            (Some(rows::Turn::Open), Line::Heading { group, .. }) => self.fold(group, false, cx),
            (Some(rows::Turn::Close), Line::Heading { group, .. }) => self.fold(group, true, cx),
            (Some(rows::Turn::In), _) => self.step(1, cx),
            (Some(rows::Turn::Out), Line::Entry { .. }) => {
                let up = lines[..at].iter().rposition(|l| l.open().is_some());
                self.step(up.map_or(0, |up| up as isize - at as isize), cx)
            }
            _ => {}
        }
    }

    /// The search field, made on first render (it needs a window).
    fn search_state(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search templates"));
        self.subscriptions
            .push(cx.subscribe(&state, |this, state, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.query = state.read(cx).value().to_string().to_lowercase();
                    this.scroll.scroll_to_item(0, ScrollStrategy::Top);
                    if this.query.is_empty() {
                        this.show_current(cx);
                    }
                    cx.notify();
                }
            }));
        self.search = Some(state.clone());
        state
    }

    /// A new workflow from a template (model slots filled from the installed files) or an example, in the preview
    /// tab or in a tab that stays.
    fn open(&mut self, pick: &Pick, preview: bool, window: &mut Window, cx: &mut Context<Self>) {
        let made = match pick {
            Pick::Group(_) => return,
            Pick::Own(path) => {
                if let Some(own) = self.own(path, cx) {
                    let yours = self.yours.clone();
                    // After this update: what opens it reads this panel's list.
                    window.defer(cx, move |window, cx| {
                        yours::open(&yours, &own, preview, window, cx)
                    });
                }
                return;
            }
            Pick::Broken(path) => {
                let list = self.yours.read(cx).list().clone();
                if let Some(b) = list.broken.iter().find(|b| b.path == *path) {
                    let text = format!("“{}” is no template Graft can read: {}", b.title, b.why);
                    self.graph.update(cx, |g, cx| g.tell(text, cx));
                }
                return;
            }
            Pick::Template(name) => self.templates.iter().find(|t| t.name == *name).map(|t| {
                let engine = self.bridge.read(cx).engine();
                let models = engine
                    .map(|e| e.models().list(&graft_registry::ModelQuery::default()))
                    .unwrap_or_default();
                Ok((t.instantiate(&models), name.clone()))
            }),
            Pick::Example(path) => Some(
                self.graph
                    .read(cx)
                    .copy_of(path)
                    .map(|doc| (doc, path.display().to_string())),
            ),
        };
        match made {
            Some(Ok((graph, name))) => {
                let graph = Arc::new(graph);
                window.dispatch_action(
                    Box::new(crate::actions::OpenTemplate {
                        graph,
                        name,
                        preview,
                    }),
                    cx,
                );
            }
            Some(Err(e)) => self.graph.update(cx, |g, cx| {
                g.tell(format!("Could not open the example: {e}"), cx)
            }),
            None => {}
        }
    }

    /// The right-click menu of a row.
    fn menu(&self, pick: &Pick, cx: &mut Context<Self>) -> Vec<Item> {
        let (me, it) = (cx.entity(), pick.clone());
        let open = move |window: &mut Window, cx: &mut App| {
            me.update(cx, |this, cx| this.open(&it, false, window, cx))
        };
        match pick {
            Pick::Group(_) => Vec::new(),
            Pick::Own(path) => match self.own(path, cx) {
                Some(own) => yours::menu(&self.yours, &own, open),
                None => Vec::new(),
            },
            Pick::Broken(path) => {
                let title = graft_types::docfile::stem(path).unwrap_or_default();
                yours::file_items(&self.yours, path, &title)
            }
            Pick::Template(_) | Pick::Example(_) => {
                vec![Item::new("New Workflow from Template", open)]
            }
        }
    }

    /// The keys of the user's own. False for one that is not about the selected row.
    fn own_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(pick) = self.selected.clone() else {
            return false;
        };
        let (key, shift) = (e.keystroke.key.as_str(), e.keystroke.modifiers.shift);
        if key == "menu" || (key == "f10" && shift) {
            let items = self.menu(&pick, cx);
            if !items.is_empty() {
                popup::open(items, self.row_at.get(), window, cx);
            }
            return true;
        }
        let yours = self.yours.clone();
        match (key, &pick) {
            ("f2", Pick::Own(path)) => {
                if let Some(own) = self.own(path, cx) {
                    yours::details(&yours, &own, window, cx);
                }
            }
            ("delete", Pick::Own(path) | Pick::Broken(path)) => {
                let title = graft_types::docfile::stem(path).unwrap_or_default();
                yours::ask_trash(&yours, path, &title, window, cx);
            }
            _ => return false,
        }
        true
    }

    /// Escape: the search is cleared; with nothing in it the key goes on.
    fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(search) = self.search.clone().filter(|_| !self.query.is_empty()) else {
            return false;
        };
        search.update(cx, |s, cx| s.set_value("", window, cx));
        self.query.clear();
        self.show_current(cx);
        true
    }

    fn line(&self, ix: usize, line: Line, cx: &mut Context<Self>) -> AnyElement {
        let (pick, title, about) = match line {
            Line::Heading { group, count, open } => {
                let marked = self.selected == Some(Pick::Group(group));
                let mut row = rows::fold_heading(("template-group", ix), group, open, count);
                if marked {
                    row = row.bg(crate::theme::hsla(tk::selection_wash()));
                }
                return row
                    .aria_selected(marked)
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        window.focus(&this.focus, cx);
                        this.selected = Some(Pick::Group(group));
                        cx.notify();
                        this.fold(group, open, cx);
                    }))
                    .into_any_element();
            }
            Line::Entry { pick, title, about } => (pick, title, SharedString::from(about)),
        };
        let right = pick.clone();
        let quiet = self.opened.as_ref() == Some(&pick);
        let marked = self.selected.as_ref() == Some(&pick);
        let (glyph, at) = (
            match &pick {
                Pick::Broken(_) => Icon::Warning,
                _ => Icon::Star,
            },
            self.row_at.clone(),
        );
        let row = rows::tree_item(rows::row(("template", ix), marked), 1, None)
            .aria_selected(marked)
            .when(marked, |row| {
                row.on_prepaint(move |b, _, _| at.set(b.bottom_left()))
            })
            .child(rows::glyph(glyph))
            // The end tells titles of one family apart, so the middle goes.
            .child(rows::name(title).text_ellipsis_middle())
            .when(!quiet, |row| {
                row.tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
            })
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                if !over && this.opened.take().is_some() {
                    cx.notify();
                }
            }))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                this.selected = Some(pick.clone());
                this.opened = Some(pick.clone());
                // One click looks at the workflow in the preview tab (a setting), a second one keeps it.
                if e.click_count() <= 2 {
                    this.open(&pick, e.click_count() == 1, window, cx);
                }
                cx.notify();
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    this.selected = Some(right.clone());
                    cx.notify();
                    popup::open(this.menu(&right, cx), e.position, window, cx);
                }),
            );
        rows::inside(1, row).into_any_element()
    }
}

impl Render for TemplatesPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let search = self.search_state(window, cx);
        let count = self.lines(cx).len();
        // While there are none: how to have some.
        let how = (self.yours.read(cx).is_empty() && self.query.trim().is_empty()).then(|| {
            const HOW: &str =
                "Right-click a workflow and choose Save as Template… to have your own here.";
            div()
                .id("templates-how")
                .debug_selector(|| "templates-how".into())
                .role(Role::Note)
                .aria_label(HOW)
                .flex_none()
                .px(theme::px_space(tk::Space::M))
                .pb(theme::px_space(tk::Space::S))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(HOW)
        });
        let list = if count == 0 {
            let text = message(
                Icon::Search,
                "No template matches the search.",
                tk::ColorRole::Muted,
            );
            div().flex_1().child(text).into_any_element()
        } else {
            let list = uniform_list(
                "templates-list",
                count,
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    let lines = this.lines(cx).into_iter().enumerate();
                    let shown = lines.skip(range.start).take(range.len());
                    shown
                        .map(|(ix, line)| this.line(ix, line, cx))
                        .collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .size_full();
            rows::tree("templates-tree", "Templates")
                .flex_1()
                .min_h_0()
                .w_full()
                .child(list)
                .into_any_element()
        };
        rows::body(&self.focus)
            // Also while the field has the keyboard, which takes the key otherwise.
            .capture_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.key == "escape" && this.escape(window, cx) {
                    cx.stop_propagation();
                }
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                match e.keystroke.key.as_str() {
                    "up" => this.step(-1, cx),
                    "down" => this.step(1, cx),
                    "enter" => match this.selected.clone() {
                        Some(Pick::Group(group)) => {
                            let open = this
                                .lines(cx)
                                .iter()
                                .any(|l| l.pick() == Pick::Group(group) && l.open() == Some(true));
                            this.fold(group, open, cx);
                        }
                        Some(pick) => this.open(&pick, false, window, cx),
                        None => {}
                    },
                    // In the search they move the cursor.
                    key @ ("left" | "right") if this.focus.is_focused(window) => this.turn(key, cx),
                    _ if this.focus.is_focused(window) && this.own_key(e, window, cx) => {}
                    _ => return,
                }
                cx.stop_propagation();
            }))
            .child(rows::search(&search))
            .children(how)
            .child(list)
    }
}

impl Focusable for TemplatesPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for TemplatesPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Templates.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for TemplatesPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Templates.title()
    }
}

/// The user's own templates, the newest first, and the files there that are none. Nothing while there are none.
fn own_lines(own: &OwnList, is_open: &dyn Fn(&str) -> bool, query: &str) -> Vec<Line> {
    let words: Vec<&str> = query.split_whitespace().collect();
    let all = words.join(" ") == YOURS.to_lowercase();
    let found = |text: &str| all || words.iter().all(|w| text.contains(w));
    let templates = own.templates.iter().filter(|t| found(&yours::words(t)));
    let templates = templates.map(|t| {
        let needs = match needs_of(&t.models).as_slice() {
            [] => String::new(),
            needs => format!("Needs: {}", needs.join(", ")),
        };
        Line::Entry {
            pick: Pick::Own(t.path.clone()),
            title: t.title.clone(),
            about: match about(&t.description, &needs) {
                text if text.is_empty() => t.title.clone(),
                text => text,
            },
        }
    });
    let broken = own.broken.iter().filter(|b| found(&b.title.to_lowercase()));
    let broken = broken.map(|b| Line::Entry {
        pick: Pick::Broken(b.path.clone()),
        title: b.title.clone(),
        about: format!("Graft cannot read this file: {}", b.why),
    });
    let entries: Vec<Line> = templates.chain(broken).collect();
    if entries.is_empty() {
        return Vec::new();
    }
    let open = !words.is_empty() || is_open(YOURS);
    let mut lines = vec![Line::Heading {
        group: YOURS,
        count: entries.len(),
        open,
    }];
    lines.extend(entries.into_iter().filter(|_| open));
    lines
}

/// The groups by model family, the technical tests last; templates and examples of a family stand together, by
/// title. A group with nothing in it is left out.
fn list(
    examples: &[Example],
    templates: &[Template],
    is_open: &dyn Fn(&str) -> bool,
    query: &str,
) -> Vec<Line> {
    let words: Vec<&str> = query.split_whitespace().collect();
    // A group shows whole only by its whole name: "image to video" is not all of "Image and Video Tools".
    let found = |group: &str, key: &str| {
        words.iter().all(|w| key.contains(w)) || words.join(" ") == group.to_lowercase()
    };
    let mut lines = Vec::new();
    for group in families::all() {
        let of = |tags: &[String]| families::named(tags).unwrap_or(families::OTHER) == group;
        let shipped = examples
            .iter()
            .filter(|e| of(&e.tags) && found(group, &e.key()))
            .map(|e| Line::Entry {
                pick: Pick::Example(e.path.clone()),
                title: e.title.clone(),
                about: about(&e.description, &e.path.display().to_string()),
            });
        let starters = templates
            .iter()
            .filter(|t| of(&t.tags) && found(group, &t.key()))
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
            });
        let mut entries: Vec<Line> = starters.chain(shipped).collect();
        entries.sort_by_cached_key(|l| match l {
            Line::Entry { title, .. } => title.to_lowercase(),
            Line::Heading { .. } => String::new(),
        });
        if entries.is_empty() {
            continue;
        }
        let open = !words.is_empty() || is_open(group);
        lines.push(Line::Heading {
            group,
            count: entries.len(),
            open,
        });
        if open {
            lines.extend(entries);
        }
    }
    lines
}

/// The lower-case text the search looks in: the name, the task and the models, not the description, which names much
/// that the template is not for.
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
    use super::{Example, Folds, Line, families, list, templates};

    fn example(title: &str, tags: &[&str]) -> Example {
        Example {
            path: format!("{title}.graft").into(),
            title: title.into(),
            description: String::new(),
            tags: tags.iter().map(|t| (*t).to_owned()).collect(),
        }
    }

    /// Each line as text: a heading with its count, an entry indented.
    fn drawn(lines: &[Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| match l {
                Line::Heading { group, count, .. } => format!("{group} {count}"),
                Line::Entry { title, .. } => format!("  {title}"),
            })
            .collect()
    }

    #[test]
    fn the_folded_families_then_the_tests() {
        let examples = [
            example("Round trip", &["vae", "wan"]),
            example("Wan clip", &["wan", "video"]),
            example("Portrait", &["sdxl"]),
        ];
        let mut folds = Folds::default();
        let lines = |folds: &Folds, query: &str| {
            drawn(&list(&examples, &[], &|g| folds.is_open(g, false), query))
        };
        assert_eq!(lines(&folds, ""), ["SDXL 1", "Wan 1", "Technical Tests 1"]);
        folds.set("Wan", true);
        assert!(lines(&folds, "").contains(&"  Wan clip".to_owned()));
        folds.set("Wan", false);
        // A search looks into folded groups too, and finds a group by its name.
        assert_eq!(
            lines(&folds, "wan"),
            ["Wan 1", "  Wan clip", "Technical Tests 1", "  Round trip"]
        );
        assert_eq!(
            lines(&folds, "technical tests"),
            ["Technical Tests 1", "  Round trip"]
        );
        // A part of a group's name is not all that is in it.
        assert_eq!(lines(&folds, "tests"), Vec::<String>::new());
    }

    #[test]
    fn the_templates_stand_with_their_family() {
        let titles = drawn(&list(&[], &templates(), &|_| true, ""));
        let at = |t: &str| titles.iter().position(|l| l.trim().starts_with(t));
        assert!(at("SDXL text to image") > at("SDXL "));
        assert!(
            !titles.iter().any(|t| t.starts_with(families::OTHER)),
            "{titles:?}"
        );
    }
}
