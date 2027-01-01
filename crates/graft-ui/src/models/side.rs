//! The Models panel beside the canvas: what the workflow on screen is missing with one Download all, the downloads that
//! go on, and the models used last. Everything else is a page of the library, one press away.
//!
//! It draws again only when something in it changed ([`ModelsPanel::news`]): the bridge has news all the time while a
//! workflow runs.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{Escape, Input, InputEvent, InputState, MoveDown, MoveUp};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{cell::Cell, collections::HashMap, rc::Rc, sync::Arc};

use super::controls::{self, link, small, tile};
use super::downloads;
use super::library::catalog::{Entry, Filter, is_link, section};
use super::library::installed::{self, Choice, Item, Sort};
use super::library::{Place, try_it};
use super::loader::{DragGhost, ModelDrag};
use super::picker::folders_page;
use super::shelf::{self, Shelf};
use super::words;
use crate::actions::{self, ctx};
use crate::bridge::{EngineBridge, Severity};
use crate::chrome::icon_button;
use crate::follow::Follow;
use crate::gallery::grid::Row;
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::popup;
use crate::rows;
use crate::snack;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, message};
use crate::workflows::Folds;

/// Models listed before the link to all of them, the same in a search, and the new ones proposed.
const SHOWN: usize = 8;
const FOUND: usize = 20;
const NEW: usize = 2;
/// For somebody who has no model yet: small, free, and each makes something else.
const FIRST: [&str; 5] = [
    "z-image-turbo",
    "wan-2-2-5b",
    "ace-step",
    "kokoro",
    "seedvr2",
];

/// Escape: the panel gives the keyboard back to the canvas.
#[derive(Clone, Debug)]
pub struct ModelsClosed;

pub struct ModelsPanel {
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    shelf: Entity<Shelf>,
    search: Option<Entity<InputState>>,
    query: String,
    /// What a pasted link leads to.
    link: Entity<downloads::GetModels>,
    follow: Follow,
    /// The pointer is over the panel.
    hovered: bool,
    /// Where the models used last stood, before downloads came in above them.
    hold: Rc<Cell<Option<(usize, Pixels)>>>,
    /// The parts as they were drawn last.
    parts: Vec<Part>,
    /// What was drawn of the bridge last.
    seen: Vec<String>,
    scanning: bool,
    folds: Folds,
    /// The headings, to go back to from a row under one.
    heads: HashMap<Fold, FocusHandle>,
    /// How often it was drawn, for the tests.
    #[cfg(test)]
    pub(crate) draws: usize,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<ModelsClosed> for ModelsPanel {}
impl EventEmitter<PanelEvent> for ModelsPanel {}

/// What the panel shows, from top to bottom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Needs,
    Downloads,
    /// The library is being read, or could not be.
    Reading,
    /// Nothing is installed.
    First,
    Last,
    New,
    /// A search: what a link leads to, what is here, what can be downloaded, or nothing.
    Link,
    Here,
    Offered,
    Nothing,
}

/// A list of the panel that folds.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Fold {
    Downloads,
    Last,
    New,
    First,
    Link,
    Here,
    Offered,
}

impl Fold {
    fn title(self) -> &'static str {
        match self {
            Fold::Downloads => "Downloads",
            Fold::Last => "Used last",
            Fold::New => "Try something new",
            Fold::First => "Good first choices",
            Fold::Link => "From this link",
            Fold::Here => "Installed",
            Fold::Offered => "To download",
        }
    }

    /// What the file of the folds calls it.
    fn key(self) -> String {
        format!("models:{}", self.title())
    }
}

/// A heading of the panel, with what stands at its right end.
fn heading(title: &'static str, end: Option<AnyElement>) -> Div {
    div()
        .w_full()
        .flex()
        .items_center()
        .justify_between()
        .gap(theme::px_space(tk::Space::S))
        .child(
            div()
                .id(title)
                .role(Role::Heading)
                .aria_level(2)
                .aria_label(title)
                .type_role(tk::TypeRole::Ui)
                .child(title),
        )
        .children(end)
}

/// A part of the panel: its heading and what is under it.
fn part(title: &'static str, end: Option<AnyElement>, body: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(heading(title, end))
        .child(body)
}

/// The second line of a model: what it is, and its size in one column with the others. In a narrow panel "and Python"
/// goes first, then what it is gives way; the size itself stays whole.
fn about_line(about: impl Into<SharedString>, size: String) -> Div {
    let (size, rest) = match size.split_once(" and ") {
        Some((size, rest)) => (size.to_owned(), Some(format!("and {rest}"))),
        None => (size, None),
    };
    let part = |text: String, name: &'static str| {
        small(text, tk::ColorRole::Muted)
            .debug_selector(move || name.into())
            .flex_none()
            .whitespace_nowrap()
    };
    // What has no room on the one line wraps out of sight. The sizes are as wide as their widest part at least, which
    // holds only while they do not clip themselves.
    div()
        .flex()
        .gap(theme::px_space(tk::Space::S))
        .h(theme::scaled(tk::font(tk::TypeRole::UiSmall).line_height))
        .overflow_hidden()
        .child(
            small(about.into(), tk::ColorRole::Muted)
                .debug_selector(|| "about-kind".into())
                .flex_auto()
                .min_w_0()
                .truncate(),
        )
        .child(
            div()
                .flex_shrink(1000.0)
                .flex()
                .flex_wrap()
                .justify_end()
                .gap_x(theme::px_space(tk::Space::Xs))
                .child(part(size, "about-size"))
                .children(rest.map(|rest| part(rest, "about-rest"))),
        )
}

fn open_library(place: Place, window: &mut Window, cx: &mut App) {
    window.dispatch_action(Box::new(actions::OpenModelLibrary { place }), cx)
}

impl ModelsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        downloads::attach(&bridge, cx);
        let shelf = shelf::of(&bridge, cx);
        let link = cx.new(|_| downloads::GetModels::default());
        let mut subscriptions = vec![
            cx.observe(&bridge, |this, _, cx| {
                let now = this.news(cx);
                if now != this.seen {
                    this.seen = now;
                    cx.notify();
                }
            }),
            cx.observe(&shelf, |_, _, cx| cx.notify()),
            cx.observe(&link, |_, _, cx| cx.notify()),
        ];
        if let Some(needs) = downloads::needs_view() {
            subscriptions.push(cx.observe(&needs, |_, _, cx| cx.notify()));
        }
        let folds = bridge.read(cx).engine().map(|e| e.config.ui_folder());
        Self {
            focus: cx.focus_handle(),
            folds: Folds::load(folds),
            heads: HashMap::new(),
            bridge,
            shelf,
            search: None,
            query: String::new(),
            link,
            follow: Follow::default(),
            hovered: false,
            hold: Rc::default(),
            parts: Vec::new(),
            seen: Vec::new(),
            scanning: false,
            #[cfg(test)]
            draws: 0,
            subscriptions,
        }
    }

    /// What the panel shows of the bridge, in words: the downloads that go on, and what is in memory.
    fn news(&self, cx: &App) -> Vec<String> {
        let bridge = self.bridge.read(cx);
        let (open, _) = downloads::sorted(bridge.downloads());
        let open = open.into_iter().map(|p| {
            let line = super::words::standing(p).line;
            format!("{} {} {line} {}", p.id, p.title, super::words::sizes(p))
        });
        let held = bridge.memory().into_iter().flat_map(|m| &m.models);
        let held = held.map(|m| format!("{} {}", m.label, m.in_use));
        open.chain(held).collect()
    }

    /// The "…" button of the panel's header: what is about all models.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let panel = panel.clone();
        vec![
            icon_button("models-more", Icon::MoreVertical, false, true)
                .aria_label("More")
                .tooltip(|window, cx| popup::tooltip("More", window, cx))
                .on_click(move |e, window, cx| {
                    let items = panel.update(cx, |p, cx| p.menu(cx));
                    popup::open(items, e.position(), window, cx);
                })
                .into_any_element(),
        ]
    }

    fn menu(&self, cx: &mut Context<Self>) -> Vec<popup::Item> {
        let rescan = cx.entity();
        let engine = self.bridge.read(cx).engine().is_some();
        let to = |place: Place| {
            move |window: &mut Window, cx: &mut App| open_library(place.clone(), window, cx)
        };
        vec![
            popup::Item::new("Installed", to(Place::Installed)),
            popup::Item::new("Downloads", to(Place::Downloads)),
            popup::Item::separator(),
            popup::Item::new("Rescan", move |_, cx| {
                rescan.update(cx, |p, cx| p.rescan(cx))
            })
            .enabled(!self.scanning && engine),
            popup::Item::new("Model folders…", |window, cx| {
                window.dispatch_action(Box::new(folders_page()), cx)
            }),
        ]
    }

    fn rescan(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        if std::mem::replace(&mut self.scanning, true) {
            return;
        }
        let scan = async move { engine.scan_models().await };
        crate::rt::call(cx, scan, |this, result, cx| {
            this.scanning = false;
            let (severity, said) = match result {
                Ok(r) => {
                    let said = format!(
                        "Read {} model files: {} new, {} changed, {} gone",
                        r.files, r.new, r.changed, r.removed
                    );
                    (Severity::Info, said)
                }
                Err(e) => (
                    Severity::Error,
                    format!("The model folders were not read: {e}"),
                ),
            };
            snack::show(severity, said, Vec::new(), cx);
        });
    }

    pub(crate) fn search_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let hint = "Search models or paste a link";
        let state = cx.new(|cx| InputState::new(window, cx).placeholder(hint));
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.query = state.read(cx).value().trim().to_owned();
                    if is_link(&this.query) {
                        let query = this.query.clone();
                        this.link.update(cx, |l, cx| l.look_up(&query, cx));
                    }
                    this.follow.scroll.set_offset(Point::default());
                    cx.notify();
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    /// Escape clears a search first, then goes back to the canvas.
    fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.search.clone().filter(|_| !self.query.is_empty()) {
            Some(search) => {
                search.update(cx, |s, cx| s.set_value("", window, cx));
                self.query.clear();
                cx.notify();
            }
            None => cx.emit(ModelsClosed),
        }
        cx.stop_propagation();
    }

    /// The installed models that match, the ones used last first.
    fn items(&self, cx: &App) -> Vec<Item> {
        let shelf = self.shelf.read(cx);
        let choice = Choice {
            query: self.query.clone(),
            sort: Sort::LastUsed,
            ..Choice::default()
        };
        let lines = installed::lines(&shelf.all, &shelf.catalog, &choice, installed::now_ms());
        let ids = lines.into_iter().filter_map(|row| match row {
            Row::Cards(ids) => ids.into_iter().next(),
            Row::Other(_) => None,
        });
        let mut items: Vec<Item> = ids
            .filter_map(|id| installed::item_of(&shelf.all, &id))
            .collect();
        // The library has its models and the files apart; here the last one used is first, whatever it is.
        let all = &shelf.all;
        items.sort_by_key(|i| {
            let last = all.last_used(&installed::own_of(all, *i));
            std::cmp::Reverse(last.unwrap_or(0))
        });
        items
    }

    // ----- drawing -----

    /// One model: a press opens its page, the dots have the rest, and a file can be dragged onto the canvas.
    fn row(&mut self, item: Item, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let (all, catalog) = {
            let shelf = self.shelf.read(cx);
            (shelf.all.clone(), shelf.catalog.clone())
        };
        let id = installed::id_of(&all, item);
        let (title, about, _) = installed::names(&all, item, self.bridge.read(cx));
        let own = installed::own_of(&all, item);
        let (lead, size, place, about) = match item {
            Item::Model(at) => {
                let m = &all.models[at];
                let lead = tile(Some(&m.card), &m.maker, tk::library::TILE_LIST);
                let size = all.size(m.files());
                // The versions and what is in memory; how many files it has is on its page.
                let about = about.split(" · ").filter(|a| !a.contains(" file"));
                let about = about.collect::<Vec<_>>().join(" · ");
                let place = Place::Card(m.card.clone().into());
                (lead.into_any_element(), size, place, about)
            }
            Item::File(at) => {
                let f = &all.files[at];
                let lead = installed::file_tile(f, tk::library::TILE_LIST, window, cx);
                let place = Place::File(f.path.clone());
                let mut about = vec![installed::kind_line(f)];
                let held = installed::loaded(&all, &own, self.bridge.read(cx));
                about.extend((!held.is_empty()).then(|| "in memory".to_owned()));
                (lead, f.bytes, place, about.join(" · "))
            }
            Item::Trashed(_) => return Empty.into_any_element(),
        };
        let size = size_label(size);
        let spoken = match about.is_empty() {
            true => size.clone(),
            false => format!("{about} · {size}"),
        };
        let request = own
            .first()
            .and_then(|f| catalog.loads.get(&all.files[*f].path));
        let request = request.cloned();
        let (label, more) = (title.clone(), format!("More for {title}"));
        let (shelf, bridge) = (self.shelf.clone(), self.bridge.clone());
        let menu = move |at: Point<Pixels>, window: &mut Window, cx: &mut App| {
            let items = installed::item_menu(&shelf, &bridge, item, cx);
            popup::open(items, at, window, cx)
        };
        let right = menu.clone();
        let part = id.clone();
        let row = controls::tab_stop(
            div()
                .id(SharedString::from(format!("side-{id}")))
                .role(Role::TreeItem)
                .aria_level(2)
                .aria_label(SharedString::from(format!("{title}. {spoken}")))
                .rounded(theme::px_radius(tk::Radius::Medium)),
        )
        .debug_selector(move || format!("side-{id}"))
        .w_full()
        .h(theme::scaled(tk::library::SIDE_ITEM))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .px(rows::inset())
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        .on_click(move |_, window, cx| open_library(place.clone(), window, cx))
        .on_mouse_down(MouseButton::Right, move |e, window, cx| {
            right(e.position, window, cx)
        })
        .when_some(request, |d, request| {
            d.on_drag(ModelDrag(request), move |_, held, _, cx| {
                cx.new(|_| DragGhost {
                    held,
                    label: label.clone(),
                })
            })
        })
        .child(lead)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(div().truncate().child(title))
                .child(about_line(about, size)),
        )
        .child(
            controls::tab_stop(icon_button(
                SharedString::from(more.clone()),
                Icon::More,
                false,
                true,
            ))
            .aria_label(more)
            .on_click(move |e, window, cx| {
                cx.stop_propagation();
                menu(e.position(), window, cx)
            }),
        );
        self.followed(part, row, cx).into_any_element()
    }

    /// A model that is not here, with the button that downloads it and opens its workflow.
    fn new_row(e: &Arc<Entry>, python: bool) -> Option<Stateful<Div>> {
        let press = try_it::Press::of(e, e.best())?;
        let place = Place::Card(e.key.clone());
        let what = section(&e.info.section).name;
        let size = words::card_size(&e.info, python);
        let about = format!("{what} · {size}");
        let (entry, at) = (e.clone(), e.info.recommended);
        let id = SharedString::from(format!("new-{}", e.key));
        Some(
            controls::tab_stop(
                div()
                    .id(id.clone())
                    .role(Role::TreeItem)
                    .aria_level(2)
                    .aria_label(SharedString::from(format!("{}. {about}", e.info.title)))
                    .rounded(theme::px_radius(tk::Radius::Medium)),
            )
            .debug_selector(move || id.to_string())
            .w_full()
            .h(theme::scaled(tk::library::SIDE_ITEM))
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(rows::inset())
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .on_click(move |_, window, cx| open_library(place.clone(), window, cx))
            .child(tile(Some(&e.key), &e.info.maker, tk::library::TILE_LIST))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(div().truncate().child(e.info.title.clone()))
                    .child(about_line(what, size)),
            )
            .child(
                button(
                    SharedString::from(format!("try-{}", e.key)),
                    press.label(),
                    ButtonKind::Secondary,
                    true,
                )
                .aria_label(SharedString::from(format!(
                    "{} {}",
                    press.label(),
                    e.info.title
                )))
                .on_click(move |_, window, cx| {
                    cx.stop_propagation();
                    try_it::start(&entry, at, window, cx)
                }),
            ),
        )
    }

    /// The downloads that go on or ask for something, under the names of their models.
    fn downloads(&mut self, cx: &mut Context<Self>) -> Div {
        let (open, _) = downloads::sorted(self.bridge.read(cx).downloads());
        let catalog = &self.shelf.read(cx).catalog;
        let cards = open.into_iter().map(|p| {
            let (p, maker, _) = catalog.known(p);
            let card = controls::download_row(&p, maker.as_deref());
            div()
                .px(rows::inset())
                .py(theme::px_space(tk::Space::Xxs))
                .child(card)
        });
        let cards: Vec<Div> = cards.collect();
        let all = link("side-downloads", "All downloads", |window, cx| {
            open_library(Place::Downloads, window, cx)
        });
        self.branch(Fold::Downloads, Some(all.into_any_element()), cards, cx)
    }

    /// The person has no model: five to begin with, and the folder of an app that has some.
    fn first(&mut self, cx: &mut Context<Self>) -> Div {
        let catalog = self.shelf.read(cx).catalog.clone();
        let cards = FIRST.iter().filter_map(|id| {
            let mut all = catalog.cards.iter();
            all.find(|e| e.info.id == *id && e.info.section != "3d")
                .cloned()
        });
        let cards = self.new_list(&cards.collect::<Vec<_>>(), cx);
        let cards = self.branch(Fold::First, None, cards, cx);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(
                div()
                    .pt(theme::px_space(tk::Space::L))
                    .px(rows::inset())
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(icon(
                        crate::pages::PageKind::Models.icon(),
                        tk::Size::IconLarge,
                        tk::ColorRole::Muted,
                    ))
                    .child(div().type_role(tk::TypeRole::Title).child("No models yet"))
                    .child(
                        small(
                            "Pick one. Graft downloads what it needs and opens a working workflow.",
                            tk::ColorRole::Muted,
                        )
                        .text_center(),
                    ),
            )
            .child(cards)
            .child(part(
                "Already have models?",
                None,
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .child(small(
                        "Graft reads the folder of ComfyUI or another app where it is and copies nothing.",
                        tk::ColorRole::Muted,
                    ))
                    .child(
                        button(
                            "side-add-folder",
                            "Add a model folder…",
                            ButtonKind::Secondary,
                            true,
                        )
                        .w_full()
                        .on_click(|_, window, cx| {
                            window.dispatch_action(Box::new(folders_page()), cx)
                        }),
                    ),
            ).px(rows::inset()))
    }

    /// The parts there are now.
    pub(crate) fn plan(&self, cx: &App) -> Vec<Part> {
        let shelf = self.shelf.read(cx);
        if !self.query.is_empty() {
            if is_link(&self.query) {
                return vec![Part::Link];
            }
            let mut out = Vec::new();
            out.extend((!self.items(cx).is_empty()).then_some(Part::Here));
            out.extend((!self.offered(cx).is_empty()).then_some(Part::Offered));
            if out.is_empty() {
                out.push(Part::Nothing);
            }
            return out;
        }
        let mut out = Vec::new();
        out.extend((downloads::needed(cx) > 0).then_some(Part::Needs));
        let (open, _) = downloads::sorted(self.bridge.read(cx).downloads());
        out.extend((!open.is_empty()).then_some(Part::Downloads));
        match (shelf.read, shelf.all.files.is_empty()) {
            (false, _) => out.push(Part::Reading),
            (true, true) => out.push(Part::First),
            (true, false) => {
                out.push(Part::Last);
                out.extend((!self.offered(cx).is_empty()).then_some(Part::New));
            }
        }
        out
    }

    /// Models that are not here: what the search finds, else two first choices that fit this PC.
    fn offered(&self, cx: &App) -> Vec<Arc<Entry>> {
        let catalog = &self.shelf.read(cx).catalog;
        let fits = Filter {
            fits: true,
            free: false,
        };
        let new = |e: &&Arc<Entry>| !e.info.installed && try_it::Press::of(e, e.best()).is_some();
        match self.query.is_empty() {
            true => (catalog.picks().into_iter())
                .filter(|e| new(e) && !e.info.downloading && fits.takes(e))
                .take(NEW)
                .cloned()
                .collect(),
            false => (catalog.search(&self.query).into_iter().filter(new))
                .take(FOUND)
                .cloned()
                .collect(),
        }
    }

    fn list(
        &mut self,
        most: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let items: Vec<Item> = self.items(cx).into_iter().take(most).collect();
        items.into_iter().map(|i| self.row(i, window, cx)).collect()
    }

    /// A heading that folds, and its rows indented under its name. Right and Left open and close it; Left on a row goes
    /// back to it.
    fn branch<E: IntoElement>(
        &mut self,
        what: Fold,
        end: Option<AnyElement>,
        rows: Vec<E>,
        cx: &mut Context<Self>,
    ) -> Div {
        let open = self.folds.is_open(&what.key(), true);
        let head = self.heads.entry(what);
        let head = head.or_insert_with(|| cx.focus_handle()).clone();
        let (turned, linked) = (head.clone(), end.is_some());
        let heading = rows::fold_heading(SharedString::from(what.key()), what.title(), open, 0);
        let heading = controls::tab_stop(heading.track_focus(&head))
            .debug_selector(move || what.key())
            .aria_label(what.title())
            .on_click(cx.listener(move |this, _, _, cx| this.fold(what, !open, cx)))
            .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.modifiers.modified() || !turned.is_focused(window) {
                    return;
                }
                match rows::turn(&e.keystroke.key, Some(open)) {
                    Some(rows::Turn::Open) => this.fold(what, true, cx),
                    Some(rows::Turn::Close) => this.fold(what, false, cx),
                    Some(rows::Turn::In) => {
                        // Past the link at the heading's end.
                        for _ in 0..=usize::from(linked) {
                            window.focus_next(cx);
                        }
                    }
                    Some(rows::Turn::Out) => {}
                    None => return,
                }
                cx.stop_propagation();
            }))
            .children(end);
        let inside = open.then(|| {
            rows::inside(1, div().flex().flex_col().children(rows)).on_key_down(cx.listener(
                move |_, e: &KeyDownEvent, window, cx| {
                    if e.keystroke.key == "left" && !e.keystroke.modifiers.modified() {
                        window.focus(&head, cx);
                        cx.stop_propagation();
                    }
                },
            ))
        });
        let id = SharedString::from(format!("{}-tree", what.key()));
        div().child(
            rows::tree(id, what.title())
                .flex()
                .flex_col()
                .child(heading)
                .children(inside),
        )
    }

    fn fold(&mut self, what: Fold, open: bool, cx: &mut Context<Self>) {
        self.folds.set(&what.key(), open);
        cx.notify();
    }

    fn new_list(&mut self, all: &[Arc<Entry>], cx: &mut Context<Self>) -> Vec<Div> {
        let engine = self.bridge.read(cx).engine();
        let python = engine.is_some_and(|e| e.needs_env_setup());
        let rows = all.iter().filter_map(|e| {
            let row = Self::new_row(e, python && e.best().template.is_some())?;
            Some(self.followed(format!("new-{}", e.key).into(), row, cx))
        });
        rows.collect()
    }

    /// The panel scrolls to a row when the keyboard comes to it.
    fn followed(&mut self, id: SharedString, row: Stateful<Div>, cx: &mut Context<Self>) -> Div {
        let focus = self.follow.part(id, cx);
        div()
            .relative()
            .track_focus(&focus)
            .child(row)
            .child(self.follow.watch(&focus))
    }

    fn draw(&mut self, what: Part, window: &mut Window, cx: &mut Context<Self>) -> Div {
        match what {
            Part::Needs => div().px(rows::inset()).children(downloads::needs_view()),
            Part::Downloads => self.downloads(cx),
            Part::Reading => {
                let failed = self.shelf.read(cx).failed.clone();
                let ink = match failed.is_some() {
                    true => tk::ColorRole::Error,
                    false => tk::ColorRole::Muted,
                };
                small(
                    failed.unwrap_or_else(|| "Reading the model folders…".to_owned()),
                    ink,
                )
                .px(rows::inset())
            }
            Part::First => self.first(cx),
            Part::Last => {
                let count = self.items(cx).len();
                let all = link("side-all", format!("All {count}"), |window, cx| {
                    open_library(Place::Installed, window, cx)
                });
                let list = self.list(SHOWN, window, cx);
                self.branch(Fold::Last, Some(all.into_any_element()), list, cx)
            }
            Part::New => {
                let list = self.new_list(&self.offered(cx), cx);
                self.branch(Fold::New, None, list, cx)
            }
            Part::Link => {
                let found = div().px(rows::inset()).child(self.link.clone());
                self.branch(Fold::Link, None, vec![found], cx)
            }
            Part::Here => {
                let list = self.list(FOUND, window, cx);
                self.branch(Fold::Here, None, list, cx)
            }
            Part::Offered => {
                let list = self.new_list(&self.offered(cx), cx);
                self.branch(Fold::Offered, None, list, cx)
            }
            Part::Nothing => {
                let said = format!("No model for “{}”", self.query);
                div().child(message(Icon::Search, said, tk::ColorRole::Muted))
            }
        }
    }

    /// A download that began by a press in the list: what is under the pointer stays there.
    fn hold_place(&self, now: &[Part]) {
        let at = |parts: &[Part], what| parts.iter().position(|p| *p == what);
        let came = at(now, Part::Downloads).is_some() && at(&self.parts, Part::Downloads).is_none();
        if !came || !self.hovered {
            return;
        }
        let before = at(&self.parts, Part::Last);
        let before = before.and_then(|ix| self.follow.scroll.bounds_for_item(ix));
        if let (Some(before), Some(ix)) = (before, at(now, Part::Last)) {
            self.hold.set(Some((ix, before.top())));
        }
    }

    /// Goes after the parts: it sees how far the held one moved, and scrolls as far.
    fn holding(&self) -> impl IntoElement + use<> {
        let (hold, scroll) = (self.hold.clone(), self.follow.scroll.clone());
        canvas(
            move |_, window, _| {
                let Some((ix, before)) = hold.take() else {
                    return;
                };
                if let Some(now) = scroll.bounds_for_item(ix) {
                    let at = scroll.offset();
                    scroll.set_offset(point(at.x, at.y - (now.top() - before)));
                    window.on_next_frame(|window, _| window.refresh());
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .size_0()
    }
}

impl Focusable for ModelsPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for ModelsPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Models.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for ModelsPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(PanelKind::Models.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Models.title()
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for ModelsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        #[cfg(test)]
        {
            self.draws += 1;
        }
        // Read when somebody looks at it for the first time.
        self.shelf.update(cx, |s, cx| s.want(cx));
        self.seen = self.news(cx);
        let search = self.search_state(window, cx);
        let parts = self.plan(cx);
        self.hold_place(&parts);
        self.parts = parts.clone();
        let body: Vec<Div> = (parts.into_iter())
            .map(|p| self.draw(p, window, cx))
            .collect();
        rows::body(&self.focus)
            .id("models-panel")
            .key_context(ctx::MODELS)
            .on_hover(cx.listener(|this, over: &bool, _, _| this.hovered = *over))
            .capture_action(cx.listener(|this, _: &Escape, window, cx| this.escape(window, cx)))
            // The arrows go from one thing to the next, as Tab does; in the search only down and up.
            .capture_action(cx.listener(|_, _: &MoveDown, window, cx| {
                window.focus_next(cx);
                cx.stop_propagation();
            }))
            .capture_action(cx.listener(|_, _: &MoveUp, window, cx| {
                window.focus_prev(cx);
                cx.stop_propagation();
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.modifiers.modified() {
                    return;
                }
                match e.keystroke.key.as_str() {
                    "escape" => this.escape(window, cx),
                    "down" => window.focus_next(cx),
                    "up" => window.focus_prev(cx),
                    _ => return,
                }
                cx.stop_propagation();
            }))
            .child(
                div()
                    .flex_none()
                    .px(rows::inset())
                    .py(theme::px_space(tk::Space::S))
                    .child(
                        Input::new(&search)
                            .large()
                            .rounded(theme::px_radius(tk::Radius::Medium))
                            .aria_label("Search models or paste a link")
                            .cleanable(true)
                            .prefix(icon(
                                Icon::Search,
                                tk::Size::IconSmall,
                                tk::ColorRole::Muted,
                            )),
                    )
                    // Seen at once, over whatever is listed: everything else about models is there.
                    .child(
                        controls::library_button("models-library", None)
                            .w_full()
                            .mt(theme::px_space(tk::Space::S)),
                    ),
            )
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .child(
                        div()
                            .id("models-scroll")
                            .size_full()
                            .overflow_y_scroll()
                            .track_scroll(&self.follow.scroll)
                            .flex()
                            .flex_col()
                            .children(body.into_iter().map(|part| {
                                part.flex_none()
                                    .w_full()
                                    .pt(theme::px_space(tk::Space::Xs))
                                    .pb(theme::px_space(tk::Space::M))
                            }))
                            .child(self.holding()),
                    )
                    .child(crate::pick_list::scrollbar(&self.follow.scroll)),
            )
    }
}

#[cfg(test)]
#[path = "side_tests.rs"]
mod tests;
