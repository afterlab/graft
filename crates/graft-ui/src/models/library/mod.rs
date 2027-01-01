//! The Model library, a tab of the window: what one can make with which model, with a picture made by it, and one press
//! that downloads it and opens a workflow with it. The engine says what there is ([`catalog`]); downloads go the one way of
//! [`super::downloads`]; the grid, the pictures and the list of places are [`crate::gallery`]'s.
//!
//! The page has places ([`Place`]): Discover with a row for each thing to make, a page for each section, a model's own
//! page ([`page`]), what is installed ([`installed`]) with a page for each file, and the downloads ([`lists`]). [`try_it`]
//! is the press.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{HashState, InstalledModels, PrepareState};
use graft_tokens as tk;
use std::{cell::Cell, collections::HashMap, path::PathBuf, rc::Rc, sync::Arc};

use super::controls::{link, small};
use super::downloads;
use super::info::InfoPane;
use super::shelf::{self, Shelf};
use crate::bridge::EngineBridge;
use crate::gallery::grid::{Grid, Row, columns};
use crate::gallery::side::{self, side};
use crate::gallery::stage::{Changed, Places, Stage};
use crate::icons::{Icon, icon};
use crate::pick_list;
use crate::prefs::Page;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

pub(crate) mod card;
pub(crate) mod catalog;
pub(crate) mod installed;
mod lists;
mod page;
pub(crate) mod try_it;

use catalog::{Catalog, Filter, Line, SECTIONS};

/// Where one is in the library.
#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    Discover,
    /// All first choices.
    Picks,
    Section(&'static str),
    Installed,
    Downloads,
    /// The page of a model, by `plugin/id`.
    Card(SharedString),
    /// The page of a file on this PC.
    File(PathBuf),
    /// What the search field asks for.
    Search,
    /// What goes into an input: the kind of file, and the architectures it takes (none: all).
    Fitting {
        kind: String,
        archs: Vec<String>,
    },
}

impl Place {
    /// As the saved tabs have it. A search and what fits one input are gone with the session.
    pub fn saved(&self) -> String {
        match self {
            Self::Picks => "picks".to_owned(),
            Self::Section(id) => (*id).to_owned(),
            Self::Installed => "installed".to_owned(),
            Self::Downloads => "downloads".to_owned(),
            Self::Card(key) => format!("card:{key}"),
            Self::File(path) => match path.to_str() {
                Some(path) => format!("file:{path}"),
                // A path that is not text cannot be written down.
                None => "installed".to_owned(),
            },
            _ => "discover".to_owned(),
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.split_once(':') {
            Some(("card", key)) => Self::Card(key.to_owned().into()),
            Some(("file", path)) => Self::File(path.into()),
            _ => match text {
                "discover" => Self::Discover,
                "picks" => Self::Picks,
                "installed" => Self::Installed,
                "downloads" => Self::Downloads,
                id => Self::Section(catalog::SECTIONS.iter().find(|s| s.id == id)?.id),
            },
        })
    }
}

/// A place one came from, as it was.
struct Left {
    place: Place,
    top: ListOffset,
    cursor: Option<SharedString>,
    query: String,
}

/// The page without what moves on it: a frame of a film does not build it again.
struct Still {
    library: WeakEntity<LibraryView>,
    _follow: Subscription,
}

impl Render for Still {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.library
            .update(cx, |library, cx| library.draw(window, cx))
            .unwrap_or_else(|_| Empty.into_any_element())
    }
}

pub struct LibraryView {
    bridge: Entity<EngineBridge>,
    pub(crate) focus: FocusHandle,
    side_focus: FocusHandle,
    shelf: Entity<Shelf>,
    catalog: Arc<Catalog>,
    installed: Arc<InstalledModels>,
    hashing: HashState,
    /// Read once at least; before it nothing is said to be missing.
    read: bool,
    failed: Option<String>,
    shelf_page: installed::State,
    /// The page of a file, made when the first one is shown.
    info: Option<Entity<InfoPane>>,
    place: Place,
    history: Vec<Left>,
    /// The place was entered since the last draw: its list starts at the top, or where it was left.
    entered: bool,
    restore: Option<Left>,
    grid: Grid<Line>,
    search: Entity<InputState>,
    query: String,
    filter: Filter,
    /// Install by link, for a link in the search field.
    link: Entity<downloads::GetModels>,
    /// The version chosen on the page of a model.
    version: Option<usize>,
    version_focus: HashMap<usize, FocusHandle>,
    /// What Try it of the version on the page would fetch.
    needs: Option<page::Needs>,
    scroll: ScrollHandle,
    stage: Entity<Stage>,
    places: Places,
    /// The card the keyboard started a film on.
    looked_at: Option<SharedString>,
    still: Entity<Still>,
    size: Rc<Cell<Size<Pixels>>>,
    /// What the downloads were when the page was drawn last.
    seen: Vec<(String, PrepareState, u64)>,
    _follow: Vec<Subscription>,
}

impl LibraryView {
    pub fn new(bridge: Entity<EngineBridge>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder(SEARCH));
        let stage = cx.new(Stage::new);
        let shelf = shelf::of(&bridge, cx);
        let me = cx.entity();
        let still = cx.new(|cx| Still {
            library: me.downgrade(),
            _follow: cx.observe(&me, |_, _, cx| cx.notify()),
        });
        let follow = vec![
            cx.subscribe_in(&search, window, Self::typed),
            cx.subscribe(&stage, |_, _, _: &Changed, cx| cx.notify()),
            cx.observe(&shelf, |this, _, cx| this.take_shelf(cx)),
            cx.observe(&bridge, |this, _, cx| this.follow_downloads(cx)),
        ];
        let places = stage.read(cx).places.clone();
        let ui = bridge.read(cx).engine().map(|e| e.config.ui_folder());
        let mut view = Self {
            bridge,
            focus: cx.focus_handle(),
            side_focus: cx.focus_handle(),
            shelf: shelf.clone(),
            catalog: Arc::default(),
            installed: Arc::default(),
            hashing: HashState::default(),
            read: false,
            failed: None,
            shelf_page: installed::State::new(ui, window, cx),
            info: None,
            place: Place::Discover,
            history: Vec::new(),
            entered: true,
            restore: None,
            grid: Grid::default(),
            search,
            query: String::new(),
            filter: Filter {
                fits: true,
                free: false,
            },
            link: cx.new(|_| downloads::GetModels::default()),
            version: None,
            version_focus: HashMap::new(),
            needs: None,
            scroll: ScrollHandle::new(),
            stage,
            places,
            looked_at: None,
            still,
            size: Rc::default(),
            seen: Vec::new(),
            _follow: follow,
        };
        shelf.update(cx, |s, cx| s.want(cx));
        view.take_shelf(cx);
        view
    }

    /// The cards and files as they were read last; what is on screen stays until then.
    fn take_shelf(&mut self, cx: &mut Context<Self>) {
        let shelf = self.shelf.read(cx);
        (self.read, self.failed) = (shelf.read, shelf.failed.clone());
        (self.catalog, self.installed) = (shelf.catalog.clone(), shelf.all.clone());
        self.hashing = shelf.hashing;
        self.needs = None;
        let here = |id: &SharedString| installed::item_of(&self.installed, id).is_some();
        self.shelf_page.checked.retain(here);
        self.show_file(cx);
        cx.notify();
    }

    /// The page of the file one is at, as the registry knows it now.
    fn show_file(&mut self, cx: &mut Context<Self>) {
        let Place::File(path) = &self.place else {
            return;
        };
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let all = engine.models().list(&Default::default());
        let Some(entry) = all.into_iter().find(|e| e.path == *path) else {
            return;
        };
        let info = self.info.get_or_insert_with(|| {
            let shelf = self.shelf.clone();
            cx.new(|cx| InfoPane::new(Some(shelf), cx))
        });
        let choices = self.catalog.samplers.clone();
        info.update(cx, |info, cx| {
            info.offer(choices);
            info.show(super::view::Row::new(entry), cx)
        });
    }

    #[cfg(feature = "dev")]
    pub(crate) fn preset_search(
        &mut self,
        words: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let words = words.to_owned();
        self.search
            .update(cx, |s, cx| s.set_value(words.clone(), window, cx));
        self.query = words;
        self.go(Place::Search, window, cx);
    }

    pub(crate) fn place(&self) -> &Place {
        &self.place
    }

    /// The card the keyboard comes to.
    #[cfg(test)]
    pub(crate) fn at_card(&self) -> Option<SharedString> {
        self.grid.cursor().cloned()
    }

    #[cfg(test)]
    pub(crate) fn on_a_card(&mut self, window: &Window, cx: &mut Context<Self>) -> bool {
        let at = self.grid.cursor().cloned();
        at.is_some_and(|id| self.grid.handle(&id, cx).is_focused(window))
    }

    #[cfg(test)]
    pub(crate) fn room_to_scroll(&self) -> Pixels {
        self.scroll.max_offset().y
    }

    #[cfg(test)]
    pub(crate) fn show_catalog(&mut self, catalog: Catalog, cx: &mut Context<Self>) {
        self.show_installed(catalog, InstalledModels::default(), cx);
    }

    #[cfg(test)]
    pub(crate) fn show_installed(
        &mut self,
        catalog: Catalog,
        all: InstalledModels,
        cx: &mut Context<Self>,
    ) {
        self.shelf.update(cx, |s, cx| s.preset(catalog, all, cx));
    }

    /// Draws again when a download shown here got on; the bridge has news of other things all the time.
    fn follow_downloads(&mut self, cx: &mut Context<Self>) {
        let all = self.bridge.read(cx).downloads().iter();
        let now: Vec<_> = all
            .map(|p| {
                let percent = super::words::percent(p.done_bytes, p.total_bytes);
                // The page of the downloads shows the bytes too.
                let how_far = match self.place {
                    Place::Downloads => p.done_bytes,
                    _ => percent,
                };
                (p.id.clone(), p.state, how_far)
            })
            .collect();
        if now != self.seen {
            self.seen = now;
            cx.notify();
        }
    }

    // ----- places -----

    /// Goes to a place; Back leads here again.
    pub(crate) fn go(&mut self, place: Place, window: &mut Window, cx: &mut Context<Self>) {
        if place == self.place {
            return;
        }
        let left = Left {
            place: std::mem::replace(&mut self.place, place),
            top: self.grid.list.logical_scroll_top(),
            cursor: self.grid.cursor().cloned(),
            query: self.query.clone(),
        };
        self.history.push(left);
        if self.place == Place::Installed {
            // What uses the models may have changed since.
            self.shelf.update(cx, |s, cx| s.refresh(cx));
        }
        self.show_file(cx);
        self.enter(None, window, cx);
        if self.place != Place::Search && !self.query.is_empty() && !self.is_page() {
            self.query.clear();
            self.search.update(cx, |s, cx| s.set_value("", window, cx));
        }
    }

    fn is_page(&self) -> bool {
        matches!(self.place, Place::Card(_) | Place::File(_))
    }

    /// Installed, while nothing is.
    fn is_empty_shelf(&self) -> bool {
        let nothing = self.installed.files.is_empty() && self.installed.trash.is_empty();
        self.place == Place::Installed && self.read && nothing
    }

    fn enter(&mut self, back: Option<Left>, window: &mut Window, cx: &mut Context<Self>) {
        self.entered = true;
        self.restore = back;
        self.version = None;
        self.looked_at = None;
        self.scroll.set_offset(Point::default());
        self.stage.update(cx, |s, cx| s.hush(cx));
        // The card that had the keyboard is gone; a place chosen in the list keeps it there.
        if !self.side_focus.is_focused(window) && !self.typing(window, cx) {
            window.focus(&self.focus, cx);
        }
        cx.notify();
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        self.search.read(cx).focus_handle(cx).is_focused(window)
    }

    /// False when there is nowhere to go back to.
    pub(crate) fn back(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(left) = self.history.pop() else {
            return false;
        };
        self.place = left.place.clone();
        self.show_file(cx);
        // A search is as it was; elsewhere the field is empty.
        if self.query != left.query && (self.place == Place::Search || !self.typing(window, cx)) {
            self.query = left.query.clone();
            let query = left.query.clone();
            self.search
                .update(cx, |s, cx| s.set_value(query, window, cx));
        }
        self.enter(Some(left), window, cx);
        true
    }

    fn typed(
        &mut self,
        search: &Entity<InputState>,
        event: &InputEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            InputEvent::Change => {
                let query = search.read(cx).value().trim().to_owned();
                if query == self.query {
                    return;
                }
                self.query = query;
                self.entered = true;
                match (self.query.is_empty(), &self.place) {
                    (false, Place::Search) => cx.notify(),
                    (false, _) => self.go(Place::Search, window, cx),
                    (true, Place::Search) => {
                        if !self.back(window, cx) {
                            self.go(Place::Discover, window, cx);
                        }
                    }
                    (true, _) => {}
                }
            }
            InputEvent::PressEnter { .. } if catalog::is_link(&self.query) => {
                let query = self.query.clone();
                self.link.update(cx, |link, cx| link.look_up(&query, cx));
            }
            _ => {}
        }
    }

    fn clear_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // The field tells of its change, which leaves the results.
        self.search.update(cx, |s, cx| {
            s.set_value("", window, cx);
            s.focus(window, cx);
        });
        if self.place == Place::Search {
            self.query.clear();
            if !self.back(window, cx) {
                self.go(Place::Discover, window, cx);
            }
        }
    }

    fn key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let keys = &e.keystroke;
        match keys.key.as_str() {
            "f" if keys.modifiers.secondary(cx) => {
                // A page without the field: to where it is.
                if self.is_page() || self.is_empty_shelf() || self.place == Place::Downloads {
                    self.go(Place::Discover, window, cx);
                }
                let field = match self.place {
                    Place::Installed => &self.shelf_page.search,
                    _ => &self.search,
                };
                field.clone().update(cx, |s, cx| s.focus(window, cx));
            }
            "escape" if self.place == Place::Search => self.clear_search(window, cx),
            "escape" => {
                if !self.back(window, cx) {
                    return;
                }
            }
            "left" if keys.modifiers.alt => {
                if !self.back(window, cx) {
                    return;
                }
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    // ----- drawing -----

    fn title(&self) -> SharedString {
        match &self.place {
            Place::Discover => "Discover".into(),
            Place::Picks => "Good first choices".into(),
            Place::Section(id) => catalog::section(id).name.into(),
            Place::Installed => "Installed".into(),
            Place::Downloads => "Downloads".into(),
            Place::Search => "Search".into(),
            Place::Fitting { .. } => "For this input".into(),
            Place::Card(key) => match self.catalog.get(key) {
                Some(e) => e.info.title.clone().into(),
                None => "Model".into(),
            },
            Place::File(path) => {
                let name = path.file_name().unwrap_or_default();
                name.to_string_lossy().into_owned().into()
            }
        }
    }

    /// What stands under the title.
    fn about(&self, narrow: bool) -> String {
        let count = |n: usize| match n {
            1 => "1 model".to_owned(),
            n => format!("{n} models"),
        };
        if !self.read {
            return self.failed.clone().unwrap_or("Reading the models".into());
        }
        let all = &self.catalog;
        match &self.place {
            Place::Discover => {
                let solid = all.of("3d").count();
                let flat = all.cards.len() - solid;
                match all.device_size() {
                    Some(size) if narrow => format!("For your card, {size}"),
                    Some(size) => format!(
                        "{flat} models to try, and {solid} for 3D. Sizes are for your card, {size}."
                    ),
                    None => format!("{flat} models to try, and {solid} for 3D"),
                }
            }
            Place::Picks => count(all.picks().len()),
            Place::Section(id) => count(all.of(id).count()),
            Place::Installed => match narrow {
                true => installed::short_summary(&self.installed),
                false => installed::summary(&self.installed),
            },
            Place::Downloads => {
                "Downloads go on when you close this tab, and continue where they stopped after a restart."
                    .into()
            }
            Place::Search => match catalog::is_link(&self.query) {
                true => "A link".into(),
                false => match all.search(&self.query).len() {
                    // The page says so.
                    0 => String::new(),
                    n => format!("{} for “{}”", count(n), self.query),
                },
            },
            Place::Fitting { kind, archs } => {
                let kind = crate::display::words(kind).to_lowercase();
                let archs: Vec<String> = archs.iter().map(|a| super::arch_label(a)).collect();
                match archs.len() {
                    1..=3 => format!("Models with a {} {kind}", archs.join(" or ")),
                    _ => format!("Models with a file for a {kind} input"),
                }
            }
            Place::Card(_) | Place::File(_) => String::new(),
        }
    }

    fn header(&self, narrow: bool, stacked: bool, cx: &mut Context<Self>) -> Div {
        let words = div()
            .flex_1()
            .min_w(theme::scaled(tk::library::SEARCH_MIN))
            .child(
                div()
                    .id("library-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(self.title())
                    .type_role(tk::TypeRole::PageTitle)
                    .child(self.title()),
            )
            .child(
                div()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(self.about(narrow)),
            );
        let me = cx.entity();
        let pick = |what: fn(&mut Filter, bool)| {
            let me = me.clone();
            move |ix: usize, _: &mut Window, cx: &mut App| {
                me.update(cx, |this, cx| {
                    what(&mut this.filter, ix == 0);
                    this.entered = true;
                    cx.notify();
                })
            }
        };
        let choice = |a: &'static str, b: &'static str, first: bool| {
            vec![
                pick_list::Item::new(a).on(first),
                pick_list::Item::new(b).on(!first),
            ]
        };
        let filtered = !matches!(self.place, Place::Downloads | Place::Installed);
        let fits = (filtered && (!self.read || self.catalog.device.is_some())).then(|| {
            pick_list::dropdown(
                "library-fits",
                "Size",
                choice("Fits my card", "Any size", self.filter.fits),
                pick(|f, on| f.fits = on),
            )
            .tall()
        });
        let free = filtered.then(|| {
            pick_list::dropdown(
                "library-licence",
                "Licence",
                choice("Free, also for work", "Any licence", self.filter.free),
                pick(|f, on| f.free = on),
            )
            .tall()
        });
        let field = div()
            .when(!stacked, |d| d.w(theme::scaled(tk::library::SEARCH)))
            .when(stacked, |d| d.flex_1())
            .min_w(theme::scaled(tk::library::SEARCH_MIN))
            .child(
                Input::new(&self.search)
                    .large()
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .aria_label("Search the models, or paste a link")
                    .cleanable(true)
                    .prefix(icon(
                        Icon::Search,
                        tk::Size::IconSmall,
                        tk::ColorRole::Faint,
                    )),
            );
        div()
            .flex_none()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .pt(theme::px_space(tk::Space::Xl))
            .pb(theme::px_space(tk::Space::L))
            .child(words)
            .child(
                div()
                    .flex()
                    .when(stacked, |d| d.w_full())
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .map(|d| match self.place {
                        // What there is to do here; the search is for the pages with models.
                        Place::Downloads => {
                            let all = self.bridge.read(cx).downloads();
                            d.children(super::controls::pause_all(all))
                        }
                        Place::Installed => d.children(self.installed_tools(stacked, cx)),
                        _ => d.child(field),
                    })
                    .children(fits)
                    .children(free),
            )
    }

    fn side(&self, narrow: bool, window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let all = &self.catalog;
        let mut items = vec![side::Item::new("discover", Icon::Star, "Discover")];
        for s in &SECTIONS {
            let count = all.of(s.id).count();
            if count > 0 || (!self.read && s.id != "other") {
                let item = side::Item::new(s.id, s.icon, s.name).sub();
                items.push(match self.read {
                    true => item.count(count),
                    false => item,
                });
            }
        }
        let installed = side::Item::new("installed", Icon::Stack, "Installed").apart();
        items.push(
            match self.installed.models.len() + self.installed.loose().len() {
                0 => installed,
                n => installed.count(n),
            },
        );
        let going = |p: &&graft_core::Preparation| !p.state.is_over() && p.had_work();
        let going = (self.bridge.read(cx).downloads().iter())
            .filter(going)
            .count();
        let loads = side::Item::new("downloads", Icon::Download, "Downloads");
        items.push(match going {
            0 => loads,
            n => loads.count(n),
        });
        let foot = [
            side::Item::new("folders", Icon::FolderOpen, "Model folders…"),
            side::Item::new("tokens", Icon::Lock, "Access tokens…"),
        ];
        let on = match &self.place {
            Place::Discover | Place::Picks => "discover",
            Place::Section(id) => id,
            Place::Installed => "installed",
            Place::Downloads => "downloads",
            Place::Card(key) => match all.get(key) {
                Some(e) => catalog::section(&e.info.section).id,
                None => "",
            },
            Place::File(_) => "installed",
            Place::Search | Place::Fitting { .. } => "",
        };
        let me = cx.entity();
        side(
            "Model library",
            &items,
            &foot,
            None,
            on,
            narrow,
            &self.side_focus,
            window,
            move |id, window, cx| {
                let place = match id {
                    "discover" => Place::Discover,
                    "installed" => Place::Installed,
                    "downloads" => Place::Downloads,
                    "folders" | "tokens" => {
                        let page = Page::Models;
                        let show = crate::actions::ShowPreferences { page };
                        return window.dispatch_action(Box::new(show), cx);
                    }
                    id => Place::Section(catalog::section(id).id),
                };
                me.update(cx, |this, cx| this.go(place, window, cx));
            },
        )
    }

    /// The rows of the grid at this place; none where there is another page.
    fn rows(&self, columns: usize) -> Option<Vec<Row<Line>>> {
        let all = &self.catalog;
        // Without a card nothing is slower than another.
        let filter = Filter {
            fits: self.filter.fits && all.device.is_some(),
            ..self.filter
        };
        Some(match &self.place {
            Place::Discover => catalog::discover(all, filter, columns),
            Place::Picks => catalog::page(&all.picks(), filter, columns),
            Place::Section(id) => catalog::page(&all.shelf(id), filter, columns),
            Place::Installed if self.is_empty_shelf() => return None,
            Place::Installed => self.installed_rows(),
            Place::Search => catalog::found(all, &self.query, filter, columns),
            Place::Fitting { kind, archs } => {
                let fitting = all.fitting(kind, archs);
                match fitting.is_empty() {
                    true => vec![Row::Other(Line::Nothing)],
                    false => catalog::page(&fitting, filter, columns),
                }
            }
            Place::Downloads | Place::Card(_) | Place::File(_) => return None,
        })
    }

    /// The page: the list of places, and the place.
    fn draw(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.places.clear();
        let whole = match self.size.get().width {
            Pixels::ZERO => window.viewport_size().width,
            width => width,
        };
        let narrow = whole < theme::scaled(tk::library::NARROW);
        let list = match narrow {
            true => tk::library::SIDE_ICONS,
            false => tk::library::SIDE_WIDTH,
        };
        let margin = theme::scaled(match whole < theme::scaled(tk::library::ASIDE_FROM) {
            true => tk::library::MARGIN_NARROW,
            false => tk::library::MARGIN,
        });
        let width = (whole - theme::scaled(list) - margin * 2.0).max(theme::scaled(1.0));
        let gap = theme::px_space(tk::Space::L);
        let (columns, card) = columns(width, theme::scaled(tk::library::CARD_MIN), gap);
        let stacked = width < theme::scaled(tk::library::STACKED);

        let body = match self.rows(columns) {
            Some(_) if !self.read => Empty.into_any_element(),
            Some(rows) => {
                let high = match self.place {
                    Place::Installed => theme::scaled(tk::library::TABLE_ROW),
                    _ => {
                        let words = theme::scaled(tk::library::CARD_WORDS);
                        card * tk::library::COVER_RATIO + words + gap
                    }
                };
                self.grid.set(rows, self.entered, high);
                self.entered = false;
                self.grid.even(width, window, cx);
                if let Some(left) = self.restore.take() {
                    self.grid.list.scroll_to(left.top);
                    if let Some(id) = left.cursor {
                        self.grid.touch(&id);
                        let handle = self.grid.handle(&id, cx);
                        // Back on the card one came from, unless the keyboard is somewhere else.
                        // Not in the middle of a frame: a screen reader would hear of two places with the keyboard.
                        let from = self.focus.clone();
                        window.defer(cx, move |window, cx| {
                            if from.is_focused(window) {
                                window.focus(&handle, cx);
                            }
                        });
                    }
                }
                self.look(window, cx);
                let view = self.stage.read(cx).view.clone();
                let rows = list_of(self, card, width, margin, cx);
                pick_list::scrolling(
                    div()
                        .size_full()
                        .on_prepaint(move |b, _, _| view.set(b))
                        .child(rows),
                    &self.grid.list,
                )
                .into_any_element()
            }
            None => {
                self.entered = false;
                self.restore = None;
                let page = match &self.place {
                    Place::Card(key) => match self.catalog.get(key).cloned() {
                        Some(e) => self.page(&e, width, stacked, window, cx).into_any_element(),
                        None if self.read => small(
                            "This model is not in the library any more.",
                            tk::ColorRole::Muted,
                        )
                        .into_any_element(),
                        None => Empty.into_any_element(),
                    },
                    Place::File(_) => self.file_page(width, stacked, cx).into_any_element(),
                    Place::Installed if self.read => {
                        self.nothing_yet(width, window, cx).into_any_element()
                    }
                    Place::Downloads => self.downloads(window, cx).into_any_element(),
                    _ => Empty.into_any_element(),
                };
                let view = self.stage.read(cx).view.clone();
                pick_list::scrolling(
                    div()
                        .id("library-page")
                        .size_full()
                        .on_prepaint(move |b, _, _| view.set(b))
                        .overflow_y_scroll()
                        .track_scroll(&self.scroll)
                        // Not on the scrolled element itself: its end would count as something to scroll to.
                        .child(
                            div()
                                .px(margin)
                                .pb(margin)
                                .when(self.is_empty_shelf(), |d| {
                                    d.min_h_full().flex().flex_col().justify_center().pt(margin)
                                })
                                .child(page),
                        ),
                    &self.scroll,
                )
                .into_any_element()
            }
        };
        let short = width < theme::scaled(tk::library::ASIDE_FROM);
        // A library with nothing in it is one page with one question.
        let bare = self.is_page() || self.is_empty_shelf();
        let header = (!bare).then(|| self.header(short, stacked, cx).px(margin));
        let failed = self.failed.clone().filter(|_| self.read);
        let shelf = self.place == Place::Installed && self.read && !self.is_empty_shelf();
        let notes = shelf.then(|| self.installed_notes(cx)).flatten();
        let chosen = self.chosen_bar(cx);
        div()
            .size_full()
            .flex()
            .child(self.side(narrow, window, cx))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .children(header)
                    .children(
                        failed.map(|e| div().px(margin).child(small(e, tk::ColorRole::Error))),
                    )
                    .children(notes.map(|n| div().flex_none().px(margin).child(n)))
                    .child(body)
                    .children(chosen),
            )
            .into_any_element()
    }

    /// The film of the card the keyboard is on.
    fn look(&mut self, window: &Window, cx: &mut Context<Self>) {
        let at = self.grid.cursor().cloned();
        let at = at.filter(|id| {
            window.last_input_was_keyboard() && self.grid.handle(id, cx).is_focused(window)
        });
        if at == self.looked_at {
            return;
        }
        let before = std::mem::replace(&mut self.looked_at, at.clone());
        let film = at.and_then(|id| {
            let art = self.catalog.get(&id)?.art?;
            Some((id, art.loop_clip.as_deref()?))
        });
        let scale = window.scale_factor();
        self.stage.update(cx, |stage, cx| {
            if let Some(before) = before {
                stage.leave(&before, cx);
            }
            if let Some((id, path)) = film {
                stage.enter(id, path, scale, cx);
            }
        });
    }

    /// A line of the list.
    fn row(
        &mut self,
        ix: usize,
        card: Pixels,
        width: Pixels,
        margin: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let gap = theme::px_space(tk::Space::L);
        let row = match self.grid.row(ix).cloned() {
            Some(Row::Cards(ids)) if self.place == Place::Installed => {
                let rows = ids
                    .iter()
                    .map(|id| self.installed_row(id, width, window, cx));
                div().children(rows.collect::<Vec<_>>())
            }
            Some(Row::Cards(ids)) => {
                let all = self.catalog.clone();
                let cards: Vec<AnyElement> = (ids.iter())
                    .filter_map(|id| all.get(id))
                    .map(|e| self.card(e, card, window, cx).into_any_element())
                    .collect();
                div().flex().gap(gap).pb(gap).children(cards)
            }
            Some(Row::Other(Line::Shelf(what))) => {
                div().child(self.installed_between(what, width, cx))
            }
            Some(Row::Other(line)) => self.line(line, cx),
            None => div(),
        };
        row.w_full().px(margin).into_any_element()
    }

    fn line(&mut self, line: Line, cx: &mut Context<Self>) -> Div {
        let gap = theme::px_space(tk::Space::S);
        let me = cx.entity();
        match line {
            Line::Heading(text, more) => div()
                .w_full()
                .flex()
                .items_center()
                .justify_between()
                .pt(theme::px_space(tk::Space::M))
                .pb(gap)
                .child(
                    div()
                        .id(text)
                        .role(Role::Heading)
                        .aria_level(2)
                        .aria_label(text)
                        .type_role(tk::TypeRole::Title)
                        .child(text),
                )
                .children(more.map(|(label, to)| {
                    let place = match to {
                        "picks" => Place::Picks,
                        id => Place::Section(id),
                    };
                    link(
                        ("library-more", id_of(to)),
                        label.clone(),
                        move |window, cx| {
                            me.update(cx, |this, cx| this.go(place.clone(), window, cx))
                        },
                    )
                    .aria_label(SharedString::from(format!("{label}: {text}")))
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(icon(
                        Icon::CaretRight,
                        tk::Size::IconSmall,
                        tk::ColorRole::AccentHover,
                    ))
                })),
            Line::Hidden(count) => {
                let (what, are) = match (self.filter.fits, self.filter.free) {
                    (true, false) => ("slower on your card", "are"),
                    (false, true) => ("not free for every work", "are"),
                    _ => ("left out by the choices above", "are"),
                };
                let text = match count {
                    1 => format!("1 more is {what}."),
                    n => format!("{n} more {are} {what}."),
                };
                div()
                    .flex()
                    .items_center()
                    .gap(gap)
                    .pb(theme::px_space(tk::Space::L))
                    .child(
                        div()
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(text),
                    )
                    .child(link("library-all", "Show them", move |_, cx| {
                        me.update(cx, |this, cx| {
                            this.filter = Filter::default();
                            cx.notify();
                        })
                    }))
            }
            Line::Nothing => self.nothing_found(cx),
            Line::Link => {
                let (query, look) = (self.query.clone(), self.link.clone());
                div()
                    .flex()
                    .flex_col()
                    .items_start()
                    .gap(theme::px_space(tk::Space::M))
                    .child(
                        div()
                            .type_role(tk::TypeRole::Title)
                            .child("Install from this link"),
                    )
                    .child(
                        div()
                            .w_full()
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(self.query.clone()),
                    )
                    .child(
                        button("library-link", "Look it up", ButtonKind::Primary, true).on_click(
                            move |_, _, cx| look.update(cx, |l, cx| l.look_up(&query, cx)),
                        ),
                    )
                    .child(div().w_full().child(self.link.clone()))
            }
            Line::Parts => self.parts(cx),
            Line::Shelf(_) => div(),
        }
    }

    fn nothing_found(&mut self, cx: &mut Context<Self>) -> Div {
        let gap = theme::px_space(tk::Space::S);
        let searched = self.place == Place::Search;
        let (title, text) = match searched {
            true => (
                format!("No model for “{}”", self.query),
                "Try a shorter word, or what you want to make: song, upscale, voice.",
            ),
            false => (
                "No model of the library goes in there".to_owned(),
                "Search Hugging Face or Civitai, and paste the link into the search field above.",
            ),
        };
        let query = self.query.clone();
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(gap)
            .py(theme::px_space(tk::Space::Xxl))
            .child(icon(
                Icon::Search,
                tk::Size::IconLarge,
                tk::ColorRole::Muted,
            ))
            .child(div().type_role(tk::TypeRole::Title).child(title))
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(text),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_center()
                    .gap(gap)
                    .pt(gap)
                    .when(searched, |d| {
                        d.child(
                            button("library-clear", "Clear search", ButtonKind::Primary, true)
                                .on_click(
                                    cx.listener(|this, _, window, cx| {
                                        this.clear_search(window, cx)
                                    }),
                                ),
                        )
                    })
                    .child(
                        button(
                            "library-web",
                            "Search on Hugging Face",
                            ButtonKind::Secondary,
                            true,
                        )
                        .on_click(move |_, _, cx| {
                            let mut words = String::new();
                            for b in query.bytes() {
                                match b.is_ascii_alphanumeric() {
                                    true => words.push(b as char),
                                    false => words.push_str(&format!("%{b:02X}")),
                                }
                            }
                            cx.open_url(&format!("https://huggingface.co/models?search={words}"))
                        }),
                    ),
            )
    }
}

const SEARCH: &str = "Search, or paste a Hugging Face or Civitai link";

/// A number for an id made of a name and one.
fn id_of(place: &str) -> usize {
    SECTIONS
        .iter()
        .position(|s| s.id == place)
        .unwrap_or(SECTIONS.len())
}

fn list_of(
    view: &LibraryView,
    card: Pixels,
    width: Pixels,
    margin: Pixels,
    cx: &mut Context<LibraryView>,
) -> List {
    let draw = cx.processor(move |this: &mut LibraryView, ix: usize, window, cx| {
        this.row(ix, card, width, margin, window, cx)
    });
    list(view.grid.list.clone(), draw).size_full()
}

impl Focusable for LibraryView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for LibraryView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (size, me) = (self.size.clone(), cx.entity_id());
        let whole = StyleRefinement::default().absolute().inset_0().size_full();
        div()
            .id("model-library")
            .role(Role::Main)
            .aria_label("Model library")
            .track_focus(&self.focus)
            .key_context("ModelLibrary")
            .size_full()
            .relative()
            .overflow_hidden()
            .occlude()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_key_down(cx.listener(Self::key))
            .on_action(
                cx.listener(|this, _: &crate::actions::WorkflowBack, window, cx| {
                    if !this.back(window, cx) {
                        cx.propagate();
                    }
                }),
            )
            .on_mouse_down(
                MouseButton::Navigate(NavigationDirection::Back),
                cx.listener(|this, _, window, cx| {
                    if this.back(window, cx) {
                        cx.stop_propagation();
                    }
                }),
            )
            // How wide it is is known after the layout: another width is drawn with the next frame.
            .on_prepaint(move |b, window, _| {
                if size.replace(b.size) != b.size {
                    window.on_next_frame(move |_, cx| cx.notify(me));
                }
            })
            .child(crate::kept::kept(self.still.clone(), whole))
            .child(self.stage.clone())
    }
}
