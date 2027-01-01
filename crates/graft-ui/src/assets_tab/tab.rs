//! The Assets tab: the list of types and tags, the grid, what is ticked, and the way between its pages. The grid, the list
//! at the left, the pictures and what plays on them are [`crate::gallery`]'s; the page of one asset is [`super::page`].

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{AssetsExt as _, EngineEvent};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use graft_types::{AssetId, AssetKind, AssetList, AssetSort, AssetSummary};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use std::{cell::Cell, path::PathBuf};

use super::page::PageData;
use super::shelf::{Kept, Place, SORTS, Ticks, jump};
use super::{after, card, dialog, draft, export, files, import, samples, thumbs, words};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::gallery::grid::{Grid, Row, columns, rows};
use crate::gallery::side::{self, side};
use crate::gallery::stage::{Changed, Places, Stage};
use crate::icons::{Icon, icon};
use crate::models::controls::{small, tab_stop};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, with_icon};
use crate::{pick_list, popup};

const SEARCH: &str = "Search names, tags, descriptions";

/// What stands between the cards.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Line {
    /// An item that cannot be read, by its number.
    Damaged(usize),
    /// Nothing is here, or nothing was found.
    Nothing,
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
    tab: WeakEntity<AssetsView>,
    _follow: Subscription,
}

impl Render for Still {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tab
            .update(cx, |tab, cx| tab.draw(window, cx))
            .unwrap_or_else(|_| Empty.into_any_element())
    }
}

/// The buttons of the card a film plays on, over the film.
struct Over {
    tab: WeakEntity<AssetsView>,
    _follow: Subscription,
}

impl Render for Over {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tab
            .update(cx, |tab, cx| tab.over_film(cx))
            .ok()
            .flatten()
            .unwrap_or_else(div)
    }
}

pub struct AssetsView {
    pub(super) bridge: Entity<EngineBridge>,
    pub(crate) focus: FocusHandle,
    side_focus: FocusHandle,
    pub(super) list: Arc<AssetList>,
    cards: HashMap<SharedString, Arc<AssetSummary>>,
    order: Vec<AssetId>,
    /// One more with every list that came: the rows of the grid are made anew for it.
    serial: u64,
    laid: (u64, usize),
    read: bool,
    failed: Option<String>,
    reading: u64,
    pub(crate) place: Place,
    history: Vec<Left>,
    /// The place was entered since the last draw.
    entered: bool,
    restore: Option<Left>,
    pub(crate) grid: Grid<Line>,
    search: Entity<InputState>,
    pub(crate) query: String,
    /// The hint in the search field is the short one.
    short: bool,
    sort: AssetSort,
    pub(crate) ticks: Ticks,
    typed: (String, Option<Instant>),
    pub(crate) data: Option<PageData>,
    pub(super) scroll: ScrollHandle,
    pub(crate) stage: Entity<Stage>,
    pub(super) places: Places,
    looked_at: Option<SharedString>,
    /// How often the page was drawn.
    #[cfg(test)]
    pub(crate) drawn: usize,
    still: Entity<Still>,
    over: Entity<Over>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    _follow: Vec<Subscription>,
}

impl AssetsView {
    pub fn new(bridge: Entity<EngineBridge>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder(SEARCH));
        let stage = cx.new(Stage::new);
        let me = cx.entity();
        let still = cx.new(|cx| Still {
            tab: me.downgrade(),
            _follow: cx.observe(&me, |_, _, cx| cx.notify()),
        });
        let over = cx.new(|cx| Over {
            tab: me.downgrade(),
            _follow: cx.observe(&me, |_, _, cx| cx.notify()),
        });
        let follow = vec![
            cx.subscribe_in(&search, window, Self::typed),
            cx.subscribe(&stage, |_, _, _: &Changed, cx| cx.notify()),
            cx.subscribe(&bridge, |this, _, e: &BridgeEvent, cx| {
                if let EngineEvent::AssetsChanged { ids } = &*e.0 {
                    thumbs::look_again(ids, cx);
                    this.read_list(cx);
                    this.read_page(cx);
                }
            }),
        ];
        let places = stage.read(cx).places.clone();
        let mut view = Self {
            bridge,
            focus: cx.focus_handle(),
            side_focus: cx.focus_handle(),
            list: Arc::default(),
            cards: HashMap::new(),
            order: Vec::new(),
            serial: 1,
            laid: (0, 0),
            read: false,
            failed: None,
            reading: 0,
            place: Place::All,
            history: Vec::new(),
            entered: true,
            restore: None,
            grid: Grid::default(),
            search,
            query: String::new(),
            short: false,
            sort: AssetSort::default(),
            ticks: Ticks::default(),
            typed: (String::new(), None),
            data: None,
            scroll: ScrollHandle::new(),
            stage,
            places,
            looked_at: None,
            #[cfg(test)]
            drawn: 0,
            still,
            over,
            bounds: Rc::default(),
            _follow: follow,
        };
        view.read_list(cx);
        cx.set_global(super::Tab(cx.weak_entity()));
        view
    }

    // ----- what the library has -----

    /// The list on screen; under the page of an asset the one it was opened from.
    fn list_place(&self) -> Place {
        let before = self.history.iter().rev().map(|l| &l.place);
        let mut all = std::iter::once(&self.place).chain(before);
        all.find(|p| !p.is_page()).cloned().unwrap_or(Place::All)
    }

    /// Where the next session opens the tab.
    pub(crate) fn kept(&self) -> Kept {
        Kept {
            sort: self.sort,
            list: self.list_place(),
            page: match &self.place {
                Place::Asset(id, version) => Some((id.clone(), *version)),
                _ => None,
            },
        }
    }

    /// Goes where the last session left it.
    pub(crate) fn come_back(&mut self, kept: Kept, window: &mut Window, cx: &mut Context<Self>) {
        (self.sort, self.place) = (kept.sort, kept.list);
        self.enter(None, window, cx);
        if let Some((id, version)) = kept.page {
            self.go(Place::Asset(id, version), window, cx);
        }
    }

    /// The asset of this page is not in the library any more: its list comes back.
    pub(super) fn page_is_gone(&mut self, cx: &mut Context<Self>) {
        self.place = self.list_place();
        self.history.clear();
        (self.data, self.entered) = (None, true);
        self.read_list(cx);
    }

    /// The assets of this place as they are now, read in the background; what is on screen stays until then.
    fn read_list(&mut self, cx: &mut Context<Self>) {
        let of = self.list_place();
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.failed = Some("Assets need Graft's own engine.".into());
            return;
        };
        self.reading += 1;
        let reading = self.reading;
        let query = of.query(&self.query, self.sort);
        let read = async move { engine.assets().list(query).await };
        crate::rt::call(cx, read, move |this, list, cx| {
            if this.reading == reading {
                match list {
                    Ok(list) => this.take_list(list),
                    Err(e) => this.failed = Some(words::failure(&e)),
                }
                cx.notify();
            }
        });
    }

    fn take_list(&mut self, list: AssetList) {
        self.order = list.assets.iter().map(|a| a.id.clone()).collect();
        self.cards = (list.assets.iter())
            .map(|a| (a.id.as_str().to_owned().into(), Arc::new(a.clone())))
            .collect();
        self.ticks.keep(&self.order);
        self.list = Arc::new(list);
        self.serial += 1;
        (self.read, self.failed) = (true, None);
    }

    #[cfg(test)]
    pub(crate) fn show_list(&mut self, list: AssetList, cx: &mut Context<Self>) {
        self.reading += 1;
        self.take_list(list);
        cx.notify();
    }

    fn is_empty(&self) -> bool {
        self.read
            && self.list.counts.all == 0
            && self.place == Place::All
            && self.query.is_empty()
            && self.list.damaged.is_empty()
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
        // Another version of the same page is not another step back.
        let same = matches!((&left.place, &self.place), (Place::Asset(a, _), Place::Asset(b, _)) if a == b);
        if !same {
            self.history.push(left);
        }
        if !self.place.is_page() && !self.query.is_empty() {
            self.query.clear();
            self.search.update(cx, |s, cx| s.set_value("", window, cx));
        }
        self.enter(None, window, cx);
    }

    fn enter(&mut self, back: Option<Left>, window: &mut Window, cx: &mut Context<Self>) {
        self.entered = back.is_none() || !self.place.is_page();
        self.restore = back;
        self.looked_at = None;
        self.scroll.set_offset(Point::default());
        self.stage.update(cx, |s, cx| s.hush(cx));
        if !self.place.is_page() {
            self.ticks.clear();
        }
        self.read_list(cx);
        self.read_page(cx);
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
        if self.query != left.query {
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
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if matches!(event, InputEvent::Change) {
            let query = search.read(cx).value().trim().to_owned();
            if query != self.query {
                self.query = query;
                self.entered = true;
                self.read_list(cx);
            }
        }
    }

    fn clear_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.search.update(cx, |s, cx| {
            s.set_value("", window, cx);
            s.focus(window, cx);
        });
        self.query.clear();
        self.entered = true;
        self.read_list(cx);
        cx.notify();
    }

    fn go_to_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.place.is_page() && !self.back(window, cx) {
            self.go(Place::All, window, cx);
        }
        self.search.update(cx, |s, cx| s.focus(window, cx));
    }

    fn key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let (key, m) = (e.keystroke.key.as_str(), &e.keystroke.modifiers);
        let typing = self.typing(window, cx);
        match key {
            "f" if m.secondary(cx) => self.go_to_search(window, cx),
            "/" if !typing && !m.modified() => self.go_to_search(window, cx),
            "a" if m.secondary(cx) && !typing && !self.place.is_page() => {
                self.ticks.all(&self.order);
                cx.notify();
            }
            "escape" if !self.ticks.is_empty() && !self.place.is_page() => {
                self.ticks.clear();
                cx.notify();
            }
            "escape" if !self.query.is_empty() && !self.place.is_page() => {
                self.clear_search(window, cx)
            }
            "escape" if self.place.is_page() => {
                if !self.back(window, cx) {
                    self.go(Place::All, window, cx);
                }
            }
            "left" if m.alt => {
                if !self.back(window, cx) {
                    return;
                }
            }
            // The tab has just come up: the first arrow goes to the cards.
            "left" | "right" | "up" | "down" | "home"
                if !m.modified() && !self.place.is_page() && self.focus.is_focused(window) =>
            {
                self.go_to_first(window, cx)
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    /// A key on the card `id`.
    pub(super) fn card_key(
        &mut self,
        id: &AssetId,
        e: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let on = self.grid.cursor().cloned();
        let of: SharedString = id.as_str().to_owned().into();
        // A button on the card has its own Enter and Space.
        if on.as_ref() != Some(&of) || !self.grid.handle(&of, cx).is_focused(window) {
            return;
        }
        let (key, m) = (e.keystroke.key.as_str(), &e.keystroke.modifiers);
        if key == "menu" || (key == "f10" && m.shift) {
            let at = self.places.of(&of).map(|p| p.bounds.center());
            self.menu(id, at.unwrap_or_default(), window, cx);
            return cx.stop_propagation();
        }
        if m.secondary(cx) || m.alt || m.platform || m.function {
            return;
        }
        match key {
            // The card's press takes it when the key is let go.
            "space" | "enter" => return,
            "delete" => {
                if self.place == Place::Deleted {
                    return;
                }
                self.delete(id, window, cx)
            }
            "/" => return,
            _ => {
                let to = self.grid.step(key).or_else(|| {
                    let typed = e.keystroke.key_char.as_deref()?;
                    self.jump(typed)
                });
                let Some(to) = to else { return };
                self.grid.go(to, window, cx);
                cx.notify();
            }
        }
        cx.stop_propagation();
    }

    /// The card whose name begins with what was typed.
    fn jump(&mut self, typed: &str) -> Option<SharedString> {
        if !typed.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        let goes_on = self
            .typed
            .1
            .is_some_and(|at| at.elapsed() < tk::timing::TYPED);
        let before = std::mem::take(&mut self.typed.0);
        // The same letter again goes to the next one.
        let word = match goes_on && before != typed {
            true => format!("{before}{typed}"),
            false => typed.to_owned(),
        };
        let cursor = self.grid.cursor().cloned();
        let at = cursor.and_then(|c| self.order.iter().position(|id| id.as_str() == c.as_ref()));
        // A longer word may still mean the card one is on.
        let at = match word.chars().count() > 1 {
            true => at.and_then(|at| at.checked_sub(1)),
            false => at,
        };
        self.typed = (word.clone(), Some(Instant::now()));
        let names: Vec<&str> = self.list.assets.iter().map(|a| a.name.as_str()).collect();
        let found = jump(&names, at, &word)?;
        Some(self.order[found].as_str().to_owned().into())
    }

    // ----- what one does with assets -----

    pub(super) fn tick(&mut self, id: &AssetId, range: bool, cx: &mut Context<Self>) {
        match range {
            true => self.ticks.until(id, &self.order),
            false => self.ticks.flip(id),
        }
        self.grid.touch(&id.as_str().to_owned().into());
        cx.notify();
    }

    fn named(&self, ids: &[AssetId]) -> Vec<(AssetId, String)> {
        let all = ids.iter().filter_map(|id| {
            let name = match self.cards.get(id.as_str()) {
                Some(a) => a.name.clone(),
                None => self
                    .data
                    .as_ref()
                    .filter(|d| d.asset.id == *id)?
                    .asset
                    .name
                    .clone(),
            };
            Some((id.clone(), name))
        });
        all.collect()
    }

    /// Add asset with these files in it; files of assets are imported instead.
    pub(crate) fn add_files(
        &mut self,
        paths: Vec<PathBuf>,
        must_copy: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(bundle) = paths.iter().find(|p| files::is_bundle(p)) {
            return import::open(bundle.clone(), window, cx);
        }
        let start = dialog::Start {
            must_copy,
            ..dialog::Start::files(paths)
        };
        let me = cx.entity().downgrade();
        window.defer(cx, move |window, cx| {
            dialog::add(start, window, cx, move |changes, window, cx| {
                // The new one is seen: at the top of the list, with the keyboard on it.
                let first = changes.first().map(|c| c.asset.id.clone());
                me.update(cx, |this, cx| this.show_new(first, window, cx))
                    .ok();
            })
        });
    }

    fn show_new(&mut self, id: Option<AssetId>, window: &mut Window, cx: &mut Context<Self>) {
        if self.place == Place::Deleted || self.place.is_page() || !self.query.is_empty() {
            self.go(Place::All, window, cx);
        }
        if let Some(id) = id {
            self.restore = Some(Left {
                place: self.place.clone(),
                top: ListOffset::default(),
                cursor: Some(id.as_str().to_owned().into()),
                query: String::new(),
            });
        }
        self.read_list(cx);
    }

    fn paste(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(engine) = super::engine(cx) else {
            return;
        };
        let item = cx.read_from_clipboard();
        let (paths, made) = item.map(|i| files::pasted(&i, &engine)).unwrap_or_default();
        if paths.is_empty() {
            return after::say("There is no picture or file on the clipboard.", cx);
        }
        self.add_files(paths, !made.is_empty(), window, cx);
    }

    fn delete(&mut self, id: &AssetId, window: &mut Window, cx: &mut Context<Self>) {
        let ids = self.ticks.about(id, &self.order);
        self.delete_all(ids, window, cx);
    }

    pub(super) fn delete_all(
        &mut self,
        ids: Vec<AssetId>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let me = cx.entity().downgrade();
        let which = self.named(&ids);
        // The keyboard goes on to the card after them.
        let mut next = self.order.iter().skip_while(|id| !ids.contains(id));
        let next = next.find(|id| !ids.contains(id)).cloned();
        let next = next.or_else(|| {
            self.order
                .iter()
                .rev()
                .find(|id| !ids.contains(id))
                .cloned()
        });
        window.defer(cx, move |window, cx| {
            after::delete(which, window, cx, move |window, cx| {
                me.update(cx, |this, cx| {
                    this.ticks.clear();
                    let page = matches!(&this.place, Place::Asset(id, _) if ids.contains(id));
                    if page && !this.back(window, cx) {
                        this.go(Place::All, window, cx);
                    }
                    if !page && let Some(next) = &next {
                        let next = next.as_str().to_owned().into();
                        this.grid.go(next, window, cx);
                    }
                    cx.notify();
                })
                .ok();
            })
        });
    }

    pub(super) fn restore(&mut self, ids: Vec<AssetId>, cx: &mut Context<Self>) {
        let Some(engine) = super::engine(cx) else {
            return;
        };
        let answer = crate::rt::spawn(async move { engine.assets().restore(ids).await });
        super::when(answer, cx, |back, cx| match back {
            Ok(changes) => {
                let names = words::names(changes.iter().map(|c| c.asset.name.as_str()));
                after::say(format!("Restored {names}."), cx)
            }
            Err(e) => after::failed(format!("Not restored: {}", words::failure(&e)), cx),
        });
        self.ticks.clear();
    }

    pub(super) fn duplicate(&mut self, id: AssetId, cx: &mut Context<Self>) {
        let Some(engine) = super::engine(cx) else {
            return;
        };
        let answer = crate::rt::spawn(async move { engine.assets().duplicate(id).await });
        super::when(answer, cx, |copy, cx| match copy {
            Ok(c) => after::done(format!("Made @{}.", c.asset.name), &[c], cx),
            Err(e) => after::failed(format!("Not duplicated: {}", words::failure(&e)), cx),
        });
    }

    /// The folder with the first file that is there.
    pub(super) fn show_in_folder(&mut self, id: AssetId, cx: &mut Context<Self>) {
        let Some(engine) = super::engine(cx) else {
            return;
        };
        let answer = crate::rt::spawn(async move { engine.assets().files(id, None).await });
        super::when(answer, cx, |files, cx| {
            let ready = files
                .unwrap_or_default()
                .into_iter()
                .find_map(|f| match f.state {
                    graft_types::FileState::Ready { path } => Some(path),
                    _ => None,
                });
            match ready {
                Some(path) => cx.reveal_path(&path),
                None => after::failed("None of its files is there any more.", cx),
            }
        });
    }

    /// Asks for tags and gives them to the assets.
    pub(super) fn add_tag(
        &mut self,
        ids: Vec<AssetId>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use crate::dialog::form::{Field, Form, Problem};
        let mut known: Vec<_> = self.list.counts.tags.iter().collect();
        known.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        let known: Vec<&str> = known.iter().take(6).map(|(t, _)| t.as_str()).collect();
        let about = match known.is_empty() {
            true => "One or more, with commas between them.".to_owned(),
            false => format!(
                "With commas between them. Tags you have: {}",
                known.join(", ")
            ),
        };
        let title = match ids.len() {
            1 => format!(
                "Add a tag to {}",
                words::names(self.named(&ids).iter().map(|(_, n)| n.as_str()))
            ),
            n => format!("Add a tag to {}", words::assets(n)),
        };
        let form = Form::new(title)
            .field(Field::new("tag", "Tag").about(about))
            .main("Add Tag");
        window.defer(cx, move |window, cx| {
            form.open(window, cx, move |values, _, cx| {
                let tags = draft::tags(values.text("tag"));
                if tags.is_empty() {
                    return Task::ready(Err(Problem::at("tag", "Type a tag.")));
                }
                let Some(engine) = super::engine(cx) else {
                    return Task::ready(Err(Problem::of("There is no engine.")));
                };
                let said = tags.join(", ");
                let ids = ids.clone();
                let answer =
                    crate::rt::spawn(async move { engine.assets().tag(ids, tags, vec![]).await });
                cx.spawn(async move |cx| {
                    let done = answer.recv().await.map_err(|_| Problem::of("No answer"))?;
                    let changes = done.map_err(|e| Problem::at("tag", words::failure(&e)))?;
                    cx.update(|cx| after::done(format!("Tagged: {said}."), &changes, cx));
                    Ok(())
                })
            });
        });
    }

    /// The menu of a card, or of the page: what it is about are the ticked cards when it is one of them.
    pub(super) fn menu(
        &mut self,
        id: &AssetId,
        at: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.grid.touch(&id.as_str().to_owned().into());
        let ids = match self.place.is_page() {
            true => vec![id.clone()],
            false => self.ticks.about(id, &self.order),
        };
        let me = cx.entity().downgrade();
        let act =
            |label: &str, run: fn(&mut Self, Vec<AssetId>, &mut Window, &mut Context<Self>)| {
                let (me, ids) = (me.clone(), ids.clone());
                popup::Item::new(label.to_owned(), move |window, cx| {
                    me.update(cx, |this, cx| run(this, ids.clone(), window, cx))
                        .ok();
                })
            };
        let deleted = self.is_deleted(id);
        let many = ids.len() > 1;
        let mut items = Vec::new();
        if deleted {
            items.push(act("Restore", |this, ids, _, cx| this.restore(ids, cx)).icon(Icon::Undo));
        } else {
            if !many {
                items.push(
                    act("Use", |_, ids, window, cx| {
                        super::use_in_workflow(ids[0].clone(), window, cx)
                    })
                    .icon(Icon::Plus),
                );
                if !self.place.is_page() {
                    items.push(
                        act("Open", |this, ids, window, cx| {
                            this.go(Place::Asset(ids[0].clone(), None), window, cx)
                        })
                        .icon(crate::pages::PageKind::Assets.icon())
                        .keys("Enter"),
                    );
                }
                items.push(
                    act("Edit…", |_, ids, window, cx| {
                        dialog::edit(ids[0].clone(), window, cx, |_, _, _| {})
                    })
                    .icon(Icon::Edit),
                );
                items.push(popup::Item::separator());
            }
            items.push(
                act("Add Tag…", |this, ids, window, cx| {
                    this.add_tag(ids, window, cx)
                })
                .icon(Icon::Asterisk),
            );
            if !many {
                items.push(
                    act("Duplicate", |this, ids, _, cx| {
                        this.duplicate(ids[0].clone(), cx)
                    })
                    .icon(Icon::Copy),
                );
            }
            items.push(
                act("Export…", |this, ids, window, cx| {
                    let which = this.named(&ids);
                    export::open(which, window, cx)
                })
                .icon(Icon::Send),
            );
            if !many {
                items.push(
                    act("Show in Folder", |this, ids, _, cx| {
                        this.show_in_folder(ids[0].clone(), cx)
                    })
                    .icon(Icon::FolderOpen),
                );
            }
            if self.place.is_page() && self.earlier() > 0 {
                items.push(
                    act("Remove Earlier Versions…", |this, _, window, cx| {
                        this.remove_earlier(window, cx)
                    })
                    .icon(Icon::Clock),
                );
            }
            items.push(popup::Item::separator());
            items.push(
                act(
                    if many { "Delete Them" } else { "Delete" },
                    |this, ids, window, cx| this.delete_all(ids, window, cx),
                )
                .icon(Icon::Trash)
                .keys("Delete"),
            );
        }
        popup::open(items, at, window, cx);
        cx.notify();
    }

    fn is_deleted(&self, id: &AssetId) -> bool {
        match self.place.is_page() {
            true => self.data.as_ref().is_some_and(|d| d.deleted),
            false => self
                .cards
                .get(id.as_str())
                .is_some_and(|a| a.deleted.is_some()),
        }
    }

    // ----- drawing -----

    fn title(&self) -> SharedString {
        match &self.place {
            Place::All => "All assets".into(),
            Place::Kind(k) => words::kinds(*k).into(),
            Place::Tag(tag) => tag.clone().into(),
            Place::Deleted => "Deleted".into(),
            Place::Asset(..) => match &self.data {
                Some(d) => format!("@{}", d.asset.name).into(),
                None => "Asset".into(),
            },
        }
    }

    fn about(&self) -> String {
        if !self.read {
            return self.failed.clone().unwrap_or("Reading your assets".into());
        }
        let n = words::assets(self.list.total);
        match &self.place {
            _ if !self.query.is_empty() => format!("{n} for “{}”", self.query),
            Place::Deleted => {
                "What you delete waits here for 30 days and can be restored. Then Graft removes it for good.".into()
            }
            _ => format!("{n}. Write @ and a name in any prompt, or drag a card into a workflow."),
        }
    }

    pub(super) fn add_button(id: &'static str) -> Stateful<Div> {
        with_icon(
            button(id, "Add asset", ButtonKind::Primary, true),
            Icon::Plus,
            tk::ColorRole::OnAccent,
        )
        .h(theme::px_size(tk::Size::ListRow))
    }

    fn header(&self, stacked: bool, cx: &mut Context<Self>) -> Div {
        let words = div()
            .flex_1()
            .min_w(theme::scaled(tk::library::SEARCH_MIN))
            .child(
                div()
                    .id("assets-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(self.title())
                    .type_role(tk::TypeRole::PageTitle)
                    .child(self.title()),
            )
            .child(
                div()
                    .id("assets-about")
                    .role(Role::Status)
                    .aria_label(self.about())
                    .pt(theme::px_space(tk::Space::Xs))
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(self.about()),
            );
        let field = div()
            .when(!stacked, |d| d.w(theme::scaled(tk::assets::SEARCH)))
            .when(stacked, |d| d.flex_1())
            .min_w(theme::scaled(tk::library::SEARCH_MIN))
            .child(
                Input::new(&self.search)
                    .large()
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .aria_label("Search your assets by name, tag or description")
                    .cleanable(true)
                    .prefix(icon(
                        Icon::Search,
                        tk::Size::IconSmall,
                        tk::ColorRole::Faint,
                    )),
            );
        let me = cx.entity().downgrade();
        let sorts = SORTS
            .iter()
            .map(|(sort, label)| pick_list::Item::new(*label).on(*sort == self.sort))
            .collect();
        let sort = pick_list::dropdown("assets-sort", "Sort by", sorts, move |ix, _, cx| {
            me.update(cx, |this, cx| {
                this.sort = SORTS[ix].0;
                this.entered = true;
                this.read_list(cx);
            })
            .ok();
        })
        .tall();
        let add = Self::add_button("assets-add").on_click(
            cx.listener(|this, _, window, cx| this.add_files(Vec::new(), false, window, cx)),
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
                    .flex_wrap()
                    .when(stacked, |d| d.w_full())
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .children(stacked.then(|| self.places_list(cx)))
                    .child(field)
                    .child(sort)
                    .when(self.place != Place::Deleted, |d| d.child(add)),
            )
    }

    /// The places of the list at the left: those that hold something.
    fn items(&self) -> Vec<side::Item> {
        let counts = &self.list.counts;
        let mut items =
            vec![side::Item::new("all", Icon::Bookmark, "All assets").count(counts.all)];
        for k in AssetKind::ALL {
            if let Some(n) = counts.kinds.get(&k).filter(|n| **n > 0) {
                let item = side::Item::new(k.as_str(), words::icon(k), words::kinds(k));
                items.push(item.sub().count(*n));
            }
        }
        let mut tags: Vec<_> = counts.tags.iter().collect();
        tags.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (ix, (tag, n)) in tags.into_iter().enumerate() {
            let id = format!("tag:{tag}");
            let item = side::Item::new(id, Icon::Asterisk, tag.clone()).count(*n);
            items.push(match ix {
                0 => item.apart().title("Tags"),
                _ => item,
            });
        }
        items
    }

    fn foot(&self) -> [side::Item; 2] {
        let deleted = side::Item::new("deleted", Icon::Trash, "Deleted");
        [
            side::Item::new("import", Icon::ToNewest, "Import…"),
            match self.list.counts.deleted {
                0 => deleted,
                n => deleted.count(n),
            },
        ]
    }

    /// The place that is lit in the list.
    fn on(&self) -> SharedString {
        let of = |a: &graft_types::Asset| Place::Kind(a.kind).id();
        let page = self.data.as_ref().filter(|_| self.place.is_page());
        let id = match page {
            Some(d) if d.deleted => Place::Deleted.id(),
            Some(d) => of(&d.asset),
            None => self.place.id(),
        };
        id.unwrap_or_default()
    }

    fn pressed(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        match id {
            "import" => import::choose(window, cx),
            id => {
                if let Some(place) = Place::of(id) {
                    self.go(place, window, cx)
                }
            }
        }
    }

    fn side(&self, window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let note = match (self.read, self.list.counts.bytes) {
            (false, _) => None,
            (true, 0) => Some("Nothing stored yet".to_owned()),
            (true, bytes) => Some(format!("{} on this PC", size_label(bytes))),
        };
        let me = cx.entity().downgrade();
        side(
            "Assets",
            &self.items(),
            &self.foot(),
            note.map(Into::into),
            &self.on(),
            false,
            &self.side_focus,
            window,
            move |id, window, cx| {
                me.update(cx, |this, cx| this.pressed(id, window, cx)).ok();
            },
        )
    }

    /// The same places as a dropdown, where there is no room for the list.
    fn places_list(&self, cx: &mut Context<Self>) -> pick_list::Dropdown {
        let on = self.on();
        let (items, foot) = (self.items(), self.foot());
        let ids: Vec<SharedString> = items.iter().chain(&foot).map(|i| i.id.clone()).collect();
        let shown = items.iter().chain(&foot).map(|i| {
            let item = pick_list::Item::new(i.label.clone()).on(i.id == on);
            match i.count {
                Some(n) => item.detail(n.to_string()),
                None => item,
            }
        });
        let me = cx.entity().downgrade();
        pick_list::dropdown(
            "assets-places",
            "Show",
            shown.collect(),
            move |ix, window, cx| {
                me.update(cx, |this, cx| this.pressed(&ids[ix], window, cx))
                    .ok();
            },
        )
        .tall()
    }

    fn rows(&self, columns: usize) -> Vec<Row<Line>> {
        let mut all: Vec<Row<Line>> = Vec::new();
        if self.place == Place::All && self.query.is_empty() {
            all.extend((0..self.list.damaged.len()).map(|ix| Row::Other(Line::Damaged(ix))));
        }
        if self.order.is_empty() {
            all.push(Row::Other(Line::Nothing));
        }
        let ids = self.order.iter().map(|id| id.as_str().to_owned().into());
        all.extend(rows(ids, columns));
        all
    }

    /// What stands in the empty search field, as long as there is room for it.
    fn hint(&mut self, alone: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.short == alone {
            return;
        }
        self.short = alone;
        let hint = if alone { "Search" } else { SEARCH };
        let search = self.search.clone();
        // Not while the page is drawn.
        window.defer(cx, move |window, cx| {
            search.update(cx, |s, cx| s.set_placeholder(hint, window, cx))
        });
    }

    /// The page: the list of places, and the place.
    fn draw(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.places.clear();
        #[cfg(test)]
        {
            self.drawn += 1;
        }
        let whole = match self.bounds.get().size.width {
            Pixels::ZERO => window.viewport_size().width,
            width => width,
        };
        let alone = whole < theme::scaled(tk::assets::ONE_COLUMN);
        self.hint(alone, window, cx);
        let margin = theme::scaled(match whole < theme::scaled(tk::library::ASIDE_FROM) {
            true => tk::library::MARGIN_NARROW,
            false => tk::library::MARGIN,
        });
        let list = if alone {
            Pixels::ZERO
        } else {
            theme::scaled(tk::library::SIDE_WIDTH)
        };
        let width = (whole - list - margin * 2.0).max(theme::scaled(1.0));
        let empty = self.is_empty();
        let body = match self.place.is_page() || empty {
            true => self.single(empty, width, margin, alone, window, cx),
            false => self.cards(width, margin, window, cx),
        };
        let header = (!self.place.is_page() && !empty).then(|| {
            // One line while the search, the order and the button fit beside the title.
            let stacked = alone || width < theme::scaled(tk::library::STACKED);
            self.header(stacked && alone, cx).px(margin)
        });
        let failed = self.failed.clone().filter(|_| self.read);
        let bar = self.bar(margin, cx);
        div()
            .size_full()
            .flex()
            .children((!alone).then(|| self.side(window, cx)))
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
                    .child(body)
                    .children(bar),
            )
            .into_any_element()
    }

    /// A page that is no grid: one asset, or the library with nothing in it.
    fn single(
        &mut self,
        empty: bool,
        width: Pixels,
        margin: Pixels,
        alone: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.entered = false;
        let page = match empty {
            true => self.nothing_yet(width, alone, cx).into_any_element(),
            false => self.page(width, window, cx),
        };
        let view = self.stage.read(cx).view.clone();
        pick_list::scrolling(
            div()
                .id("assets-page")
                .size_full()
                .on_prepaint(move |b, _, _| view.set(b))
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .child(
                    div()
                        .px(margin)
                        .pb(margin)
                        .when(empty, |d| {
                            d.min_h_full().flex().flex_col().justify_center().pt(margin)
                        })
                        .child(page),
                ),
            &self.scroll,
        )
        .into_any_element()
    }

    fn cards(
        &mut self,
        width: Pixels,
        margin: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if !self.read {
            return Empty.into_any_element();
        }
        let gap = theme::px_space(tk::Space::L);
        let (columns, card) = columns(width, theme::scaled(tk::assets::CARD_MIN), gap);
        let now = (self.serial, columns);
        if self.entered || self.laid != now {
            let high = card::picture_high(card) + theme::scaled(tk::assets::CARD_WORDS);
            self.grid.set(self.rows(columns), self.entered, high + gap);
            self.laid = now;
            self.entered = false;
        }
        self.grid.even(width, window, cx);
        if let Some(left) = self.restore.take_if(|l| {
            // It waits for the list that has the card.
            l.cursor.as_ref().is_none_or(|c| self.cards.contains_key(c))
        }) {
            self.grid.list.scroll_to(left.top);
            if let Some(id) = left.cursor {
                self.grid.touch(&id);
                let handle = self.grid.handle(&id, cx);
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
        let draw = cx.processor(move |this: &mut Self, ix: usize, window, cx| {
            this.row(ix, card, margin, window, cx)
        });
        let rows = list(self.grid.list.clone(), draw).size_full();
        pick_list::scrolling(
            div()
                .id("assets-grid")
                .role(Role::Grid)
                .aria_label(self.title())
                .aria_row_count(self.laid_rows())
                .size_full()
                .on_prepaint(move |b, _, _| view.set(b))
                .child(rows),
            &self.grid.list,
        )
        .into_any_element()
    }

    fn laid_rows(&self) -> usize {
        self.grid.list.item_count()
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
            let a = self.cards.get(&id)?.clone();
            let file = card::shown(&a).filter(|f| f.kind == graft_types::FileKind::Video)?;
            let path = thumbs::seen(&a.id, file, window, cx)?.path.clone()?;
            Some((id, path))
        });
        let scale = window.scale_factor();
        self.stage.update(cx, |stage, cx| {
            if let Some(before) = before {
                stage.leave(&before, cx);
            }
            if let Some((id, path)) = film {
                stage.enter(id, &path, scale, cx);
            }
        });
    }

    fn over_film(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let id = self.stage.read(cx).film_on()?.clone();
        let a = self.cards.get(&id)?.clone();
        let place = self.places.of(&id)?;
        let from = place.bounds.origin - self.bounds.get().origin;
        let controls = self.controls(&a, true, cx);
        Some(
            div()
                .absolute()
                .left(from.x)
                .top(from.y)
                .w(place.bounds.size.width)
                .h(place.bounds.size.height)
                .children(controls),
        )
    }

    fn row(
        &mut self,
        ix: usize,
        card: Pixels,
        margin: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let gap = theme::px_space(tk::Space::L);
        let row = match self.grid.row(ix).cloned() {
            Some(Row::Cards(ids)) => {
                let cards: Vec<_> = ids
                    .iter()
                    .filter_map(|id| self.cards.get(id).cloned())
                    .collect();
                let cards: Vec<_> = cards
                    .iter()
                    .map(|a| self.card(a, card, window, cx))
                    .collect();
                // The ring of a card reaches a little out of it.
                div()
                    .id(("assets-row", ix))
                    .role(Role::Row)
                    .flex()
                    .gap(gap)
                    .pt(theme::scaled(tk::assets::RING))
                    .pb(gap - theme::scaled(tk::assets::RING))
                    .children(cards)
                    .into_any_element()
            }
            Some(Row::Other(Line::Damaged(ix))) => self.damaged(ix, cx).into_any_element(),
            Some(Row::Other(Line::Nothing)) => self.nothing(cx).into_any_element(),
            None => Empty.into_any_element(),
        };
        div().w_full().px(margin).child(row).into_any_element()
    }

    fn damaged(&self, ix: usize, cx: &mut Context<Self>) -> Div {
        let Some(item) = self.list.damaged.get(ix) else {
            return div();
        };
        let _ = cx;
        let file = item.file.clone();
        let show = move |cx: &mut App| {
            if let Some(engine) = super::engine(cx) {
                cx.reveal_path(&engine.config.data_dir.join("assets").join(&file));
            }
        };
        div()
            .w_full()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::M))
            .mb(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Warn))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(icon(Icon::Warning, tk::Size::Icon, tk::ColorRole::Warn))
            .child(
                div()
                    .flex_1()
                    .min_w(theme::scaled(tk::library::SEARCH_MIN))
                    .child(format!("An asset cannot be read: {}", item.file))
                    .child(small(
                        format!("{}. Its file was left as it is.", item.message),
                        tk::ColorRole::Muted,
                    )),
            )
            .child(
                button(
                    ("asset-damaged", ix),
                    "Show in Folder",
                    ButtonKind::Secondary,
                    true,
                )
                .on_click(move |_, _, cx| show(cx)),
            )
    }

    /// A place with no card: what one can do about it.
    fn nothing(&self, cx: &mut Context<Self>) -> Div {
        let searched = !self.query.is_empty();
        let (glyph, title, text) = match &self.place {
            _ if searched => (
                Icon::Search,
                format!("No asset for “{}”", self.query),
                "Names, tags, labels and descriptions are searched. Try a shorter word.",
            ),
            Place::Deleted => (
                Icon::Trash,
                "Nothing is deleted".to_owned(),
                "What you delete waits here for 30 days and can be restored.",
            ),
            _ => (
                Icon::Bookmark,
                format!("Nothing in {} any more", self.title()),
                "The other assets are under All assets.",
            ),
        };
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xxl))
            .child(icon(glyph, tk::Size::IconLarge, tk::ColorRole::Muted))
            .child(div().type_role(tk::TypeRole::Title).child(title))
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(text),
            )
            .when(searched, |d| {
                d.child(
                    button("assets-clear", "Clear search", ButtonKind::Primary, true)
                        .on_click(cx.listener(|this, _, window, cx| this.clear_search(window, cx))),
                )
            })
            .when(!searched, |d| {
                d.child(
                    button("assets-all", "See all assets", ButtonKind::Secondary, true).on_click(
                        cx.listener(|this, _, window, cx| this.go(Place::All, window, cx)),
                    ),
                )
            })
    }

    /// What can be done with the ticked cards.
    fn bar(&self, margin: Pixels, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        if self.ticks.is_empty() || self.place.is_page() {
            return None;
        }
        let n = self.ticks.len();
        let ids = self.ticks.ids(&self.order);
        let press =
            |id: &'static str,
             label: &'static str,
             kind: ButtonKind,
             run: fn(&mut Self, Vec<AssetId>, &mut Window, &mut Context<Self>)| {
                let ids = ids.clone();
                button(id, label, kind, true).on_click(
                    cx.listener(move |this, _, window, cx| run(this, ids.clone(), window, cx)),
                )
            };
        let buttons = match self.place == Place::Deleted {
            true => vec![press(
                "assets-restore",
                "Restore",
                ButtonKind::Primary,
                |this, ids, _, cx| this.restore(ids, cx),
            )],
            false => vec![
                press(
                    "assets-tag",
                    "Add tag…",
                    ButtonKind::Secondary,
                    Self::add_tag,
                ),
                press(
                    "assets-export",
                    "Export…",
                    ButtonKind::Secondary,
                    |this, ids, window, cx| {
                        let which = this.named(&ids);
                        export::open(which, window, cx)
                    },
                ),
                press(
                    "assets-delete",
                    "Delete",
                    ButtonKind::Danger,
                    Self::delete_all,
                ),
            ],
        };
        let said = format!("{n} selected");
        Some(
            div()
                .id("assets-bar")
                .debug_selector(|| "assets-bar".into())
                .role(Role::Toolbar)
                .aria_label(format!("{}, {said}", words::assets(n)))
                .absolute()
                .left(margin)
                .right(margin)
                .bottom(theme::px_space(tk::Space::L))
                .min_h(theme::scaled(tk::assets::BAR))
                .occlude()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .py(theme::px_space(tk::Space::Xs))
                .pl(theme::px_space(tk::Space::L))
                .pr(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::Chrome))
                .elevation(tk::Elevation::Popup)
                .child(
                    div()
                        .id("assets-count")
                        .role(Role::Status)
                        .aria_label(said.clone())
                        .flex_1()
                        .child(said),
                )
                .children(buttons)
                .child(
                    tab_stop(crate::chrome::icon_button(
                        "assets-none",
                        Icon::Close,
                        false,
                        true,
                    ))
                    .aria_label("Select none")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.ticks.clear();
                        cx.notify();
                    })),
                ),
        )
    }

    /// The library with nothing in it: what it is for, how a name is used, and the way to the first one.
    fn nothing_yet(&self, width: Pixels, alone: bool, cx: &mut Context<Self>) -> Div {
        // Where there is little room the buttons come into view before the pictures are large.
        let part = if alone { tk::assets::SAMPLE_ALONE } else { 1.0 };
        let sample = size(
            theme::scaled(tk::assets::SAMPLE * part),
            theme::scaled(tk::assets::SAMPLE_HIGH * part),
        );
        let above = if alone { tk::Space::M } else { tk::Space::Xxl };
        let radius = theme::px_radius(tk::Radius::Large);
        let samples = samples::pictures().iter().map(|picture| {
            img(picture.clone())
                .w(sample.width)
                .h(sample.height)
                .rounded(radius)
        });
        let sound = div()
            .w(sample.width)
            .h(sample.height)
            .rounded(radius)
            .bg(thumbs::sound_field())
            .p(theme::px_space(tk::Space::S))
            .child(thumbs::wave(samples::wave(), thumbs::sound_ink()));
        let me = cx.entity().downgrade();
        let import = with_icon(
            button("assets-import", "Import…", ButtonKind::Secondary, true),
            Icon::ToNewest,
            tk::ColorRole::Foreground,
        )
        .h(theme::px_size(tk::Size::ListRow))
        .on_click(move |_, window, cx| {
            me.update(cx, |_, cx| import::choose(window, cx)).ok();
        });
        let box_ = div()
            .w(width.min(theme::scaled(tk::assets::EMPTY)))
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .py(theme::px_space(above))
            .px(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::XLarge))
            .border_1()
            .border_dashed()
            .border_color(theme::color(tk::ColorRole::BorderActive))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::M))
                    .pt(theme::px_space(tk::Space::S))
                    .pb(theme::px_space(tk::Space::M))
                    .children(samples)
                    .child(sound),
            )
            .child(
                div()
                    .id("assets-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label("Keep what you use again and again")
                    .text_center()
                    .type_role(tk::TypeRole::PageTitle)
                    .child("Keep what you use again and again"),
            )
            .child(
                div()
                    .max_w(theme::scaled(tk::assets::EMPTY_TEXT))
                    .text_center()
                    .type_role(tk::TypeRole::Read)
                    .text_color(theme::color(tk::ColorRole::Foreground).opacity(tk::assets::TEXT_INK))
                    .child("A character with face, body and voice, a place, an object, a sound, a text. Give it a name and write @name in any prompt. Your files stay on this PC."),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::Gutter))
                    .pt(theme::px_space(tk::Space::S))
                    .child(Self::add_button("assets-first").on_click(cx.listener(
                        |this, _, window, cx| this.add_files(Vec::new(), false, window, cx),
                    )))
                    .child(import),
            )
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child("or drop files anywhere here. In Outputs, right-click a picture and choose Save as asset."),
            );
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::M))
            .children((alone && self.list.counts.deleted > 0).then(|| self.places_list(cx)))
            .child(box_)
    }

    pub(crate) fn go_to_first(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(id) = self.order.first() {
            self.grid.go(id.as_str().to_owned().into(), window, cx);
        }
    }

    #[cfg(test)]
    pub(crate) fn on_a_card(&mut self, window: &Window, cx: &mut App) -> bool {
        let at = self.grid.cursor().cloned();
        at.is_some_and(|id| self.grid.handle(&id, cx).is_focused(window))
    }

    #[cfg(test)]
    pub(crate) fn at(&self) -> Option<SharedString> {
        self.grid.cursor().cloned()
    }

    #[cfg(test)]
    pub(crate) fn names(&self) -> Vec<&str> {
        self.list.assets.iter().map(|a| a.name.as_str()).collect()
    }

    /// Goes to a place by its id, or does what its first word says (`find:<words>`, `asset:<name>[:<version>]`,
    /// `tick:<name>,…`, `add:<file>,…`, `edit:<name>`, `import:<file>`, `export:<name>,…`, `pick`): for pictures of the tab.
    #[cfg(feature = "dev")]
    pub(crate) fn preset(&mut self, what: &str, window: &mut Window, cx: &mut Context<Self>) {
        let (verb, rest) = what.split_once(':').unwrap_or((what, ""));
        let library = super::engine(cx);
        let named = |name: &str| Some(library.as_ref()?.asset_library().find(name)?.id);
        let rest = rest.to_owned();
        match verb {
            "find" => {
                self.query.clone_from(&rest);
                self.entered = true;
                self.search
                    .update(cx, |s, cx| s.set_value(rest, window, cx));
                self.read_list(cx);
            }
            "asset" => {
                let (name, version) = rest.split_once(':').unwrap_or((&rest, ""));
                if let Some(id) = named(name) {
                    self.go(Place::Asset(id, version.parse().ok()), window, cx);
                }
            }
            "tick" => {
                let ids: Vec<AssetId> = rest.split(',').filter_map(named).collect();
                // The list must be there, or they would be forgotten.
                cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(tk::timing::TYPED).await;
                    this.update(cx, |this, cx| {
                        ids.iter().for_each(|id| this.tick(id, false, cx))
                    })
                    .ok();
                })
                .detach();
            }
            "add" => {
                let files = rest.split(',').filter(|f| !f.is_empty());
                self.add_files(files.map(PathBuf::from).collect(), false, window, cx);
            }
            "edit" => {
                if let Some(id) = named(&rest) {
                    dialog::edit(id, window, cx, |_, _, _| {});
                }
            }
            "import" => import::open(rest.into(), window, cx),
            "export" => {
                let which = rest
                    .split(',')
                    .filter_map(|n| Some((named(n)?, n.to_owned())))
                    .collect();
                export::open(which, window, cx);
            }
            "pick" => {
                super::picker::choose("Choose an asset", None, window, cx, |id, window, cx| {
                    super::use_in_workflow(id, window, cx)
                })
            }
            _ => {
                if let Some(place) = Place::of(what) {
                    self.go(place, window, cx);
                }
            }
        }
    }
}

impl Focusable for AssetsView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for AssetsView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (bounds, me) = (self.bounds.clone(), cx.entity_id());
        let whole = || StyleRefinement::default().absolute().inset_0().size_full();
        div()
            .id("assets-tab")
            .role(Role::Main)
            .aria_label("Assets")
            .track_focus(&self.focus)
            .key_context("Assets")
            .size_full()
            .relative()
            .overflow_hidden()
            .occlude()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_key_down(cx.listener(Self::key))
            .on_action(
                cx.listener(|this, _: &crate::actions::Paste, window, cx| this.paste(window, cx)),
            )
            .on_action(cx.listener(|_, _: &crate::actions::Undo, _, cx| {
                if !super::after::undo_last(cx) {
                    cx.propagate();
                }
            }))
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
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                cx.stop_propagation();
                this.add_files(paths.paths().to_vec(), false, window, cx);
            }))
            // How wide it is is known after the layout: another width is drawn with the next frame.
            .on_prepaint(move |b, window, _| {
                if bounds.replace(b).size != b.size {
                    window.on_next_frame(move |_, cx| cx.notify(me));
                }
            })
            .child(crate::kept::kept(self.still.clone(), whole()))
            .child(self.stage.clone())
            .child(crate::kept::kept(self.over.clone(), whole()))
            // Where files that are dragged over the page would go.
            .child(
                div()
                    .id("assets-drop")
                    .absolute()
                    .inset_0()
                    .drag_over::<ExternalPaths>(|s, _, _, _| {
                        s.border_2()
                            .border_color(theme::color(tk::ColorRole::Accent))
                            .bg(theme::hsla(tk::selection_wash()))
                    }),
            )
    }
}
