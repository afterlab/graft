//! Choosing an asset somewhere else than in the tab: [`choose`] opens the same grid in a dialog with a search, [`items`]
//! gives the assets as rows of the shared list ([`crate::pick_list`]), for the "@" list and small menus.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{AssetsExt as _, LocalEngine};
use graft_tokens as tk;
use graft_types::{AssetId, AssetList, AssetQuery, AssetSummary, FileKind};
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use super::card::{about, frame, inner_line, picture, picture_high, shown};
use super::thumbs::{self, Small};
use super::{after, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::gallery::grid::{Grid, Row, columns, rows};
use crate::icons::{Icon, icon};
use crate::pick_list;
use crate::theme;

/// The assets as rows of a list, in their order: the picture, the name, what it is. What is typed is looked for in the
/// type and the tags too.
pub fn items<'a>(all: impl IntoIterator<Item = &'a AssetSummary>) -> Vec<pick_list::Item> {
    all.into_iter().map(item).collect()
}

/// One asset as such a row.
pub fn item(a: &AssetSummary) -> pick_list::Item {
    pick_list::Item::new(format!("@{}", a.name))
        .sub(format!(
            "{} · {}",
            words::kind(a.kind),
            words::holds(&a.files)
        ))
        .words(format!("{} {}", words::kinds(a.kind), a.tags.join(" ")))
        .lead(lead(a, shown(a).cloned(), words::icon(a.kind)))
}

/// One file of an asset as such a row: "@mira.face".
pub fn file_item(a: &AssetSummary, file: usize) -> pick_list::Item {
    let f = &a.files[file];
    pick_list::Item::new(format!("@{}.{}", a.name, f.label))
        .sub(match words::measure(f) {
            Some(size) => format!("{} · {size}", words::file_kind(f.kind)),
            None => words::file_kind(f.kind).to_owned(),
        })
        .lead(lead(a, Some(f.clone()), words::file_icon(f.kind)))
}

/// The small picture of a file, or a sign for what has none.
fn lead(
    a: &AssetSummary,
    file: Option<graft_types::AssetFile>,
    sign: Icon,
) -> impl Fn(&mut Window, &mut App) -> AnyElement + 'static {
    let id = a.id.clone();
    move |window, cx| {
        let seen = file.as_ref().and_then(|f| thumbs::seen(&id, f, window, cx));
        match seen.as_ref().map(|s| &s.small) {
            Some(small @ (Small::Picture(_) | Small::Wave(_))) => {
                let side = theme::px_size(tk::Size::PickListPictureRow)
                    - theme::px_space(tk::Space::Xs) * 2.0;
                let corners = Corners::all(theme::px_radius(tk::Radius::Small));
                let kind = file.as_ref().map_or(FileKind::Other, |f| f.kind);
                thumbs::face(
                    Some(small),
                    kind,
                    size(side, side),
                    corners,
                    false,
                    window,
                    cx,
                )
                .into_any_element()
            }
            _ => icon(sign, tk::Size::Icon, tk::ColorRole::Muted).into_any_element(),
        }
    }
}

type Then = Rc<dyn Fn(AssetId, &mut Window, &mut App)>;

/// Opens the dialog, with `holds` only for assets with such a file; `then` gets the chosen asset after it is closed.
pub fn choose(
    title: impl Into<SharedString>,
    holds: Option<FileKind>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(AssetId, &mut Window, &mut App) + 'static,
) {
    open(title.into(), None, holds, window, cx, Rc::new(then));
}

/// The same with a line under the title that says what choosing does.
pub fn choose_noted(
    title: impl Into<SharedString>,
    note: impl Into<SharedString>,
    holds: Option<FileKind>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(AssetId, &mut Window, &mut App) + 'static,
) {
    open(
        title.into(),
        Some(note.into()),
        holds,
        window,
        cx,
        Rc::new(then),
    );
}

fn open(
    title: SharedString,
    note: Option<SharedString>,
    holds: Option<FileKind>,
    window: &mut Window,
    cx: &mut App,
    then: Then,
) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let view = dialog::open(window, cx, |held, window, cx| {
        Picker::new(engine, title, holds, held, then, window, cx)
    });
    view.update(cx, |this, _| this.note = note);
}

pub struct Picker {
    engine: Arc<LocalEngine>,
    title: SharedString,
    note: Option<SharedString>,
    holds: Option<FileKind>,
    held: Held,
    then: Then,
    search: Entity<InputState>,
    cards: HashMap<SharedString, Arc<AssetSummary>>,
    order: Vec<SharedString>,
    grid: Grid<()>,
    laid: usize,
    fresh: bool,
    read: bool,
    reading: u64,
    width: Rc<Cell<Pixels>>,
    _follow: Subscription,
}

/// The picker that is open.
#[cfg(test)]
pub(crate) fn top(window: &Window, cx: &App) -> Option<Entity<Picker>> {
    dialog::top_view(window, cx)
}

impl Picker {
    fn new(
        engine: Arc<LocalEngine>,
        title: SharedString,
        holds: Option<FileKind>,
        held: Held,
        then: Then,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let search = cx
            .new(|cx| InputState::new(window, cx).placeholder("Search names, tags, descriptions"));
        let follow = cx.subscribe_in(&search, window, |this, _, e: &InputEvent, window, cx| {
            match e {
                InputEvent::Change => this.read(cx),
                // Enter takes the first that was found.
                InputEvent::PressEnter { .. } => {
                    if let Some(first) = this.order.first().cloned() {
                        this.take(&first, window, cx)
                    }
                }
                _ => {}
            }
        });
        let mut this = Self {
            engine,
            title,
            note: None,
            holds,
            held,
            then,
            search,
            cards: HashMap::new(),
            order: Vec::new(),
            grid: Grid::default(),
            laid: 0,
            fresh: true,
            read: false,
            reading: 0,
            width: Rc::default(),
            _follow: follow,
        };
        this.read(cx);
        this
    }

    fn read(&mut self, cx: &mut Context<Self>) {
        let query = AssetQuery {
            text: self.search.read(cx).value().trim().to_owned(),
            holds: self.holds,
            ..Default::default()
        };
        let engine = self.engine.clone();
        self.reading += 1;
        let reading = self.reading;
        let read = async move { engine.assets().list(query).await };
        crate::rt::call(cx, read, move |this, list, cx| {
            if this.reading != reading {
                return;
            }
            match list {
                Ok(list) => this.set(list, cx),
                Err(e) => after::failed(words::failure(&e), cx),
            }
        });
    }

    fn set(&mut self, list: AssetList, cx: &mut Context<Self>) {
        let fit: Vec<_> = (list.assets.into_iter())
            .map(|a| (SharedString::from(a.id.as_str().to_owned()), Arc::new(a)))
            .collect();
        self.order = fit.iter().map(|(id, _)| id.clone()).collect();
        self.cards = fit.into_iter().collect();
        (self.fresh, self.read) = (true, true);
        cx.notify();
    }

    #[cfg(test)]
    pub(crate) fn order(&self) -> &[SharedString] {
        &self.order
    }

    fn take(&mut self, id: &SharedString, window: &mut Window, cx: &mut Context<Self>) {
        let Some(a) = self.cards.get(id) else { return };
        let (id, then) = (a.id.clone(), self.then.clone());
        dialog::close(window, cx);
        window.defer(cx, move |window, cx| then(id, window, cx));
    }

    fn row(
        &mut self,
        ix: usize,
        card: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(Row::Cards(ids)) = self.grid.row(ix).cloned() else {
            return Empty.into_any_element();
        };
        let ids: Vec<SharedString> = ids.to_vec();
        let cards: Vec<_> = ids
            .iter()
            .filter_map(|id| {
                let a = self.cards.get(id)?.clone();
                Some(self.card(id, &a, card, window, cx))
            })
            .collect();
        let ring = theme::scaled(tk::assets::RING);
        div()
            .id(("picker-row", ix))
            .role(Role::Row)
            .flex()
            .gap(theme::px_space(tk::Space::M))
            .p(ring)
            .pb(theme::px_space(tk::Space::M))
            .children(cards)
            .into_any_element()
    }

    fn card(
        &mut self,
        id: &SharedString,
        a: &AssetSummary,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let handle = self.grid.handle(id, cx);
        let ringed = window.last_input_was_keyboard() && handle.is_focused(window);
        let seen = shown(a).and_then(|f| thumbs::seen(&a.id, f, window, cx));
        let inner = width - theme::px_size(tk::Size::Hairline) * 2.0;
        let count = seen.as_ref().and_then(|s| match &s.small {
            Small::Text(_, n) => Some(*n),
            _ => None,
        });
        let (press, selector) = (id.clone(), id.clone());
        frame(width, ringed, false)
            .id(SharedString::from(format!("pick-{id}")))
            .debug_selector(move || format!("pick-{selector}"))
            .role(Role::Cell)
            .aria_label(words::spoken(a, None, false))
            .track_focus(&handle)
            .cursor_pointer()
            .when(!ringed, |d| {
                d.hover(|s| s.border_color(theme::color(tk::ColorRole::BorderHover)))
            })
            .on_click(cx.listener(move |this, _, window, cx| this.take(&press, window, cx)))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.modifiers.modified() {
                    return;
                }
                if let Some(to) = this.grid.step(&e.keystroke.key) {
                    this.grid.go(to, window, cx);
                    cx.notify();
                    cx.stop_propagation();
                }
            }))
            .child(
                picture(a, seen.as_ref(), inner, None, window, cx)
                    .when(ringed, |d| d.child(inner_line())),
            )
            .child(about(a, words::amount(a, count)))
    }

    fn nothing(&self, cx: &App) -> Div {
        let typed = self.search.read(cx).value().trim().to_owned();
        let text = match (typed.is_empty(), self.holds) {
            (false, _) => format!("No asset for “{typed}”."),
            (true, None) => {
                "There is no asset yet. Add one in the Assets tab, or right-click a result and choose Save as asset.".into()
            }
            (true, Some(kind)) => format!(
                "No asset has {} yet.",
                match kind {
                    FileKind::Picture => "a picture",
                    FileKind::Video => "a video",
                    FileKind::Sound => "a sound",
                    FileKind::Text => "a text",
                    FileKind::Other => "such a file",
                }
            ),
        };
        div()
            .h(theme::scaled(tk::assets::CHOOSE_HIGH))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .child(icon(
                Icon::Bookmark,
                tk::Size::IconLarge,
                tk::ColorRole::Muted,
            ))
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(text),
            )
    }
}

impl Render for Picker {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let me = cx.entity_id();
        let (seen, gap) = (self.width.clone(), theme::px_space(tk::Space::M));
        let ring = theme::scaled(tk::assets::RING);
        let width = (self.width.get() - ring * 2.0 - theme::px_size(tk::Size::ScrollBarTrack))
            .max(theme::scaled(tk::assets::CHOOSE_MIN));
        let (count, card) = columns(width, theme::scaled(tk::assets::CHOOSE_MIN), gap);
        if self.fresh || self.laid != count {
            let high = picture_high(card) + theme::scaled(tk::assets::CARD_WORDS);
            let all = rows(self.order.iter().cloned(), count);
            self.grid.set(all, self.fresh, high + gap);
            (self.fresh, self.laid) = (false, count);
        }
        self.grid.even(width, window, cx);
        let draw = cx.processor(move |this: &mut Self, ix: usize, window, cx| {
            this.row(ix, card, window, cx)
        });
        let field = Input::new(&self.search)
            .large()
            .rounded(theme::px_radius(tk::Radius::Medium))
            .aria_label("Search your assets by name, tag or description")
            .cleanable(true)
            .prefix(icon(
                Icon::Search,
                tk::Size::IconSmall,
                tk::ColorRole::Faint,
            ));
        let body = match self.order.is_empty() {
            true if self.read => self.nothing(cx).into_any_element(),
            true => div()
                .h(theme::scaled(tk::assets::CHOOSE_HIGH))
                .into_any_element(),
            false => {
                use gpui_kit::base::ElementExt as _;
                // Not higher than the window leaves room for beside the field and the buttons.
                let most = window.viewport_size().height * tk::assets::CHOOSE_PART;
                pick_list::scrolling(
                    div()
                        .id("picker-grid")
                        .debug_selector(|| "picker-grid".into())
                        .role(Role::Grid)
                        .aria_label(self.title.clone())
                        .w_full()
                        .h(theme::scaled(tk::assets::CHOOSE_HIGH).min(most))
                        .on_prepaint(move |b, window, _| {
                            if seen.replace(b.size.width) != b.size.width {
                                window.on_next_frame(move |_, cx| cx.notify(me));
                            }
                        })
                        .child(list(self.grid.list.clone(), draw).size_full()),
                    &self.grid.list,
                )
                .into_any_element()
            }
        };
        Dialog::new("pick-asset", self.title.clone(), &self.held)
            .width(Width::Large)
            .first(self.search.focus_handle(cx))
            .children(self.note.clone().map(|n| super::explains("picker-note", n)))
            .child(field)
            .child(body)
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx))
            .other("open", "Open Assets", |_, window, cx| {
                dialog::close(window, cx);
                window.dispatch_action(Box::new(crate::actions::ShowAssets), cx);
            })
    }
}
