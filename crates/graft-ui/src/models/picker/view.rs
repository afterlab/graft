//! The list a model input opens: what fits it here, the ones used last on top, then what can be downloaded for it with
//! the best one for this PC first. The keyboard stays in the search; the arrows move a ring over files and downloads.

use gpui_kit::component::VirtualListScrollHandle;
use gpui_kit::component::input::{
    Enter, Escape, Input, InputEvent, InputState, MoveDown, MoveEnd, MoveHome, MoveLeft,
    MovePageDown, MovePageUp, MoveRight, MoveUp,
};
use gpui_kit::component::{Sizable as _, v_virtual_list};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{DeclaredModelInfo, EngineEvent};
use graft_registry::{ModelEntry, ModelQuery, ModelRegistry, sidecar};
use graft_tokens as tk;
use graft_types::{ArchId, fs_util::size_label};
use std::{
    collections::HashMap,
    ops::Range,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use super::lora;
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::models::controls::{self, library_button, link, small};
use crate::models::library::{Place, catalog::Catalog, installed};
use crate::models::shelf::{self, Shelf};
use crate::models::view::Row;
use crate::models::{downloads, words};
use crate::popup;
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// Rows a page is.
const PAGE: isize = 8;
/// The ones used last have a heading of their own in a list longer than this, and so many stand under it.
const LONG: usize = 6;
const RECENT: usize = 3;
/// Downloads offered before "More in the Model library".
const OFFERS: usize = 4;

#[derive(Clone, Debug)]
pub enum PickerEvent {
    Picked(ModelEntry),
    /// "Model Info": the page of the file in the library.
    Info(PathBuf),
    Closed,
}

/// What the input takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Want {
    pub kind: String,
    /// Only files of these architectures (a FLUX CLIP-L slot lists `clip_l` files); empty: every file of the kind.
    pub archs: Vec<String>,
    /// The name that is set now.
    pub current: Option<String>,
    /// A `ModelDir<kind>`: model folders only.
    pub folder: bool,
}

impl Want {
    fn takes(&self, row: &Row) -> bool {
        let d = &row.entry.detected;
        let fits = |a: &String| row.entry.fits(&ArchId::new(a)) == Some(true);
        row.kind == self.kind
            && row.entry.is_folder() == self.folder
            && (self.archs.is_empty()
                || self.archs.iter().any(fits)
                // Most annotators are never parsed: one whose name and header say nothing is offered.
                || (self.kind == "annotator" && d.arch.is_none() && d.subtype.is_none()))
    }

    fn offers(&self, d: &DeclaredModelInfo) -> bool {
        let within = |m: &ArchId| self.archs.iter().any(|a| m.is_within(&ArchId::new(a)));
        d.installed.is_none()
            && d.model.kind.as_str() == self.kind
            && d.model.folder == self.folder
            && (self.archs.is_empty() || d.model.arch.as_ref().is_some_and(within))
    }

    /// "SDXL checkpoint", "text encoder".
    fn words(&self) -> String {
        let kind = crate::display::sentence(&self.kind);
        // A language model input takes many sizes: no list of them all.
        if self.archs.is_empty() || self.archs.len() > 3 {
            return kind;
        }
        let names = self.archs.iter().map(|a| crate::models::arch_label(a));
        format!("{} {kind}", names.collect::<Vec<_>>().join(" or "))
    }
}

/// One line of the list.
#[derive(Clone, Debug, PartialEq)]
enum Line {
    Heading(&'static str),
    /// Of `visible`: one file, or several beside each other.
    Files(Range<usize>),
    /// Of `offered`.
    Offer(usize),
    More(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Go {
    By(isize),
    First,
    Last,
}

impl Go {
    /// The place among `count` ones; from none the first step is onto the first.
    fn from(self, at: Option<usize>, count: usize) -> usize {
        let last = count.saturating_sub(1);
        match (self, at) {
            (Self::First, _) | (Self::By(_), None) => 0,
            (Self::Last, _) => last,
            (Self::By(by), Some(at)) => at.saturating_add_signed(by).min(last),
        }
    }
}

pub struct ModelPicker {
    focus: FocusHandle,
    shelf: Entity<Shelf>,
    registry: Option<Arc<ModelRegistry>>,
    engine: Option<Arc<graft_core::LocalEngine>>,
    pub(super) want: Want,
    pub(super) rows: Vec<Row>,
    declared: Vec<DeclaredModelInfo>,
    /// When a run used a file last.
    used: HashMap<PathBuf, u64>,
    /// The pictures beside the files.
    pub(super) pictures: HashMap<PathBuf, PathBuf>,
    /// What stands beside each LoRA listed, read off the window's thread; no line drawn asks the disk.
    pub(super) notes: HashMap<PathBuf, Arc<sidecar::ModelInfo>>,
    /// Their trigger words and base models, which the search finds them by.
    words: HashMap<PathBuf, String>,
    /// Bumped by every reading of the notes; an older one that ends later is dropped.
    notes_read: u64,
    /// Indices into `rows` that fit and match the search: the ones used last, then by name.
    pub(super) visible: Vec<usize>,
    recent: usize,
    /// Indices into `declared`, the best first, and how many more there are.
    offered: Vec<usize>,
    more: usize,
    lines: Vec<Line>,
    query: String,
    search: Option<Entity<InputState>>,
    scroll: VirtualListScrollHandle,
    /// Where the ring is: a visible file, then the offers.
    pub(super) cursor: Option<usize>,
    /// Files on one line (the grid of LoRAs has several).
    pub(super) columns: usize,
    /// Bumped by every reload; an older one that ends later is dropped.
    generation: u64,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PickerEvent> for ModelPicker {}

/// Every file as everything it is, and the models plugins declare.
type Snapshot = (Vec<Row>, Vec<DeclaredModelInfo>);

fn snapshot(models: &ModelRegistry, engine: Option<&graft_core::LocalEngine>) -> Snapshot {
    let entries = models.list(&ModelQuery::default());
    // A model folder no rule recognises, holding a file that one does, is that model: one row, not two.
    let known = |e: &ModelEntry| !e.is_folder() && e.detected.unsupported.is_none();
    let inside = |dir: &Path| entries.iter().any(|e| known(e) && e.path.starts_with(dir));
    let keep = entries
        .iter()
        .filter(|e| !(e.is_folder() && e.detected.unsupported.is_some() && inside(&e.path)));
    let mut rows: Vec<Row> = keep.flat_map(ModelEntry::roles).map(Row::new).collect();
    rows.sort_by(|a, b| a.entry.name.cmp(&b.entry.name));
    let declared = engine.map(|e| e.declared_models()).unwrap_or_default();
    (rows, declared)
}

/// The best for this PC first: of the first choices, then of any model, then the rest from small to large.
fn rank(d: &DeclaredModelInfo, catalog: &Catalog) -> (u8, u64) {
    let is = |m: &graft_core::CardModel| m.plugin == d.plugin && m.model == d.model.id;
    let best = catalog.cards.iter().filter(|e| {
        let v = e.best();
        v.models.iter().chain(&v.parts).any(is)
    });
    let place = best.map(|e| if e.info.pick { 0 } else { 1 }).min();
    (place.unwrap_or(2), d.plan.total_bytes)
}

impl ModelPicker {
    pub fn new(bridge: Entity<EngineBridge>, want: Want, cx: &mut Context<Self>) -> Self {
        downloads::attach(&bridge, cx);
        let shelf = shelf::of(&bridge, cx);
        let engine = bridge.read(cx).engine().cloned();
        let registry = engine.as_ref().map(|e| e.models());
        let subscriptions = vec![
            cx.subscribe(&bridge, |this, _, e: &BridgeEvent, cx| {
                if matches!(*e.0, EngineEvent::ModelsChanged) {
                    this.reload(cx);
                }
            }),
            // How far a download of the list is.
            cx.observe(&bridge, |this, _, cx| {
                if !this.offered.is_empty() {
                    cx.notify()
                }
            }),
            cx.observe(&shelf, |this, _, cx| {
                let ringed = this.ringed();
                this.learn(cx);
                this.refilter(cx);
                this.keep_ring(ringed);
                cx.notify();
            }),
        ];
        let mut picker = Self {
            focus: cx.focus_handle(),
            shelf: shelf.clone(),
            registry,
            engine,
            want,
            rows: Vec::new(),
            declared: Vec::new(),
            used: HashMap::new(),
            pictures: HashMap::new(),
            notes: HashMap::new(),
            words: HashMap::new(),
            notes_read: 0,
            visible: Vec::new(),
            recent: 0,
            offered: Vec::new(),
            more: 0,
            lines: Vec::new(),
            query: String::new(),
            search: None,
            scroll: VirtualListScrollHandle::new(),
            cursor: None,
            columns: 1,
            generation: 0,
            subscriptions,
        };
        shelf.update(cx, |s, cx| s.want(cx));
        picker.learn(cx);
        // The first read is synchronous, so the list opens filled.
        if let Some(models) = picker.registry.clone() {
            let snap = snapshot(&models, picker.engine.as_deref());
            picker.apply(snap, cx);
        }
        picker
    }

    fn learn(&mut self, cx: &App) {
        let all = &self.shelf.read(cx).all;
        let used = all.files.iter();
        let used = used.filter_map(|f| Some((f.path.clone(), f.last_used_ms?)));
        self.used = used.collect();
        let beside = all.files.iter();
        let beside = beside.filter_map(|f| Some((f.path.clone(), f.preview.clone()?)));
        self.pictures = beside.collect();
    }

    fn reload(&mut self, cx: &mut Context<Self>) {
        let Some(models) = self.registry.clone() else {
            return;
        };
        let engine = self.engine.clone();
        self.generation += 1;
        let generation = self.generation;
        cx.spawn(async move |this, cx| {
            let read = async move { snapshot(&models, engine.as_deref()) };
            let snap = cx.background_executor().spawn(read).await;
            this.update(cx, |this, cx| {
                if this.generation == generation {
                    this.apply(snap, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn apply(&mut self, (rows, declared): Snapshot, cx: &mut Context<Self>) {
        let ringed = self.ringed();
        (self.rows, self.declared) = (rows, declared);
        self.refilter(cx);
        self.keep_ring(ringed);
        self.read_notes(cx);
        cx.notify();
    }

    /// Reads the notes of the LoRAs listed, when the list opens and when the model folders changed. What was
    /// read before stays until then.
    fn read_notes(&mut self, cx: &mut Context<Self>) {
        if !self.is_lora() {
            return;
        }
        let rows = self.rows.iter().filter(|r| self.want.takes(r));
        let paths: Vec<PathBuf> = rows.map(|r| r.entry.path.clone()).collect();
        self.notes_read += 1;
        let reading = self.notes_read;
        cx.spawn(async move |this, cx| {
            let read = async move {
                let notes = sidecar::read_all(&paths);
                paths.into_iter().zip(notes).collect::<HashMap<_, _>>()
            };
            let notes = cx.background_executor().spawn(read).await;
            this.update(cx, |this, cx| {
                if this.notes_read == reading {
                    this.learn_notes(notes, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn learn_notes(
        &mut self,
        notes: HashMap<PathBuf, Arc<sidecar::ModelInfo>>,
        cx: &mut Context<Self>,
    ) {
        let words = |(path, info): (&PathBuf, &Arc<sidecar::ModelInfo>)| {
            (path.clone(), lora::search_words(info))
        };
        self.words = notes.iter().map(words).collect();
        self.notes = notes;
        // Only a search depends on them.
        if !self.query.trim().is_empty() {
            let ringed = self.ringed();
            self.refilter(cx);
            self.keep_ring(ringed);
        }
        cx.notify();
    }

    fn ringed(&self) -> Option<String> {
        let row = self.visible.get(self.cursor?)?;
        Some(self.rows[*row].entry.name.clone())
    }

    fn refilter(&mut self, cx: &App) {
        let query = self.query.trim().to_lowercase();
        let found = |text: &str| query.split_whitespace().all(|w| text.contains(w));
        let listed = |row: &Row| {
            let words = self.words.get(&row.entry.path);
            query
                .split_whitespace()
                .all(|w| row.search.contains(w) || words.is_some_and(|t| t.contains(w)))
        };
        let mut all: Vec<usize> = (0..self.rows.len())
            .filter(|i| self.want.takes(&self.rows[*i]) && listed(&self.rows[*i]))
            .collect();
        // What Graft cannot load is shown, last, with its reason.
        all.sort_by_key(|i| self.rows[*i].unsupported());
        let mut last: Vec<(u64, usize)> = all
            .iter()
            .filter_map(|i| Some((*self.used.get(&self.rows[*i].entry.path)?, *i)))
            .collect();
        last.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
        last.truncate(RECENT);
        if all.len() <= LONG || !query.is_empty() {
            last.clear();
        }
        let last: Vec<usize> = last.into_iter().map(|(_, i)| i).collect();
        self.recent = last.len();
        all.retain(|i| !last.contains(i));
        self.visible = [last, all].concat();

        let catalog = self.shelf.read(cx).catalog.clone();
        let named = |d: &DeclaredModelInfo| {
            let kind = crate::display::words(d.model.kind.as_str());
            found(&format!("{} {} {kind}", d.model.title, d.name).to_lowercase())
        };
        let mut offers: Vec<usize> = (0..self.declared.len())
            .filter(|i| self.want.offers(&self.declared[*i]) && named(&self.declared[*i]))
            .collect();
        offers.sort_by_cached_key(|i| rank(&self.declared[*i], &catalog));
        self.more = offers.len().saturating_sub(OFFERS);
        offers.truncate(OFFERS);
        self.offered = offers;
        self.lay();
    }

    /// The lines, as many files on one as there are columns.
    fn lay(&mut self) {
        let mut out = Vec::new();
        let (recent, count) = (self.recent, self.visible.len());
        let mut files = |title, range: Range<usize>| {
            if !range.is_empty() {
                out.push(Line::Heading(title));
                let end = range.end;
                let starts = range.step_by(self.columns.max(1));
                out.extend(starts.map(|s| Line::Files(s..(s + self.columns.max(1)).min(end))));
            }
        };
        files("Used last", 0..recent);
        files("Fits here", recent..count);
        if !self.offered.is_empty() {
            out.push(Line::Heading("To download"));
            out.extend((0..self.offered.len()).map(Line::Offer));
        }
        if self.more > 0 {
            out.push(Line::More(self.more));
        }
        self.lines = out;
    }

    /// The columns changed: the same files in other lines.
    pub(super) fn set_columns(&mut self, columns: usize) {
        if std::mem::replace(&mut self.columns, columns) != columns {
            self.lay();
            self.show_ring(ScrollStrategy::Center);
        }
    }

    /// The ring stays on `name`, else it is on the file that is set, else on the first.
    pub(super) fn keep_ring(&mut self, name: Option<String>) {
        let at = |name: &Option<String>| {
            let is = |ix: &usize| Some(&self.rows[*ix].entry.name) == name.as_ref();
            self.visible.iter().position(is)
        };
        let kept = at(&name);
        self.cursor = Some(kept.or_else(|| at(&self.want.current)).unwrap_or(0));
        // A list read again under the pointer stays where it was scrolled to.
        if kept.is_none() {
            self.show_ring(ScrollStrategy::Center);
        }
    }

    fn show_ring(&self, strategy: ScrollStrategy) {
        let at = self.cursor.unwrap_or(0);
        let offer = at.checked_sub(self.visible.len());
        let line = self.lines.iter().position(|l| match l {
            Line::Files(range) => range.contains(&at),
            Line::Offer(ix) => offer == Some(*ix),
            _ => false,
        });
        // The heading above the first one too.
        let line = line.map(|l| if l == 1 { 0 } else { l });
        self.scroll.scroll_to_item(line.unwrap_or(0), strategy);
    }

    /// The fill of the row the ring is on, as in every dropdown.
    pub(super) fn ring_fill(&self, ix: usize) -> Option<Hsla> {
        (self.cursor == Some(ix)).then(|| theme::hsla(tk::menu_highlight(false)))
    }

    pub(super) fn pick(&mut self, entry: &ModelEntry, cx: &mut Context<Self>) {
        cx.emit(PickerEvent::Picked(entry.clone()));
        cx.emit(PickerEvent::Closed);
    }

    pub(super) fn search_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search models"));
        state.update(cx, |s, cx| s.focus(window, cx));
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    let query = state.read(cx).value().to_string();
                    this.searched(query, cx);
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    fn searched(&mut self, query: String, cx: &mut Context<Self>) {
        self.query = query;
        self.refilter(cx);
        self.cursor = Some(0);
        self.scroll.scroll_to_item(0, ScrollStrategy::Top);
        cx.notify();
    }

    // ----- the keyboard -----

    /// The keys the search field would take for itself.
    fn with_keys(root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        fn go<A: Action>(
            root: Stateful<Div>,
            to: Go,
            cx: &mut Context<ModelPicker>,
        ) -> Stateful<Div> {
            root.capture_action(cx.listener(move |this, _: &A, window, cx| {
                if this.typing(window, cx) && this.go(to, cx) {
                    cx.stop_propagation();
                }
            }))
        }
        let root = go::<MoveUp>(root, Go::By(-1), cx);
        let root = go::<MoveDown>(root, Go::By(1), cx);
        let root = go::<MovePageUp>(root, Go::By(-PAGE), cx);
        let root = go::<MovePageDown>(root, Go::By(PAGE), cx);
        let root = go::<MoveHome>(root, Go::First, cx);
        let root = go::<MoveEnd>(root, Go::Last, cx);
        root.capture_action(cx.listener(|this, _: &MoveLeft, window, cx| {
            if this.typing(window, cx) && this.across(-1, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &MoveRight, window, cx| {
            if this.typing(window, cx) && this.across(1, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &Enter, window, cx| {
            if this.typing(window, cx) {
                this.take(window, cx);
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &Escape, window, cx| {
            this.escape(window, cx);
            cx.stop_propagation();
        }))
        .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
            if event.keystroke.key == "escape" {
                this.escape(window, cx);
                cx.stop_propagation();
            }
        }))
    }

    /// Escape clears a search first, then closes the list.
    fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.search.clone().filter(|_| !self.query.is_empty()) {
            Some(search) => {
                search.update(cx, |s, cx| s.set_value("", window, cx));
                self.searched(String::new(), cx);
            }
            None => cx.emit(PickerEvent::Closed),
        }
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        let search = self.search.as_ref();
        search.is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    fn stops(&self) -> usize {
        self.visible.len() + self.offered.len()
    }

    /// Moves the ring. `false`: the key is the search field's.
    fn go(&mut self, to: Go, cx: &mut Context<Self>) -> bool {
        // In a text Home and End are the text's.
        if !self.query.is_empty() && matches!(to, Go::First | Go::Last) || self.stops() == 0 {
            return false;
        }
        let files = self.visible.len();
        let to = match (to, self.cursor) {
            // Up and down in the grid stay in the column; under its last line are the downloads.
            (Go::By(by), Some(at)) if self.columns > 1 && at < files => {
                let next = at.saturating_add_signed(by * self.columns as isize);
                let last_line = (files - 1) / self.columns;
                match next < files {
                    true => next,
                    false if at / self.columns < last_line => files - 1,
                    false => files.min(self.stops() - 1),
                }
            }
            (to, at) => to.from(at, self.stops()),
        };
        self.ring(to, cx);
        true
    }

    /// Left and Right in the grid of LoRAs, while nothing is typed.
    fn across(&mut self, by: isize, cx: &mut Context<Self>) -> bool {
        if !self.query.is_empty() || self.stops() == 0 || self.columns < 2 {
            return false;
        }
        self.ring(Go::By(by).from(self.cursor, self.stops()), cx);
        true
    }

    fn ring(&mut self, at: usize, cx: &mut Context<Self>) {
        self.cursor = Some(at);
        self.show_ring(ScrollStrategy::Nearest);
        cx.notify();
    }

    /// Return: the file with the ring, or its download.
    fn take(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let at = self.cursor.unwrap_or(0);
        if let Some(row) = self.visible.get(at) {
            let entry = self.rows[*row].entry.clone();
            self.pick(&entry, cx);
        } else if let Some(d) = self.offered.get(at - self.visible.len()) {
            let d = &self.declared[*d];
            downloads::declared(&d.plugin.clone(), &d.model.id.clone(), window, cx);
        }
    }

    // ----- drawing -----

    fn height_of(&self, line: &Line) -> Pixels {
        match line {
            Line::Heading(_) | Line::More(_) => theme::scaled(tk::library::SIDE_ROW),
            Line::Files(_) if self.columns > 1 => lora::grid_height(),
            Line::Files(_) if self.is_lora() => theme::px_size(tk::Size::ImageThumbnail),
            Line::Files(_) | Line::Offer(_) => theme::px_size(tk::Size::ModelsRow),
        }
    }

    pub(super) fn is_lora(&self) -> bool {
        self.want.kind == "lora"
    }

    fn line(&self, ix: usize, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        match self.lines[ix].clone() {
            Line::Heading(title) => rows::heading(title).into_any_element(),
            Line::Files(range) if self.columns > 1 => {
                lora::grid_line(self, range, window, cx).into_any_element()
            }
            Line::Files(range) if self.is_lora() => {
                lora::list_row(self, range.start, window, cx).into_any_element()
            }
            Line::Files(range) => self.file_row(range.start, window, cx).into_any_element(),
            Line::Offer(at) => self.offer_row(at, cx).into_any_element(),
            Line::More(count) => {
                let place = self.place();
                div()
                    .h_full()
                    .flex()
                    .items_center()
                    .px(rows::inset())
                    .child(link(
                        "picker-more",
                        format!("{count} more in the Model library"),
                        move |window, cx| {
                            let place = place.clone();
                            let open = crate::actions::OpenModelLibrary { place };
                            window.dispatch_action(Box::new(open), cx)
                        },
                    ))
                    .into_any_element()
            }
        }
    }

    fn place(&self) -> Place {
        Place::Fitting {
            kind: self.want.kind.clone(),
            archs: self.want.archs.clone(),
        }
    }

    /// The frame of a row: its role, its ring and what a press does comes from the caller.
    pub(super) fn frame(&self, ix: usize, label: &str, current: bool) -> Stateful<Div> {
        rows::ringed(div().id(("pick", ix)), self.cursor == Some(ix))
            .role(Role::ListBoxOption)
            .aria_label(SharedString::from(label.to_owned()))
            .aria_selected(current)
            .debug_selector(move || format!("pick-file-{ix}"))
            .cursor_pointer()
            .type_role(tk::TypeRole::Ui)
            .when(current, |d| d.bg(theme::hsla(tk::selection_wash())))
            .when_some(self.ring_fill(ix), |d, fill| d.bg(fill))
            .when(!current, |d| {
                d.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            })
    }

    pub(super) fn is_current(&self, row: &Row) -> bool {
        self.want.current.as_deref() == Some(row.entry.name.as_str())
    }

    /// "FLUX.1 dev · fp8 · checkpoints", and when a run used it.
    pub(super) fn about(&self, row: &Row) -> String {
        let badges = row.badges.iter().map(|b| b.text.clone());
        let folder = Some(row.folder.clone()).filter(|f| !f.is_empty());
        let about: Vec<String> = badges.chain(folder).collect();
        about.join(" · ")
    }

    fn file_row(&self, ix: usize, window: &mut Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let row = &self.rows[self.visible[ix]];
        let current = self.is_current(row);
        let dim = row.unsupported();
        let ink = match dim {
            true => tk::ColorRole::Muted,
            false => tk::ColorRole::Foreground,
        };
        // Nearly every file is one: the others keep their ending.
        let name = row.leaf.strip_suffix(".safetensors").unwrap_or(&row.leaf);
        let why = match dim {
            true => row.why(),
            false => row.entry.name.clone(),
        };
        let used = self.used.get(&row.entry.path).map(|ms| {
            let zone = jiff::tz::TimeZone::system();
            installed::used(*ms, installed::now_ms(), &zone)
        });
        let entry = row.entry.clone();
        let why = SharedString::from(why);
        let picture = self.pictures.get(&row.entry.path).map(PathBuf::as_path);
        let side = tk::library::TILE_LIST;
        let tile = installed::picture_or_kind(picture, &row.kind, side, window, cx);
        self.frame(ix, &row.leaf, current)
            .size_full()
            .px(rows::inset())
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .tooltip(move |window, cx| popup::tooltip(why.clone(), window, cx))
            .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
            .child(tile)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .truncate()
                            .text_color(theme::color(ink))
                            .child(name.to_owned()),
                    )
                    .child(small(self.about(row), tk::ColorRole::Muted).truncate()),
            )
            .child(
                div()
                    .flex_none()
                    .flex()
                    .flex_col()
                    .items_end()
                    .child(
                        div()
                            .type_role(tk::TypeRole::Value)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(size_label(row.entry.size)),
                    )
                    .children(used.map(|u| small(u, tk::ColorRole::Muted))),
            )
            .when(current, |d| {
                d.child(icon(Icon::Check, tk::Size::Icon, tk::ColorRole::Accent))
            })
            .child(info_button(ix, &row.entry.path, cx))
    }

    /// A model to download, with its size and what the licence allows; how far it is while it comes.
    fn offer_row(&self, at: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let d = &self.declared[self.offered[at]];
        let ix = self.visible.len() + at;
        let live = downloads::live(&d.plugin, &d.model.id, cx);
        let best = at == 0 && rank(d, &self.shelf.read(cx).catalog).0 < 2;
        let licence = d.model.license.as_ref().map(words::licence_short);
        let gated = d.model.gated.then_some("needs your access");
        let about = [best.then_some("Best for this PC"), licence, gated];
        let about: Vec<&str> = about.into_iter().flatten().collect();
        let (about, ink) = match &live {
            Some(live) => {
                let now = words::standing(&live.download);
                let sizes = words::sizes(&live.download);
                (format!("{} · {sizes}", now.line), now.ink)
            }
            None => (about.join(" · "), tk::ColorRole::Muted),
        };
        let title = d.model.title.clone();
        let label = format!("Download {title}, {}", size_label(d.plan.download_bytes));
        let (plugin, model) = (d.plugin.clone(), d.model.id.clone());
        let idle = live.is_none();
        self.frame(ix, &label, false)
            .size_full()
            .px(rows::inset())
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .when(idle, |r| {
                r.on_click(move |_, window, cx| downloads::declared(&plugin, &model, window, cx))
            })
            .child(
                // As wide as the pictures of the files above.
                div()
                    .flex_none()
                    .w(theme::scaled(tk::library::TILE_LIST))
                    .flex()
                    .justify_center()
                    .child(icon(Icon::Download, tk::Size::Icon, tk::ColorRole::Muted)),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(div().truncate().child(title))
                    .child(small(about, ink).truncate()),
            )
            .child(controls::size_line(
                d.plan.download_bytes,
                d.plan.total_bytes,
                false,
            ))
    }

    /// Nothing that fits is here: where such a file goes.
    fn nothing(&self) -> Div {
        let what = self.want.words();
        let searching = !self.query.trim().is_empty();
        if searching && self.offered.is_empty() {
            let said = format!("No {what} for “{}”", self.query.trim());
            return div()
                .p(theme::px_space(tk::Space::L))
                .text_center()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(said);
        }
        let dir = self.engine.as_ref().map(|e| e.download_folder());
        let dir = dir.map(|d| d.join(subfolder(&self.want.kind)));
        let text = match self.offered.is_empty() {
            true => "Add a folder you have, or put a file here:",
            false => "Download one below, add a folder you have, or put a file here:",
        };
        let folder = dir.map(|dir| {
            let short = installed::short_folder(&dir);
            link("picker-folder", short, move |_, cx| {
                // Graft's own folder is writable: it is made so that there is something to open.
                match std::fs::create_dir_all(&dir) {
                    Ok(()) => cx.open_with_system(&dir),
                    Err(e) => tracing::warn!("cannot create {}: {e}", dir.display()),
                }
            })
        });
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::L))
            .child(
                div()
                    .type_role(tk::TypeRole::Title)
                    .child(format!("No {what} here yet")),
            )
            .child(small(text, tk::ColorRole::Muted).text_center())
            .children(folder)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        button(
                            "picker-add-folder",
                            "Add model folder…",
                            ButtonKind::Secondary,
                            true,
                        )
                        .on_click(|_, window, cx| {
                            window.dispatch_action(Box::new(folders_page()), cx)
                        }),
                    ),
            )
    }
}

/// Preferences, where the model folders are listed.
pub(crate) fn folders_page() -> crate::actions::ShowPreferences {
    crate::actions::ShowPreferences {
        page: crate::prefs::Page::Models,
    }
}

/// The folder of Graft's own model folder (ComfyUI layout) that a kind of model goes in.
fn subfolder(kind: &str) -> &str {
    match kind {
        "checkpoint" => "checkpoints",
        "diffusion_model" => "diffusion_models",
        "lora" => "loras",
        "text_encoder" => "text_encoders",
        "upscale" => "upscale_models",
        "sam" => "sams",
        "lut" => "luts",
        "annotator" => "annotators",
        "detector" => "ultralytics/bbox",
        other => other,
    }
}

/// "Model Info" on a row: the page of that file.
pub(super) fn info_button(ix: usize, path: &Path, cx: &mut Context<ModelPicker>) -> Stateful<Div> {
    let path = path.to_path_buf();
    controls::tab_stop(icon_button(("model-info", ix), Icon::Info, false, true))
        .aria_label("Model Info")
        .tooltip(|window, cx| popup::tooltip("Model Info", window, cx))
        .on_click(cx.listener(move |_, _, _, cx| {
            // Not a pick of the row under the button.
            cx.stop_propagation();
            cx.emit(PickerEvent::Info(path.clone()));
        }))
}

impl Focusable for ModelPicker {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for ModelPicker {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let search = self.search_state(window, cx);
        let columns = if lora::in_grid(self, cx) {
            lora::GRID_COLUMNS
        } else {
            1
        };
        self.set_columns(columns);
        let sizes: Vec<Size<Pixels>> = (self.lines.iter())
            .map(|l| size(px(1.0), self.height_of(l)))
            .collect();
        // As high as what is in it; the frame says how high it is at most.
        let whole = sizes.iter().fold(Pixels::ZERO, |all, s| all + s.height);
        let nothing = self.visible.is_empty().then(|| self.nothing());
        let list = v_virtual_list(
            cx.entity(),
            "picker-list",
            Rc::new(sizes),
            |this, range, window, cx| {
                range
                    .map(|ix| this.line(ix, window, cx))
                    .collect::<Vec<_>>()
            },
        )
        .track_scroll(&self.scroll)
        .size_full();
        let label = format!("Models for this input: {}", self.want.words());
        div()
            .id("model-picker-list")
            .track_focus(&self.focus)
            .key_context(crate::actions::ctx::MODELS)
            .map(|root| Self::with_keys(root, cx))
            .w_full()
            .max_h_full()
            // The list gives way, not the button under it.
            .min_h_0()
            .flex()
            .flex_col()
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(
                div()
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .p(theme::px_space(tk::Space::S))
                    .child(
                        div().flex_1().min_w_0().child(
                            Input::new(&search)
                                .small()
                                .aria_label("Search models")
                                .prefix(icon(
                                    Icon::Search,
                                    tk::Size::IconSmall,
                                    tk::ColorRole::Muted,
                                )),
                        ),
                    )
                    .children(self.is_lora().then(|| lora::switch(cx))),
            )
            .children(nothing)
            .when(!self.lines.is_empty(), |d| {
                d.child(
                    div()
                        .id("picker-files")
                        .role(Role::ListBox)
                        .aria_label(SharedString::from(label))
                        .relative()
                        .h(whole)
                        .min_h_0()
                        .mb(theme::px_space(tk::Space::Xs))
                        .child(list)
                        .child(crate::pick_list::scrollbar(&self.scroll)),
                )
            })
            // Under every list, whatever is in it.
            .child(
                div()
                    .flex_none()
                    .flex()
                    .p(theme::px_space(tk::Space::S))
                    .border_t_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .child(library_button("picker-library", Some(self.place())).flex_1()),
            )
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
