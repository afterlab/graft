//! Installed: the models on this PC as a list to manage. A line for each model of the library with its parts folded in,
//! then the files that are the person's own. Filters, the copies, what was not used for long, the trash, and several at
//! once.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{InstalledFile, InstalledModels, ModelUse};
use graft_engine::ResidentModel;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use super::card::tile;
use super::catalog::{Catalog, Entry, Line, SECTIONS, section};
use super::{LibraryView, Place, try_it};
use crate::actions;
use crate::bridge::EngineBridge;
use crate::canvas::labels::plural;
use crate::chrome::icon_button;
use crate::gallery::grid::Row;
use crate::icons::{Icon, icon};
use crate::models::controls::{self, link, small};
use crate::models::shelf::{self, Shelf};
use crate::pick_list;
use crate::popup;
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};
use crate::workflows::Folds;

/// "Not used for 30 days".
const LONG_AGO_DAYS: u64 = 30;
const DAY_MS: u64 = 86_400_000;

/// Which lines there are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Only {
    #[default]
    All,
    /// Files with the same content.
    Copies,
    /// What no run used for a month.
    Unused,
    /// What Graft moved to the trash.
    Trash,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sort {
    #[default]
    LastUsed,
    Name,
    Size,
}

const SORTS: [(Sort, &str); 3] = [
    (Sort::LastUsed, "Last used"),
    (Sort::Name, "Name"),
    (Sort::Size, "Size"),
];

/// A type to look at: a section of the library, or a kind of file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    Section(&'static str),
    Kind(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    pub only: Only,
    pub of: Option<Type>,
    pub sort: Sort,
    pub query: String,
}

/// What stands between the lines of models.
#[derive(Clone, Debug, PartialEq)]
pub enum Between {
    /// The names of the columns.
    Columns,
    /// A heading and what it means.
    Heading(&'static str, &'static str),
    /// Over the files of one content: how many, the size of one, and the first of them, which names the group.
    Same(usize, u64, SharedString),
    Nothing(String),
    /// Room for the bar over the end of the list.
    End,
}

impl Between {
    /// The id of a heading that folds.
    pub fn fold(&self) -> Option<SharedString> {
        match self {
            Between::Heading(title, _) => Some(format!("library:{title}").into()),
            Between::Same(_, _, first) => Some(format!("same:{first}").into()),
            _ => None,
        }
    }
}

/// The lines without those inside a closed heading.
fn unfolded(rows: Vec<Row<Line>>, open: impl Fn(&SharedString) -> bool) -> Vec<Row<Line>> {
    let mut shown = true;
    let keep = |row: &Row<Line>| match row {
        Row::Other(Line::Shelf(what)) => {
            shown = what.fold().is_none_or(|id| open(&id));
            true
        }
        Row::Other(_) => true,
        Row::Cards(_) => shown,
    };
    rows.into_iter().filter(keep).collect()
}

/// What a line is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Model(usize),
    File(usize),
    Trashed(usize),
}

/// The id of a line; it stays that of the same model when the list is read again.
pub fn id_of(all: &InstalledModels, item: Item) -> SharedString {
    match item {
        Item::Model(at) => format!("model:{}", all.models[at].card).into(),
        Item::File(at) => format!("file:{}", all.files[at].path.display()).into(),
        Item::Trashed(at) => format!("trash:{}", all.trash[at].id).into(),
    }
}

pub fn item_of(all: &InstalledModels, id: &str) -> Option<Item> {
    let (kind, name) = id.split_once(':')?;
    match kind {
        "model" => (all.models.iter().position(|m| m.card == name)).map(Item::Model),
        "file" => {
            let path = Path::new(name);
            (all.files.iter().position(|f| f.path == path)).map(Item::File)
        }
        _ => (all.trash.iter().position(|t| t.id == name)).map(Item::Trashed),
    }
}

/// "LoRA for SDXL", "Text encoder".
pub(crate) fn kind_line(f: &InstalledFile) -> String {
    let kind = crate::display::words(&f.kind);
    match &f.arch {
        Some(arch) => format!("{kind} for {}", crate::models::arch_label(arch)),
        None => kind,
    }
}

/// Where a file lies, in the words of the table: "Graft models", else the model folder and what is under it.
pub(crate) fn folder_label(all: &InstalledModels, f: &InstalledFile) -> String {
    if f.folder == all.downloads {
        return "Graft models".to_owned();
    }
    // "models" says nothing, the app it belongs to does ("ComfyUI").
    let name = f.folder.file_name().unwrap_or(f.folder.as_os_str());
    let app = f.folder.parent().and_then(Path::file_name);
    let root = app.filter(|_| name == "models").unwrap_or(name);
    let inside = f.path.parent().and_then(|p| p.strip_prefix(&f.folder).ok());
    let label = Path::new(root).join(inside.unwrap_or(Path::new("")));
    let label = label.display().to_string();
    label.trim_end_matches(std::path::MAIN_SEPARATOR).to_owned()
}

/// The folder of a file as short as it can be told: from the home folder on, its middle left out.
pub(crate) fn short_folder(path: &Path) -> String {
    let home = directories::UserDirs::new().map(|u| u.home_dir().to_path_buf());
    let inside = home.and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf));
    let (lead, rest) = match &inside {
        Some(rest) => ("~", rest.as_path()),
        None => ("", path),
    };
    let parts: Vec<String> = (rest.components())
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let slash = std::path::MAIN_SEPARATOR;
    match &parts[..] {
        [] => lead.to_owned(),
        [.., last] if parts.len() > 2 => match lead {
            "~" => format!("~{slash}…{slash}{last}"),
            _ => format!("…{slash}{last}"),
        },
        _ if lead.is_empty() => path.display().to_string(),
        parts => format!("~{slash}{}", parts.join(&slash.to_string())),
    }
}

/// "Today", "3 days ago", "14 Oct 2026".
pub(crate) fn used(ms: u64, now_ms: u64, zone: &jiff::tz::TimeZone) -> String {
    let day = crate::queue::day(ms / 1000, now_ms / 1000, zone);
    if day == "Today" || day == "Yesterday" {
        return day;
    }
    let days = now_ms.saturating_sub(ms).div_ceil(DAY_MS);
    if days < LONG_AGO_DAYS {
        return format!("{days} days ago");
    }
    date(ms, zone).unwrap_or(day)
}

pub(crate) fn date(ms: u64, zone: &jiff::tz::TimeZone) -> Option<String> {
    let at = jiff::Timestamp::from_millisecond(ms as i64).ok()?;
    let day = at.to_zoned_datetime(zone.clone());
    Some(day.strftime("%-d %b %Y").to_string())
}

pub(crate) fn now_ms() -> u64 {
    jiff::Timestamp::now().as_millisecond().max(0) as u64
}

fn matches(query: &str, words: &[&str]) -> bool {
    let words: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
    (query.to_lowercase().split_whitespace()).all(|q| words.iter().any(|w| w.contains(q)))
}

/// The files of a model with it.
fn files_of(all: &InstalledModels, at: usize) -> Vec<usize> {
    all.models[at].files().collect()
}

/// The models of the library that no run used for a month, and the person's own files.
fn unused(all: &InstalledModels, now: u64) -> (Vec<usize>, Vec<usize>) {
    let before = now.saturating_sub(LONG_AGO_DAYS * DAY_MS);
    let models = (0..all.models.len()).filter(|m| all.unused_since(&all.models[*m].own, before));
    let files = all.loose().into_iter();
    let files = files.filter(|f| all.unused_since(&[*f], before));
    (models.collect(), files.collect())
}

/// The lines of the page.
pub fn lines(
    all: &InstalledModels,
    catalog: &Catalog,
    choice: &Choice,
    now: u64,
) -> Vec<Row<Line>> {
    let card = |item| Row::Cards(vec![id_of(all, item)]);
    let between = |b| Row::Other(Line::Shelf(b));
    let file_fits = |at: &usize| {
        let f = &all.files[*at];
        let kind = match &choice.of {
            None => true,
            Some(Type::Kind(kind)) => f.kind == *kind,
            Some(Type::Section(_)) => false,
        };
        let said = [&*f.title, &*f.name, &*kind_line(f)].map(str::to_owned);
        kind && matches(&choice.query, &said.each_ref().map(String::as_str))
    };
    let model_fits = |at: &usize| {
        let m = &all.models[*at];
        let name = section(&m.section).name;
        let of = match &choice.of {
            None => true,
            Some(Type::Section(id)) => section(&m.section).id == *id,
            Some(Type::Kind(_)) => false,
        };
        let files = m.files().map(|f| all.files[f].name.as_str());
        let mut words = vec![m.title.as_str(), &m.maker, name];
        words.extend(m.versions.iter().map(String::as_str));
        words.extend(files);
        of && matches(&choice.query, &words)
    };
    let mut out = Vec::new();
    if choice.only == Only::Trash {
        let found = |at: &usize| matches(&choice.query, &[&all.trash[*at].title]);
        out.extend(
            (0..all.trash.len())
                .filter(found)
                .map(|t| card(Item::Trashed(t))),
        );
        if out.is_empty() {
            out.push(between(Between::Nothing(
                "Nothing of Graft's is in the trash".into(),
            )));
        }
        return out;
    }
    if choice.only == Only::Copies {
        for same in &all.same {
            if !same.files.iter().any(|f| file_fits(f)) {
                continue;
            }
            let first = id_of(all, Item::File(same.files[0]));
            out.push(between(Between::Same(same.files.len(), same.bytes, first)));
            out.extend(same.files.iter().map(|f| card(Item::File(*f))));
        }
        if out.is_empty() {
            out.push(between(Between::Nothing("No file is here twice".into())));
        }
        out.push(between(Between::End));
        return out;
    }
    let (mut models, mut files) = match choice.only {
        Only::Unused => unused(all, now),
        _ => ((0..all.models.len()).collect(), all.loose()),
    };
    // A kind of file is looked for among the parts of the models too.
    if matches!(choice.of, Some(Type::Kind(_))) && choice.only == Only::All {
        files = (0..all.files.len()).collect();
    }
    models.retain(model_fits);
    files.retain(file_fits);
    let latest = |at: Option<u64>| std::cmp::Reverse(at.unwrap_or(0));
    let title = |s: &str| s.to_lowercase();
    match choice.sort {
        Sort::Name => {
            models.sort_by_key(|m| title(&all.models[*m].title));
            files.sort_by_key(|f| title(&all.files[*f].title));
        }
        Sort::Size => {
            models.sort_by_key(|m| std::cmp::Reverse(all.size(all.models[*m].files())));
            files.sort_by_key(|f| std::cmp::Reverse(all.files[*f].bytes));
        }
        Sort::LastUsed => {
            let of = |m: &usize| all.last_used(&all.models[*m].own);
            models.sort_by_key(|m| (latest(of(m)), title(&all.models[*m].title)));
            files.sort_by_key(|f| {
                let f = &all.files[*f];
                (latest(f.last_used_ms), title(&f.title))
            });
        }
    }
    if models.is_empty() && files.is_empty() {
        let said = match (choice.only, choice.query.is_empty()) {
            (_, false) => format!("No installed model for “{}”", choice.query),
            (Only::Unused, _) => "No model was unused for 30 days".to_owned(),
            _ => "No installed model of this type".to_owned(),
        };
        return vec![between(Between::Nothing(said))];
    }
    out.push(between(Between::Columns));
    out.extend(models.iter().map(|m| card(Item::Model(*m))));
    // Files a pack declares that no installed model of the library needs are no files of the person's own.
    let declared = |f: &usize| {
        let known = all.files[*f].declared.as_ref();
        known.is_some_and(|(plugin, model)| {
            let mut all = catalog.models.iter();
            all.any(|d| d.plugin == *plugin && d.model.id == *model)
        })
    };
    let (parts, own): (Vec<usize>, Vec<usize>) = files.into_iter().partition(declared);
    let whole = matches!(choice.of, Some(Type::Kind(_)));
    let own_heading = Between::Heading(
        "Files of your own",
        "Added from your folders, not from Discover",
    );
    let parts_heading = match whole {
        true => Between::Heading("Files of models", "Parts of the models of the library"),
        false => Between::Heading(
            "Single parts",
            "No installed model of the library needs them",
        ),
    };
    for (heading, files) in [(own_heading, own), (parts_heading, parts)] {
        if !files.is_empty() {
            out.push(between(heading));
            out.extend(files.into_iter().map(|f| card(Item::File(f))));
        }
    }
    out.push(between(Between::End));
    out
}

/// The types there is something of: the sections, then the kinds of files.
pub fn types(all: &InstalledModels) -> Vec<Type> {
    let here = |id: &str| all.models.iter().any(|m| section(&m.section).id == id);
    let sections = SECTIONS.iter().filter(|s| here(s.id));
    let mut out: Vec<Type> = sections.map(|s| Type::Section(s.id)).collect();
    let kinds: BTreeSet<&str> = all.files.iter().map(|f| f.kind.as_str()).collect();
    out.extend(kinds.into_iter().map(|k| Type::Kind(k.to_owned())));
    out
}

/// "8 models and 2 files of your own, 90 GB on this PC, 453 GB free".
pub fn summary(all: &InstalledModels) -> String {
    let own = all.loose().len();
    let some = |n: usize, one: &str| (n > 0).then(|| plural(n, one));
    let models = some(all.models.len(), "model");
    let files = some(own, "other file");
    let what: Vec<String> = models.into_iter().chain(files).collect();
    let mut said = format!(
        "{}, {} on this PC",
        what.join(" and "),
        size_label(all.bytes)
    );
    if let Some(free) = all.free_bytes {
        said.push_str(&format!(", {} free", size_label(free)));
    }
    said
}

/// The same in a narrow window: "10 models, 90 GB".
pub fn short_summary(all: &InstalledModels) -> String {
    let count = all.models.len() + all.loose().len();
    format!("{}, {}", plural(count, "model"), size_label(all.bytes))
}

/// What the page keeps while its tab is open.
pub(super) struct State {
    pub choice: Choice,
    pub search: Entity<InputState>,
    /// The chosen lines, by id.
    pub checked: BTreeSet<SharedString>,
    folds: Folds,
    /// The closed groups of equal files; the next session begins with all open.
    groups: Folds,
    _typed: Subscription,
}

/// The widths of the columns, and which there is room for.
#[derive(Clone, Copy)]
struct Room {
    makes: bool,
    by: bool,
    folder: bool,
}

impl Room {
    fn of(width: Pixels) -> Self {
        let from = |w: f32| width >= theme::scaled(w);
        Self {
            makes: from(tk::library::ASIDE_FROM),
            by: from(tk::library::STACKED),
            folder: from(tk::library::ASIDE_FROM),
        }
    }
}

fn cell(width: f32) -> Div {
    div()
        .flex_none()
        .w(theme::scaled(width))
        .min_w_0()
        .text_color(theme::color(tk::ColorRole::Muted))
}

/// A line of the table, with the frame of its sides.
fn line() -> Div {
    div()
        .w_full()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::L))
        .px(theme::px_space(tk::Space::L))
        .border_x_1()
        .border_b_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .bg(theme::color(tk::ColorRole::Surface))
}

impl State {
    pub fn new(ui: Option<PathBuf>, window: &mut Window, cx: &mut Context<LibraryView>) -> Self {
        let hint = "Search installed models";
        let search = cx.new(|cx| InputState::new(window, cx).placeholder(hint));
        let typed = cx.subscribe_in(
            &search,
            window,
            |this, search, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.shelf_page.choice.query = search.read(cx).value().trim().to_owned();
                    this.entered = true;
                    cx.notify();
                }
            },
        );
        Self {
            choice: Choice::default(),
            search,
            checked: BTreeSet::new(),
            folds: Folds::load(ui),
            groups: Folds::load(None),
            _typed: typed,
        }
    }

    fn kept(&mut self, id: &str) -> &mut Folds {
        match id.starts_with("same:") {
            true => &mut self.groups,
            false => &mut self.folds,
        }
    }

    fn is_open(&self, id: &str) -> bool {
        self.folds.is_open(id, true) && self.groups.is_open(id, true)
    }
}

impl LibraryView {
    /// The lines of Installed.
    pub(super) fn installed_rows(&self) -> Vec<Row<Line>> {
        let all = lines(
            &self.installed,
            &self.catalog,
            &self.shelf_page.choice,
            now_ms(),
        );
        unfolded(all, |id| self.shelf_page.is_open(id))
    }

    /// The heading a line stands under.
    fn heading_of(&self, id: &SharedString) -> Option<SharedString> {
        let rows = self.installed_rows();
        let at = rows
            .iter()
            .position(|r| matches!(r, Row::Cards(ids) if ids.contains(id)))?;
        rows[..at].iter().rev().find_map(|r| match r {
            Row::Other(Line::Shelf(what)) => Some(what.fold()),
            _ => None,
        })?
    }

    fn fold(&mut self, id: &SharedString, open: bool, cx: &mut Context<Self>) {
        self.shelf_page.kept(id).set(id, open);
        cx.notify();
    }

    /// A heading over lines: a press, Right and Left fold it.
    fn group(
        &mut self,
        id: SharedString,
        title: impl IntoElement,
        said: SharedString,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let open = self.shelf_page.is_open(&id);
        let handle = self.grid.handle(&id, cx);
        let caret = match open {
            true => Icon::CaretDown,
            false => Icon::CaretRight,
        };
        let (pressed, turned, selector) = (id.clone(), id.clone(), id.clone());
        line()
            .id(id)
            .role(Role::Row)
            .aria_level(1)
            .aria_expanded(open)
            .aria_label(said)
            .debug_selector(move || selector.to_string())
            .track_focus(&handle.tab_stop(true))
            .gap(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::S))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .child(icon(caret, tk::Size::Icon, tk::ColorRole::Muted))
            .child(title)
            .on_click(cx.listener(move |this, _, _, cx| this.fold(&pressed, !open, cx)))
            .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.modifiers.modified() {
                    return;
                }
                let key = match e.keystroke.key.as_str() {
                    "down" if open => "right",
                    key => key,
                };
                match rows::turn(key, Some(open)) {
                    Some(rows::Turn::Open) => this.fold(&turned, true, cx),
                    Some(rows::Turn::Close) => this.fold(&turned, false, cx),
                    Some(rows::Turn::In) => {
                        let rows = this.installed_rows();
                        let here = |r: &Row<Line>| matches!(r, Row::Other(Line::Shelf(w)) if w.fold().as_ref() == Some(&turned));
                        let at = rows.iter().position(here);
                        if let Some(Row::Cards(ids)) = at.and_then(|at| rows.get(at + 1)) {
                            this.grid.go(ids[0].clone(), window, cx);
                            cx.notify();
                        }
                    }
                    _ => return,
                }
                cx.stop_propagation();
            }))
    }

    fn choose(&mut self, change: impl FnOnce(&mut Choice), cx: &mut Context<Self>) {
        change(&mut self.shelf_page.choice);
        self.entered = true;
        cx.notify();
    }

    /// The search and the two lists beside it.
    pub(super) fn installed_tools(&self, stacked: bool, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let page = &self.shelf_page;
        let field = div()
            .when(!stacked, |d| d.w(theme::scaled(tk::library::SEARCH)))
            .when(stacked, |d| d.flex_1())
            .min_w(theme::scaled(tk::library::SEARCH_MIN))
            .child(
                Input::new(&page.search)
                    .large()
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .aria_label("Search installed models")
                    .cleanable(true)
                    .prefix(icon(
                        Icon::Search,
                        tk::Size::IconSmall,
                        tk::ColorRole::Muted,
                    )),
            );
        let types = types(&self.installed);
        let now = &page.choice;
        let mut items = vec![pick_list::Item::new("All types").on(now.of.is_none())];
        items.extend(types.iter().map(|t| {
            let (name, group) = match t {
                Type::Section(id) => (section(id).name.to_owned(), "Models"),
                Type::Kind(kind) => (crate::display::words(kind), "Files"),
            };
            pick_list::Item::new(name)
                .group(group)
                .on(now.of.as_ref() == Some(t))
        }));
        let (of, sort) = (cx.entity(), cx.entity());
        let kinds = pick_list::dropdown("installed-type", "Type", items, move |ix, _, cx| {
            let chosen = ix.checked_sub(1).and_then(|ix| types.get(ix)).cloned();
            of.update(cx, |this, cx| this.choose(|c| c.of = chosen, cx));
        });
        let items = SORTS.map(|(s, name)| pick_list::Item::new(name).on(now.sort == s));
        let sorts = pick_list::dropdown("installed-sort", "Sort by", items.to_vec(), {
            move |ix, _, cx| sort.update(cx, |this, cx| this.choose(|c| c.sort = SORTS[ix].0, cx))
        });
        vec![
            field.into_any_element(),
            kinds.tall().into_any_element(),
            sorts.tall().into_any_element(),
        ]
    }

    /// What the page has to say: copies, what was not used for long, the trash, and the search for copies.
    pub(super) fn installed_notes(&self, cx: &mut Context<Self>) -> Option<Div> {
        let all = &self.installed;
        let show = |id: &'static str, text: String, only: Only| {
            let me = cx.entity();
            link(id, text, move |_, cx| {
                me.update(cx, |this, cx| this.choose(|c| c.only = only, cx))
            })
        };
        let bar = || {
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_x(theme::px_space(tk::Space::L))
                .gap_y(theme::px_space(tk::Space::Xs))
                .px(theme::px_space(tk::Space::M))
                .py(theme::px_space(tk::Space::S))
                .mb(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::Surface))
        };
        let wasted: u64 = all.same.iter().map(|s| s.wasted()).sum();
        if self.shelf_page.choice.only != Only::All {
            let said = match self.shelf_page.choice.only {
                Only::Copies => format!(
                    "Files with the same content. One of each is enough: {} could go.",
                    size_label(wasted)
                ),
                Only::Unused => format!(
                    "No run used these for {LONG_AGO_DAYS} days. Workflows that name them need them all the same."
                ),
                _ => "What Graft moved to the trash. Its space is free when you empty the trash of your system.".into(),
            };
            return Some(
                bar()
                    .child(div().flex_1().min_w_0().child(said))
                    .child(show(
                        "installed-all",
                        "Show all installed".into(),
                        Only::All,
                    )),
            );
        }
        let copies = (!all.same.is_empty()).then(|| {
            let n = all.same.len();
            let (said, act) = match (n, all.same[0].files.len()) {
                (1, 2) => (
                    "The same file is stored twice".to_owned(),
                    "Show both files",
                ),
                (1, k) => (
                    format!("The same file is stored {k} times"),
                    "Show the files",
                ),
                _ => (format!("{n} files are stored more than once"), "Show them"),
            };
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .min_w_0()
                        .child(
                            icon(Icon::Copy, tk::Size::IconSmall, tk::ColorRole::Muted).flex_none(),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .child(format!("{said}, {}.", size_label(wasted))),
                        ),
                )
                .child(show("installed-copies", act.into(), Only::Copies))
        });
        let (models, files) = unused(all, now_ms());
        let old = models.len() + files.len();
        let old = (old > 0).then(|| {
            let what = match old {
                1 => "1 model".to_owned(),
                n => format!("{n} models"),
            };
            let said = format!("Not used for {LONG_AGO_DAYS} days: {what}");
            show("installed-unused", said, Only::Unused)
        });
        let trash = (!all.trash.is_empty()).then(|| {
            let said = format!("In the trash: {}", all.trash.len());
            show("installed-trash", said, Only::Trash)
        });
        let hashing = self.comparing();
        if copies.is_none() && old.is_none() && trash.is_none() && hashing.is_none() {
            return None;
        }
        let copies = copies.or(hashing);
        Some(
            bar()
                // Alone, the others start at the left.
                .children(copies.map(|c| div().flex_1().min_w_0().child(c)))
                .children(old)
                .children(trash),
        )
    }

    /// The content of the files is being read, to find the copies.
    fn comparing(&self) -> Option<Div> {
        let now = self.hashing;
        if now.files_left == 0 {
            return None;
        }
        let left = match now.files_left {
            1 => "1 file".to_owned(),
            n => format!("{n} files"),
        };
        let left = format!("{left}, {}", size_label(now.bytes_left));
        let (said, act, on) = match (now.stopped, now.held) {
            (true, _) => (
                format!("Not all files were compared: {left} left."),
                "Go on",
                true,
            ),
            (_, true) => (
                format!("Looking for copies goes on after the run: {left} left."),
                "Stop",
                false,
            ),
            _ => (format!("Looking for copies: {left} left."), "Stop", false),
        };
        let shelf = self.shelf.clone();
        let act = link("installed-hashing", act, move |_, cx| {
            shelf.update(cx, |s, cx| s.set_hashing(on, cx))
        });
        Some(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(said),
                )
                .child(act),
        )
    }

    pub(super) fn installed_between(
        &mut self,
        what: Between,
        width: Pixels,
        cx: &mut Context<Self>,
    ) -> Div {
        match what {
            Between::Columns => {
                let room = Room::of(width);
                let head = |w: f32, text: &'static str| {
                    cell(w).type_role(tk::TypeRole::UiSmall).child(text)
                };
                line()
                    .h(theme::scaled(tk::library::SIDE_ROW))
                    .border_t_1()
                    .rounded_t(theme::px_radius(tk::Radius::Large))
                    .child(self.check_all(cx))
                    .child(small("Name", tk::ColorRole::Muted).flex_1())
                    .when(room.makes, |d| {
                        d.child(head(tk::library::COL_MAKES, "Makes"))
                    })
                    .child(head(tk::library::COL_SIZE, "Size").text_right())
                    .child(head(tk::library::COL_USED, "Last used"))
                    .when(room.by, |d| d.child(head(tk::library::COL_BY, "Used by")))
                    .when(room.folder, |d| {
                        d.child(head(tk::library::COL_FOLDER, "Folder"))
                    })
                    .child(cell(tk::library::COL_PRESS))
            }
            Between::Heading(title, about) => {
                let id = Between::Heading(title, about).fold().unwrap_or_default();
                let words = div()
                    .min_w_0()
                    .flex()
                    .flex_wrap()
                    .items_baseline()
                    .gap_x(theme::px_space(tk::Space::S))
                    .child(div().type_role(tk::TypeRole::Ui).child(title))
                    .child(small(about, tk::ColorRole::Muted));
                div().child(self.group(id, words, format!("{title}. {about}").into(), cx))
            }
            Between::Same(count, bytes, first) => {
                let id = Between::Same(count, bytes, first)
                    .fold()
                    .unwrap_or_default();
                let title = format!(
                    "{count} files with the same content, {} each",
                    size_label(bytes)
                );
                let heading = self.group(id, title.clone(), title.into(), cx);
                div().pt(theme::px_space(tk::Space::M)).child(
                    heading
                        .border_t_1()
                        .rounded_t(theme::px_radius(tk::Radius::Large)),
                )
            }
            Between::Nothing(text) => div()
                .flex()
                .flex_col()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxl))
                .child(icon(
                    Icon::Search,
                    tk::Size::IconLarge,
                    tk::ColorRole::Muted,
                ))
                .child(div().type_role(tk::TypeRole::Title).child(text)),
            // The bar of what is chosen stands over the last lines.
            Between::End => div().h(theme::scaled(tk::library::CHOSEN_BAR + tk::library::MARGIN)),
        }
    }

    /// What is chosen, as the lines are now.
    fn chosen_items(&self) -> Vec<Item> {
        let all = &self.installed;
        let items = self.shelf_page.checked.iter();
        items.filter_map(|id| item_of(all, id)).collect()
    }

    fn check_all(&self, cx: &mut Context<Self>) -> Checkbox {
        let ids: Vec<SharedString> = (self.installed_rows().into_iter())
            .filter_map(|row| match row {
                Row::Cards(ids) => ids.into_iter().next(),
                Row::Other(_) => None,
            })
            .collect();
        let on = !ids.is_empty() && ids.iter().all(|id| self.shelf_page.checked.contains(id));
        let me = cx.entity();
        Checkbox::new("installed-check-all")
            .checked(on)
            .aria_label("Choose all")
            .on_click(move |_, _, cx| {
                me.update(cx, |this, cx| {
                    match on {
                        true => this.shelf_page.checked.clear(),
                        false => this.shelf_page.checked.extend(ids.iter().cloned()),
                    }
                    cx.notify();
                })
            })
    }

    fn check(&mut self, id: &SharedString, cx: &mut Context<Self>) {
        let all = &mut self.shelf_page.checked;
        if !all.remove(id) {
            all.insert(id.clone());
        }
        cx.notify();
    }

    /// A line of the list.
    pub(super) fn installed_row(
        &mut self,
        id: &SharedString,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let all = self.installed.clone();
        let Some(item) = item_of(&all, id) else {
            return Empty.into_any_element();
        };
        if let Item::Trashed(at) = item {
            return self.trash_row(id, at, cx).into_any_element();
        }
        let room = Room::of(width);
        let handle = self.grid.handle(id, cx);
        let on = self.grid.is_cursor(id);
        let checked = self.shelf_page.checked.contains(id);
        let files = match item {
            Item::Model(at) => files_of(&all, at),
            Item::File(at) => vec![at],
            Item::Trashed(_) => Vec::new(),
        };
        let own = own_of(&all, item);
        let (title, about, makes) = self.names(item, cx);
        let size = size_label(all.size(files.iter().copied()));
        let zone = jiff::tz::TimeZone::system();
        let last = match all.last_used(&own) {
            Some(ms) => used(ms, now_ms(), &zone),
            None => "Not yet".to_owned(),
        };
        let since = date(all.since_ms, &zone).unwrap_or_default();
        let tip: SharedString = match all.last_used(&own) {
            Some(_) => "".into(),
            None => format!("No run used it since {since}, when Graft began to note it.").into(),
        };
        let uses: Vec<ModelUse> = all.used_by(&own).into_iter().cloned().collect();
        let by = match uses.len() {
            0 => "none".to_owned(),
            1 => "1 workflow".to_owned(),
            n => format!("{n} workflows"),
        };
        let first = own.first().map(|f| &all.files[*f]);
        let folder = first.map(|f| folder_label(&all, f)).unwrap_or_default();
        let whole = first.and_then(|f| f.path.parent());
        let whole = whole.map(|p| p.display().to_string()).unwrap_or_default();
        let said = format!("{title}. {about}. {size}. Last used: {last}. Used by: {by}");
        let press = self.press_of(item, on);
        let lead = match item {
            Item::Model(at) => tile(
                Some(&all.models[at].card),
                &all.models[at].maker,
                tk::library::TILE_CARD,
            )
            .into_any_element(),
            _ => file_tile(&all.files[own[0]], tk::library::TILE_CARD, window, cx),
        };
        let check = {
            let (me, id) = (cx.entity(), id.clone());
            Checkbox::new(SharedString::from(format!("check-{id}")))
                .checked(checked)
                .tab_stop(on)
                .aria_label(format!("Choose {title}"))
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    me.update(cx, |this, cx| this.check(&id, cx))
                })
        };
        let workflows = match uses.is_empty() {
            true => div().child(by).into_any_element(),
            false => {
                let all = uses.clone();
                controls::tab_stop(
                    div()
                        .id(SharedString::from(format!("uses-{id}")))
                        .role(Role::Button)
                        .aria_label(SharedString::from(format!("{title}: used by {by}")))
                        .cursor_pointer()
                        .hover(|s| s.underline())
                        .child(by),
                )
                .tab_stop(on)
                .on_click(move |e, window, cx| {
                    cx.stop_propagation();
                    popup::open(use_menu(&all), e.position(), window, cx)
                })
                .into_any_element()
            }
        };
        let (open, menu) = (item, item);
        let last_id = id.clone();
        let more_label = SharedString::from(format!("More for {title}"));
        let row = line()
            .id(SharedString::from(format!("installed-{id}")))
            .debug_selector({
                let id = id.clone();
                move || format!("installed-{id}")
            })
            .role(Role::Row)
            .aria_label(SharedString::from(said))
            .aria_selected(checked)
            .track_focus(&handle)
            .h(theme::scaled(tk::library::TABLE_ROW))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .when(checked, |d| d.bg(theme::hsla(tk::selection_wash())))
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_click(cx.listener({
                let id = id.clone();
                move |this, _, window, cx| {
                    this.grid.touch(&id);
                    this.show_item(open, window, cx);
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener({
                    let id = id.clone();
                    move |this, e: &MouseDownEvent, window, cx| {
                        this.grid.touch(&id);
                        let items = this.item_menu(menu, cx);
                        popup::open(items, e.position, window, cx);
                    }
                }),
            )
            .on_key_down(cx.listener({
                let id = id.clone();
                move |this, e: &KeyDownEvent, window, cx| this.row_key(&id, item, e, window, cx)
            }))
            .child(check)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(lead)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(div().truncate().child(title.clone()))
                            .child(small(about, tk::ColorRole::Muted).truncate()),
                    ),
            )
            .when(room.makes, |d| {
                d.child(cell(tk::library::COL_MAKES).truncate().child(makes))
            })
            .child(
                cell(tk::library::COL_SIZE)
                    .text_right()
                    .type_role(tk::TypeRole::Value)
                    .child(size),
            )
            .child(
                cell(tk::library::COL_USED)
                    .id(SharedString::from(format!("used-{last_id}")))
                    .truncate()
                    .when(!tip.is_empty(), |d| {
                        d.tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                    })
                    .child(last),
            )
            .when(room.by, |d| {
                d.child(cell(tk::library::COL_BY).child(workflows))
            })
            .when(room.folder, |d| {
                d.child(
                    cell(tk::library::COL_FOLDER)
                        .id(SharedString::from(format!("folder-{last_id}")))
                        .truncate()
                        .tooltip(move |window, cx| popup::tooltip(whole.clone(), window, cx))
                        .child(folder),
                )
            })
            .child(
                cell(tk::library::COL_PRESS)
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::Xs))
                    .children(press)
                    .child(
                        controls::tab_stop(icon_button(
                            SharedString::from(format!("more-{last_id}")),
                            Icon::More,
                            false,
                            true,
                        ))
                        .tab_stop(on)
                        .aria_label(more_label)
                        .on_click(cx.listener(
                            move |this, e: &ClickEvent, window, cx| {
                                cx.stop_propagation();
                                let items = this.item_menu(menu, cx);
                                popup::open(items, e.position(), window, cx);
                            },
                        )),
                    ),
            );
        if !matches!(item, Item::File(_)) {
            return row.into_any_element();
        }
        // A file stands under the name of its heading; the frame of the table stays where it is.
        let start = theme::px_space(tk::Space::L);
        let row = rows::inside_of(start, 1, row.aria_level(2).border_l_0());
        div()
            .w_full()
            .border_l_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(row)
            .into_any_element()
    }

    /// The name, the quiet line under it, and what it makes.
    fn names(&self, item: Item, cx: &App) -> (String, String, String) {
        names(&self.installed, item, self.bridge.read(cx))
    }

    /// The button of a line: the workflow of a model, or a loader with the person's own file.
    fn press_of(&self, item: Item, on: bool) -> Option<AnyElement> {
        match item {
            Item::Model(at) => {
                let e = self.catalog.get(&self.installed.models[at].card)?.clone();
                let version = version_of(&e);
                let press = try_it::Press::of(&e, &e.info.versions[version])?;
                let id = SharedString::from(format!("installed-open-{}", e.key));
                Some(
                    button(id, press.label(), ButtonKind::Secondary, true)
                        .aria_label(SharedString::from(format!(
                            "{} {}",
                            press.label(),
                            e.info.title
                        )))
                        .tab_stop(on)
                        .on_click(move |_, window, cx| {
                            cx.stop_propagation();
                            try_it::start(&e, version, window, cx)
                        })
                        .into_any_element(),
                )
            }
            Item::File(at) => {
                let f = &self.installed.files[at];
                if !self.catalog.loads.contains_key(&f.path) {
                    return None;
                }
                let (path, name) = (f.path.clone(), f.title.clone());
                Some(
                    button(
                        SharedString::from(format!("use-{}", f.name)),
                        "Use",
                        ButtonKind::Secondary,
                        true,
                    )
                    .aria_label(SharedString::from(format!("Use {name} in the workflow")))
                    .tab_stop(on)
                    .on_click(move |_, window, cx| {
                        cx.stop_propagation();
                        let path = path.clone();
                        window.dispatch_action(Box::new(actions::UseModel { path }), cx)
                    })
                    .into_any_element(),
                )
            }
            Item::Trashed(_) => None,
        }
    }

    /// The page of a file, with the way back over it.
    pub(super) fn file_page(
        &mut self,
        width: Pixels,
        stacked: bool,
        cx: &mut Context<Self>,
    ) -> Div {
        let gap = theme::px_space(tk::Space::M);
        let page = div()
            .flex()
            .flex_col()
            .gap(gap)
            .pt(theme::px_space(tk::Space::L));
        let Place::File(path) = &self.place else {
            return page;
        };
        let at = self.installed.files.iter().position(|f| f.path == *path);
        // The model of the library it is a part of here.
        let of = at.and_then(|at| {
            let mut all = self.installed.models.iter();
            all.find(|m| m.own.contains(&at))
        });
        let trail = self.trail_to("Installed", Place::Installed, cx);
        let trail = match of {
            Some(m) => {
                let (me, key) = (cx.entity(), SharedString::from(m.card.clone()));
                trail
                    .child("/")
                    .child(link("file-model", m.title.clone(), move |window, cx| {
                        me.update(cx, |this, cx| this.go(Place::Card(key.clone()), window, cx))
                    }))
            }
            None => trail,
        };
        let gone = self.read && at.is_none();
        let info = self.info.clone().filter(|_| !gone);
        if let Some(info) = &info {
            info.update(cx, |i, _| i.place(width, stacked));
        }
        page.child(trail)
            .when(gone, |d| {
                d.child(small(
                    "This file is not in the model folders any more.",
                    tk::ColorRole::Muted,
                ))
            })
            .children(info)
    }

    /// The page of a model of the library, or of a file.
    fn show_item(&mut self, item: Item, window: &mut Window, cx: &mut Context<Self>) {
        let place = match item {
            Item::Model(at) => Place::Card(self.installed.models[at].card.clone().into()),
            Item::File(at) => Place::File(self.installed.files[at].path.clone()),
            Item::Trashed(_) => return,
        };
        self.go(place, window, cx);
    }

    fn row_key(
        &mut self,
        id: &SharedString,
        item: Item,
        e: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Keys of a button inside the line are the button's.
        if !self.grid.handle(id, cx).is_focused(window) {
            return;
        }
        let keys = &e.keystroke;
        let shift = keys.modifiers.shift && keys.key == "f10";
        if keys.modifiers.modified() && !shift {
            return;
        }
        match keys.key.as_str() {
            "space" => self.check(id, cx),
            "enter" => self.show_item(item, window, cx),
            "delete" => {
                if !self.shelf_page.checked.contains(id) {
                    self.shelf_page.checked = [id.clone()].into();
                }
                self.throw_chosen(window, cx);
            }
            "f10" | "menu" => {
                let items = self.item_menu(item, cx);
                popup::open(items, window.mouse_position(), window, cx);
            }
            "left" if matches!(item, Item::File(_)) => {
                if let Some(heading) = self.heading_of(id) {
                    window.focus(&self.grid.handle(&heading, cx), cx);
                }
            }
            key => {
                let Some(to) = self.grid.step(key) else {
                    return;
                };
                self.grid.go(to, window, cx);
                cx.notify();
            }
        }
        cx.stop_propagation();
    }

    /// The three dots and the right click.
    fn item_menu(&self, item: Item, cx: &mut Context<Self>) -> Vec<popup::Item> {
        item_menu(&self.shelf, &self.bridge, item, cx)
    }

    /// Everything that goes with what is chosen, and its name.
    fn picked(&self) -> (Vec<usize>, String) {
        let all = &self.installed;
        let (mut models, mut files) = (BTreeSet::new(), BTreeSet::new());
        let chosen = self.chosen_items();
        for item in &chosen {
            match *item {
                Item::Model(at) => _ = models.insert(at),
                Item::File(at) => _ = files.insert(at),
                Item::Trashed(_) => {}
            }
        }
        let going = all.going(&models, &files);
        // Named are those of which something goes.
        let goes = |item: &&Item| own_of(all, **item).iter().any(|f| going.contains(f));
        let name = |item: &Item| match *item {
            Item::Model(at) => all.models[at].title.clone(),
            Item::File(at) => all.files[at].title.clone(),
            Item::Trashed(at) => all.trash[at].title.clone(),
        };
        let names: Vec<String> = chosen.iter().filter(goes).map(name).collect();
        let title = match names.len() {
            0..=2 => names.join(" and "),
            n => format!("{} and {} more", names[0], n - 1),
        };
        (going, title)
    }

    pub(super) fn throw_chosen(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (going, title) = self.picked();
        if going.is_empty() {
            return;
        }
        // Those that stay go along, for the engine to say why.
        let all = &self.installed;
        let own = (self.chosen_items().into_iter()).flat_map(|item| own_of(all, item));
        let stay = own.filter(|f| all.files[*f].kept.is_some());
        let files = going.iter().copied().chain(stay);
        let files = files.map(|f| all.files[f].path.clone()).collect();
        shelf::throw_away(&self.shelf.clone(), files, title, window, cx);
        let kept = |id: &SharedString| {
            let own = item_of(all, id).map(|item| own_of(all, item));
            own.is_some_and(|own| own.iter().any(|f| all.files[*f].kept.is_some()))
        };
        self.shelf_page.checked.retain(|id| !kept(id));
    }

    /// The bar over the end of the list: how many are chosen, what that is, and the way to the trash.
    pub(super) fn chosen_bar(&self, cx: &mut Context<Self>) -> Option<Div> {
        let count = self.chosen_items().len();
        if self.place != Place::Installed || count == 0 {
            return None;
        }
        let all = &self.installed;
        let (going, _) = self.picked();
        let kept = (self.chosen_items().into_iter()).any(|item| match item {
            Item::Model(at) => all.models[at]
                .own
                .iter()
                .any(|f| all.files[*f].kept.is_some()),
            Item::File(at) => all.files[at].kept.is_some(),
            Item::Trashed(_) => false,
        });
        let size = size_label(all.size(going.iter().copied()));
        let said = match (going.is_empty(), kept) {
            (true, _) => "Graft only reads the folders of these files, so they stay.".to_owned(),
            (_, true) => format!("{size} can go. Files in folders Graft only reads stay."),
            _ => format!("{size}. Parts that another model needs stay."),
        };
        let me = cx.entity();
        Some(
            div()
                .absolute()
                .left(theme::scaled(tk::library::MARGIN))
                .right(theme::scaled(tk::library::MARGIN))
                .bottom(theme::px_space(tk::Space::L))
                .min_h(theme::scaled(tk::library::CHOSEN_BAR))
                .occlude()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .px(theme::px_space(tk::Space::L))
                .py(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::hsla(tk::surface(2, tk::State::Normal)))
                .elevation(tk::Elevation::Popup)
                .child(
                    div()
                        .id("installed-chosen")
                        .role(Role::Status)
                        .aria_label(SharedString::from(format!("{count} selected. {said}")))
                        .type_role(tk::TypeRole::Title)
                        .child(format!("{count} selected")),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(said),
                )
                .child(
                    button("installed-clear", "Clear", ButtonKind::Secondary, true).on_click(
                        move |_, _, cx| {
                            me.update(cx, |this, cx| {
                                this.shelf_page.checked.clear();
                                cx.notify();
                            })
                        },
                    ),
                )
                .child(
                    button(
                        "installed-trash-chosen",
                        "Move to trash",
                        ButtonKind::Danger,
                        !going.is_empty(),
                    )
                    .on_click(cx.listener(|this, _, window, cx| this.throw_chosen(window, cx))),
                ),
        )
    }

    /// One step into the trash, with the way back.
    fn trash_row(&mut self, id: &SharedString, at: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let t = &self.installed.trash[at];
        let zone = jiff::tz::TimeZone::system();
        let when = crate::models::words::ended(t.at_ms, now_ms(), &zone);
        let count = match t.files.len() {
            1 => "1 file".to_owned(),
            n => format!("{n} files"),
        };
        let about = format!("{count} · {when}");
        let (handle, on) = (self.grid.handle(id, cx), self.grid.is_cursor(id));
        let (shelf, back) = (self.shelf.clone(), t.id.clone());
        let title = t.title.clone();
        line()
            .id(SharedString::from(format!("installed-{id}")))
            .role(Role::Row)
            .aria_label(SharedString::from(format!("{title}. {about}")))
            .track_focus(&handle)
            .h(theme::scaled(tk::library::TABLE_ROW))
            .when(at == 0, |d| {
                d.border_t_1()
                    .rounded_t(theme::px_radius(tk::Radius::Large))
            })
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                if e.keystroke.modifiers.modified() {
                    return;
                }
                if let Some(to) = this.grid.step(&e.keystroke.key) {
                    this.grid.go(to, window, cx);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .child(icon(Icon::Trash, tk::Size::Icon, tk::ColorRole::Muted))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(div().truncate().child(title.clone()))
                    .child(small(about, tk::ColorRole::Muted).truncate()),
            )
            .child(
                cell(tk::library::COL_SIZE)
                    .text_right()
                    .type_role(tk::TypeRole::Value)
                    .child(size_label(t.bytes)),
            )
            .child(
                button(
                    SharedString::from(format!("restore-{}", t.id)),
                    "Restore",
                    ButtonKind::Secondary,
                    true,
                )
                .aria_label(SharedString::from(format!("Restore {title}")))
                .tab_stop(on)
                .on_click(move |_, _, cx| shelf::restore(&shelf, back.clone(), cx)),
            )
    }
}

/// Whose use counts, the files with it: a text encoder that five models share says nothing of one of them.
pub(crate) fn own_of(all: &InstalledModels, item: Item) -> Vec<usize> {
    match item {
        Item::Model(at) => all.models[at].own.clone(),
        Item::File(at) => vec![at],
        Item::Trashed(_) => Vec::new(),
    }
}

/// What the workers hold of these files.
pub(crate) fn loaded(
    all: &InstalledModels,
    files: &[usize],
    bridge: &EngineBridge,
) -> Vec<ResidentModel> {
    let Some(memory) = bridge.memory() else {
        return Vec::new();
    };
    // "dir/model.safetensors (UNet)": the name and what of it.
    let is = |m: &&ResidentModel| {
        files.iter().any(|f| {
            let rest = m.label.strip_prefix(all.files[*f].name.as_str());
            rest.is_some_and(|r| r.is_empty() || r.starts_with(" ("))
        })
    };
    memory.models.iter().filter(is).cloned().collect()
}

/// The name, the quiet line under it, and what it makes.
pub(crate) fn names(
    all: &InstalledModels,
    item: Item,
    bridge: &EngineBridge,
) -> (String, String, String) {
    let own = own_of(all, item);
    let memory = (!loaded(all, &own, bridge).is_empty()).then(|| "in memory".to_owned());
    match item {
        Item::Model(at) => {
            let m = &all.models[at];
            let count = match m.files().count() {
                1 => "1 file".to_owned(),
                n => format!("{n} files"),
            };
            let count = match all.shared(at) {
                0 => count,
                n => format!("{count}, shares {n}"),
            };
            let about = (m.versions.iter().filter(|v| !v.is_empty()).cloned())
                .chain([count])
                .chain(memory);
            let about: Vec<String> = about.collect();
            let makes = section(&m.section).name.to_owned();
            (m.title.clone(), about.join(" · "), makes)
        }
        Item::File(at) => {
            let f = &all.files[at];
            let name = f.path.file_name().unwrap_or_default().to_string_lossy();
            let about = [kind_line(f), name.into_owned()].into_iter().chain(memory);
            let about: Vec<String> = about.collect();
            let kind = crate::display::words(&f.kind);
            (f.title.clone(), about.join(" · "), kind)
        }
        Item::Trashed(at) => (all.trash[at].title.clone(), String::new(), String::new()),
    }
}

/// The version of a model of the library its Open and Try it are about.
fn version_of(e: &Entry) -> usize {
    let installed = e.info.versions.iter().position(|v| v.installed);
    match e.is_ready() {
        true => e.info.recommended,
        false => installed.unwrap_or(e.info.recommended),
    }
}

/// Everything one does with a line of Installed, there and in the side panel.
pub(crate) fn item_menu(
    shelf: &Entity<Shelf>,
    bridge: &Entity<EngineBridge>,
    item: Item,
    cx: &App,
) -> Vec<popup::Item> {
    let (all, catalog) = {
        let shelf = shelf.read(cx);
        (shelf.all.clone(), shelf.catalog.clone())
    };
    let own = own_of(&all, item);
    let (title, place, models, files) = match item {
        Item::Model(at) => {
            let m = &all.models[at];
            let place = Place::Card(m.card.clone().into());
            (m.title.clone(), place, [at].into(), BTreeSet::new())
        }
        Item::File(at) => {
            let f = &all.files[at];
            let place = Place::File(f.path.clone());
            (f.title.clone(), place, BTreeSet::new(), [at].into())
        }
        Item::Trashed(_) => return Vec::new(),
    };
    let mut items = Vec::new();
    let entry = match item {
        Item::Model(at) => catalog.get(&all.models[at].card).cloned(),
        _ => None,
    };
    if let Some(e) = entry {
        let version = version_of(&e);
        if try_it::Press::of(&e, &e.info.versions[version]).is_some() {
            items.push(popup::Item::new("Open Its Workflow", move |window, cx| {
                try_it::start(&e, version, window, cx)
            }));
        }
    }
    let path = own.first().map(|f| all.files[*f].path.clone());
    if let Some(path) = path.clone().filter(|p| catalog.loads.contains_key(p)) {
        items.push(popup::Item::new(
            "Add to the Workflow",
            move |window, cx| {
                let path = path.clone();
                window.dispatch_action(Box::new(actions::UseModel { path }), cx)
            },
        ));
    }
    items.push(popup::Item::new("Details", move |window, cx| {
        let place = place.clone();
        window.dispatch_action(Box::new(actions::OpenModelLibrary { place }), cx)
    }));
    if let Some(path) = path {
        items.push(popup::Item::new("Show in Folder", move |_, cx| {
            cx.reveal_path(&path)
        }));
    }
    let mut held = loaded(&all, &own, bridge.read(cx));
    held.retain(|m| !m.in_use);
    if !held.is_empty() {
        items.push(popup::Item::new("Unload from Memory", move |window, cx| {
            for m in held.clone() {
                let unload = actions::UnloadModel {
                    env: m.env,
                    key: m.key,
                    label: m.label,
                };
                window.dispatch_action(Box::new(unload), cx);
            }
        }));
    }
    let going = all.going(&models, &files);
    let kept = own.first().and_then(|f| all.files[*f].kept);
    let paths: Vec<PathBuf> = going.iter().map(|f| all.files[*f].path.clone()).collect();
    let trash = match kept.filter(|_| paths.is_empty()) {
        Some(kept) => format!("Move to Trash ({})", short_why(kept)),
        None => "Move to Trash".to_owned(),
    };
    let shelf = shelf.clone();
    items.push(popup::Item::separator());
    items.push(
        popup::Item::new(trash, move |window, cx| {
            shelf::throw_away(&shelf, paths.clone(), title.clone(), window, cx)
        })
        .enabled(!going.is_empty()),
    );
    items
}

/// Why a file stays, in a menu.
fn short_why(kept: graft_core::Kept) -> &'static str {
    match kept {
        graft_core::Kept::ReadOnly => "folder only read",
        graft_core::Kept::ComfyUi => "folder of ComfyUI",
        graft_core::Kept::Link => "a link",
    }
}

/// The workflows that name a model; a press opens one.
pub(crate) fn use_menu(uses: &[ModelUse]) -> Vec<popup::Item> {
    let item = |u: &ModelUse| {
        let label = match (&u.doc, &u.path) {
            (Some(_), _) => format!("{} (open)", u.title),
            _ => u.title.clone(),
        };
        let path = u.path.clone();
        let can = path.is_some();
        popup::Item::new(label, move |window, cx| {
            if let Some(path) = path.clone() {
                window.dispatch_action(Box::new(actions::OpenRecent { path }), cx)
            }
        })
        .enabled(can)
    };
    uses.iter().map(item).collect()
}

/// The picture beside a file of the person's own (as Civitai tools keep it), or the icon of its kind.
pub(crate) fn file_tile(
    f: &InstalledFile,
    side: f32,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    picture_or_kind(f.preview.as_deref(), &f.kind, side, window, cx)
}

pub(crate) fn picture_or_kind(
    preview: Option<&Path>,
    kind: &str,
    side: f32,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    let (side, radius) = (theme::scaled(side), theme::px_radius(tk::Radius::Medium));
    let picture =
        preview.and_then(|p| crate::gallery::pictures::picture(p, size(side, side), window, cx));
    div()
        .flex_none()
        .size(side)
        .flex()
        .items_center()
        .justify_center()
        .overflow_hidden()
        .rounded(radius)
        .bg(theme::color(tk::ColorRole::Field))
        .map(|d| match picture {
            Some(p) => d.child(
                img(p)
                    .size_full()
                    .object_fit(ObjectFit::Cover)
                    .rounded(radius),
            ),
            None => d.child(icon(kind_icon(kind), tk::Size::Icon, tk::ColorRole::Muted)),
        })
        .into_any_element()
}

/// What stands for a file without a picture.
pub(crate) fn kind_icon(kind: &str) -> Icon {
    match kind {
        "lora" | "embedding" => Icon::Sliders,
        "vae" => Icon::Image,
        "text_encoder" | "llm" | "tokenizer" => Icon::TextAa,
        "upscale" | "latent_upscaler" => Icon::Fit,
        "controlnet" | "annotator" | "detector" | "sam" => Icon::Frame,
        "clip_vision" | "image_encoder" => Icon::Eye,
        "tts" | "stt" | "audio_encoder" => Icon::Waveform,
        "lut" => Icon::Swap,
        _ => Icon::Cube,
    }
}

#[cfg(test)]
#[path = "installed_tests.rs"]
pub(crate) mod tests;
