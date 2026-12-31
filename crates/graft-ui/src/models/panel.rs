//! The Models panel: state, reloading from the registry, the search, the lines of the list and the engine
//! calls (rescan).

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_registry::{ModelEntry, ModelQuery, ModelRegistry};
use graft_tokens as tk;
use graft_types::ArchId;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::info::InfoPane;
use super::loader::LoaderRequest;
use super::manage::{StoragePage, scan, trash::Trash};
use super::picker::PickedModel;
use super::view::Row;
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::panels::PanelKind;
use crate::rt;
use crate::theme;

/// What the panel asks the rest of the app to do.
#[derive(Clone, Debug)]
pub enum ModelsEvent {
    /// "Add loader" (or a row dropped on the canvas): add this loader node to the open graph.
    AddLoader(Arc<LoaderRequest>),
    /// Picker mode: the user chose this file for the loader input.
    Picked(graft_registry::ModelEntry),
    /// Picker mode: "Model Info" on a file shows it in the Models panel.
    Info(PathBuf),
    /// "Unload" on a loaded model (worker environment, key, name).
    Unload(String, String, String),
    /// Escape: the popover closes, and the panel gives the keyboard back to the canvas.
    Closed,
}

/// How the panel is used: the panel of the right sidebar, or the compact picker popover that loader nodes
/// open for one model kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    Browser,
    /// `archs`: the input takes only files of these architectures (a FLUX CLIP-L slot lists `clip_l` files);
    /// empty: every file of the kind.
    Picker {
        kind: String,
        archs: Vec<String>,
        current: Option<String>,
        folder: bool,
    },
}

/// What the Models panel shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    /// Every group of models in one list.
    #[default]
    List,
    /// The selected model.
    Details,
    /// Disk use, duplicates and model folders.
    Storage,
}

/// The groups of the list, in order. One with nothing in it is not shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    Needed,
    Downloads,
    Loaded,
    Installed,
    Available,
}

impl Group {
    pub fn title(self) -> &'static str {
        match self {
            Group::Needed => "Needed by this workflow",
            Group::Downloads => "Downloads",
            Group::Loaded => "Loaded now",
            Group::Installed => "Installed",
            Group::Available => "Available to download",
        }
    }
}

/// What a heading folds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Fold {
    Group(Group),
    Kind(String),
}

/// One line of the list: a heading, an installed model, or all of a short group.
#[derive(Clone, Debug, PartialEq)]
pub enum Line {
    Heading {
        fold: Fold,
        count: usize,
        open: bool,
    },
    Body(Group),
    /// Index into the rows.
    Model(usize),
    /// Nothing is installed: where models go.
    Empty,
    NoMatch,
}

pub struct ModelsPanel {
    pub(super) focus: FocusHandle,
    pub(super) mode: Mode,
    pub(super) bridge: Entity<EngineBridge>,
    pub(super) registry: Option<Arc<ModelRegistry>>,
    pub(super) rows: Vec<Row>,
    /// Models plugins declare that are not installed yet (offered with "Download").
    pub(super) declared: Vec<graft_core::DeclaredModelInfo>,
    /// Indices into `rows` that pass the filters.
    pub(super) visible: Vec<usize>,
    /// Kinds present, with how many files each has.
    pub(super) kinds: Vec<(String, usize)>,
    pub(super) kind: Option<String>,
    pub(super) query: String,
    pub(super) search: Option<Entity<InputState>>,
    pub(super) selected: Option<PathBuf>,
    pub(super) page: Page,
    /// The headings that were pressed: the groups start open, the kinds of installed models folded.
    pub(super) pressed: HashSet<Fold>,
    /// What the list showed last, with its scroll state.
    pub(super) lines: Vec<Line>,
    pub(super) list: ListState,
    /// The details pane and the Storage page, made when they are first shown.
    pub(super) info: Option<Entity<InfoPane>>,
    pub(super) storage: Option<Entity<StoragePage>>,
    /// Files without a hash yet.
    pub(super) pending: usize,
    /// One polling task runs while `pending` is above zero.
    pub(super) polling: bool,
    /// Bumped by every reload; a background read that finishes after a newer one started is dropped.
    generation: u64,
    pub(super) scanning: bool,
    pub(super) notice: Option<String>,
    pub(super) scroll: UniformListScrollHandle,
    /// The pointer is over the panel.
    pub(super) hovered: bool,
    /// Where the keyboard is: a line of the panel's list, a visible row of the picker.
    pub(super) cursor: Option<usize>,
    /// Files on one line of the picker (the LoRA grid has several).
    pub(super) columns: usize,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<ModelsEvent> for ModelsPanel {}
impl EventEmitter<PanelEvent> for ModelsPanel {}

impl ModelsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        Self::with_mode(bridge, Mode::Browser, cx)
    }

    fn with_mode(bridge: Entity<EngineBridge>, mode: Mode, cx: &mut Context<Self>) -> Self {
        super::downloads::attach(&bridge, cx);
        let registry = bridge.read(cx).engine().map(|e| e.models());
        let mut subscriptions = vec![
            // Downloads, loaded models and what the workflow needs.
            cx.observe(&bridge, |_, _, cx| cx.notify()),
            cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
                if matches!(*event.0, EngineEvent::ModelsChanged) {
                    this.reload(cx);
                }
            }),
            // A model picked in a loader is the one that is selected.
            cx.observe_global::<PickedModel>(|this, cx| {
                if let Some(path) = cx.global::<PickedModel>().path.clone()
                    && !this.is_picker()
                {
                    this.select(path, cx);
                }
            }),
        ];
        if let Some(get) = super::downloads::get_view() {
            subscriptions.push(cx.observe(&get, |_, _, cx| cx.notify()));
        }
        if let Some(needs) = super::downloads::needs_view() {
            subscriptions.push(cx.observe(&needs, |_, _, cx| cx.notify()));
        }
        let mut panel = Self {
            focus: cx.focus_handle(),
            mode,
            bridge,
            registry,
            rows: Vec::new(),
            declared: Vec::new(),
            visible: Vec::new(),
            kinds: Vec::new(),
            kind: None,
            query: String::new(),
            search: None,
            selected: None,
            page: Page::default(),
            pressed: HashSet::new(),
            lines: Vec::new(),
            list: ListState::new(
                0,
                ListAlignment::Top,
                theme::px_size(tk::Size::ModelsDetailHeight),
            ),
            info: None,
            storage: None,
            pending: 0,
            polling: false,
            generation: 0,
            scanning: false,
            notice: None,
            scroll: UniformListScrollHandle::new(),
            hovered: false,
            cursor: None,
            columns: 1,
            subscriptions,
        };
        // The first read is synchronous so a picker opens with its list filled.
        if let Some(registry) = panel.registry.clone() {
            let engine = panel.bridge.read(cx).engine().cloned();
            let snap = snapshot(&registry, engine.as_deref(), panel.is_picker());
            panel.apply(snap, cx);
        }
        panel
    }

    /// The compact picker for one model kind (and architectures, when the input names some); `current`
    /// is the name now set on the loader input. `folder`: the input is a `ModelDir<kind>` and takes
    /// model folders only.
    pub fn picker(
        bridge: Entity<EngineBridge>,
        kind: impl Into<String>,
        archs: Vec<String>,
        current: Option<String>,
        folder: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let kind = kind.into();
        let mode = Mode::Picker {
            kind: kind.clone(),
            archs,
            current,
            folder,
        };
        let mut panel = Self::with_mode(bridge, mode, cx);
        panel.kind = Some(kind);
        panel.refilter();
        panel.keep_ring(None);
        panel
    }

    /// The keyboard of a picker stays on `name`, else it is on the file that is set, else on the first.
    fn keep_ring(&mut self, name: Option<String>) {
        let Mode::Picker { current, .. } = &self.mode else {
            return;
        };
        let at = |name: &Option<String>| {
            let is = |ix: &usize| Some(&self.rows[*ix].entry.name) == name.as_ref();
            self.visible.iter().position(is)
        };
        let kept = at(&name);
        self.cursor = Some(kept.or_else(|| at(current)).unwrap_or(0));
        // A list read again under the pointer stays where it was scrolled to.
        if kept.is_none() {
            self.show_ring(ScrollStrategy::Center);
        }
    }

    /// Scrolls the picker to the file the keyboard is on.
    pub(super) fn show_ring(&self, strategy: ScrollStrategy) {
        let line = self.cursor.unwrap_or(0) / self.columns.max(1);
        self.scroll.scroll_to_item(line, strategy);
    }

    /// The fill of the file the keyboard is on, as in every dropdown.
    pub(super) fn ring_fill(&self, ix: usize) -> Option<Hsla> {
        (self.cursor == Some(ix)).then(|| theme::hsla(tk::menu_highlight(false)))
    }

    pub(super) fn is_picker(&self) -> bool {
        matches!(self.mode, Mode::Picker { .. })
    }

    pub(super) fn pick(&mut self, entry: &ModelEntry, cx: &mut Context<Self>) {
        cx.emit(ModelsEvent::Picked(entry.clone()));
        cx.emit(ModelsEvent::Closed);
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
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search models"));
        if self.is_picker() {
            state.update(cx, |s, cx| s.focus(window, cx));
        }
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    let query = state.read(cx).value().to_string();
                    this.searched(&query, cx);
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    /// Re-read the registry and the declared models on a background thread, then show the result.
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        let Some(registry) = self.registry.clone() else {
            return;
        };
        let engine = self.bridge.read(cx).engine().cloned();
        let picker = self.is_picker();
        self.generation += 1;
        let generation = self.generation;
        cx.spawn(async move |this, cx| {
            let snap = cx
                .background_executor()
                .spawn(async move { snapshot(&registry, engine.as_deref(), picker) })
                .await;
            this.update(cx, |panel, cx| {
                if panel.generation == generation {
                    panel.apply(snap, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn apply(&mut self, (rows, declared): Snapshot, cx: &mut Context<Self>) {
        self.pending = rows.iter().filter(|r| r.entry.sha256.is_none()).count();
        self.kinds.clear();
        for row in &rows {
            match self.kinds.iter_mut().find(|(k, _)| *k == row.kind) {
                Some((_, n)) => *n += 1,
                None => self.kinds.push((row.kind.clone(), 1)),
            }
        }
        let ringed = self.cursor.and_then(|c| self.visible.get(c));
        let ringed = ringed.map(|ix| self.rows[*ix].entry.name.clone());
        self.rows = rows;
        self.declared = declared;
        // A kind with nothing installed shows everything, except in a picker: its input would only
        // refuse the other kinds.
        if !self.is_picker()
            && self
                .kind
                .as_ref()
                .is_some_and(|k| !self.kinds.iter().any(|(name, _)| name == k))
        {
            self.kind = None;
        }
        self.refilter();
        self.keep_ring(ringed);
        self.sync_info(cx);
        self.ensure_polling(cx);
        cx.notify();
    }

    /// While files wait for their hash the panel re-reads the registry twice a second. Exactly one
    /// task polls: it reads off the UI thread and stops once every file has its hash.
    fn ensure_polling(&mut self, cx: &mut Context<Self>) {
        if self.pending == 0 || self.polling {
            return;
        }
        self.polling = true;
        let picker = self.is_picker();
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(tk::timing::PREVIEW_MIN_INTERVAL * 2)
                    .await;
                let ticket = this.update(cx, |panel, cx| {
                    panel.generation += 1;
                    (
                        panel.registry.clone(),
                        panel.bridge.read(cx).engine().cloned(),
                        panel.generation,
                    )
                });
                let Ok((Some(registry), engine, generation)) = ticket else {
                    break;
                };
                let snap = cx
                    .background_executor()
                    .spawn(async move { snapshot(&registry, engine.as_deref(), picker) })
                    .await;
                let again = this.update(cx, |panel, cx| {
                    // A reload that started meanwhile is newer: its result wins.
                    if panel.generation == generation {
                        panel.apply(snap, cx);
                    }
                    panel.polling = panel.pending > 0;
                    panel.polling
                });
                if !again.unwrap_or(false) {
                    break;
                }
            }
        })
        .detach();
    }

    pub(super) fn refilter(&mut self) {
        let query = self.query.trim();
        self.visible = (0..self.rows.len())
            .filter(|&i| {
                let row = &self.rows[i];
                let shape = match &self.mode {
                    Mode::Picker {
                        kind,
                        folder,
                        archs,
                        ..
                    } => {
                        let d = &row.entry.detected;
                        let fits = |a: &String| row.entry.fits(&ArchId::new(a)) == Some(true);
                        row.entry.is_folder() == *folder
                            && (archs.is_empty()
                                || archs.iter().any(fits)
                                // Most annotators are never parsed: one whose name and header say nothing is offered.
                                || (kind == "annotator" && d.arch.is_none() && d.subtype.is_none()))
                    }
                    Mode::Browser => true,
                };
                shape
                    && self.kind.as_ref().is_none_or(|k| *k == row.kind)
                    && (query.is_empty()
                        || query.split_whitespace().all(|w| row.search.contains(w)))
            })
            .collect();
    }

    pub(super) fn select(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.selected = Some(path);
        self.sync_info(cx);
        cx.notify();
    }

    /// Give the details pane the selected row as the list knows it now.
    fn sync_info(&mut self, cx: &mut Context<Self>) {
        if self.is_picker() {
            return;
        }
        let Some(row) = self.selected_row().cloned() else {
            return;
        };
        let list = cx.entity().downgrade();
        let info = self
            .info
            .get_or_insert_with(|| cx.new(|cx| InfoPane::new(list, cx)));
        info.update(cx, |info, cx| info.show(row, cx));
    }

    pub fn show_page(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        if page == Page::Storage && self.storage.is_none() {
            let bridge = self.bridge.clone();
            self.storage = Some(cx.new(|cx| StoragePage::new(bridge, cx)));
        }
        cx.notify();
    }

    /// A press on a row: its details take the place of the list.
    pub(super) fn open(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.select(path, cx);
        self.show_page(Page::Details, cx);
    }

    pub(super) fn toggle(&mut self, fold: Fold, cx: &mut Context<Self>) {
        if !self.pressed.remove(&fold) {
            self.pressed.insert(fold);
        }
        cx.notify();
    }

    /// The list as it is now: the groups in order, each under its heading. A search looks in what is
    /// installed and what can be downloaded, and opens every fold.
    pub(super) fn read_lines(&self, cx: &App) -> Vec<Line> {
        let searching = !self.query.trim().is_empty();
        let open =
            |fold: &Fold| searching || self.pressed.contains(fold) == matches!(fold, Fold::Kind(_));
        let mut out = Vec::new();
        let heading = |out: &mut Vec<Line>, fold: Fold, count: usize| {
            let open = open(&fold);
            out.push(Line::Heading { fold, count, open });
            open
        };
        let loaded = self.bridge.read(cx).memory().map_or(0, |m| {
            // Cached results alone also hold memory: the group has their button.
            m.models.len().max(usize::from(m.results.entries > 0))
        });
        let short = [
            (Group::Needed, super::downloads::needed(cx)),
            (Group::Downloads, super::downloads::count(&self.bridge, cx)),
            (Group::Loaded, loaded),
        ];
        for (group, count) in short {
            if count > 0 && !searching && heading(&mut out, Fold::Group(group), count) {
                out.push(Line::Body(group));
            }
        }
        if self.rows.is_empty() {
            out.push(Line::Empty);
        } else if !self.visible.is_empty()
            && heading(&mut out, Fold::Group(Group::Installed), self.visible.len())
        {
            for rows in self
                .visible
                .chunk_by(|a, b| self.rows[*a].kind == self.rows[*b].kind)
            {
                let kind = Fold::Kind(self.rows[rows[0]].kind.clone());
                if heading(&mut out, kind, rows.len()) {
                    out.extend(rows.iter().map(|ix| Line::Model(*ix)));
                }
            }
        }
        let offered = self.offered().len();
        // Without a search the link field is always there.
        if (offered > 0 || !searching) && heading(&mut out, Fold::Group(Group::Available), offered)
        {
            out.push(Line::Body(Group::Available));
        }
        if searching && self.visible.is_empty() && offered == 0 {
            out.push(Line::NoMatch);
        }
        out
    }

    /// Takes the new lines into the list; what did not change keeps its place on screen.
    pub(super) fn sync_lines(&mut self, cx: &App) {
        let lines = self.read_lines(cx);
        if lines == self.lines {
            return;
        }
        let (old, new) = (self.lines.len(), lines.len());
        let same =
            |a: &mut dyn Iterator<Item = (&Line, &Line)>| a.take_while(|(a, b)| a == b).count();
        let head = same(&mut self.lines.iter().zip(&lines));
        let tail =
            same(&mut self.lines.iter().rev().zip(lines.iter().rev())).min(old.min(new) - head);
        // A group that comes in above keeps the lines on screen in place, but a list at its top stays there.
        let top = self.list.logical_scroll_top();
        self.list.splice(head..old - tail, new - head - tail);
        // Downloads that come because a button in the list was pressed: what is under the pointer stays there.
        let started = |lines: &[Line]| lines.contains(&Line::Body(Group::Downloads));
        let pressed = self.hovered && started(&lines) && !started(&self.lines);
        if top.item_ix == 0 && top.offset_in_item <= px(0.) && !pressed {
            self.list.scroll_to(ListOffset::default());
        }
        self.lines = lines;
    }

    pub(super) fn engine(&self, cx: &App) -> Option<Arc<graft_core::LocalEngine>> {
        self.bridge.read(cx).engine().cloned()
    }

    /// The question before `path` goes to the trash.
    pub(super) fn trash(&self, path: &Path) -> Trash {
        Trash::new(path.to_path_buf(), &self.entries())
    }

    fn entries(&self) -> Vec<ModelEntry> {
        self.rows.iter().map(|r| r.entry.clone()).collect()
    }

    /// Whether a file is a model of its own, not a part of a model folder.
    pub(super) fn whole_model(&self, entry: &ModelEntry) -> bool {
        !scan::inside_folder(entry, &self.entries())
    }

    /// "Move to Trash…" on a row: its details, with the question.
    pub(super) fn ask_trash(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let trash = self.trash(&path);
        self.open(path, cx);
        if let Some(info) = &self.info {
            info.update(cx, |info, cx| info.ask(trash, cx));
        }
    }

    /// The model of the details went to the trash: back to the list.
    pub(super) fn gone(&mut self, said: String, cx: &mut Context<Self>) {
        self.selected = None;
        self.notice = Some(said);
        self.show_page(Page::List, cx);
        self.reload(cx);
    }

    /// "Model Info": show one model, by its path or by the name a loader input holds. The filters that
    /// would hide it are cleared; a model that is not installed is said so.
    pub fn show_model(
        &mut self,
        which: &crate::canvas::ModelName,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_page(Page::List, cx);
        let at = self.rows.iter().position(|r| which.is(&r.entry));
        let Some(path) = at.map(|i| self.rows[i].entry.path.clone()) else {
            self.notice = Some(format!("{which} is not in the model folders."));
            return;
        };
        self.notice = None;
        self.kind = None;
        self.query.clear();
        if let Some(search) = self.search.clone() {
            search.update(cx, |s, cx| s.set_value("", window, cx));
        }
        if let Some(get) = super::downloads::get_view() {
            get.update(cx, |g, cx| g.set_query("", cx));
        }
        self.refilter();
        self.pressed.remove(&Fold::Group(Group::Installed));
        if let Some(ix) = at {
            self.pressed.insert(Fold::Kind(self.rows[ix].kind.clone()));
        }
        self.sync_lines(cx);
        if let Some(line) = self
            .lines
            .iter()
            .position(|l| at.map(Line::Model).as_ref() == Some(l))
        {
            self.list.scroll_to_reveal_item(line);
        }
        self.open(path, cx);
    }

    pub(super) fn selected_row(&self) -> Option<&Row> {
        let path = self.selected.as_ref()?;
        self.rows.iter().find(|r| &r.entry.path == path)
    }

    /// The node that loads a model, with the model in it; `None` when no installed node does.
    pub(super) fn loader_request(&self, entry: &ModelEntry, cx: &App) -> Option<LoaderRequest> {
        let specs = self.bridge.read(cx).engine()?.registry();
        LoaderRequest::for_entry(entry, &*specs)
    }

    pub(super) fn add_loader(&mut self, request: Arc<LoaderRequest>, cx: &mut Context<Self>) {
        cx.emit(ModelsEvent::AddLoader(request));
    }

    /// What came of it: the loader is in the workflow, or why not.
    pub fn say(&mut self, text: String, cx: &mut Context<Self>) {
        self.notice = Some(text);
        cx.notify();
    }

    pub(super) fn rescan(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.notice = Some("No engine is attached, so there is nothing to scan.".into());
            cx.notify();
            return;
        };
        if self.scanning {
            return;
        }
        self.scanning = true;
        cx.notify();
        rt::call(
            cx,
            async move { engine.scan_models().await },
            |this, result, cx| {
                this.scanning = false;
                this.notice = Some(match result {
                    Ok(r) => format!(
                        "Rescanned {} files: {} new, {} changed, {} removed.",
                        r.files, r.new, r.changed, r.removed
                    ),
                    Err(e) => format!("Rescan failed: {e}"),
                });
                this.reload(cx);
            },
        );
    }
}

/// The registry's files as rows (sorted by kind, then name) and the declared models not installed. The browser has
/// each file once, a picker once for everything it is.
type Snapshot = (Vec<Row>, Vec<graft_core::DeclaredModelInfo>);

fn snapshot(
    registry: &ModelRegistry,
    engine: Option<&graft_core::LocalEngine>,
    picker: bool,
) -> Snapshot {
    let entries = registry.list(&ModelQuery::default());
    // A model folder no rule recognises, holding a file that one does, is that model: one row, not two.
    let inside = |dir: &std::path::Path| {
        entries
            .iter()
            .any(|e| !e.is_folder() && e.detected.unsupported.is_none() && e.path.starts_with(dir))
    };
    let keep: Vec<_> = entries
        .iter()
        .filter(|e| !(e.is_folder() && e.detected.unsupported.is_some() && inside(&e.path)))
        .cloned()
        .collect();
    let mut rows: Vec<Row> = match picker {
        true => keep
            .iter()
            .flat_map(ModelEntry::roles)
            .map(Row::new)
            .collect(),
        false => keep.into_iter().map(Row::new).collect(),
    };
    rows.sort_by(|a, b| (&a.kind, &a.entry.name).cmp(&(&b.kind, &b.entry.name)));
    let declared = engine
        .map(|e| e.declared_models())
        .unwrap_or_default()
        .into_iter()
        .filter(|d| d.installed.is_none())
        .collect();
    (rows, declared)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::downloads;
    use core::prelude::v1::test;
    use gpui_kit::{VisualTestContext, point, px, size};
    use graft_core::{Residency, Tier};
    use graft_engine::{MemoryState, ResidentModel};
    use serde_json::json;

    fn row(kind: &str, name: &str) -> Row {
        let entry = json!({"path": format!("/models/{name}"), "name": name, "size": 1_000_000, "mtime_ns": 0,
            "sha256": "ab".repeat(32), "format": "safetensors", "detected": {"kind": kind, "rule": "a test"}});
        Row::new(serde_json::from_value(entry).expect("an entry"))
    }

    /// The browser has a file once, a picker once for each architecture two plugins know it as.
    #[test]
    fn a_picker_lists_a_file_under_each_architecture() {
        let dir = std::env::temp_dir().join(format!("graft-picker-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a folder");
        let header = br#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header);
        file.extend_from_slice(&[0; 8]);
        std::fs::write(dir.join("net.safetensors"), file).expect("a file");
        let root = json!({"path": dir});
        let root = serde_json::from_value(root).expect("a root");
        let models = ModelRegistry::open(vec![root], dir.join("index.json")).expect("open");
        let rules = ["xx", "yy"].map(|arch| {
            let spec = json!({"kind": "net", "arch": arch, "tensors": [{"name": "w"}]});
            graft_registry::PluginModelRule {
                plugin: graft_types::PluginName::new(format!("acme.{arch}")),
                spec: serde_json::from_value(spec).expect("a rule"),
            }
        });
        models.set_plugin_rules(rules.to_vec());
        models.scan().expect("scan");
        let archs = |picker: bool| -> Vec<String> {
            let rows = snapshot(&models, None, picker).0;
            let arch = |r: &Row| r.entry.detected.arch.as_ref().map(|a| a.to_string());
            rows.iter().filter_map(arch).collect()
        };
        assert_eq!(archs(false), ["xx"]);
        assert_eq!(archs(true), ["xx", "yy"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn panel(cx: &mut TestAppContext) -> (Entity<EngineBridge>, Entity<ModelsPanel>) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            theme::apply(cx);
            crate::mounts::install(cx);
            let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
            let panel = cx.new(|cx| ModelsPanel::new(bridge.clone(), cx));
            (bridge, panel)
        })
    }

    fn installed(panel: &Entity<ModelsPanel>, cx: &mut TestAppContext) {
        let rows = vec![
            row("checkpoint", "checkpoints/one.safetensors"),
            row("lora", "loras/two.safetensors"),
            row("lora", "loras/three.safetensors"),
        ];
        panel.update(cx, |p, cx| {
            p.apply((rows, Vec::new()), cx);
            for kind in ["checkpoint", "lora"] {
                p.toggle(Fold::Kind(kind.into()), cx);
            }
        });
    }

    /// The list in words: "v Installed 3", "> LoRA 2", the file names, the bodies.
    fn lines(panel: &Entity<ModelsPanel>, cx: &mut TestAppContext) -> Vec<String> {
        panel.update(cx, |p, cx| {
            p.sync_lines(cx);
            assert_eq!(p.list.item_count(), p.lines.len());
            let word = |l: &Line| match l {
                Line::Heading { fold, count, open } => {
                    let title = match fold {
                        Fold::Group(g) => g.title().to_owned(),
                        Fold::Kind(k) => k.clone(),
                    };
                    format!("{} {title} {count}", if *open { "v" } else { ">" })
                }
                Line::Model(ix) => p.rows[*ix].leaf.clone(),
                other => format!("{other:?}"),
            };
            // How many models there are to download is not this test's business.
            let lines = p.lines.iter().map(word);
            lines
                .map(|l| match l.strip_prefix("v Available to download") {
                    Some(_) => "v Available to download".to_owned(),
                    None => l,
                })
                .collect()
        })
    }

    const END: [&str; 2] = ["v Available to download", "Body(Available)"];

    /// Arrows move the ring while the search keeps the keyboard, Return takes the file, a new look at the disk keeps the place.
    #[gpui_kit::test]
    fn a_picker_works_with_the_keyboard(cx: &mut TestAppContext) {
        let (bridge, _) = panel(cx);
        let files = || {
            ["a", "b", "c", "d"]
                .map(|n| row("vae", &format!("{n}.safetensors")))
                .to_vec()
        };
        let index = std::env::temp_dir().join(format!("graft-keys-{}.json", std::process::id()));
        let models = ModelRegistry::open(Vec::new(), index).expect("open");
        let (picker, cx) = cx.add_window_view(|_, cx| {
            let set = Some("b.safetensors".to_owned());
            let mut p = ModelsPanel::picker(bridge, "vae", Vec::new(), set, false, cx);
            p.registry = Some(Arc::new(models));
            p.apply((files(), Vec::new()), cx);
            p
        });
        let taken = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let seen = taken.clone();
        cx.update(|_, cx| {
            cx.subscribe(&picker, move |_, event: &ModelsEvent, _| {
                if let ModelsEvent::Picked(entry) = event {
                    seen.borrow_mut().push(entry.name.clone());
                }
            })
            .detach();
        });
        cx.run_until_parked();
        cx.simulate_keystrokes("enter down");
        picker.update(cx, |p, cx| {
            let mut more = files();
            more.insert(0, row("vae", "0.safetensors"));
            p.apply((more, Vec::new()), cx);
        });
        cx.simulate_keystrokes("enter down down down enter");
        cx.simulate_input("a.s");
        cx.simulate_keystrokes("enter");
        let taken = taken.borrow().clone();
        let names: Vec<&str> = taken.iter().map(|n| &n[..1]).collect();
        assert_eq!(names, ["b", "c", "d", "a"]);
    }

    /// Issue #150: a text encoder input lists the files of its family, and nothing else when there is none.
    #[gpui_kit::test]
    fn a_picker_lists_only_what_its_input_takes(cx: &mut TestAppContext) {
        let (bridge, _) = panel(cx);
        let encoder = |name: &str, subtype: &str| {
            let mut row = row("text_encoder", name);
            row.entry.detected.subtype = Some(subtype.to_owned());
            row
        };
        let files = || {
            vec![
                encoder("clip_l.safetensors", "clip_l"),
                encoder("t5xxl.safetensors", "t5xxl"),
                encoder("qwen_3_4b.safetensors", "qwen3_4b"),
                row("lora", "two.safetensors"),
            ]
        };
        let mut shown = |kind: &str, archs: &[&str], rows: Vec<Row>| {
            let archs = archs.iter().map(|a| a.to_string()).collect();
            let picker =
                cx.new(|cx| ModelsPanel::picker(bridge.clone(), kind, archs, None, false, cx));
            picker.update(cx, |p, cx| {
                p.apply((rows, Vec::new()), cx);
                let name = |&ix: &usize| p.rows[ix].leaf.to_string();
                p.visible.iter().map(name).collect::<Vec<_>>()
            })
        };
        let annotator = |name: &str, subtype: Option<&str>| {
            let mut row = row("annotator", name);
            row.entry.detected.subtype = subtype.map(str::to_owned);
            row
        };
        let annotators = vec![
            annotator("hed.pth", Some("hed")),
            annotator("mlsd.pth", Some("mlsd")),
            annotator("mine.pth", None),
        ];
        assert_eq!(
            shown("annotator", &["mlsd"], annotators),
            ["mlsd.pth", "mine.pth"],
            "an annotator nobody can name may be the right one"
        );
        assert!(shown("text_encoder", &["qwen3vl_8b"], files()).is_empty());
        assert_eq!(
            shown("text_encoder", &["qwen3_4b", "qwen3_8b"], files()),
            ["qwen_3_4b.safetensors"]
        );
        let lora = vec![row("lora", "two.safetensors")];
        assert!(
            shown("text_encoder", &[], lora).is_empty(),
            "other kinds are never offered"
        );
    }

    #[gpui_kit::test]
    fn a_fresh_start_says_where_models_go_and_offers_some(cx: &mut TestAppContext) {
        let (_bridge, panel) = panel(cx);
        assert_eq!(lines(&panel, cx), ["Empty", END[0], END[1]]);
    }

    #[gpui_kit::test]
    fn the_groups_come_in_order_and_only_with_something_in_them(cx: &mut TestAppContext) {
        let (bridge, panel) = panel(cx);
        installed(&panel, cx);
        let files = [
            "v Installed 3",
            "v checkpoint 1",
            "one.safetensors",
            "v lora 2",
            "two.safetensors",
            "three.safetensors",
        ];
        assert_eq!(lines(&panel, cx), [&files[..], &END].concat());

        bridge.update(cx, |b, cx| {
            let model = ResidentModel {
                env: "e".into(),
                key: "k".into(),
                label: "checkpoints/one.safetensors".into(),
                arch: None,
                tier: Tier::Gpu,
                bytes: 1,
                in_use: false,
                residency: Residency::Auto,
            };
            let state = MemoryState {
                models: vec![model],
                ..Default::default()
            };
            b.set_memory(state, cx)
        });
        cx.update(|cx| downloads::need(&["base.safetensors", "vae.safetensors"], cx));
        let top = [
            "v Needed by this workflow 2",
            "Body(Needed)",
            "v Loaded now 1",
            "Body(Loaded)",
        ];
        assert_eq!(lines(&panel, cx), [&top[..], &files, &END].concat());
        let first = panel.read_with(cx, |p, _| p.list.logical_scroll_top().item_ix);
        assert_eq!(first, 0, "the new groups are in view");
        let status = cx.read(|cx| downloads::status(bridge.read(cx), cx));
        assert_eq!((status.missing, status.percent), (2, None));

        cx.update(|cx| downloads::need(&[], cx));
        assert_eq!(lines(&panel, cx)[0], "v Loaded now 1", "installed: it goes");
    }

    #[gpui_kit::test]
    fn a_search_looks_under_the_folds(cx: &mut TestAppContext) {
        let (_bridge, panel) = panel(cx);
        installed(&panel, cx);
        panel.update(cx, |p, cx| p.toggle(Fold::Kind("lora".into()), cx));
        assert!(lines(&panel, cx).contains(&"> lora 2".to_owned()));
        assert!(!lines(&panel, cx).contains(&"two.safetensors".to_owned()));
        let search = |text: &str, cx: &mut TestAppContext| {
            panel.update(cx, |p, cx| {
                p.query = text.to_owned();
                p.refilter();
                let get = downloads::get_view().expect("installed with the app");
                get.update(cx, |g, cx| g.set_query(text, cx));
            });
            lines(&panel, cx)
        };
        assert_eq!(
            search("two", cx),
            ["v Installed 1", "v lora 1", "two.safetensors"]
        );
        assert_eq!(search("nothing has this name", cx), ["NoMatch"]);
    }

    #[gpui_kit::test]
    fn the_details_take_the_place_of_the_list_and_escape_leads_back(cx: &mut TestAppContext) {
        let (_bridge, panel) = panel(cx);
        installed(&panel, cx);
        panel.update(cx, |p, cx| {
            p.open(PathBuf::from("/models/loras/two.safetensors"), cx);
            assert_eq!(p.page, Page::Details);
            assert_eq!(
                p.selected_row().map(|r| r.leaf.as_str()),
                Some("two.safetensors")
            );
            p.show_page(Page::List, cx);
            p.ask_trash(PathBuf::from("/models/loras/two.safetensors"), cx);
            assert_eq!(p.page, Page::Details, "the question is in the details");
            p.gone("Moved two.safetensors to the trash.".into(), cx);
            assert_eq!((p.page, p.selected.is_none()), (Page::List, true));
        });
    }

    /// The pickers of a model and of a LoRA (as a list and as a grid): the wheel and the keys reach the last file.
    #[gpui_kit::test]
    fn the_last_file_of_a_long_picker_is_reached(cx: &mut TestAppContext) {
        let (bridge, _) = panel(cx);
        let index = std::env::temp_dir().join(format!("graft-reach-{}.json", std::process::id()));
        let registry = Arc::new(ModelRegistry::open(Vec::new(), index).expect("open"));
        for kind in ["checkpoint", "lora"] {
            let registry = registry.clone();
            let rows = || (0..200).map(|i| row(kind, &format!("file {i:03}.safetensors")));
            let picked = std::rc::Rc::new(std::cell::RefCell::new(None));
            let heard = picked.clone();
            let mut made = None;
            let given = bridge.clone();
            let (_, cx) = cx.add_window_view(|window, cx| {
                let current = Some("file 100.safetensors".to_owned());
                let picker =
                    cx.new(|cx| ModelsPanel::picker(given, kind, Vec::new(), current, false, cx));
                picker.update(cx, |p, cx| {
                    p.registry = Some(registry);
                    p.apply((rows().collect(), Vec::new()), cx)
                });
                cx.subscribe(&picker, move |_, _, e: &ModelsEvent, _| {
                    if let ModelsEvent::Picked(entry) = e {
                        *heard.borrow_mut() = Some(entry.name.clone());
                    }
                })
                .detach();
                made = Some(picker.clone());
                gpui_kit::component::Root::new(picker, window, cx)
            });
            let picker = made.expect("a picker");
            cx.simulate_resize(size(px(520.0), px(480.0)));
            // Opened in a window of this size.
            picker.update(cx, |p, _| p.keep_ring(None));
            let grids: &[bool] = if kind == "lora" {
                &[false, true]
            } else {
                &[false]
            };
            for grid in grids {
                cx.update(|_, cx| crate::models::picker::lora::set_grid(*grid, cx));
                let settle = |cx: &mut VisualTestContext| {
                    for _ in 0..3 {
                        cx.update(|window, _| window.refresh());
                        cx.run_until_parked();
                    }
                };
                settle(cx);
                assert_eq!(
                    picker.read_with(cx, |p, _| p.cursor),
                    Some(100),
                    "on the one in use"
                );
                assert!(cx.debug_bounds("pick-file-100").is_some(), "{kind} {grid}");
                for _ in 0..800 {
                    cx.simulate_event(gpui_kit::ScrollEvent {
                        position: point(px(200.0), px(300.0)),
                        delta: gpui_kit::ScrollDelta::Lines(point(0.0, -3.0)),
                        ..Default::default()
                    });
                }
                settle(cx);
                assert!(
                    cx.debug_bounds("pick-file-199").is_some(),
                    "{kind} {grid}, wheel"
                );
                cx.simulate_keystrokes("home");
                settle(cx);
                assert!(cx.debug_bounds("pick-file-0").is_some());
                cx.simulate_keystrokes("end enter");
                settle(cx);
                assert!(cx.debug_bounds("pick-file-199").is_some());
                assert_eq!(picked.take().as_deref(), Some("file 199.safetensors"));
                cx.simulate_keystrokes("home");
                let down = "down ".repeat(if *grid { 70 } else { 199 });
                cx.simulate_keystrokes(down.trim());
                settle(cx);
                let line = picker.read_with(cx, |p, _| {
                    (p.cursor.unwrap_or(0) / p.columns, 199 / p.columns)
                });
                assert_eq!(line.0, line.1);
                picker.update(cx, |p, _| p.keep_ring(None));
            }
        }
    }
}
