//! The Models panel: state, reloading from the registry, filters and the engine calls (rescan).

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_registry::{ModelQuery, ModelRegistry};
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

use super::info::InfoPane;
use super::loader::LoaderRequest;
use super::manage::StoragePage;
use super::picker::PickedModel;
use super::view::Row;
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::panels::PanelKind;
use crate::rt;

/// What the panel asks the rest of the app to do.
#[derive(Clone, Debug)]
pub enum ModelsEvent {
    /// "Add loader" (or a row dropped on the canvas): add this loader node to the open graph.
    AddLoader(Arc<LoaderRequest>),
    /// Picker mode: the user chose this file for the loader input.
    Picked(graft_registry::ModelEntry),
    /// "Download" on a model a plugin declares (plugin name, model id).
    Download { plugin: String, model: String },
    /// Picker mode: "Model Info" on a file opens the Models window on it.
    Info(PathBuf),
    /// The dialog or popover asks to be closed (Escape, the close button, a pick).
    Closed,
}

/// How the panel is used: the full browser (dock or dialog) or the compact picker popover that
/// loader nodes open for one model kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Mode {
    Browser,
    /// `arch`: the input takes only files of this architecture (a FLUX CLIP-L slot lists `clip_l` files).
    Picker {
        kind: String,
        arch: Option<String>,
        current: Option<String>,
        folder: bool,
    },
}

/// The pages of the Models window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    /// The model list and the details of the selected one.
    #[default]
    Models,
    /// Disk use, duplicates and model folders.
    Storage,
}

impl Page {
    pub const ALL: [Page; 2] = [Page::Models, Page::Storage];

    pub fn label(self) -> &'static str {
        match self {
            Page::Models => "All Models",
            Page::Storage => "Storage",
        }
    }
}

pub struct ModelsPanel {
    pub(super) focus: FocusHandle,
    pub(super) mode: Mode,
    /// Take keyboard focus on the next render (the dialog opened; its element is not built yet).
    pub(super) focus_pending: bool,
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
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<ModelsEvent> for ModelsPanel {}
impl EventEmitter<PanelEvent> for ModelsPanel {}

impl ModelsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let registry = bridge.read(cx).engine().map(|e| e.models());
        let subscriptions = vec![
            cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
                if matches!(*event.0, EngineEvent::ModelsChanged) {
                    this.reload(cx);
                }
            }),
            // A model picked in a loader is the one the window shows.
            cx.observe_global::<PickedModel>(|this, cx| {
                if let Some(path) = cx.global::<PickedModel>().path.clone()
                    && !this.is_picker()
                {
                    this.select(path, cx);
                }
            }),
        ];
        let mut panel = Self {
            focus: cx.focus_handle(),
            mode: Mode::Browser,
            focus_pending: false,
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
            page: Page::Models,
            info: None,
            storage: None,
            pending: 0,
            polling: false,
            generation: 0,
            scanning: false,
            notice: None,
            scroll: UniformListScrollHandle::new(),
            subscriptions,
        };
        // The first read is synchronous so a picker opens with its list filled.
        if let Some(registry) = panel.registry.clone() {
            let engine = panel.bridge.read(cx).engine().cloned();
            panel.apply(snapshot(&registry, engine.as_deref()), cx);
        }
        panel
    }

    /// The compact picker for one model kind (and architecture, when the input names one); `current`
    /// is the name now set on the loader input. `folder`: the input is a `ModelDir<kind>` and takes
    /// model folders only.
    pub fn picker(
        bridge: Entity<EngineBridge>,
        kind: impl Into<String>,
        arch: Option<String>,
        current: Option<String>,
        folder: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut panel = Self::new(bridge, cx);
        let kind = kind.into();
        panel.kind = Some(kind.clone());
        panel.mode = Mode::Picker {
            kind,
            arch,
            current,
            folder,
        };
        panel.refilter();
        panel
    }

    /// Ask for keyboard focus once the panel has been drawn (so Escape reaches it).
    pub fn request_focus(&mut self, cx: &mut Context<Self>) {
        self.focus_pending = true;
        // The details pane starts with a model rather than empty.
        if self.selected_row().is_none()
            && let Some(first) = self.visible.first()
        {
            self.select(self.rows[*first].entry.path.clone(), cx);
        }
        cx.notify();
    }

    pub(super) fn is_picker(&self) -> bool {
        matches!(self.mode, Mode::Picker { .. })
    }

    pub(super) fn pick(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        if let Some(row) = self.rows.iter().find(|r| r.entry.path == path) {
            cx.emit(ModelsEvent::Picked(row.entry.clone()));
            cx.emit(ModelsEvent::Closed);
        }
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
                    this.query = state.read(cx).value().to_string().to_lowercase();
                    this.refilter();
                    cx.notify();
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
        self.generation += 1;
        let generation = self.generation;
        cx.spawn(async move |this, cx| {
            let snap = cx
                .background_executor()
                .spawn(async move { snapshot(&registry, engine.as_deref()) })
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
        self.rows = rows;
        self.declared = declared;
        // A kind with nothing installed shows everything, except in a picker that can offer a
        // download of that kind: other kinds would only be refused by the input.
        let offered = matches!(self.mode, Mode::Picker { .. })
            && self
                .declared
                .iter()
                .any(|d| Some(d.model.kind.as_str()) == self.kind.as_deref());
        if !offered
            && self
                .kind
                .as_ref()
                .is_some_and(|k| !self.kinds.iter().any(|(name, _)| name == k))
        {
            self.kind = None;
        }
        self.refilter();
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
                    .spawn(async move { snapshot(&registry, engine.as_deref()) })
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
                    Mode::Picker { folder, arch, .. } => {
                        row.entry.is_folder() == *folder
                            && arch
                                .as_deref()
                                .is_none_or(|a| fits_arch(&row.entry.detected, a))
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

    pub(super) fn set_kind(&mut self, kind: Option<String>, cx: &mut Context<Self>) {
        self.kind = kind;
        self.refilter();
        cx.notify();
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

    /// Whether the details pane shows beside the list.
    pub fn has_details(&self) -> bool {
        self.page == Page::Models
            && !self.is_picker()
            && self.info.is_some()
            && !self.rows.is_empty()
    }

    pub fn page(&self) -> Page {
        self.page
    }

    pub fn show_page(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        if page == Page::Storage && self.storage.is_none() {
            let bridge = self.bridge.clone();
            self.storage = Some(cx.new(|cx| StoragePage::new(bridge, cx)));
        }
        cx.notify();
    }

    /// "Model Info": show one model, by its path or by the name a loader input holds. The filters that
    /// would hide it are cleared; a model that is not installed is said so.
    pub fn show_model(
        &mut self,
        which: &crate::canvas::ModelName,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_page(Page::Models, cx);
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
        self.refilter();
        if let Some(line) = self.visible.iter().position(|i| Some(*i) == at) {
            self.scroll.scroll_to_item(line, ScrollStrategy::Center);
        }
        self.select(path, cx);
    }

    pub(super) fn selected_row(&self) -> Option<&Row> {
        let path = self.selected.as_ref()?;
        self.rows.iter().find(|r| &r.entry.path == path)
    }

    pub(super) fn add_loader(&mut self, request: Arc<LoaderRequest>, cx: &mut Context<Self>) {
        self.notice = Some(format!("Asked the graph to add: {}", request.model.name));
        cx.emit(ModelsEvent::AddLoader(request));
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

/// Whether a detected file is of the architecture an input asks for: its arch, or a family inside it
/// (`flux1.dev` for `flux1`), or for text encoders the variant the detection names (`clip_l`, `t5xxl`).
fn fits_arch(d: &graft_registry::Detected, arch: &str) -> bool {
    d.arch
        .as_ref()
        .is_some_and(|a| a.is_within(&graft_types::ArchId::new(arch)))
        || d.subtype.as_deref() == Some(arch)
}

/// The registry's files as rows (sorted by kind, then name) and the declared models not installed.
type Snapshot = (Vec<Row>, Vec<graft_core::DeclaredModelInfo>);

fn snapshot(registry: &ModelRegistry, engine: Option<&graft_core::LocalEngine>) -> Snapshot {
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
    let mut rows: Vec<Row> = keep.into_iter().map(Row::new).collect();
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
