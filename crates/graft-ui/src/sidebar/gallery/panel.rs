//! The gallery's state: the entries, the filter and the selection, and what the buttons do.

use gpui_kit::component::dock::{BasePanel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{OutputKind, RunEvent};
use std::path::PathBuf;

use super::scan::{self, Entry, Kind};
use crate::bridge::{BridgeEvent, EngineBridge, Severity};

/// The persisted panel name; never change it.
pub const NAME: &str = "graft.sidebar.gallery";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    All,
    Only(Kind),
}

pub struct GalleryPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    dir: Option<PathBuf>,
    /// Newest first.
    pub(super) entries: Vec<Entry>,
    next_id: u64,
    pub(super) filter: Filter,
    pub(super) query: String,
    pub(super) search: Option<Entity<InputState>>,
    pub(super) selected: Option<u64>,
    /// Delete was clicked once for this entry; a second click deletes.
    pub(super) confirm_delete: Option<u64>,
    confirm_generation: u64,
    pub(super) scanning: bool,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for GalleryPanel {}

impl GalleryPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let dir = outputs_dir(&bridge, cx);
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
            this.on_engine_event(&event.0, cx)
        });
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            dir,
            entries: Vec::new(),
            next_id: 1,
            filter: Filter::All,
            query: String::new(),
            search: None,
            selected: None,
            confirm_delete: None,
            confirm_generation: 0,
            scanning: false,
            subscriptions: vec![subscription],
        };
        panel.rescan(cx);
        panel
    }

    /// Read the outputs folder again (off the UI thread) and replace the list.
    pub(super) fn rescan(&mut self, cx: &mut Context<Self>) {
        let Some(dir) = self.dir.clone() else { return };
        self.scanning = true;
        let first = self.next_id;
        self.next_id += scan::LIMIT as u64;
        cx.spawn(async move |this, cx| {
            let entries = cx
                .background_executor()
                .spawn(async move {
                    scan::scan(&dir)
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, p)| scan::load(first + i as u64, p))
                        .collect::<Vec<_>>()
                })
                .await;
            this.update(cx, |panel, cx| {
                panel.scanning = false;
                // Outputs announced while the scan ran stay in front.
                let fresh: Vec<Entry> = panel
                    .entries
                    .drain(..)
                    .filter(|e| !entries.iter().any(|n| n.path == e.path))
                    .collect();
                panel.entries = fresh.into_iter().chain(entries).collect();
                panel.entries.truncate(scan::LIMIT);
                if panel
                    .selected
                    .is_some_and(|id| !panel.entries.iter().any(|e| e.id == id))
                {
                    panel.selected = None;
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn on_engine_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        if self.dir.is_none() {
            self.dir = outputs_dir(&self.bridge, cx);
            if self.dir.is_some() {
                self.rescan(cx);
            }
        }
        let EngineEvent::Run { run } = event else {
            return;
        };
        let (RunEvent::NodeOutputs { outputs, .. } | RunEvent::JobFinished { outputs, .. }) = run
        else {
            return;
        };
        for record in outputs.iter().filter(|r| r.kind == OutputKind::Saved) {
            self.add_front(record.path.clone(), cx);
        }
    }

    /// A new output: load it and put it first (an entry for the same file is replaced).
    fn add_front(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if Kind::of(&path).is_none() {
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        cx.spawn(async move |this, cx| {
            let Some(entry) = cx
                .background_executor()
                .spawn(async move { scan::load(id, path) })
                .await
            else {
                return;
            };
            this.update(cx, |panel, cx| {
                if let Some(at) = panel.entries.iter().position(|e| e.path == entry.path) {
                    let old = panel.entries.remove(at);
                    if panel.selected == Some(old.id) {
                        panel.selected = Some(entry.id);
                    }
                }
                panel.entries.insert(0, entry);
                panel.entries.truncate(scan::LIMIT);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The entries the filter and the search let through, newest first.
    pub(super) fn visible(&self) -> impl Iterator<Item = &Entry> {
        let words: Vec<&str> = self.query.split_whitespace().collect();
        self.entries.iter().filter(move |e| {
            (self.filter == Filter::All || self.filter == Filter::Only(e.kind))
                && words.iter().all(|w| e.key.contains(w))
        })
    }

    pub(super) fn count(&self, kind: Kind) -> usize {
        self.entries.iter().filter(|e| e.kind == kind).count()
    }

    pub(super) fn entry(&self, id: u64) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    pub(super) fn set_filter(&mut self, filter: Filter, cx: &mut Context<Self>) {
        self.filter = filter;
        cx.notify();
    }

    pub(super) fn select(&mut self, id: u64, cx: &mut Context<Self>) {
        self.selected = Some(id);
        if self.confirm_delete != Some(id) {
            self.confirm_delete = None;
        }
        cx.notify();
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
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search outputs"));
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, state, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::Change) {
                    this.query = state.read(cx).value().to_string().to_lowercase();
                    cx.notify();
                }
            },
        ));
        self.search = Some(state.clone());
        state
    }

    fn note(&self, severity: Severity, text: String, cx: &mut Context<Self>) {
        self.bridge
            .update(cx, |b, cx| b.note(severity, "gallery", text, cx));
    }

    /// Open with the system app.
    pub(super) fn open(&mut self, id: u64, cx: &mut Context<Self>) {
        let Some(entry) = self.entry(id) else { return };
        // An absolute path, so a file name is never read as an option by the opener; the plain form,
        // since the Windows shell does not open a `\\?\C:\…` path.
        match graft_types::fs_util::canonicalize(&entry.path) {
            Ok(path) => cx.open_with_system(&path),
            Err(e) => {
                let text = format!("Cannot open {}: {e}", entry.name);
                self.note(Severity::Error, text, cx);
            }
        }
    }

    /// The file manager at the output, selected where the platform can.
    pub(super) fn reveal(&mut self, id: u64, cx: &mut Context<Self>) {
        let Some(entry) = self.entry(id) else { return };
        match graft_types::fs_util::canonicalize(&entry.path) {
            Ok(path) => cx.reveal_path(&path),
            Err(e) => {
                let text = format!("Cannot show {}: {e}", entry.name);
                self.note(Severity::Error, text, cx);
            }
        }
    }

    /// The first click arms Delete for a few seconds; the second deletes the file and its manifest.
    pub(super) fn delete(&mut self, id: u64, cx: &mut Context<Self>) {
        if self.confirm_delete != Some(id) {
            self.confirm_delete = Some(id);
            self.confirm_generation += 1;
            let generation = self.confirm_generation;
            cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(graft_tokens::timing::TOAST)
                    .await;
                this.update(cx, |panel, cx| {
                    if panel.confirm_generation == generation {
                        panel.confirm_delete = None;
                        cx.notify();
                    }
                })
                .ok();
            })
            .detach();
            cx.notify();
            return;
        }
        self.confirm_delete = None;
        let Some(at) = self.entries.iter().position(|e| e.id == id) else {
            return;
        };
        let (path, name) = (self.entries[at].path.clone(), self.entries[at].name.clone());
        let gone = |r: std::io::Result<()>| {
            r.or_else(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Ok(())
                } else {
                    Err(e)
                }
            })
        };
        match gone(std::fs::remove_file(&path)) {
            Ok(()) => {
                if let Err(e) = gone(std::fs::remove_file(scan::sidecar_of(&path))) {
                    self.note(
                        Severity::Warn,
                        format!("Deleted {name}, but not its manifest: {e}"),
                        cx,
                    );
                } else {
                    self.note(Severity::Info, format!("Deleted {name}"), cx);
                }
                self.entries.remove(at);
                // The next entry takes the selection, so a run of deletes stays on the list.
                self.selected = self
                    .entries
                    .get(at)
                    .or_else(|| at.checked_sub(1).and_then(|i| self.entries.get(i)))
                    .map(|e| e.id);
            }
            Err(e) => self.note(Severity::Error, format!("Could not delete {name}: {e}"), cx),
        }
        cx.notify();
    }
}

fn outputs_dir(bridge: &Entity<EngineBridge>, cx: &App) -> Option<PathBuf> {
    bridge
        .read(cx)
        .engine()
        .map(|e| e.config.outputs_dir.clone())
}

impl Focusable for GalleryPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for GalleryPanel {
    fn panel_name(&self) -> &'static str {
        NAME
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl gpui_kit::component::dock::Panel for GalleryPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some("Gallery".into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        "Gallery"
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }
}
