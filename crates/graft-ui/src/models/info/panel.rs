//! Model Info state: the model list, the selection, the loaded sidecar info, the editors, saving and
//! the Civitai lookup (both off the UI thread).

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState, TextareaState};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_registry::sidecar::{self, ModelDefaults, ModelInfo, UserEdits};
use graft_registry::{ModelQuery, ModelRegistry};
use std::{path::PathBuf, sync::Arc};

use crate::bridge::{BridgeEvent, EngineBridge};
use crate::models::picker::PickedModel;
use crate::models::view::Row;

/// The text fields of the edit section, made on first render (they need a window).
pub(super) struct Editors {
    pub notes: Entity<TextareaState>,
    pub words: Entity<InputState>,
    pub sampler: Entity<InputState>,
    pub scheduler: Entity<InputState>,
    pub steps: Entity<InputState>,
    pub cfg: Entity<InputState>,
    pub shift: Entity<InputState>,
}

pub struct ModelInfoPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    registry: Option<Arc<ModelRegistry>>,
    pub(super) rows: Vec<Row>,
    /// Indices into `rows` that match the search.
    pub(super) visible: Vec<usize>,
    query: String,
    pub(super) search: Option<Entity<InputState>>,
    pub(super) selected: Option<PathBuf>,
    /// The info of `selected` once read.
    pub(super) info: Option<ModelInfo>,
    pub(super) editors: Option<Editors>,
    /// The editors show stale values: refill them on the next render.
    fill_pending: bool,
    /// "Saving" or "Looking up" while a background job runs.
    pub(super) busy: Option<&'static str>,
    pub(super) notice: Option<String>,
    generation: u64,
    pub(super) scroll: UniformListScrollHandle,
    subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for ModelInfoPanel {}

impl ModelInfoPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let registry = bridge.read(cx).engine().map(|e| e.models());
        let subscriptions = vec![
            cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
                if matches!(*event.0, EngineEvent::ModelsChanged) {
                    this.reload(cx);
                }
            }),
            // A model picked in a loader is the one to show.
            cx.observe_global::<PickedModel>(|this, cx| {
                if let Some(path) = cx.global::<PickedModel>().path.clone() {
                    this.reload(cx);
                    this.select(path, cx);
                }
            }),
        ];
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            registry,
            rows: Vec::new(),
            visible: Vec::new(),
            query: String::new(),
            search: None,
            selected: None,
            info: None,
            editors: None,
            fill_pending: false,
            busy: None,
            notice: None,
            generation: 0,
            scroll: UniformListScrollHandle::new(),
            subscriptions,
        };
        panel.reload(cx);
        panel
    }

    /// Re-reads the registry's files (sorted by kind, then name); model folders no rule knows stay out.
    pub(super) fn reload(&mut self, cx: &mut Context<Self>) {
        if self.registry.is_none() {
            self.registry = self.bridge.read(cx).engine().map(|e| e.models());
        }
        let Some(registry) = &self.registry else {
            return;
        };
        let mut rows: Vec<Row> = registry
            .list(&ModelQuery::default())
            .into_iter()
            .filter(|e| !(e.is_folder() && e.detected.unsupported.is_some()))
            .map(Row::new)
            .collect();
        rows.sort_by(|a, b| (&a.kind, &a.entry.name).cmp(&(&b.kind, &b.entry.name)));
        self.rows = rows;
        self.refilter();
        cx.notify();
    }

    fn refilter(&mut self) {
        let query = self.query.trim();
        self.visible = (0..self.rows.len())
            .filter(|&i| {
                query.is_empty()
                    || query
                        .split_whitespace()
                        .all(|w| self.rows[i].search.contains(w))
            })
            .collect();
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

    /// The editors, made once; filled from the loaded info whenever it changed.
    pub(super) fn editors(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.editors.is_none() {
            let field = |hint: &'static str, window: &mut Window, cx: &mut Context<Self>| {
                cx.new(|cx| InputState::new(window, cx).placeholder(hint))
            };
            self.editors = Some(Editors {
                notes: cx.new(|cx| TextareaState::new(window, cx)),
                words: field("trigger words, comma separated", window, cx),
                sampler: field("euler", window, cx),
                scheduler: field("normal", window, cx),
                steps: field("28", window, cx),
                cfg: field("6.0", window, cx),
                shift: field("3.0", window, cx),
            });
            self.fill_pending = true;
        }
        if !self.fill_pending {
            return;
        }
        self.fill_pending = false;
        let (Some(e), info) = (&self.editors, self.info.clone().unwrap_or_default()) else {
            return;
        };
        let d = &info.defaults;
        let num = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
        e.notes
            .update(cx, |s, cx| s.set_value(info.notes.clone(), window, cx));
        e.words.update(cx, |s, cx| {
            s.set_value(info.user_words.join(", "), window, cx)
        });
        e.sampler.update(cx, |s, cx| {
            s.set_value(d.sampler.clone().unwrap_or_default(), window, cx)
        });
        e.scheduler.update(cx, |s, cx| {
            s.set_value(d.scheduler.clone().unwrap_or_default(), window, cx)
        });
        e.steps.update(cx, |s, cx| {
            s.set_value(
                d.steps.map(|x| x.to_string()).unwrap_or_default(),
                window,
                cx,
            )
        });
        e.cfg
            .update(cx, |s, cx| s.set_value(num(d.cfg), window, cx));
        e.shift
            .update(cx, |s, cx| s.set_value(num(d.shift), window, cx));
    }

    pub(super) fn select(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.selected.as_ref() == Some(&path) && self.info.is_some() {
            return;
        }
        self.selected = Some(path);
        self.notice = None;
        self.load_info(cx);
    }

    pub(super) fn selected_row(&self) -> Option<&Row> {
        let path = self.selected.as_ref()?;
        self.rows.iter().find(|r| &r.entry.path == path)
    }

    /// Reads the selected model's sidecars and header off the UI thread.
    fn load_info(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        self.generation += 1;
        let generation = self.generation;
        self.info = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let info = cx
                .background_executor()
                .spawn(async move { sidecar::read(&path) })
                .await;
            this.update(cx, |p, cx| {
                if p.generation == generation {
                    p.info = Some(info);
                    p.fill_pending = true;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    /// The edits as typed; an error names the field that does not parse.
    fn edits(&self, cx: &App) -> Result<UserEdits, String> {
        let Some(e) = &self.editors else {
            return Err("nothing to save yet".into());
        };
        let text = |s: &Entity<InputState>| s.read(cx).value().trim().to_owned();
        let opt = |s: &Entity<InputState>| Some(text(s)).filter(|t| !t.is_empty());
        let float = |s: &Entity<InputState>, what: &str| -> Result<Option<f64>, String> {
            opt(s)
                .map(|t| {
                    t.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or(format!("{what} must be a number"))
                })
                .transpose()
        };
        let steps = opt(&e.steps)
            .map(|t| {
                t.parse::<u32>()
                    .ok()
                    .filter(|&s| (1..=10_000).contains(&s))
                    .ok_or("Steps must be a whole number from 1 to 10000".to_owned())
            })
            .transpose()?;
        Ok(UserEdits {
            notes: e.notes.read(cx).value().to_string(),
            trigger_words: sidecar::split_words(&text(&e.words)),
            defaults: ModelDefaults {
                sampler: opt(&e.sampler),
                scheduler: opt(&e.scheduler),
                steps,
                cfg: float(&e.cfg, "CFG")?,
                shift: float(&e.shift, "Shift")?,
            },
        })
    }

    pub(super) fn save(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.selected.clone() else {
            return;
        };
        let edits = match self.edits(cx) {
            Ok(e) => e,
            Err(e) => {
                self.notice = Some(e);
                cx.notify();
                return;
            }
        };
        self.busy = Some("Saving");
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { sidecar::save_user(&path, &edits) })
                .await;
            this.update(cx, |p, cx| {
                p.busy = None;
                p.notice = Some(match result {
                    Ok(file) => format!(
                        "Saved to {}",
                        file.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default()
                    ),
                    Err(e) => format!("Not saved: {e}"),
                });
                p.load_info(cx);
            })
            .ok();
        })
        .detach();
    }

    /// Sends the selected file's SHA-256 to Civitai (only on this click) and saves what comes back.
    pub(super) fn civitai_lookup(&mut self, cx: &mut Context<Self>) {
        let Some((path, sha)) = self
            .selected_row()
            .and_then(|r| Some((r.entry.path.clone(), r.sha()?.to_owned())))
        else {
            return;
        };
        self.busy = Some("Looking up");
        self.notice = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    sidecar::civitai_lookup(&graft_registry::download::agent(), &path, &sha)
                })
                .await;
            this.update(cx, |p, cx| {
                p.busy = None;
                p.notice = Some(match result {
                    Ok(Some(found)) => {
                        let mut text = format!(
                            "Found on Civitai: {}. Saved its info beside the model.",
                            found.reference.label()
                        );
                        if let Some(note) = found.preview_note {
                            text.push_str(&format!(" ({note})"));
                        }
                        text
                    }
                    Ok(None) => "Civitai has no model with this file's SHA-256.".to_owned(),
                    Err(e) => format!("Civitai lookup failed: {e}"),
                });
                p.load_info(cx);
            })
            .ok();
        })
        .detach();
    }
}

impl Focusable for ModelInfoPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for ModelInfoPanel {
    fn panel_name(&self) -> &'static str {
        super::SIDEBAR.name
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for ModelInfoPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(super::SIDEBAR.title.into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        super::SIDEBAR.title
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}
