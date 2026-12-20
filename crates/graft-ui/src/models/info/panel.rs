//! State of the details pane: the model shown, its sidecar info, the editors, saving and the Civitai
//! lookup (both off the UI thread). The list it opens from, in `ModelsPanel`, says which model it shows.

use gpui_kit::component::input::{InputState, TextareaState};
use gpui_kit::*;
use graft_registry::sidecar::{self, ModelDefaults, ModelInfo, UserEdits};

use crate::models::manage::trash::Trash;
use crate::models::panel::ModelsPanel;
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

pub struct InfoPane {
    pub(super) focus: FocusHandle,
    /// The list this pane belongs to: "Add loader" is its event.
    pub(super) list: WeakEntity<ModelsPanel>,
    /// The model shown.
    pub(super) row: Option<Row>,
    /// The info of `row` once read.
    pub(super) info: Option<ModelInfo>,
    pub(super) editors: Option<Editors>,
    /// The editors show stale values: refill them on the next render.
    fill_pending: bool,
    /// "Saving" or "Looking up" while a background job runs.
    pub(super) busy: Option<&'static str>,
    pub(super) notice: Option<String>,
    /// Move to Trash waits for a yes.
    pub(super) trash: Option<Trash>,
    generation: u64,
}

impl InfoPane {
    pub fn new(list: WeakEntity<ModelsPanel>, cx: &mut Context<Self>) -> Self {
        Self {
            focus: cx.focus_handle(),
            list,
            row: None,
            info: None,
            editors: None,
            fill_pending: false,
            busy: None,
            notice: None,
            trash: None,
            generation: 0,
        }
    }

    /// Show `row`. The same file again only refreshes what the list knows (its hash arrives late): what is
    /// being typed stays.
    pub fn show(&mut self, row: Row, cx: &mut Context<Self>) {
        let same = self
            .row
            .as_ref()
            .is_some_and(|r| r.entry.path == row.entry.path);
        self.row = Some(row);
        if same && self.info.is_some() {
            cx.notify();
            return;
        }
        self.notice = None;
        self.trash = None;
        self.load_info(cx);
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
        let arch = self
            .row
            .as_ref()
            .and_then(|r| r.entry.detected.arch.as_ref());
        let d = &info.defaults.clone().current(arch);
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

    /// Reads the selected model's sidecars and header off the UI thread.
    fn load_info(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.row.as_ref().map(|r| r.entry.path.clone()) else {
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
                cfg_from_1: true,
                shift: float(&e.shift, "Shift")?,
            },
        })
    }

    pub(super) fn save(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.row.as_ref().map(|r| r.entry.path.clone()) else {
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

    /// Asks before the shown model goes to the trash.
    pub fn ask(&mut self, trash: Trash, cx: &mut Context<Self>) {
        self.trash = Some(trash);
        cx.notify();
    }

    pub(super) fn ask_trash(&mut self, cx: &mut Context<Self>) {
        let (Some(row), Some(list)) = (&self.row, self.list.upgrade()) else {
            return;
        };
        let trash = list.read(cx).trash(&row.entry.path);
        self.ask(trash, cx);
    }

    pub(super) fn do_trash(&mut self, cx: &mut Context<Self>) {
        let list = self.list.upgrade();
        let engine = list.as_ref().and_then(|l| l.read(cx).engine(cx));
        let (Some(trash), Some(engine)) = (self.trash.take(), engine) else {
            return;
        };
        self.busy = Some("Deleting");
        cx.notify();
        crate::rt::call(cx, trash.run(engine), move |this, said, cx| {
            this.busy = None;
            match said {
                Ok(said) => {
                    this.list.update(cx, |l, cx| l.gone(said, cx)).ok();
                }
                Err(e) => this.notice = Some(e),
            }
            cx.notify();
        });
    }

    /// Sends the selected file's SHA-256 to Civitai (only on this click) and saves what comes back.
    pub(super) fn civitai_lookup(&mut self, cx: &mut Context<Self>) {
        let Some((path, sha)) = self
            .row
            .as_ref()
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

impl Focusable for InfoPane {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}
