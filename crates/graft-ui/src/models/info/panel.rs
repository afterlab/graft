//! State of the details pane: the model shown, its sidecar info, the editors, saving and the Civitai
//! lookup (both off the UI thread). The list it opens from, in `ModelsPanel`, says which model it shows.

use std::path::PathBuf;

use gpui_kit::component::input::{InputEvent, InputState, TextareaState};
use gpui_kit::*;
use graft_registry::sidecar::{self, ModelDefaults, ModelInfo, UserEdits};
use graft_tokens::timing;

use crate::models::manage::trash::Trash;
use crate::models::panel::ModelsPanel;
use crate::models::view::Row;

/// How the notice of a change that is not in the file begins.
const NOT_SAVED: &str = "Not saved: ";

/// The text fields of the edit section, made on first render (they need a window).
pub(super) struct Editors {
    pub notes: Entity<TextareaState>,
    pub words: Entity<InputState>,
    pub sampler: Entity<InputState>,
    pub scheduler: Entity<InputState>,
    pub steps: Entity<InputState>,
    pub cfg: Entity<InputState>,
    pub shift: Entity<InputState>,
    _typed: Vec<Subscription>,
}

/// What was typed for a model, and where the answer of the write goes.
type Write = (
    PathBuf,
    UserEdits,
    async_channel::Sender<std::io::Result<PathBuf>>,
);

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
    /// What is typed is saved by itself: what the file holds, the wait for a pause in typing, and the writer, which
    /// writes one after the other and goes on when this pane is gone.
    kept: Option<UserEdits>,
    typing: Option<Task<()>>,
    writes: async_channel::Sender<Write>,
    /// "Looking up" or "Deleting" while a background job runs.
    pub(super) busy: Option<&'static str>,
    pub(super) notice: Option<String>,
    /// Move to Trash waits for a yes.
    pub(super) trash: Option<Trash>,
    generation: u64,
}

impl InfoPane {
    pub fn new(list: WeakEntity<ModelsPanel>, cx: &mut Context<Self>) -> Self {
        let (writes, todo) = async_channel::unbounded::<Write>();
        cx.background_executor()
            .spawn(async move {
                while let Ok((path, edits, done)) = todo.recv().await {
                    done.try_send(sidecar::save_user(&path, &edits)).ok();
                }
            })
            .detach();
        cx.on_release(|this, cx| drop(this.write(cx))).detach();
        Self {
            focus: cx.focus_handle(),
            list,
            row: None,
            info: None,
            editors: None,
            fill_pending: false,
            kept: None,
            typing: None,
            writes,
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
        if !same {
            drop(self.write(cx));
            self.typing = None;
        }
        self.row = Some(row);
        if same && self.info.is_some() {
            cx.notify();
            return;
        }
        self.notice = None;
        self.trash = None;
        self.info = None;
        self.load_info(true, cx);
    }

    /// The editors, made once; filled from the loaded info whenever it changed.
    pub(super) fn editors(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.editors.is_none() {
            let field = |hint: &'static str, window: &mut Window, cx: &mut Context<Self>| {
                cx.new(|cx| InputState::new(window, cx).placeholder(hint))
            };
            let notes = cx.new(|cx| TextareaState::new(window, cx));
            let words = field("trigger words, comma separated", window, cx);
            let sampler = field("euler", window, cx);
            let scheduler = field("normal", window, cx);
            let steps = field("28", window, cx);
            let cfg = field("6.0", window, cx);
            let shift = field("3.0", window, cx);
            let lines = [&words, &sampler, &scheduler, &steps, &cfg, &shift];
            let mut typed =
                vec![cx.subscribe(&notes, |this, _, e: &InputEvent, cx| this.typed(e, cx))];
            typed.extend(
                lines.map(|s| cx.subscribe(s, |this, _, e: &InputEvent, cx| this.typed(e, cx))),
            );
            self.editors = Some(Editors {
                notes,
                words,
                sampler,
                scheduler,
                steps,
                cfg,
                shift,
                _typed: typed,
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
        self.kept = self.edits(cx).ok();
    }

    /// Reads the selected model's sidecars and header off the UI thread. `fill`: the fields show what is read; else what
    /// is typed in them stays.
    fn load_info(&mut self, fill: bool, cx: &mut Context<Self>) {
        let Some(path) = self.row.as_ref().map(|r| r.entry.path.clone()) else {
            return;
        };
        self.generation += 1;
        let generation = self.generation;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let info = cx
                .background_executor()
                .spawn(async move { sidecar::read(&path) })
                .await;
            this.update(cx, |p, cx| {
                if p.generation == generation {
                    p.info = Some(info);
                    p.fill_pending |= fill;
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
            return Err("the fields are not ready".into());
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

    /// A field was typed in: saved after a pause, or at once when the field is left.
    fn typed(&mut self, event: &InputEvent, cx: &mut Context<Self>) {
        match event {
            InputEvent::Change => {
                self.typing = Some(cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(timing::TYPING_PAUSE).await;
                    this.update(cx, |p, cx| p.save(cx)).ok();
                }));
            }
            InputEvent::Blur => self.save(cx),
            _ => {}
        }
    }

    /// Hands what is typed to the writer, when it is something else than what the file holds.
    fn write(
        &mut self,
        cx: &App,
    ) -> Result<Option<async_channel::Receiver<std::io::Result<PathBuf>>>, String> {
        // The fields still show another model until this one's info is read.
        let (Some(row), true, false) = (&self.row, self.info.is_some(), self.fill_pending) else {
            return Ok(None);
        };
        let edits = self.edits(cx)?;
        if self.kept.as_ref() == Some(&edits) {
            return Ok(None);
        }
        self.kept = Some(edits.clone());
        let (done, answer) = async_channel::bounded(1);
        self.writes
            .try_send((row.entry.path.clone(), edits, done))
            .ok();
        Ok(Some(answer))
    }

    fn shown(&self) -> Option<PathBuf> {
        self.row.as_ref().map(|r| r.entry.path.clone())
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        self.typing = None;
        let answer = match self.write(cx) {
            Ok(Some(answer)) => answer,
            Ok(None) => {
                if (self.notice.as_ref()).is_some_and(|n| n.starts_with(NOT_SAVED)) {
                    self.notice = None;
                    cx.notify();
                }
                return;
            }
            Err(why) => {
                self.notice = Some(format!("{NOT_SAVED}{why}"));
                return cx.notify();
            }
        };
        let of = self.shown();
        cx.spawn(async move |this, cx| {
            let Ok(result) = answer.recv().await else {
                return;
            };
            let good = result.is_ok();
            let said = match result {
                Ok(_) => "Saved".to_owned(),
                Err(e) => format!("{NOT_SAVED}{e}"),
            };
            let shown = this.update(cx, |p, cx| {
                if p.shown() != of {
                    return false;
                }
                p.notice = Some(said.clone());
                match good {
                    true => p.load_info(false, cx),
                    // The next change tries again.
                    false => p.kept = None,
                }
                cx.notify();
                good
            });
            if !shown.unwrap_or_default() {
                return;
            }
            cx.background_executor().timer(timing::SAVED_NOTE).await;
            this.update(cx, |p, cx| {
                if p.notice.as_ref() == Some(&said) {
                    p.notice = None;
                    cx.notify();
                }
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
                p.load_info(false, cx);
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
