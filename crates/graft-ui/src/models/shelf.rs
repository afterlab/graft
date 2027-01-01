//! What is on this PC, read once for all that show it: the library, the side panel and the pickers. The engine says it
//! (`graft_core::InstalledModels`); here is when it is read, and the way to the trash with its question.

use gpui_kit::*;
use graft_core::{EngineEvent, HashState, InstalledModels, TrashModels};
use graft_engine::RunEvent;
use graft_graph::Origin;
use graft_tokens::timing;
use graft_types::fs_util::size_label;
use std::{path::PathBuf, sync::Arc};

use super::library::catalog::{self, Catalog};
use crate::bridge::{BridgeEvent, EngineBridge, Severity};
use crate::dialog::{self, Ask};
use crate::snack;

pub(crate) struct Shelf {
    bridge: Entity<EngineBridge>,
    pub catalog: Arc<Catalog>,
    pub all: Arc<InstalledModels>,
    /// How far the reading of the files' content is; newer than that of `all`.
    pub hashing: HashState,
    /// Read once at least; before it nothing is said to be missing.
    pub read: bool,
    pub failed: Option<String>,
    /// Somebody looks at it: until then nothing is read.
    wanted: bool,
    busy: bool,
    again: bool,
    /// Waits a while after a run, so that a batch of short ones is read once.
    soon: Option<Task<()>>,
    watch: Option<Task<()>>,
    _follow: Subscription,
}

struct The(Entity<Shelf>);

impl Global for The {}

/// That of the window's engine.
pub(crate) fn of(bridge: &Entity<EngineBridge>, cx: &mut App) -> Entity<Shelf> {
    if let Some(The(shelf)) = cx.try_global::<The>()
        && shelf.read(cx).bridge == *bridge
    {
        return shelf.clone();
    }
    let shelf = cx.new(|cx| Shelf::new(bridge.clone(), cx));
    cx.set_global(The(shelf.clone()));
    shelf
}

impl Shelf {
    fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let follow = cx.subscribe(&bridge, |this, _, e: &BridgeEvent, cx| match &*e.0 {
            EngineEvent::ModelsChanged if this.wanted => this.refresh(cx),
            EngineEvent::Run { run } if this.wanted => {
                if matches!(run, RunEvent::JobFinished { .. }) {
                    this.soon(cx);
                }
            }
            _ => {}
        });
        Self {
            bridge,
            catalog: Arc::default(),
            all: Arc::default(),
            hashing: HashState::default(),
            read: false,
            failed: None,
            wanted: false,
            busy: false,
            again: false,
            soon: None,
            watch: None,
            _follow: follow,
        }
    }

    /// Somebody shows it: read now if it never was.
    pub fn want(&mut self, cx: &mut Context<Self>) {
        if !self.wanted {
            self.refresh(cx);
        }
    }

    /// Reads it in the background; what is on screen stays until then.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.wanted = true;
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.failed = Some("The library needs Graft's own engine.".into());
            return cx.notify();
        };
        if self.busy {
            self.again = true;
            return;
        }
        (self.busy, self.soon) = (true, None);
        // In a task of its own: whatever stops the reading is an answer too, and the panel does not say "Reading" for ever.
        let reading = async move {
            let read = tokio::spawn(catalog::read(engine)).await;
            read.unwrap_or_else(|e| Err(format!("The model folders could not be read: {e}")))
        };
        crate::rt::call(cx, reading, |this, found, cx| {
            this.busy = false;
            match found {
                Ok((catalog, all)) => {
                    this.hashing = all.hashing;
                    (this.catalog, this.all) = (Arc::new(catalog), Arc::new(all));
                    (this.read, this.failed) = (true, None);
                }
                Err(e) => this.failed = Some(e),
            }
            cx.notify();
            this.follow_hashing(cx);
            if std::mem::take(&mut this.again) {
                this.refresh(cx);
            }
        });
    }

    fn soon(&mut self, cx: &mut Context<Self>) {
        self.soon = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(timing::MEMORY_POLL).await;
            this.update(cx, |this, cx| this.refresh(cx)).ok();
        }));
    }

    /// Asks now and then how far it is, and reads all again when every file's content is known.
    fn follow_hashing(&mut self, cx: &mut Context<Self>) {
        let goes = |h: &HashState| h.files_left > 0 && !h.stopped;
        if !goes(&self.hashing) {
            self.watch = None;
            return;
        }
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let engine = Arc::downgrade(&engine);
        self.watch = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(timing::MEMORY_POLL).await;
                let Some(models) = engine.upgrade().map(|e| e.models()) else {
                    break;
                };
                let now = cx
                    .background_executor()
                    .spawn(async move { models.hash_state() });
                let now = now.await;
                let told = this.update(cx, |this, cx| {
                    if this.hashing != now {
                        this.hashing = now;
                        cx.notify();
                    }
                    if now.files_left == 0 {
                        this.refresh(cx);
                    }
                });
                if told.is_err() || !goes(&now) {
                    break;
                }
            }
        }));
    }

    /// Stop, and Go on.
    pub fn set_hashing(&mut self, on: bool, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        self.hashing.stopped = !on;
        cx.notify();
        let done = async move { engine.set_hashing(on) };
        crate::rt::call(cx, done, |this, (), cx| this.refresh(cx));
    }

    /// Nothing is being read that would take the place of a [`Self::preset`].
    #[cfg(test)]
    pub(crate) fn quiet(&self) -> bool {
        self.read && !self.busy && self.soon.is_none()
    }

    #[cfg(test)]
    pub(crate) fn preset(
        &mut self,
        catalog: Catalog,
        all: InstalledModels,
        cx: &mut Context<Self>,
    ) {
        self.hashing = all.hashing;
        (self.catalog, self.all) = (Arc::new(catalog), Arc::new(all));
        (self.read, self.failed, self.wanted) = (true, None, true);
        cx.notify();
    }
}

/// What the question before the trash says; none when nothing uses the files now.
pub(crate) fn concern(all: &InstalledModels, files: &[PathBuf]) -> Option<String> {
    let of: Vec<usize> = (0..all.files.len())
        .filter(|at| all.files[*at].kept.is_none() && files.contains(&all.files[*at].path))
        .collect();
    let used = all.used_by(&of);
    let open: Vec<&str> = (used.iter().filter(|u| u.doc.is_some()))
        .map(|u| u.title.as_str())
        .collect();
    let runs = of.iter().any(|f| all.files[*f].in_run);
    if open.is_empty() && !runs {
        return None;
    }
    let mut said = Vec::new();
    if runs {
        said.push("A run that goes or waits needs it, and will fail.".to_owned());
    }
    match &open[..] {
        [] => {}
        [one] => said.push(format!("The open workflow “{one}” uses it.")),
        [a, b] => said.push(format!("The open workflows “{a}” and “{b}” use it.")),
        [a, rest @ ..] => said.push(format!(
            "“{a}” and {} other open workflows use it.",
            rest.len()
        )),
    }
    let saved = used.len() - open.len();
    if saved > 0 {
        said.push(match saved {
            1 => "So does 1 saved workflow.".to_owned(),
            n => format!("So do {n} saved workflows."),
        });
    }
    said.push("You can restore it from the trash.".to_owned());
    Some(said.join(" "))
}

/// Move to trash: at once, with Undo, or after a question when an open workflow or a run uses one of the files.
pub(crate) fn throw_away(
    shelf: &Entity<Shelf>,
    files: Vec<PathBuf>,
    title: String,
    window: &mut Window,
    cx: &mut App,
) {
    let Some(engine) = shelf.read(cx).bridge.read(cx).engine().cloned() else {
        return;
    };
    let (shelf, asked) = (shelf.clone(), files.clone());
    // What uses them may have changed since the page was read.
    let answer = crate::rt::spawn(async move { engine.installed().await });
    window
        .spawn(cx, async move |cx| {
            let Ok(now) = answer.recv().await else { return };
            cx.update(|window, cx| match now {
                Ok(all) => match concern(&all, &asked) {
                    None => move_away(shelf, files, title, cx),
                    Some(text) => {
                        let ask =
                            Ask::danger(format!("Move {title} to the trash?"), "Move to trash");
                        dialog::confirm(ask.text(text), window, cx, move |_, cx| {
                            move_away(shelf, files, title, cx)
                        });
                    }
                },
                Err(e) => snack::show(Severity::Error, e.to_string(), Vec::new(), cx),
            })
            .ok();
        })
        .detach();
}

fn move_away(shelf: Entity<Shelf>, files: Vec<PathBuf>, title: String, cx: &mut App) {
    let Some(engine) = shelf.read(cx).bridge.read(cx).engine().cloned() else {
        return;
    };
    let req = TrashModels {
        files,
        title,
        origin: Origin::Ui,
    };
    shelf.update(cx, |_, cx| {
        crate::rt::call(
            cx,
            async move { engine.trash_models(req).await },
            |this, done, cx| {
                let me = cx.entity();
                match done {
                    Ok(report) => {
                        let more = report.stayed.len().saturating_sub(1);
                        let stayed = report.stayed.first().map(|s| {
                            let name = s.path.file_name().unwrap_or_default().to_string_lossy();
                            let more = match more {
                                0 => String::new(),
                                n => format!(" and {n} more"),
                            };
                            format!("{name}{more} stayed: {}.", s.why.trim_end_matches('.'))
                        });
                        let (mut said, mut undo) = (Vec::new(), Vec::new());
                        if let Some(moved) = report.moved {
                            said.push(format!(
                                "Moved {} to the trash ({}).",
                                moved.title,
                                size_label(moved.bytes)
                            ));
                            if graft_core::trash_bin::UNDO {
                                undo.push(snack::Action::new("Undo", move |_, cx| {
                                    restore(&me, moved.id.clone(), cx)
                                }));
                            }
                        }
                        let severity = match stayed.is_some() {
                            true => Severity::Warn,
                            false => Severity::Info,
                        };
                        said.extend(stayed);
                        snack::show(severity, said.join(" "), undo, cx);
                    }
                    Err(e) => snack::show(Severity::Error, e.to_string(), Vec::new(), cx),
                }
                this.refresh(cx);
            },
        );
    });
}

/// Takes one entry of the trash back out.
pub(crate) fn restore(shelf: &Entity<Shelf>, id: String, cx: &mut App) {
    let Some(engine) = shelf.read(cx).bridge.read(cx).engine().cloned() else {
        return;
    };
    shelf.update(cx, |_, cx| {
        crate::rt::call(
            cx,
            async move { engine.restore_models(id).await },
            |this, done, cx| {
                match done {
                    Ok(back) => {
                        let said = format!("Restored {}", back.title);
                        snack::show(Severity::Info, said, Vec::new(), cx);
                    }
                    Err(e) => snack::show(Severity::Error, e.to_string(), Vec::new(), cx),
                }
                this.refresh(cx);
            },
        );
    });
}
