//! Memory control in the app: VRAM and RAM in the status bar (live from the engine's `model_state`), the
//! resident-model card that opens over them (tier, size, pin state and an unload button per model), and the
//! Run menu's Free VRAM and Unload All Models. The engine's scheduler still swaps models by itself; these are
//! the user's overrides.

mod actions;
mod card;
mod status;

use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, collections::HashSet, rc::Rc, time::Duration};

use crate::shell::Shell;

/// How long the card stays after the pointer left both it and the status-bar segment (moving between them
/// crosses a frame where neither is hovered).
const GRACE: Duration = Duration::from_millis(250);

/// "10.9 GiB" for a byte count.
pub fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// A size as the card shows it: GiB from a gibibyte up, else MiB.
pub fn size_text(bytes: u64) -> String {
    if bytes >= 1 << 30 { gib(bytes) } else { format!("{} MiB", bytes >> 20) }
}

/// The ink a memory reading takes: calm, then a warning near full, then an error.
pub fn pressure(used: u64, total: u64) -> tk::ColorRole {
    let ratio = if total == 0 { 0.0 } else { used as f64 / total as f64 };
    if ratio >= 0.9 {
        tk::ColorRole::Error
    } else if ratio >= 0.75 {
        tk::ColorRole::Warn
    } else {
        tk::ColorRole::Ok
    }
}

/// Which element the pointer is over.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Over {
    Segment,
    Card,
}

/// What the shell remembers of the memory card.
#[derive(Default)]
pub struct MemoryUi {
    over_segment: bool,
    over_card: bool,
    /// A click on the segment keeps the card open until the next click outside it or Escape.
    pinned: bool,
    /// The card stays a moment after the pointer left.
    grace: bool,
    generation: u64,
    /// The status-bar segment's bounds in the window, measured while painting (the card opens above it).
    pub(crate) anchor: Rc<Cell<Bounds<Pixels>>>,
    /// What the last action did (shown in the card until the next one).
    pub(crate) note: Option<(String, tk::ColorRole)>,
    /// Models an unload was asked for and the engine has not answered yet: (environment, key).
    pub(crate) unloading: HashSet<(String, String)>,
}

impl MemoryUi {
    pub fn open(&self) -> bool {
        self.over_segment || self.over_card || self.pinned || self.grace
    }
}

impl Shell {
    /// The pointer entered or left the status-bar segment or the card.
    pub(crate) fn memory_hover(&mut self, which: Over, over: bool, cx: &mut Context<Self>) {
        let ui = &mut self.memory;
        match which {
            Over::Segment => ui.over_segment = over,
            Over::Card => ui.over_card = over,
        }
        ui.generation += 1;
        if over {
            ui.grace = false;
        } else {
            ui.grace = true;
            let generation = ui.generation;
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(GRACE).await;
                this.update(cx, |this, cx| {
                    if this.memory.generation == generation {
                        this.memory.grace = false;
                        cx.notify();
                    }
                })
                .ok();
            })
            .detach();
        }
        cx.notify();
    }

    /// A click on the segment pins the card open (or lets go of it).
    pub(crate) fn memory_toggle_pin(&mut self, cx: &mut Context<Self>) {
        self.memory.pinned = !self.memory.pinned;
        cx.notify();
    }

    /// Escape or a click outside: the card closes whatever kept it open. Returns whether it was open.
    pub(crate) fn memory_close(&mut self, cx: &mut Context<Self>) -> bool {
        let was = self.memory.open();
        let ui = &mut self.memory;
        ui.pinned = false;
        ui.over_segment = false;
        ui.over_card = false;
        ui.grace = false;
        if was {
            cx.notify();
        }
        was
    }
}
