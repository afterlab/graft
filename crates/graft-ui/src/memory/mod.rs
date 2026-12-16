//! Memory in the app: VRAM, RAM and GPU use in the status bar (live from the engine's `model_state` and
//! NVML), the read-only resource card that opens over them (a chart each for GPU, VRAM and RAM over the last
//! ten minutes, and the models held), and the Run menu's Free VRAM, Unload All Models and Clear Results. The
//! engine's scheduler still swaps models by itself; these are the user's overrides.

mod actions;
mod card;
mod demo;
mod gpu;
mod history;
mod status;

use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, collections::HashSet, rc::Rc, time::Duration};

use crate::shell::Shell;

const GRACE: Duration = graft_tokens::timing::MEMORY_GRACE;

/// "10.9 GB" for a byte count: decimal units everywhere sizes are shown (downloads, the model picker, this card).
pub fn gib(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// A size as the card shows it: GB from a gigabyte up, else MB.
pub fn size_text(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        gib(bytes)
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}

/// Whether a memory is so full that the status bar and the card say so.
pub fn nearly_full(used: u64, total: u64) -> bool {
    total > 0 && used as f64 / total as f64 >= 0.9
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
    /// The GPUs NVML reports, newest sample (empty: none, or no NVIDIA driver).
    pub(crate) gpu: Vec<gpu::Gpu>,
    /// The last ten minutes of readings, one a second from app start.
    pub(crate) history: history::History,
    gpu_polling: Cell<bool>,
    /// Seconds the demo feed has run (see `demo`).
    demo_tick: usize,
}

impl MemoryUi {
    pub fn open(&self) -> bool {
        self.over_segment || self.over_card || self.pinned || self.grace
    }
}

impl Shell {
    /// The engine's memory picture (or the demo's, when it is on).
    pub(crate) fn memory_state(&self, cx: &App) -> graft_engine::MemoryState {
        match demo::mode() {
            Some(d) => demo::state(d, self.memory.demo_tick),
            None => self.bridge.read(cx).memory().cloned().unwrap_or_default(),
        }
    }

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
