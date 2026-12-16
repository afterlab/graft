//! Keep awake and run on change (lane UIQ).
//!
//! - While a run is going (`notify::running`) Graft asks the OS not to sleep the computer ([`inhibit`]); the hold
//!   ends with the run, and with Graft if it dies first.
//! - Run on Change (Run menu, and Preferences > General) queues the workflow again a moment after an edit ([`on_change`]).
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the section
//! (`crate::mounts`). Both options are kept with the notification options (`notify::settings`).

mod inhibit;
mod on_change;

use gpui_kit::*;
use std::sync::Mutex;

use crate::mounts::Section;
use crate::notify::settings;

static HOLD: Mutex<Option<inhibit::Hold>> = Mutex::new(None);

pub(crate) fn install(cx: &mut App) {
    on_change::install(cx);
}

/// A run started or ended, or the option changed: hold the computer awake exactly while a run goes and the option is on.
pub(crate) fn sync() {
    let want = crate::notify::running() && settings::get().keep_awake;
    let mut hold = HOLD.lock().unwrap_or_else(|e| e.into_inner());
    match (want, hold.is_some()) {
        (true, false) => *hold = inhibit::Hold::start(),
        (false, true) => *hold = None,
        _ => {}
    }
}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::Run => vec![MenuItem::action(
            if settings::get().run_on_change {
                "Run on Change: On"
            } else {
                "Run on Change: Off"
            },
            on_change::ToggleRunOnChange,
        )],
        _ => Vec::new(),
    }
}
