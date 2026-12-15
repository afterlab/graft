//! Keep awake and run on change (lane UIQ).
//!
//! - While a run is going (`notify::running`) Graft asks the OS not to sleep the computer ([`inhibit`]); the hold
//!   ends with the run, and with Graft if it dies first.
//! - Run on Change (Run menu, and the page below) queues the workflow again a moment after an edit ([`on_change`]).
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the section
//! (`crate::mounts`). Both options are kept with the notification options (`notify::settings`).

mod inhibit;
mod on_change;

use gpui_kit::*;
use std::sync::Mutex;

use crate::mounts::Section;
use crate::notify::settings;
use crate::notify::ui::{note, page, switch};
use crate::prefs::{ExtraPage, PrefsWindow};
use crate::widgets::section_title;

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

/// The Preferences page (`crate::prefs` page registry).
pub static PREFS_PAGE: ExtraPage = ExtraPage {
    title: "Run behaviour",
    enabled: true,
    render,
};

fn render(_: &mut PrefsWindow, _: &mut Window, cx: &mut Context<PrefsWindow>) -> AnyElement {
    let o = settings::get();
    page()
        .child(section_title("While a run goes"))
        .child(switch("awake-keep", o.keep_awake, "Keep the computer awake").on_click(cx.listener(|_, _, _, cx| {
            settings::update(|o| o.keep_awake = !o.keep_awake);
            sync();
            cx.notify();
        })))
        .child(note("The screen may still turn off; the computer does not go to sleep until the queue is done."))
        .child(section_title("After an edit"))
        .child(switch("awake-change", o.run_on_change, "Run on change").on_click(cx.listener(|_, _, _, cx| {
            settings::update(|o| o.run_on_change = !o.run_on_change);
            cx.notify();
        })))
        .child(note("Queues the workflow on screen again about a second after you stop editing it, once the last run is done. Also in the Run menu."))
        .into_any_element()
}
