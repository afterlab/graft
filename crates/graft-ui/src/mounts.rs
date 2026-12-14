//! The mount points of lane UI modules (SM21): one place that knows every lane module, so a lane only
//! edits its own folder. Each module has `install` (run once at start-up) and `menu_items` (rows added
//! to a menu). The sidebar host, the Preferences page registry, the viewer overlay hook and the canvas
//! drop and paste hooks have their own registries (`sidebar`, `prefs::pages`, `viewer::overlay`,
//! `canvas::{drop,paste}`).

use gpui_kit::*;

/// The menus a lane can add rows to (at the end of the menu, after a separator).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    File,
    Edit,
    View,
    Graph,
    Run,
    Window,
    Help,
}

/// Run every lane module's start-up hook.
pub(crate) fn install(cx: &mut App) {
    crate::import::install(cx);
    crate::notify::install(cx);
    crate::awake::install(cx);
    crate::history::install(cx);
    crate::diagnostics::install(cx);
    crate::queue::install(cx);
    crate::library::install(cx);
    crate::recipes::install(cx);
    crate::pick::install(cx);
    crate::privacy::install(cx);
    crate::help::install(cx);
    crate::setup::install(cx);
    crate::models::info::install(cx);
    crate::models::picker::install(cx);
    crate::models::manage::install(cx);
    crate::models::downloads::install(cx);
}

/// The rows lane modules add to `section`.
pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    let mut items = Vec::new();
    items.extend(crate::import::menu_items(section));
    items.extend(crate::notify::menu_items(section));
    items.extend(crate::awake::menu_items(section));
    items.extend(crate::history::menu_items(section));
    items.extend(crate::diagnostics::menu_items(section));
    items.extend(crate::queue::menu_items(section));
    items.extend(crate::library::menu_items(section));
    items.extend(crate::recipes::menu_items(section));
    items.extend(crate::pick::menu_items(section));
    items.extend(crate::privacy::menu_items(section));
    items.extend(crate::help::menu_items(section));
    items.extend(crate::setup::menu_items(section));
    items.extend(crate::models::info::menu_items(section));
    items.extend(crate::models::picker::menu_items(section));
    items.extend(crate::models::manage::menu_items(section));
    items.extend(crate::models::downloads::menu_items(section));
    items
}
