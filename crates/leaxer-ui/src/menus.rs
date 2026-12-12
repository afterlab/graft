//! The menu bar's content: File, Edit, View, Graph, Window and Help, each item one action of the
//! keymap (the menus show the shortcuts bound to their actions). Installed once at start-up; the
//! menu row renders them (`titlebar`).

use gpui_kit::*;

use crate::actions::*;

fn item(name: &'static str, action: impl Action) -> MenuItem {
    MenuItem::action(name, action)
}

fn menu(name: &'static str, items: Vec<MenuItem>) -> Menu {
    Menu { name: name.into(), items, disabled: false }
}

pub fn install(cx: &mut App) {
    let menus = menus();
    cx.set_menus(menus);
    // The menu bar element reads the menus from the component library's global state.
    let owned = cx.get_menus().unwrap_or_default();
    gpui_kit::base::GlobalState::global_mut(cx).set_app_menus(owned);
}

fn menus() -> Vec<Menu> {
    let sep = MenuItem::separator;
    vec![
        menu(
            "File",
            vec![
                item("New", NewDocument),
                item("Open…", OpenDocument),
                item("Open Recent…", ShowStart),
                sep(),
                item("Save", SaveDocument),
                item("Save As…", SaveDocumentAs),
                sep(),
                item("Import Workflow from PNG…", ImportWorkflowPng),
                item("Export Workflow…", ExportWorkflow),
                sep(),
                item("Close Workflow", CloseWorkflow),
                item("Quit", Quit),
            ],
        ),
        menu(
            "Edit",
            vec![
                item("Undo", Undo),
                item("Redo", Redo),
                sep(),
                item("Cut", Cut),
                item("Copy", Copy),
                item("Paste", Paste),
                item("Duplicate", Duplicate),
                item("Delete", Delete),
                sep(),
                item("Select All", SelectAll),
                item("Find Node…", OpenPalette),
            ],
        ),
        menu(
            "View",
            vec![
                item("Zoom In", ZoomIn),
                item("Zoom Out", ZoomOut),
                item("Zoom to 100 %", ZoomReset),
                item("Zoom to Fit", FitView),
                sep(),
                item("Snap to Grid", ToggleSnap),
                item("Show Grid", ToggleGrid),
                item("Minimap", ToggleMinimap),
                item("History", ToggleHistory),
                sep(),
                MenuItem::submenu(menu(
                    "Wire Style",
                    vec![item("Spline", WireStyleSpline), item("Angled", WireStyleAngled), item("Straight", WireStyleStraight)],
                )),
                sep(),
                item("Toggle Bottom Panel", ToggleBottomDock),
            ],
        ),
        menu(
            "Graph",
            vec![
                item("Run", RunGraph),
                item("Cancel Run", CancelRun),
                sep(),
                item("Group", GroupNodes),
                item("Ungroup", UngroupNodes),
                item("Frame Selection", FrameSelection),
                sep(),
                item("Bypass", BypassNodes),
                item("Mute", MuteNodes),
                item("Lock", LockNodes),
                item("Collapse", CollapseNodes),
                item("Reset to Defaults", ResetNodeDefaults),
                item("Dissolve", DissolveNodes),
                sep(),
                item("Interface and Recipe…", EditInterface),
            ],
        ),
        menu(
            "Window",
            vec![
                item("Graph", ShowGraph),
                item("Queue", ShowQueue),
                item("Outputs", ShowOutputs),
                item("Log", ShowLog),
                sep(),
                item("Models…", ShowModels),
                item("Remembered Approvals…", ShowApprovals),
                sep(),
                item("Reset Layout", ResetLayout),
            ],
        ),
        menu("Help", vec![item("Welcome", ShowStart)]),
    ]
}
