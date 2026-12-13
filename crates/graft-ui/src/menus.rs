//! The menu bar's content: File, Edit, View, Graph, Window and Help, each item one action of the
//! keymap (the menus show the shortcuts bound to their actions). Installed once at start-up; the
//! menu bar (`menubar`) draws them.

use gpui_kit::*;

use crate::actions::*;
use crate::prefs::Page;

fn item(name: &'static str, action: impl Action) -> MenuItem {
    MenuItem::action(name, action)
}

fn menu(name: &'static str, items: Vec<MenuItem>) -> Menu {
    Menu { name: name.into(), items, disabled: false }
}

pub fn install(cx: &mut App) {
    cx.set_menus(menus());
}

pub(crate) fn menus() -> Vec<Menu> {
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
                item("Export Workflow with Plugin Sources…", ExportWorkflowWithPlugins),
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
                sep(),
                item("Preferences…", ShowPreferences { page: Page::General }),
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
                item("Convert to Subgraph", GroupNodes),
                item("Unpack Subgraph", UngroupNodes),
                item("Frame Selection", FrameSelection),
                sep(),
                item("Bypass", BypassNodes),
                item("Mute", MuteNodes),
                item("Lock", LockNodes),
                item("Collapse", CollapseNodes),
                item("Reset to Defaults", ResetNodeDefaults),
                item("Dissolve", DissolveNodes),
                sep(),
                item("Validate", ValidateGraph),
                item("Interface and Recipe…", EditInterface),
            ],
        ),
        menu(
            "Run",
            vec![
                item("Run", RunGraph),
                item("Cancel Run", CancelRun),
                sep(),
                item("Free VRAM", FreeVram),
                item("Unload All Models", UnloadAllModels),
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
                item("Plugins…", ShowPlugins),
                item("Reload Plugins", ReloadPlugins),
                item("Approvals…", ShowPreferences { page: Page::Approvals }),
                item("Python Setup…", ShowSetup),
                sep(),
                item("Reset Layout", ResetLayout),
            ],
        ),
        menu(
            "Help",
            vec![
                item("Keyboard Shortcuts…", ShowPreferences { page: Page::Keys }),
                item("Documentation", OpenDocumentation),
                item("Connect an AI Agent (MCP)…", ShowPreferences { page: Page::Agents }),
                sep(),
                item("Welcome", ShowStart),
                item("About Graft", ShowAbout),
            ],
        ),
    ]
}
