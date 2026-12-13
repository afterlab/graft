//! The menu bar's content: File, Edit, View, Graph, Run, Window and Help, each item one action of the
//! keymap (the menus show the shortcuts bound to their actions). Installed once at start-up; the
//! menu bar (`menubar`) draws them and greys the rows that would do nothing now.

use gpui_kit::*;

use crate::actions::*;
use crate::prefs::Page;
use crate::start::Recent;

fn item(name: &'static str, action: impl Action) -> MenuItem {
    MenuItem::action(name, action)
}

fn menu(name: &'static str, items: Vec<MenuItem>) -> Menu {
    Menu {
        name: name.into(),
        items,
        disabled: false,
    }
}

pub fn install(cx: &mut App) {
    cx.set_menus(menus(&[], 0));
}

/// File > Open Recent: the recent workflows by file name (with the folder when two share a name).
fn open_recent(recent: &[Recent]) -> MenuItem {
    let stem = |r: &Recent| graft_types::docfile::stem(&r.path).unwrap_or_else(|| r.title.clone());
    let items = recent
        .iter()
        .map(|r| {
            let name = stem(r);
            let shared = recent.iter().filter(|o| stem(o) == name).count() > 1;
            let folder = r
                .path
                .parent()
                .and_then(|p| p.file_name())
                .map(|f| f.to_string_lossy().into_owned());
            let label = match folder.filter(|_| shared) {
                Some(folder) => format!("{name} ({folder})"),
                None => name,
            };
            MenuItem::action(
                label,
                OpenRecent {
                    path: r.path.clone(),
                },
            )
        })
        .collect::<Vec<_>>();
    let items = if items.is_empty() {
        vec![item("No Recent Workflows", NoAction)]
    } else {
        items
    };
    MenuItem::submenu(menu("Open Recent", items))
}

/// The menus; `live` is how many jobs the Run button started are queued or running (the Run menu and
/// the Run button's dropdown show it).
pub(crate) fn menus(recent: &[Recent], live: usize) -> Vec<Menu> {
    let sep = MenuItem::separator;
    let run = if live > 0 { "Queue Another Run" } else { "Run" };
    let cancel = match live {
        0 => "Cancel Run".to_owned(),
        1 => "Cancel Run (1 job)".to_owned(),
        n => format!("Cancel Run ({n} jobs)"),
    };
    vec![
        menu(
            "File",
            vec![
                item("New", NewDocument),
                item("Open…", OpenDocument),
                open_recent(recent),
                sep(),
                item("Save", SaveDocument),
                item("Save As…", SaveDocumentAs),
                sep(),
                item("Import Workflow from PNG…", ImportWorkflowPng),
                item("Export Workflow…", ExportWorkflow),
                item(
                    "Export Workflow with Plugin Sources…",
                    ExportWorkflowWithPlugins,
                ),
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
                item("Add Node…", OpenPalette),
                item("Find Node…", FindNode),
                sep(),
                item(
                    "Preferences…",
                    ShowPreferences {
                        page: Page::General,
                    },
                ),
            ],
        ),
        menu(
            "View",
            vec![
                item("Zoom In", ZoomIn),
                item("Zoom Out", ZoomOut),
                item("Zoom to 100%", ZoomReset),
                item("Zoom to Fit", FitView),
                sep(),
                item("Snap to Grid", ToggleSnap),
                item("Show Grid", ToggleGrid),
                item("Minimap", ToggleMinimap),
                sep(),
                MenuItem::submenu(menu(
                    "Wire Style",
                    vec![
                        item("Spline", WireStyleSpline),
                        item("Angled", WireStyleAngled),
                        item("Straight", WireStyleStraight),
                    ],
                )),
                sep(),
                item("Bottom Panel", ToggleBottomDock),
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
                item(run, RunGraph),
                MenuItem::action(cancel, CancelRun),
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
                item(
                    "Approvals…",
                    ShowPreferences {
                        page: Page::Approvals,
                    },
                ),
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
                item(
                    "Connect an AI Agent (MCP)…",
                    ShowPreferences { page: Page::Agents },
                ),
                sep(),
                item("Welcome", ShowStart),
                item("About Graft", ShowAbout),
            ],
        ),
    ]
}
