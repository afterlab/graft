//! The menu bar's content: File, Edit, View, Workflow, Run, Window and Help, each item one action of the
//! keymap (the menus show the shortcuts bound to their actions). Installed once at start-up; the
//! menu bar (`menubar`) draws them and greys the rows that would do nothing now.

use gpui_kit::*;

use crate::actions::*;
use crate::mounts::Section;
use crate::panels::PanelKind;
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
    cx.set_menus(menus(&[], RunState::default()));
}

/// What the Run menu shows: jobs the Run button started that are queued or running, and the Run count of the
/// workflow on screen.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RunState {
    pub live: usize,
    pub count: u32,
    /// Every job that waits or goes, whoever queued it, and those of them in the batch that goes now.
    pub all: usize,
    pub batch: usize,
    /// Cancelled runs that Bring Back would queue again.
    pub cancelled: usize,
    /// Something is selected on the canvas: View > Zoom to Fit says it zooms to that.
    pub selection: bool,
    /// They wait for Resume.
    pub held: bool,
}

impl Default for RunState {
    fn default() -> Self {
        Self {
            live: 0,
            count: 1,
            all: 0,
            batch: 0,
            cancelled: 0,
            selection: false,
            held: false,
        }
    }
}

/// "Run", "Run 4 Times", or while jobs run "Queue Another Run" / "Queue 4 More Runs".
pub(crate) fn run_label(live: usize, count: u32) -> String {
    match (live > 0, count) {
        (false, 1) => "Run".to_owned(),
        (false, n) => format!("Run {n} Times"),
        (true, 1) => "Queue Another Run".to_owned(),
        (true, n) => format!("Queue {n} More Runs"),
    }
}

/// File > Open Recent: the recent workflows by file name (with the folder when two share a name).
fn open_recent(recent: &[Recent]) -> MenuItem {
    let stem = |r: &Recent| {
        crate::start::templates::display_name(
            Some(&r.path),
            &r.title,
            crate::start::templates::is_shipped(&r.path),
        )
    };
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

/// The menus; `run` is what the Run menu (and the Run widget's dropdown) shows.
pub(crate) fn menus(recent: &[Recent], run: RunState) -> Vec<Menu> {
    let sep = MenuItem::separator;
    let RunState { live, count, .. } = run;
    // "Stop All Runs (380)": how many it stops.
    let counted = |name: &str, n: usize| match n {
        0 => name.to_owned(),
        n => format!("{name} ({n})"),
    };
    let bring_back = crate::runs::back_words(run.cancelled, run.held);
    let mut menus = vec![
        menu(
            "File",
            vec![
                item("New", NewDocument),
                item("Open…", OpenDocument),
                item("Open Folder…", OpenFolder),
                open_recent(recent),
                sep(),
                item("Save", SaveDocument),
                item("Save As…", SaveDocumentAs),
                item("Save as Template…", SaveAsTemplate),
                sep(),
                item("Import…", ImportWorkflow),
                item("Export Workflow…", ExportWorkflow),
                item(
                    "Export Workflow with Plugin Sources…",
                    ExportWorkflowWithPlugins,
                ),
                sep(),
                item("Close Workflow", CloseWorkflow),
                MenuItem::submenu(menu(
                    "Close Several",
                    vec![
                        item("Close Others", CloseOtherWorkflows),
                        item("Close Left", CloseWorkflowsToTheLeft),
                        item("Close Right", CloseWorkflowsToTheRight),
                        sep(),
                        item("Close Saved", CloseSavedWorkflows),
                        item("Close All", CloseAllWorkflows),
                    ],
                )),
                item("Reopen Closed Workflow", ReopenClosedWorkflow),
                sep(),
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
                item(
                    if run.selection {
                        "Zoom to Selection"
                    } else {
                        "Zoom to Fit"
                    },
                    FitView,
                ),
                sep(),
                item("Snap to Grid", ToggleSnap),
                item("Show Grid", ToggleGrid),
                item("Minimap", ToggleMinimap),
                item("Zoom Controls", ToggleZoomControls),
                item("Run Widget", ToggleRunWidget),
                MenuItem::submenu(menu(
                    "Minimap Position",
                    crate::canvas::RunDock::CORNERS
                        .into_iter()
                        .map(|place| item(place.label(), SetMinimapPlace { place }))
                        .collect(),
                )),
                MenuItem::submenu(menu(
                    "Run Widget Position",
                    crate::canvas::RunDock::ALL
                        .into_iter()
                        .map(|dock| item(dock.label(), SetRunDock { dock }))
                        .collect(),
                )),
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
                item("Full View of the Output", ToggleFullView),
                sep(),
                item("Left Sidebar", ToggleLeftSidebar),
                item("Right Sidebar", ToggleRightSidebar),
                item("Bottom Panel", ToggleBottomPanel),
            ],
        ),
        menu(
            "Workflow",
            vec![
                item("Convert to Subgraph", GroupNodes),
                item("Unpack Subgraph", UngroupNodes),
                item("Frame Selection", FrameSelection),
                item("Align to Grid", AlignToGrid),
                item("Tidy Up", TidyUp),
                MenuItem::submenu(menu(
                    "Align",
                    AlignHow::ALL
                        .into_iter()
                        .map(|how| item(how.label(), AlignNodes { how }))
                        .collect(),
                )),
                item("Larger Prompt Editor", LargePrompt),
                sep(),
                item("Add Part", AddPart),
                item("Remove Last Part", RemovePart),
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
                MenuItem::action(run_label(live, count), RunGraph),
                item("Run Until Stopped", RunUntilCancelled),
                item("Run to Selected", RunToSelected),
                sep(),
                item("Pause the Queue", PauseQueue),
                item("Resume the Queue", ResumeQueue),
                sep(),
                item("Stop", CancelRun),
                item("Stop This Run", CancelThisRun),
                MenuItem::action(counted("Stop Batch", run.batch), CancelThisBatch),
                MenuItem::action(counted("Stop All Runs", run.all), CancelAllRuns),
                MenuItem::action(bring_back, BringBackRuns),
                sep(),
                item("Run Count…", FocusRunCount),
                sep(),
                item("Free VRAM", FreeVram),
                item("Unload All Models", UnloadAllModels),
                item("Clear Results", ClearResults),
            ],
        ),
        menu("Window", {
            let mut window = vec![
                MenuItem::submenu(menu(
                    "Workflow Tabs",
                    vec![
                        item("Switch Workflow…", SwitchWorkflow),
                        item("Next Workflow", NextWorkflow),
                        item("Previous Workflow", PreviousWorkflow),
                        sep(),
                        item("Back", WorkflowBack),
                        item("Forward", WorkflowForward),
                        sep(),
                        item("Pin or Unpin Workflow", PinWorkflow),
                        item("Rename…", RenameWorkflow),
                        item("Duplicate", DuplicateWorkflow),
                        sep(),
                        item("Copy Path", CopyWorkflowPath),
                        item("Show in Folder", ShowWorkflowInFolder),
                    ],
                )),
                sep(),
                item("Canvas", ShowGraph),
                item("Queue", ShowQueue),
                item("Outputs", ShowOutputs),
                item("Log", ShowLog),
                item("Models", ShowModels),
                item("Workflows", ShowWorkflows),
                item("Templates", ShowTemplates),
                item("Assistant", ShowAssistant),
                sep(),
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
            ];
            // The large pages stand under the panels.
            let under = window
                .iter()
                .position(|i| matches!(i, MenuItem::Action { name, .. } if name == "Plugins…"));
            let at = under.map_or(window.len(), |ix| ix - 1);
            let pages = crate::pages::PageKind::ALL.map(|page| MenuItem::Action {
                name: page.title().into(),
                action: page.action(),
                os_action: None,
                checked: false,
                disabled: false,
            });
            window.splice(at..at, pages);
            if !PanelKind::Assistant.enabled() {
                let there = |i: &MenuItem| matches!(i, MenuItem::Action { name, .. } if name == "Assistant");
                window.retain(|i| !there(i));
            }
            window
        }),
        menu(
            "Help",
            vec![
                item("Find an Action…", FindAction),
                item("Keyboard Shortcuts…", ShowPreferences { page: Page::Keys }),
                item("Documentation", OpenDocumentation),
                item(
                    "Ask the Assistant",
                    AskAssistant {
                        text: String::new(),
                        nodes: Vec::new(),
                    },
                ),
                item(
                    "Connect an AI Agent (MCP)…",
                    ShowPreferences { page: Page::Agents },
                ),
                sep(),
                item("Start Page", ShowStart),
                item("Check for Updates…", CheckForUpdates),
                item("About Graft", ShowAbout),
            ],
        ),
    ];
    if !PanelKind::Assistant.enabled() {
        let ask = |i: &MenuItem| matches!(i, MenuItem::Action { name, .. } if name == "Ask the Assistant");
        menus.iter_mut().for_each(|m| m.items.retain(|i| !ask(i)));
    }
    for menu in &mut menus {
        let section = match menu.name.as_ref() {
            "File" => Section::File,
            "Edit" => Section::Edit,
            "View" => Section::View,
            "Workflow" => Section::Graph,
            "Run" => Section::Run,
            "Window" => Section::Window,
            _ => Section::Help,
        };
        let more = crate::mounts::menu_items(section);
        if !more.is_empty() {
            menu.items.push(sep());
            menu.items.extend(more);
        }
    }
    menus
}

#[cfg(test)]
mod tests {
    use super::{Menu, MenuItem, RunState, menus};
    use crate::actions::action_shortcut;

    fn named(name: &str) -> Menu {
        let all = menus(&[], RunState::default());
        all.into_iter().find(|m| m.name == name).expect(name)
    }

    /// Ctrl+1 to Ctrl+8 stand in their order.
    #[test]
    fn the_window_menu_counts_up() {
        let keys: Vec<String> = named("Window")
            .items
            .iter()
            .filter_map(|i| match i {
                MenuItem::Action { action, .. } => action_shortcut(action.as_ref()),
                _ => None,
            })
            .filter(|k| k.starts_with("Ctrl+") && k.ends_with(|c: char| c.is_ascii_digit()))
            .collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert!(keys.len() > 5);
        assert_eq!(keys, sorted);
    }

    /// Every panel and page has its own icon in the Window menu, so its column has no holes.
    #[test]
    fn every_panel_of_the_window_menu_has_its_icon() {
        use crate::{pages::PageKind, panels::PanelKind};
        let window = named("Window");
        let mut rows = Vec::new();
        for item in &window.items {
            if let MenuItem::Action { name, action, .. } = item {
                let page = PageKind::opened_by(action.as_ref()).map(|p| p.title());
                let panel = PanelKind::opened_by(action.as_ref()).map(PanelKind::title);
                if let Some(title) = page.or(panel) {
                    assert_eq!(name.as_ref(), title);
                    rows.push(title);
                }
            }
        }
        assert_eq!(rows.len(), PanelKind::ALL.len() + PageKind::ALL.len());
    }

    /// Every row that opens something more ends in "…", never in three dots, and no row spells its state.
    #[test]
    fn the_rows_are_written_alike() {
        fn all(items: &[MenuItem], seen: &mut Vec<String>) {
            for item in items {
                match item {
                    MenuItem::Action { name, .. } => seen.push(name.to_string()),
                    MenuItem::Submenu(menu) => all(&menu.items, seen),
                    _ => {}
                }
            }
        }
        let mut names = Vec::new();
        for menu in menus(&[], RunState::default()) {
            all(&menu.items, &mut names);
        }
        for name in names {
            assert!(
                !name.contains("...") && !name.ends_with(": On") && !name.ends_with(": Off"),
                "{name}"
            );
            assert!(
                !name
                    .to_lowercase()
                    .replace("subgraph", "")
                    .contains("graph"),
                "{name}"
            );
        }
    }
}
