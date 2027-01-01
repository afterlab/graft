//! Actions, key contexts and the default keymap. Every shortcut in the app is one row of
//! [`bindings`]; panels declare which context they are in with `.key_context(ctx::…)`. Node cards put
//! text fields inside the canvas, so canvas keys without a modifier (F, Space, Shift+A, Delete,
//! Escape) use [`ctx::CANVAS_KEYS`] and never fire while a text field has focus. `secondary` is Ctrl on Linux and Windows
//! and Cmd on macOS.

use gpui_kit::*;
use std::rc::Rc;

/// Key context names.
pub mod ctx {
    /// The root of the window: app-wide shortcuts.
    pub const SHELL: &str = "Shell";
    /// The node canvas: editing shortcuts.
    pub const CANVAS: &str = "Canvas";
    /// The canvas while no text field in it has focus: for bindings without a modifier, which
    /// would otherwise take keystrokes from a node card's field. `Input` is the key context of
    /// gpui-kit's text input (also inside its number input); `!` checks the whole context stack.
    pub const CANVAS_KEYS: &str = "Canvas && !Input && !CanvasMenu && !TreeRow";
    /// A row that folds inside something else: the arrow keys open, close and leave it.
    pub const TREE_ROW: &str = "TreeRow";
    pub const OUTPUTS: &str = "Outputs";
    /// The Outputs panel while its search field does not have focus.
    pub const OUTPUTS_KEYS: &str = "Outputs && !Input";
    /// The same while no button of the panel has the keyboard: for Enter and Space, which press a button.
    pub const OUTPUTS_FREE: &str = "Outputs && !Input && !OutputsButton";
    pub const OUTPUTS_BUTTON: &str = "OutputsButton";
    /// The Assets tab while none of its text fields has focus.
    pub const ASSETS_KEYS: &str = "Assets && !Input";
    pub const QUEUE: &str = "Queue";
    pub const MODELS: &str = "Models";
    pub const LOG: &str = "Log";
    pub const ASSISTANT: &str = "Assistant";
    /// The start screen: a modal-ish full-content view.
    pub const START: &str = "Start";
    /// An open dialog: the shortcuts of the window rest while it has the keyboard.
    pub const DIALOG: &str = "GraftDialog";
    /// The add-node palette: arrows and Enter belong to its list.
    pub const PALETTE: &str = "Palette";
}

actions!(
    graft,
    [
        // File and app.
        Quit,
        NewDocument,
        OpenDocument,
        // A folder joins the tree of the Workflows panel.
        OpenFolder,
        SaveDocument,
        SaveDocumentAs,
        // The workflow on screen as a template of the user's own.
        SaveAsTemplate,
        ImportWorkflow,
        ExportWorkflow,
        ExportWorkflowWithPlugins,
        // Workflow tabs.
        CloseWorkflow,
        CloseOtherWorkflows,
        CloseWorkflowsToTheLeft,
        CloseWorkflowsToTheRight,
        CloseSavedWorkflows,
        CloseAllWorkflows,
        ReopenClosedWorkflow,
        NextWorkflow,
        PreviousWorkflow,
        // The switcher (most recently used first), and back and forward through the workflows visited.
        SwitchWorkflow,
        SwitchWorkflowBack,
        // Help > Find an Action…: the list of everything Graft can do, and of its settings.
        FindAction,
        WorkflowBack,
        WorkflowForward,
        PinWorkflow,
        RenameWorkflow,
        DuplicateWorkflow,
        CopyWorkflowPath,
        ShowWorkflowInFolder,
        // Graph menu: the interface and recipe dialog, and Validate (the checks Run makes, without running).
        EditInterface,
        ValidateGraph,
        // Layout.
        ToggleBottomPanel,
        ToggleLeftSidebar,
        ToggleRightSidebar,
        ResetLayout,
        ShowGraph,
        ShowWorkflows,
        ShowTemplates,
        ShowOutputs,
        // The selected output over the whole window; again: back.
        ToggleFullView,
        ShowQueue,
        ShowModels,
        // The Model library, a tab beside the workflows.
        ShowModelLibrary,
        // The user's own files under a name, a tab too; and a new one.
        ShowAssets,
        AddAsset,
        // The Assistant panel, with the cursor in its box; from there it closes the panel.
        ShowAssistant,
        ShowPlugins,
        ShowLog,
        // Start screen, setup, Help.
        ShowStart,
        ShowSetup,
        ShowAbout,
        OpenDocumentation,
        // Help > Check for Updates… and the status bar's update notice.
        CheckForUpdates,
        RestartToUpdate,
        // Floating overlays (the loader picker).
        CloseOverlay,
        PickLoaderModel,
        // Run.
        RunGraph,
        // Once, whatever the Run count says.
        RunOnce,
        RunUntilCancelled,
        RunToSelected,
        // Stop: the runs of the workflow on screen, with a question when there are several.
        CancelRun,
        // Every run that waits or goes, whoever queued it.
        CancelAllRuns,
        // The run that goes now, and all runs of its batch.
        CancelThisRun,
        CancelThisBatch,
        // No further run starts until Resume; the one that goes ends.
        PauseQueue,
        ResumeQueue,
        // Puts back what is missing of Graft's own Python and tries it: the runs that wait for it go on.
        RepairPython,
        // What was cancelled last, queued again.
        BringBackRuns,
        // Run menu: memory control. Window menu: the Plugins window and Reload Plugins.
        FreeVram,
        UnloadAllModels,
        ClearResults,
        ReloadPlugins,
        // Edit (canvas context).
        Undo,
        Redo,
        Cut,
        Copy,
        Paste,
        Duplicate,
        Delete,
        SelectAll,
        ClearSelection,
        GroupNodes,
        UngroupNodes,
        FrameSelection,
        AlignToGrid,
        // Graph > Tidy Up: the selection or the whole graph, laid out by its links.
        TidyUp,
        // Graph > New: the larger editor of a node's prompts.
        LargePrompt,
        BypassNodes,
        MuteNodes,
        // Node menu (canvas context).
        RenameNode,
        LockNodes,
        ResetNodeDefaults,
        CollapseNodes,
        DissolveNodes,
        // The parts of a list input, and the sockets of the open subgraph.
        AddPart,
        RemovePart,
        NextSocket,
        OpenSocket,
        NodeBefore,
        NodeAfter,
        SocketUp,
        SocketDown,
        // Canvas navigation: Add Node… (the catalog) and Find Node… (the nodes of the graph on screen).
        OpenPalette,
        FindNode,
        ZoomIn,
        ZoomOut,
        ZoomReset,
        FitView,
        // View › Wire style and View › Minimap.
        WireStyleSpline,
        WireStyleAngled,
        WireStyleStraight,
        ToggleMinimap,
        ToggleRunWidget,
        ToggleZoomControls,
        // Run > Run Count…: puts the keyboard in the Run widget's count field.
        FocusRunCount,
        ToggleSnap,
        ToggleGrid,
        // Arrow keys: move the selection one grid cell.
        NudgeLeft,
        NudgeRight,
        NudgeUp,
        NudgeDown,
    ]
);

/// Where Graph > Align takes the selected nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignHow {
    Left,
    CentreAcross,
    Right,
    Top,
    CentreDown,
    Bottom,
    SpaceAcross,
    SpaceDown,
}

impl AlignHow {
    pub const ALL: [AlignHow; 8] = [
        AlignHow::Left,
        AlignHow::CentreAcross,
        AlignHow::Right,
        AlignHow::Top,
        AlignHow::CentreDown,
        AlignHow::Bottom,
        AlignHow::SpaceAcross,
        AlignHow::SpaceDown,
    ];

    /// The menu row.
    pub fn label(self) -> &'static str {
        match self {
            AlignHow::Left => "Align Left",
            AlignHow::CentreAcross => "Align Centres in a Column",
            AlignHow::Right => "Align Right",
            AlignHow::Top => "Align Top",
            AlignHow::CentreDown => "Align Centres in a Row",
            AlignHow::Bottom => "Align Bottom",
            AlignHow::SpaceAcross => "Distribute Horizontally",
            AlignHow::SpaceDown => "Distribute Vertically",
        }
    }
}

/// Graph > Align > a way to line the selected nodes up.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct AlignNodes {
    pub how: AlignHow,
}

/// Open Preferences at a page: Edit > Preferences… (Ctrl+,), Window > Approvals…, Help > Keyboard
/// Shortcuts… and Connect an AI Agent (MCP)…, the status bar's Approvals and Agent items, the start screen's
/// agent line and the Models empty states. With Preferences open it shows that page.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct ShowPreferences {
    pub page: crate::prefs::Page,
}

/// "ISEKAI_KEY is not set" (a run's error): opens Preferences > Variables with that NAME ready to add.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct AddVariable {
    pub name: String,
}

/// Opens the Assistant with these words in its box and sends nothing: from a node, an error, the start screen.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct AskAssistant {
    pub text: String,
    /// The nodes of the workflow the words speak of, by id.
    pub nodes: Vec<String>,
}

/// View > Minimap Position > a corner: where the minimap and its controls box sit.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct SetMinimapPlace {
    pub place: crate::canvas::RunDock,
}

/// View > Run Widget Position > a place: where the floating Run widget sits.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct SetRunDock {
    pub dock: crate::canvas::RunDock,
}

/// Cancel these runs and no others (a card's Cancel, Remove in the Queue).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct CancelJobs {
    pub jobs: Vec<graft_engine::JobId>,
}

/// Show this run in the Queue (a line of the Log that tells of it).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct ShowRun {
    pub job: graft_engine::JobId,
}

/// Cancel all runs of this batch.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct CancelBatch {
    pub batch: u64,
}

/// Run these failed runs of the history once more, with their inputs and seeds.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct RunAgain {
    pub jobs: Vec<graft_engine::JobId>,
}

/// File > Open Recent > a workflow: opens it like File > Open (the tab it already has, if any).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenRecent {
    pub path: std::path::PathBuf,
}

/// Save the workflow in this file as a template: what its tab holds when it is open.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct SaveFileAsTemplate {
    pub path: std::path::PathBuf,
}

/// Add the node that loads this model file to the workflow on screen.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct UseModel {
    pub path: std::path::PathBuf,
}

/// Take one model out of memory: the environment of its worker, its key there, and its name.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct UnloadModel {
    pub env: String,
    pub key: String,
    pub label: String,
}

/// Open this graph as a new workflow tab (the workflow an output was made with, a subgraph taken out; nothing is
/// on disk yet).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenGraph {
    pub graph: std::sync::Arc<graft_graph::GraphDoc>,
}

/// The workflow a download was for, its files filled in: its tab when it is open, else a new one.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenPrepared {
    pub id: String,
}

/// A new workflow from a template of the Templates panel (nothing is on disk yet): in the preview tab, or in a
/// tab of its own, which is the preview tab when that shows this template already.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenTemplate {
    pub graph: std::sync::Arc<graft_graph::GraphDoc>,
    pub name: String,
    pub preview: bool,
}

/// The Model library at one of its places: a model, a section, the downloads, what fits an input.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenModelLibrary {
    pub place: crate::models::library::Place,
}

/// The Assets tab at one of its places: a type, a tag, what is deleted, an asset.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenAssets {
    pub place: crate::assets_tab::Place,
}

/// Show a workflow file in the preview tab (a single click in the Workflows panel).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct PreviewWorkflow {
    pub path: std::path::PathBuf,
}

/// Go to a tab by its place in the row, from 1.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct GoToWorkflow {
    pub number: usize,
}

/// One shortcut: keystroke, context, a human label for menus and the palette, and its action.
pub struct Shortcut {
    pub keys: &'static str,
    pub context: Option<&'static str>,
    pub label: &'static str,
    action: fn() -> Box<dyn Action>,
}

impl Shortcut {
    /// Whether the row runs `action`.
    pub fn runs(&self, action: &dyn Action) -> bool {
        (self.action)().partial_eq(action)
    }
}

macro_rules! shortcut {
    ($keys:literal, $ctx:expr, $label:literal, $action:expr) => {
        Shortcut { keys: $keys, context: $ctx, label: $label, action: || Box::new($action) }
    };
}

/// The default keymap, one row per binding.
pub const SHORTCUTS: &[Shortcut] = &[
    shortcut!("secondary-q", None, "Quit", Quit),
    // Menus show an action's first row: File > New shows Ctrl+N; Ctrl+T works too.
    shortcut!("secondary-n", Some(ctx::SHELL), "New workflow", NewDocument),
    shortcut!("secondary-t", Some(ctx::SHELL), "New workflow", NewDocument),
    shortcut!("secondary-o", Some(ctx::SHELL), "Open", OpenDocument),
    shortcut!("", Some(ctx::SHELL), "Open folder", OpenFolder),
    shortcut!("secondary-s", Some(ctx::SHELL), "Save", SaveDocument),
    shortcut!("secondary-shift-s", Some(ctx::SHELL), "Save as", SaveDocumentAs),
    shortcut!("", Some(ctx::SHELL), "Save as template", SaveAsTemplate),
    shortcut!("secondary-j", Some(ctx::SHELL), "Bottom panel", ToggleBottomPanel),
    shortcut!("secondary-b", Some(ctx::SHELL), "Left sidebar", ToggleLeftSidebar),
    shortcut!("secondary-alt-b", Some(ctx::SHELL), "Right sidebar", ToggleRightSidebar),
    // The Window menu's order: Canvas, Queue, Outputs, Log, Models, Workflows, Templates.
    shortcut!("secondary-1", Some(ctx::SHELL), "Show canvas", ShowGraph),
    shortcut!("secondary-2", Some(ctx::SHELL), "Show queue", ShowQueue),
    shortcut!("secondary-3", Some(ctx::SHELL), "Show outputs", ShowOutputs),
    shortcut!("f11", Some(ctx::SHELL), "Full view of the output", ToggleFullView),
    shortcut!("secondary-4", Some(ctx::SHELL), "Show log", ShowLog),
    shortcut!("secondary-5", Some(ctx::SHELL), "Show models", ShowModels),
    shortcut!("", Some(ctx::SHELL), "Model library", ShowModelLibrary),
        shortcut!("", Some(ctx::SHELL), "Assets", ShowAssets),
    shortcut!("secondary-i", Some(ctx::SHELL), "Show assistant", ShowAssistant),
    shortcut!("secondary-6", Some(ctx::SHELL), "Show workflows", ShowWorkflows),
    shortcut!("secondary-8", Some(ctx::SHELL), "Show templates", ShowTemplates),
    // The workflow tabs, with the Zed editor's keys where Graft had not given them away: Ctrl+1 to Ctrl+8 show
    // panels here, so a tab by its number is Alt with the digit (as in Zed on Linux and Windows). Rows without
    // keys can be given some in Preferences.
    shortcut!("secondary-w", Some(ctx::SHELL), "Close workflow", CloseWorkflow),
    shortcut!("secondary-alt-t", Some(ctx::SHELL), "Close other workflows", CloseOtherWorkflows),
    shortcut!("", Some(ctx::SHELL), "Close workflows to the left", CloseWorkflowsToTheLeft),
    shortcut!("", Some(ctx::SHELL), "Close workflows to the right", CloseWorkflowsToTheRight),
    shortcut!("", Some(ctx::SHELL), "Close saved workflows", CloseSavedWorkflows),
    shortcut!("", Some(ctx::SHELL), "Close all workflows", CloseAllWorkflows),
    shortcut!("secondary-shift-t", Some(ctx::SHELL), "Reopen closed workflow", ReopenClosedWorkflow),
    shortcut!("ctrl-tab", Some(ctx::SHELL), "Switch workflow, last used first", SwitchWorkflow),
    shortcut!("ctrl-shift-tab", Some(ctx::SHELL), "Switch workflow, backwards", SwitchWorkflowBack),
    shortcut!("ctrl-pagedown", Some(ctx::SHELL), "Next workflow", NextWorkflow),
    shortcut!("ctrl-pageup", Some(ctx::SHELL), "Previous workflow", PreviousWorkflow),
    shortcut!("secondary-alt--", Some(ctx::SHELL), "Back to the workflow before", WorkflowBack),
    shortcut!("secondary-alt-_", Some(ctx::SHELL), "Forward to the next workflow", WorkflowForward),
    shortcut!("alt-1", Some(ctx::SHELL), "Go to workflow 1", GoToWorkflow { number: 1 }),
    shortcut!("alt-2", Some(ctx::SHELL), "Go to workflow 2", GoToWorkflow { number: 2 }),
    shortcut!("alt-3", Some(ctx::SHELL), "Go to workflow 3", GoToWorkflow { number: 3 }),
    shortcut!("alt-4", Some(ctx::SHELL), "Go to workflow 4", GoToWorkflow { number: 4 }),
    shortcut!("alt-5", Some(ctx::SHELL), "Go to workflow 5", GoToWorkflow { number: 5 }),
    shortcut!("alt-6", Some(ctx::SHELL), "Go to workflow 6", GoToWorkflow { number: 6 }),
    shortcut!("alt-7", Some(ctx::SHELL), "Go to workflow 7", GoToWorkflow { number: 7 }),
    shortcut!("alt-8", Some(ctx::SHELL), "Go to workflow 8", GoToWorkflow { number: 8 }),
    shortcut!("alt-9", Some(ctx::SHELL), "Go to workflow 9", GoToWorkflow { number: 9 }),
    shortcut!("", Some(ctx::SHELL), "Pin or unpin workflow", PinWorkflow),
    shortcut!("", Some(ctx::SHELL), "Rename workflow", RenameWorkflow),
    shortcut!("", Some(ctx::SHELL), "Duplicate workflow", DuplicateWorkflow),
    shortcut!("", Some(ctx::SHELL), "Copy workflow path", CopyWorkflowPath),
    shortcut!("", Some(ctx::SHELL), "Show workflow in folder", ShowWorkflowInFolder),
    shortcut!("secondary-shift-i", Some(ctx::SHELL), "Import a workflow", ImportWorkflow),
    shortcut!("secondary-shift-e", Some(ctx::SHELL), "Export workflow", ExportWorkflow),
    shortcut!("secondary-alt-i", Some(ctx::CANVAS), "Interface and recipe", EditInterface),
    shortcut!("secondary-k", Some(ctx::SHELL), "Find an action or a setting", FindAction),
    shortcut!("secondary-shift-n", Some(ctx::SHELL), "Start page", ShowStart),
    shortcut!("secondary-,", Some(ctx::SHELL), "Preferences", ShowPreferences { page: crate::prefs::Page::General }),
    shortcut!("secondary-shift-a", Some(ctx::SHELL), "Approvals", ShowPreferences { page: crate::prefs::Page::Approvals }),
    shortcut!("secondary-shift-p", Some(ctx::SHELL), "Python setup", ShowSetup),
    shortcut!("escape", Some(ctx::SHELL), "Close Preferences, a dialog or the picker", CloseOverlay),
    shortcut!("secondary-7", Some(ctx::SHELL), "Choose the model of the selected loader node", PickLoaderModel),
    shortcut!("secondary-enter", Some(ctx::SHELL), "Run", RunGraph),
    shortcut!("", Some(ctx::SHELL), "Run once, whatever the count says", RunOnce),
    shortcut!("secondary-shift-enter", Some(ctx::SHELL), "Run to selected", RunToSelected),
    shortcut!("secondary-.", Some(ctx::SHELL), "Stop", CancelRun),
    shortcut!("", Some(ctx::SHELL), "Stop all runs", CancelAllRuns),
    shortcut!("", Some(ctx::SHELL), "Stop the run that goes now", CancelThisRun),
    shortcut!("", Some(ctx::SHELL), "Stop the batch that goes now", CancelThisBatch),
    shortcut!("", Some(ctx::SHELL), "Pause the queue after this run", PauseQueue),
    shortcut!("", Some(ctx::SHELL), "Resume the queue", ResumeQueue),
    shortcut!("", Some(ctx::SHELL), "Repair Python", RepairPython),
    shortcut!("", Some(ctx::SHELL), "Bring back the stopped runs", BringBackRuns),
    shortcut!("secondary-shift-m", Some(ctx::SHELL), "Free VRAM: move idle models from the graphics card to RAM", FreeVram),
    shortcut!("", Some(ctx::SHELL), "Unload all models from memory", UnloadAllModels),
    shortcut!("secondary-alt-p", Some(ctx::SHELL), "Plugins", ShowPlugins),
    shortcut!("secondary-shift-r", Some(ctx::SHELL), "Reload plugins", ReloadPlugins),
    shortcut!("secondary-z", Some(ctx::CANVAS), "Undo", Undo),
    shortcut!("secondary-z", Some(ctx::ASSETS_KEYS), "Undo the last change of an asset", Undo),
    shortcut!("secondary-v", Some(ctx::ASSETS_KEYS), "Add what was copied as an asset", Paste),
    shortcut!("secondary-shift-z", Some(ctx::CANVAS), "Redo", Redo),
    shortcut!("secondary-y", Some(ctx::CANVAS), "Redo", Redo),
    shortcut!("secondary-x", Some(ctx::CANVAS), "Cut", Cut),
    shortcut!("secondary-c", Some(ctx::CANVAS), "Copy", Copy),
    shortcut!("secondary-v", Some(ctx::CANVAS), "Paste", Paste),
    shortcut!("secondary-d", Some(ctx::CANVAS), "Duplicate", Duplicate),
    shortcut!("delete", Some(ctx::CANVAS_KEYS), "Delete", Delete),
    shortcut!("backspace", Some(ctx::CANVAS_KEYS), "Delete", Delete),
    shortcut!("secondary-a", Some(ctx::CANVAS), "Select all", SelectAll),
    shortcut!("escape", Some(ctx::CANVAS_KEYS), "Clear selection", ClearSelection),
    shortcut!("secondary-g", Some(ctx::CANVAS), "Convert to subgraph", GroupNodes),
    shortcut!("f1", Some(ctx::CANVAS_KEYS), "Node help", crate::help::ShowNodeHelp),
    shortcut!("secondary-shift-g", Some(ctx::CANVAS), "Unpack subgraph", UngroupNodes),
    shortcut!("secondary-shift-f", Some(ctx::CANVAS), "Frame selection", FrameSelection),
    shortcut!("secondary-shift-b", Some(ctx::CANVAS), "Bypass", BypassNodes),
    shortcut!("secondary-m", Some(ctx::CANVAS), "Mute", MuteNodes),
    shortcut!("f2", Some(ctx::CANVAS_KEYS), "Rename", RenameNode),
    shortcut!("secondary-l", Some(ctx::CANVAS), "Lock", LockNodes),
    shortcut!("alt-c", Some(ctx::CANVAS), "Collapse", CollapseNodes),
    shortcut!("shift-delete", Some(ctx::CANVAS_KEYS), "Dissolve", DissolveNodes),
    shortcut!("alt-a", Some(ctx::CANVAS), "Add part", AddPart),
    shortcut!("alt-shift-a", Some(ctx::CANVAS), "Remove last part", RemovePart),
    shortcut!("alt-i", Some(ctx::CANVAS), "Next subgraph socket", NextSocket),
    shortcut!("enter", Some(ctx::CANVAS_KEYS), "Edit the node's fields, or open the subgraph socket", OpenSocket),
    shortcut!("alt-left", Some(ctx::CANVAS_KEYS), "Go to the node wired into this one", NodeBefore),
    shortcut!("alt-right", Some(ctx::CANVAS_KEYS), "Go to the node this one is wired into", NodeAfter),
    shortcut!("alt-up", Some(ctx::CANVAS_KEYS), "Move socket up", SocketUp),
    shortcut!("alt-down", Some(ctx::CANVAS_KEYS), "Move socket down", SocketDown),
    shortcut!("shift-a", Some(ctx::CANVAS_KEYS), "Add node", OpenPalette),
    shortcut!("space", Some(ctx::CANVAS_KEYS), "Add node", OpenPalette),
    shortcut!("secondary-f", Some(ctx::CANVAS), "Find node", FindNode),
    shortcut!("secondary-e", Some(ctx::CANVAS), "Larger prompt editor", LargePrompt),
    shortcut!("secondary-=", Some(ctx::CANVAS), "Zoom in", ZoomIn),
    shortcut!("secondary--", Some(ctx::CANVAS), "Zoom out", ZoomOut),
    shortcut!("secondary-0", Some(ctx::CANVAS), "Zoom to 100%", ZoomReset),
    shortcut!("f", Some(ctx::CANVAS_KEYS), "Fit view", FitView),
    shortcut!("secondary-alt-m", Some(ctx::CANVAS), "Minimap", ToggleMinimap),
    shortcut!("secondary-alt-g", Some(ctx::CANVAS), "Snap to grid", ToggleSnap),
    shortcut!("secondary-alt-d", Some(ctx::CANVAS), "Show grid", ToggleGrid),
    shortcut!("secondary-h", Some(ctx::CANVAS), "Undo history", ToggleHistory),
    shortcut!("left", Some(ctx::CANVAS_KEYS), "Nudge left", NudgeLeft),
    shortcut!("right", Some(ctx::CANVAS_KEYS), "Nudge right", NudgeRight),
    shortcut!("up", Some(ctx::CANVAS_KEYS), "Nudge up", NudgeUp),
    shortcut!("down", Some(ctx::CANVAS_KEYS), "Nudge down", NudgeDown),
];

// View > Undo History: the list of edits on the canvas (Ctrl+H).
actions!(graft, [ToggleHistory]);

// The development examples' canvas harness (`--features dev`): the frame-time overlay.
#[cfg(feature = "dev")]
actions!(graft, [ToggleFrameOverlay]);

#[cfg(feature = "dev")]
const DEV_SHORTCUTS: &[Shortcut] = &[shortcut!("secondary-alt-f", Some(ctx::CANVAS), "Frame-time overlay", ToggleFrameOverlay)];

/// A keymap string ("secondary-shift-z") as a menu shows it ("Ctrl+Shift+Z").
pub fn keys_text(keys: &str) -> String {
    let part = |p: &str| match p {
        "secondary" if cfg!(target_os = "macos") => "Cmd".to_owned(),
        "secondary" => "Ctrl".to_owned(),
        // Named keys as short names, so a menu never repeats an item's label ("Delete").
        "delete" => "Del".to_owned(),
        "backspace" => "Backspace".to_owned(),
        "escape" => "Esc".to_owned(),
        other => {
            let mut c = other.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
        }
    };
    // The key itself may be "-" ("secondary--"): split off the modifiers, the rest is the key.
    let (mods, key) = match keys.strip_suffix('-') {
        Some(head) if head.is_empty() => ("", "-"),
        Some(head) => (head.strip_suffix('-').unwrap_or(head), "-"),
        None => keys.rsplit_once('-').unwrap_or(("", keys)),
    };
    mods.split('-').filter(|m| !m.is_empty()).chain(std::iter::once(key)).map(part).collect::<Vec<_>>().join("+")
}

/// The first shortcut bound to `action`, as a menu shows it.
pub fn action_shortcut(action: &dyn Action) -> Option<String> {
    SHORTCUTS.iter().filter(|s| s.runs(action)).map(crate::prefs::keymap::effective).find(|k| !k.is_empty()).map(|k| keys_text(&k))
}

/// Build the key bindings, one per [`SHORTCUTS`] row (`secondary` resolves against the host OS).
pub fn bindings(cx: &App) -> Vec<KeyBinding> {
    #[cfg(feature = "dev")]
    let rows = SHORTCUTS.iter().chain(DEV_SHORTCUTS);
    #[cfg(not(feature = "dev"))]
    let rows = SHORTCUTS.iter();
    // The keys the user chose are bound last, so they win over a default on the same keys.
    let (chosen, defaults): (Vec<&Shortcut>, Vec<&Shortcut>) = rows.partition(|s| crate::prefs::keymap::is_changed(s));
    defaults
        .into_iter()
        .chain(chosen)
        .filter_map(|s| {
            let keys = crate::prefs::keymap::effective(s);
            if keys.is_empty() {
                return None;
            }
            // Behind an open dialog nothing runs, closes or opens; Escape is the dialog's Cancel.
            let rests = s.context == Some(ctx::SHELL) && !(s.action)().partial_eq(&CloseOverlay);
            let context = s.context.map(|c| if rests { format!("{c} && !{}", ctx::DIALOG) } else { c.to_owned() });
            let context = context.map(|c| Rc::new(KeyBindingContextPredicate::parse(&c).expect("valid context")));
            // A keymap file's keys that gpui rejects fall back to the default.
            KeyBinding::load(&keys, (s.action)(), context.clone(), false, None, cx).or_else(|e| if s.keys.is_empty() { Err(e) } else { KeyBinding::load(s.keys, (s.action)(), context, false, None, cx) }).ok()
        })
        .collect()
}

thread_local! {
    /// The bindings that are not the app's own (the widget kit's, bound by `gpui_kit::init` before [`install`]):
    /// [`rebind`] clears the keymap and puts them back first.
    static BASE: std::cell::RefCell<Vec<KeyBinding>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn install(cx: &mut App) {
    crate::prefs::keymap::load();
    remember_base(cx);
    let bindings = bindings(cx);
    cx.bind_keys(bindings);
}

fn remember_base(cx: &App) {
    let base: Vec<KeyBinding> = cx.key_bindings().borrow().bindings().cloned().collect();
    BASE.with(|b| *b.borrow_mut() = base);
}

/// Binds every key again after the keymap changed (Preferences > Keyboard Shortcuts: Change, Unbind, Reset,
/// Import, Reset all), so a changed shortcut works at once: the kit's bindings, the app's shortcuts as the
/// keymap has them now, then the panels' own keys.
pub fn rebind(cx: &mut App) {
    let base = BASE.with(|b| b.borrow().clone());
    cx.clear_key_bindings();
    cx.bind_keys(base);
    let bindings = bindings(cx);
    cx.bind_keys(bindings);
    crate::viewer::install_keys(cx);
}

#[cfg(test)]
mod table_tests {
    use super::SHORTCUTS;
    use crate::prefs::keymap::id;
    use std::collections::HashSet;

    /// No two commands on the same default keys in one place, and no two rows one name in the keymap file.
    #[test]
    fn every_row_has_keys_and_a_name_of_its_own() {
        let (mut keys, mut names) = (HashSet::new(), HashSet::new());
        for s in SHORTCUTS {
            assert!(s.keys.is_empty() || keys.insert((s.context, s.keys)), "{} is taken: {}", s.keys, s.label);
            assert!(names.insert(id(s)), "{}", id(s));
        }
        let next = SHORTCUTS.iter().find(|s| s.label == "Next workflow").expect("a row");
        assert!(id(next).ends_with("|ctrl-tab"), "the name it had in 0.1.0-alpha.4");
    }
}

#[cfg(test)]
mod rebind_tests {
    use super::{Quit, SHORTCUTS, bindings, rebind, remember_base};
    use gpui_kit::{App, KeyBinding, KeybindingKeystroke, TestAppContext};

    /// The key sequences bound to Quit now.
    fn quit_keys(cx: &App) -> Vec<Vec<KeybindingKeystroke>> {
        cx.key_bindings().borrow().bindings_for_action(&Quit).map(|b| b.keystrokes().to_vec()).collect()
    }

    fn keys(text: &str, cx: &App) -> Vec<KeybindingKeystroke> {
        KeyBinding::load(text, Box::new(Quit), None, false, None, cx).expect("valid keys").keystrokes().to_vec()
    }

    #[gpui_kit::test]
    fn a_changed_shortcut_binds_at_once(cx: &mut TestAppContext) {
        cx.update(|cx| {
            gpui_kit::init(cx);
            remember_base(cx);
            let kit = cx.key_bindings().borrow().bindings().len();
            let app = bindings(cx);
            cx.bind_keys(app);
            crate::viewer::install_keys(cx);
            let total = cx.key_bindings().borrow().bindings().len();
            let quit = SHORTCUTS.iter().find(|s| (s.action)().partial_eq(&Quit)).expect("a Quit row");
            let (old, new) = (keys(quit.keys, cx), keys("secondary-alt-shift-k", cx));
            assert!(quit_keys(cx).contains(&old));

            crate::prefs::keymap::set_in_memory(quit, "secondary-alt-shift-k");
            rebind(cx);
            assert!(quit_keys(cx).contains(&new), "the new keys are bound");
            assert!(!quit_keys(cx).contains(&old), "the old keys are gone");
            assert_eq!(cx.key_bindings().borrow().bindings().len(), total, "the kit's and the panels' keys are kept");
            assert!(total > kit);

            crate::prefs::keymap::set_in_memory(quit, "");
            rebind(cx);
            assert!(quit_keys(cx).is_empty(), "unbound");

            crate::prefs::keymap::set_in_memory(quit, quit.keys);
            rebind(cx);
            assert!(quit_keys(cx).contains(&old), "reset");
        });
    }
}