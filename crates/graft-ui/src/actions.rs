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
    pub const CANVAS_KEYS: &str = "Canvas && !Input && !CanvasMenu";
    pub const OUTPUTS: &str = "Outputs";
    /// The Outputs panel while its search field does not have focus.
    pub const OUTPUTS_KEYS: &str = "Outputs && !Input";
    pub const QUEUE: &str = "Queue";
    pub const MODELS: &str = "Models";
    pub const LOG: &str = "Log";
    /// The start screen: a modal-ish full-content view.
    pub const START: &str = "Start";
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
        SaveDocument,
        SaveDocumentAs,
        ImportWorkflowPng,
        ExportWorkflow,
        ExportWorkflowWithPlugins,
        // Workflow tabs.
        CloseWorkflow,
        NextWorkflow,
        PreviousWorkflow,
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
        ShowFrames,
        ShowOutputs,
        ShowQueue,
        ShowModels,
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
        // Floating overlays (Models dialog, loader picker).
        CloseOverlay,
        PickLoaderModel,
        // Run.
        RunGraph,
        RunUntilCancelled,
        RunToSelected,
        CancelRun,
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
        ToggleSnap,
        ToggleGrid,
        // Arrow keys: move the selection one grid cell.
        NudgeLeft,
        NudgeRight,
        NudgeUp,
        NudgeDown,
    ]
);

/// Open Preferences at a page: Edit > Preferences… (Ctrl+,), Window > Approvals…, Help > Keyboard
/// Shortcuts… and Connect an AI Agent (MCP)…, the status bar's Approvals and Agent items, the start screen's
/// agent line and the Models empty states. With Preferences open it shows that page.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct ShowPreferences {
    pub page: crate::prefs::Page,
}

/// Run > Run Count > a number, and the Run widget's count: how many runs Run queues for the workflow on screen.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct SetRunCount {
    pub count: u32,
}

/// View > Run Widget Position > a place: where the floating Run widget sits.
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct SetRunDock {
    pub dock: crate::canvas::RunDock,
}

/// File > Open Recent > a workflow: opens it like File > Open (the tab it already has, if any).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenRecent {
    pub path: std::path::PathBuf,
}

/// Open this graph as a new workflow tab (a template of the Workflows panel; nothing is on disk yet).
#[derive(Clone, Debug, PartialEq, Action)]
#[action(namespace = graft, no_json)]
pub struct OpenGraph {
    pub graph: std::sync::Arc<graft_graph::GraphDoc>,
}

/// One shortcut: keystroke, context, a human label for menus and the palette, and its action.
pub struct Shortcut {
    pub keys: &'static str,
    pub context: Option<&'static str>,
    pub label: &'static str,
    action: fn() -> Box<dyn Action>,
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
    shortcut!("secondary-n", Some(ctx::SHELL), "New graph", NewDocument),
    shortcut!("secondary-t", Some(ctx::SHELL), "New graph", NewDocument),
    shortcut!("secondary-o", Some(ctx::SHELL), "Open", OpenDocument),
    shortcut!("secondary-s", Some(ctx::SHELL), "Save", SaveDocument),
    shortcut!("secondary-shift-s", Some(ctx::SHELL), "Save as", SaveDocumentAs),
    shortcut!("secondary-j", Some(ctx::SHELL), "Bottom Panel", ToggleBottomPanel),
    shortcut!("secondary-b", Some(ctx::SHELL), "Left Sidebar", ToggleLeftSidebar),
    shortcut!("secondary-alt-b", Some(ctx::SHELL), "Right Sidebar", ToggleRightSidebar),
    // The Window menu's order: Graph, Queue, Outputs, Log, then Models.
    shortcut!("secondary-1", Some(ctx::SHELL), "Show graph", ShowGraph),
    shortcut!("secondary-2", Some(ctx::SHELL), "Show queue", ShowQueue),
    shortcut!("secondary-3", Some(ctx::SHELL), "Show outputs", ShowOutputs),
    shortcut!("secondary-4", Some(ctx::SHELL), "Show log", ShowLog),
    shortcut!("secondary-5", Some(ctx::SHELL), "Show models", ShowModels),
    shortcut!("secondary-6", Some(ctx::SHELL), "Show workflows", ShowWorkflows),
    shortcut!("secondary-8", Some(ctx::SHELL), "Show frames", ShowFrames),
    shortcut!("secondary-w", Some(ctx::SHELL), "Close workflow", CloseWorkflow),
    shortcut!("ctrl-tab", Some(ctx::SHELL), "Next workflow", NextWorkflow),
    shortcut!("ctrl-shift-tab", Some(ctx::SHELL), "Previous workflow", PreviousWorkflow),
    shortcut!("secondary-shift-i", Some(ctx::SHELL), "Import workflow from PNG", ImportWorkflowPng),
    shortcut!("secondary-shift-e", Some(ctx::SHELL), "Export workflow", ExportWorkflow),
    shortcut!("secondary-alt-i", Some(ctx::CANVAS), "Interface and recipe", EditInterface),
    shortcut!("secondary-shift-n", Some(ctx::SHELL), "Start screen", ShowStart),
    shortcut!("secondary-,", Some(ctx::SHELL), "Preferences", ShowPreferences { page: crate::prefs::Page::General }),
    shortcut!("secondary-shift-a", Some(ctx::SHELL), "Approvals", ShowPreferences { page: crate::prefs::Page::Approvals }),
    shortcut!("secondary-shift-p", Some(ctx::SHELL), "Python setup", ShowSetup),
    shortcut!("escape", Some(ctx::SHELL), "Close Preferences, a dialog or the picker", CloseOverlay),
    shortcut!("secondary-7", Some(ctx::SHELL), "Choose the model of the selected loader node", PickLoaderModel),
    shortcut!("secondary-enter", Some(ctx::SHELL), "Run", RunGraph),
    shortcut!("secondary-shift-enter", Some(ctx::SHELL), "Run to selected", RunToSelected),
    shortcut!("secondary-.", Some(ctx::SHELL), "Cancel run", CancelRun),
    shortcut!("secondary-shift-m", Some(ctx::SHELL), "Free VRAM", FreeVram),
    shortcut!("secondary-alt-p", Some(ctx::SHELL), "Plugins", ShowPlugins),
    shortcut!("secondary-shift-r", Some(ctx::SHELL), "Reload plugins", ReloadPlugins),
    shortcut!("secondary-z", Some(ctx::CANVAS), "Undo", Undo),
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
    shortcut!("secondary-g", Some(ctx::CANVAS), "Convert to Subgraph", GroupNodes),
    shortcut!("f1", Some(ctx::CANVAS_KEYS), "Node help", crate::help::ShowNodeHelp),
    shortcut!("secondary-shift-g", Some(ctx::CANVAS), "Unpack Subgraph", UngroupNodes),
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
    shortcut!("enter", Some(ctx::CANVAS_KEYS), "Open the subgraph socket", OpenSocket),
    shortcut!("alt-up", Some(ctx::CANVAS_KEYS), "Move socket up", SocketUp),
    shortcut!("alt-down", Some(ctx::CANVAS_KEYS), "Move socket down", SocketDown),
    shortcut!("shift-a", Some(ctx::CANVAS_KEYS), "Add node", OpenPalette),
    shortcut!("space", Some(ctx::CANVAS_KEYS), "Add node", OpenPalette),
    shortcut!("secondary-f", Some(ctx::CANVAS), "Find node", FindNode),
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
    SHORTCUTS.iter().filter(|s| (s.action)().partial_eq(action)).map(crate::prefs::keymap::effective).find(|k| !k.is_empty()).map(|k| keys_text(&k))
}

/// Build the key bindings, one per [`SHORTCUTS`] row (`secondary` resolves against the host OS).
pub fn bindings(cx: &App) -> Vec<KeyBinding> {
    #[cfg(feature = "dev")]
    let rows = SHORTCUTS.iter().chain(DEV_SHORTCUTS);
    #[cfg(not(feature = "dev"))]
    let rows = SHORTCUTS.iter();
    rows
        .filter_map(|s| {
            let keys = crate::prefs::keymap::effective(s);
            if keys.is_empty() {
                return None;
            }
            let context = s.context.map(|c| Rc::new(KeyBindingContextPredicate::parse(c).expect("valid context")));
            // A keymap file's keys that gpui rejects fall back to the default.
            KeyBinding::load(&keys, (s.action)(), context.clone(), false, None, cx).or_else(|_| KeyBinding::load(s.keys, (s.action)(), context, false, None, cx)).ok()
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