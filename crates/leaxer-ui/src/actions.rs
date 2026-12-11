//! Actions, key contexts and the default keymap. Every shortcut in the app is one row of
//! [`bindings`]; panels declare which context they are in with `.key_context(ctx::…)`, so a binding
//! like Delete reaches the canvas but never a text field. `secondary` is Ctrl on Linux and Windows
//! and Cmd on macOS.

use gpui_kit::*;
use std::rc::Rc;

/// Key context names.
pub mod ctx {
    /// The root of the window: app-wide shortcuts.
    pub const SHELL: &str = "Shell";
    /// The node canvas: editing shortcuts.
    pub const CANVAS: &str = "Canvas";
    pub const INSPECTOR: &str = "Inspector";
    pub const OUTPUTS: &str = "Outputs";
    pub const QUEUE: &str = "Queue";
    pub const MODELS: &str = "Models";
    pub const LOG: &str = "Log";
    /// The add-node palette: arrows and Enter belong to its list.
    pub const PALETTE: &str = "Palette";
}

actions!(
    leaxer,
    [
        // File and app.
        Quit,
        NewDocument,
        OpenDocument,
        SaveDocument,
        SaveDocumentAs,
        // Layout.
        ToggleLeftDock,
        ToggleRightDock,
        ToggleBottomDock,
        ResetLayout,
        ShowGraph,
        ShowOutputs,
        ShowInspector,
        ShowQueue,
        ShowModels,
        ShowLog,
        // Run.
        RunGraph,
        CancelRun,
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
        // Canvas navigation.
        OpenPalette,
        ZoomIn,
        ZoomOut,
        ZoomReset,
        FitView,
        ToggleFrameOverlay,
    ]
);

/// One shortcut: keystroke, context, a human label for menus and the palette, and its action.
pub struct Shortcut {
    pub keys: &'static str,
    pub context: Option<&'static str>,
    pub label: &'static str,
    action: fn() -> Box<dyn Action>,
}

macro_rules! shortcut {
    ($keys:literal, $ctx:expr, $label:literal, $action:ident) => {
        Shortcut { keys: $keys, context: $ctx, label: $label, action: || Box::new($action) }
    };
}

/// The default keymap, one row per binding.
pub const SHORTCUTS: &[Shortcut] = &[
    shortcut!("secondary-q", None, "Quit", Quit),
    shortcut!("secondary-n", Some(ctx::SHELL), "New graph", NewDocument),
    shortcut!("secondary-o", Some(ctx::SHELL), "Open", OpenDocument),
    shortcut!("secondary-s", Some(ctx::SHELL), "Save", SaveDocument),
    shortcut!("secondary-shift-s", Some(ctx::SHELL), "Save as", SaveDocumentAs),
    shortcut!("secondary-b", Some(ctx::SHELL), "Toggle left dock", ToggleLeftDock),
    shortcut!("secondary-alt-b", Some(ctx::SHELL), "Toggle right dock", ToggleRightDock),
    shortcut!("secondary-j", Some(ctx::SHELL), "Toggle bottom dock", ToggleBottomDock),
    shortcut!("secondary-shift-0", Some(ctx::SHELL), "Reset layout", ResetLayout),
    shortcut!("secondary-1", Some(ctx::SHELL), "Show graph", ShowGraph),
    shortcut!("secondary-2", Some(ctx::SHELL), "Show inspector", ShowInspector),
    shortcut!("secondary-3", Some(ctx::SHELL), "Show outputs", ShowOutputs),
    shortcut!("secondary-4", Some(ctx::SHELL), "Show queue", ShowQueue),
    shortcut!("secondary-5", Some(ctx::SHELL), "Show models", ShowModels),
    shortcut!("secondary-6", Some(ctx::SHELL), "Show log", ShowLog),
    shortcut!("secondary-enter", Some(ctx::SHELL), "Run", RunGraph),
    shortcut!("secondary-.", Some(ctx::SHELL), "Cancel run", CancelRun),
    shortcut!("secondary-z", Some(ctx::CANVAS), "Undo", Undo),
    shortcut!("secondary-shift-z", Some(ctx::CANVAS), "Redo", Redo),
    shortcut!("secondary-y", Some(ctx::CANVAS), "Redo", Redo),
    shortcut!("secondary-x", Some(ctx::CANVAS), "Cut", Cut),
    shortcut!("secondary-c", Some(ctx::CANVAS), "Copy", Copy),
    shortcut!("secondary-v", Some(ctx::CANVAS), "Paste", Paste),
    shortcut!("secondary-d", Some(ctx::CANVAS), "Duplicate", Duplicate),
    shortcut!("delete", Some(ctx::CANVAS), "Delete", Delete),
    shortcut!("backspace", Some(ctx::CANVAS), "Delete", Delete),
    shortcut!("secondary-a", Some(ctx::CANVAS), "Select all", SelectAll),
    shortcut!("escape", Some(ctx::CANVAS), "Clear selection", ClearSelection),
    shortcut!("secondary-g", Some(ctx::CANVAS), "Group", GroupNodes),
    shortcut!("secondary-shift-g", Some(ctx::CANVAS), "Ungroup", UngroupNodes),
    shortcut!("shift-a", Some(ctx::CANVAS), "Add node", OpenPalette),
    shortcut!("space", Some(ctx::CANVAS), "Add node", OpenPalette),
    shortcut!("secondary-=", Some(ctx::CANVAS), "Zoom in", ZoomIn),
    shortcut!("secondary--", Some(ctx::CANVAS), "Zoom out", ZoomOut),
    shortcut!("secondary-0", Some(ctx::CANVAS), "Zoom to 100 %", ZoomReset),
    shortcut!("f", Some(ctx::CANVAS), "Fit view", FitView),
    shortcut!("secondary-alt-f", Some(ctx::CANVAS), "Frame-time overlay", ToggleFrameOverlay),
];

/// Build the key bindings, one per [`SHORTCUTS`] row (`secondary` resolves against the host OS).
pub fn bindings(cx: &App) -> Vec<KeyBinding> {
    SHORTCUTS
        .iter()
        .map(|s| {
            let context = s.context.map(|c| Rc::new(KeyBindingContextPredicate::parse(c).expect("valid context")));
            KeyBinding::load(s.keys, (s.action)(), context, false, None, cx).expect("valid keystroke")
        })
        .collect()
}

pub fn install(cx: &mut App) {
    let bindings = bindings(cx);
    cx.bind_keys(bindings);
}
