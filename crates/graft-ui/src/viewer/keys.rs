//! Panel-local actions and their keys. They live in the `Outputs` key context, so they only act while
//! the panel has focus (the canvas keeps its own keys).

use gpui_kit::*;

use crate::actions::ctx;

actions!(
    graft_outputs,
    [
        PreviousOutput,
        NextOutput,
        OutputAbove,
        OutputBelow,
        FirstOutput,
        LastOutput,
        PageUp,
        PageDown,
        ExtendLeft,
        ExtendRight,
        ExtendUp,
        ExtendDown,
        ExtendToFirst,
        ExtendToLast,
        ChooseAll,
        KeepOutput,
        RejectOutput,
        UnmarkOutput,
        CopyImage,
        CopyFilePath,
        CycleViewMode,
        FitOutput,
        ActualSize,
        ToggleGuides,
        PlayPause,
        OpenOutput,
        DeleteOutput,
        Confirm,
        Leave,
        UndoEdit,
        RedoEdit,
        BrushSmaller,
        BrushLarger,
        ToggleErase
    ]
);

/// Bind the viewer's keys (called once from `run_with`).
pub fn install_keys(cx: &mut App) {
    // Not while the search field has the keyboard.
    let at = Some(ctx::OUTPUTS_KEYS);
    // Enter and Space press a button the Tab key is on.
    let free = Some(ctx::OUTPUTS_FREE);
    cx.bind_keys([
        KeyBinding::new("left", PreviousOutput, at),
        KeyBinding::new("right", NextOutput, at),
        KeyBinding::new("up", OutputAbove, at),
        KeyBinding::new("down", OutputBelow, at),
        KeyBinding::new("home", FirstOutput, at),
        KeyBinding::new("end", LastOutput, at),
        KeyBinding::new("pageup", PageUp, at),
        KeyBinding::new("pagedown", PageDown, at),
        KeyBinding::new("shift-left", ExtendLeft, at),
        KeyBinding::new("shift-right", ExtendRight, at),
        KeyBinding::new("shift-up", ExtendUp, at),
        KeyBinding::new("shift-down", ExtendDown, at),
        KeyBinding::new("shift-home", ExtendToFirst, at),
        KeyBinding::new("shift-end", ExtendToLast, at),
        KeyBinding::new("ctrl-a", ChooseAll, at),
        KeyBinding::new("k", KeepOutput, at),
        KeyBinding::new("x", RejectOutput, at),
        KeyBinding::new("u", UnmarkOutput, at),
        KeyBinding::new("ctrl-c", CopyImage, at),
        KeyBinding::new("ctrl-shift-c", CopyFilePath, at),
        KeyBinding::new("m", CycleViewMode, at),
        KeyBinding::new("f", FitOutput, at),
        KeyBinding::new("1", ActualSize, at),
        KeyBinding::new("g", ToggleGuides, at),
        KeyBinding::new("space", PlayPause, free),
        KeyBinding::new("o", OpenOutput, at),
        KeyBinding::new("delete", DeleteOutput, at),
        KeyBinding::new("enter", Confirm, free),
        KeyBinding::new("escape", Leave, at),
        KeyBinding::new("ctrl-z", UndoEdit, at),
        KeyBinding::new("ctrl-shift-z", RedoEdit, at),
        KeyBinding::new("ctrl-y", RedoEdit, at),
        KeyBinding::new("[", BrushSmaller, at),
        KeyBinding::new("]", BrushLarger, at),
        KeyBinding::new("e", ToggleErase, at),
    ]);
    // The 3D viewer's own keys, while it has the keyboard inside the panel.
    crate::media::mesh::install_keys(cx);
}
