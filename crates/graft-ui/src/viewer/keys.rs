//! Panel-local actions and their keys. They live in the `Outputs` key context, so they only act while
//! the panel has focus (the canvas keeps its own keys).

use gpui_kit::*;

use crate::actions::ctx;

actions!(
    graft_outputs,
    [PreviousOutput, NextOutput, CycleViewMode, FitOutput, ActualSize, ToggleGuides, DeleteOutput, BrushSmaller, BrushLarger, ToggleErase]
);

/// Bind the viewer's keys (called once from `run_with`).
pub fn install_keys(cx: &mut App) {
    // Not while the search field has the keyboard.
    let at = Some(ctx::OUTPUTS_KEYS);
    cx.bind_keys([
        KeyBinding::new("left", PreviousOutput, at),
        KeyBinding::new("right", NextOutput, at),
        KeyBinding::new("m", CycleViewMode, at),
        KeyBinding::new("f", FitOutput, at),
        KeyBinding::new("1", ActualSize, at),
        KeyBinding::new("g", ToggleGuides, at),
        KeyBinding::new("delete", DeleteOutput, at),
        KeyBinding::new("[", BrushSmaller, at),
        KeyBinding::new("]", BrushLarger, at),
        KeyBinding::new("e", ToggleErase, at),
    ]);
    // The 3D viewer's own keys, while it has the keyboard inside the panel.
    crate::media::mesh::install_keys(cx);
}
