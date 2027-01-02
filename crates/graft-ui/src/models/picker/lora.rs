//! The rows of the picker of a LoRA input: each LoRA with the picture beside it, its base model and its trigger words
//! (from the sidecars beside each file and its safetensors metadata, which the picker reads off the window's thread), as
//! a list or a grid. The search also finds trigger words (`search_words`).

use gpui_kit::*;
use graft_registry::sidecar;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::ops::Range;
use std::path::Path;

use super::view::{ModelPicker, info_button};
use crate::models::controls::small;
use crate::models::library::installed;
use crate::popup;
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

/// Cards per line in the grid (the picker popover has a fixed width).
pub(crate) const GRID_COLUMNS: usize = 3;
/// Trigger words shown on a list row (all of them are in the tooltip).
const ROW_WORDS: usize = 4;

/// The list or grid choice, kept for the session.
#[derive(Default)]
struct LoraView {
    grid: bool,
}

impl Global for LoraView {}

/// Text the search box matches for a LoRA besides its name: its trigger words and base model.
pub(super) fn search_words(info: &sidecar::ModelInfo) -> String {
    let mut words = info.trigger_words().join(" ");
    if let Some(b) = &info.base_model {
        words.push(' ');
        words.push_str(b);
    }
    words.to_lowercase()
}

fn grid(cx: &App) -> bool {
    cx.try_global::<LoraView>().is_some_and(|v| v.grid)
}

#[cfg(test)]
pub(crate) fn set_grid(grid: bool, cx: &mut App) {
    cx.set_global(LoraView { grid });
}

/// How high a line of the grid is: the picture, the name and the base model.
pub(super) fn grid_height() -> Pixels {
    theme::px_size(tk::Size::ImageThumbnail) + theme::scaled(tk::library::TABLE_ROW)
}

/// The picture beside the file, else the icon of a LoRA. Until the notes are read, the one the library knows.
fn preview(
    picker: &ModelPicker,
    path: &Path,
    side: f32,
    window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    let picture = match picker.notes.get(path) {
        Some(info) => info.preview.as_deref(),
        None => picker.pictures.get(path).map(|p| p.as_path()),
    };
    installed::picture_or_kind(picture, "lora", side, window, cx)
}

/// The trigger words of a LoRA, none until its notes are read.
fn trigger_words(picker: &ModelPicker, path: &Path) -> Vec<String> {
    picker
        .notes
        .get(path)
        .map(|info| info.trigger_words())
        .unwrap_or_default()
}

pub(super) fn list_row(
    picker: &ModelPicker,
    ix: usize,
    window: &mut Window,
    cx: &mut Context<ModelPicker>,
) -> Stateful<Div> {
    let row = &picker.rows[picker.visible[ix]];
    let words = trigger_words(picker, &row.entry.path);
    let read = picker.notes.contains_key(&row.entry.path);
    let tip = SharedString::from(match words.is_empty() {
        true if read => format!("{}\nNo trigger words", row.entry.name),
        true => row.entry.name.clone(),
        false => format!("{}\nTrigger words: {}", row.entry.name, words.join(", ")),
    });
    let line = match words.is_empty() {
        true => None,
        false => Some(words.iter().take(ROW_WORDS).cloned().collect::<Vec<_>>()),
    };
    let name = row.leaf.strip_suffix(".safetensors").unwrap_or(&row.leaf);
    let entry = row.entry.clone();
    let picture = preview(
        picker,
        &row.entry.path,
        tk::library::TILE_DOWNLOAD,
        window,
        cx,
    );
    picker
        .frame(ix, &row.leaf, picker.is_current(row))
        .size_full()
        .px(crate::rows::inset())
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
        .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
        .child(picture)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(div().truncate().child(name.to_owned()))
                .child(small(picker.about(row), tk::ColorRole::Muted).truncate())
                .children(line.map(|w| small(w.join(", "), tk::ColorRole::Muted).truncate())),
        )
        .child(
            div()
                .flex_none()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(size_label(row.entry.size)),
        )
        .child(info_button(ix, &row.entry.path, cx))
}

pub(super) fn grid_line(
    picker: &ModelPicker,
    range: Range<usize>,
    window: &mut Window,
    cx: &mut Context<ModelPicker>,
) -> Div {
    let empty = GRID_COLUMNS - range.len();
    let mut cards = Vec::new();
    for ix in range {
        let row = &picker.rows[picker.visible[ix]];
        let words = trigger_words(picker, &row.entry.path);
        let tip = SharedString::from(match words.is_empty() {
            true => row.entry.name.clone(),
            false => format!("{}\nTrigger words: {}", row.entry.name, words.join(", ")),
        });
        let entry = row.entry.clone();
        let arch = row.entry.detected.arch.as_ref();
        let arch = arch.map(|a| crate::models::arch_label(a.as_str()));
        let side = tk::size(tk::Size::ImageThumbnail);
        let picture = preview(picker, &row.entry.path, side, window, cx);
        let name = row.leaf.strip_suffix(".safetensors").unwrap_or(&row.leaf);
        cards.push(
            picker
                .frame(ix, &row.leaf, picker.is_current(row))
                .flex_1()
                .min_w_0()
                .h_full()
                .p(theme::px_space(tk::Space::Xs))
                .flex()
                .flex_col()
                .items_center()
                .rounded(theme::px_radius(tk::Radius::Medium))
                .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
                .child(picture)
                .child(
                    div()
                        .w_full()
                        .truncate()
                        .text_center()
                        .type_role(tk::TypeRole::UiSmall)
                        .child(name.to_owned()),
                )
                .children(arch.map(|a| small(a, tk::ColorRole::Muted).truncate())),
        );
    }
    div()
        .size_full()
        .px(theme::px_space(tk::Space::S))
        .flex()
        .gap(theme::px_space(tk::Space::Xs))
        .children(cards)
        .children((0..empty).map(|_| div().flex_1()))
}

/// The files stand beside each other, [`GRID_COLUMNS`] in a line.
pub(super) fn in_grid(picker: &ModelPicker, cx: &App) -> bool {
    picker.is_lora() && grid(cx)
}

/// List or grid, beside the search.
pub(super) fn switch(cx: &mut Context<ModelPicker>) -> Div {
    let on = grid(cx);
    let press = |id: &'static str, label: &'static str, to: bool, cx: &mut Context<ModelPicker>| {
        text_button(id, label, on == to, true).on_click(cx.listener(move |_, _, _, cx| {
            cx.set_global(LoraView { grid: to });
            cx.notify();
        }))
    };
    div()
        .flex_none()
        .flex()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(press("lora-list", "List", false, cx))
        .child(press("lora-grid", "Grid", true, cx))
}
