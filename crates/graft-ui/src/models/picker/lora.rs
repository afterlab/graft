//! The LoRA picker (Z2): the picker popover of a LoRA input lists every LoRA with its preview image,
//! base model badges and trigger words (read from the sidecars beside each file and its safetensors
//! metadata, `graft_registry::sidecar`, cached per file), as a list or a grid of previews. The
//! search box also matches trigger words (`search_words`).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_registry::sidecar;
use graft_tokens as tk;
use std::path::Path;

use super::super::panel::{Mode, ModelsPanel};
use super::super::view::Row;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, text_button};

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

/// Whether the panel is a picker for LoRA files.
pub(crate) fn is_lora_picker(panel: &ModelsPanel) -> bool {
    matches!(&panel.mode, Mode::Picker { kind, .. } if kind == "lora")
}

/// Text the search box matches for a LoRA besides its name: its trigger words and base model.
pub(crate) fn search_words(kind: &str, path: &Path) -> String {
    if kind != "lora" {
        return String::new();
    }
    let info = sidecar::read_cached(path);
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

fn preview(path: &Path, side: tk::Size) -> Div {
    let frame = div()
        .size(theme::px_size(side))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Small))
        .overflow_hidden()
        .bg(theme::color(tk::ColorRole::Field));
    match sidecar::read_cached(path).preview.clone() {
        Some(p) => frame.child(img(p).size_full().object_fit(ObjectFit::Cover)),
        None => frame.child(icon(Icon::Image, tk::Size::IconSmall, tk::ColorRole::Faint)),
    }
}

fn selected(panel: &ModelsPanel, row: &Row) -> bool {
    matches!(&panel.mode, Mode::Picker { current, .. } if current.as_deref() == Some(row.entry.name.as_str()))
}

fn words_line(words: &[String]) -> Div {
    words.iter().take(ROW_WORDS).fold(
        div()
            .flex()
            .gap(theme::px_space(tk::Space::Xxs))
            .overflow_hidden(),
        |d, w| d.child(chip(w.clone(), tk::ColorRole::Muted)),
    )
}

fn list_row(panel: &ModelsPanel, ix: usize, cx: &mut Context<ModelsPanel>) -> Stateful<Div> {
    let row = &panel.rows[panel.visible[ix]];
    let info = sidecar::read_cached(&row.entry.path);
    let words = info.trigger_words();
    let tip: SharedString = if words.is_empty() {
        "No trigger words".into()
    } else {
        format!("Trigger words: {}", words.join(", ")).into()
    };
    let badges = row.badges.iter().fold(
        div()
            .flex_none()
            .flex()
            .gap(theme::px_space(tk::Space::Xxs)),
        |d, b| d.child(chip(b.text.clone(), b.ink)),
    );
    let base = info
        .base_model
        .clone()
        .filter(|b| !row.badges.iter().any(|x| x.text.eq_ignore_ascii_case(b)));
    let entry = row.entry.clone();
    crate::rows::ringed(div().id(("lora-row", ix)), panel.cursor == Some(ix))
        .role(Role::ListBoxOption)
        .aria_label(SharedString::from(row.leaf.clone()))
        .aria_selected(selected(panel, row))
        .debug_selector(|| format!("pick-file-{ix}"))
        .w_full()
        .h(theme::px_size(tk::Size::ImageThumbnail))
        .px(theme::px_space(tk::Space::S))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .cursor_pointer()
        .when(selected(panel, row), |d| {
            d.bg(theme::hsla(tk::selection_wash()))
        })
        .when_some(panel.ring_fill(ix), |d, fill| d.bg(fill))
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        .tooltip(move |window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
        })
        .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
        .child(preview(&row.entry.path, tk::Size::ModelsRow))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .type_role(tk::TypeRole::Ui)
                                .child(row.leaf.clone()),
                        )
                        .child(badges)
                        .children(base.map(|b| chip(b, tk::ColorRole::Accent)))
                        .child(crate::models::render::info_button(ix, &row.entry.path, cx)),
                )
                .child(words_line(&words))
                .child(
                    div()
                        .truncate()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Faint))
                        .child(row.folder.clone()),
                ),
        )
}

fn grid_line(panel: &ModelsPanel, line: usize, cx: &mut Context<ModelsPanel>) -> Stateful<Div> {
    let start = line * GRID_COLUMNS;
    let end = (start + GRID_COLUMNS).min(panel.visible.len());
    let cards = (start..end).map(|ix| {
        let row = &panel.rows[panel.visible[ix]];
        let words = sidecar::read_cached(&row.entry.path).trigger_words();
        let tip: SharedString = format!(
            "{}{}",
            row.entry.name,
            if words.is_empty() {
                String::new()
            } else {
                format!("\nTrigger words: {}", words.join(", "))
            }
        )
        .into();
        let entry = row.entry.clone();
        let arch = row
            .badges
            .iter()
            .find(|b| b.ink == tk::ColorRole::Accent)
            .cloned();
        crate::rows::ringed(div().id(("lora-card", ix)), panel.cursor == Some(ix))
            .role(Role::ListBoxOption)
            .aria_label(SharedString::from(row.leaf.clone()))
            .aria_selected(selected(panel, row))
            .debug_selector(|| format!("pick-file-{ix}"))
            .flex_1()
            .min_w_0()
            .p(theme::px_space(tk::Space::Xxs))
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::Xxs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .cursor_pointer()
            .when(selected(panel, row), |d| {
                d.bg(theme::hsla(tk::selection_wash()))
            })
            .when_some(panel.ring_fill(ix), |d, fill| d.bg(fill))
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .tooltip(move |window, cx| {
                gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
            })
            .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
            .child(preview(&row.entry.path, tk::Size::ImageThumbnail))
            .child(
                div()
                    .w_full()
                    .truncate()
                    .type_role(tk::TypeRole::UiSmall)
                    .child(row.leaf.clone()),
            )
            .children(arch.map(|b| chip(b.text, b.ink)))
    });
    div()
        .id(("lora-line", line))
        .w_full()
        .px(theme::px_space(tk::Space::S))
        .flex()
        .gap(theme::px_space(tk::Space::Xxs))
        .children(cards)
}

/// The rows stand beside each other, [`GRID_COLUMNS`] in a line.
pub(crate) fn in_grid(panel: &ModelsPanel, cx: &App) -> bool {
    is_lora_picker(panel) && grid(cx)
}

/// The view switch over the list.
fn switch(cx: &mut Context<ModelsPanel>) -> Div {
    let on = grid(cx);
    div()
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .px(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::Xxs))
        .child(
            text_button("lora-list", "List", !on, true).on_click(cx.listener(|_, _, _, cx| {
                cx.set_global(LoraView { grid: false });
                cx.notify();
            })),
        )
        .child(
            text_button("lora-grid", "Grid", on, true).on_click(cx.listener(|_, _, _, cx| {
                cx.set_global(LoraView { grid: true });
                cx.notify();
            })),
        )
}

/// The picker body for LoRA files: the view switch and the list or grid of the visible rows.
pub(crate) fn body(panel: &mut ModelsPanel, cx: &mut Context<ModelsPanel>) -> AnyElement {
    let on = grid(cx);
    let columns = if on { GRID_COLUMNS } else { 1 };
    if std::mem::replace(&mut panel.columns, columns) != columns {
        panel.show_ring(ScrollStrategy::Center);
    }
    let lines = if on {
        panel.visible.len().div_ceil(GRID_COLUMNS)
    } else {
        panel.visible.len()
    };
    let list = uniform_list(
        "lora-list",
        lines,
        cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
            range
                .map(|ix| {
                    if on {
                        grid_line(this, ix, cx)
                    } else {
                        list_row(this, ix, cx)
                    }
                })
                .collect::<Vec<_>>()
        }),
    )
    .track_scroll(&panel.scroll)
    .flex_1()
    .min_h_0();
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .child(switch(cx))
        .child(crate::pick_list::scrolling(list, &panel.scroll))
        .into_any_element()
}
