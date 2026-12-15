//! The resident-model card: what every worker holds, one row per model with its tier, size and pin state,
//! an Unload button on each, then what the results kept for the next run hold, with Clear results, and Free
//! VRAM / Unload All Models underneath. It sits above the status bar,
//! under the VRAM and RAM readings, and follows them (hover to look, click to keep it open).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{Residency, Tier};
use graft_engine::{MemUse, ResidentModel, ResultsUse};
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use super::{Over, gib, nearly_full, size_text};
use crate::chrome;
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, text_button};

fn tier_rank(t: Tier) -> u8 {
    match t {
        Tier::Gpu => 0,
        Tier::Cpu => 1,
        Tier::Mmap => 2,
    }
}

fn tier_chip(t: Tier) -> Div {
    match t {
        Tier::Gpu => chip("VRAM", tk::ColorRole::Accent),
        Tier::Cpu => chip("RAM", tk::ColorRole::Muted),
        Tier::Mmap => chip("Disk", tk::ColorRole::Faint),
    }
}

/// "FLUX · 11.1 GB used of 24.0": one memory in the card's header.
fn total_text(name: &str, m: Option<MemUse>) -> String {
    match m {
        Some(m) => format!("{name} {} of {}", gib(m.used), gib(m.total)),
        None => format!("{name} —"),
    }
}

impl Shell {
    fn model_row(&self, ix: usize, m: &ResidentModel, cx: &mut Context<Self>) -> Div {
        let busy = self
            .memory
            .unloading
            .contains(&(m.env.clone(), m.key.clone()));
        let can = !m.in_use && !busy;
        let (env, key, label) = (m.env.clone(), m.key.clone(), m.label.clone());
        let state = if m.in_use {
            Some(chip("In use", tk::ColorRole::Accent))
        } else {
            match m.residency {
                Residency::KeepLoaded => Some(chip("Pinned", tk::ColorRole::Ok)),
                Residency::UnloadAfterUse => Some(chip("Unloads after use", tk::ColorRole::Faint)),
                Residency::Auto => None,
            }
        };
        // "dir/model.safetensors (UNet)": the file name without its folder, and the part of a checkpoint on its own.
        let shown = m.label.rsplit('/').next().unwrap_or(&m.label).to_owned();
        let (base, part) = match shown.rsplit_once(" (") {
            Some((b, p)) if p.ends_with(')') => {
                (b.to_owned(), Some(p.trim_end_matches(')').to_owned()))
            }
            _ => (shown, None),
        };
        let tip: SharedString = if m.in_use {
            "In use by the running node".into()
        } else if busy {
            "Unloading…".into()
        } else {
            "Unload this model".into()
        };
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .h(theme::px_size(tk::Size::Control))
            .child(
                div()
                    .w(theme::px_size(tk::Size::MemoryNameColumn))
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .type_role(tk::TypeRole::Ui)
                            .text_color(theme::color(tk::ColorRole::Foreground))
                            .child(base),
                    )
                    .children(part.map(|p| {
                        div()
                            .flex_none()
                            .whitespace_nowrap()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(p)
                    })),
            )
            .children(m.arch.clone().map(|a| chip(a, tk::ColorRole::Faint)))
            .child(tier_chip(m.tier))
            .child(
                div()
                    .w(theme::px_size(tk::Size::MemorySizeColumn))
                    .flex_none()
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(size_text(m.bytes)),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .justify_end()
                    .children(state),
            )
            .child(
                text_button(
                    ("unload-model", ix),
                    if busy { "Unloading…" } else { "Unload" },
                    false,
                    can,
                )
                .tooltip(move |window, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(tip.clone()).build(window, cx)
                })
                .when(can, |b| {
                    b.on_click(cx.listener(move |this, _, _, cx| {
                        this.unload_resident(env.clone(), key.clone(), label.clone(), cx)
                    }))
                }),
            )
    }

    /// The results kept for the next run: how many, the memory they hold of what they may hold, and Clear.
    fn results_row(&self, r: ResultsUse, cx: &mut Context<Self>) -> Div {
        let can = r.entries > 0;
        let card = (r.vram_bytes > 0).then(|| {
            chip(
                format!("{} in VRAM", size_text(r.vram_bytes)),
                tk::ColorRole::Faint,
            )
        });
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .h(theme::px_size(tk::Size::Control))
            .child(
                div()
                    .w(theme::px_size(tk::Size::MemoryNameColumn))
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .whitespace_nowrap()
                    .child(
                        div()
                            .type_role(tk::TypeRole::Ui)
                            .text_color(theme::color(tk::ColorRole::Foreground))
                            .child("Cached results"),
                    )
                    .child(
                        div()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(r.entries.to_string()),
                    ),
            )
            .child(tier_chip(Tier::Cpu))
            .child(
                div()
                    .w(theme::px_size(tk::Size::MemorySizeColumn))
                    .flex_none()
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(size_text(r.ram_bytes)),
            )
            .child(
                div()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(format!("of at most {}", size_text(r.ram_limit))),
            )
            .child(div().flex_1().min_w_0().flex().justify_end().children(card))
            .child(
                text_button("clear-results", "Clear results", false, can)
                    .tooltip(|window, cx| {
                        gpui_kit::component::tooltip::Tooltip::new(
                            "Steps that did not change are taken from these. Without them the next run computes every step.",
                        )
                        .build(window, cx)
                    })
                    .when(can, |b| {
                        b.on_click(cx.listener(|this, _, _, cx| this.clear_results(cx)))
                    }),
            )
    }

    /// The card, when it is open: above the status bar, left edge under the segment (kept inside the window).
    pub(crate) fn memory_card(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.memory.open() {
            return None;
        }
        let state = self.bridge.read(cx).memory().cloned().unwrap_or_default();
        let width = theme::px_size(tk::Size::MemoryCardWidth);
        let gap = theme::px_space(tk::Space::S);
        let window_width = window.viewport_size().width;
        let anchor = self.memory.anchor.get();
        let left = anchor.left().min(window_width - width - gap).max(gap);

        let mut models = state.models.clone();
        models.sort_by(|a, b| {
            tier_rank(a.tier)
                .cmp(&tier_rank(b.tier))
                .then(b.bytes.cmp(&a.bytes))
        });
        let head = div()
            .flex()
            .items_baseline()
            .justify_between()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .type_role(tk::TypeRole::Title)
                    .child("Resident models"),
            )
            .child(
                div()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(format!(
                        "{} · {}",
                        total_text("VRAM", state.vram),
                        total_text("RAM", state.ram)
                    )),
            );
        let gpus = self.memory.gpu.iter().map(|g| {
            let power = g.power_w.map(|w| format!(" · {w} W")).unwrap_or_default();
            div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(format!(
                    "{} · {}% · {}°C{power} · {} of {}",
                    g.name,
                    g.util,
                    g.temp_c,
                    gib(g.vram_used),
                    gib(g.vram_total)
                ))
        });
        let full = [("VRAM", state.vram), ("RAM", state.ram)]
            .into_iter()
            .filter(|(_, m)| m.is_some_and(|m| nearly_full(m.used, m.total)))
            .map(|(name, _)| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(icon(
                        Icon::Warning,
                        tk::Size::IconSmall,
                        tk::ColorRole::Foreground,
                    ))
                    .child(format!("{name} is nearly full"))
            })
            .collect::<Vec<_>>();
        let list = if models.is_empty() {
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(if state.vram.is_none() && state.ram.is_none() {
                    "No model worker is running yet. Models load when a run needs them."
                } else {
                    "No model is loaded. Models load when a run needs them."
                })
        } else {
            div().flex().flex_col().children(
                models
                    .iter()
                    .enumerate()
                    .map(|(i, m)| self.model_row(i, m, cx)),
            )
        };
        let pinned_host = (state.pinned_host_bytes > 0).then(|| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Faint))
                .child(format!(
                    "{} of RAM is pinned for transfers to the accelerator",
                    size_text(state.pinned_host_bytes)
                ))
        });
        let note = self.memory.note.clone().map(|(text, ink)| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(ink))
                .child(text)
        });
        // Each command with a one-line hint under it: what it does to the models it touches.
        let command = |button: Stateful<Div>, hint: &'static str| {
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .child(button)
                .child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(hint),
                )
        };
        let footer = div()
            .flex()
            .items_end()
            .gap(theme::px_space(tk::Space::M))
            .child(command(
                text_button("card-free-vram", "Free VRAM", false, true)
                    .on_click(cx.listener(|this, _, _, cx| this.free_vram(cx))),
                "Idle models move to RAM",
            ))
            .child(command(
                text_button("card-unload-all", "Unload All Models", false, true)
                    .on_click(cx.listener(|this, _, _, cx| this.unload_all_models(cx))),
                "Idle models leave VRAM and RAM",
            ))
            .child(div().flex_1())
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child("Click the readings to keep this open"),
            );
        let narrow = self.breakpoint == Breakpoint::Narrow;
        Some(
            div()
                .id("memory-card")
                .absolute()
                .bottom(chrome::status_bar_height())
                .left(left)
                .w(width)
                .max_w_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .p(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Popup)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .occlude()
                .when(narrow, |d| d.left(gap))
                .on_hover(
                    cx.listener(|this, over: &bool, _, cx| {
                        this.memory_hover(Over::Card, *over, cx)
                    }),
                )
                .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                    // A pinned card closes on a click anywhere else; the segment toggles it itself.
                    if this.memory.over_segment {
                        return;
                    }
                    this.memory_close(cx);
                }))
                .child(head)
                .children(full)
                .children(gpus)
                .child(list)
                .child(self.results_row(state.results, cx))
                .children(pinned_host)
                .children(note)
                .child(footer)
                .into_any_element(),
        )
    }
}
