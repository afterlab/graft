//! "Loaded now" in the Models panel: the models the workers hold, each with Unload, and the commands of the
//! Run menu that free memory.

use gpui_kit::*;
use graft_core::{Residency, Tier};
use graft_engine::ResidentModel;
use graft_tokens as tk;

use super::panel::{ModelsEvent, ModelsPanel};
use crate::actions;
use crate::memory::size_text;
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

/// "6.1 GB in VRAM · in use".
fn state(m: &ResidentModel) -> String {
    let place = match m.tier {
        Tier::Gpu => "in VRAM",
        Tier::Cpu => "in RAM",
        Tier::Mmap => "on disk",
    };
    let note = match (m.in_use, m.residency) {
        (true, _) => " · in use",
        (_, Residency::KeepLoaded) => " · pinned",
        (_, Residency::UnloadAfterUse) => " · unloads after use",
        (_, Residency::Auto) => "",
    };
    format!("{} {place}{note}", size_text(m.bytes))
}

impl ModelsPanel {
    pub(super) fn render_loaded(&self, cx: &mut Context<Self>) -> Div {
        let memory = self.bridge.read(cx).memory().cloned().unwrap_or_default();
        let mut models = memory.models;
        models.sort_by_key(|m| {
            let tier = match m.tier {
                Tier::Gpu => 0,
                Tier::Cpu => 1,
                Tier::Mmap => 2,
            };
            (tier, std::cmp::Reverse(m.bytes))
        });
        let line = |name: String, about: String| {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(div().truncate().child(name))
                .child(
                    div()
                        .truncate()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(about),
                )
        };
        let row = || {
            div()
                .h(theme::px_size(tk::Size::ModelsRow))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
        };
        let mut body = div().w_full().flex().flex_col().px(rows::inset());
        for (ix, m) in models.iter().enumerate() {
            let (env, key, label) = (m.env.clone(), m.key.clone(), m.label.clone());
            // "dir/model.safetensors (UNet)": the file without its folder.
            let name = m.label.rsplit('/').next().unwrap_or(&m.label).to_owned();
            body = body.child(row().child(line(name, state(m))).child(
                text_button(("model-unload", ix), "Unload", false, !m.in_use).on_click(
                    cx.listener(move |_, _, _, cx| {
                        cx.emit(ModelsEvent::Unload(env.clone(), key.clone(), label.clone()))
                    }),
                ),
            ));
        }
        let results = memory.results;
        if results.entries > 0 {
            body = body.child(
                row()
                    .child(line(
                        "Cached results".into(),
                        format!(
                            "{}, {}",
                            results.entries,
                            size_text(results.ram_bytes + results.vram_bytes)
                        ),
                    ))
                    .child(
                        text_button("models-clear-results", "Clear Results", false, true).on_click(
                            |_, window, cx| {
                                window.dispatch_action(Box::new(actions::ClearResults), cx)
                            },
                        ),
                    ),
            );
        }
        if models.is_empty() {
            return body;
        }
        body.child(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::S))
                .pt(theme::px_space(tk::Space::Xs))
                .pb(theme::px_space(tk::Space::M))
                .child(
                    text_button("models-free-vram", "Free VRAM", false, true).on_click(
                        |_, window, cx| window.dispatch_action(Box::new(actions::FreeVram), cx),
                    ),
                )
                .child(
                    text_button("models-unload-all", "Unload All Models", false, true).on_click(
                        |_, window, cx| {
                            window.dispatch_action(Box::new(actions::UnloadAllModels), cx)
                        },
                    ),
                ),
        )
    }
}
