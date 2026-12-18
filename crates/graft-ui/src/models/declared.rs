//! Models plugins declare that are not installed yet (in the picker only those that fit the input) with their
//! size, source and licence, and a "Download" button. The click is the consent; the progress shows in the
//! Models panel under Downloads.

use gpui_kit::*;
use graft_core::DeclaredModelInfo;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::panel::{Mode, ModelsEvent, ModelsPanel};
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

impl ModelsPanel {
    /// The declared models this view offers: in the picker those of its kind and shape.
    pub(super) fn offered(&self) -> Vec<&DeclaredModelInfo> {
        let query = self.query.trim().to_owned();
        self.declared
            .iter()
            .filter(|d| match &self.mode {
                Mode::Picker {
                    kind,
                    archs,
                    folder,
                    ..
                } => {
                    d.model.kind.as_str() == kind
                        && d.model.folder == *folder
                        && (archs.is_empty()
                            || d.model
                                .arch
                                .as_ref()
                                .is_some_and(|m| archs.iter().any(|a| m.as_str() == a)))
                }
                Mode::Browser => true,
            })
            .filter(|d| {
                let text = format!("{} {} {} {}", d.model.title, d.name, d.plugin, d.model.kind)
                    .to_lowercase();
                query.is_empty() || query.split_whitespace().all(|w| text.contains(w))
            })
            .collect()
    }

    /// The declared models on offer, without a heading.
    pub(super) fn render_declared(&self, cx: &mut Context<Self>) -> Option<Div> {
        let offered = self.offered();
        if offered.is_empty() {
            return None;
        }
        let mut list = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .px(crate::rows::inset())
            .pb(theme::px_space(tk::Space::M));
        for (ix, d) in offered.into_iter().enumerate() {
            let (plugin, model) = (d.plugin.clone(), d.model.id.clone());
            let left = d.plan.download_bytes;
            let size = if left < d.plan.total_bytes {
                format!(
                    "{} of {} left",
                    size_label(left),
                    size_label(d.plan.total_bytes)
                )
            } else {
                size_label(d.plan.total_bytes)
            };
            // "FLUX dev · Apache-2.0 · gated · huggingface.co/owner/name · plugin graft.core"
            let about = [
                d.model.arch.as_ref().map(|a| super::arch_label(a.as_str())),
                d.model.license.as_ref().map(|l| l.name.clone()),
                d.model.gated.then(|| "gated".to_owned()),
                Some(d.plan.source.to_string()),
                Some(format!("plugin {}", d.plugin)),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" · ");
            let label = if d.downloading {
                "Downloading"
            } else {
                "Download"
            };
            list = list.child(
                div()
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
                                    .overflow_hidden()
                                    .text_ellipsis()
                                    .whitespace_nowrap()
                                    .child(d.model.title.clone()),
                            )
                            .child(
                                div()
                                    .flex_none()
                                    .type_role(tk::TypeRole::Value)
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(size),
                            )
                            .child(
                                text_button(
                                    ("declared-download", ix),
                                    label.to_owned(),
                                    false,
                                    !d.downloading,
                                )
                                .on_click(cx.listener(
                                    move |_, _, _, cx| {
                                        cx.emit(ModelsEvent::Download {
                                            plugin: plugin.clone(),
                                            model: model.clone(),
                                        })
                                    },
                                )),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme::px_space(tk::Space::Xxs))
                            .overflow_hidden()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .text_ellipsis()
                                    .whitespace_nowrap()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Faint))
                                    .child(about),
                            ),
                    ),
            );
        }
        Some(list)
    }
}
