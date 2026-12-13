//! Models plugins declare that are not installed yet, listed under the installed ones (in the picker
//! only those that fit the input) with their size, source and licence, and a "Download" button. The
//! download asks for consent first (the approval dialog) and shows its progress in the downloads card.

use gpui_kit::*;
use graft_core::DeclaredModelInfo;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::panel::{Mode, ModelsEvent, ModelsPanel};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, section_title, text_button};

impl ModelsPanel {
    /// The declared models this view offers: in the picker those of its kind and shape.
    pub(super) fn offered(&self) -> Vec<&DeclaredModelInfo> {
        let query = self.query.trim().to_owned();
        self.declared
            .iter()
            .filter(|d| match &self.mode {
                Mode::Picker {
                    kind, arch, folder, ..
                } => {
                    d.model.kind.as_str() == kind
                        && d.model.folder == *folder
                        && arch
                            .as_ref()
                            .is_none_or(|a| d.model.arch.as_ref().is_some_and(|m| m.as_str() == a))
                }
                Mode::Browser => self
                    .kind
                    .as_ref()
                    .is_none_or(|k| k == d.model.kind.as_str()),
            })
            .filter(|d| {
                let text = format!("{} {} {} {}", d.model.title, d.name, d.plugin, d.model.kind)
                    .to_lowercase();
                query.is_empty() || query.split_whitespace().all(|w| text.contains(w))
            })
            .collect()
    }

    pub(super) fn render_declared(&self, cx: &mut Context<Self>) -> Option<Div> {
        let offered = self.offered();
        if offered.is_empty() {
            return None;
        }
        let mut list = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(section_title("Available to download"));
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
            let license = d.model.license.as_ref().map(|l| l.name.clone());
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
                            .child(chip(
                                if d.model.folder { "folder" } else { "file" },
                                tk::ColorRole::Muted,
                            ))
                            .children(d.model.arch.as_ref().map(|a| {
                                chip(super::arch_label(a.as_str()), tk::ColorRole::Accent)
                            }))
                            .children(license.map(|l| chip(l, tk::ColorRole::Muted)))
                            .children(d.model.gated.then(|| chip("gated", tk::ColorRole::Warn)))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .text_ellipsis()
                                    .whitespace_nowrap()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Faint))
                                    .child(format!("{} · plugin {}", d.plan.source, d.plugin)),
                            ),
                    ),
            );
        }
        Some(
            div()
                .flex_none()
                .p(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(list),
        )
    }
}
