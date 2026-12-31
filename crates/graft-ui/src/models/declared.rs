//! Models plugins declare that are not installed yet (in the picker only those that fit the input) with their
//! size, licence and source, and a "Download" button that shows how far it is while it goes on.

use gpui_kit::*;
use graft_core::DeclaredModelInfo;
use graft_tokens as tk;
use graft_types::ArchId;

use super::panel::{Mode, ModelsPanel};
use super::{controls, downloads, words};
use crate::theme;
use crate::widgets::ButtonKind;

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
                            || d.model.arch.as_ref().is_some_and(|m| {
                                archs.iter().any(|a| m.is_within(&ArchId::new(a)))
                            }))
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
            // "FLUX dev · huggingface.co/owner/name · plugin graft.core"
            let about = [
                d.model.arch.as_ref().map(|a| super::arch_label(a.as_str())),
                Some(d.plan.source.to_string()),
                Some(format!("plugin {}", d.plugin)),
            ];
            let about: Vec<String> = about.into_iter().flatten().collect();
            let licence = d.model.license.as_ref().map(|l| {
                let ink = match words::has_limits(l) {
                    true => tk::ColorRole::Warn,
                    false => tk::ColorRole::Muted,
                };
                controls::small(l.sentence().to_owned(), ink)
            });
            let gated = d.model.gated.then(|| {
                controls::small("Needs your own Hugging Face access", tk::ColorRole::Warn)
            });
            let live = downloads::live(&plugin, &model, cx);
            let button = controls::download_button(
                ("declared-download", ix),
                "Download",
                ButtonKind::Secondary,
                live.as_ref(),
                move |window, cx| downloads::declared(&plugin, &model, window, cx),
            );
            // One that goes on takes the whole line, in the same place.
            let (beside, under) = match live.is_some() {
                true => (None, Some(button)),
                false => (Some(button), None),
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
                                    .child(div().child(d.model.title.clone()))
                                    .child(controls::size_line(
                                        d.plan.download_bytes,
                                        d.plan.total_bytes,
                                    )),
                            )
                            .children(beside),
                    )
                    .children(under)
                    .children(licence)
                    .children(gated)
                    .child(controls::small(about.join(" · "), tk::ColorRole::Muted).truncate()),
            );
        }
        Some(list)
    }
}
