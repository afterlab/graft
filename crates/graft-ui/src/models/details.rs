//! The details pane under the list: header metadata of the selected file, the "why" of its detection
//! and the actions (add loader, copy hash, reveal).

use gpui_kit::*;
use graft_tokens as tk;

use super::loader::LoaderRequest;
use super::panel::ModelsPanel;
use super::view::{Row, format_name};
use crate::theme;
use crate::widgets::{key_value, section_title, text_button};

impl ModelsPanel {
    pub(super) fn render_details(&self, row: &Row, cx: &mut Context<Self>) -> Stateful<Div> {
        let d = &row.entry.detected;
        let request = LoaderRequest::for_entry(&row.entry).map(std::sync::Arc::new);
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(section_title(row.leaf.clone()));
        body = body.child(key_value("File", row.entry.name.clone()));
        body = body.child(key_value("Kind", row.kind.clone()));
        body = body.child(key_value("Format", format_name(row.entry.format)));
        body = body.child(key_value(
            "Size",
            crate::widgets::size_label(row.entry.size),
        ));
        if let Some(dtype) = &d.dtype {
            body = body.child(key_value("Precision", dtype.clone()));
        }
        if !d.capabilities.is_empty() {
            body = body.child(key_value("Capabilities", d.capabilities.join(", ")));
        }
        body = body.child(key_value(
            "Sha256",
            row.sha()
                .map_or_else(|| "hashing...".to_owned(), str::to_owned),
        ));
        body = body.child(key_value("Why", row.why()));
        body = body.child(key_value(
            "Folder access",
            "Graft writes only sidecar files beside a model (notes, defaults, Civitai info), when you save them in Model Info.",
        ));

        let can_add = request.is_some();
        let add = text_button("model-add", "Add loader", false, can_add).on_click(cx.listener(
            move |this, _, _, cx| {
                if let Some(request) = request.clone() {
                    this.add_loader(request, cx);
                }
            },
        ));
        let copy = text_button("model-copy-hash", "Copy hash", false, row.sha().is_some())
            .on_click(cx.listener(|this, _, _, cx| this.copy_hash(cx)));
        let reveal = text_button("model-reveal", "Reveal", false, true)
            .on_click(cx.listener(|this, _, _, cx| this.reveal(cx)));
        let actions = div()
            .flex()
            .gap(theme::px_space(tk::Space::Xs))
            .pt(theme::px_space(tk::Space::Xs))
            .child(add)
            .child(copy)
            .child(reveal);

        div()
            .id("model-details")
            .flex_none()
            .max_h(theme::px_size(tk::Size::PanelMinWidth))
            .overflow_y_scroll()
            .p(theme::px_space(tk::Space::M))
            .border_t_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(body.child(actions))
    }
}
