//! The empty state of the Models window and the model picker, so neither is a dead end: Graft's own
//! model folder with "Open folder", "Add model folder…" (Preferences, where the folders Graft searches
//! are listed) and the subfolder each kind of model goes in.

use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{Mode, ModelsPanel};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

/// The folder of Graft's own model folder (ComfyUI layout) that a kind of model goes in.
fn subfolder(kind: &str) -> &str {
    match kind {
        "checkpoint" => "checkpoints",
        "diffusion_model" => "diffusion_models",
        "lora" => "loras",
        "text_encoder" => "text_encoders",
        "upscale" => "upscale_models",
        "sam" => "sams",
        "lut" => "luts",
        "annotator" => "annotators",
        "detector" => "ultralytics/bbox",
        other => other,
    }
}

impl ModelsPanel {
    /// Shown instead of the list while nothing is installed (the picker: nothing that fits its input).
    pub(super) fn render_empty(&self, cx: &mut Context<Self>) -> Div {
        let own = self
            .bridge
            .read(cx)
            .engine()
            .map(|e| e.config.models_folder());
        let (headline, where_to) = match &self.mode {
            Mode::Picker { kind, arch, .. } => {
                let what = match arch {
                    Some(a) => format!("{} {}", super::arch_label(a), crate::display::words(kind).to_lowercase()),
                    None => crate::display::words(kind).to_lowercase(),
                };
                (format!("No {what} files yet."), format!("Put {what} files in {}/", subfolder(kind)))
            }
            Mode::Browser => (
                "No model files yet.".to_owned(),
                "Subfolders: checkpoints/, loras/, vae/, text_encoders/, diffusion_models/, controlnet/, upscale_models/".to_owned(),
            ),
        };
        let open_dir = own.clone().map(|dir| match &self.mode {
            Mode::Picker { kind, .. } => dir.join(subfolder(kind)),
            Mode::Browser => dir,
        });
        let text = |s: String, ink: tk::ColorRole| {
            div()
                .text_center()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(ink))
                .child(s)
        };
        div()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::L))
            .child(icon(Icon::Stack, tk::Size::IconLarge, tk::ColorRole::Faint))
            .child(
                div()
                    .text_center()
                    .type_role(tk::TypeRole::Ui)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(headline),
            )
            .child(text(
                "Add a folder you have, or put files here:".into(),
                tk::ColorRole::Faint,
            ))
            .children(own.map(|dir| {
                div()
                    .max_w_full()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(dir.display().to_string())
            }))
            .child(text(where_to, tk::ColorRole::Faint))
            .child(
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        text_button("models-add-folder", "Add model folder…", true, true).on_click(
                            |_, window, cx| {
                                // Model folders are listed on Preferences > General.
                                window.dispatch_action(
                                    Box::new(crate::actions::ShowPreferences {
                                        page: crate::prefs::Page::General,
                                    }),
                                    cx,
                                );
                            },
                        ),
                    )
                    .child(
                        text_button(
                            "models-open-folder",
                            "Open folder",
                            false,
                            open_dir.is_some(),
                        )
                        .on_click(move |_, _, cx| {
                            let Some(dir) = open_dir.clone() else { return };
                            // Graft's own folder is writable: make it (and the kind's subfolder) so there is something to open.
                            match std::fs::create_dir_all(&dir) {
                                Ok(()) => cx.open_with_system(&dir),
                                Err(e) => tracing::warn!("cannot create {}: {e}", dir.display()),
                            }
                        }),
                    ),
            )
    }
}
