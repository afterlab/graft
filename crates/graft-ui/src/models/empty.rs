//! The empty state of the Models panel and the model picker, so neither is a dead end: "Add model folder…"
//! (Preferences, where the folders Graft searches are listed), Graft's own model folder with "Open folder",
//! and in the picker the subfolder its kind of model goes in. The panel offers downloads right below.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{Mode, ModelsPanel};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, text_button};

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

/// Preferences, where the model folders are listed.
pub(super) fn folders_page() -> crate::actions::ShowPreferences {
    crate::actions::ShowPreferences {
        page: crate::prefs::Page::Models,
    }
}

impl ModelsPanel {
    /// In the picker of an input: what the library has for it.
    fn library_button(&self) -> Option<Stateful<Div>> {
        let Mode::Picker { kind, archs, .. } = &self.mode else {
            return None;
        };
        let place = super::library::Place::Fitting {
            kind: kind.clone(),
            archs: archs.clone(),
        };
        let find = button(
            "models-find",
            "Find one in the Model library",
            ButtonKind::Primary,
            true,
        );
        Some(find.on_click(move |_, window, cx| {
            let place = place.clone();
            window.dispatch_action(Box::new(crate::actions::OpenModelLibrary { place }), cx)
        }))
    }

    /// Shown instead of the list while nothing is installed (the picker: nothing that fits its input).
    pub(super) fn render_empty(&self, cx: &mut Context<Self>) -> Div {
        let picker = self.is_picker();
        let own = self.bridge.read(cx).engine().map(|e| e.download_folder());
        let (headline, where_to) = match &self.mode {
            Mode::Picker { kind, archs, .. } => {
                let kind_words = crate::display::words(kind).to_lowercase();
                // A language model input takes many sizes: no list of them all.
                let what = if archs.is_empty() || archs.len() > 3 {
                    kind_words
                } else {
                    let names: Vec<String> = archs.iter().map(|a| super::arch_label(a)).collect();
                    format!("{} {kind_words}", names.join(" or "))
                };
                (
                    format!("No {what} files yet."),
                    format!("Put {what} files in {}/", subfolder(kind)),
                )
            }
            Mode::Browser => (
                "No model files yet.".to_owned(),
                "Add a folder you have, or download a model below.".to_owned(),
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
            .child(icon(Icon::Cube, tk::Size::IconLarge, tk::ColorRole::Faint))
            .child(
                div()
                    .text_center()
                    .type_role(tk::TypeRole::Ui)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(headline),
            )
            .when(picker, |d| {
                d.child(text(
                    "Add a folder you have, or put files here:".into(),
                    tk::ColorRole::Faint,
                ))
            })
            .children(own.filter(|_| picker).map(|dir| {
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
            .children(self.library_button())
            .child(
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        text_button("models-add-folder", "Add model folder…", false, true)
                            .on_click(|_, window, cx| {
                                window.dispatch_action(Box::new(folders_page()), cx);
                            }),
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
