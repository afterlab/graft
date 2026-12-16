//! Move to Trash (Recycle Bin, freedesktop trash): nothing is removed for good. The details of a model and
//! the Storage page ask with the same box.

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_registry::ModelEntry;
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc};

use super::scan;
use crate::theme::{self, StyledExt};
use crate::widgets::{size_label, text_button};

/// A delete waiting for the user's yes.
#[derive(Clone)]
pub struct Trash {
    pub path: PathBuf,
    size: u64,
    sidecars: Vec<PathBuf>,
}

impl Trash {
    pub fn new(path: PathBuf, entries: &[ModelEntry]) -> Self {
        Self {
            size: entries
                .iter()
                .find(|e| e.path == path)
                .map_or(0, |e| e.size),
            sidecars: if path.is_dir() {
                Vec::new()
            } else {
                scan::sidecars(&path, entries)
            },
            path,
        }
    }

    fn name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// Moves the files and scans the model folders. Says what happened.
    pub async fn run(self, engine: Arc<LocalEngine>) -> Result<String, String> {
        let name = self.name();
        let mut paths = vec![self.path];
        paths.extend(self.sidecars);
        let moved = tokio::task::spawn_blocking(move || {
            trash::delete_all(paths).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r);
        // The watcher notices too; scanning now makes the lists right at once.
        engine.scan_models().await.ok();
        match moved {
            Ok(()) => Ok(format!("Moved {name} to the trash.")),
            Err(e) => Err(format!("Not deleted: {e}")),
        }
    }

    /// The question, with Move to Trash and Cancel.
    pub fn ask(
        &self,
        idle: bool,
        yes: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
        no: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Div {
        let extra = match self.sidecars.len() {
            0 => String::new(),
            n => format!(" and its {n} sidecar file(s) (notes, Civitai info, preview)"),
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Warn))
            .child(div().type_role(tk::TypeRole::UiSmall).child(format!(
                "Move {} ({}){extra} to the trash? You can restore it from there.",
                self.name(),
                size_label(self.size)
            )))
            .child(
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        text_button("manage-trash-yes", "Move to Trash", true, idle).on_click(yes),
                    )
                    .child(text_button("manage-trash-no", "Cancel", false, true).on_click(no)),
            )
    }
}
