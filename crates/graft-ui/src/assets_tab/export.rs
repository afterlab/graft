//! Export…: assets as one file for another PC or another person. What goes into it is said before it is written, and that it
//! holds the pictures and voices themselves.

use gpui_kit::*;
use graft_core::{AssetsExt as _, LocalEngine};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use graft_types::{Asset, AssetId};
use std::sync::Arc;

use super::{files, read_out, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::file_dialog::{Purpose, save_file};
use crate::models::controls::small;
use crate::snack::{self, Action};
use crate::theme;
use crate::widgets::switch;

struct ExportDialog {
    engine: Arc<LocalEngine>,
    which: Vec<(AssetId, String)>,
    held: Held,
    /// Earlier versions too.
    all: bool,
    /// More than one version, and LoRAs, among them.
    versions: bool,
    loras: usize,
    /// The bytes without and with earlier versions.
    bytes: Option<(u64, u64)>,
    busy: bool,
    error: Option<String>,
}

/// Opens the dialog for these assets.
pub fn open(which: Vec<(AssetId, String)>, window: &mut Window, cx: &mut App) {
    let Some(engine) = super::engine(cx).filter(|_| !which.is_empty()) else {
        return;
    };
    window.defer(cx, move |window, cx| {
        dialog::open(window, cx, |held, _, cx| {
            let view = ExportDialog {
                engine,
                which,
                held,
                all: false,
                versions: false,
                loras: 0,
                bytes: None,
                busy: false,
                error: None,
            };
            view.weigh(cx);
            view
        });
    });
}

/// "mira", or "assets" for several.
fn file_name(which: &[(AssetId, String)]) -> String {
    match which {
        [(_, one)] => format!("{one}.assets.zip"),
        _ => "assets.assets.zip".to_owned(),
    }
}

impl ExportDialog {
    fn weigh(&self, cx: &mut Context<Self>) {
        let engine = self.engine.clone();
        let ids: Vec<AssetId> = self.which.iter().map(|(id, _)| id.clone()).collect();
        let read = async move {
            let now = engine.assets().export_bytes(ids.clone(), false).await?;
            let all = engine.assets().export_bytes(ids.clone(), true).await?;
            let mut assets: Vec<Asset> = Vec::new();
            for id in ids {
                assets.extend(engine.assets().get(id).await?);
            }
            let loras = assets.iter().filter_map(|a| a.now());
            let loras = loras.map(|v| v.loras.len()).sum::<usize>();
            let versions = assets.iter().any(|a| a.versions.len() > 1);
            Ok::<_, graft_core::CoreError>(((now, all), versions, loras))
        };
        crate::rt::call(cx, read, |this, read, cx| {
            match read {
                Ok((bytes, versions, loras)) => {
                    (this.bytes, this.versions, this.loras) = (Some(bytes), versions, loras);
                }
                Err(e) => this.error = Some(words::failure(&e)),
            }
            cx.notify();
        });
    }

    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let dir = files::start_dir(cx);
        let chosen = save_file(Purpose::SaveAssets, &dir, &file_name(&self.which), cx);
        let (engine, all) = (self.engine.clone(), self.all);
        let ids: Vec<AssetId> = self.which.iter().map(|(id, _)| id.clone()).collect();
        let count = ids.len();
        self.error = None;
        cx.spawn_in(window, async move |this, cx| {
            let Some(target) = chosen.await else { return };
            this.update(cx, |this, cx| {
                this.busy = true;
                cx.notify();
            })
            .ok();
            let to = target.clone();
            let done = crate::rt::spawn(async move { engine.assets().export(ids, to, all).await });
            let Ok(done) = done.recv().await else { return };
            this.update_in(cx, |this, window, cx| match done {
                Ok(bytes) => {
                    dialog::close(window, cx);
                    let name = target.file_name().map(|n| n.to_string_lossy().into_owned());
                    let show = Action::new("Show in Folder", move |_, cx| cx.reveal_path(&target));
                    snack::show(
                        crate::bridge::Severity::Info,
                        format!(
                            "Exported {} to {} ({}).",
                            words::assets(count),
                            name.unwrap_or_default(),
                            size_label(bytes)
                        ),
                        vec![show],
                        cx,
                    );
                }
                Err(e) => {
                    this.busy = false;
                    this.error = Some(format!("Not exported: {}", words::failure(&e)));
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    /// What the file will hold, and what it will not.
    fn about(&self) -> Vec<String> {
        let names = words::names(self.which.iter().map(|(_, n)| n.as_str()));
        let mut out = vec![format!(
            "One file with {names}: the files themselves, also those that stay where they are, with labels, tags and descriptions."
        )];
        out.push(
            "Whoever gets the file has the pictures and voices in it. Graft sends it nowhere."
                .into(),
        );
        if self.loras > 0 {
            out.push(format!(
                "{} not in it, only the name and where to get it.",
                match self.loras {
                    1 => "The LoRA is".to_owned(),
                    n => format!("The {n} LoRAs are"),
                }
            ));
        }
        out
    }
}

impl Render for ExportDialog {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let title = match self.which.as_slice() {
            [(_, name)] => format!("Export @{name}"),
            all => format!("Export {}", words::assets(all.len())),
        };
        let size = self
            .bytes
            .map(|(now, all)| if self.all { all } else { now });
        let size = size.map_or("Counting…".to_owned(), size_label);
        let versions = self.versions.then(|| {
            let me = cx.entity().downgrade();
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    switch("export-versions", "Earlier versions too", self.all).on_click(
                        move |_, _, cx| {
                            me.update(cx, |this, cx| {
                                this.all = !this.all;
                                cx.notify();
                            })
                            .ok();
                        },
                    ),
                )
                .child("Earlier versions too")
        });
        let error = self.error.clone().map(|e| {
            small(e.clone(), tk::ColorRole::Error)
                .id("export-problem")
                .role(Role::Alert)
                .aria_label(e)
        });
        let busy = self.busy;
        let dialog = Dialog::new("export", title, &self.held)
            .width(Width::Medium)
            .busy(busy);
        let dialog = self.about().into_iter().fold(dialog, Dialog::text);
        dialog
            .children(versions)
            .children(error)
            .aside(read_out(
                "export-size",
                small("", tk::ColorRole::Muted),
                size,
            ))
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx))
            .main(
                if busy { "Exporting…" } else { "Export…" },
                self.bytes.is_some(),
                cx.listener(|this, _: &(), window, cx| this.save(window, cx)),
            )
    }
}
