//! The Model Files panel: state, the engine calls (rescan, trash, add folders) and drawing.

use gpui_kit::component::Sizable;
use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_registry::{ModelEntry, ModelQuery, ModelRegistry, ModelRoot};
use graft_tokens as tk;
use std::{path::PathBuf, sync::Arc, time::Duration};

use super::scan::{self, DupGroup, RootUse};
use super::{import, trash};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::icons::Icon;
use crate::rt;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value, message, section_title, size_label, text_button};

/// A delete waiting for the user's yes.
struct Confirm {
    path: PathBuf,
    size: u64,
    sidecars: Vec<PathBuf>,
}

pub struct ManagePanel {
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    registry: Option<Arc<ModelRegistry>>,
    roots: Vec<ModelRoot>,
    dups: Vec<DupGroup>,
    usage: Vec<RootUse>,
    /// Files still being hashed (duplicates are only found among hashed files).
    pending: usize,
    polling: bool,
    confirm: Option<Confirm>,
    busy: bool,
    notice: Option<String>,
    input: Option<Entity<InputState>>,
    /// Folders an import found, waiting for "Add".
    found: Vec<ModelRoot>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<PanelEvent> for ManagePanel {}

impl ManagePanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let registry = bridge.read(cx).engine().map(|e| e.models());
        let subscriptions = vec![cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| {
            if matches!(*event.0, EngineEvent::ModelsChanged) {
                this.reload(cx);
            }
        })];
        let mut panel = Self {
            focus: cx.focus_handle(),
            bridge,
            registry,
            roots: Vec::new(),
            dups: Vec::new(),
            usage: Vec::new(),
            pending: 0,
            polling: false,
            confirm: None,
            busy: false,
            notice: None,
            input: None,
            found: Vec::new(),
            _subscriptions: subscriptions,
        };
        panel.reload(cx);
        panel
    }

    fn entries(&self) -> Vec<ModelEntry> {
        self.registry
            .as_ref()
            .map(|r| r.list(&ModelQuery::default()))
            .unwrap_or_default()
    }

    fn reload(&mut self, cx: &mut Context<Self>) {
        if self.registry.is_none() {
            self.registry = self.bridge.read(cx).engine().map(|e| e.models());
        }
        let Some(registry) = self.registry.clone() else {
            return;
        };
        let entries = self.entries();
        self.roots = registry.roots();
        let paths: Vec<PathBuf> = self.roots.iter().map(|r| r.path.clone()).collect();
        self.dups = scan::duplicates(&entries);
        self.usage = scan::usage(&paths, &entries);
        self.pending = entries
            .iter()
            .filter(|e| e.sha256.is_none() && !(e.is_folder() && e.detected.unsupported.is_some()))
            .count();
        if self.pending > 0 && !self.polling {
            self.polling = true;
            cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(Duration::from_secs(3)).await;
                    let more = this
                        .update(cx, |p, cx| {
                            p.reload_once(cx);
                            p.pending > 0
                        })
                        .unwrap_or(false);
                    if !more {
                        this.update(cx, |p, _| p.polling = false).ok();
                        break;
                    }
                }
            })
            .detach();
        }
        cx.notify();
    }

    /// The polling reload: same as [`Self::reload`] without starting another poll.
    fn reload_once(&mut self, cx: &mut Context<Self>) {
        let was = self.polling;
        self.polling = true;
        self.reload(cx);
        self.polling = was;
    }

    fn ask_trash(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let entries = self.entries();
        let size = entries
            .iter()
            .find(|e| e.path == path)
            .map_or(0, |e| e.size);
        let sidecars = if path.is_dir() {
            Vec::new()
        } else {
            scan::sidecars(&path, &entries)
        };
        self.confirm = Some(Confirm {
            path,
            size,
            sidecars,
        });
        cx.notify();
    }

    fn do_trash(&mut self, cx: &mut Context<Self>) {
        let Some(c) = self.confirm.take() else {
            return;
        };
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let name = c
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut paths = vec![c.path];
        paths.extend(c.sidecars);
        self.busy = true;
        cx.notify();
        rt::call(
            cx,
            async move {
                let moved = tokio::task::spawn_blocking(move || trash::to_trash(paths))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r);
                // The watcher notices too; scanning now makes the lists right at once.
                engine.scan_models().await.ok();
                moved
            },
            move |this, result, cx| {
                this.busy = false;
                this.notice = Some(match result {
                    Ok(()) => format!("Moved {name} to the trash."),
                    Err(e) => format!("Not deleted: {e}"),
                });
                this.reload(cx);
            },
        );
    }

    fn input_state(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(i) = &self.input {
            return i.clone();
        }
        let state = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("extra_model_paths.yaml, or a ComfyUI / A1111 folder")
        });
        self.input = Some(state.clone());
        state
    }

    fn browse(&mut self, cx: &mut Context<Self>) {
        let picked = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: true,
            multiple: false,
            prompt: Some("Choose".into()),
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            this.update(cx, |this, cx| this.look_in(path, cx)).ok();
        })
        .detach();
    }

    fn look_in(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let known: Vec<PathBuf> = self.roots.iter().map(|r| r.path.clone()).collect();
        match import::discover(&path, &known) {
            Ok(found) => {
                self.notice = Some(format!(
                    "Found {} folder(s) in {}.",
                    found.len(),
                    path.display()
                ));
                self.found = found;
            }
            Err(e) => {
                self.found.clear();
                self.notice = Some(e);
            }
        }
        cx.notify();
    }

    fn add_found(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let mut folders = engine.model_folders();
        let added = self.found.len();
        for r in std::mem::take(&mut self.found) {
            if !folders.iter().any(|f| f.path == r.path) {
                folders.push(r);
            }
        }
        engine.set_model_folders(folders.clone());
        self.notice = Some(match import::save_config(&folders) {
            Ok(()) => format!("Added {added} model folder(s); scanning them now."),
            Err(e) => format!("Added {added} model folder(s) until Graft quits: {e}"),
        });
        cx.notify();
    }

    // ---- drawing ----

    fn label(text: impl Into<SharedString>) -> Div {
        div()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(text.into())
    }

    fn path_text(text: String) -> Div {
        div()
            .min_w_0()
            .overflow_hidden()
            .text_ellipsis()
            .whitespace_nowrap()
            .type_role(tk::TypeRole::UiSmall)
            .child(text)
    }

    fn render_usage(&self) -> Div {
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(section_title("Disk use"));
        if self.usage.iter().all(|r| r.files == 0) {
            return body.child(Self::label("No models in the model folders."));
        }
        for r in self.usage.iter().filter(|r| r.files > 0) {
            body = body.child(key_value(
                r.root.display().to_string(),
                format!("{} in {} files", size_label(r.bytes), r.files),
            ));
            for f in r.folders.iter().take(12) {
                body = body.child(
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::S))
                        .pl(theme::px_space(tk::Space::M))
                        .child(Self::path_text(f.name.clone()).flex_1())
                        .child(Self::label(format!(
                            "{} ({})",
                            size_label(f.bytes),
                            f.files
                        ))),
                );
            }
        }
        body.child(Self::label("Counts the files the model list shows. Folders Graft does not recognise are not counted."))
    }

    fn render_confirm(&self, c: &Confirm, cx: &mut Context<Self>) -> Div {
        let name = c
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let extra = match c.sidecars.len() {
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
                "Move {name} ({}){extra} to the trash? You can restore it from there.",
                size_label(c.size)
            )))
            .child(
                div()
                    .flex()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        text_button("manage-trash-yes", "Move to Trash", true, !self.busy)
                            .on_click(cx.listener(|this, _, _, cx| this.do_trash(cx))),
                    )
                    .child(
                        text_button("manage-trash-no", "Cancel", false, true).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.confirm = None;
                                cx.notify();
                            }),
                        ),
                    ),
            )
    }

    fn render_dups(&self, cx: &mut Context<Self>) -> Div {
        let wasted: u64 = self.dups.iter().map(DupGroup::wasted).sum();
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(section_title("Duplicates"));
        if self.dups.is_empty() {
            body = body.child(Self::label(if self.pending > 0 {
                "No duplicates among the hashed files so far."
            } else {
                "No two model files have the same content."
            }));
        } else {
            body = body.child(Self::label(format!(
                "{} group(s) of identical files; keeping one of each frees {}.",
                self.dups.len(),
                size_label(wasted)
            )));
        }
        if self.pending > 0 {
            body = body.child(Self::label(format!(
                "{} file(s) are still being hashed; duplicates appear as they finish.",
                self.pending
            )));
        }
        for (g, group) in self.dups.iter().enumerate() {
            let mut card = div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .p(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Small))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::S))
                        .child(chip(size_label(group.size), tk::ColorRole::Accent))
                        .child(Self::label(format!(
                            "{} copies, {} wasted",
                            group.files.len(),
                            size_label(group.wasted())
                        ))),
                );
            for (i, path) in group.files.iter().enumerate() {
                let (reveal, trash) = (path.clone(), path.clone());
                let asking = self.confirm.as_ref().is_some_and(|c| c.path == *path);
                card = card.child(
                    Self::path_text(path.display().to_string()).type_role(tk::TypeRole::Value),
                );
                card = card.child(if asking {
                    self.render_confirm(self.confirm.as_ref().expect("asking"), cx)
                } else {
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            text_button(("manage-reveal", g * 1000 + i), "Reveal", false, true)
                                .on_click(cx.listener(move |_, _, _, cx| cx.reveal_path(&reveal))),
                        )
                        .child(
                            text_button(
                                ("manage-trash", g * 1000 + i),
                                "Move to Trash...",
                                false,
                                !self.busy && self.confirm.is_none(),
                            )
                            .on_click(
                                cx.listener(move |this, _, _, cx| {
                                    this.ask_trash(trash.clone(), cx)
                                }),
                            ),
                        )
                });
            }
            body = body.child(card);
        }
        body
    }

    fn render_folders(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let input = self.input_state(window, cx);
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(section_title("Model folders"))
            .child(Self::label("Add the models of another tool without copying them: an extra_model_paths.yaml, a ComfyUI folder, or an Automatic1111 / Forge install."));
        for r in &self.roots {
            body = body.child(Self::path_text(r.path.display().to_string()));
        }
        body = body.child(Input::new(&input).small()).child(
            div()
                .flex()
                .gap(theme::px_space(tk::Space::Xs))
                .child(
                    text_button("manage-browse", "Browse...", false, true)
                        .on_click(cx.listener(|this, _, _, cx| this.browse(cx))),
                )
                .child(
                    text_button("manage-look", "Look", false, true).on_click(cx.listener(
                        |this, _, _, cx| {
                            let text = this
                                .input
                                .as_ref()
                                .map(|i| i.read(cx).value().trim().to_owned())
                                .unwrap_or_default();
                            if !text.is_empty() {
                                this.look_in(PathBuf::from(text), cx);
                            }
                        },
                    )),
                ),
        );
        if !self.found.is_empty() {
            body = body.child(Self::label("Found:"));
            for r in &self.found {
                body = body.child(Self::path_text(r.path.display().to_string()));
            }
            body = body.child(
                div().child(
                    text_button(
                        "manage-add",
                        format!("Add {} folder(s)", self.found.len()),
                        true,
                        true,
                    )
                    .on_click(cx.listener(|this, _, _, cx| this.add_found(cx))),
                ),
            );
        }
        body
    }
}

impl Focusable for ManagePanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for ManagePanel {
    fn panel_name(&self) -> &'static str {
        super::SIDEBAR.name
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for ManagePanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(super::SIDEBAR.title.into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        super::SIDEBAR.title
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for ManagePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let notice = self.notice.clone().map(|text| {
            div()
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxs))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        let no_engine = self.registry.is_none();
        let usage = self.render_usage();
        let dups = self.render_dups(cx);
        let folders = self.render_folders(window, cx);
        div()
            .id("model-files")
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(if no_engine {
                message(Icon::Stack, "No engine is attached.", tk::ColorRole::Faint)
                    .into_any_element()
            } else {
                div()
                    .id("model-files-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(theme::px_space(tk::Space::M))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::L))
                    .child(usage)
                    .child(dups)
                    .child(folders)
                    .into_any_element()
            })
            .children(notice)
    }
}
