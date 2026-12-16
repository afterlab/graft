//! What a workflow needs, when it opens: the models it names that are not installed, each with the
//! download sources the workflow recorded (or the origin store knows by hash) and an offer to get it.
//! A model a plugin declares downloads through the plugin's declaration (the consent dialog shows its
//! size, source and licence); a Hugging Face or Civitai source or a link is looked up first (size,
//! source, licence) and Download is the consent; a hashed model with no source can be looked up on
//! Civitai by its hash (only the hash is sent). Renamed or moved copies are found locally: files of the
//! same size that are not hashed yet are hashed (nothing leaves the machine).
//!
//! The list sits at the top of the downloads card; the rows re-check the registry every few seconds,
//! so a finished download or a copied-in file marks its row installed.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::sources::origins::{self, Need, NeedState};
use graft_core::sources::{NetworkSettings, Resolution, ResolvedModel, SourceInput};
use graft_graph::GraphDoc;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

use super::get;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, text_button};

thread_local! {
    static VIEW: RefCell<Option<Entity<Needs>>> = const { RefCell::new(None) };
}

pub(super) fn install(cx: &mut App) {
    let view = cx.new(|_| Needs::default());
    VIEW.with(|v| *v.borrow_mut() = Some(view));
}

pub(super) fn view() -> Option<Entity<Needs>> {
    VIEW.with(|v| v.borrow().clone())
}

/// A workflow was opened: its needs are listed once the engine is there.
pub(super) fn opened(doc: &GraphDoc, cx: &mut App) {
    if let Some(view) = view() {
        view.update(cx, |n, cx| {
            n.pending = Some(doc.clone());
            n.take_pending(cx); // waits for the first render when the engine is not attached yet
            cx.notify();
        });
    }
}

/// The engine is there now: read the needs of a workflow that opened before it (the card is not drawn while it
/// has nothing to list, so nothing else would).
pub(crate) fn settle(cx: &mut App) {
    if let Some(view) = view()
        && view.read(cx).pending.is_some()
        && get::engine(cx).is_some()
    {
        view.update(cx, |n, cx| {
            n.take_pending(cx);
            cx.notify();
        });
    }
}

enum Lookup {
    Idle,
    Busy,
    Found(ResolvedModel),
    Failed(String),
}

enum Local {
    /// Not looked for (no hash or size recorded), or looked for and not found.
    Idle,
    Searching,
    Found(String),
}

struct Row {
    need: Need,
    installed: bool,
    local: Local,
    lookup: Lookup,
    started: bool,
}

#[derive(Default)]
pub(crate) struct Needs {
    title: String,
    rows: Vec<Row>,
    pending: Option<GraphDoc>,
    dismissed: bool,
    checked: Option<Instant>,
}

/// The model folder a reference's kind installs into (the source's guess otherwise).
fn folder_of(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "checkpoint" => "checkpoints",
        "diffusion_model" => "diffusion_models",
        "vae" => "vae",
        "lora" => "loras",
        "text_encoder" => "text_encoders",
        "upscale" => "upscale_models",
        "controlnet" => "controlnet",
        "embedding" => "embeddings",
        _ => return None,
    })
}

impl Needs {
    /// Only a list with rows is drawn: a workflow waiting for the engine has nothing to show yet, and a card
    /// around nothing says nothing.
    pub(super) fn visible(&self) -> bool {
        !self.dismissed && !self.rows.is_empty()
    }

    fn take_pending(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = get::engine(cx) else {
            return;
        };
        let Some(doc) = self.pending.take() else {
            return;
        };
        let models = engine.models();
        let needs = origins::needs(&doc, &models);
        if needs.is_empty() {
            return; // a workflow with every model installed leaves the list of the last one as it is
        }
        tracing::info!(
            "workflow {:?} needs {} model(s) that are not installed",
            doc.meta.title,
            needs.len()
        );
        self.title = if doc.meta.title.is_empty() {
            "This workflow".into()
        } else {
            doc.meta.title.clone()
        };
        self.dismissed = false;
        self.checked = None;
        self.rows = needs
            .into_iter()
            .map(|need| Row {
                local: if need.model.sha256.is_some() && need.model.size.is_some() {
                    Local::Searching
                } else {
                    Local::Idle
                },
                need,
                installed: false,
                lookup: Lookup::Idle,
                started: false,
            })
            .collect();
        // Renamed or moved copies: hash the same-size files not hashed yet (local only).
        let wanted: Vec<(usize, graft_types::ModelRef)> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r.local, Local::Searching))
            .map(|(i, r)| (i, r.need.model.clone()))
            .collect();
        if wanted.is_empty() {
            return;
        }
        let title = self.title.clone();
        crate::rt::call(
            cx,
            async move {
                let m = models.clone();
                let found = tokio::task::spawn_blocking(move || {
                    wanted
                        .into_iter()
                        .map(|(i, want)| (i, origins::find_renamed(&m, &want).map(|e| e.name)))
                        .collect::<Vec<_>>()
                })
                .await
                .unwrap_or_default();
                if found.iter().any(|(_, f)| f.is_some())
                    && let Err(e) = engine.scan_models().await
                {
                    tracing::warn!("model scan after the renamed-file search: {e}");
                }
                found
            },
            move |this, found, cx| {
                if this.title != title {
                    return; // another workflow's list replaced this one
                }
                for (i, name) in found {
                    if let Some(row) = this.rows.get_mut(i) {
                        row.local = match name {
                            Some(n) => {
                                tracing::info!("found {} as {n} by its hash", row.need.model.name);
                                Local::Found(n)
                            }
                            None => Local::Idle,
                        };
                    }
                }
                this.checked = None;
                cx.notify();
            },
        );
    }

    /// Marks the rows whose model is installed now (every few seconds).
    fn recheck(&mut self, cx: &App) {
        if self
            .checked
            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            return;
        }
        self.checked = Some(Instant::now());
        let Some(engine) = get::engine(cx) else {
            return;
        };
        let models = engine.models();
        for row in &mut self.rows {
            row.installed = origins::state(&models, &row.need.model).is_none();
        }
    }

    fn lookup(&mut self, ix: usize, input: SourceInput, cx: &mut Context<Self>) {
        let Some(engine) = get::engine(cx) else {
            if let Some(r) = self.rows.get_mut(ix) {
                r.lookup = Lookup::Failed(get::NO_ENGINE.into());
            }
            cx.notify();
            return;
        };
        let Some(row) = self.rows.get_mut(ix) else {
            return;
        };
        row.lookup = Lookup::Busy;
        cx.notify();
        let (hf, civitai) = match &input {
            SourceInput::HuggingFace { .. } => (true, false),
            SourceInput::Url { .. } => (false, false),
            _ => (false, true),
        };
        let store = engine.credentials().clone();
        let name = row.need.model.name.clone();
        crate::rt::call(
            cx,
            async move {
                let auth = get::read_auth(&store, hf, civitai).await;
                let net = NetworkSettings::load();
                match tokio::task::spawn_blocking(move || {
                    graft_core::sources::resolve(&input, &net, &auth)
                })
                .await
                {
                    Ok(Ok(Resolution::Ready { model })) => Ok(model),
                    Ok(Ok(Resolution::Choose { repo, .. })) => Err(format!(
                        "{repo} has several files; install the one you want under Get models"
                    )),
                    Ok(Err(e)) => Err(e.message),
                    Err(e) => Err(format!("the lookup failed: {e}")),
                }
            },
            move |this, answer, cx| {
                if let Some(row) = this.rows.get_mut(ix)
                    && row.need.model.name == name
                {
                    row.lookup = match answer {
                        Ok(mut model) => {
                            if let Some(folder) = folder_of(row.need.model.kind.as_str()) {
                                for f in &mut model.files {
                                    f.folder = folder.to_owned();
                                }
                            }
                            Lookup::Found(model)
                        }
                        Err(e) => Lookup::Failed(e),
                    };
                }
                cx.notify();
            },
        );
    }

    fn download(&mut self, ix: usize, cx: &mut Context<Self>) {
        let Some(row) = self.rows.get_mut(ix) else {
            return;
        };
        let Lookup::Found(model) = &row.lookup else {
            return;
        };
        let model = model.clone();
        row.started = true;
        if let Some(get) = get::view() {
            get.update(cx, |g, cx| g.start(model, cx));
        }
        cx.notify();
    }

    fn download_declared(
        &mut self,
        ix: usize,
        plugin: String,
        model: String,
        cx: &mut Context<Self>,
    ) {
        if let Some(row) = self.rows.get_mut(ix) {
            row.started = true;
        }
        if let Some(bridge) = get::bridge() {
            bridge.update(cx, |b, cx| b.download_model(&plugin, &model, cx));
        }
        cx.notify();
    }

    fn render_row(&self, ix: usize, row: &Row, offline: bool, cx: &mut Context<Self>) -> Div {
        let small = |s: String, ink: tk::ColorRole| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(ink))
                .child(s)
        };
        let m = &row.need.model;
        let size = m.size.map(size_label).unwrap_or_default();
        let state = if row.installed {
            match &row.local {
                Local::Found(n) => (format!("Found as {n}"), tk::ColorRole::Ok),
                _ => ("Installed".to_owned(), tk::ColorRole::Ok),
            }
        } else {
            match (&row.local, row.need.state) {
                (Local::Searching, _) => (
                    "Looking for a renamed copy…".to_owned(),
                    tk::ColorRole::Muted,
                ),
                (_, NeedState::Different) => (
                    "A different file has this name".to_owned(),
                    tk::ColorRole::Warn,
                ),
                _ => ("Not installed".to_owned(), tk::ColorRole::Warn),
            }
        };
        let models = get::engine(cx).map(|e| e.models());
        let plugin = models.as_ref().and_then(|m| row.need.plugin(m));
        let lookup = row.need.lookup();
        let sources = if row.need.sources.is_empty() {
            "No download source recorded".to_owned()
        } else {
            row.need
                .sources
                .iter()
                .map(origins::label)
                .collect::<Vec<_>>()
                .join(" · ")
        };
        let mut actions = div()
            .flex()
            .justify_end()
            .gap(theme::px_space(tk::Space::S));
        let mut details = None;
        if !row.installed && row.need.state == NeedState::Different {
            // Downloading would replace the installed file of the same name: never offered.
            details = Some(small(
                "The workflow runs with the installed file (a warning says so); Locate in the node's hover card picks another.".into(),
                tk::ColorRole::Faint,
            ));
        } else if !row.installed {
            if let Some((p, model)) = plugin {
                actions = actions.child(
                    text_button(("need-declared", ix), "Download", true, !row.started).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.download_declared(ix, p.clone(), model.clone(), cx)
                        }),
                    ),
                );
            } else {
                match &row.lookup {
                    Lookup::Idle | Lookup::Failed(_) => {
                        let (label, input) = match (lookup, &m.sha256) {
                            (Some(input), _) => ("Look up", Some(input)),
                            (None, Some(sha)) => (
                                "Find on Civitai",
                                Some(SourceInput::CivitaiHash {
                                    sha256: sha.as_str().to_owned(),
                                }),
                            ),
                            (None, None) => ("Look up", None),
                        };
                        if let Some(input) = input {
                            actions = actions.child(
                                text_button(("need-lookup", ix), label, true, !offline).on_click(
                                    cx.listener(move |this, _, _, cx| {
                                        this.lookup(ix, input.clone(), cx)
                                    }),
                                ),
                            );
                        }
                        if let Lookup::Failed(e) = &row.lookup {
                            details = Some(small(e.clone(), tk::ColorRole::Error));
                        }
                    }
                    Lookup::Busy => {
                        details = Some(small("Looking it up…".into(), tk::ColorRole::Muted))
                    }
                    Lookup::Found(found) => {
                        let differs = matches!(
                            (&m.sha256, found.files.first().and_then(|f| f.sha256.as_ref())),
                            (Some(want), Some(got)) if want.as_str() != got
                        );
                        let licence = found.license.as_ref().map(|l| {
                            if l.note.is_empty() {
                                format!("Licence: {}", l.name)
                            } else {
                                format!("Licence: {} ({})", l.name, l.note)
                            }
                        });
                        let link = found
                            .license
                            .as_ref()
                            .and_then(|l| l.url.clone())
                            .or_else(|| found.page.clone());
                        details = Some(
                            div()
                                .flex()
                                .flex_col()
                                .gap(theme::px_space(tk::Space::Xxs))
                                .child(small(
                                    format!(
                                        "{} from {}: {}",
                                        if found.total_bytes() > 0 { size_label(found.total_bytes()) } else { "size unknown".into() },
                                        found.source,
                                        found.files.iter().map(|f| f.relative()).collect::<Vec<_>>().join(", ")
                                    ),
                                    tk::ColorRole::Muted,
                                ))
                                .children(licence.map(|l| small(l, tk::ColorRole::Muted)))
                                .when(found.gated, |d| {
                                    d.child(small(
                                        "Gated: accept its terms on its page first; your Hugging Face token (Preferences > Models) is used for huggingface.co only.".into(),
                                        tk::ColorRole::Warn,
                                    ))
                                })
                                .when(differs, |d| {
                                    d.child(small(
                                        "The source now has a different file than the one the workflow was saved with.".into(),
                                        tk::ColorRole::Warn,
                                    ))
                                }),
                        );
                        if let Some(url) = link {
                            actions = actions.child(
                                text_button(("need-terms", ix), "Terms", false, true)
                                    .on_click(move |_, _, cx| cx.open_url(&url)),
                            );
                        }
                        actions = actions.child(
                            text_button(
                                ("need-download", ix),
                                if row.started {
                                    "Downloading"
                                } else {
                                    "Download"
                                },
                                true,
                                !row.started,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| this.download(ix, cx))),
                        );
                    }
                }
            }
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chip(m.kind.as_str().to_owned(), tk::ColorRole::Accent))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .type_role(tk::TypeRole::UiSmallStrong)
                            .child(m.name.clone()),
                    )
                    .child(
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::Value)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(size),
                    ),
            )
            .child(small(state.0, state.1))
            .child(small(sources, tk::ColorRole::Faint))
            .children(details)
            .child(actions)
    }
}

impl Render for Needs {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.take_pending(cx);
        if !self.visible() || self.rows.is_empty() {
            return div();
        }
        self.recheck(cx);
        let offline = NetworkSettings::load().offline;
        let missing = self.rows.iter().filter(|r| !r.installed).count();
        let line = if missing == 0 {
            "Every model it needs is installed now.".to_owned()
        } else {
            format!(
                "{missing} model{} not installed. Get {} here, or use Locate in the node's hover card.",
                if missing == 1 { " is" } else { "s are" },
                if missing == 1 { "it" } else { "them" }
            )
        };
        let mut list = div()
            .id("workflow-needs-list")
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .max_h(theme::px_size(tk::Size::ModelsDetailHeight))
            .overflow_y_scroll();
        for ix in 0..self.rows.len() {
            list = list.child(self.render_row(ix, &self.rows[ix], offline, cx));
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .type_role(tk::TypeRole::Title)
                                    .child(format!("{} needs models", self.title)),
                            )
                            .child(
                                div()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(line),
                            ),
                    )
                    .child(
                        text_button("workflow-needs-close", if missing == 0 { "Done" } else { "Not now" }, false, true)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.dismissed = true;
                                cx.notify();
                            })),
                    ),
            )
            .when(offline, |d| {
                d.child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Warn))
                        .child("Graft is set to work offline (Preferences > Network and privacy): lookups are off."),
                )
            })
            .children(get::target(cx))
            .child(list)
    }
}
