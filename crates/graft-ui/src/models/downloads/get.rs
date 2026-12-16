//! Get models, in the downloads card: the starter models per family (`graft_core::sources::starters`),
//! offered on first run while there is no model yet and in the Models window, and install by Hugging
//! Face repo or link, Civitai version or link, or any HTTPS link. A lookup asks the source first (name,
//! size, source, licence, gated); clicking Download is the consent. Files go through Graft's downloader
//! (`graft_core::download`) into Graft's model folder, then the registry is rescanned.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::download as installer;
use graft_core::sources::{
    self, Auth, CIVITAI_KEY_ACCOUNT, Host, NetworkSettings, Resolution, ResolvedModel, SourceInput,
};
use graft_core::{CredentialStore, HF_TOKEN_ACCOUNT, LocalEngine, ModelQuery};
use graft_registry::download::{DownloadProgress, DownloadState};
use graft_tokens as tk;
use graft_types::Sha256;
use graft_types::fs_util::size_label;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use super::{Actions, DownloadItem, item_row};
use crate::bridge::EngineBridge;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, text_button};

thread_local! {
    static VIEW: RefCell<Option<Entity<GetModels>>> = const { RefCell::new(None) };
    static BRIDGE: RefCell<Option<Entity<EngineBridge>>> = const { RefCell::new(None) };
}

pub(super) fn install(cx: &mut App) {
    let view = cx.new(|_| GetModels::default());
    VIEW.with(|v| *v.borrow_mut() = Some(view));
}

pub(super) fn view() -> Option<Entity<GetModels>> {
    VIEW.with(|v| v.borrow().clone())
}

pub(super) fn set_bridge(bridge: &Entity<EngineBridge>) {
    BRIDGE.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_none() {
            *b = Some(bridge.clone());
        }
    });
}

pub(super) fn bridge() -> Option<Entity<EngineBridge>> {
    BRIDGE.with(|b| b.borrow().clone())
}

pub(super) fn engine(cx: &App) -> Option<Arc<LocalEngine>> {
    BRIDGE.with(|b| {
        b.borrow()
            .as_ref()
            .and_then(|b| b.read(cx).engine().cloned())
    })
}

/// The folder choice for a looked-up file: `""` keeps the folder the source suggested.
const FOLDERS: [(&str, &str); 9] = [
    ("", "Auto"),
    ("checkpoints", "Checkpoint"),
    ("diffusion_models", "Diffusion model"),
    ("loras", "LoRA"),
    ("vae", "VAE"),
    ("text_encoders", "Text encoder"),
    ("controlnet", "ControlNet"),
    ("upscale_models", "Upscaler"),
    ("embeddings", "Embedding"),
];

/// Row ids of this card's downloads sit above the bridge board's.
const ROW_BASE: usize = 10_000;

pub(super) const NO_ENGINE: &str =
    "Installing models needs Graft's own engine; this window is attached to another one.";

enum Lookup {
    Idle,
    Busy,
    Found(Resolution),
    Failed(String),
}

enum Msg {
    Progress(DownloadProgress),
    Done(Result<usize, String>),
}

struct Install {
    model: ResolvedModel,
    item: DownloadItem,
    cancel: Arc<AtomicBool>,
}

pub(crate) struct GetModels {
    expanded: bool,
    input: Option<Entity<InputState>>,
    subscriptions: Vec<Subscription>,
    folder: usize,
    lookup: Lookup,
    installs: Vec<Install>,
    /// Starter id → every file is installed (cleared after each install and with another download folder).
    installed: RefCell<HashMap<String, bool>>,
    /// What changing the download folder said.
    target_said: Option<(String, tk::ColorRole)>,
    /// First run (nothing installed, the offer not answered), re-read every few seconds.
    first_run: Cell<Option<(bool, Instant)>>,
    dismissed: bool,
}

impl Default for GetModels {
    fn default() -> Self {
        Self {
            expanded: false,
            input: None,
            subscriptions: Vec::new(),
            folder: 0,
            lookup: Lookup::Idle,
            installs: Vec::new(),
            installed: RefCell::new(HashMap::new()),
            target_said: None,
            first_run: Cell::new(None),
            dismissed: false,
        }
    }
}

/// The secrets a step may use, from the OS keychain (a keychain error reads as "none").
pub(super) async fn read_auth(store: &CredentialStore, hf: bool, civitai: bool) -> Auth {
    let get = |account: &'static str| {
        let store = store.clone();
        async move {
            store
                .get_async(account.to_owned())
                .await
                .ok()
                .flatten()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        }
    };
    Auth {
        hf_token: if hf {
            get(HF_TOKEN_ACCOUNT).await
        } else {
            None
        },
        civitai_key: if civitai {
            get(CIVITAI_KEY_ACCOUNT).await
        } else {
            None
        },
    }
}

/// Where models are downloaded, with Change… (under the title of the list of needed models, else of Get
/// models).
pub(super) fn target(cx: &App) -> Option<Div> {
    let view = view()?;
    let said = view.read(cx).target_said.clone();
    target_row(view, said, cx)
}

fn target_row(
    view: Entity<GetModels>,
    said: Option<(String, tk::ColorRole)>,
    cx: &App,
) -> Option<Div> {
    let dir = engine(cx)?.download_folder();
    let small = |text: String, ink: tk::ColorRole| {
        div()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(ink))
            .child(text)
    };
    let row = div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(
            small(
                format!("Downloads to {}", dir.display()),
                tk::ColorRole::Muted,
            )
            .flex_1()
            .min_w_0(),
        )
        .child(
            text_button("download-target", "Change…", false, true)
                .on_click(move |_, _, cx| view.update(cx, |v, cx| v.change_target(cx))),
        );
    Some(
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(row)
            .children(said.map(|(text, ink)| small(text, ink))),
    )
}

impl GetModels {
    /// Change…: the chosen folder is the download folder from now on.
    fn change_target(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = engine(cx) else { return };
        let picked = crate::folders::pick(cx);
        cx.spawn(async move |this, cx| {
            let Some(picked) = picked.await.transpose() else {
                return;
            };
            this.update(cx, |_, cx| {
                crate::rt::call(
                    cx,
                    async move {
                        let text = picked?.display().to_string();
                        let config = crate::prefs::store::user_file();
                        crate::folders::set_downloads(&engine, config.as_deref(), &text)
                    },
                    |this, done, cx| {
                        this.target_said = done.err().map(|e| (e, tk::ColorRole::Error));
                        this.installed.borrow_mut().clear();
                        cx.notify();
                    },
                );
            })
            .ok();
        })
        .detach();
    }

    fn running(&self) -> bool {
        self.installs
            .iter()
            .any(|i| !i.item.finished && !i.item.failed)
    }

    /// The first-run offer is open: no model in the registry and the offer not answered yet.
    fn first_run_open(&self, cx: &App) -> bool {
        if self.dismissed {
            return false;
        }
        if let Some((open, at)) = self.first_run.get()
            && at.elapsed() < Duration::from_secs(3)
        {
            return open;
        }
        let open = !sources::starters::seen()
            && engine(cx).is_some_and(|e| e.models().list(&ModelQuery::default()).is_empty());
        self.first_run.set(Some((open, Instant::now())));
        open
    }

    /// Shown in the downloads card: with the Models window, on first run, or while one of its
    /// downloads runs.
    pub(super) fn visible(&self, models_open: bool, cx: &App) -> bool {
        models_open || self.running() || self.first_run_open(cx)
    }

    fn starter_installed(&self, id: &str, cx: &App) -> bool {
        if let Some(v) = self.installed.borrow().get(id) {
            return *v;
        }
        let Some(engine) = engine(cx) else {
            return false;
        };
        let Some(s) = sources::starters().iter().find(|s| s.id == id) else {
            return false;
        };
        let dir = engine.download_folder();
        let models = engine.models();
        let model = s.resolved(&NetworkSettings::default());
        let all = model.files.iter().all(|f| {
            installer::in_place(f, &dir) || installer::installed_anywhere(&models, f).is_some()
        });
        self.installed.borrow_mut().insert(id.to_owned(), all);
        all
    }

    fn lookup_text(&mut self, cx: &mut Context<Self>) {
        let Some(input) = &self.input else { return };
        let text = input.read(cx).value().to_string();
        match sources::parse(&text) {
            Ok(parsed) => self.lookup(parsed, cx),
            Err(e) => {
                self.lookup = Lookup::Failed(e);
                cx.notify();
            }
        }
    }

    fn lookup(&mut self, input: SourceInput, cx: &mut Context<Self>) {
        let Some(engine) = engine(cx) else {
            self.lookup = Lookup::Failed(NO_ENGINE.into());
            cx.notify();
            return;
        };
        self.lookup = Lookup::Busy;
        cx.notify();
        let store = engine.credentials().clone();
        let (hf, civitai) = match &input {
            SourceInput::HuggingFace { .. } => (true, false),
            SourceInput::CivitaiVersion { .. }
            | SourceInput::CivitaiModel { .. }
            | SourceInput::CivitaiHash { .. } => (false, true),
            SourceInput::Url { .. } => (false, false),
        };
        crate::rt::call(
            cx,
            async move {
                let auth = read_auth(&store, hf, civitai).await;
                let net = NetworkSettings::load();
                match tokio::task::spawn_blocking(move || sources::resolve(&input, &net, &auth))
                    .await
                {
                    Ok(Ok(r)) => Ok(r),
                    Ok(Err(e)) => Err(e.message),
                    Err(e) => Err(format!("the lookup failed: {e}")),
                }
            },
            |this, answer, cx| {
                this.lookup = match answer {
                    Ok(r) => Lookup::Found(r),
                    Err(e) => Lookup::Failed(e),
                };
                cx.notify();
            },
        );
    }

    pub(super) fn start(&mut self, model: ResolvedModel, cx: &mut Context<Self>) {
        if self
            .installs
            .iter()
            .any(|i| i.model.key == model.key && !i.item.finished && !i.item.failed)
        {
            return;
        }
        let Some(engine) = engine(cx) else {
            self.lookup = Lookup::Failed(NO_ENGINE.into());
            cx.notify();
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let item = DownloadItem {
            plugin: model.host.label().to_owned(),
            model: model.key.clone(),
            title: model.title.clone(),
            progress: None,
            message: Some("Starting".into()),
            failed: false,
            finished: false,
            waiting: false,
        };
        let install = Install {
            model: model.clone(),
            item,
            cancel: cancel.clone(),
        };
        match self.installs.iter().position(|i| i.model.key == model.key) {
            Some(ix) => self.installs[ix] = install,
            None => self.installs.push(install),
        }
        tracing::info!(
            "model install: {} from {} (the user clicked Download)",
            model.title,
            model.source
        );
        cx.notify();
        let key = model.key.clone();
        let (tx, rx) = async_channel::unbounded::<Msg>();
        let store = engine.credentials().clone();
        let _ = crate::rt::spawn(async move {
            let auth = read_auth(
                &store,
                model.gated && model.host == Host::HuggingFace,
                model.host == Host::Civitai,
            )
            .await;
            let net = NetworkSettings::load();
            let dir = engine.download_folder();
            let progress = tx.clone();
            let done = tokio::task::spawn_blocking(move || {
                installer::install(&model, &dir, &auth, &net, &cancel, &move |p| {
                    let _ = progress.try_send(Msg::Progress(p));
                })
            })
            .await;
            let result = match done {
                Ok(Ok(files)) => {
                    if let Err(e) = engine.scan_models().await {
                        tracing::warn!(
                            "model scan after the install: {e}; the model shows after the next scan"
                        );
                    }
                    let models = engine.models();
                    for f in &files {
                        models.record_verified(&f.path, Sha256::new(&f.sha256));
                    }
                    Ok(files.len())
                }
                Ok(Err(e)) => Err(e.message),
                Err(e) => Err(format!("the download task failed: {e}")),
            };
            let _ = tx.send(Msg::Done(result)).await;
        });
        cx.spawn(async move |this, cx| {
            while let Ok(msg) = rx.recv().await {
                let end = matches!(msg, Msg::Done(_));
                if this.update(cx, |v, cx| v.receive(&key, msg, cx)).is_err() || end {
                    break;
                }
            }
        })
        .detach();
    }

    fn receive(&mut self, key: &str, msg: Msg, cx: &mut Context<Self>) {
        let Some(inst) = self.installs.iter_mut().find(|i| i.model.key == key) else {
            return;
        };
        let item = &mut inst.item;
        match msg {
            Msg::Progress(p) => {
                if p.message.is_some() {
                    item.message = p.message.clone();
                } else if item.message.as_deref() == Some("Starting") {
                    item.message = None;
                }
                item.progress = Some(p);
            }
            Msg::Done(Ok(_)) => {
                item.finished = true;
                item.failed = false;
                item.message = Some("Installed; the model picker lists it now".into());
                if let Some(p) = &mut item.progress {
                    p.state = DownloadState::Done;
                    p.done_bytes = p.total_bytes;
                }
                self.installed.borrow_mut().clear();
                self.first_run.set(None);
            }
            Msg::Done(Err(e)) => {
                item.failed = true;
                item.message = Some(e);
            }
        }
        cx.notify();
    }

    fn actions(&self, ix: usize, cx: &mut Context<Self>) -> Actions {
        let weak = cx.entity().downgrade();
        let act = |f: fn(&mut Self, usize, &mut Context<Self>)| -> super::Act {
            let weak = weak.clone();
            Rc::new(move |_, cx| {
                weak.update(cx, |this, cx| f(this, ix, cx)).ok();
            })
        };
        Actions {
            retry: act(|this, ix, cx| {
                if let Some(m) = this.installs.get(ix).map(|i| i.model.clone()) {
                    this.start(m, cx);
                }
            }),
            cancel: act(|this, ix, _| {
                if let Some(i) = this.installs.get(ix) {
                    i.cancel.store(true, Ordering::Relaxed);
                }
            }),
            dismiss: act(|this, ix, cx| {
                if ix < this.installs.len() {
                    this.installs.remove(ix);
                }
                cx.notify();
            }),
        }
    }

    fn ensure_input(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(i) = &self.input {
            return i.clone();
        }
        let state = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("owner/name, a Civitai link or version, or an https link")
        });
        self.subscriptions.push(cx.subscribe_in(
            &state,
            window,
            |this, _, event: &InputEvent, _, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.lookup_text(cx);
                }
            },
        ));
        self.input = Some(state.clone());
        state
    }

    fn render_starters(&self, cx: &mut Context<Self>) -> Div {
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::S));
        for (ix, s) in sources::starters().iter().enumerate() {
            let installed = self.starter_installed(&s.id, cx);
            let key = format!("starter:{}", s.id);
            let busy = self
                .installs
                .iter()
                .any(|i| i.model.key == key && !i.item.finished && !i.item.failed);
            let licence = s
                .license
                .as_ref()
                .map(|l| l.name.clone())
                .unwrap_or_default();
            let (label, primary, enabled) = match (installed, busy) {
                (true, _) => ("Installed", false, false),
                (_, true) => ("Downloading", false, false),
                _ => ("Download", true, true),
            };
            let id = s.id.clone();
            let button = text_button(("starter-get", ix), label, primary, enabled).on_click(
                cx.listener(move |this, _, _, cx| {
                    if let Some(s) = sources::starters().iter().find(|s| s.id == id) {
                        sources::starters::mark_seen();
                        let model = s.resolved(&NetworkSettings::load());
                        this.start(model, cx);
                    }
                }),
            );
            list = list.child(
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
                            .gap(theme::px_space(tk::Space::Xxs))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme::px_space(tk::Space::S))
                                    .child(chip(s.family.clone(), tk::ColorRole::Accent))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .type_role(tk::TypeRole::UiSmallStrong)
                                            .child(s.title.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(format!(
                                        "{} · {} file{} · {licence}",
                                        size_label(s.total_bytes()),
                                        s.files.len(),
                                        if s.files.len() == 1 { "" } else { "s" }
                                    )),
                            )
                            .child(
                                div()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Faint))
                                    .child(s.description.clone()),
                            ),
                    )
                    .child(div().flex_none().child(button)),
            );
        }
        list
    }

    fn render_found(&self, cx: &mut Context<Self>) -> Option<Div> {
        let small = |s: String, ink: tk::ColorRole| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(ink))
                .child(s)
        };
        match &self.lookup {
            Lookup::Idle => None,
            Lookup::Busy => Some(small("Looking it up…".into(), tk::ColorRole::Muted)),
            Lookup::Failed(e) => Some(small(e.clone(), tk::ColorRole::Error)),
            Lookup::Found(Resolution::Choose { repo, choices }) => {
                let mut list = div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(small(
                        format!("{repo} has several weight files; choose one:"),
                        tk::ColorRole::Muted,
                    ));
                for (ix, c) in choices.iter().enumerate() {
                    let input = c.input.clone();
                    list = list.child(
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
                                    .type_role(tk::TypeRole::Value)
                                    .child(c.path.clone()),
                            )
                            .child(small(size_label(c.size), tk::ColorRole::Faint))
                            .child(
                                text_button(("source-choose", ix), "Choose", false, true).on_click(
                                    cx.listener(move |this, _, _, cx| {
                                        this.lookup(input.clone(), cx)
                                    }),
                                ),
                            ),
                    );
                }
                Some(list)
            }
            Lookup::Found(Resolution::Ready { model }) => {
                let mut m = model.clone();
                let folder = FOLDERS[self.folder].0;
                if !folder.is_empty() {
                    for f in &mut m.files {
                        f.folder = folder.to_owned();
                    }
                }
                let dir = engine(cx).map(|e| e.download_folder()).unwrap_or_default();
                let target = m
                    .files
                    .iter()
                    .map(|f| dir.join(f.relative()).display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let size = if m.total_bytes() > 0 {
                    size_label(m.total_bytes())
                } else {
                    "size unknown".into()
                };
                let licence = m.license.as_ref().map(|l| {
                    if l.note.is_empty() {
                        format!("Licence: {}", l.name)
                    } else {
                        format!("Licence: {} ({})", l.name, l.note)
                    }
                });
                let link = m
                    .license
                    .as_ref()
                    .and_then(|l| l.url.clone())
                    .or_else(|| m.page.clone());
                let page = m.page.clone();
                let hashed = m.files.iter().all(|f| f.sha256.is_some());
                let start = m.clone();
                Some(
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme::px_space(tk::Space::Xxs))
                        .p(theme::px_space(tk::Space::S))
                        .rounded(theme::px_radius(tk::Radius::Small))
                        .bg(theme::color(tk::ColorRole::Field))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmallStrong)
                                .child(m.title.clone()),
                        )
                        .child(small(format!("{size} from {}", m.source), tk::ColorRole::Muted))
                        .child(small(format!("Downloads to {target}"), tk::ColorRole::Faint))
                        .children(licence.map(|l| small(l, tk::ColorRole::Muted)))
                        .when(m.gated, |d| {
                            d.child(small(
                                "Gated: accept its terms on its page first; your Hugging Face token (Preferences > Models) is used for huggingface.co only.".into(),
                                tk::ColorRole::Warn,
                            ))
                        })
                        .when(!hashed, |d| {
                            d.child(small(
                                "The source publishes no hash: Graft computes it while the file arrives.".into(),
                                tk::ColorRole::Faint,
                            ))
                        })
                        .child(
                            div()
                                .flex()
                                .justify_end()
                                .gap(theme::px_space(tk::Space::S))
                                .children(link.map(|url| {
                                    text_button("source-terms", "Terms", false, true)
                                        .on_click(move |_, _, cx| cx.open_url(&url))
                                }))
                                .children(page.filter(|_| m.license.is_some()).map(|url| {
                                    text_button("source-page", "Page", false, true)
                                        .on_click(move |_, _, cx| cx.open_url(&url))
                                }))
                                .child(text_button("source-download", "Download", true, true).on_click(
                                    cx.listener(move |this, _, _, cx| this.start(start.clone(), cx)),
                                )),
                        ),
                )
            }
        }
    }
}

impl Render for GetModels {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let first = self.first_run_open(cx);
        let expanded = self.expanded || first;
        let listed = super::needs::view().is_some_and(|v| v.read(cx).visible());
        let target = if expanded && !listed {
            target_row(cx.entity(), self.target_said.clone(), cx)
        } else {
            None
        };
        let small = |s: &'static str, ink: tk::ColorRole| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(ink))
                .child(s)
        };
        let header = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(div().type_role(tk::TypeRole::Title).child("Get models"))
                    .child(small(
                        if first {
                            "No models yet. Start with one of these, or install one by link."
                        } else {
                            "Starter models per family, or install by Hugging Face repo, Civitai or link."
                        },
                        tk::ColorRole::Muted,
                    )),
            )
            .when(first, |d| {
                d.child(text_button("get-models-later", "Not now", false, true).on_click(cx.listener(
                    |this, _, _, cx| {
                        sources::starters::mark_seen();
                        this.dismissed = true;
                        this.expanded = false;
                        cx.notify();
                    },
                )))
            })
            .when(!first, |d| {
                d.child(
                    text_button("get-models-toggle", if expanded { "Hide" } else { "Show" }, false, true)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.expanded = !this.expanded;
                            cx.notify();
                        })),
                )
            });
        let mut body = div()
            .id("get-models-body")
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .max_h(theme::px_size(tk::Size::ModelsDetailHeight))
            .overflow_y_scroll();
        if expanded {
            let input = self.ensure_input(window, cx);
            let mut kinds = div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::Xxs));
            for (ix, (_, label)) in FOLDERS.iter().enumerate() {
                kinds = kinds.child(
                    text_button(("source-folder", ix), *label, ix == self.folder, true).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.folder = ix;
                            cx.notify();
                        }),
                    ),
                );
            }
            body = body
                .child(crate::widgets::section_title("Starter models"))
                .child(self.render_starters(cx))
                .child(crate::widgets::section_title("Install by link"))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(div().flex_1().min_w_0().child(Input::new(&input)))
                        .child(
                            text_button("source-lookup", "Look up", true, !matches!(self.lookup, Lookup::Busy))
                                .on_click(cx.listener(|this, _, _, cx| this.lookup_text(cx))),
                        ),
                )
                .child(small(
                    "A Hugging Face repo (owner/name, or a link to one file), a Civitai model link or version number, or any https link to one file.",
                    tk::ColorRole::Faint,
                ))
                .child(div().flex().flex_col().gap(theme::px_space(tk::Space::Xxs)).child(small("Install as", tk::ColorRole::Muted)).child(kinds))
                .children(self.render_found(cx));
        }
        let mut rows = div().flex().flex_col().gap(theme::px_space(tk::Space::M));
        let has_rows = !self.installs.is_empty();
        for ix in 0..self.installs.len() {
            let actions = self.actions(ix, cx);
            rows = rows.child(item_row(ROW_BASE + ix, &self.installs[ix].item, actions));
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(header)
            .children(target)
            .when(expanded, |d| d.child(body))
            .when(has_rows, |d| d.child(rows))
    }
}
