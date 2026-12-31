//! Get models, the end of the Models panel's list: install by Hugging Face repo or link, Civitai version or link, or any
//! HTTPS link. A lookup asks the source first (name, size, source, licence, gated); Download then goes the way of
//! every other one ([`super::ask`]).

use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::sources::{
    self, Auth, CIVITAI_KEY_ACCOUNT, Host, NetworkSettings, Resolution, ResolvedModel, SourceInput,
};
use graft_core::{
    CredentialStore, DownloadRequest, DownloadWhat, EngineEvent, HF_TOKEN_ACCOUNT, LocalEngine,
};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use crate::bridge::{BridgeEvent, EngineBridge};
use crate::models::controls::{self, small, token_note};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, text_button};

thread_local! {
    static VIEW: RefCell<Option<Entity<GetModels>>> = const { RefCell::new(None) };
    static BRIDGE: RefCell<Option<Entity<EngineBridge>>> = const { RefCell::new(None) };
}

pub(super) fn install(cx: &mut App) {
    let view = cx.new(|_| GetModels::default());
    VIEW.with(|v| *v.borrow_mut() = Some(view));
    BRIDGE.with(|b| *b.borrow_mut() = None);
}

pub(crate) fn view() -> Option<Entity<GetModels>> {
    VIEW.with(|v| v.borrow().clone())
}

/// The bridge the downloads go through (the first one stays). What is offered and what the workflow needs
/// follow the model folders from then on.
pub(super) fn attach(bridge: &Entity<EngineBridge>, cx: &mut App) {
    if self::bridge().is_some() {
        return;
    }
    BRIDGE.with(|b| *b.borrow_mut() = Some(bridge.clone()));
    cx.subscribe(bridge, |_, event: &BridgeEvent, cx| {
        if matches!(*event.0, EngineEvent::ModelsChanged) {
            super::needs::refresh(cx);
        }
    })
    .detach();
}

pub(super) fn bridge() -> Option<Entity<EngineBridge>> {
    BRIDGE.with(|b| b.borrow().clone())
}

pub(crate) fn engine(cx: &App) -> Option<Arc<LocalEngine>> {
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

pub(super) const NO_ENGINE: &str =
    "Installing models needs Graft's own engine; this window is attached to another one.";

#[derive(Default)]
enum Lookup {
    #[default]
    Idle,
    Busy,
    Found(Resolution),
    Failed(String),
}

#[derive(Default)]
pub(crate) struct GetModels {
    /// It shows what a link given to it leads to, and no field of its own.
    bare: bool,
    /// What the panel's search field holds, in lower case.
    query: String,
    input: Option<Entity<InputState>>,
    subscriptions: Vec<Subscription>,
    folder: usize,
    lookup: Lookup,
    /// What changing the download folder said.
    target_said: Option<(String, tk::ColorRole)>,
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

/// Asks the source of a link what is there.
pub(super) async fn resolve(
    engine: Arc<LocalEngine>,
    input: SourceInput,
) -> Result<Resolution, String> {
    let (hf, civitai) = match &input {
        SourceInput::HuggingFace { .. } => (true, false),
        SourceInput::CivitaiVersion { .. }
        | SourceInput::CivitaiModel { .. }
        | SourceInput::CivitaiHash { .. } => (false, true),
        SourceInput::Url { .. } => (false, false),
    };
    let auth = read_auth(engine.credentials(), hf, civitai).await;
    let net = NetworkSettings::load();
    let asked = tokio::task::spawn_blocking(move || sources::resolve(&input, &net, &auth)).await;
    match asked {
        Ok(answer) => answer.map_err(|e| e.message),
        Err(e) => Err(format!("the lookup failed: {e}")),
    }
}

/// The files of a repository to choose from.
pub(super) fn choices(
    id: &'static str,
    repo: &str,
    choices: &[sources::Choice],
    choose: Rc<dyn Fn(SourceInput, &mut App)>,
) -> Div {
    let rows = choices.iter().enumerate().map(|(ix, c)| {
        let (input, choose) = (c.input.clone(), choose.clone());
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .type_role(tk::TypeRole::Value)
                    .child(c.path.clone()),
            )
            .child(small(size_label(c.size), tk::ColorRole::Muted).flex_none())
            .child(
                text_button((id, ix), "Choose", false, true)
                    .aria_label(SharedString::from(format!("Choose {}", c.path)))
                    .on_click(move |_, _, cx| choose(input.clone(), cx)),
            )
    });
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(small(
            format!("{repo} has several weight files; choose one:"),
            tk::ColorRole::Muted,
        ))
        .children(rows)
}

/// What a looked-up model is: size, source, licence with its page, what a gated one asks for.
pub(super) fn about(m: &ResolvedModel) -> Div {
    let size = match m.total_bytes() {
        0 => "Size unknown".into(),
        bytes => size_label(bytes),
    };
    let licence = match &m.license {
        Some(l) => format!("Licence: {}. {}", l.name, l.sentence()),
        None => "The source names no licence".to_owned(),
    };
    let hashed = m.files.iter().all(|f| f.sha256.is_some());
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(small(
            format!("{size} from {}", m.source),
            tk::ColorRole::Muted,
        ))
        .child(small(licence, tk::ColorRole::Muted))
        .when(m.gated && m.host == Host::HuggingFace, |d| {
            d.child(token_note(&m.title))
        })
        .when(!hashed, |d| {
            d.child(small(
                "The source publishes no checksum, so Graft can only see that the file is whole.",
                tk::ColorRole::Muted,
            ))
        })
}

/// Download with its size, or how far it is.
pub(super) fn download_link(id: (&'static str, usize), m: &ResolvedModel, cx: &App) -> AnyElement {
    let label = match m.total_bytes() {
        0 => "Download".to_owned(),
        bytes => format!("Download ({})", size_label(bytes)),
    };
    let live = super::live(m.host.label(), &m.key, cx);
    let m = m.clone();
    controls::download_button(
        id,
        label,
        ButtonKind::Primary,
        live.as_ref(),
        move |window, cx| {
            let what = DownloadWhat::Link(m.clone());
            super::download(DownloadRequest::new(m.title.clone(), what), window, cx)
        },
    )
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

/// A sentence for whoever shows notices: why something did not go on.
pub(crate) struct Said(pub String);

impl EventEmitter<Said> for GetModels {}

impl GetModels {
    /// For a place that has a field already.
    pub(crate) fn for_link() -> Self {
        Self {
            bare: true,
            ..Self::default()
        }
    }

    /// Asks the source of a link what is there.
    pub(crate) fn look_up(&mut self, text: &str, cx: &mut Context<Self>) {
        match sources::parse(text) {
            Ok(parsed) => self.lookup(parsed, cx),
            Err(e) => {
                self.lookup = Lookup::Failed(e);
                cx.notify();
            }
        }
    }

    /// Change…: the chosen folder is the download folder from now on.
    pub(crate) fn change_target(&mut self, cx: &mut Context<Self>) {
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
                        cx.notify();
                    },
                );
            })
            .ok();
        })
        .detach();
    }

    pub(in crate::models) fn set_query(&mut self, query: &str, cx: &mut Context<Self>) {
        if self.query != query {
            self.query = query.to_owned();
            cx.notify();
        }
    }

    fn lookup_text(&mut self, cx: &mut Context<Self>) {
        let Some(input) = &self.input else { return };
        let text = input.read(cx).value().to_string();
        if text.trim().is_empty() {
            self.lookup = Lookup::Idle;
            return cx.notify();
        }
        self.look_up(&text, cx);
    }

    fn lookup(&mut self, input: SourceInput, cx: &mut Context<Self>) {
        let Some(engine) = engine(cx) else {
            self.lookup = Lookup::Failed(NO_ENGINE.into());
            cx.notify();
            return;
        };
        self.lookup = Lookup::Busy;
        cx.notify();
        crate::rt::call(cx, resolve(engine, input), |this, answer, cx| {
            this.lookup = match answer {
                Ok(r) => Lookup::Found(r),
                Err(e) => Lookup::Failed(e),
            };
            cx.notify();
        });
    }

    fn ensure_input(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(i) = &self.input {
            return i.clone();
        }
        let state = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Hugging Face, Civitai or https link")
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

    fn render_found(&self, cx: &mut Context<Self>) -> Option<Div> {
        match &self.lookup {
            Lookup::Idle => None,
            Lookup::Busy => Some(small("Looking it up…", tk::ColorRole::Muted)),
            Lookup::Failed(e) => Some(small(e.clone(), tk::ColorRole::Error)),
            Lookup::Found(Resolution::Choose { repo, choices }) => {
                let me = cx.entity();
                let choose = move |input, cx: &mut App| me.update(cx, |v, cx| v.lookup(input, cx));
                Some(self::choices(
                    "source-choose",
                    repo,
                    choices,
                    Rc::new(choose),
                ))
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
                let target: Vec<String> = (m.files.iter())
                    .map(|f| dir.join(f.relative()).display().to_string())
                    .collect();
                let page = m.page.clone();
                Some(
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme::px_space(tk::Space::Xs))
                        .p(theme::px_space(tk::Space::S))
                        .rounded(theme::px_radius(tk::Radius::Small))
                        .bg(theme::color(tk::ColorRole::Field))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmallStrong)
                                .child(m.title.clone()),
                        )
                        .child(about(&m))
                        .child(small(
                            format!("Downloads to {}", target.join(", ")),
                            tk::ColorRole::Muted,
                        ))
                        .children(page.map(|url| {
                            div().flex().child(controls::link(
                                "source-page",
                                "Open the page",
                                move |_, cx| cx.open_url(&url),
                            ))
                        }))
                        .child(div().flex().justify_end().child(download_link(
                            ("source-download", 0),
                            &m,
                            cx,
                        ))),
                )
            }
        }
    }
}

impl Render for GetModels {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let listed = super::needs::offers(cx);
        let target = (!listed)
            .then(|| target_row(cx.entity(), self.target_said.clone(), cx))
            .flatten();
        let body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .px(crate::rows::inset())
            .pb(theme::px_space(tk::Space::M))
            .children(target);
        // A search looks for names; the link field is not one of them.
        if !self.query.trim().is_empty() {
            return body;
        }
        // Where a looked-up file goes is asked once there is one.
        let kinds = matches!(self.lookup, Lookup::Found(Resolution::Ready { .. })).then(|| {
            let kinds = FOLDERS.iter().enumerate().map(|(ix, (_, label))| {
                text_button(("source-folder", ix), *label, ix == self.folder, true).on_click(
                    cx.listener(move |this, _, _, cx| {
                        this.folder = ix;
                        cx.notify();
                    }),
                )
            });
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::Xxs))
                .child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("Install as"),
                )
                .children(kinds)
        });
        let found = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .children(kinds)
            .children(self.render_found(cx));
        if self.bare {
            return found;
        }
        let input = self.ensure_input(window, cx);
        let look = !matches!(self.lookup, Lookup::Busy);
        body.child(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .child(crate::widgets::section_title("Install by link"))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(div().flex_1().min_w_0().child(Input::new(&input).small()))
                        .child(
                            text_button("source-lookup", "Look up", false, look)
                                .on_click(cx.listener(|this, _, _, cx| this.lookup_text(cx))),
                        ),
                )
                .child(found),
        )
    }
}
