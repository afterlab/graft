//! Preferences > Network and privacy: what leaves this machine (no telemetry; every host Graft connects
//! to and when), work offline, background update checks, a Hugging Face mirror and a Python package
//! index mirror (`graft_core::sources::network`), and the optional Civitai API key (OS keychain).
//!
//! Mounts: `install` runs once at start-up and puts the saved mirror and offline settings into the
//! environment uv and the workers inherit.

use gpui_kit::component::input::{Input, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::CredentialStore;
use graft_core::sources::{CIVITAI_KEY_ACCOUNT, NetworkSettings, network};
use graft_tokens as tk;
use std::cell::RefCell;

use crate::mounts::Section;
use crate::prefs::{ExtraPage, PrefsWindow};
use crate::theme::{self, StyledExt};
use crate::widgets::{section_title, text_button};

pub(crate) fn install(_cx: &mut App) {
    NetworkSettings::load().apply_to_process();
}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// The Preferences page (`crate::prefs` page registry).
pub static PREFS_PAGE: ExtraPage = ExtraPage {
    title: "Network and privacy",
    enabled: true,
    render,
};

/// Every host Graft itself connects to, and when.
const HOSTS: [(&str, &str); 6] = [
    (
        "huggingface.co (or your mirror)",
        "Model downloads you start: starter models, links you paste, models a plugin declares. Your Hugging Face token goes only to huggingface.co, only for gated or private models.",
    ),
    (
        "civitai.com",
        "Installs you start from a Civitai link or version, model information you look up, and Find on Civitai for a workflow's missing model (only its sha256 is sent). The Civitai key, if you set one, goes only there.",
    ),
    (
        "github.com",
        "The background update check and updates you install, plugins you install from git, and the uv tool on the first Python setup.",
    ),
    (
        "pypi.org, download.pytorch.org (or your mirror)",
        "Python packages when an environment is set up or updated, after you agree to the download.",
    ),
    (
        "The link you paste",
        "Only that file, only when you click Download.",
    ),
    (
        "Nothing else",
        "No telemetry, no analytics, no crash reports, no usage statistics. Workers run with Hugging Face offline: nodes never download on their own.",
    ),
];

struct PageState {
    settings: NetworkSettings,
    hf: Entity<InputState>,
    pypi: Entity<InputState>,
    key: Entity<InputState>,
    /// Whether a Civitai key is stored; `None` while the keychain is read.
    key_state: Option<Result<bool, String>>,
    message: Option<(String, bool)>,
    busy: bool,
}

thread_local! {
    static STATE: RefCell<Option<PageState>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut PageState) -> R) -> Option<R> {
    STATE.with(|s| s.borrow_mut().as_mut().map(f))
}

fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

fn row(label: &'static str, rest: impl IntoElement) -> Div {
    div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(
            div()
                .w(theme::px_size(tk::Size::SettingsLabelWidth))
                .flex_none()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(rest),
        )
}

fn switch(id: &'static str, on: bool, label: &'static str) -> Stateful<Div> {
    let knob = div()
        .size(theme::px_size(tk::Size::ToggleKnob))
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(theme::color(tk::ColorRole::Foreground));
    let inset =
        (theme::px_size(tk::Size::ToggleTrackHeight) - theme::px_size(tk::Size::ToggleKnob)) / 2.0;
    div()
        .id(id)
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .cursor_pointer()
        .child(
            div()
                .w(theme::px_size(tk::Size::ToggleTrackWidth))
                .h(theme::px_size(tk::Size::ToggleTrackHeight))
                .flex_none()
                .px(inset)
                .rounded(theme::px_radius(tk::Radius::Full))
                .bg(theme::color(if on {
                    tk::ColorRole::Accent
                } else {
                    tk::ColorRole::Field
                }))
                .flex()
                .items_center()
                .when(on, |d| d.justify_end())
                .child(knob),
        )
        .child(div().type_role(tk::TypeRole::Ui).child(label))
}

fn save(
    change: impl FnOnce(&mut NetworkSettings) -> Result<(), String>,
    cx: &mut Context<PrefsWindow>,
) {
    with(|s| {
        let mut next = s.settings.clone();
        s.message = Some(match change(&mut next) {
            Err(e) => (e, true),
            Ok(()) => match next.save() {
                Ok(()) => {
                    s.settings = next;
                    ("Saved. Model installs and update checks use it at once; Python setup from the next start.".into(), false)
                }
                Err(e) => (
                    format!("cannot save {}: {e}", network::settings_path().display()),
                    true,
                ),
            },
        });
    });
    cx.notify();
}

fn refresh_key(cx: &mut Context<PrefsWindow>) {
    let store = CredentialStore::default();
    crate::rt::call(
        cx,
        async move { store.get(CIVITAI_KEY_ACCOUNT) },
        |_, got, cx| {
            with(|s| {
                s.key_state = Some(
                    got.map(|k| k.is_some_and(|k| !k.trim().is_empty()))
                        .map_err(|e| e.to_string()),
                );
                s.busy = false;
            });
            cx.notify();
        },
    );
}

fn set_key(secret: Option<String>, cx: &mut Context<PrefsWindow>) {
    with(|s| s.busy = true);
    let store = CredentialStore::default();
    crate::rt::call(
        cx,
        async move {
            match secret {
                Some(k) => store
                    .set(CIVITAI_KEY_ACCOUNT, &k)
                    .map(|_| "Civitai key saved in the OS keychain."),
                None => store
                    .delete(CIVITAI_KEY_ACCOUNT)
                    .map(|_| "Civitai key removed."),
            }
        },
        |_, done, cx| {
            with(|s| {
                s.message = Some(match done {
                    Ok(m) => (m.to_owned(), false),
                    Err(e) => (format!("The OS keychain did not answer: {e}"), true),
                });
            });
            refresh_key(cx);
        },
    );
}

fn render(_: &mut PrefsWindow, window: &mut Window, cx: &mut Context<PrefsWindow>) -> AnyElement {
    let fresh = STATE.with(|s| s.borrow().is_none());
    if fresh {
        let settings = NetworkSettings::load();
        let input = |window: &mut Window,
                     cx: &mut Context<PrefsWindow>,
                     value: String,
                     hint: &'static str| {
            cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(hint)
                    .default_value(value)
            })
        };
        let hf = input(
            window,
            cx,
            settings.hf_endpoint.clone().unwrap_or_default(),
            network::DEFAULT_HF_ENDPOINT,
        );
        let pypi = input(
            window,
            cx,
            settings.pypi_index.clone().unwrap_or_default(),
            "https://pypi.org/simple",
        );
        let key = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Civitai API key (optional)")
                .masked(true)
        });
        STATE.with(|s| {
            *s.borrow_mut() = Some(PageState {
                settings,
                hf,
                pypi,
                key,
                key_state: None,
                message: None,
                busy: true,
            })
        });
        refresh_key(cx);
    }
    let (settings, hf, pypi, key, key_state, message, busy) = STATE.with(|s| {
        let s = s.borrow();
        let s = s.as_ref().expect("made above");
        (
            s.settings.clone(),
            s.hf.clone(),
            s.pypi.clone(),
            s.key.clone(),
            s.key_state.clone(),
            s.message.clone(),
            s.busy,
        )
    });
    let have_key = matches!(key_state, Some(Ok(true)));
    let (key_note, key_ink) = match &key_state {
        None => ("Checking the keychain…".to_owned(), tk::ColorRole::Muted),
        Some(Ok(true)) => ("Stored in the OS keychain.".to_owned(), tk::ColorRole::Ok),
        Some(Ok(false)) => (
            "No key. Most Civitai downloads work without one.".to_owned(),
            tk::ColorRole::Muted,
        ),
        Some(Err(e)) => (
            format!("The OS keychain is not available: {e}"),
            tk::ColorRole::Error,
        ),
    };
    let connection = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(section_title("Connection"))
        .child(switch("net-offline", settings.offline, "Work offline").on_click(cx.listener(|_, _, _, cx| {
            save(|n| {
                n.offline = !n.offline;
                Ok(())
            }, cx)
        })))
        .child(small(
            "Graft then downloads nothing it starts itself: model installs and lookups stop, no update checks, and Python environment setup runs uv offline (from the next start).",
            tk::ColorRole::Faint,
        ))
        .child(switch("net-updates", settings.check_updates, "Check for Graft updates in the background").on_click(cx.listener(|_, _, _, cx| {
            save(|n| {
                n.check_updates = !n.check_updates;
                Ok(())
            }, cx)
        })))
        .child(small("From github.com, about every 12 hours. Help > Check for Updates still asks when you click it.", tk::ColorRole::Faint));
    let mirror = |label: &'static str,
                  id: &'static str,
                  state: &Entity<InputState>,
                  apply: fn(&mut NetworkSettings, Option<String>)| {
        let st = state.clone();
        row(
            label,
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_1().min_w_0().child(Input::new(state)))
                .child(text_button(id, "Save", true, true).on_click(cx.listener(
                    move |_, _, _, cx| {
                        let text = st.read(cx).value().to_string();
                        save(
                            |n| {
                                apply(n, network::check_url(&text)?);
                                Ok(())
                            },
                            cx,
                        )
                    },
                ))),
        )
    };
    let mirrors = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(section_title("Mirrors"))
        .child(mirror("Hugging Face", "net-hf-save", &hf, |n, v| n.hf_endpoint = v))
        .child(mirror("Python packages", "net-pypi-save", &pypi, |n, v| n.pypi_index = v))
        .child(small(
            "Empty: the official servers. The Hugging Face mirror serves model installs (it is also HF_ENDPOINT for Python); the package index is uv's default index. A variable you set yourself (HF_ENDPOINT, UV_DEFAULT_INDEX) wins.",
            tk::ColorRole::Faint,
        ));
    let key_box = key.clone();
    let civitai = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(section_title("Civitai API key"))
        .child(small(key_note, key_ink))
        .child(row(
            "Key",
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_1().min_w_0().child(Input::new(&key)))
                .child(text_button("net-key-set", "Save Key", true, !busy).on_click(cx.listener(move |_, _, window, cx| {
                    let k = key_box.read(cx).value().trim().to_owned();
                    if k.is_empty() {
                        with(|s| s.message = Some(("Paste a key first (civitai.com > Account settings > API keys).".into(), true)));
                        cx.notify();
                        return;
                    }
                    key_box.update(cx, |s, cx| s.set_value("", window, cx));
                    set_key(Some(k), cx);
                })))
                .child(text_button("net-key-clear", "Clear Key", false, have_key && !busy).on_click(cx.listener(|_, _, _, cx| set_key(None, cx)))),
        ))
        .child(small(
            "Optional: some creators allow downloads only to signed-in accounts. Stored in the OS keychain, sent to civitai.com only, never written to a workflow, a file or the Log.",
            tk::ColorRole::Faint,
        ));
    let mut hosts = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(section_title("Where Graft connects"));
    for (host, when) in HOSTS {
        hosts = hosts.child(
            div()
                .flex()
                .flex_col()
                .child(div().type_role(tk::TypeRole::UiSmallStrong).child(host))
                .child(small(when, tk::ColorRole::Muted)),
        );
    }
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::L))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .child(div().type_role(tk::TypeRole::Title).child("Network and privacy"))
                .child(small(
                    "Graft sends no telemetry. It goes online only for the things listed below, and only Graft's own downloads follow these settings.",
                    tk::ColorRole::Muted,
                )),
        )
        .children(message.map(|(m, error)| small(m, if error { tk::ColorRole::Error } else { tk::ColorRole::Ok })))
        .child(connection)
        .child(mirrors)
        .child(civitai)
        .child(hosts)
        .into_any_element()
}
