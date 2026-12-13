//! Preferences > Models: the Hugging Face token for gated models (OS keychain only; set, clear, status)
//! and where declared models are downloaded.

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_core::HF_TOKEN_ACCOUNT;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button};
use super::{store, Field, PrefsWindow};
use crate::theme;

/// What the page says when the OS keychain does not answer; the error itself goes to the Log.
const KEYCHAIN_DOWN: &str = "The OS keychain is not available, so Graft cannot store or read the token (the Log has the details).";

impl PrefsWindow {
    /// Puts a keychain error in the Log (the page shows one plain sentence).
    fn log_keychain(&self, what: &str, error: &str, cx: &mut Context<Self>) {
        let line = format!("Hugging Face token: {what}: {error}");
        self.bridge.update(cx, |b, cx| b.note(crate::bridge::Severity::Error, "models", line, cx));
    }

    pub(super) fn models_page(&mut self, cx: &mut Context<Self>) -> Div {
        let (status, ink) = match &self.token_state {
            None => ("Checking the keychain…".to_owned(), tk::ColorRole::Muted),
            Some(Ok(true)) => ("Stored in the OS keychain.".to_owned(), tk::ColorRole::Ok),
            Some(Ok(false)) => ("No token. Gated models need one.".to_owned(), tk::ColorRole::Muted),
            Some(Err(_)) => (KEYCHAIN_DOWN.to_owned(), tk::ColorRole::Error),
        };
        let have = matches!(self.token_state, Some(Ok(true)));
        let token = group("Hugging Face token")
            .child(note(status, ink))
            .child(row(
                "Token",
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.token)))
                    .child(text_button("prefs-token-set", "Save Token", true, !self.busy).on_click(cx.listener(|this, _, _, cx| this.set_token(cx))))
                    .child(text_button("prefs-token-clear", "Clear Token", false, have && !self.busy).on_click(cx.listener(|this, _, _, cx| this.clear_token(cx)))),
            ));
        let location = group("Download location")
            .child(row(
                "Folder",
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.download_dir)))
                    .child(text_button("prefs-download-choose", "Choose…", false, true).on_click(cx.listener(|this, _, _, cx| {
                        this.pick_folder(cx, |this, path, cx| {
                            this.refill.push((Field::DownloadDir, path.display().to_string()));
                            this.save_download_dir(Some(path), cx);
                        })
                    })))
                    .child(text_button("prefs-download-save", "Save", true, true).on_click(cx.listener(|this, _, _, cx| {
                        let text = this.download_dir.read(cx).value().trim().to_owned();
                        this.save_download_dir((!text.is_empty()).then(|| PathBuf::from(text)), cx);
                    }))),
            ))
            .child(note(
                self.overrides.download_dir.clone().unwrap_or_else(|| "Empty: Graft's own folder. Used from the next start.".into()),
                tk::ColorRole::Faint,
            ));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Models", "Model folders are under General."))
            .child(token)
            .child(location)
    }

    pub(super) fn refresh_token(&mut self, cx: &mut Context<Self>) {
        let Some(store) = self.engine(cx).map(|e| e.credentials().clone()) else { return };
        crate::rt::call(cx, async move { store.get(HF_TOKEN_ACCOUNT) }, |this, got, cx| {
            let state = got.map(|t| t.is_some_and(|t| !t.trim().is_empty())).map_err(|e| e.to_string());
            // Logged once per new error, not on every refresh.
            if let Err(e) = &state
                && this.token_state.as_ref().and_then(|s| s.as_ref().err()) != Some(e)
            {
                this.log_keychain("cannot read the keychain", e, cx);
            }
            this.token_state = Some(state);
            cx.notify();
        });
    }

    fn set_token(&mut self, cx: &mut Context<Self>) {
        let token = self.token.read(cx).value().trim().to_owned();
        if token.is_empty() {
            return self.say("Paste the token first.", tk::ColorRole::Warn, cx);
        }
        let Some(store) = self.engine(cx).map(|e| e.credentials().clone()) else { return };
        self.busy = true;
        crate::rt::call(cx, async move { store.set(HF_TOKEN_ACCOUNT, &token) }, |this, done, cx| {
            this.busy = false;
            match done {
                Ok(()) => {
                    this.refill.push((Field::Token, String::new()));
                    this.say("Stored the Hugging Face token in the OS keychain.", tk::ColorRole::Ok, cx);
                }
                Err(e) => {
                    this.log_keychain("cannot store the token", &e.to_string(), cx);
                    this.say(KEYCHAIN_DOWN, tk::ColorRole::Error, cx);
                }
            }
            this.refresh_token(cx);
        });
    }

    fn clear_token(&mut self, cx: &mut Context<Self>) {
        let Some(store) = self.engine(cx).map(|e| e.credentials().clone()) else { return };
        self.busy = true;
        crate::rt::call(cx, async move { store.delete(HF_TOKEN_ACCOUNT) }, |this, done, cx| {
            this.busy = false;
            match done {
                Ok(removed) => this.say(if removed { "Removed the Hugging Face token." } else { "No Hugging Face token was stored." }, tk::ColorRole::Ok, cx),
                Err(e) => {
                    this.log_keychain("cannot remove the token", &e.to_string(), cx);
                    this.say(KEYCHAIN_DOWN, tk::ColorRole::Error, cx);
                }
            }
            this.refresh_token(cx);
        });
    }

    fn save_download_dir(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        if let Some(p) = path.as_ref().filter(|p| !p.is_absolute()) {
            return self.say(format!("{} is not an absolute path", p.display()), tk::ColorRole::Error, cx);
        }
        self.save_config(cx, "download location (used from the next start)", |doc| store::set_path(doc, "models", "download_dir", path.as_deref()));
    }
}
