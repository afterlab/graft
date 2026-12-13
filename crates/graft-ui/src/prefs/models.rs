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

impl PrefsWindow {
    pub(super) fn models_page(&mut self, cx: &mut Context<Self>) -> Div {
        let (status, ink) = match &self.token_state {
            None => ("Checking the OS keychain…".to_owned(), tk::ColorRole::Muted),
            Some(Ok(true)) => ("A Hugging Face token is stored in the OS keychain.".to_owned(), tk::ColorRole::Ok),
            Some(Ok(false)) => ("No Hugging Face token is stored. Gated models (accept their terms on Hugging Face first) need one.".to_owned(), tk::ColorRole::Muted),
            Some(Err(e)) => (e.clone(), tk::ColorRole::Error),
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
            ))
            .child(note("The token lives only in the OS keychain: never in workflows, config files or logs. It is used for gated downloads only.", tk::ColorRole::Faint));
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
                store::overridden(None, &["models", "download_dir"]).unwrap_or_else(|| "Models that plugins declare are downloaded here (Window > Models lists them with Download). Empty: Graft's own folder in the data folder. A new folder is used from the next start.".into()),
                tk::ColorRole::Faint,
            ));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Models", "Gated downloads and where downloaded models go. The folders Graft searches are under General."))
            .child(token)
            .child(location)
    }

    pub(super) fn refresh_token(&mut self, cx: &mut Context<Self>) {
        let Some(store) = self.engine(cx).map(|e| e.credentials().clone()) else { return };
        crate::rt::call(cx, async move { store.get(HF_TOKEN_ACCOUNT) }, |this, got, cx| {
            this.token_state = Some(got.map(|t| t.is_some_and(|t| !t.trim().is_empty())).map_err(|e| e.to_string()));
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
                Err(e) => this.say(e.to_string(), tk::ColorRole::Error, cx),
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
                Err(e) => this.say(e.to_string(), tk::ColorRole::Error, cx),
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
