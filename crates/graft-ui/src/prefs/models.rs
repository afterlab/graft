//! Preferences > Models: the model folders (add, remove, reorder; the registry rescans at once), where
//! declared models are downloaded, and the Hugging Face token for gated models (OS keychain only; set,
//! clear, status).

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_core::HF_TOKEN_ACCOUNT;
use graft_registry::ModelRoot;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button, value};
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
        let engine = self.engine(cx);
        let folders = engine.as_ref().map(|e| e.model_folders()).unwrap_or_default();
        let count = folders.len();
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs));
        if folders.is_empty() {
            list = list.child(note("No model folders yet. A ComfyUI models folder works as it is.", tk::ColorRole::Muted));
        }
        for (i, root) in folders.iter().enumerate() {
            let missing = !root.path.is_dir();
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(value(root.path.display().to_string()))
                    .children(missing.then(|| note("not found", tk::ColorRole::Warn)))
                    .child(text_button(("prefs-folder-up", i), "Up", false, i > 0).on_click(cx.listener(move |this, _, _, cx| this.move_folder(i, -1, cx))))
                    .child(text_button(("prefs-folder-down", i), "Down", false, i + 1 < count).on_click(cx.listener(move |this, _, _, cx| this.move_folder(i, 1, cx))))
                    .child(text_button(("prefs-folder-remove", i), "Remove", false, true).on_click(cx.listener(move |this, _, _, cx| this.remove_folder(i, cx)))),
            );
        }
        let own = engine.as_ref().map(|e| e.config.models_folder().display().to_string()).unwrap_or_default();
        let files = engine.as_ref().map(|e| e.models().list(&Default::default()).len()).unwrap_or(0);
        let add = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(div().flex_1().min_w_0().child(Input::new(&self.new_folder)))
            .child(text_button("prefs-folder-browse", "Browse…", false, true).on_click(cx.listener(|this, _, _, cx| this.browse_folder(cx))))
            .child(text_button("prefs-folder-add", "Add Folder", true, true).on_click(cx.listener(|this, _, _, cx| this.add_typed_folder(cx))));
        let models_note = self.overrides.model_dirs.clone();
        let folders_group = group("Model folders")
            .child(note(format!("Searched in order, then {own}. {files} files found."), tk::ColorRole::Faint))
            .child(list)
            .child(add)
            .children(models_note.map(|n| note(n, tk::ColorRole::Warn)));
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
            .child(heading("Models", ""))
            .child(folders_group)
            .child(location)
            .child(token)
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

    fn browse_folder(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, path, cx| this.add_folder(path, cx));
    }

    fn add_typed_folder(&mut self, cx: &mut Context<Self>) {
        let text = self.new_folder.read(cx).value().trim().to_owned();
        if text.is_empty() {
            return self.say("Type or browse to a folder first.", tk::ColorRole::Warn, cx);
        }
        self.add_folder(PathBuf::from(text), cx);
    }

    fn add_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !path.is_dir() {
            return self.say(format!("{} is not a folder", path.display()), tk::ColorRole::Error, cx);
        }
        let mut folders = self.engine(cx).map(|e| e.model_folders()).unwrap_or_default();
        if folders.iter().any(|r| r.path == path) {
            return self.say(format!("{} is already in the list", path.display()), tk::ColorRole::Warn, cx);
        }
        folders.push(ModelRoot { path, layout: Default::default(), read_only: true });
        self.refill.push((super::Field::NewFolder, String::new()));
        self.apply_folders(folders, cx);
    }

    fn remove_folder(&mut self, i: usize, cx: &mut Context<Self>) {
        let mut folders = self.engine(cx).map(|e| e.model_folders()).unwrap_or_default();
        if i < folders.len() {
            folders.remove(i);
            self.apply_folders(folders, cx);
        }
    }

    fn move_folder(&mut self, i: usize, by: isize, cx: &mut Context<Self>) {
        let mut folders = self.engine(cx).map(|e| e.model_folders()).unwrap_or_default();
        let j = i as isize + by;
        if i < folders.len() && j >= 0 && (j as usize) < folders.len() {
            folders.swap(i, j as usize);
            self.apply_folders(folders, cx);
        }
    }

    /// The engine rescans the new list now; the config keeps it for the next start.
    fn apply_folders(&mut self, folders: Vec<ModelRoot>, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return self.say("No engine: nothing to rescan.", tk::ColorRole::Warn, cx) };
        engine.set_model_folders(folders.clone());
        let roots = toml::Value::Array(folders.iter().filter_map(|r| toml::Value::try_from(r).ok()).collect());
        let Some(roots) = store::item(&roots) else { return self.say("Could not write the model folder list.", tk::ColorRole::Error, cx) };
        self.save_config(cx, "model folders (rescanning)", |doc| store::set(doc, "models", "roots", roots));
    }
}
