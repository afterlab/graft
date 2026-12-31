//! Preferences > Models: the model folders (add, remove, reorder; the registry rescans at once), where models are
//! downloaded, and the keys for gated downloads (OS keychain only).

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::component::{Sizable as _, input::Input};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::sources::CIVITAI_KEY_ACCOUNT;
use graft_core::{CredentialStore, HF_TOKEN_ACCOUNT};
use graft_registry::ModelRoot;
use graft_tokens as tk;
use graft_types::folder;
use std::path::PathBuf;
use std::rc::Rc;

use super::rows::{Row, button, section, small, value};
use super::{Field, PrefsWindow, store};
use crate::theme;

/// A secret kept in the OS keychain.
#[derive(Clone, Copy)]
pub(super) struct Secret {
    row: &'static str,
    field: Field,
    account: &'static str,
    name: &'static str,
}

const HF_TOKEN: Secret = Secret { row: "hf-token", field: Field::HfToken, account: HF_TOKEN_ACCOUNT, name: "Hugging Face token" };
const CIVITAI_KEY: Secret = Secret { row: "civitai-key", field: Field::CivitaiKey, account: CIVITAI_KEY_ACCOUNT, name: "Civitai API key" };
pub(super) const SECRETS: [Secret; 2] = [HF_TOKEN, CIVITAI_KEY];

/// What a row says when the OS keychain does not answer; the error itself goes to the Log.
const KEYCHAIN_DOWN: &str = "The OS keychain is not available, so Graft cannot store or read it (the Log has the details).";

impl PrefsWindow {
    pub(super) fn models_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let folders = [
            self.model_folders_row(cx),
            self.folder_row(Field::Downloads, "Download folder", "Where models are downloaded; it is searched for models too. Empty: Graft's own folder.", cx).words("location save path directory models target"),
        ];
        let keys = [
            self.secret_row(HF_TOKEN, "For gated and private models. Kept in the OS keychain and sent to huggingface.co only.", cx).words("login account password access gated hf"),
            self.secret_row(CIVITAI_KEY, "Some creators allow downloads only to signed-in accounts. Kept in the OS keychain and sent to civitai.com only.", cx).words("login account password token"),
        ];
        vec![section("Folders", folders), section("Accounts", keys)]
    }

    fn model_folders_row(&self, cx: &Context<Self>) -> Row {
        let engine = self.engine(cx);
        let folders = engine.as_ref().map(|e| e.model_folders()).unwrap_or_default();
        let (view, count) = (cx.entity(), folders.len());
        let typed = self.fields[&Field::NewFolder].clone();
        self.row("model-folders", "Model folders", "Searched in this order, then the download folder. A ComfyUI models folder works as it is.", cx)
            .words("checkpoints loras directory path comfyui a1111 location add")
            .button("Add Folder…", engine.is_some(), |this, _, cx| this.browse_folder(cx))
            .below(move |_, _| {
                // Counted here: only while the row is on screen.
                let files = engine.as_ref().map_or(0, |e| e.models().list(&Default::default()).len());
                let lines = folders.iter().enumerate().map(|(i, root)| {
                    let act = |id: &'static str, label, on, f: fn(&mut Self, usize, &mut Context<Self>)| button(&view, (id, i), label, on, Rc::new(move |this: &mut Self, _: &mut Window, cx: &mut Context<Self>| f(this, i, cx)));
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(value(root.path.display().to_string()))
                        .when(!root.path.is_dir(), |d| d.child(small("not found", tk::ColorRole::Warn).flex_none()))
                        .child(act("up", "Up", i > 0, |this, i, cx| this.move_folder(i, i.wrapping_sub(1), cx)))
                        .child(act("down", "Down", i + 1 < count, |this, i, cx| this.move_folder(i, i + 1, cx)))
                        .child(act("remove", "Remove", true, |this, i, cx| this.remove_folder(i, cx)))
                });
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .children(lines)
                    .child(Input::new(&typed).small().aria_label("A model folder to add"))
                    .child(small(format!("{files} model files found."), tk::ColorRole::Muted))
                    .into_any_element()
            })
    }

    fn browse_folder(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, picked, cx| match picked {
            Ok(path) => this.add_folder(path, cx),
            Err(e) => this.say("model-folders", e, tk::ColorRole::Error, cx),
        });
    }

    pub(super) fn add_typed_folder(&mut self, text: String, cx: &mut Context<Self>) {
        if let Some(path) = folder::typed(&text) {
            self.add_folder(path, cx);
        }
    }

    fn add_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !path.is_dir() {
            return self.say("model-folders", format!("{} is not a folder", path.display()), tk::ColorRole::Error, cx);
        }
        let mut folders = self.model_folders(cx);
        if folders.iter().any(|r| folder::same(&r.path, &path)) {
            return self.say("model-folders", format!("{} is already in the list", path.display()), tk::ColorRole::Warn, cx);
        }
        folders.push(ModelRoot { path, layout: Default::default(), read_only: true });
        self.fill(Field::NewFolder, String::new());
        self.apply_folders(folders, cx);
    }

    fn model_folders(&self, cx: &App) -> Vec<ModelRoot> {
        self.engine(cx).map(|e| e.model_folders()).unwrap_or_default()
    }

    fn remove_folder(&mut self, i: usize, cx: &mut Context<Self>) {
        let mut folders = self.model_folders(cx);
        if i < folders.len() {
            folders.remove(i);
            self.apply_folders(folders, cx);
        }
    }

    fn move_folder(&mut self, i: usize, to: usize, cx: &mut Context<Self>) {
        let mut folders = self.model_folders(cx);
        if i < folders.len() && to < folders.len() {
            folders.swap(i, to);
            self.apply_folders(folders, cx);
        }
    }

    /// The engine rescans the new list now; the config keeps it for the next start.
    fn apply_folders(&mut self, folders: Vec<ModelRoot>, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        engine.set_model_folders(folders.clone());
        let roots = toml::Value::Array(folders.iter().filter_map(|r| toml::Value::try_from(r).ok()).collect());
        let Some(roots) = store::item(&roots) else { return self.say("model-folders", "Could not write the model folder list.", tk::ColorRole::Error, cx) };
        self.save_config("model-folders", cx, |doc| store::set(doc, "models", "roots", roots));
    }

    fn secret_row(&self, secret: Secret, about: &'static str, cx: &Context<Self>) -> Row {
        let state = self.secrets.get(secret.row);
        let (text, ink) = match state {
            None => ("Checking the keychain…", tk::ColorRole::Muted),
            Some(Ok(true)) => ("Stored.", tk::ColorRole::Ok),
            Some(Ok(false)) => ("None stored.", tk::ColorRole::Muted),
            Some(Err(_)) => (KEYCHAIN_DOWN, tk::ColorRole::Error),
        };
        self.row(secret.row, secret.name, about, cx)
            .note(text, ink)
            .button("Save", !self.busy, move |this, _, cx| this.save_secret(secret.field, cx))
            .button("Remove", matches!(state, Some(Ok(true))) && !self.busy, move |this, _, cx| this.store_secret(secret, None, cx))
            .field(&self.fields[&secret.field])
    }

    fn keychain(&self, cx: &App) -> CredentialStore {
        self.engine(cx).map(|e| e.credentials().clone()).unwrap_or_default()
    }

    pub(super) fn read_secret(&mut self, secret: Secret, cx: &mut Context<Self>) {
        let store = self.keychain(cx);
        crate::rt::call(cx, async move { store.get(secret.account) }, move |this, got, cx| {
            let state = got.map(|t| t.is_some_and(|t| !t.trim().is_empty())).map_err(|e| e.to_string());
            // Logged once per new error, not on every read.
            if let Err(e) = &state
                && this.secrets.get(secret.row) != Some(&state)
            {
                this.log_keychain(secret, "cannot read the keychain", e, cx);
            }
            this.secrets.insert(secret.row, state);
            cx.notify();
        });
    }

    pub(super) fn save_secret(&mut self, field: Field, cx: &mut Context<Self>) {
        let Some(secret) = SECRETS.into_iter().find(|s| s.field == field) else { return };
        let text = self.text(field, cx);
        match text.is_empty() {
            true => self.say(secret.row, "Paste it into the field first.", tk::ColorRole::Warn, cx),
            false => self.store_secret(secret, Some(text), cx),
        }
    }

    /// Stores a secret in the keychain, or removes it.
    fn store_secret(&mut self, secret: Secret, text: Option<String>, cx: &mut Context<Self>) {
        let store = self.keychain(cx);
        self.busy = true;
        cx.notify();
        let stored = text.is_some();
        let change = async move {
            match text {
                Some(text) => store.set(secret.account, &text),
                None => store.delete(secret.account).map(|_| ()),
            }
        };
        crate::rt::call(cx, change, move |this, done, cx| {
            this.busy = false;
            this.said.remove(secret.row);
            match done {
                Ok(()) => {
                    this.fill(secret.field, String::new());
                    if stored && secret.account == HF_TOKEN_ACCOUNT {
                        crate::models::downloads::token_stored(cx);
                    }
                }
                Err(e) => {
                    this.log_keychain(secret, "cannot change the keychain", &e.to_string(), cx);
                    this.say(secret.row, "It could not be changed in the keychain.", tk::ColorRole::Error, cx);
                }
            }
            this.read_secret(secret, cx);
        });
    }

    fn log_keychain(&self, secret: Secret, what: &str, error: &str, cx: &mut Context<Self>) {
        let line = format!("{}: {what}: {error}", secret.name);
        self.bridge.update(cx, |b, cx| b.note(crate::bridge::Severity::Error, "models", line, cx));
    }
}
