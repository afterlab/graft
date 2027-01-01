//! Preferences > Models: where models are downloaded, the model folders (add, remove, reorder; the registry rescans at
//! once), and the keys for gated downloads (OS keychain only).

use gpui_kit::*;
use graft_core::sources::CIVITAI_KEY_ACCOUNT;
use graft_core::{CredentialStore, HF_TOKEN_ACCOUNT, Kept};
use graft_registry::ModelRoot;
use graft_tokens as tk;
use graft_types::folder;
use std::path::PathBuf;

use super::general::Folder;
use super::rows::{Row, Section, section};
use super::{PrefsWindow, answer, store};
use crate::bridge::Severity;
use crate::dialog::form::{Field, Form, Problem};
use crate::dialog::{self, Ask};

/// A secret kept in the OS keychain.
#[derive(Clone, Copy)]
pub(super) struct Secret {
    pub row: &'static str,
    account: &'static str,
    name: &'static str,
    /// Where it goes, and what the dialog says about it.
    site: &'static str,
    about: &'static str,
}

const HF_TOKEN: Secret = Secret {
    row: "hf-token",
    account: HF_TOKEN_ACCOUNT,
    name: "Hugging Face token",
    site: "huggingface.co",
    about: "For models that ask you to sign in. Make a token with read access on huggingface.co, in Settings > Access Tokens.",
};
const CIVITAI_KEY: Secret = Secret {
    row: "civitai-key",
    account: CIVITAI_KEY_ACCOUNT,
    name: "Civitai key",
    site: "civitai.com",
    about: "Some creators allow downloads only to signed-in accounts. Make a key on civitai.com, in your account settings under API Keys.",
};
pub(super) const SECRETS: [Secret; 2] = [HF_TOKEN, CIVITAI_KEY];

/// What a row says when the OS keychain does not answer; the error itself goes to the Log.
const KEYCHAIN_DOWN: &str = "The keychain of your system does not answer, so nothing can be stored. The Log has the reason.";
const FOLDERS: &str = "model-folders";

/// A folder by its own name, for a title: the whole path stands under it.
fn folder_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

impl PrefsWindow {
    pub(super) fn models_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let engine = self.engine(cx);
        let folders = engine.as_ref().map(|e| e.model_folders()).unwrap_or_default();
        // The first row counts what was found: only while it is on screen or searched.
        let files = engine.as_ref().map_or(0, |e| e.models().list(&Default::default()).len());
        let mut rows = vec![
            self.folder_row(Folder::Downloads, "New models go here. It is searched for models too.", cx).words("location save path directory models target"),
            self.row(FOLDERS, "More model folders", "Searched in this order. A ComfyUI models folder works as it is.", cx)
                .words("checkpoints loras directory path comfyui a1111 location add")
                .value(if files == 1 { "1 model file found in all folders".to_owned() } else { format!("{files} model files found in all folders") })
                .button("Add Folder…", engine.is_some(), |this, window, cx| this.ask_folder(window, cx)),
        ];
        let count = folders.len();
        for (i, root) in folders.iter().enumerate() {
            let shown = root.path.display().to_string();
            let row = self.row(format!("folder-{shown}"), shown, "", cx).mono().words("model folder");
            if !root.path.is_dir() {
                rows.push(row.note("Not found", tk::ColorRole::Warn).button("Remove…", true, move |this, window, cx| this.ask_remove_folder(i, window, cx)));
                continue;
            }
            // What may go to the trash is decided folder by folder; one that ComfyUI uses stays closed.
            let row = match graft_core::folder_kept(root) {
                Some(Kept::ComfyUi) => row.note("Graft only reads it: ComfyUI uses it too", tk::ColorRole::Muted),
                Some(_) => row.note("Graft only reads it", tk::ColorRole::Muted).button("Allow Trash…", true, move |this, window, cx| this.ask_open_folder(i, window, cx)),
                None => row.note("Graft may move its models to the trash", tk::ColorRole::Muted).button("Only Read", true, move |this, _, cx| this.set_read_only(i, true, cx)),
            };
            rows.push(
                row.button("Up", i > 0, move |this, _, cx| this.move_folder(i, i.wrapping_sub(1), cx))
                    .button("Down", i + 1 < count, move |this, _, cx| this.move_folder(i, i + 1, cx))
                    .button("Remove…", true, move |this, window, cx| this.ask_remove_folder(i, window, cx)),
            );
        }
        let keys = SECRETS.map(|s| self.secret_row(s, cx).words("login account password access gated private hf api key token"));
        vec![section("Folders", rows), section("Accounts", keys)]
    }

    pub(super) fn ask_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let view = cx.entity();
        Form::new("Add a model folder")
            .about("A folder with models, or that of ComfyUI, Automatic1111 or Forge: Graft finds the model folders in it. An extra_model_paths.yaml works too. Graft reads them where they are and copies nothing.")
            .field(Field::new("folder", "Folder").folder())
            .main("Add")
            .open(window, cx, move |values, _, cx| {
                let added = view.update(cx, |this, cx| match folder::typed(values.text("folder")) {
                    Some(path) => this.add_folder(path, cx),
                    None => Err("Type a folder, or choose one with Browse….".into()),
                });
                Task::ready(added.map_err(|why| Problem::at("folder", why)))
            });
    }

    fn add_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) -> Result<(), String> {
        if !path.exists() {
            return Err(format!("There is no folder {}.", path.display()));
        }
        let mut folders = self.model_folders(cx);
        if folders.iter().any(|r| folder::same(&r.path, &path)) {
            return Err("This folder is in the list already.".into());
        }
        let known: Vec<PathBuf> = folders.iter().map(|r| r.path.clone()).collect();
        match crate::models::folders::discover(&path, &known) {
            // Those of another app, each where it is.
            Ok(found) => folders.extend(found),
            Err(_) if path.is_dir() => folders.push(ModelRoot { path, layout: Default::default(), read_only: true }),
            Err(why) => return Err(why),
        }
        self.apply_folders(folders, cx);
        Ok(())
    }

    /// From then on Move to trash works for the models in it.
    fn ask_open_folder(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(root) = self.model_folders(cx).get(i).cloned() else { return };
        let ask = Ask::new(format!("Let Graft move models of {} to the trash?", folder_name(&root.path)), "Allow")
            .text(root.path.display().to_string())
            .text("Only when you, or an agent you allow, say so for a model. Another app that uses the folder misses the file then. You can restore it from the trash.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| {
            view.update(cx, |this, cx| {
                let at = this.model_folders(cx).iter().position(|r| r.path == root.path);
                at.into_iter().for_each(|i| this.set_read_only(i, false, cx));
            })
        });
    }

    fn set_read_only(&mut self, i: usize, on: bool, cx: &mut Context<Self>) {
        let mut folders = self.model_folders(cx);
        if let Some(root) = folders.get_mut(i) {
            root.read_only = on;
            self.apply_folders(folders, cx);
        }
    }

    fn model_folders(&self, cx: &App) -> Vec<ModelRoot> {
        self.engine(cx).map(|e| e.model_folders()).unwrap_or_default()
    }

    fn ask_remove_folder(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(root) = self.model_folders(cx).get(i).cloned() else { return };
        let ask = Ask::new(format!("Remove {} from the list?", folder_name(&root.path)), "Remove").text(root.path.display().to_string()).text("Its files stay where they are. Graft no longer finds the models in it.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| {
            view.update(cx, |this, cx| {
                let mut folders = this.model_folders(cx);
                folders.retain(|r| r.path != root.path);
                this.apply_folders(folders, cx);
            })
        });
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
        match store::item(&roots) {
            Some(roots) => self.save_config(FOLDERS, cx, |doc| store::set(doc, "models", "roots", roots)),
            None => self.done(FOLDERS, Err("the list could not be written".into()), cx),
        }
    }

    fn secret_row(&self, secret: Secret, cx: &Context<Self>) -> Row {
        let row = self.row(secret.row, secret.name, format!("Kept in the keychain of your system and sent only to {}.", secret.site), cx);
        let state = self.secrets.get(secret.row);
        let stored = matches!(state, Some(Ok(true)));
        let row = match state {
            None => row.note("Asking the keychain…", tk::ColorRole::Muted),
            Some(Ok(true)) => row.note("Stored", tk::ColorRole::Ok),
            Some(Ok(false)) => row.note("Not set", tk::ColorRole::Muted),
            Some(Err(_)) => row.note(KEYCHAIN_DOWN, tk::ColorRole::Error),
        };
        // Nothing can be typed that could not be stored.
        let answers = matches!(state, Some(Ok(_))) && !self.busy;
        let row = row.button(if stored { "Replace…" } else { "Set…" }, answers, move |this, window, cx| this.ask_secret(secret, window, cx));
        match stored {
            true => row.button("Remove…", answers, move |this, window, cx| this.ask_remove_secret(secret, window, cx)),
            false => row,
        }
    }

    fn keychain(&self, cx: &App) -> CredentialStore {
        self.engine(cx).map(|e| e.credentials().clone()).unwrap_or_default()
    }

    pub(super) fn read_secret(&mut self, secret: Secret, cx: &mut Context<Self>) {
        let store = self.keychain(cx);
        crate::rt::call(cx, async move { store.get(secret.account) }, move |this, got, cx| {
            let state = got.map(|t| t.is_some_and(|t| !t.trim().is_empty())).map_err(|e| e.to_string());
            this.know_secret(secret, state, cx);
        });
    }

    fn know_secret(&mut self, secret: Secret, state: Result<bool, String>, cx: &mut Context<Self>) {
        // Logged once per new error, not on every read.
        if let Err(e) = &state
            && self.secrets.get(secret.row) != Some(&state)
        {
            // Only looked at, nothing was asked of it: the row says it, and the Log does not open for it.
            self.log_keychain(Severity::Warn, secret, "cannot read the keychain", e, cx);
        }
        self.secrets.insert(secret.row, state);
        cx.notify();
    }

    #[cfg(test)]
    pub(super) fn keychain_is_silent(&mut self, cx: &mut Context<Self>) {
        self.know_secret(HF_TOKEN, Err("no Secret Service".into()), cx);
    }

    pub(super) fn ask_secret(&mut self, secret: Secret, window: &mut Window, cx: &mut Context<Self>) {
        let (view, store) = (cx.weak_entity(), self.keychain(cx));
        Form::new(secret.name).about(secret.about).field(Field::new("secret", secret.name).hint("Paste it here").secret()).open(window, cx, move |values, _, cx| {
            let text = values.text("secret").trim().to_owned();
            if text.is_empty() {
                return Task::ready(Err(Problem::at("secret", "Paste it here first.")));
            }
            let store = store.clone();
            let kept = async move { store.set(secret.account, &text).map_err(|e| Problem::at("secret", format!("The keychain did not take it: {e}"))) };
            answer(&view, cx, kept, move |this, (), cx| {
                this.secrets.insert(secret.row, Ok(true));
                // Downloads that wait for the token go on.
                if secret.account == HF_TOKEN_ACCOUNT {
                    crate::models::downloads::token_stored(cx);
                }
                this.saved(secret.row, cx);
            })
        });
    }

    fn ask_remove_secret(&mut self, secret: Secret, window: &mut Window, cx: &mut Context<Self>) {
        let ask = Ask::danger(format!("Remove the {}?", secret.name), "Remove").text(format!("It goes from the keychain of your system. Models that need it cannot be downloaded from {} until you set it again.", secret.site));
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| view.update(cx, |this, cx| this.remove_secret(secret, cx)));
    }

    fn remove_secret(&mut self, secret: Secret, cx: &mut Context<Self>) {
        let store = self.keychain(cx);
        self.busy = true;
        cx.notify();
        crate::rt::call(cx, async move { store.delete(secret.account).map(drop) }, move |this, done, cx| {
            this.busy = false;
            match done {
                Ok(()) => this.said.remove(secret.row),
                Err(e) => {
                    this.log_keychain(Severity::Error, secret, "cannot change the keychain", &e.to_string(), cx);
                    this.said.insert(secret.row.into(), ("It could not be removed from the keychain. The Log has the reason.".into(), tk::ColorRole::Error))
                }
            };
            this.read_secret(secret, cx);
        });
    }

    fn log_keychain(&self, severity: Severity, secret: Secret, what: &str, error: &str, cx: &mut Context<Self>) {
        let line = format!("{}: {what}: {error}", secret.name);
        self.bridge.update(cx, |b, cx| b.note(severity, "models", line, cx));
    }
}
