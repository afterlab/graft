//! Preferences > General: the data and wildcards folders (shown, opened), the outputs folder, and the
//! model folders (add, remove, reorder; the registry rescans at once).

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_registry::ModelRoot;
use graft_tokens as tk;
use graft_types::folder;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button, value};
use super::{store, PrefsWindow};
use crate::{folders, theme};

/// A folder Graft chooses itself: its path and Open Folder.
fn shown_folder(label: &'static str, id: &'static str, path: Option<PathBuf>) -> Div {
    let shown = path.as_ref().map_or_else(|| "no engine".into(), |d| d.display().to_string());
    let open = text_button(id, "Open Folder", false, path.is_some()).on_click(move |_, _, cx| {
        if let Some(d) = &path {
            cx.open_with_system(d);
        }
    });
    row(label, div().flex_1().min_w_0().flex().items_center().gap(theme::px_space(tk::Space::S)).child(value(shown)).child(open))
}

/// The line under a folder field: what the last change said, why another folder is in use, what replaces the
/// setting, else `usual`.
pub(super) fn folder_note(said: &Option<(String, tk::ColorRole)>, problem: Option<String>, replaced: &Option<String>, usual: &str) -> Div {
    let (text, ink) = said
        .clone()
        .or(problem.map(|p| (p, tk::ColorRole::Warn)))
        .or(replaced.clone().map(|r| (r, tk::ColorRole::Faint)))
        .unwrap_or_else(|| (usual.to_owned(), tk::ColorRole::Faint));
    note(text, ink)
}

/// What a saved folder says, with what replaces it at the next start.
pub(super) fn saved(text: &str, replaced: &Option<String>) -> (String, tk::ColorRole) {
    match replaced {
        Some(r) => (format!("{text} {r}"), tk::ColorRole::Warn),
        None => (text.to_owned(), tk::ColorRole::Ok),
    }
}

impl PrefsWindow {
    pub(super) fn general_page(&mut self, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let data_row = shown_folder("Data folder", "prefs-open-data", engine.as_ref().map(|e| e.config.data_dir.clone()));
        // Wildcard banks are looked up in the configured folders, then here (created at start).
        let wildcards_row = shown_folder("Wildcards folder", "prefs-open-wildcards", engine.as_ref().map(|e| e.config.wildcards_folder()));
        let workflows_row = shown_folder("Workflows folder", "prefs-open-workflows", engine.as_ref().map(|e| e.workflows_folder()))
            .child(text_button("prefs-workflows-choose", "Choose…", false, engine.is_some()).on_click(cx.listener(|this, _, _, cx| this.choose_workflows(cx))));
        let data_note = self.overrides.data_dir.clone().map(|why| note(why, tk::ColorRole::Warn));
        let outputs_dir = engine.as_ref().map(|e| e.outputs_folder());
        let outputs = row(
            "Outputs folder",
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_1().min_w_0().child(Input::new(&self.outputs)))
                .child(text_button("prefs-outputs-choose", "Choose…", false, true).on_click(cx.listener(|this, _, _, cx| this.choose_outputs(cx))))
                .child(text_button("prefs-outputs-save", "Save", true, true).on_click(cx.listener(|this, _, _, cx| this.save_outputs(cx))))
                .child(text_button("prefs-outputs-open", "Open Folder", false, outputs_dir.is_some()).on_click(move |_, _, cx| {
                    if let Some(d) = &outputs_dir {
                        cx.open_with_system(d);
                    }
                })),
        );
        let problem = engine.as_ref().and_then(|e| e.folder_problems().outputs);
        let outputs_note = folder_note(&self.outputs_said, problem, &self.overrides.outputs_dir, "Runs that start from now on save here. A project's workflows save in the project; a save node can have its own folder. Empty: Graft's own folder.");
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
        let own = engine.as_ref().map(|e| e.download_folder().display().to_string()).unwrap_or_default();
        let files = engine.as_ref().map(|e| e.models().list(&Default::default()).len()).unwrap_or(0);
        let add = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(div().flex_1().min_w_0().child(Input::new(&self.new_folder)))
            .child(text_button("prefs-folder-browse", "Browse…", false, true).on_click(cx.listener(|this, _, _, cx| this.browse_folder(cx))))
            .child(text_button("prefs-folder-add", "Add Folder", true, true).on_click(cx.listener(|this, _, _, cx| this.add_typed_folder(cx))));
        let models_note = self.overrides.model_dirs.clone();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("General", ""))
            .child(group("Folders").child(data_row).children(data_note).child(wildcards_row).child(workflows_row).child(outputs).child(outputs_note))
            .child(
                group("Model folders")
                    .child(note(format!("Searched in order, then {own}. {files} files found."), tk::ColorRole::Faint))
                    .child(list)
                    .child(add)
                    .children(models_note.map(|n| note(n, tk::ColorRole::Warn))),
            )
    }

    fn save_outputs(&mut self, cx: &mut Context<Self>) {
        let text = self.outputs.read(cx).value().to_string();
        self.save_outputs_text(text, cx);
    }

    fn save_outputs_text(&mut self, text: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let file = self.user_file.clone();
        crate::rt::call(cx, async move { folders::set_outputs(&engine, file.as_deref(), &text) }, |this, done, cx| {
            this.outputs_said = Some(match done {
                Ok(dir) => {
                    this.refill.push((super::Field::Outputs, dir.display().to_string()));
                    saved("Saved. Runs that start from now on save here.", &this.overrides.outputs_dir)
                }
                Err(e) => (e, tk::ColorRole::Error),
            });
            cx.notify();
        });
    }

    fn choose_outputs(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, picked, cx| match picked {
            Ok(path) => this.save_outputs_text(path.display().to_string(), cx),
            Err(e) => this.outputs_said = Some((e, tk::ColorRole::Error)),
        });
    }

    fn choose_workflows(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, picked, cx| {
            let Some(engine) = this.engine(cx) else { return };
            let set = |path: PathBuf| folders::set_workflows(&engine, this.user_file.as_deref(), &path.display().to_string());
            match picked.and_then(set) {
                Ok(dir) => this.say(format!("New workflows are saved in {}. The files in the folder before it stay there.", dir.display()), tk::ColorRole::Ok, cx),
                Err(e) => this.say(e, tk::ColorRole::Error, cx),
            }
        });
    }

    fn browse_folder(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, picked, cx| match picked {
            Ok(path) => this.add_folder(path, cx),
            Err(e) => this.say(e, tk::ColorRole::Error, cx),
        });
    }

    /// The system folder dialog; `then` gets the chosen folder, or why the dialog did not open.
    pub(super) fn pick_folder(&mut self, cx: &mut Context<Self>, then: impl FnOnce(&mut Self, Result<PathBuf, String>, &mut Context<Self>) + 'static) {
        let picked = folders::pick(cx);
        cx.spawn(async move |this, cx| {
            let Some(picked) = picked.await.transpose() else { return };
            this.update(cx, |this, cx| {
                then(this, picked, cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn add_typed_folder(&mut self, cx: &mut Context<Self>) {
        match folder::typed(&self.new_folder.read(cx).value()) {
            Some(path) => self.add_folder(path, cx),
            None => self.say("Type or browse to a folder first.", tk::ColorRole::Warn, cx),
        }
    }

    fn add_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !path.is_dir() {
            return self.say(format!("{} is not a folder", path.display()), tk::ColorRole::Error, cx);
        }
        let mut folders = self.engine(cx).map(|e| e.model_folders()).unwrap_or_default();
        if folders.iter().any(|r| folder::same(&r.path, &path)) {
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
