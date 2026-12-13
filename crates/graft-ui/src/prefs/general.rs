//! Preferences > General: the data folder (shown, opened), the outputs folder, and the model folders
//! (add, remove, reorder; the registry rescans at once).

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_registry::ModelRoot;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button, value};
use super::{store, PrefsWindow};
use crate::theme;

impl PrefsWindow {
    pub(super) fn general_page(&mut self, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let data = engine.as_ref().map(|e| e.config.data_dir.clone());
        let data_row = row("Data folder", div().flex_1().min_w_0().flex().items_center().gap(theme::px_space(tk::Space::S)).child(value(data.as_ref().map(|d| d.display().to_string()).unwrap_or_else(|| "no engine".into()))).child({
            let data = data.clone();
            text_button("prefs-open-data", "Open Folder", false, data.is_some()).on_click(move |_, _, cx| {
                if let Some(d) = &data {
                    cx.open_with_system(d);
                }
            })
        }));
        let data_note = note(
            match store::overridden(Some("GRAFT_DATA_DIR"), &["data_dir"]) {
                Some(why) => format!("Environments, caches, plugins, logs and the model index live here. {why}"),
                None => "Environments, caches, plugins, logs and the model index live here.".into(),
            },
            tk::ColorRole::Faint,
        );
        let outputs_dir = engine.as_ref().map(|e| e.config.outputs_dir.clone());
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
        let outputs_note = note(
            store::overridden(Some("GRAFT_OUTPUT_DIR"), &["outputs_dir"]).unwrap_or_else(|| "Runs save their images, videos and manifests here. A new folder is used from the next start.".into()),
            tk::ColorRole::Faint,
        );
        let folders = engine.as_ref().map(|e| e.model_folders()).unwrap_or_default();
        let count = folders.len();
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs));
        if folders.is_empty() {
            list = list.child(note("No model folders yet: add the folders your checkpoints, LoRAs and VAEs are in (a ComfyUI models folder works as it is).", tk::ColorRole::Muted));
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
        let models_note = store::overridden(Some("GRAFT_MODEL_DIRS"), &["models", "roots"]);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("General", "Where Graft keeps its data, writes its outputs and finds your models."))
            .child(group("Folders").child(data_row).child(data_note).child(outputs).child(outputs_note))
            .child(
                group("Model folders")
                    .child(note(format!("Graft looks for models in these folders, in this order, and rescans when the list changes. {files} model files are listed now. Downloads go to Graft's own folder ({own}), which is always searched last."), tk::ColorRole::Faint))
                    .child(list)
                    .child(add)
                    .children(models_note.map(|n| note(n, tk::ColorRole::Warn))),
            )
    }

    fn save_outputs(&mut self, cx: &mut Context<Self>) {
        let text = self.outputs.read(cx).value().trim().to_owned();
        self.save_outputs_text(text, cx);
    }

    fn save_outputs_text(&mut self, text: String, cx: &mut Context<Self>) {
        let path = (!text.is_empty()).then(|| PathBuf::from(&text));
        if let Some(p) = path.as_ref().filter(|p| !p.is_absolute()) {
            return self.say(format!("{} is not an absolute path", p.display()), tk::ColorRole::Error, cx);
        }
        self.save_config(cx, "outputs folder (used from the next start)", |doc| {
            match &path {
                Some(p) => {
                    doc.insert("outputs_dir".into(), toml::Value::String(p.to_string_lossy().into_owned()));
                }
                None => {
                    doc.remove("outputs_dir");
                }
            }
        });
    }

    fn choose_outputs(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, path, cx| {
            let text = path.display().to_string();
            // The field shows it at the next draw (setting a field's text needs the window).
            this.refill.push((super::Field::Outputs, text.clone()));
            this.save_outputs_text(text, cx);
        });
    }

    fn browse_folder(&mut self, cx: &mut Context<Self>) {
        self.pick_folder(cx, |this, path, cx| this.add_folder(path, cx));
    }

    /// The system folder dialog; `then` gets the chosen folder.
    pub(super) fn pick_folder(&mut self, cx: &mut Context<Self>, then: impl FnOnce(&mut Self, PathBuf, &mut Context<Self>) + 'static) {
        let picked = cx.prompt_for_paths(PathPromptOptions { files: false, directories: true, multiple: false, prompt: Some("Choose".into()) });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            this.update(cx, |this, cx| then(this, path, cx)).ok();
        })
        .detach();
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
        let roots: Vec<toml::Value> = folders.iter().filter_map(|r| toml::Value::try_from(r).ok()).collect();
        self.save_config(cx, "model folders (rescanning)", |doc| {
            store::table(doc, "models").insert("roots".into(), toml::Value::Array(roots));
        });
    }
}
