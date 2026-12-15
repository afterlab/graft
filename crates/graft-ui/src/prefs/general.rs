//! Preferences > General: the data and wildcards folders (shown, opened) and the outputs folder (the
//! model folders are on the Models page).

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::ui::{group, heading, note, row, text_button, value};
use super::PrefsWindow;
use crate::theme;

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

impl PrefsWindow {
    pub(super) fn general_page(&mut self, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let data_row = shown_folder("Data folder", "prefs-open-data", engine.as_ref().map(|e| e.config.data_dir.clone()));
        // Wildcard banks are looked up in the configured folders, then here (created at start).
        let wildcards_row = shown_folder("Wildcards folder", "prefs-open-wildcards", engine.as_ref().map(|e| e.config.wildcards_folder()));
        let data_note = self.overrides.data_dir.clone().map(|why| note(why, tk::ColorRole::Warn));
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
        let outputs_note = note(self.overrides.outputs_dir.clone().unwrap_or_else(|| "A new folder is used from the next start.".into()), tk::ColorRole::Faint);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("General", ""))
            .child(group("Folders").child(data_row).children(data_note).child(wildcards_row).child(outputs).child(outputs_note))
            .child(group("Model folders").child(note("Model folders are on the Models page.", tk::ColorRole::Faint)))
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
                Some(p) => doc["outputs_dir"] = toml_edit::value(p.to_string_lossy().into_owned()),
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

}
