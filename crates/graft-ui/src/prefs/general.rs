//! Preferences > General: the workflows, outputs, data and wildcards folders, what happens when a run finishes and after an
//! edit, and update checks.

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_core::LocalEngine;
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use super::rows::{Row, section};
use super::{Field, PrefsWindow};
use crate::folders;
use crate::notify::{self, settings as run};

type SetFolder = fn(&LocalEngine, Option<&Path>, &str) -> Result<PathBuf, String>;

impl Field {
    /// The row of a folder field.
    fn folder_row(self) -> &'static str {
        match self {
            Field::Downloads => "download-folder",
            Field::Workflows => "workflows-folder",
            _ => "outputs-folder",
        }
    }
}

impl PrefsWindow {
    pub(super) fn general_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let engine = self.engine(cx);
        let data = engine.as_ref().map(|e| e.config.data_dir.clone());
        // Wildcard banks are looked up in the configured folders, then here (created at start).
        let wildcards = engine.as_ref().map(|e| e.config.wildcards_folder());
        let folders = [
            self.folder_row(Field::Workflows, "Workflows folder", "Where new workflows are saved, and the first folder of the Workflows panel. Files in the folder before it stay there. Empty: Graft Workflows in your documents.", cx)
                .words("workflow save location path directory documents"),
            self.folder_row(Field::Outputs, "Outputs folder", "Where runs save. A project's workflows save in the project, and a save node can have its own folder. Empty: Graft's own folder.", cx)
                .words("output folder save location path directory"),
            self.shown_folder("data-folder", "Data folder", "Graft's environments, caches, logs and settings.", data, cx).words("cache logs location path directory"),
            self.shown_folder("wildcards-folder", "Wildcards folder", "The word lists that __name__ in a prompt picks from.", wildcards, cx).words("prompt banks path directory"),
        ];
        let o = run::get();
        let finish = [
            self.row("run-sound", "Play a sound", "Once, when the whole queue is done. A run you cancel is silent.", cx)
                .words("notification chime audio alert finished")
                .button("Test", true, |_, _, _| notify::test_sound())
                .switch(o.sound, |_, on, cx| set_run(cx, |o| o.sound = on)),
            self.row("run-notification", "Show a desktop notification", "It says what was saved, or why the run failed.", cx)
                .words("alert popup finished")
                .button("Test", true, |_, _, _| notify::test_notification())
                .switch(o.notification, |_, on, cx| set_run(cx, |o| o.notification = on)),
            self.row("run-background", "Notify only in the background", "No notification while Graft is the window in front.", cx).words("focus alert").switch(o.only_in_background, |_, on, cx| set_run(cx, |o| o.only_in_background = on)),
        ];
        let runs = [
            self.row("run-awake", "Keep the computer awake", "It does not go to sleep until the queue is done. The screen may still turn off.", cx).words("sleep suspend power").switch(o.keep_awake, |_, on, cx| {
                set_run(cx, |o| o.keep_awake = on);
                crate::awake::sync();
            }),
            self.row("run-on-change", "Run on change", "Queues the workflow on screen about a second after you stop editing it, once the last run is done.", cx)
                .words("auto automatic queue live")
                .switch(o.run_on_change, |_, on, cx| set_run(cx, |o| o.run_on_change = on)),
        ];
        let updates = [self
            .row("updates", "Check for updates", "Looks at github.com in the background about every 12 hours. Help > Check for Updates asks at any time.", cx)
            .words("new version release automatic")
            .switch(self.net.check_updates, |this, on, cx| this.save_network("updates", cx, |n| n.check_updates = on))];
        vec![section("Folders", folders), section("When a run finishes", finish), section("Runs", runs), section("Updates", updates)]
    }

    /// A folder Graft chooses itself: its path and Open Folder.
    fn shown_folder(&self, id: &'static str, title: &'static str, about: &'static str, path: Option<PathBuf>, cx: &Context<Self>) -> Row {
        let shown = path.as_ref().map_or_else(|| "no engine".into(), |d| d.display().to_string());
        self.row(id, title, about, cx)
            .button("Open Folder", path.is_some(), move |_, _, cx| {
                if let Some(d) = &path {
                    cx.open_with_system(d);
                }
            })
            .value(shown)
    }

    /// The workflows, outputs or download folder: typed or chosen, used at once.
    pub(super) fn folder_row(&self, field: Field, title: &'static str, about: &'static str, cx: &Context<Self>) -> Row {
        let engine = self.engine(cx);
        let problem = engine.as_ref().map(|e| e.folder_problems()).and_then(|p| match field {
            Field::Downloads => p.downloads,
            Field::Workflows => None,
            _ => p.outputs,
        });
        let row = self.row(field.folder_row(), title, about, cx);
        let row = match problem.filter(|_| !self.said.contains_key(field.folder_row())) {
            Some(why) => row.note(why, tk::ColorRole::Warn),
            None => row,
        };
        row.button("Choose…", engine.is_some(), move |this, _, cx| this.choose_folder(field, cx))
            .button("Open Folder", engine.is_some(), move |this, _, cx| {
                if let Some(dir) = this.folder_now(field, cx) {
                    cx.open_with_system(&dir);
                }
            })
            .field(&self.fields[&field])
    }

    fn folder_now(&self, field: Field, cx: &App) -> Option<PathBuf> {
        let engine = self.engine(cx)?;
        Some(match field {
            Field::Downloads => engine.download_folder(),
            Field::Workflows => engine.workflows_folder(),
            _ => engine.outputs_folder(),
        })
    }

    fn choose_folder(&mut self, field: Field, cx: &mut Context<Self>) {
        self.pick_folder(cx, move |this, picked, cx| match picked {
            Ok(path) => this.save_folder(field, path.display().to_string(), cx),
            Err(e) => this.say(field.folder_row(), e, tk::ColorRole::Error, cx),
        });
    }

    /// The system folder dialog; `then` gets the chosen folder, or why the dialog did not open.
    pub(super) fn pick_folder(&mut self, cx: &mut Context<Self>, then: impl FnOnce(&mut Self, Result<PathBuf, String>, &mut Context<Self>) + 'static) {
        let picked = folders::pick(cx);
        cx.spawn(async move |this, cx| {
            let Some(picked) = picked.await.transpose() else { return };
            this.update(cx, |this, cx| then(this, picked, cx)).ok();
        })
        .detach();
    }

    pub(super) fn save_folder(&mut self, field: Field, text: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let file = self.user_file.clone();
        let (set, said): (SetFolder, _) = match field {
            Field::Downloads => (folders::set_downloads, "Saved. Downloads that start from now on go here."),
            Field::Workflows => (folders::set_workflows, "Saved. New workflows are saved here."),
            _ => (folders::set_outputs, "Saved. Runs that start from now on save here."),
        };
        crate::rt::call(cx, async move { set(&engine, file.as_deref(), &text) }, move |this, done, cx| match done {
            Ok(dir) => {
                this.fill(field, dir.display().to_string());
                this.say(field.folder_row(), said, tk::ColorRole::Ok, cx);
            }
            Err(e) => this.say(field.folder_row(), e, tk::ColorRole::Error, cx),
        });
    }

    /// The download folder can also be changed where a download starts.
    pub(super) fn follow_folders(&mut self, cx: &mut Context<Self>) {
        for field in [Field::Workflows, Field::Outputs, Field::Downloads] {
            let Some(now) = self.folder_now(field, cx).map(|d| d.display().to_string()) else { return };
            if self.saved.get(&field) != Some(&now) {
                self.said.remove(field.folder_row());
                self.fill(field, now);
                cx.notify();
            }
        }
    }
}

fn set_run(cx: &mut Context<PrefsWindow>, change: impl FnOnce(&mut run::RunOptions)) {
    run::update(change);
    cx.notify();
}
