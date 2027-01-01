//! Preferences > General: the workflows, outputs and wildcards folders and Graft's own data, what happens when the queue
//! is done and after an edit, and update checks.

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_core::sources::NetworkSettings;
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use super::rows::{Row, Section, section};
use super::{PrefsWindow, answer};
use crate::dialog::form::{Field, Form, Problem};
use crate::folders;
use crate::notify::{self, settings as run};

type SetFolder = fn(&LocalEngine, Option<&Path>, &str) -> Result<PathBuf, String>;

/// A folder of the user's choice, with one of Graft's own for who has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Folder {
    Workflows,
    Outputs,
    Downloads,
}

impl Folder {
    pub fn row(self) -> &'static str {
        match self {
            Folder::Workflows => "workflows-folder",
            Folder::Outputs => "outputs-folder",
            Folder::Downloads => "download-folder",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Folder::Workflows => "Workflows folder",
            Folder::Outputs => "Outputs folder",
            Folder::Downloads => "Download folder",
        }
    }

    /// What the dialog says a change does.
    fn effect(self) -> &'static str {
        match self {
            Folder::Workflows => "New workflows are saved here from now on. Files in the folder before it stay there.",
            Folder::Outputs => "Runs that start from now on save here. What is saved already stays where it is.",
            Folder::Downloads => "Downloads that start from now on go here. The folder before it stays in the list of model folders.",
        }
    }

    /// The name of the folder nobody chose.
    fn own(self) -> &'static str {
        match self {
            Folder::Workflows => "Graft Workflows in your documents",
            _ => "Graft's own folder",
        }
    }

    pub fn now(self, engine: &LocalEngine) -> PathBuf {
        match self {
            Folder::Workflows => engine.workflows_folder(),
            Folder::Outputs => engine.outputs_folder(),
            Folder::Downloads => engine.download_folder(),
        }
    }

    fn default(self, engine: &LocalEngine) -> PathBuf {
        match self {
            Folder::Workflows => graft_core::Config { workflows_dir: None, ..engine.config.clone() }.workflows_folder(),
            Folder::Outputs => engine.config.data_dir.join("outputs"),
            Folder::Downloads => engine.config.own_models(),
        }
    }

    pub fn set(self) -> SetFolder {
        match self {
            Folder::Workflows => folders::set_workflows,
            Folder::Outputs => folders::set_outputs,
            Folder::Downloads => folders::set_downloads,
        }
    }
}

impl PrefsWindow {
    pub(super) fn general_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let engine = self.engine(cx);
        let data = engine.as_ref().map(|e| e.config.data_dir.clone());
        // Wildcard banks are looked up in the configured folders, then here (created at start).
        let wildcards = engine.as_ref().map(|e| e.config.wildcards_folder());
        let [switch, tidy] = self.details_rows(cx);
        let folders = [
            self.folder_row(Folder::Workflows, "New workflows are saved here, and the Workflows panel shows it first.", cx).words("workflow save location path directory documents"),
            self.folder_row(Folder::Outputs, "Runs save here. A project saves in its own folder, and a save node can have one too.", cx).words("output save location path directory"),
            switch,
            tidy,
            self.shown_folder("wildcards-folder", "Wildcards", "The word lists that __name__ in a prompt picks from.", wildcards, cx).words("prompt banks path directory folder"),
            self.shown_folder("data-folder", "Graft's own data", "Python, logs, settings and what Graft keeps for later.", data, cx).words("cache logs location path directory folder"),
        ];
        let (o, d) = (run::get(), run::RunOptions::default());
        let finish = [
            self.run_switch("run-sound", "Play a sound", "Once, when the whole queue is done. A run you cancel is silent.", (o.sound, d.sound), |o, on| o.sound = on, cx).words("notification chime audio alert finished"),
            self.run_switch("run-notification", "Show a notification", "It says what was saved, or why a run failed.", (o.notification, d.notification), |o, on| o.notification = on, cx)
                .words("desktop alert popup finished"),
            self.run_switch("run-background", "Only when Graft is in the background", "No notification while you look at Graft.", (o.only_in_background, d.only_in_background), |o, on| o.only_in_background = on, cx)
                .words("focus alert notification"),
        ];
        let runs = [
            self.run_switch("run-awake", "Keep the computer awake", "Until the queue is done. The screen may still turn off.", (o.keep_awake, d.keep_awake), |o, on| o.keep_awake = on, cx).words("sleep suspend power"),
            self.run_switch("run-on-change", "Run on change", "Runs the workflow on screen about a second after you stop editing it, once the last run is done.", (o.run_on_change, d.run_on_change), |o, on| o.run_on_change = on, cx)
                .words("auto automatic queue live"),
        ];
        let checks = NetworkSettings::default().check_updates;
        let updates = [self
            .row("updates", "Check for updates", "About every 12 hours, at github.com. Help > Check for Updates asks at any time.", cx)
            .words("new version release automatic")
            .switch(self.net.check_updates, |this, on, cx| this.save_network("updates", cx, |n| n.check_updates = on))
            .reset(self.net.check_updates != checks, move |this, _, cx| this.save_network("updates", cx, |n| n.check_updates = checks))];
        vec![section("Folders", folders), section("When the queue is done", finish), section("Runs", runs), section("Updates", updates)]
    }

    /// A row with a switch for one run option; `(now, default)`.
    fn run_switch(&self, id: &'static str, title: &'static str, about: &'static str, (on, default): (bool, bool), set: fn(&mut run::RunOptions, bool), cx: &Context<Self>) -> Row {
        let row = self.row(id, title, about, cx);
        let row = match id {
            "run-sound" => row.button("Test", true, |_, _, _| notify::test_sound()),
            "run-notification" => row.button("Test", true, |_, _, _| notify::test_notification()),
            _ => row,
        };
        row.switch(on, move |this, on, cx| this.set_run(id, cx, |o| set(o, on))).reset(on != default, move |this, _, cx| this.set_run(id, cx, |o| set(o, default)))
    }

    fn set_run(&mut self, row: &'static str, cx: &mut Context<Self>, change: impl FnOnce(&mut run::RunOptions)) {
        let result = run::update(change).map_err(|e| e.to_string());
        crate::awake::sync();
        self.done(row, result, cx);
    }

    /// A folder Graft chooses itself: Open.
    fn shown_folder(&self, id: &'static str, title: &'static str, about: &'static str, path: Option<PathBuf>, cx: &Context<Self>) -> Row {
        self.row(id, title, about, cx).button("Open", path.is_some(), move |_, _, cx| {
            if let Some(d) = &path {
                cx.open_with_system(d);
            }
        })
    }

    /// The workflows, outputs or download folder: where it is, Open, and Change… with its dialog.
    pub(super) fn folder_row(&self, folder: Folder, about: &'static str, cx: &Context<Self>) -> Row {
        let row = self.row(folder.row(), folder.title(), about, cx);
        let Some(engine) = self.engine(cx) else { return row };
        let problems = engine.folder_problems();
        let problem = match folder {
            Folder::Downloads => problems.downloads,
            Folder::Workflows => None,
            Folder::Outputs => problems.outputs,
        };
        let now = folder.now(&engine);
        let own = now == folder.default(&engine);
        let row = match problem.filter(|_| !self.said.contains_key(folder.row())) {
            Some(why) => row.note(why, tk::ColorRole::Warn),
            None => row,
        };
        let row = if own { row.value(folder.own()) } else { row.path(now.display().to_string()) };
        row.button("Open", true, move |this, _, cx| {
                if let Some(engine) = this.engine(cx) {
                    cx.open_with_system(&folder.now(&engine));
                }
            })
            .button("Change…", true, move |this, window, cx| this.change_folder(folder, window, cx))
            .reset(!own, move |this, _, cx| this.reset_folder(folder, cx))
    }

    pub(super) fn change_folder(&mut self, folder: Folder, window: &mut Window, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let (view, file) = (cx.weak_entity(), self.user_file.clone());
        Form::new(folder.title())
            .about(folder.effect())
            .field(Field::new("folder", "Folder").value(folder.now(&engine).display().to_string()).hint(folder.own()).folder())
            .open(window, cx, move |values, _, cx| {
                let (engine, file, text) = (engine.clone(), file.clone(), values.text("folder").to_owned());
                let set = folder.set();
                answer(&view, cx, async move { keep_folder(set(&engine, file.as_deref(), &text)) }, move |this, kept, cx| this.done(folder.row(), kept, cx))
            });
    }

    fn reset_folder(&mut self, folder: Folder, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let (file, set) = (self.user_file.clone(), folder.set());
        crate::rt::call(cx, async move { set(&engine, file.as_deref(), "").map(drop) }, move |this, done, cx| this.done(folder.row(), done, cx));
    }
}

/// A folder that cannot be used is the dialog's problem; one that is used but not kept is said in its row.
fn keep_folder(set: Result<PathBuf, String>) -> Result<Result<(), String>, Problem> {
    match set {
        Ok(_) => Ok(Ok(())),
        Err(why) if why == folders::NOT_KEPT => Ok(Err(why)),
        Err(why) => Err(Problem::at("folder", why)),
    }
}
