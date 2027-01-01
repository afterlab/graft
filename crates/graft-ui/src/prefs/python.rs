//! Preferences > Python and Media: the state of every Python environment, Run Setup (the setup screen), Rebuild
//! (forget one environment's build, then the setup screen builds it again), the old environments nothing uses, Open
//! Logs, and the media programs.

use gpui_kit::*;
use graft_core::EnvState;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::rows::{Row, Section, section};
use super::{PrefsEvent, PrefsWindow};
use crate::dialog::{self, Ask};

pub(super) const OLD_ENVS: &str = "old-environments";

fn state_text(state: &EnvState) -> (String, tk::ColorRole) {
    match state {
        EnvState::Ready => ("Ready".into(), tk::ColorRole::Ok),
        EnvState::Missing => ("Not set up".into(), tk::ColorRole::Warn),
        EnvState::Outdated => ("Needs an update".into(), tk::ColorRole::Warn),
        EnvState::Syncing => ("Setting up…".into(), tk::ColorRole::Muted),
        EnvState::Disabled => ("Disabled after crashes".into(), tk::ColorRole::Error),
        EnvState::Failed { message } => (format!("Failed: {message}"), tk::ColorRole::Error),
    }
}

/// The first names of a list and how many more there are.
fn some(names: &[&str]) -> String {
    const NAMED: usize = 3;
    match names.len() {
        0 => "nothing".into(),
        n if n > NAMED => format!("{} and {} more", names[..NAMED].join(", "), n - NAMED),
        _ => names.join(", "),
    }
}

impl PrefsWindow {
    pub(super) fn python_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let engine = self.engine(cx);
        let mut envs = engine.as_ref().map(|e| e.environments()).unwrap_or_default();
        envs.retain(|e| e.kind == graft_core::types::WorkerKind::Python);
        envs.sort_by(|a, b| a.id.0.cmp(&b.id.0));
        let logs = engine.as_ref().map(|e| e.config.data_dir.join("logs"));
        let mut python = vec![
            self.row("python-setup", "Python setup", "Graft sets up its own Python; the one of your system is never touched.", cx)
                .words("install environment venv pytorch torch cuda rocm")
                .button("Run Setup…", true, |_, _, cx| cx.emit(PrefsEvent::OpenSetup)),
        ];
        let titles: std::collections::HashMap<String, String> = engine.as_ref().map(|e| e.plugin_infos()).unwrap_or_default().into_iter().map(|p| (p.name, p.title)).collect();
        for env in envs {
            let (state, ink) = state_text(&env.state);
            let plugins: Vec<&str> = env.plugins.iter().map(|p| titles.get(&p.name).unwrap_or(&p.name).as_str()).collect();
            let wheels = env.torch_index.clone().map(|w| format!(" with PyTorch {}", graft_core::torch_set_label(&w))).unwrap_or_default();
            let (id, busy) = (env.id.0.clone(), self.busy || env.state == EnvState::Syncing);
            python.push(
                self.row(format!("env-{id}"), format!("Python for {}", some(&plugins)), format!("Python {}{wheels}.", env.python_version), cx)
                    .words(format!("environment venv rebuild reinstall repair {} {}", env.group, plugins.join(" ")))
                    .note(state, ink)
                    .button("Rebuild…", !busy, move |this, window, cx| this.ask_rebuild(id.clone(), window, cx)),
            );
        }
        python.extend(self.old_envs_row(cx));
        python.push(self.row("logs", "Logs", "What Graft and Python wrote, for when something went wrong.", cx).words("log debug error report").button("Open", logs.is_some(), move |_, _, cx| {
            let Some(dir) = &logs else { return };
            let file = dir.join("graft.log");
            if file.is_file() { cx.reveal_path(&file) } else { cx.open_with_system(dir) }
        }));
        vec![section("Python", python), section("Media programs", self.media_rows(cx))]
    }

    /// The environments nothing uses, with Remove…, which asks first. No row when there are none.
    fn old_envs_row(&self, cx: &Context<Self>) -> Option<Row> {
        let old = &self.old_envs;
        if old.is_empty() && !self.said.contains_key(OLD_ENVS) {
            return None;
        }
        let mut row = self.row(OLD_ENVS, "Old environments", "Python set up by an earlier version of Graft, or for plugins you removed. Nothing uses it now.", cx).words("python environment venv unused remove delete clean up disk space gc");
        if old.is_empty() {
            return Some(row);
        }
        row = row.value(match old.len() {
            1 => format!("1 environment, up to {}", size_label(old[0].bytes)),
            n => format!("{n} environments, up to {}", size_label(old.iter().map(|e| e.bytes).sum())),
        });
        Some(row.button("Remove…", !self.busy, |this, window, cx| this.ask_remove_old_envs(window, cx)))
    }

    /// The question names what goes and what it costs to go back.
    pub(super) fn ask_remove_old_envs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        const NAMED: usize = 6;
        let old = &self.old_envs;
        let size = size_label(old.iter().map(|e| e.bytes).sum());
        let title = if old.len() == 1 { "Remove the old environment?".to_owned() } else { format!("Remove {} old environments?", old.len()) };
        let ask = Ask::danger(title, "Remove").text(format!("This frees up to {size}. Files other environments share stay. If you go back to the older version of Graft, it sets its Python up again."));
        let ask = old.iter().take(NAMED).fold(ask, |ask, env| ask.text(format!("{} ({})", env.plugins.join(", "), size_label(env.bytes))));
        let ask = if old.len() > NAMED { ask.text(format!("And {} more.", old.len() - NAMED)) } else { ask };
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| view.update(cx, |this, cx| this.remove_old_envs(cx)));
    }

    pub(super) fn load_old_envs(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        crate::rt::call(cx, async move { engine.old_environments().await }, |this, old, cx| {
            this.old_envs = old.unwrap_or_default();
            cx.notify();
        });
    }

    /// The user agreed: removes exactly the environments that were listed.
    pub(super) fn remove_old_envs(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let ids = self.old_envs.iter().map(|e| e.id.clone()).collect();
        self.busy = true;
        self.say(OLD_ENVS, "Removing…", tk::ColorRole::Muted, cx);
        crate::rt::call(cx, async move { engine.remove_old_environments(ids).await }, |this, result, cx| {
            this.busy = false;
            match result {
                Ok(gone) => {
                    let (n, bytes) = (gone.len(), gone.iter().map(|e| e.bytes).sum());
                    let s = if n == 1 { "" } else { "s" };
                    this.say(OLD_ENVS, format!("Removed {n} environment{s}, up to {}.", size_label(bytes)), tk::ColorRole::Ok, cx);
                }
                Err(e) => this.say(OLD_ENVS, format!("Could not remove them: {e}"), tk::ColorRole::Error, cx),
            }
            this.load_old_envs(cx);
        });
    }

    fn ask_rebuild(&mut self, env: String, window: &mut Window, cx: &mut Context<Self>) {
        let ask = Ask::new("Rebuild this Python?", "Rebuild").cautious().text("Its packages are removed and set up again, which takes some minutes and may download them again. Your models, workflows and results are not touched.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| view.update(cx, |this, cx| this.rebuild_env(env, cx)));
    }

    fn rebuild_env(&mut self, env: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let row = format!("env-{env}");
        self.busy = true;
        self.say(row.clone(), "Removing the build…", tk::ColorRole::Muted, cx);
        crate::rt::call(cx, async move { engine.reset_environment(&env).await }, move |this, result, cx| {
            this.busy = false;
            match result {
                Ok(()) => {
                    this.said.remove(row.as_str());
                    cx.emit(PrefsEvent::OpenSetup);
                }
                Err(e) => this.say(row, e.to_string(), tk::ColorRole::Error, cx),
            }
        });
    }
}
