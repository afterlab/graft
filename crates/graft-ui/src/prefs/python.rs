//! Preferences > Python and Media: the state of every Python environment, Run Setup (the setup screen), Rebuild
//! (forget one environment's build, then the setup screen builds it again), the old environments nothing uses, Open
//! Logs, and the media programs.

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_core::EnvState;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::rows::{Row, section};
use super::{PrefsEvent, PrefsWindow};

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

impl PrefsWindow {
    pub(super) fn python_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let engine = self.engine(cx);
        let mut envs = engine.as_ref().map(|e| e.environments()).unwrap_or_default();
        envs.retain(|e| e.kind == graft_core::types::WorkerKind::Python);
        envs.sort_by(|a, b| a.id.0.cmp(&b.id.0));
        let logs = engine.as_ref().map(|e| e.config.data_dir.join("logs"));
        let mut python = vec![
            self.row("python-setup", "Python setup", "Graft builds its own environments; the system's Python is never touched.", cx)
                .words("install environment venv pytorch torch cuda rocm")
                .button("Run Setup…", true, |_, _, cx| cx.emit(PrefsEvent::OpenSetup)),
        ];
        for env in envs {
            let (state, ink) = state_text(&env.state);
            let plugins: Vec<String> = env.plugins.iter().map(|p| p.name.clone()).collect();
            let wheels = env.torch_index.clone().map(|w| format!(", PyTorch {}", graft_core::torch_set_label(&w))).unwrap_or_default();
            let (id, busy) = (env.id.0.clone(), self.busy || env.state == EnvState::Syncing);
            python.push(
                self.row(format!("env-{id}"), format!("Environment {}", env.group), format!("Python {}{wheels}: {}", env.python_version, plugins.join(", ")), cx)
                    .words("python environment venv rebuild reinstall repair")
                    .note(state, ink)
                    .button("Rebuild…", !busy, move |this, _, cx| this.rebuild_env(id.clone(), cx))
                    .value(env.dir.display().to_string()),
            );
        }
        python.extend(self.old_envs_row(cx));
        python.push(self.row("logs", "Logs", "What Graft and its Python workers wrote.", cx).words("log debug error report").button("Open Logs", logs.is_some(), move |_, _, cx| {
            let Some(dir) = &logs else { return };
            let file = dir.join("graft.log");
            if file.is_file() { cx.reveal_path(&file) } else { cx.open_with_system(dir) }
        }));
        vec![section("Python", python), section("Media programs", self.media_rows(cx))]
    }

    /// The environments nothing uses, with Remove…, which asks first. No row when there are none.
    fn old_envs_row(&self, cx: &Context<Self>) -> Option<Row> {
        const SHOWN: usize = 8;
        let old = &self.old_envs;
        if old.is_empty() && !self.said.contains_key(OLD_ENVS) {
            return None;
        }
        let mut row = self.row(OLD_ENVS, "Old environments", "Built by an earlier version of Graft, or for other plugins. Nothing uses them now.", cx).words("python environment venv unused remove delete clean up disk space gc");
        for env in old.iter().take(SHOWN) {
            row = row.value(format!("{}  up to {}  {}", env.id, size_label(env.bytes), env.plugins.join(", ")));
        }
        if old.len() > SHOWN {
            row = row.value(format!("and {} more", old.len() - SHOWN));
        }
        if old.is_empty() {
            return Some(row);
        }
        let size = size_label(old.iter().map(|e| e.bytes).sum());
        Some(match self.old_envs_confirm {
            false => row.button("Remove…", !self.busy, |this, _, cx| this.confirm_old_envs(true, cx)),
            true => {
                let what = if old.len() == 1 { "this environment".into() } else { format!("these {} environments", old.len()) };
                row.note(
                    format!("Remove {what}? It frees up to {size}: files shared with the package cache stay there. Going back to the older version builds its environment again."),
                    tk::ColorRole::Foreground,
                )
                .button("Cancel", !self.busy, |this, _, cx| this.confirm_old_envs(false, cx))
                .button("Remove", !self.busy, |this, _, cx| this.remove_old_envs(cx))
            }
        })
    }

    pub(super) fn confirm_old_envs(&mut self, ask: bool, cx: &mut Context<Self>) {
        self.old_envs_confirm = ask;
        self.said.remove(OLD_ENVS);
        cx.notify();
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
        self.old_envs_confirm = false;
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
