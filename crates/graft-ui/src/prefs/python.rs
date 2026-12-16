//! Preferences > Python and Media: the state of every Python environment, Run Setup (the setup screen), Rebuild
//! (forget one environment's build, then the setup screen builds it again), Open Logs, and the media programs.

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_core::EnvState;
use graft_tokens as tk;

use super::rows::section;
use super::{PrefsEvent, PrefsWindow};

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
        python.push(self.row("logs", "Logs", "What Graft and its Python workers wrote.", cx).words("log debug error report").button("Open Logs", logs.is_some(), move |_, _, cx| {
            let Some(dir) = &logs else { return };
            let file = dir.join("graft.log");
            if file.is_file() { cx.reveal_path(&file) } else { cx.open_with_system(dir) }
        }));
        vec![section("Python", python), section("Media programs", self.media_rows(cx))]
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
