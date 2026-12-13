//! Preferences > Python: the state of every Python environment, Run Setup (the setup screen), Rebuild
//! (forget one environment's build, then the setup screen builds it again) and Open Logs.

use gpui_kit::*;
use graft_core::EnvState;
use graft_tokens as tk;

use super::ui::{group, heading, note, text_button, value};
use super::{PrefsEvent, PrefsWindow};
use crate::theme::{self, StyledExt};
use crate::widgets::chip;

fn state_text(state: &EnvState) -> (String, tk::ColorRole) {
    match state {
        EnvState::Ready => ("Ready".into(), tk::ColorRole::Ok),
        EnvState::Missing => ("Not set up".into(), tk::ColorRole::Warn),
        EnvState::Outdated => ("Needs an update".into(), tk::ColorRole::Warn),
        EnvState::Syncing => ("Setting up…".into(), tk::ColorRole::Accent),
        EnvState::Disabled => ("Disabled after crashes".into(), tk::ColorRole::Error),
        EnvState::Failed { message } => (format!("Failed: {message}"), tk::ColorRole::Error),
    }
}

impl PrefsWindow {
    pub(super) fn python_page(&mut self, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let mut envs = engine.as_ref().map(|e| e.environments()).unwrap_or_default();
        envs.retain(|e| e.kind == graft_core::types::WorkerKind::Python);
        envs.sort_by(|a, b| a.id.0.cmp(&b.id.0));
        let logs = engine.as_ref().map(|e| e.config.data_dir.join("logs"));
        let buttons = div()
            .flex()
            .gap(theme::px_space(tk::Space::S))
            .child(text_button("prefs-run-setup", "Run Setup…", true, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PrefsEvent::OpenSetup))))
            .child(text_button("prefs-open-logs", "Open Logs", false, logs.is_some()).on_click(move |_, _, cx| {
                let Some(dir) = &logs else { return };
                let file = dir.join("graft.log");
                if file.is_file() { cx.reveal_path(&file) } else { cx.open_with_system(dir) }
            }));
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::S));
        if envs.is_empty() {
            list = list.child(note("No plugin needs Python.", tk::ColorRole::Muted));
        }
        for (i, env) in envs.iter().enumerate() {
            let (state, ink) = state_text(&env.state);
            let plugins: Vec<String> = env.plugins.iter().map(|p| p.name.clone()).collect();
            let wheels = env.torch_index.clone().map(|w| format!(", PyTorch {}", graft_core::torch_set_label(&w))).unwrap_or_default();
            let id = env.id.0.clone();
            let busy = self.busy || env.state == EnvState::Syncing;
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .p(theme::px_space(tk::Space::S))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(theme::px_space(tk::Space::Xxs))
                            .child(div().flex().items_center().gap(theme::px_space(tk::Space::S)).child(div().type_role(tk::TypeRole::UiSmallStrong).child(format!("Environment {}", env.group))).child(chip(state, ink)))
                            .child(value(format!("Python {}{wheels}: {}", env.python_version, plugins.join(", "))))
                            .child(note(env.dir.display().to_string(), tk::ColorRole::Faint)),
                    )
                    .child(text_button(("prefs-env-rebuild", i), "Rebuild…", false, !busy).on_click(cx.listener(move |this, _, _, cx| this.rebuild_env(id.clone(), cx)))),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Python", "Plugins run their nodes in Python environments that Graft builds and keeps itself; no system Python is used or changed."))
            .child(buttons)
            .child(group("Environments").child(list).child(note("Rebuild removes the environment's packages and opens the setup screen, which shows what it downloads before it starts (uv's cache makes it quick).", tk::ColorRole::Faint)))
    }

    fn rebuild_env(&mut self, env: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        self.busy = true;
        self.say(format!("Removing the build of {env}…"), tk::ColorRole::Muted, cx);
        crate::rt::call(cx, async move { engine.reset_environment(&env).await.map(|()| env) }, |this, result, cx| {
            this.busy = false;
            match result {
                Ok(env) => {
                    this.say(format!("{env} will be built again: the setup screen shows what it downloads."), tk::ColorRole::Ok, cx);
                    cx.emit(PrefsEvent::OpenSetup);
                }
                Err(e) => this.say(e.to_string(), tk::ColorRole::Error, cx),
            }
        });
    }
}
