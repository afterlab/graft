//! Preferences > Plugins: what is installed, at a glance, and the way to the Plugins window.

use gpui_kit::*;
use graft_tokens as tk;

use super::ui::{group, heading, note, text_button};
use super::{PrefsEvent, PrefsWindow};
use crate::theme;

impl PrefsWindow {
    pub(super) fn plugins_page(&mut self, cx: &mut Context<Self>) -> Div {
        let infos = self.engine(cx).map(|e| e.plugin_infos()).unwrap_or_default();
        let added = infos.iter().filter(|p| p.origin == graft_core::PluginOrigin::User).count();
        let problems = infos.iter().filter(|p| !p.issues.is_empty() || !p.active).count();
        let summary = format!(
            "{} plugins: {} built in or bundled, {added} you added (from git or a folder). {}",
            infos.len(),
            infos.len() - added,
            if problems == 0 { "None has a problem.".to_owned() } else { format!("{problems} with a problem (the Plugins window says what).") }
        );
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Plugins", "Plugins add nodes. Install them from git (owner/repo, any host, a URL) at an exact version; workflows record the versions they use."))
            .child(
                group("Installed")
                    .child(note(summary, if problems == 0 { tk::ColorRole::Muted } else { tk::ColorRole::Warn }))
                    .child(
                        div()
                            .flex()
                            .gap(theme::px_space(tk::Space::S))
                            .child(text_button("prefs-open-plugins", "Open Plugins Window", true, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PrefsEvent::OpenPlugins))))
                            .child(text_button("prefs-reload-plugins", "Reload Plugins", false, true).on_click(cx.listener(|this, _, _, cx| {
                                this.say("Reloading plugins: the Log says what changed.", tk::ColorRole::Muted, cx);
                                cx.emit(PrefsEvent::ReloadPlugins);
                            }))),
                    )
                    .child(note("The Plugins window adds from git (with the version list), updates, pins, removes, and deletes versions nothing uses.", tk::ColorRole::Faint)),
            )
    }
}
