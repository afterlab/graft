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
        let summary = if problems == 0 { format!("{} plugins, {added} added by you.", infos.len()) } else { format!("{} plugins, {added} added by you, {problems} with a problem.", infos.len()) };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Plugins", ""))
            .child(
                group("Installed")
                    .child(note(summary, if problems == 0 { tk::ColorRole::Muted } else { tk::ColorRole::Warn }))
                    .child(
                        div()
                            .flex()
                            .gap(theme::px_space(tk::Space::S))
                            .child(text_button("prefs-open-plugins", "Open Plugins Window", true, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PrefsEvent::OpenPlugins))))
                            .child(text_button("prefs-reload-plugins", "Reload Plugins", false, true).on_click(cx.listener(|this, _, _, cx| {
                                this.say("Reloading plugins…", tk::ColorRole::Muted, cx);
                                cx.emit(PrefsEvent::ReloadPlugins);
                            }))),
                    ),
            )
    }
}
