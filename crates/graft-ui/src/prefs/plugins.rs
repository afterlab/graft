//! Preferences > Plugins: what is installed, at a glance, the way to the Plugins window, and Reload.

use gpui_kit::*;
use graft_tokens as tk;

use super::rows::{Section, section};
use super::{PrefsEvent, PrefsWindow};

impl PrefsWindow {
    pub(super) fn plugins_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let infos = self.engine(cx).map(|e| e.plugin_infos()).unwrap_or_default();
        let added = infos.iter().filter(|p| p.origin == graft_core::PluginOrigin::User).count();
        let problems = infos.iter().filter(|p| !p.issues.is_empty() || !p.active).count();
        let yours = if added == 0 { "none".to_owned() } else { added.to_string() };
        let mut installed = self
            .row("plugins", "Installed plugins", format!("{} plugins, {yours} added by you.", infos.len()), cx)
            .words("extensions custom nodes add install update remove")
            .button("Open Plugins", true, |_, _, cx| cx.emit(PrefsEvent::OpenPlugins));
        if problems > 0 {
            installed = installed.note(format!("{problems} with a problem."), tk::ColorRole::Warn);
        }
        let reload = self
            .row("plugins-reload", "Reload plugins", "Reads the plugins again and restarts those that changed.", cx)
            .words("refresh rescan nodes")
            .button("Reload", true, |_, _, cx| cx.emit(PrefsEvent::ReloadPlugins));
        vec![section("On this computer", [installed, reload])]
    }
}
