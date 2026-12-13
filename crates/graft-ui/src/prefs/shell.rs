//! The shell's side of Preferences: open it at a page (or show that page when it is open), close it,
//! answer what it asks for, and the status bar's Agent item (the agents attached over MCP now; a click
//! opens Preferences > Agents).

use gpui_kit::*;
use graft_tokens as tk;

use super::{Page, PrefsEvent, PrefsWindow};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;

impl Shell {
    pub(crate) fn show_prefs(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(prefs) = &self.prefs {
            prefs.update(cx, |p, cx| p.show_page(page, cx));
            return;
        }
        let (bridge, canvas) = (self.bridge.clone(), self.panels.graph().clone());
        let prefs = cx.new(|cx| PrefsWindow::new(bridge, canvas, page, window, cx));
        cx.subscribe_in(&prefs, window, |this, _, event: &PrefsEvent, window, cx| match event {
            PrefsEvent::Closed => this.close_prefs(window, cx),
            PrefsEvent::OpenSetup => {
                this.close_prefs(window, cx);
                this.setup.update(cx, |s, cx| s.show(cx));
            }
            PrefsEvent::OpenPlugins => {
                this.close_prefs(window, cx);
                this.show_plugins(window, cx);
            }
            PrefsEvent::ReloadPlugins => this.reload_plugins(cx),
        })
        .detach();
        let focus = prefs.read(cx).focus_handle();
        window.focus(&focus, cx);
        self.prefs = Some(prefs);
        cx.notify();
    }

    pub(crate) fn close_prefs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.prefs = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }

    /// Redraws the status bar (and the Agents page) when an agent attaches, names itself or leaves, or
    /// the switch changes.
    pub(crate) fn watch_agents(&self, cx: &mut Context<Self>) {
        let Some(presence) = self.bridge.read(cx).engine().map(|e| e.agents()) else { return };
        cx.spawn(async move |this, cx| {
            let mut seen = presence.revision();
            loop {
                cx.background_executor().timer(tk::timing::AGENTS_POLL).await;
                let now = presence.revision();
                if now == seen {
                    continue;
                }
                seen = now;
                let alive = this.update(cx, |this, cx| {
                    if let Some(prefs) = &this.prefs {
                        prefs.update(cx, |_, cx| cx.notify());
                    }
                    cx.notify();
                });
                if alive.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    /// "Agent: claude-code 2.1.0" while agents are attached over MCP (several: their names, joined);
    /// nothing while none is.
    pub(crate) fn agent_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let agents = self.bridge.read(cx).engine()?.agents().list();
        if agents.is_empty() {
            return None;
        }
        let names: Vec<String> = agents.iter().map(|a| a.label()).collect();
        let label = format!("{}: {}", if names.len() == 1 { "Agent" } else { "Agents" }, names.join(", "));
        Some(
            div()
                .id("agent-badge")
                .cursor_pointer()
                .on_click(cx.listener(|this, _, window, cx| this.show_prefs(Page::Agents, window, cx)))
                .child(chrome::status_text(label).text_color(theme::color(tk::ColorRole::Ok))),
        )
    }
}
