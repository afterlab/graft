//! Preferences > Agents (MCP): who is attached now, the switch that lets agents attach to this window, and
//! the configuration to paste into the client picked in a small selector (Claude Code, Codex or any other
//! stdio MCP client), with Copy.

use gpui_kit::*;
use graft_tokens as tk;

use super::agent_config::AgentSetup;
use super::ui::{code, group, heading, note, segment, switch, text_button};
use super::PrefsWindow;
use crate::theme::{self, StyledExt};

/// The MCP client whose configuration the page shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Client {
    #[default]
    ClaudeCode,
    Codex,
    Other,
}

impl Client {
    const ALL: [Client; 3] = [Client::ClaudeCode, Client::Codex, Client::Other];

    fn label(self) -> &'static str {
        match self {
            Client::ClaudeCode => "Claude Code",
            Client::Codex => "Codex",
            Client::Other => "Other",
        }
    }
}

impl PrefsWindow {
    fn copy_block(&self, id: &'static str, title: &'static str, text: String, cx: &mut Context<Self>) -> Div {
        let copied = self.copied == Some(id);
        let label = if copied { "Copied" } else { "Copy" };
        let body = text.clone();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .flex()
                    .items_center()
                    .child(div().flex_1().type_role(tk::TypeRole::UiSmallStrong).text_color(theme::color(tk::ColorRole::Muted)).child(title))
                    .child(text_button(id, label, copied, true).on_click(cx.listener(move |this, _, _, cx| this.copy(id, body.clone(), cx)))),
            )
            .child(code(text))
    }

    fn copy(&mut self, id: &'static str, text: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied = Some(id);
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::COPIED_NOTE).await;
            this.update(cx, |this, cx| {
                if this.copied == Some(id) {
                    this.copied = None;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn agents_page(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let setup = AgentSetup::detect(engine.as_ref().map(|e| e.config.data_dir.as_path()));
        let presence = engine.as_ref().map(|e| e.agents());
        let allowed = presence.as_ref().is_some_and(|p| p.allows_attach());
        let attached = presence.as_ref().map(|p| p.list()).unwrap_or_default();
        let status = if !allowed {
            note("Agents are blocked.", tk::ColorRole::Warn)
        } else if attached.is_empty() {
            note("No agent connected.", tk::ColorRole::Muted)
        } else {
            let names: Vec<String> = attached.iter().map(|a| a.label()).collect();
            note(format!("Connected: {}", names.join(", ")), tk::ColorRole::Ok)
        };
        let toggle = switch("prefs-agents-allow", allowed, "Allow agents").on_click(cx.listener(move |this, _, _, cx| this.set_agents_allowed(!allowed, cx)));
        let mut picker = div().flex().gap(theme::px_space(tk::Space::Xxs));
        for (i, client) in Client::ALL.into_iter().enumerate() {
            picker = picker.child(segment(("prefs-agent-client", i), client.label(), self.agent_client == client).on_click(cx.listener(move |this, _, _, cx| {
                this.agent_client = client;
                this.copied = None;
                cx.notify();
            })));
        }
        let config = match self.agent_client {
            Client::ClaudeCode => self.copy_block("prefs-copy-claude", "Run in a terminal", setup.claude_command(), cx),
            Client::Codex => self.copy_block("prefs-copy-codex", "Add to ~/.codex/config.toml", setup.codex_toml(), cx),
            Client::Other => self.copy_block("prefs-copy-generic", "stdio server", setup.generic_json(), cx),
        };
        let env_note = (!setup.env.is_empty()).then(|| note("Includes this window's data folder.", tk::ColorRole::Faint));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Agents (MCP)", "Let AI agents build, edit and run your graphs."))
            .child(group("Connection").child(status).child(toggle))
            .child(group("Setup").child(picker).child(config).children(env_note))
    }

    fn set_agents_allowed(&mut self, allow: bool, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        engine.agents().set_allow_attach(allow);
        self.save_config(cx, if allow { "agents may attach" } else { "agents may not attach (any attached agent was disconnected)" }, |doc| {
            super::store::set(doc, "agents", "allow_attach", toml_edit::value(allow));
        });
    }
}
