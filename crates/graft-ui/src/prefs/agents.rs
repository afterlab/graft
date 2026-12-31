//! Preferences > Agents and Approvals: the switch that lets agents attach and who is attached now, the
//! configuration to paste into an MCP client (Claude Code, Codex or any other stdio client), and the approvals.

use gpui_kit::*;
use graft_tokens as tk;

use super::agent_config::AgentSetup;
use super::rows::{Section, choice, code, section};
use super::{PrefsWindow, store};

/// Where the approvals are on the page (Window > Approvals… opens there).
pub(super) const APPROVALS: &str = "Approvals";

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
    pub(super) fn agents_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let engine = self.engine(cx);
        let setup = AgentSetup::detect(engine.as_ref().map(|e| e.config.data_dir.as_path()));
        let presence = engine.as_ref().map(|e| e.agents());
        let allowed = presence.as_ref().is_some_and(|p| p.allows_attach());
        let names: Vec<String> = presence.map(|p| p.list()).unwrap_or_default().iter().map(|a| a.label()).collect();
        let (status, ink) = match names.is_empty() {
            true => ("No agent is connected.".to_owned(), tk::ColorRole::Muted),
            false => (format!("Connected: {}", names.join(", ")), tk::ColorRole::Ok),
        };
        let mut allow = self
            .row("agents-allow", "Allow agents", "AI agents such as Claude Code can build, edit and run your workflows in this window.", cx)
            .words("mcp claude codex ai assistant attach")
            .switch(allowed, |this, on, cx| this.set_agents_allowed(on, cx))
            // Without an engine there is nothing to allow, and nothing to reset.
            .reset(engine.is_some() && !allowed, |this, _, cx| this.set_agents_allowed(true, cx));
        if allowed {
            allow = allow.note(status, ink);
        }
        let (about, text) = match self.agent_client {
            Client::ClaudeCode => ("Run this in a terminal.", setup.claude_command()),
            Client::Codex => ("Add this to ~/.codex/config.toml.", setup.codex_toml()),
            Client::Other => ("Add this server to the settings of the agent.", setup.generic_json()),
        };
        let copied = text.clone();
        let connect = self
            .row("agents-connect", "Connect an agent", about, cx)
            .words("mcp claude codex setup command configuration stdio")
            .dropdown(Client::ALL.into_iter().map(|c| choice(c.label(), c == self.agent_client)).collect(), |this, i, cx| {
                this.agent_client = Client::ALL[i];
                cx.notify();
            })
            .button(if self.copied { "Copied" } else { "Copy" }, true, move |this, _, cx| this.copy(copied.clone(), cx))
            .below(move |_, _| code(text.clone()).into_any_element());
        vec![section("Agents (MCP)", [allow, connect]), section(APPROVALS, self.approval_rows(cx)), section("Remembered approvals", self.remembered_rows(cx))]
    }

    fn copy(&mut self, text: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.copied = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::COPIED_NOTE).await;
            this.update(cx, |this, cx| {
                this.copied = false;
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn set_agents_allowed(&mut self, allow: bool, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        engine.agents().set_allow_attach(allow);
        self.save_config("agents-allow", cx, |doc| store::set(doc, "agents", "allow_attach", toml_edit::value(allow)));
    }
}
