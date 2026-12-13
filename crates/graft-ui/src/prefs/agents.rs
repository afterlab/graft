//! Preferences > Agents (MCP): what agents can do with Graft, the exact command, configurations to paste
//! into Claude Code, Codex or any stdio MCP client (each with Copy), who is attached now, and the switch
//! that lets agents attach to this window.

use gpui_kit::*;
use graft_tokens as tk;

use super::agent_config::AgentSetup;
use super::ui::{code, group, heading, note, switch, text_button};
use super::PrefsWindow;
use crate::theme::{self, StyledExt};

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
            note("Agents may not attach to this window now: graft mcp is refused with a message that names this switch.", tk::ColorRole::Warn)
        } else if attached.is_empty() {
            note("No agent is attached now. Once your agent starts Graft's server, it shows here and in the status bar.", tk::ColorRole::Muted)
        } else {
            let names: Vec<String> = attached.iter().map(|a| a.label()).collect();
            note(format!("Connected: {}", names.join(", ")), tk::ColorRole::Ok)
        };
        let toggle = switch("prefs-agents-allow", allowed, "Allow agents to attach to this window").on_click(cx.listener(move |this, _, _, cx| this.set_agents_allowed(!allowed, cx)));
        let env_note = (!setup.env.is_empty()).then(|| note("This window runs with its own data folder (GRAFT_DATA_DIR), so every configuration passes it on.", tk::ColorRole::Faint));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading(
                "Agents (MCP)",
                "AI agents such as Claude Code and Codex can search nodes, build and edit your graphs and run them through Graft's MCP server; their edits appear live in this window and share its undo history. Downloads, installs and runs with save nodes follow the Agent actions row under Approvals (Ask by default): the question shows here, and an agent can never answer it itself.",
            ))
            .child(group("Connection").child(status).child(toggle))
            .child(
                group("Command")
                    .child(note("Your agent starts this program over stdio. It attaches to this window while Graft is open, and otherwise runs Graft in the background.", tk::ColorRole::Faint))
                    .child(self.copy_block("prefs-copy-command", "Command", setup.command(), cx))
                    .children(env_note),
            )
            .child(
                group("Claude Code")
                    .child(self.copy_block("prefs-copy-claude", "Run in a terminal", setup.claude_command(), cx))
                    .child(self.copy_block("prefs-copy-claude-json", "Or add to .mcp.json in your project", setup.claude_json(), cx)),
            )
            .child(group("Codex").child(self.copy_block("prefs-copy-codex", "Add to ~/.codex/config.toml", setup.codex_toml(), cx)))
            .child(group("Other MCP clients (stdio)").child(self.copy_block("prefs-copy-generic", "mcpServers entry", setup.generic_json(), cx)))
    }

    fn set_agents_allowed(&mut self, allow: bool, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        engine.agents().set_allow_attach(allow);
        self.save_config(cx, if allow { "agents may attach" } else { "agents may not attach (any attached agent was disconnected)" }, |doc| {
            super::store::set(doc, "agents", "allow_attach", toml_edit::value(allow));
        });
    }
}
