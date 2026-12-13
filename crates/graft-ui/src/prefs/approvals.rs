//! Preferences > Approvals: Ask or Allow per kind of request (plugin installs from git, model downloads,
//! Python setup, agent actions over MCP), and the remembered approvals, each with Forget.

use gpui_kit::*;
use graft_core::{ApprovalKindTag, ApprovalMode, ApprovalRow};
use graft_tokens as tk;

use super::ui::{group, heading, note, segment, text_button};
use super::PrefsWindow;
use crate::theme::{self, StyledExt};

fn row_text(row: ApprovalRow) -> (&'static str, &'static str) {
    match row {
        ApprovalRow::InstallPlugin => ("Plugin installs from git", "Installing, updating, pinning or syncing a plugin from a git repository you chose."),
        ApprovalRow::Download => ("Model downloads", "Downloading models a plugin declares; the question shows size, source and licence."),
        ApprovalRow::SyncEnvironment => ("Python setup", "Building Python environments: Python, PyTorch and plugin packages."),
        ApprovalRow::AgentActions => ("Agent actions (MCP)", "Anything an agent asks for: downloads, installs, environment builds and runs with save nodes."),
    }
}

/// What a remembered approval was for, in words.
fn kind_text(kind: ApprovalKindTag) -> &'static str {
    match kind {
        ApprovalKindTag::Download => "Download",
        ApprovalKindTag::InstallPlugin => "Plugin install",
        ApprovalKindTag::RemovePluginVersions => "Remove plugin versions",
        ApprovalKindTag::SyncEnvironment => "Python setup",
        ApprovalKindTag::SideEffect => "Side effect",
    }
}

impl PrefsWindow {
    pub(super) fn approvals_page(&mut self, cx: &mut Context<Self>) -> Div {
        let engine = self.engine(cx);
        let policy = engine.as_ref().map(|e| e.approval_policy()).unwrap_or_default();
        let mut rows = group("When Graft asks");
        for (i, r) in ApprovalRow::ALL.into_iter().enumerate() {
            let (title, detail) = row_text(r);
            let mode = policy.get(r);
            let choice = |j: usize, label: &'static str, m: ApprovalMode| {
                segment(("prefs-approval", i * 2 + j), label, mode == m).on_click(cx.listener(move |this, _, _, cx| this.set_mode(r, m, cx)))
            };
            rows = rows.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(div().flex_1().min_w_0().flex().flex_col().child(div().type_role(tk::TypeRole::Ui).child(title)).child(note(detail, tk::ColorRole::Faint)))
                    .child(div().flex().gap(theme::px_space(tk::Space::Xxs)).child(choice(0, "Ask", ApprovalMode::Ask)).child(choice(1, "Allow", ApprovalMode::Allow))),
            );
        }
        rows = rows.child(note("Ask shows a question every time (unless a remembered approval below answers it). Allow approves at once. A request from an agent follows the Agent actions row, whatever its kind. Pickle model files never ask.", tk::ColorRole::Faint));
        let remembered = self.remembered.clone().unwrap_or_default();
        let mut list = group("Remembered approvals");
        if self.remembered.is_none() {
            list = list.child(note("Reading the remembered approvals…", tk::ColorRole::Muted));
        } else if remembered.is_empty() {
            list = list.child(note("Nothing is remembered yet. Approvals you mark Remember appear here.", tk::ColorRole::Muted));
        }
        for (ix, item) in remembered.iter().enumerate() {
            let (kind, hash) = (item.kind, item.subject_hash.clone());
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .child(div().overflow_hidden().text_ellipsis().whitespace_nowrap().child(item.summary.clone()))
                            .child(note(format!("{}, {}", kind_text(item.kind), item.decided_at), tk::ColorRole::Faint)),
                    )
                    .child(text_button(("prefs-forget", ix), "Forget", false, true).on_click(cx.listener(move |this, _, _, cx| this.forget(kind, &hash, cx)))),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Approvals", "Graft asks before it installs third-party code, downloads or builds anything, and before an agent does."))
            .child(rows)
            .child(list)
    }

    fn set_mode(&mut self, row: ApprovalRow, mode: ApprovalMode, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let mut policy = engine.approval_policy();
        policy.set(row, mode);
        engine.set_approval_policy(policy);
        let text = match mode {
            ApprovalMode::Ask => "ask",
            ApprovalMode::Allow => "allow",
        };
        let label = row_text(row).0;
        self.save_config(cx, &format!("{label}: {}", if mode == ApprovalMode::Ask { "Ask" } else { "Allow" }), |doc| {
            super::store::set(doc, "approvals", row.key(), toml_edit::value(text));
        });
    }

    /// The remembered approvals live in a file: it is read off the UI thread when the page opens and after
    /// a Forget, never while drawing.
    pub(super) fn load_remembered(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        crate::rt::call(cx, async move { engine.remembered_approvals() }, |this, list, cx| {
            this.remembered = Some(list);
            cx.notify();
        });
    }

    fn forget(&mut self, kind: ApprovalKindTag, hash: &str, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        let hash = hash.to_owned();
        crate::rt::call(cx, async move { engine.forget_approval(kind, &hash) }, |this, done, cx| {
            match done {
                Ok(_) => this.say("Forgotten: the next request of that kind asks again.", tk::ColorRole::Ok, cx),
                Err(e) => this.say(e.to_string(), tk::ColorRole::Error, cx),
            }
            this.load_remembered(cx);
        });
    }
}
