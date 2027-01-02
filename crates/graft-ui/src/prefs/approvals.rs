//! The approvals: Ask or Allow per kind of request (plugin installs from git, model downloads, Python setup,
//! agent actions over MCP), and the remembered approvals, each with Forget.

use gpui_kit::*;
use graft_core::{ApprovalKindTag, ApprovalMode, ApprovalRow, ApprovalsSection};
use graft_tokens as tk;

use super::rows::{Row, choice};
use super::{PrefsWindow, store};
use crate::dialog::{self, Ask};

fn row_text(row: ApprovalRow) -> (&'static str, &'static str) {
    match row {
        ApprovalRow::InstallPlugin => (
            "Plugin installs from git",
            "Before a plugin is installed, updated or pinned.",
        ),
        ApprovalRow::Download => (
            "Model downloads",
            "Before a model that a plugin declares is downloaded.",
        ),
        ApprovalRow::SyncEnvironment => (
            "Python setup",
            "Before Python, PyTorch and packages are downloaded.",
        ),
        ApprovalRow::AgentActions => (
            "Agent actions",
            "Before anything an agent asks for over MCP, reading and deleting your assets too. Bringing in a model file always asks.",
        ),
    }
}

/// What a remembered approval was for, in words.
fn kind_text(kind: ApprovalKindTag) -> &'static str {
    match kind {
        ApprovalKindTag::Download => "Download",
        ApprovalKindTag::InstallPlugin => "Plugin install",
        ApprovalKindTag::SyncEnvironment => "Python setup",
        ApprovalKindTag::SideEffect => "Side effect",
        ApprovalKindTag::AgentTool => "Step of an agent",
        ApprovalKindTag::AgentAccount => "Messages to an agent",
        ApprovalKindTag::RenameFile => "Workflow rename",
        ApprovalKindTag::TrashModels => "Models to the trash",
        ApprovalKindTag::ImportModel => "Import of a model",
        ApprovalKindTag::AssetChange => "Change of an asset",
        ApprovalKindTag::AssetRead => "Reading assets",
        ApprovalKindTag::Runs => "Many runs",
        ApprovalKindTag::UserRuns => "Your runs",
        ApprovalKindTag::ResultRead => "Seeing results",
        ApprovalKindTag::InstallFromBundle => "Plugin out of a bundle",
        ApprovalKindTag::FileUse => "File for an agent",
    }
}

impl PrefsWindow {
    pub(super) fn approval_rows(&self, cx: &Context<Self>) -> Vec<Row> {
        let default = ApprovalsSection::default();
        let policy = self
            .engine(cx)
            .map(|e| e.approval_policy())
            .unwrap_or_default();
        let row = |r: ApprovalRow| {
            let ((title, about), mode) = (row_text(r), policy.get(r));
            self.row(r.key(), title, about, cx)
                .words("approval permission ask allow security")
                .dropdown(
                    vec![
                        choice("Ask", mode == ApprovalMode::Ask),
                        choice("Allow", mode == ApprovalMode::Allow),
                    ],
                    move |this, i, cx| {
                        this.set_mode(
                            r,
                            if i == 0 {
                                ApprovalMode::Ask
                            } else {
                                ApprovalMode::Allow
                            },
                            cx,
                        )
                    },
                )
                .reset(mode != default.get(r), move |this, _, cx| {
                    this.set_mode(r, ApprovalsSection::default().get(r), cx)
                })
        };
        ApprovalRow::ALL.into_iter().map(row).collect()
    }

    pub(super) fn remembered_rows(&self, cx: &Context<Self>) -> Vec<Row> {
        let Some(list) = self.remembered.as_ref().filter(|l| !l.is_empty()) else {
            return vec![
                self.row(
                    "remembered",
                    "None yet",
                    "What you allow with \"remember\" is listed here, and can be forgotten.",
                    cx,
                )
                .words("approval permission forget"),
            ];
        };
        let row = |item: &graft_core::RememberedApproval| {
            let (kind, hash, summary) =
                (item.kind, item.subject_hash.clone(), item.summary.clone());
            self.row(
                format!("remembered-{hash}"),
                item.summary.clone(),
                format!("{}, {}", kind_text(kind), item.decided_at),
                cx,
            )
            .words("remembered approval permission forget")
            .button("Forget…", true, move |this, window, cx| {
                this.ask_forget(kind, hash.clone(), summary.clone(), window, cx)
            })
        };
        list.iter().map(row).collect()
    }

    fn set_mode(&mut self, row: ApprovalRow, mode: ApprovalMode, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        let mut policy = engine.approval_policy();
        policy.set(row, mode);
        engine.set_approval_policy(policy);
        let text = match mode {
            ApprovalMode::Ask => "ask",
            ApprovalMode::Allow => "allow",
        };
        self.save_config(row.key(), cx, |doc| {
            store::set(doc, "approvals", row.key(), toml_edit::value(text))
        });
    }

    /// The remembered approvals live in a file: it is read off the UI thread when the window comes to the front
    /// and after a Forget, never while drawing.
    pub(super) fn load_remembered(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        crate::rt::call(
            cx,
            async move { engine.remembered_approvals() },
            |this, list, cx| {
                this.remembered = Some(list);
                cx.notify();
            },
        );
    }

    fn ask_forget(
        &mut self,
        kind: ApprovalKindTag,
        hash: String,
        summary: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ask = Ask::new("Forget this approval?", "Forget")
            .text(summary)
            .text("Graft asks again the next time.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| {
            view.update(cx, |this, cx| this.forget(kind, &hash, cx))
        });
    }

    fn forget(&mut self, kind: ApprovalKindTag, hash: &str, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else {
            return;
        };
        let (row, hash) = (format!("remembered-{hash}"), hash.to_owned());
        crate::rt::call(
            cx,
            async move { engine.forget_approval(kind, &hash) },
            move |this, done, cx| {
                if let Err(e) = done {
                    this.say(row, e.to_string(), tk::ColorRole::Error, cx);
                }
                this.load_remembered(cx);
            },
        );
    }
}
