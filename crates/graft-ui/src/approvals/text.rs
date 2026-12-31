//! The words of an approval dialog: what is asked, who asks, what could go wrong.

use graft_core::{ApprovalKind, ApprovalRequest};
use graft_graph::Origin;

pub struct ApprovalText {
    pub title: String,
    /// The exact action, one fact per line.
    pub lines: Vec<(&'static str, String)>,
    /// The risk in one sentence.
    pub risk: &'static str,
    pub approve_label: &'static str,
    /// A page to open before deciding (a model's licence and terms).
    pub link: Option<String>,
}

/// Who raised the request, as the dialog names it.
pub fn requester(origin: &Origin) -> String {
    match origin {
        Origin::Ui => "this app".to_owned(),
        Origin::Mcp { client } if client == graft_core::ASSISTANT => client.clone(),
        Origin::Mcp { client } => format!("the MCP client \"{client}\""),
        Origin::Cli => "the command line".to_owned(),
        Origin::Undo | Origin::Redo | Origin::System => "the engine".to_owned(),
    }
}

pub fn describe(req: &ApprovalRequest) -> ApprovalText {
    let mut lines = match req.origin {
        Origin::Ui => Vec::new(),
        _ => vec![("Asked by", requester(&req.origin))],
    };
    let mut link = None;
    let (title, risk, approve_label) = match &req.kind {
        ApprovalKind::Download {
            url_or_repo,
            bytes,
            license,
            link: page,
            gated,
        } => {
            lines.push(("Download", url_or_repo.clone()));
            if let Some(b) = bytes {
                // Decimal units, as the request's summary and the Models panel write them.
                lines.push(("Size", graft_types::fs_util::size_label(*b)));
            }
            if let Some(l) = license {
                lines.push(("Licence", l.clone()));
            }
            if let Some(p) = page {
                lines.push(("Terms", p.clone()));
                link = Some(p.clone());
            }
            if *gated {
                lines.push(("Gated", "you must have accepted the terms on the source page; your Hugging Face token from the OS keychain is used".to_owned()));
            }
            (
                "Download files",
                "Files from the internet are written to this computer.",
                "Download",
            )
        }
        ApprovalKind::InstallPlugin { name } => {
            lines.push(("Install plugin", name.clone()));
            let unsafe_found: Vec<String> = req.details["plugins"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|p| p["unsafe_capabilities"].as_array().into_iter().flatten())
                .filter_map(|c| c.as_str().map(str::to_owned))
                .collect();
            for c in unsafe_found {
                lines.push(("Unsafe capability", c));
            }
            (
                "Install a plugin",
                "A plugin runs its own code with your permissions.",
                "Install",
            )
        }
        ApprovalKind::SyncEnvironment { env } => {
            lines.push(("Set up environment", env.clone()));
            (
                "Set up a Python environment",
                "Packages are downloaded and installed into a private environment.",
                "Set up",
            )
        }
        ApprovalKind::SideEffect { node, effect } => {
            lines.push(("Node", node.clone()));
            lines.push(("Effect", effect.clone()));
            (
                "Run a node with a side effect",
                "The node acts outside Graft (it can post, upload or send).",
                "Allow",
            )
        }
        ApprovalKind::AgentTool {
            agent,
            wants,
            detail,
        } => {
            lines.push(("Program", agent.clone()));
            lines.push(("Wants to", wants.clone()));
            lines.push(("Exactly", detail.clone()));
            (
                "Allow a step outside the workflow",
                "The program does this with your permissions on this computer.",
                "Allow once",
            )
        }
        ApprovalKind::AgentAccount { agent, notice } => {
            lines.push(("Program", agent.clone()));
            lines.push(("Where it goes", notice.clone()));
            (
                "Send your messages to this program",
                "What you write and the workflow leave this computer.",
                "Agree",
            )
        }
        ApprovalKind::RenameFile { from, to } => {
            lines.push(("File", from.clone()));
            lines.push(("New name", to.clone()));
            (
                "Rename a workflow file",
                "The file gets another name in its folder; Undo does not take that back.",
                "Rename",
            )
        }
        ApprovalKind::TrashModels { title, bytes } => {
            lines.push(("Models", title.clone()));
            lines.push(("Size", graft_types::fs_util::size_label(*bytes)));
            (
                "Move models to the trash",
                "Workflows that use them do not run until you restore them in the Model library.",
                "Move to trash",
            )
        }
    };
    // Of a download the lines above say all of it.
    if !matches!(req.kind, ApprovalKind::Download { .. }) {
        lines.push(("Summary", req.summary.clone()));
    }
    ApprovalText {
        title: title.to_owned(),
        lines,
        risk,
        approve_label,
        link,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_assistant_goes_by_its_plain_name() {
        let client = |name: &str| Origin::Mcp {
            client: name.to_owned(),
        };
        assert_eq!(requester(&client(graft_core::ASSISTANT)), "Graft Assistant");
        assert_eq!(requester(&client("codex")), "the MCP client \"codex\"");
    }
}
