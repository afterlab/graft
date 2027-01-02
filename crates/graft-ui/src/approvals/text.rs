//! The words of an approval dialog: what is asked, who asks, what could go wrong.

use graft_core::{ApprovalKind, ApprovalRequest, AssetAction, ImportHow, RunsQuestion};
use graft_graph::Origin;

/// Said of a pickle file, which Graft does not open to look at it.
pub const CAN_RUN_CODE: &str = "A file of this kind can run code when it is loaded";

pub struct ApprovalText {
    pub title: String,
    /// The exact action, one fact per line.
    pub lines: Vec<(&'static str, String)>,
    /// What else there is to know, and no risk.
    pub note: Option<&'static str>,
    /// What needs care, a sentence each.
    pub risks: Vec<String>,
    pub approve_label: &'static str,
    /// A page to open before deciding (a model's licence and terms).
    pub link: Option<String>,
    /// "Remember" is offered: of a question that is asked every time nothing is kept.
    pub remember: bool,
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
        ApprovalKind::InstallFromBundle {
            name,
            bundle,
            source,
        } => {
            lines.push(("Install plugin", name.clone()));
            let plugin = &req.details["plugins"][0];
            for (label, key) in [("Version", "version"), ("Commit", "commit")] {
                let value = plugin[key].as_str().map(str::to_owned);
                lines.extend(value.map(|v| (label, v)));
            }
            lines.push(("Code from", format!("the bundle {bundle}")));
            lines.push(("Not reached", source.clone()));
            lines.extend(req.details["why"].as_str().map(|w| ("Why", w.to_owned())));
            lines.extend(unsafe_capabilities(&req.details));
            (
                "Install a plugin out of a bundle",
                "A plugin runs its own code with your permissions.",
                "Install from the bundle",
            )
        }
        ApprovalKind::InstallPlugin { name } => {
            lines.push(("Install plugin", name.clone()));
            lines.extend(unsafe_capabilities(&req.details));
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
        ApprovalKind::SideEffect {
            node,
            effect,
            sites,
            files,
            at_run,
        } => {
            lines.push(("Node", node.clone()));
            lines.push(("Effect", effect.clone()));
            lines.extend(sites.iter().map(|s| ("Goes to", s.clone())));
            lines.extend(files.iter().map(|f| ("File", f.clone())));
            lines.extend(at_run.then(|| ("Remembered", ONLY_THE_RUN.to_owned())));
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
        ApprovalKind::ImportModel {
            from,
            to,
            bytes,
            how,
            ..
        } => {
            lines.push(("File", from.clone()));
            lines.push(("Goes to", to.clone()));
            lines.push(("Size", graft_types::fs_util::size_label(*bytes)));
            match how {
                ImportHow::Copy => (
                    "Copy a model into Graft's folders",
                    "The file also stays where it is.",
                    "Copy",
                ),
                ImportHow::Move => (
                    "Move a model into Graft's folders",
                    "The file leaves the place where it is now.",
                    "Move",
                ),
                ImportHow::Link => (
                    "Link a model into Graft's folders",
                    "The file stays where it is; without it the link leads nowhere.",
                    "Link",
                ),
            }
        }
        ApprovalKind::AssetChange {
            action,
            name,
            files,
            ..
        } => {
            lines.push(("Asset", format!("@{name}")));
            if !files.is_empty() {
                lines.push(("Files", files.join(", ")));
            }
            lines.extend(used_by(&req.details).map(|w| ("Used in", w)));
            asset_change(*action)
        }
        ApprovalKind::AssetRead {
            goes_to,
            name,
            files,
            ..
        } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            lines.push(("Goes to", to));
            match name {
                None => {
                    lines.push(("What", LISTED.into()));
                    (
                        "Let a program read your asset list",
                        "A yes lasts until the program disconnects or the chat is closed.",
                        "Allow",
                    )
                }
                Some(name) => {
                    lines.push(("Asset", format!("@{name}")));
                    lines.push(("Files", files.join(", ")));
                    lines.extend(shown(&req.details).into_iter().map(|w| ("Sends", w)));
                    (
                        "Let a program look at an asset",
                        "These pictures and texts leave this computer; the files themselves never do.",
                        "Allow",
                    )
                }
            }
        }
        ApprovalKind::Runs {
            action,
            count,
            workflow,
        } => {
            lines.push(("Workflow", workflow.clone()));
            lines.push((whose_runs(*action), count.to_string()));
            let (note, yes) = about_runs(*action);
            let title = match action {
                RunsQuestion::Start => "Start many runs",
                RunsQuestion::Cancel => "Cancel your runs",
                RunsQuestion::First => "Put other runs before yours",
                RunsQuestion::FreeMemory => "Free memory while your runs wait",
            };
            (title, note, yes)
        }
        ApprovalKind::ResultRead { goes_to, .. } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            lines.push(("Goes to", to));
            lines.push(("What", RESULTS.into()));
            (
                "Let a program see results it did not make",
                "What it looks at leaves this computer. A yes lasts until the chat is closed.",
                "Allow",
            )
        }
        ApprovalKind::FileUse {
            agent,
            goes_to,
            file,
        } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            lines.push(("Program", agent.clone()));
            lines.push(("File", file.clone()));
            lines.push(("Goes to", to));
            (
                "Let a program use a file",
                "What the workflow makes of it can leave this computer. A yes lasts until the chat is closed.",
                "Allow",
            )
        }
    };
    // Of these the lines above say all of it.
    let said = matches!(
        req.kind,
        ApprovalKind::Download { .. }
            | ApprovalKind::ImportModel { .. }
            | ApprovalKind::Runs { .. }
            | ApprovalKind::ResultRead { .. }
            | ApprovalKind::FileUse { .. }
            | ApprovalKind::InstallFromBundle { .. }
    );
    if !said {
        lines.push(("Summary", req.summary.clone()));
    }
    // A file that stays needs no care; one that leaves its place does, and one that can run code.
    let (note, risks) = match &req.kind {
        ApprovalKind::ImportModel {
            how, can_run_code, ..
        } => {
            let code = can_run_code.then(|| format!("{CAN_RUN_CODE}."));
            let (note, moved) = match how {
                ImportHow::Move => (None, Some(risk.to_owned())),
                ImportHow::Copy | ImportHow::Link => (Some(risk), None),
            };
            (note, moved.into_iter().chain(code).collect())
        }
        // Runs can be stopped, and freed memory fills again: nothing is lost.
        ApprovalKind::Runs {
            action: RunsQuestion::Start | RunsQuestion::First | RunsQuestion::FreeMemory,
            ..
        } => (Some(risk), Vec::new()),
        // What goes from an asset stays in its earlier version or waits in Deleted, and the list of them sends no picture.
        ApprovalKind::AssetChange { .. } | ApprovalKind::AssetRead { name: None, .. } => {
            (Some(risk), Vec::new())
        }
        ApprovalKind::InstallFromBundle { bundle, source, .. } => {
            (None, vec![from_bundle(bundle, source), risk.to_owned()])
        }
        _ => (None, vec![risk.to_owned()]),
    };
    ApprovalText {
        title: title.to_owned(),
        lines,
        note,
        risks,
        approve_label,
        link,
        remember: req.kind.keeps(true),
    }
}

/// Why a yes to something that goes out is not kept.
pub const ONLY_THE_RUN: &str = "No: where it goes is known only while it runs";

/// What the plugins of a question can do that deserves a look, a line each.
fn unsafe_capabilities(details: &serde_json::Value) -> Vec<(&'static str, String)> {
    let plugins = details["plugins"].as_array().into_iter().flatten();
    plugins
        .flat_map(|p| p["unsafe_capabilities"].as_array().into_iter().flatten())
        .filter_map(|c| Some(("Unsafe capability", c.as_str()?.to_owned())))
        .collect()
}

/// Who vouches for the code of a plugin that comes out of a bundle.
pub fn from_bundle(bundle: &str, source: &str) -> String {
    format!(
        "This code comes from the bundle {bundle}, not from {source}. Whoever made the bundle can have changed it."
    )
}

/// What a yes to results lets a program see.
pub const RESULTS: &str = "Pictures, films, sounds and texts, with their prompts and settings";

/// Whose runs the number in a question about runs counts.
pub fn whose_runs(action: RunsQuestion) -> &'static str {
    match action {
        RunsQuestion::Start => "New runs",
        _ => "Your runs",
    }
}

/// What to know before a yes about runs, and its button.
pub fn about_runs(action: RunsQuestion) -> (&'static str, &'static str) {
    match action {
        RunsQuestion::Start => (
            "They wait in the queue one after the other. You can stop them there.",
            "Start",
        ),
        RunsQuestion::Cancel => ("What they have saved so far stays.", "Cancel runs"),
        RunsQuestion::First => ("Yours stay in the queue and run after them.", "Put first"),
        RunsQuestion::FreeMemory => (
            "Your next run may start later, because its models are loaded again.",
            "Free memory",
        ),
    }
}

/// What a yes to the list lets a program read.
pub const LISTED: &str = "Names, types, tags and short descriptions";

/// Title, risk and button of a question about an asset.
pub fn asset_change(action: AssetAction) -> (&'static str, &'static str, &'static str) {
    match action {
        AssetAction::Delete => (
            "Delete an asset",
            "It waits 30 days in Deleted, in Assets, and can be brought back from there.",
            "Delete",
        ),
        AssetAction::RemoveFiles => (
            "Remove files from an asset",
            "The version before keeps them.",
            "Remove",
        ),
        AssetAction::ReplaceFiles => (
            "Replace files of an asset",
            "The version before keeps the old ones.",
            "Replace",
        ),
    }
}

/// Whether a yes takes something away: its button is the red one.
pub fn takes_away(kind: &ApprovalKind) -> bool {
    matches!(
        kind,
        ApprovalKind::TrashModels { .. }
            | ApprovalKind::Runs {
                action: RunsQuestion::Cancel,
                ..
            }
            | ApprovalKind::AssetChange {
                action: AssetAction::Delete | AssetAction::RemoveFiles,
                ..
            }
    )
}

/// The titles of the workflows that use the asset, in one line.
pub fn used_by(details: &serde_json::Value) -> Option<String> {
    let titles = details["used_by"].as_array().into_iter().flatten();
    let titles: Vec<&str> = titles.filter_map(|t| t.as_str()).collect();
    (!titles.is_empty()).then(|| titles.join(", "))
}

/// What would be sent of an asset, a line each: its pictures by label, each text in full.
pub fn shown(details: &serde_json::Value) -> Vec<String> {
    let files = details["files"].as_array().into_iter().flatten();
    let files: Vec<&str> = files.filter_map(|f| f["label"].as_str()).collect();
    let mut out = Vec::new();
    if !files.is_empty() {
        out.push(format!("Small pictures (512 pixels): {}", files.join(", ")));
    }
    for t in details["texts"].as_array().into_iter().flatten() {
        let of = |k: &str| t[k].as_str().unwrap_or_default();
        out.push(format!("{}: {}", of("label"), of("text")));
    }
    out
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

    /// What reassures is a plain note; a warning sign is for what needs care.
    #[test]
    fn what_reassures_about_assets_is_no_warning() {
        let told = |kind: serde_json::Value| {
            describe(&ApprovalRequest {
                id: "a1".into(),
                kind: serde_json::from_value(kind).expect("a kind"),
                summary: String::new(),
                details: serde_json::Value::Null,
                origin: Origin::Mcp {
                    client: "codex".into(),
                },
            })
        };
        let change = |action: &str| {
            told(serde_json::json!({
                "kind": "asset_change", "action": action, "name": "mira", "asset": "a1",
            }))
        };
        let list = told(serde_json::json!({"kind": "asset_read", "agent": "Codex"}));
        for text in [
            change("delete"),
            change("remove_files"),
            change("replace_files"),
            list,
        ] {
            assert!(
                text.note.is_some() && text.risks.is_empty(),
                "{}",
                text.title
            );
        }
        let one = told(serde_json::json!({"kind": "asset_read", "agent": "Codex", "name": "mira"}));
        assert!(!one.risks.is_empty(), "its pictures leave the PC");
    }
}
