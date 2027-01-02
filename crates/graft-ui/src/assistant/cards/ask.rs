//! What a question of the chat says: its title, the facts under it, the two buttons, and what is left behind once
//! it is answered. Pure, so the words are tested without a window.

use graft_core::{ApprovalKind, ApprovalRequest, AssetAction, ImportHow, RunsQuestion};
use graft_graph::{GraphDoc, Input};
use graft_types::NodeTypeRef;
use graft_types::fs_util::size_label;

use crate::approvals::text;
use crate::icons::Icon;

/// One question in the words of the chat.
#[derive(Debug, PartialEq)]
pub struct Asked {
    pub glyph: Icon,
    pub title: String,
    /// What is asked for, one fact per row.
    pub facts: Vec<(&'static str, String)>,
    /// One sentence of what could go wrong, or what to know first.
    pub note: Option<String>,
    /// A page with the terms, opened before deciding.
    pub page: Option<String>,
    pub yes: &'static str,
    pub no: &'static str,
    /// Left in the chat after the answer.
    pub allowed: String,
    pub refused: String,
    /// The user may ask Graft not to ask again (downloads only: the others are asked every time).
    pub remember: bool,
}

/// The question as the chat asks it. `doc` is the workflow on screen: a node that sends something out is looked up
/// in it, so the user is told where to.
pub fn asked(req: &ApprovalRequest, doc: Option<&GraphDoc>) -> Asked {
    match &req.kind {
        ApprovalKind::Download {
            url_or_repo,
            bytes,
            license,
            link,
            gated,
        } => {
            let what = download_name(&req.summary);
            let mut facts = Vec::new();
            if let Some(bytes) = bytes {
                facts.push(("Size", size_label(*bytes)));
            }
            facts.push(("From", host_of(url_or_repo)));
            if let Some(license) = license {
                facts.push(("Licence", license.clone()));
            }
            Asked {
                glyph: Icon::Models,
                title: match &what {
                    Some(what) => format!("Download {what}?"),
                    None => "Download files?".to_owned(),
                },
                facts,
                note: gated.then(|| {
                    "Its owner wants the terms accepted first. Graft uses your Hugging Face token from Preferences."
                        .to_owned()
                }),
                page: link.clone(),
                yes: "Download",
                no: "Not now",
                allowed: "You allowed the download".into(),
                refused: "You did not allow the download".into(),
                remember: true,
            }
        }
        ApprovalKind::SyncEnvironment { env } => Asked {
            glyph: Icon::Terminal,
            title: "Set up Graft's Python parts?".into(),
            facts: vec![("For", env.clone())],
            note: Some("The packages are downloaded into a private folder of Graft.".into()),
            page: None,
            yes: "Set up",
            no: "Not now",
            allowed: "You allowed the setup".into(),
            refused: "You did not allow the setup".into(),
            remember: false,
        },
        ApprovalKind::SideEffect {
            node,
            effect,
            sites,
            files,
            at_run,
        } => {
            let to = match sites.is_empty() {
                true => sends_to(doc, node),
                false => sites.clone(),
            };
            let title = match to.as_slice() {
                [] => "This run sends something out. Allow?".to_owned(),
                [one] => format!("This run sends something to {one}. Allow?"),
                many => format!("This run sends something to {}. Allow?", many.join(", ")),
            };
            let mut facts = vec![("Node", titles_of(doc, node))];
            match effect.as_str() {
                "" => {}
                "network" => facts.push(("What", "Sends over the network".to_owned())),
                other => facts.push(("What", crate::display::words(other))),
            }
            facts.extend(files.iter().map(|f| ("File", f.clone())));
            facts.extend(at_run.then(|| ("Remembered", text::ONLY_THE_RUN.to_owned())));
            Asked {
                glyph: Icon::Warning,
                title,
                facts,
                note: Some("A node that sends something out cannot be taken back.".into()),
                page: None,
                yes: "Allow once",
                no: "Not now",
                allowed: "You allowed the run to send".into(),
                refused: "You did not allow the run to send".into(),
                remember: false,
            }
        }
        ApprovalKind::InstallPlugin { name } => Asked {
            glyph: Icon::Plug,
            title: format!("Install {name}?"),
            facts: Vec::new(),
            note: Some("A plugin runs its own code with your permissions.".into()),
            page: None,
            yes: "Install",
            no: "Not now",
            allowed: "You allowed the install".into(),
            refused: "You did not allow the install".into(),
            remember: false,
        },
        ApprovalKind::InstallFromBundle {
            name,
            bundle,
            source,
        } => Asked {
            glyph: Icon::Warning,
            title: format!("{name} can only come out of the bundle {bundle}"),
            facts: vec![("Not reached", source.clone())],
            note: Some(format!(
                "{} A plugin runs its own code with your permissions.",
                text::from_bundle(bundle, source)
            )),
            page: None,
            yes: "Install from the bundle",
            no: "Not now",
            allowed: format!("You allowed {name} out of the bundle {bundle}"),
            refused: "You did not allow the install".into(),
            remember: false,
        },
        ApprovalKind::AgentTool {
            agent,
            wants,
            detail,
        } => Asked {
            glyph: Icon::Terminal,
            title: format!("{agent} wants to {wants}"),
            facts: vec![("Exactly", detail.clone())],
            note: Some("It does this with your permissions on this PC.".into()),
            page: None,
            yes: "Allow once",
            no: "Not now",
            allowed: format!("You allowed {agent} this once"),
            refused: format!("You did not allow {agent} this"),
            remember: false,
        },
        ApprovalKind::AgentAccount { agent, notice } => Asked {
            glyph: Icon::Chat,
            title: format!("Answer with {agent}?"),
            facts: Vec::new(),
            note: Some(notice.clone()),
            page: None,
            yes: "Agree",
            no: "Not now",
            allowed: format!("You agreed to send your messages to {agent}"),
            refused: "Nothing was sent".into(),
            remember: false,
        },
        ApprovalKind::RenameFile { from, to } => {
            let name = |p: &str| graft_types::docfile::stem(p).unwrap_or_else(|| p.to_owned());
            Asked {
                glyph: Icon::Edit,
                title: format!("Rename “{}” to “{}”?", name(from), name(to)),
                facts: vec![("File", from.clone()), ("New name", to.clone())],
                note: Some(
                    "The file gets another name in its folder; Undo does not take that back."
                        .into(),
                ),
                page: None,
                yes: "Rename",
                no: "Not now",
                allowed: format!("You allowed the rename to “{}”", name(to)),
                refused: "The file keeps its name".into(),
                remember: false,
            }
        }
        ApprovalKind::TrashModels { title, bytes } => Asked {
            glyph: Icon::Trash,
            title: format!("Move {title} to the trash?"),
            facts: vec![("Size", graft_types::fs_util::size_label(*bytes))],
            note: Some(
                "Workflows that use them do not run until you restore them in the Model library."
                    .into(),
            ),
            page: None,
            yes: "Move to trash",
            no: "Not now",
            allowed: format!("{title} went to the trash"),
            refused: "The models stay".into(),
            remember: false,
        },
        ApprovalKind::ImportModel {
            from,
            to,
            bytes,
            how,
            can_run_code,
        } => {
            let name = std::path::Path::new(from).file_name();
            let name = name.map_or(from.clone(), |n| n.to_string_lossy().into_owned());
            let (yes, done) = match how {
                ImportHow::Copy => ("Copy", "copying"),
                ImportHow::Move => ("Move", "moving"),
                ImportHow::Link => ("Link", "linking"),
            };
            Asked {
                glyph: Icon::Download,
                title: format!("{yes} {name} into Graft's model folders?"),
                facts: vec![
                    ("File", from.clone()),
                    ("Goes to", to.clone()),
                    ("Size", size_label(*bytes)),
                ],
                note: can_run_code.then(|| format!("{}.", text::CAN_RUN_CODE)),
                page: None,
                yes,
                no: "Not now",
                allowed: format!("You allowed {done} {name}"),
                refused: format!("{name} stays where it is"),
                remember: false,
            }
        }
        ApprovalKind::AssetChange {
            action,
            name,
            files,
            ..
        } => {
            let (_, note, yes) = text::asset_change(*action);
            let what = files.join(", ");
            let title = match action {
                AssetAction::Delete => format!("Delete @{name}?"),
                AssetAction::RemoveFiles => format!("Remove {what} from @{name}?"),
                AssetAction::ReplaceFiles => format!("Replace {what} of @{name}?"),
            };
            Asked {
                glyph: match action {
                    AssetAction::ReplaceFiles => Icon::Edit,
                    _ => Icon::Trash,
                },
                title,
                facts: text::used_by(&req.details)
                    .into_iter()
                    .map(|w| ("Used in", w))
                    .collect(),
                note: Some(note.into()),
                page: None,
                yes,
                no: "Not now",
                allowed: match action {
                    AssetAction::Delete => format!("You allowed deleting @{name}"),
                    AssetAction::RemoveFiles => format!("You allowed removing {what} from @{name}"),
                    AssetAction::ReplaceFiles => format!("You allowed replacing {what} of @{name}"),
                },
                refused: format!("@{name} stays as it is"),
                remember: false,
            }
        }
        ApprovalKind::AssetRead {
            agent,
            goes_to,
            name,
            ..
        } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            let (title, what, facts) = match name {
                None => (
                    format!("{agent} wants to read your asset list"),
                    "your asset list".to_owned(),
                    vec![
                        ("What", text::LISTED.to_owned()),
                        ("Not sent", "Pictures, sounds, texts and files".to_owned()),
                    ],
                ),
                Some(name) => (
                    format!("{agent} wants to look at @{name}"),
                    format!("@{name}"),
                    text::shown(&req.details)
                        .into_iter()
                        .map(|w| ("Sends", w))
                        .collect(),
                ),
            };
            Asked {
                glyph: Icon::Eye,
                title,
                facts,
                note: Some(format!("It goes to {to}. A yes lasts for this chat.")),
                page: None,
                yes: "Allow",
                no: "Not now",
                allowed: format!("You let {agent} read {what}"),
                refused: format!("{agent} did not get {what}"),
                remember: false,
            }
        }
        ApprovalKind::Runs {
            action,
            count,
            workflow,
        } => {
            let (note, yes) = text::about_runs(*action);
            let yours = match count {
                1 => "your run".to_owned(),
                n => format!("{n} of your runs"),
            };
            let (title, allowed, refused) = match action {
                RunsQuestion::Start => (
                    format!("Start {count} runs?"),
                    format!("You allowed {count} runs"),
                    "The runs were not started".to_owned(),
                ),
                RunsQuestion::Cancel => (
                    format!("Cancel {yours}?"),
                    format!("You allowed cancelling {yours}"),
                    "Your runs go on".to_owned(),
                ),
                RunsQuestion::First => (
                    format!("Put other runs before {yours}?"),
                    "You let other runs go first".to_owned(),
                    "Your runs keep their place".to_owned(),
                ),
                RunsQuestion::FreeMemory => (
                    "Free memory while your runs wait?".to_owned(),
                    "You allowed freeing memory".to_owned(),
                    "The memory stays as it is".to_owned(),
                ),
            };
            Asked {
                glyph: match action {
                    RunsQuestion::Cancel => Icon::Warning,
                    _ => Icon::Play,
                },
                title,
                facts: vec![
                    ("Workflow", workflow.clone()),
                    (text::whose_runs(*action), count.to_string()),
                ],
                note: Some(note.into()),
                page: None,
                yes,
                no: "Not now",
                allowed,
                refused,
                remember: false,
            }
        }
        ApprovalKind::ResultRead { agent, goes_to } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            Asked {
                glyph: Icon::Eye,
                title: format!("{agent} wants to see results it did not make"),
                facts: vec![("What", text::RESULTS.to_owned())],
                note: Some(format!("They go to {to}. A yes lasts for this chat.")),
                page: None,
                yes: "Allow",
                no: "Not now",
                allowed: format!("You let {agent} see your results"),
                refused: format!("{agent} did not get your results"),
                remember: false,
            }
        }
        ApprovalKind::FileUse {
            agent,
            goes_to,
            file,
        } => {
            let to = goes_to.clone().unwrap_or_else(|| "that program".into());
            Asked {
                glyph: Icon::Eye,
                title: format!("{agent} wants to use the file {file}"),
                facts: Vec::new(),
                note: Some(format!(
                    "What the workflow makes of it can go to {to}. A yes lasts for this chat."
                )),
                page: None,
                yes: "Allow",
                no: "Not now",
                allowed: format!("You let {agent} use {file}"),
                refused: format!("{agent} did not get {file}"),
                remember: false,
            }
        }
    }
}

/// "Download Z-Image Turbo (6.2 GB) from …" names what is downloaded.
fn download_name(summary: &str) -> Option<String> {
    let rest = summary.strip_prefix("Download ")?;
    let end = rest.find(" (").or_else(|| rest.find(" from "))?;
    let name = rest[..end].trim();
    (!name.is_empty()).then(|| name.to_owned())
}

/// The host of an address, or the repository as it stands.
pub fn host_of(address: &str) -> String {
    let rest = address.split_once("://").map_or(address, |(_, rest)| rest);
    let rest = rest.rsplit_once('@').map_or(rest, |(_, host)| host);
    let end = rest.find(['/', ':', '?', '#']).unwrap_or(rest.len());
    match address.contains("://") {
        true => rest[..end].to_owned(),
        false => address.to_owned(),
    }
}

/// "graft.core@0.1/HttpPost" as "HttpPost".
fn short_type(ty: &str) -> String {
    crate::display::words(ty.rsplit('/').next().unwrap_or(ty))
}

/// The titles the nodes of this type have in the workflow, else the name of the type.
fn titles_of(doc: Option<&GraphDoc>, ty: &str) -> String {
    let mut titles: Vec<String> = Vec::new();
    for scope in doc.iter().flat_map(|d| d.scopes()) {
        let nodes = doc.and_then(|d| d.scope_nodes(&scope)).into_iter();
        for node in nodes
            .flat_map(|n| n.values())
            .filter(|n| is_type(&n.ty, ty))
        {
            let title = node.title.clone().filter(|t| !t.trim().is_empty());
            let title = title.unwrap_or_else(|| short_type(ty));
            if !titles.contains(&title) {
                titles.push(title);
            }
        }
    }
    match titles.is_empty() {
        true => short_type(ty),
        false => titles.join(", "),
    }
}

fn is_type(node: &NodeTypeRef, ty: &str) -> bool {
    let name = ty.rsplit('/').next().unwrap_or(ty);
    match node {
        NodeTypeRef::Plugin { name: n, .. } => node.to_string() == ty || n == name,
        NodeTypeRef::Subgraph(_) => false,
    }
}

/// The hosts that the nodes of this type in the workflow are set to send to: the addresses written in their inputs.
pub fn sends_to(doc: Option<&GraphDoc>, ty: &str) -> Vec<String> {
    let Some(doc) = doc else { return Vec::new() };
    let mut hosts: Vec<String> = Vec::new();
    for scope in doc.scopes() {
        let nodes = doc.scope_nodes(&scope).into_iter().flat_map(|n| n.values());
        for node in nodes.filter(|n| is_type(&n.ty, ty)) {
            for input in node.inputs.values() {
                let Input::Const { value } = input else {
                    continue;
                };
                let Some(text) = value.as_str() else { continue };
                if text.contains("://") {
                    let host = host_of(text.trim());
                    if !host.is_empty() && !hosts.contains(&host) {
                        hosts.push(host);
                    }
                }
            }
        }
    }
    hosts
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_graph::Origin;
    use serde_json::json;

    fn request(kind: ApprovalKind, summary: &str) -> ApprovalRequest {
        ApprovalRequest {
            id: "a1".into(),
            kind,
            summary: summary.into(),
            details: serde_json::Value::Null,
            origin: Origin::Mcp {
                client: graft_core::ASSISTANT.into(),
            },
        }
    }

    #[test]
    fn a_download_names_what_it_is_how_large_and_from_where() {
        let kind = ApprovalKind::Download {
            url_or_repo: "huggingface.co/Tongyi-MAI/Z-Image-Turbo".into(),
            bytes: Some(6_200_000_000),
            license: Some("Apache-2.0".into()),
            link: Some("https://huggingface.co/Tongyi-MAI/Z-Image-Turbo".into()),
            gated: false,
        };
        let summary = "Download Z-Image Turbo (6.2 GB) from huggingface.co/x into /models";
        let asked = asked(&request(kind, summary), None);
        assert_eq!(asked.title, "Download Z-Image Turbo?");
        assert_eq!(
            asked.facts,
            [
                ("Size", "6.2 GB".to_owned()),
                ("From", "huggingface.co/Tongyi-MAI/Z-Image-Turbo".to_owned()),
                ("Licence", "Apache-2.0".to_owned())
            ]
        );
        assert_eq!((asked.yes, asked.no), ("Download", "Not now"));
        assert!(asked.page.is_some() && asked.remember);
    }

    #[test]
    fn a_program_of_another_vendor_is_asked_every_time() {
        let tool = ApprovalKind::AgentTool {
            agent: "Codex".into(),
            wants: "run a command on this PC".into(),
            detail: "ls -la".into(),
        };
        let asked = asked(&request(tool, ""), None);
        assert_eq!(asked.title, "Codex wants to run a command on this PC");
        assert_eq!(asked.facts, [("Exactly", "ls -la".to_owned())]);
        assert!(!asked.remember, "no tick for these, a yes is not kept");
        let account = ApprovalKind::AgentAccount {
            agent: "Claude Agent".into(),
            notice: "Your messages go to Anthropic under your Claude account".into(),
        };
        let asked = self::asked(&request(account, ""), None);
        assert_eq!(asked.yes, "Agree");
        assert!(asked.note.is_some_and(|n| n.contains("Anthropic")));
        assert!(!asked.remember);
    }

    #[test]
    fn a_file_for_a_program_is_named_in_full() {
        let kind = ApprovalKind::FileUse {
            agent: "Codex".into(),
            goes_to: Some("OpenAI".into()),
            file: "/work/private/a.png".into(),
        };
        let req = request(kind, "");
        let card = asked(&req, None);
        assert_eq!(
            card.title,
            "Codex wants to use the file /work/private/a.png"
        );
        assert!(card.note.is_some_and(|n| n.contains("OpenAI")));
        let dialog = crate::approvals::text::describe(&req);
        for line in [("File", "/work/private/a.png"), ("Goes to", "OpenAI")] {
            assert!(dialog.lines.contains(&(line.0, line.1.to_owned())));
        }
        assert!(!card.remember && !dialog.remember, "a yes is for the chat");
    }

    #[test]
    fn what_goes_out_says_where_to_and_with_which_files() {
        let ask = |at_run| {
            let kind = ApprovalKind::SideEffect {
                node: "graft.std@1.0/HttpRequest".into(),
                effect: "network".into(),
                sites: vec!["one.example".into(), "two.example".into()],
                files: vec!["/work/a.png".into()],
                at_run,
            };
            let req = request(kind, "");
            (asked(&req, None), crate::approvals::text::describe(&req))
        };
        let (card, dialog) = ask(false);
        assert_eq!(
            card.title,
            "This run sends something to one.example, two.example. Allow?"
        );
        let file = ("File", "/work/a.png".to_owned());
        assert!(card.facts.contains(&file) && dialog.lines.contains(&file));
        for site in ["one.example", "two.example"] {
            assert!(dialog.lines.contains(&("Goes to", site.to_owned())));
        }
        assert!(dialog.remember);
        // An address that only the run knows: said, and not to be remembered.
        let (card, dialog) = ask(true);
        let why = ("Remembered", text::ONLY_THE_RUN.to_owned());
        assert!(card.facts.contains(&why) && dialog.lines.contains(&why));
        assert!(!dialog.remember);
    }

    #[test]
    fn a_rename_names_the_file_and_its_new_name() {
        let kind = ApprovalKind::RenameFile {
            from: "/work/poster.graft".into(),
            to: "/work/Poster final.graft".into(),
        };
        let asked = self::asked(&request(kind, ""), None);
        assert_eq!(asked.title, "Rename “poster” to “Poster final”?");
        assert_eq!(
            asked.facts[1],
            ("New name", "/work/Poster final.graft".to_owned())
        );
        assert_eq!((asked.yes, asked.remember), ("Rename", false));
        assert!(asked.note.is_some_and(|n| n.contains("Undo does not")));
    }

    #[test]
    fn bringing_in_a_model_names_both_places_and_what_becomes_of_the_file() {
        let ask = |how, can_run_code| {
            let kind = ApprovalKind::ImportModel {
                from: "/downloads/4x.pth".into(),
                to: "/models/upscale_models/4x.pth".into(),
                bytes: 67_000_000,
                how,
                can_run_code,
            };
            let req = request(kind, "");
            let dialog = crate::approvals::text::describe(&req);
            (asked(&req, None), dialog)
        };
        for (how, yes) in [
            (ImportHow::Copy, "Copy"),
            (ImportHow::Move, "Move"),
            (ImportHow::Link, "Link"),
        ] {
            let (card, dialog) = ask(how, true);
            assert_eq!(
                card.title,
                format!("{yes} 4x.pth into Graft's model folders?")
            );
            assert_eq!((card.yes, dialog.approve_label), (yes, yes));
            assert!(!card.remember && !dialog.remember, "asked every time");
            assert!(dialog.lines.iter().all(|(name, _)| *name != "Summary"));
            let facts = [
                ("File", "/downloads/4x.pth"),
                ("Goes to", "/models/upscale_models/4x.pth"),
                ("Size", "67.0 MB"),
            ];
            for (name, what) in facts {
                let fact = (name, what.to_owned());
                assert!(card.facts.contains(&fact) && dialog.lines.contains(&fact));
            }
            let warned = |w: &str| w.contains("can run code");
            assert!(card.note.as_deref().is_some_and(warned));
            assert!(dialog.risks.iter().any(|w| warned(w)));
            // Only a move and the code need care: that the file stays is a plain note.
            let moves = how == ImportHow::Move;
            assert_eq!(dialog.risks.len(), 1 + usize::from(moves));
            assert_eq!(dialog.note.is_some(), !moves);
        }
        let (card, dialog) = ask(ImportHow::Move, false);
        assert!(card.note.is_none() && dialog.note.is_none());
        assert!(dialog.risks.len() == 1 && dialog.risks[0].contains("leaves the place"));
        let (_, dialog) = ask(ImportHow::Copy, false);
        assert_eq!(dialog.note, Some("The file also stays where it is."));
        assert!(dialog.risks.is_empty(), "{:?}", dialog.risks);
    }

    #[test]
    fn a_question_about_runs_says_whose_they_are_and_what_happens() {
        for (action, count, title, yes, whose) in [
            (
                RunsQuestion::Start,
                24,
                "Start 24 runs?",
                "Start",
                "New runs",
            ),
            (
                RunsQuestion::Cancel,
                1,
                "Cancel your run?",
                "Cancel runs",
                "Your runs",
            ),
            (
                RunsQuestion::First,
                3,
                "Put other runs before 3 of your runs?",
                "Put first",
                "Your runs",
            ),
            (
                RunsQuestion::FreeMemory,
                2,
                "Free memory while your runs wait?",
                "Free memory",
                "Your runs",
            ),
        ] {
            let kind = ApprovalKind::Runs {
                action,
                count,
                workflow: "Fox".into(),
            };
            let req = request(kind, "");
            let (card, dialog) = (asked(&req, None), crate::approvals::text::describe(&req));
            assert_eq!(card.title, title);
            assert_eq!((card.yes, dialog.approve_label), (yes, yes));
            for fact in [("Workflow", "Fox".to_owned()), (whose, count.to_string())] {
                assert!(card.facts.contains(&fact) && dialog.lines.contains(&fact));
            }
            assert!(!card.remember && !dialog.remember);
            // Only a cancelled run is gone: its button is the red one, and the dialog warns.
            let gone = action == RunsQuestion::Cancel;
            assert_eq!(crate::approvals::text::takes_away(&req.kind), gone);
            assert_eq!(
                (dialog.note.is_none(), dialog.risks.len()),
                (gone, gone.into())
            );
        }
    }

    #[test]
    fn a_question_about_code_of_a_bundle_names_the_bundle_and_the_repository() {
        let kind = ApprovalKind::InstallFromBundle {
            name: "known.plugin".into(),
            bundle: "nice".into(),
            source: "github.com/known/plugin".into(),
        };
        let req = ApprovalRequest {
            details: json!({"plugins": [{"version": "v1.0.0", "commit": "1234", "unsafe_capabilities": ["Network: a.py:1"]}], "why": "no network"}),
            ..request(kind, "")
        };
        let (card, dialog) = (asked(&req, None), crate::approvals::text::describe(&req));
        let says = "This code comes from the bundle nice, not from github.com/known/plugin";
        assert!(card.note.is_some_and(|n| n.contains(says)));
        assert!(dialog.risks[0].contains(says) && dialog.risks.len() == 2);
        for fact in [
            ("Code from", "the bundle nice"),
            ("Version", "v1.0.0"),
            ("Commit", "1234"),
            ("Why", "no network"),
            ("Unsafe capability", "Network: a.py:1"),
        ] {
            assert!(
                dialog.lines.contains(&(fact.0, fact.1.to_owned())),
                "{fact:?}"
            );
        }
        assert!(!card.remember && !dialog.remember, "asked every time");
    }

    #[test]
    fn a_question_about_results_says_where_they_go_and_for_how_long() {
        let kind = |goes_to: Option<&str>| ApprovalKind::ResultRead {
            agent: "Codex".into(),
            goes_to: goes_to.map(str::to_owned),
        };
        let req = request(kind(Some("OpenAI")), "");
        let (card, dialog) = (asked(&req, None), crate::approvals::text::describe(&req));
        assert_eq!(card.title, "Codex wants to see results it did not make");
        assert_eq!(
            card.note.as_deref(),
            Some("They go to OpenAI. A yes lasts for this chat.")
        );
        assert!(dialog.lines.contains(&("Goes to", "OpenAI".to_owned())));
        assert!(dialog.risks.len() == 1 && !card.remember && !dialog.remember);
        let unknown = asked(&request(kind(None), ""), None);
        assert!(unknown.note.unwrap().contains("that program"));
    }

    #[test]
    fn a_question_about_an_asset_shows_what_goes_and_where() {
        let read = |name: Option<&str>| ApprovalKind::AssetRead {
            agent: "Claude Agent".into(),
            goes_to: Some("Anthropic".into()),
            name: name.map(str::to_owned),
            files: vec!["face".into(), "story".into()],
        };
        let list = asked(&request(read(None), ""), None);
        assert_eq!(list.title, "Claude Agent wants to read your asset list");
        assert_eq!(list.facts[0].1, "Names, types, tags and short descriptions");
        let note = list.note.unwrap();
        assert_eq!(note, "It goes to Anthropic. A yes lasts for this chat.");
        assert!(!list.remember);
        let look = ApprovalRequest {
            details: json!({"files": [{"label": "face"}], "texts": [{"label": "story", "text": "She drives."}]}),
            ..request(read(Some("mira")), "")
        };
        let look = asked(&look, None);
        assert_eq!(look.title, "Claude Agent wants to look at @mira");
        let sends = ["Small pictures (512 pixels): face", "story: She drives."];
        assert!(look.facts.iter().map(|(_, w)| w).eq(sends));
    }

    #[test]
    fn deleting_an_asset_names_it_and_where_it_is_used() {
        let kind = ApprovalKind::AssetChange {
            action: AssetAction::Delete,
            name: "mira".into(),
            asset: "0123".into(),
            files: Vec::new(),
        };
        let req = ApprovalRequest {
            details: json!({"used_by": ["Film", "Poster"]}),
            ..request(kind, "")
        };
        assert!(
            crate::approvals::text::takes_away(&req.kind),
            "a red button"
        );
        let asked = asked(&req, None);
        assert_eq!(
            (asked.title.as_str(), asked.yes),
            ("Delete @mira?", "Delete")
        );
        assert_eq!(asked.facts, [("Used in", "Film, Poster".to_owned())]);
        assert!(asked.note.unwrap().contains("30 days"));
    }

    #[test]
    fn the_address_of_a_node_that_sends_is_read_from_the_workflow() {
        let graph = json!({
            "format": "graft.graph", "version": 1, "id": "g", "nodes": {
                "post": {"type": "graft.core@0.1/HttpPost", "title": "Send result", "inputs": {
                    "url": {"value": "https://user:pw@hooks.example.com:8443/in?x=1"},
                    "text": {"value": "no address"}}},
                "other": {"type": "graft.core@0.1/Sampler", "inputs": {
                    "note": {"value": "https://not-sent.example.org"}}},
            }
        });
        let doc: GraphDoc = serde_json::from_value(graph).expect("a workflow");
        assert_eq!(
            sends_to(Some(&doc), "graft.core@0.1/HttpPost"),
            ["hooks.example.com"]
        );
        let kind = ApprovalKind::SideEffect {
            node: "graft.core@0.1/HttpPost".into(),
            effect: "network".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        };
        let asked = asked(&request(kind.clone(), ""), Some(&doc));
        assert_eq!(
            asked.title,
            "This run sends something to hooks.example.com. Allow?"
        );
        assert_eq!(asked.yes, "Allow once");
        // In the words of the canvas, not in ids.
        let facts = [
            ("Node", "Send result".to_owned()),
            ("What", "Sends over the network".to_owned()),
        ];
        assert_eq!(asked.facts, facts);
        // Without the workflow it still says that something is sent.
        assert_eq!(
            self::asked(&request(kind, ""), None).title,
            "This run sends something out. Allow?"
        );
    }

    #[test]
    fn hosts() {
        assert_eq!(host_of("https://huggingface.co/a/b"), "huggingface.co");
        assert_eq!(host_of("http://localhost:8080/x"), "localhost");
        assert_eq!(host_of("huggingface.co/a/b"), "huggingface.co/a/b");
    }
}
