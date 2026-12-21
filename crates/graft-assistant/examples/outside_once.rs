//! One task (`tasks/`) with the user's own Claude Code or Codex: a real session, the way the chat runs it.
//!
//! ```sh
//! GRAFT_DATA_DIR=<a data folder of its own> GRAFT_BIN=<the graft program> \
//!   cargo run -p graft-assistant --example outside_once -- claude|codex [--task 01]
//! ```
//!
//! The program starts `graft mcp --chat` to reach Graft's tools; as an example this program is not `graft`, so it hands that
//! over to the graft of the same build folder (or GRAFT_BIN). It says yes only to the notice of where messages go and to the download of Claude's adapter; every
//! other question (a command or a file of the program's own) is answered no and printed.

use graft_assistant::{Assistant, models::Choice, outside::Agent, tasks};
use graft_core::{ApprovalDecision, ApprovalKind, Config, LocalEngine};
use std::{path::PathBuf, time::Duration};

#[tokio::main]
async fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("mcp") {
        // Codex passes only a few variables to its tool servers: the graft beside the examples folder, else GRAFT_BIN.
        let beside = std::env::current_exe()
            .ok()
            .and_then(|e| Some(e.parent()?.parent()?.join("graft")));
        let graft = std::env::var_os("GRAFT_BIN")
            .map(PathBuf::from)
            .or(beside)
            .ok_or("no graft")?;
        let status = std::process::Command::new(graft).args(&args).status();
        std::process::exit(status.map_err(|e| e.to_string())?.code().unwrap_or(1));
    }
    let agent = args
        .first()
        .and_then(|a| Agent::from_id(a))
        .ok_or("claude or codex?")?;
    let only = args
        .iter()
        .position(|a| a == "--task")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or("01".into());

    let here = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut config = Config::load(&here)?;
    let files = std::env::temp_dir().join(format!("graft-outside-{}", std::process::id()));
    tasks::put_models(&files).map_err(|e| e.to_string())?;
    config.models.roots =
        serde_json::from_value(serde_json::json!([{"path": files}])).map_err(|e| e.to_string())?;
    config.models.download_dir = Some(PathBuf::from(&files));
    let engine = LocalEngine::start(config, false).map_err(|e| e.to_string())?;
    engine.scan_models().await.map_err(|e| e.to_string())?;

    let watcher = engine.clone();
    tokio::spawn(async move {
        loop {
            for q in watcher.pending_approvals() {
                let yes = match &q.kind {
                    ApprovalKind::AgentAccount { .. } => true,
                    ApprovalKind::Download { url_or_repo, .. } => {
                        url_or_repo.starts_with("https://github.com/agentclientprotocol/claude-agent-acp/releases/download/")
                    }
                    _ => false,
                };
                println!(
                    "question: {} -> {}",
                    q.summary,
                    if yes { "yes" } else { "no" }
                );
                if !yes {
                    println!("    {}", serde_json::to_string(&q.kind).unwrap_or_default());
                }
                let decision = match yes {
                    true => ApprovalDecision::Approved { remember: false },
                    false => ApprovalDecision::Denied {
                        reason: Some("not in this test".into()),
                    },
                };
                watcher.resolve_approval(&q.id, decision);
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });

    let assistant = Assistant::new(engine.clone(), Choice::Outside(agent));
    for task in tasks::all().iter().filter(|t| t.id.starts_with(&only)) {
        let s = tasks::run(&engine, &assistant, task).await?;
        let first = s.first_word.map_or(f64::NAN, |d| d.as_secs_f64());
        println!(
            "{}: {} in {:.1}s (first word {:.1}s), {} calls, {} refused, {} unreadable, end {:?}",
            task.id,
            if s.solved.is_ok() {
                "solved"
            } else {
                "not solved"
            },
            s.took.as_secs_f64(),
            first,
            s.calls,
            s.refused,
            s.unreadable,
            s.end,
        );
        if let Err(why) = s.solved {
            println!("    {why}");
        }
    }
    engine.shutdown().await;
    let _ = std::fs::remove_dir_all(files);
    Ok(())
}
