//! The questions about an outside program in the assistant's chat: nothing but the user's own answer counts.

use super::*;
use crate::{ApprovalKind, ApprovalMode, ApprovalRow, Config};
use graft_graph::Origin;
use std::{path::Path, sync::Arc};

fn engine(dir: &Path, headless: bool) -> Arc<LocalEngine> {
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, headless).unwrap();
    let mut policy = engine.approval_policy();
    for row in ApprovalRow::ALL {
        policy.set(row, ApprovalMode::Allow);
    }
    engine.set_approval_policy(policy);
    engine
}

fn ask(kind: ApprovalKind) -> ApprovalRequest {
    ApprovalRequest {
        id: crate::util::short_id('a'),
        kind,
        summary: "a question".into(),
        details: serde_json::Value::Null,
        origin: Origin::Mcp {
            client: crate::ASSISTANT.into(),
        },
    }
}

fn tool() -> ApprovalKind {
    ApprovalKind::AgentTool {
        agent: "Codex".into(),
        wants: "run a command on this PC".into(),
        detail: "ls".into(),
    }
}

fn account() -> ApprovalKind {
    ApprovalKind::AgentAccount {
        agent: "Codex".into(),
        notice: "Your messages go there".into(),
    }
}

/// The answer, with the user's when a question came up.
async fn decide(engine: &Arc<LocalEngine>, kind: ApprovalKind) -> (bool, ApprovalDecision) {
    let req = ask(kind);
    let (asking, id) = (engine.clone(), req.id.clone());
    let answer = tokio::spawn(async move { asking.request_approval_with(req, None).await });
    let mut asked = false;
    while !answer.is_finished() {
        asked |= engine.resolve_approval(&id, ApprovalDecision::Approved { remember: true });
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    (asked, answer.await.unwrap().unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_user_allows_what_an_outside_program_does() {
    let dir = std::env::temp_dir().join(format!("graft-approve-{}", std::process::id()));
    let app = engine(&dir.join("app"), false);
    // Settings that allow everything do not answer, and a tool is asked again after "remember".
    assert!(decide(&app, tool()).await.0);
    assert!(decide(&app, tool()).await.0);
    // Where the words go is asked once.
    assert!(decide(&app, account()).await.0);
    let (asked, answer) = decide(&app, account()).await;
    assert!(!asked && matches!(answer, ApprovalDecision::Approved { .. }));
    assert!(app.remembers(&account()) && !app.remembers(&tool()));
    // Other questions follow the settings as before.
    let env = ApprovalKind::SyncEnvironment { env: "core".into() };
    assert!(!decide(&app, env).await.0);

    // Without the app there is no user to ask.
    let headless = engine(&dir.join("headless"), true);
    for kind in [tool(), account()] {
        let (_, answer) = decide(&headless, kind).await;
        assert!(matches!(answer, ApprovalDecision::Denied { .. }));
    }
    drop((app, headless));
    let _ = std::fs::remove_dir_all(&dir);
}
