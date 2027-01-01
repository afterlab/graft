//! The questions about an outside program in the assistant's chat: nothing but the user's own answer counts.

use super::*;
use crate::{ApprovalKind, ApprovalMode, ApprovalRow, Config, EngineEvent};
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

/// An agent brings a model file in only when the user says so, each time: no setting answers, and no earlier answer.
#[tokio::test(flavor = "multi_thread")]
async fn an_agent_imports_a_model_only_when_the_user_says_so_each_time() {
    let dir = std::env::temp_dir().join(format!("graft-approve-import-{}", std::process::id()));
    let import = || ApprovalKind::ImportModel {
        from: "/a/one.safetensors".into(),
        to: "/models/one.safetensors".into(),
        bytes: 1,
        how: crate::ImportHow::Move,
        can_run_code: false,
    };
    let app = engine(&dir.join("app"), false);
    assert!(decide(&app, import()).await.0);
    assert!(decide(&app, import()).await.0);
    assert!(!app.remembers(&import()));
    let headless = engine(&dir.join("headless"), true);
    let (_, answer) = decide(&headless, import()).await;
    assert!(matches!(answer, ApprovalDecision::Denied { .. }));
    drop((app, headless));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Building the Sand3D environment (bpy, GPL-3.0) is always a question, whatever the settings allow or an answer remembered,
/// and the first-run setup leaves it out until a run asks for it.
#[tokio::test(flavor = "multi_thread")]
async fn an_environment_built_on_demand_is_always_asked_and_not_set_up_first() {
    let dir = std::env::temp_dir().join(format!("graft-on-demand-{}", std::process::id()));
    let app = engine(&dir.join("app"), false);
    let envs = app.environments();
    let Some(sand3d) = envs
        .iter()
        .find(|e| e.plugins.iter().any(|p| p.name == "graft.sand3d"))
    else {
        panic!("the checkout's packs are planned: {envs:?}");
    };
    let other = envs
        .iter()
        .find(|e| e.on_demand.is_none())
        .expect("graft.core's environment");
    assert_eq!(app.on_demand_envs(&sand3d.id.0), [sand3d.id.clone()]);
    assert_eq!(
        app.on_demand_envs(&format!("{}, {}", other.id, sand3d.id)),
        [sand3d.id.clone()]
    );
    assert!(app.on_demand_envs(&other.id.0).is_empty());

    let first = app.env_setup_plan().await;
    assert!(!first.envs.contains(&sand3d.id) && first.envs.contains(&other.id));
    let asked = app.env_setup_plan_with(vec![sand3d.id.clone()]).await;
    assert!(asked.envs.contains(&sand3d.id) && asked.envs.contains(&other.id));
    assert!(
        asked
            .warnings
            .iter()
            .any(|w| w.starts_with("graft.sand3d needs bpy 5.2.5 (") && w.contains("GPL-3.0"))
    );

    // Every setting allows everything here: the Sand3D environment is asked all the same, also after "remember", and so is
    // a question that names it beside another environment. The other environment follows the settings.
    let kind = |env: String| ApprovalKind::SyncEnvironment { env };
    assert!(decide(&app, kind(sand3d.id.0.clone())).await.0);
    assert!(decide(&app, kind(sand3d.id.0.clone())).await.0);
    assert!(
        decide(&app, kind(format!("{}, {}", other.id, sand3d.id)))
            .await
            .0
    );
    assert!(!decide(&app, kind(other.id.0.clone())).await.0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Stop can answer a question and give up the call that asked it before that call runs again: listeners still hear
/// that the question is over.
#[tokio::test(flavor = "multi_thread")]
async fn a_question_answered_and_then_given_up_is_still_told_to_be_over() {
    let dir = std::env::temp_dir().join(format!("graft-withdraw-{}", std::process::id()));
    let app = engine(&dir.join("app"), false);
    let events = app.stream();
    let kind = tool();
    let req = ask(kind);
    let id = req.id.clone();
    let mut asking = Box::pin(app.request_approval_with(req, None));
    tokio::select! {
        biased;
        _ = &mut asking => panic!("nobody answered"),
        () = tokio::task::yield_now() => {}
    }
    assert!(app.resolve_approval(&id, ApprovalDecision::Denied { reason: None }));
    drop(asking);
    let mut over = false;
    while let Ok(e) = events.try_recv() {
        over |= matches!(&e, EngineEvent::ApprovalResolved { id: told, .. } if *told == id);
    }
    assert!(over && app.pending_approvals().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
