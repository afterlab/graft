use super::*;

/// A side-effect approval for node type `drive.<key>` (each key is its own subject).
fn effect_request(key: &str) -> ApprovalRequest {
    ApprovalRequest {
        id: format!("drive-{}", &key[..4]),
        kind: ApprovalKind::SideEffect {
            node: format!("drive.{key}"),
            effect: "post".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        },
        summary: format!("drive.{key} has a side effect (post) and this run asks to perform it"),
        details: json!({}),
        origin: Origin::Cli,
    }
}

fn show(label: &str, d: &ApprovalDecision) {
    match d {
        ApprovalDecision::Approved { remember } => {
            say(format!("{label}: APPROVED (remember={remember})"))
        }
        ApprovalDecision::Denied { reason } => say(format!(
            "{label}: DENIED: {}",
            reason.clone().unwrap_or_default()
        )),
    }
}

pub async fn approvals() {
    let cfg = worker_config();
    let _ = std::fs::remove_file(cfg.data_dir.join("approvals.json"));
    let (sha_a, sha_b) = ("a".repeat(8), "b".repeat(8));
    let headless = start(cfg.clone(), true);
    let printer = print_events(&headless);

    say("--- headless engine, nothing remembered, no grants");
    show(
        "side_effect",
        &headless
            .request_approval(effect_request(&sha_a))
            .await
            .unwrap(),
    );

    say("--- the app engine asks; its user approves with \"remember\" (writes approvals.json)");
    let app = start(cfg.clone(), false);
    let asker = {
        let app = app.clone();
        let req = effect_request(&sha_a);
        tokio::spawn(async move { app.request_approval(req).await })
    };
    while app.pending_approvals().is_empty() {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    say(format!(
        "app queue: {:?}",
        app.pending_approvals()
            .iter()
            .map(|p| format!("{} {}", p.id, p.kind.tag()))
            .collect::<Vec<_>>()
    ));
    app.resolve_approval("drive-aaaa", ApprovalDecision::Approved { remember: true });
    show("app answer", &asker.await.unwrap().unwrap());
    say(format!(
        "approvals.json: {}",
        std::fs::read_to_string(cfg.data_dir.join("approvals.json"))
            .unwrap()
            .replace('\n', " ")
    ));
    app.shutdown().await;

    say("--- the headless engine again: the remembered entry is honoured, another node is not");
    show(
        "same node",
        &headless
            .request_approval(effect_request(&sha_a))
            .await
            .unwrap(),
    );
    show(
        "other node",
        &headless
            .request_approval(effect_request(&sha_b))
            .await
            .unwrap(),
    );

    say("--- CLI grants (RunRequest.approvals) and an MCP-origin grant for the other node");
    let grant = |origin: Origin| RunConsent {
        origin,
        grants: vec!["side_effect".parse().unwrap()],
    };
    let mut cli_req = effect_request(&sha_b);
    cli_req.origin = Origin::Cli;
    show(
        "CLI origin + --approve side_effect",
        &headless
            .request_approval_with(cli_req, Some(grant(Origin::Cli)))
            .await
            .unwrap(),
    );
    let mut mcp_req = effect_request(&sha_b);
    mcp_req.origin = Origin::Mcp {
        client: "drive-agent".into(),
    };
    show(
        "MCP origin carrying the same grant",
        &headless
            .request_approval_with(
                mcp_req,
                Some(grant(Origin::Mcp {
                    client: "drive-agent".into(),
                })),
            )
            .await
            .unwrap(),
    );
    let subject = RunConsent {
        origin: Origin::Cli,
        grants: vec![format!("side_effect=drive.{sha_a}:post").parse().unwrap()],
    };
    show(
        "CLI grant naming another node",
        &headless
            .request_approval_with(effect_request(&sha_b), Some(subject))
            .await
            .unwrap(),
    );

    say(
        "--- real runs of a side-effect node (graft.diag EffectWrite, requires_approval): your own runs perform it, an agent's run follows the agents row",
    );
    let fx = graph(
        3,
        "K7 effect",
        json!({"n_fx": {"type": format!("{DIAG}/EffectWrite"), "inputs": {"text": {"value": "drive"}}}}),
    );
    let doc = headless
        .open_document(DocSource::Json { graph: fx })
        .await
        .unwrap();
    let mut req = run_request(GraphSource::Doc { doc: doc.clone() }, Origin::Cli);
    req.targets = RunTargets::Nodes(vec!["n_fx".into()]);
    req.approvals = cli_grants();
    run_and_say(
        &headless,
        "CLI origin, no --approve side_effect",
        req.clone(),
    )
    .await;
    let mut mcp = req.clone();
    mcp.origin = Origin::Mcp {
        client: "drive-agent".into(),
    };
    mcp.approvals = vec!["side_effect".parse().unwrap()];
    say(format!(
        "MCP origin, agents row Ask (a side_effect grant in the request is ignored): {}",
        describe_run(headless.run(mcp.clone()).await)
    ));
    headless.set_approval_policy(ApprovalsSection {
        agent_actions: ApprovalMode::Allow,
        ..ApprovalsSection::default()
    });
    run_and_say(&headless, "MCP origin, agents row Allow", mcp).await;
    headless.set_approval_policy(ApprovalsSection::default());
    tokio::time::sleep(Duration::from_millis(300)).await;
    printer.abort();
    headless.shutdown().await;

    say(
        "--- an environment that is not built (the plugin set with the detect plugin has none here): the build needs approval",
    );
    let engine = start(config(false), true);
    for e in engine
        .environments()
        .iter()
        .filter(|e| e.state != graft_workers::EnvState::Ready)
    {
        say(format!(
            "environment {} state {:?}, plugins {:?}",
            e.id,
            e.state,
            e.plugins.iter().map(|p| p.name.clone()).collect::<Vec<_>>()
        ));
    }
    let doc = engine
        .open_document(DocSource::Json {
            graph: diag_graph(),
        })
        .await
        .unwrap();
    say(format!(
        "CLI origin, no grant: {}",
        describe_run(
            engine
                .run(run_request(
                    GraphSource::Doc { doc: doc.clone() },
                    Origin::Cli
                ))
                .await
        )
    ));
    let mut mcp = run_request(
        GraphSource::Doc { doc },
        Origin::Mcp {
            client: "drive-agent".into(),
        },
    );
    mcp.approvals = cli_grants();
    say(format!(
        "MCP origin with a sync_environment grant: {}",
        describe_run(engine.run(mcp).await)
    ));
    say(
        "(a CLI grant here would build the environment; the run scenario shows a worker run in a ready one)",
    );
    engine.shutdown().await;
    let _ = std::fs::remove_file(cfg.data_dir.join("approvals.json"));
    downloads_asked().await;
}

/// A model download clicked in the app (origin Ui, `asked`) needs no second question; one an agent
/// or the app asks for without the click still asks. The declared file points at a closed local port,
/// so nothing is downloaded either way.
async fn downloads_asked() {
    say("--- declared model downloads: the app's Download click is the consent");
    let mut cfg = worker_config();
    let plugin = cfg.data_dir.join("drive-plugins").join("drive.dl");
    std::fs::create_dir_all(&plugin).unwrap();
    let manifest = json!({
        "manifest_version": 1, "name": "drive.dl", "version": "0.1.0", "title": "Drive download", "license": "", "sdk": ">=0.1, <0.2",
        "requires": {}, "environment": null, "archs": [], "opaque_types": [], "nodes": [], "subgraph_nodes": [],
        "manifest_hash": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945", "code_hash": "",
        "models": [{"id": "tiny", "title": "Tiny file", "kind": "drive_tiny", "source": {"type": "url"},
                    "files": [{"path": "tiny.bin", "size": 10, "sha256": "0".repeat(64), "url": "https://127.0.0.1:9/tiny.bin"}]}]
    });
    std::fs::write(plugin.join("graft-plugin.json"), manifest.to_string()).unwrap();
    cfg.plugin_dirs.push(plugin.clone());
    let headless = start(cfg, true);
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = {
        let (rx, n) = (headless.subscribe(), requests.clone());
        tokio::spawn(async move {
            while let Ok(ev) = rx.recv().await {
                if let EngineEvent::ApprovalRequested { req } = ev {
                    n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    say(format!(
                        "event approval_requested {}: {}",
                        req.kind.tag(),
                        req.summary
                    ));
                }
            }
        })
    };
    for (label, origin, asked) in [
        ("Ui origin, asked (the Download click)", Origin::Ui, true),
        (
            "MCP origin, asked claimed",
            Origin::Mcp {
                client: "drive-agent".into(),
            },
            true,
        ),
        ("Ui origin, not asked", Origin::Ui, false),
    ] {
        let before = requests.load(std::sync::atomic::Ordering::SeqCst);
        let req = ModelDownloadRequest {
            plugin: "drive.dl".into(),
            model: Some("tiny".into()),
            origin,
            approvals: Vec::new(),
            asked,
        };
        let report = headless.download_models(req).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let error = report
            .outcomes
            .iter()
            .find_map(|o| o.error.as_ref().map(|e| e.message.clone()))
            .unwrap_or_default();
        say(format!(
            "{label}: approval requests {}; outcome: {error}",
            requests.load(std::sync::atomic::Ordering::SeqCst) - before
        ));
    }
    counter.abort();
    headless.shutdown().await;
    let _ = std::fs::remove_dir_all(plugin.parent().unwrap());
}

async fn run_and_say(engine: &LocalEngine, label: &str, req: RunRequest) {
    match engine.run(req).await {
        Ok(jobs) => {
            let snap = engine.wait_job(&jobs[0]).await.unwrap();
            say(format!("{label}: job {:?}", snap.status));
            summary(&snap);
        }
        Err(e) => say(format!("{label}: {}", describe_run(Err(e)))),
    }
}

fn describe_run(r: Result<Vec<graft_engine::JobId>>) -> String {
    match r {
        Ok(jobs) => format!("queued {jobs:?}"),
        Err(e) => format!(
            "refused: {e}{}",
            if let CoreError::Denied { reason } = &e {
                format!(" ({reason})")
            } else {
                String::new()
            }
        ),
    }
}
