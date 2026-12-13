//! Three crashes within 60 s disable an environment. `Disabled` then holds in the pool and in
//! `EnvManager` whatever happens to the environment meanwhile: a re-plan, its venv going missing,
//! a plugin update that makes it outdated, a rebuild that fails (downloads not approved) and one
//! that succeeds. Only `enable` lifts it. Uses a scratch copy of the core pack whose lock moves
//! `idna` to another version and back.

use crate::common::*;
use graft_workers::*;
use serde_json::json;
use std::time::Instant;

const PACKAGE: &str = "idna";
const LOCKED: &str = "3.22";
const UPDATED: &str = "3.20";

pub async fn scenario() -> anyhow::Result<()> {
    let core = ScratchCore::new("w3-crash-loop", PACKAGE, LOCKED)?;
    let plugins = core.plugins();
    let (pool, env) = pool_with(config(&data_dir()), &plugins);
    let printer = print_env_events(&pool.envs);
    let state = |label: &str| {
        say(format!(
            "   {label}: EnvManager state {:?}",
            pool.envs.info(&env).map(|i| i.state)
        ))
    };

    say("1. three tasks crash their worker");
    for round in 1..=4u64 {
        let t = Instant::now();
        match pool.ensure(&env).await {
            Ok(handle) => {
                say(format!(
                    "round {round}: worker pid {} after {:.1} s",
                    handle.pid(),
                    t.elapsed().as_secs_f64()
                ));
                run(
                    &handle,
                    exec(
                        round,
                        "Crash",
                        &[
                            ("mode", "String", json!("exit")),
                            ("after_steps", "Int", json!(0)),
                        ],
                    ),
                )
                .await?;
            }
            Err(e) => say(format!("round {round}: ensure refused: {e}")),
        }
    }
    say(format!(
        "   workers(): {:?}",
        pool.workers()
            .iter()
            .map(|w| w.state.to_string())
            .collect::<Vec<_>>()
    ));
    state("after the third crash");

    say("2. re-plan with unchanged inputs");
    replan(&pool, &plugins, &env);

    let venv = pool.envs.info(&env).expect("planned").dir.join(".venv");
    let hidden = venv.with_file_name(".venv-hidden");
    say("3. the venv goes missing (moved aside); re-plan, then put it back");
    std::fs::rename(&venv, &hidden)?;
    replan(&pool, &plugins, &env);
    std::fs::rename(&hidden, &venv)?;

    say(format!(
        "4. the plugin is updated after the crash loop: its lock moves {PACKAGE} {LOCKED} -> {UPDATED}; re-plan"
    ));
    core.pin(UPDATED)?;
    replan(&pool, &plugins, &env);
    refused(&pool, &env).await;

    say("5. sync_env rebuilds the environment, downloads not approved");
    match pool.sync_env(&env).await {
        Ok(info) => say(format!("   sync_env: Ok, state={:?}", info.state)),
        Err(e) => say(format!("   sync_env: Err({e})")),
    }
    state("after the failed rebuild");
    refused(&pool, &env).await;

    say("6. the update is rolled back; re-plan, sync_env (the environment on disk matches again)");
    core.restore()?;
    replan(&pool, &plugins, &env);
    let info = pool.sync_env(&env).await?;
    say(format!(
        "   sync_env: Ok, state={:?} lock_hash={}",
        info.state,
        short(&info.lock_hash)
    ));

    say("7. the user re-enables the environment");
    pool.enable(&env);
    state("after enable");
    let handle = pool.ensure(&env).await?;
    run(
        &handle,
        exec(10, "Echo", &[("value", "String", json!("enabled again"))]),
    )
    .await?;
    pool.shutdown().await;
    printer.abort();
    Ok(())
}

async fn refused(pool: &WorkerPool, env: &EnvId) {
    match pool.ensure(env).await {
        Ok(handle) => say(format!(
            "   WorkerPool::ensure: started pid {} (expected a refusal)",
            handle.pid()
        )),
        Err(e) => say(format!("   WorkerPool::ensure: refused: {e}")),
    }
}
