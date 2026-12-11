//! A plugin's lock changes after its environment was built. Re-planning reports `Outdated` instead
//! of `Ready`, and the next worker start rebuilds the environment instead of reusing the stale one
//! (and its old lock hash). Uses a scratch copy of the core pack whose lock moves `idna` to another
//! version; the original lock is put back at the end and `sync_env` rebuilds again.

use crate::common::*;
use leaxer_workers::*;
use serde_json::json;
use std::path::Path;

const PACKAGE: &str = "idna";
const LOCKED: &str = "3.22";
const CHANGED: &str = "3.20";

pub async fn scenario(approve: bool) -> anyhow::Result<()> {
    let copy = scratch("w3-outdated").join("leaxer-core");
    let _ = std::fs::remove_dir_all(&copy);
    copy_dir(&repo_root().join("python/plugins/leaxer-core"), &copy)?;
    let lock_file = copy.join("uv.lock");
    let original = std::fs::read_to_string(&lock_file)?;
    let entry = format!("name = \"{PACKAGE}\"\nversion = \"{LOCKED}\"");
    anyhow::ensure!(original.contains(&entry), "the core lock no longer pins {PACKAGE} {LOCKED}");
    say(format!("scratch copy of leaxer.core (same plugin name, so the same environment id); its lock pins {PACKAGE} {LOCKED}"));

    let mut plugins = plugins();
    plugins[0] = load_manifest(&copy);
    let (pool, env) = pool_with(config(&data_dir()), &plugins);
    pool.envs.set_downloads_approved(approve);
    let mut events = pool.envs.subscribe();
    let printer = tokio::spawn(async move {
        while let Some(ev) = events.recv().await {
            match ev.line {
                Some(line) => say(format!("env {} uv | {line}", ev.env)),
                None => say(format!("env {} phase {}", ev.env, ev.phase)),
            }
        }
    });

    say("1. built environment, unchanged inputs: a worker start reuses it without running uv");
    start(&pool, &env, 1).await?;
    pool.stop(&env).await;

    say(format!("2. the plugin's lock changes: {PACKAGE} {LOCKED} -> {CHANGED}; re-plan"));
    std::fs::write(&lock_file, original.replace(&entry, &format!("name = \"{PACKAGE}\"\nversion = \"{CHANGED}\"")))?;
    replan(&pool, &plugins, &env);
    say("   next worker start (plan -> env_of -> WorkerPool::ensure): rebuild, not reuse");
    start(&pool, &env, 2).await?;
    replan(&pool, &plugins, &env);

    say("3. the original lock is restored while the worker runs; re-plan, then sync_env");
    std::fs::write(&lock_file, &original)?;
    replan(&pool, &plugins, &env);
    let info = pool.sync_env(&env).await?;
    say(format!("   sync_env: state={:?} lock_hash={} {PACKAGE} installed: {}", info.state, short(&info.lock_hash), installed(&info.dir, PACKAGE)));
    start(&pool, &env, 3).await?;
    pool.shutdown().await;
    printer.abort();
    Ok(())
}

fn replan(pool: &WorkerPool, plugins: &[(leaxer_types::PluginManifest, std::path::PathBuf)], env: &EnvId) {
    let info = pool.envs.plan(plugins).into_iter().find(|i| &i.id == env).expect("planned");
    say(format!("   plan: env {} state={:?} lock_hash={:?}", info.id, info.state, short(&info.lock_hash)));
}

async fn start(pool: &WorkerPool, env: &EnvId, task: u64) -> anyhow::Result<()> {
    let handle = pool.ensure(env).await?;
    let info = pool.envs.info(env).expect("env");
    say(format!("   worker pid {}: env state={:?} lock_hash={} {PACKAGE} installed: {}", handle.pid(), info.state, short(&info.lock_hash), installed(&info.dir, PACKAGE)));
    run(&handle, exec(task, "Echo", &[("value", "String", json!(format!("run {task}")))])).await?;
    Ok(())
}

fn short(hash: &str) -> &str {
    &hash[..hash.len().min(16)]
}

/// The version of a package in the environment's venv, from its `dist-info` folder name.
fn installed(env_dir: &Path, package: &str) -> String {
    let site = env_dir.join(".venv/lib/python3.13/site-packages");
    let prefix = format!("{package}-");
    std::fs::read_dir(site)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .find_map(|n| n.strip_prefix(&prefix).and_then(|v| v.strip_suffix(".dist-info")).map(str::to_string))
        .unwrap_or_else(|| "none".into())
}
