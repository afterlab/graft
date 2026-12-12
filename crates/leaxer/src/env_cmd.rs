//! `leaxer env status | sync`.

use crate::{
    cli::EnvCmd,
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
};

pub async fn run(cmd: EnvCmd) -> CliResult {
    let config = engine::load_config()?;
    match cmd {
        EnvCmd::Status => {
            let local = engine::local_only(config)?;
            for env in local.environments() {
                let plugins: Vec<String> = env.plugins.iter().map(|p| format!("{} {}", p.name, p.version)).collect();
                println!("{}\t{:?}\t{}\t{}", env.id.0, env.state, env.python_version, plugins.join(", "));
            }
            local.shutdown().await;
            Ok(exit::OK)
        }
        EnvCmd::Sync { plugin } => sync(config, plugin).await,
    }
}

/// Naming an environment on the command line is consent for what building it downloads. The engine
/// lock is taken (headless), so this never races the app's own environment builds.
async fn sync(config: leaxer_core::Config, plugin: Option<String>) -> CliResult {
    let session = engine::open(Mode::Headless, true, "leaxer env sync", config).await?;
    let local = session.local.clone().expect("headless start has a local engine");
    let envs = local.runtime().workers.envs.clone();
    let targets = match &plugin {
        Some(p) => vec![envs.env_of(p).ok_or_else(|| CliError::failed(format!("no environment plans plugin {p:?}")))?],
        None => local.environments().into_iter().map(|e| e.id).collect(),
    };
    envs.set_downloads_approved(true);
    let mut events = envs.subscribe();
    let progress = tokio::spawn(async move {
        while let Some(e) = events.recv().await {
            match e.line {
                Some(line) => eprintln!("[{}] {line}", e.env.0),
                None => eprintln!("[{}] {}", e.env.0, e.phase),
            }
        }
    });
    let mut code = exit::OK;
    for env in targets {
        match envs.ensure(&env).await {
            Ok(info) => println!("{}\t{:?}", info.id.0, info.state),
            Err(e) => {
                eprintln!("{}: {e}", env.0);
                code = exit::FAILED;
            }
        }
    }
    progress.abort();
    session.close().await;
    Ok(code)
}
