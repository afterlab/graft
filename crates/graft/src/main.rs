//! `graft`: the GUI by default; `run`, `validate`, `mcp` and tool subcommands share one core.
//!
//! Exit codes: 0 success, 1 run failed, 2 validation errors, 3 cancelled, 4 usage error.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod assets_cmd;
mod batch;
mod cli;
mod console;
mod diag;
mod engine;
mod env_cmd;
mod exit;
mod graph_io;
mod gui;
mod install;
mod json_out;
mod logfile;
mod mcp_cmd;
mod models_cmd;
mod plugin_cmd;
mod plugin_git_cmd;
mod run_cmd;
mod scaffold;
mod storage_cmd;
mod switch;
mod tools;
mod vars_cmd;

use clap::Parser;
use cli::{Cli, Command};
use exit::{CliError, CliResult};
use std::process::ExitCode;

fn main() -> ExitCode {
    // Installer and updater hooks first: such a run ends here.
    install::startup();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            console::attach();
            let code = if e.use_stderr() {
                exit::USAGE
            } else {
                exit::OK
            };
            let _ = e.print();
            return ExitCode::from(code);
        }
    };
    let Some(command) = cli.command else {
        // A typo of a subcommand must not open the app (and wait there): only files open it.
        if let Some(bad) = cli.files.iter().find(|f| !opens_in_app(f)) {
            console::attach();
            eprintln!("graft: unknown command or file: {}", bad.display());
            eprintln!(
                "commands: {} (`graft --help` says what each does)",
                <Cli as clap::CommandFactory>::command()
                    .get_subcommands()
                    .map(|c| c.get_name().to_owned())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            return ExitCode::from(exit::USAGE);
        }
        let result = gui::start(cli.files);
        if let Err(e) = &result {
            // The app has no terminal on Windows: say it where the user looks.
            tracing::error!(target: "graft", "{}", e.message);
            console::alert(&e.message);
        }
        return finish(result);
    };
    console::attach();
    quiet_broken_pipe();
    init_logging();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            return finish(Err(CliError::failed(format!(
                "cannot start the async runtime: {e}"
            ))));
        }
    };
    let result = runtime.block_on(dispatch(command));
    // Background tasks (event pumps, the MCP watcher) must not delay the exit.
    runtime.shutdown_background();
    finish(result)
}

/// `graft nodes list | head`: once the reader is gone, printing panics with a broken pipe. That is
/// the end of the output, not an error: exit quietly instead of printing the panic.
fn quiet_broken_pipe() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let text = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        if text.starts_with("failed printing to std") && text.contains("Broken pipe") {
            std::process::exit(i32::from(exit::OK));
        }
        default_hook(info);
    }));
}

/// What `graft <path>` may open in the app: an existing file or folder (a workflow, a Graft PNG, a
/// bundle), or a workflow name that is not there yet (the app reports it).
fn opens_in_app(path: &std::path::Path) -> bool {
    path.exists() || graft_types::docfile::is_workflow_file(path)
}

/// `GRAFT_LOG`, else `default`.
pub(crate) fn log_filter(default: &str) -> tracing_subscriber::EnvFilter {
    tracing_subscriber::EnvFilter::try_from_env("GRAFT_LOG")
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default))
}

fn init_logging() {
    let filter = log_filter("warn");
    // stdout belongs to the command's output (JSON lines, MCP): logs go to stderr.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .try_init();
}

async fn dispatch(command: Command) -> CliResult {
    match command {
        Command::Run(args) => run_cmd::run(args).await,
        Command::Validate { graph, json } => tools::validate(graph, json).await,
        Command::Mcp { chat: true, .. } => mcp_cmd::chat().await,
        Command::Mcp {
            attach_only,
            headless,
            ..
        } => mcp_cmd::run(attach_only, headless).await,
        Command::Nodes { cmd } => tools::nodes(cmd).await,
        Command::Models { cmd } => tools::models(cmd).await,
        Command::Env { cmd } => tools::env(cmd).await,
        Command::Graph { cmd } => tools::graph(cmd).await,
        Command::Plugin { cmd } => plugin_cmd::run(cmd).await,
        Command::Vars { cmd } => vars_cmd::run(cmd),
        Command::Assets { cmd } => assets_cmd::run(cmd).await,
        Command::Storage { cmd } => storage_cmd::run(cmd).await,
    }
}

fn finish(result: CliResult) -> ExitCode {
    match result {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("graft: {}", e.message);
            ExitCode::from(e.code)
        }
    }
}
