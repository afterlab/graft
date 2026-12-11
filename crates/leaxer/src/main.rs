//! `leaxer`: the GUI by default; `run`, `validate`, `mcp` and tool subcommands share one core.

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "leaxer", version, about = "Local generative media node graphs")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run a graph headless (or in the running app with --attach).
    Run {
        graph: PathBuf,
        /// Interface input override: name=value.
        #[arg(long = "input")]
        inputs: Vec<String>,
        /// Constant override: node:port=<json>.
        #[arg(long = "set")]
        sets: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        targets: Vec<String>,
        #[arg(long, default_value_t = 1)]
        count: u32,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "use")]
        cache: String,
        /// JSON-lines events on stdout.
        #[arg(long)]
        json: bool,
        #[arg(long, conflicts_with = "headless")]
        attach: bool,
        #[arg(long)]
        headless: bool,
        /// Grant consent for this run: <kind>[=<subject>], kind = download | install_plugin |
        /// sync_environment | side_effect | load_unsafe_model (subject: sha256 or file name).
        #[arg(long = "approve", value_parser = parse_grant)]
        approve: Vec<leaxer_core::ApprovalGrant>,
    },
    /// Validate a graph and print diagnostics.
    Validate {
        graph: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// MCP server on stdio; attaches to the running app, else runs the core headless.
    Mcp {
        #[arg(long, conflicts_with = "headless")]
        attach_only: bool,
        #[arg(long)]
        headless: bool,
    },
    /// Node catalog.
    Nodes {
        #[command(subcommand)]
        cmd: NodesCmd,
    },
    /// Model registry.
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Python environments.
    Env {
        #[command(subcommand)]
        cmd: EnvCmd,
    },
    /// Graph file tools.
    Graph {
        #[command(subcommand)]
        cmd: GraphCmd,
    },
}

#[derive(Subcommand)]
enum NodesCmd {
    List {
        #[arg(long)]
        json: bool,
    },
    Describe { ty: String },
}

#[derive(Subcommand)]
enum ModelsCmd {
    Scan,
    List {
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        json: bool,
    },
    Hash { file: PathBuf },
}

#[derive(Subcommand)]
enum EnvCmd {
    Status,
    Sync { plugin: Option<String> },
}

#[derive(Subcommand)]
enum GraphCmd {
    Migrate {
        input: PathBuf,
        #[arg(short)]
        o: Option<PathBuf>,
    },
    FromPng {
        png: PathBuf,
        #[arg(short)]
        o: PathBuf,
    },
}

fn parse_grant(s: &str) -> Result<leaxer_core::ApprovalGrant, String> {
    s.parse()
}

/// Exit codes: 0 success, 1 run failed, 2 validation errors, 3 cancelled, 4 usage error.
fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        None => {
            // mcp lane (M3): build LocalEngine + IpcServer here and pass Some(engine).
            leaxer_ui::run(None);
            Ok(())
        }
        Some(_) => anyhow::bail!("this subcommand is not implemented yet (mcp lane)"),
    }
}
