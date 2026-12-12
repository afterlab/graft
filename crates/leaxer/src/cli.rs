//! The command line, as clap definitions. Behaviour lives in the command modules.

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "leaxer", version, about = "Local generative media node graphs")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand)]
pub enum Command {
    /// Run a graph (or a Leaxer PNG) headless, or in the running app with --attach.
    Run(RunArgs),
    /// Validate a graph and print diagnostics.
    Validate {
        /// A graph file or a Leaxer PNG.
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

#[derive(Args)]
pub struct RunArgs {
    /// A graph file or a Leaxer PNG (its embedded graph is restored).
    pub graph: PathBuf,
    /// Interface input override: name=value (the value is JSON when it parses, else text).
    #[arg(long = "input")]
    pub inputs: Vec<String>,
    /// Constant override: node:port=<json>.
    #[arg(long = "set")]
    pub sets: Vec<String>,
    /// Node ids to run, or `interface`; default every output node.
    #[arg(long, value_delimiter = ',')]
    pub targets: Vec<String>,
    #[arg(long, default_value_t = 1)]
    pub count: u32,
    /// Directory for the outputs (default: the configured outputs folder).
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Cache use: use | refresh | off.
    #[arg(long, default_value = "use")]
    pub cache: String,
    /// JSON-lines events on stdout.
    #[arg(long)]
    pub json: bool,
    /// Also report worker and engine log lines and worker state changes (stderr, or JSON lines with --json).
    #[arg(long)]
    pub logs: bool,
    /// Submit to the running app's queue; fail when none runs.
    #[arg(long, conflicts_with = "headless")]
    pub attach: bool,
    /// Never attach: run the core in this process.
    #[arg(long)]
    pub headless: bool,
    /// Grant consent for this run: <kind>[=<subject>], kind = download | install_plugin |
    /// sync_environment | side_effect | load_unsafe_model (subject: sha256 or file name).
    #[arg(long = "approve", value_parser = parse_grant)]
    pub approve: Vec<leaxer_core::ApprovalGrant>,
}

#[derive(Subcommand)]
pub enum NodesCmd {
    List {
        #[arg(long)]
        json: bool,
    },
    Describe {
        ty: String,
    },
}

#[derive(Subcommand)]
pub enum ModelsCmd {
    Scan,
    List {
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        json: bool,
    },
    Hash {
        file: PathBuf,
    },
}

#[derive(Subcommand)]
pub enum EnvCmd {
    Status,
    /// Build or update the Python environments (this command is the consent for their downloads).
    Sync { plugin: Option<String> },
}

#[derive(Subcommand)]
pub enum GraphCmd {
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
