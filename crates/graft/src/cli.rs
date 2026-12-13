//! The command line, as clap definitions. Behaviour lives in the command modules.

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "graft", version, about = "Local generative media node graphs", args_conflicts_with_subcommands = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
    /// Workflow files to open in the app (what a file manager passes for a .graft file).
    #[arg(value_name = "WORKFLOW")]
    pub files: Vec<PathBuf>,
}

#[derive(Subcommand)]
pub enum Command {
    /// Run a graph (or a Graft PNG) headless, or in the running app with --attach.
    Run(RunArgs),
    /// Validate a graph and print diagnostics.
    Validate {
        /// A graph file or a Graft PNG.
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
    /// Plugins: scaffold, install, list, update, remove, reload.
    Plugin {
        #[command(subcommand)]
        cmd: PluginCmd,
    },
}

#[derive(Args)]
pub struct RunArgs {
    /// A graph file or a Graft PNG (its embedded graph is restored).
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
    /// Grant consent for this run: sync_environment[=<environment>] builds a Python environment the run
    /// needs (or run `graft env sync` first). side_effect and load_unsafe_model are accepted and
    /// ignored: side-effect nodes run on your own runs, model files load without approval.
    #[arg(long = "approve", value_parser = parse_grant)]
    pub approve: Vec<Grant>,
}

impl RunArgs {
    /// The grants given with `--approve` (the retired `load_unsafe_model` left out).
    pub fn grants(&self) -> Vec<graft_core::ApprovalGrant> {
        self.approve.iter().filter_map(|g| g.0.clone()).collect()
    }
}

/// One `--approve` value. `load_unsafe_model` and `side_effect` from older scripts are accepted and
/// ignored; the kinds a run never asks for are refused with the command that does ask for them.
#[derive(Clone, Debug)]
pub struct Grant(pub Option<graft_core::ApprovalGrant>);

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
        /// Only model folders (ModelDir); --files for single files only.
        #[arg(long, conflicts_with = "files")]
        folders: bool,
        #[arg(long)]
        files: bool,
        #[arg(long)]
        json: bool,
    },
    /// SHA-256 of a model file, or the content hash of a model folder.
    Hash {
        file: PathBuf,
    },
    /// The models the installed plugins declare: size, source, licence, installed or not.
    Declared {
        #[arg(long)]
        json: bool,
    },
    /// Download a model a plugin declares (or every missing one of the plugin): resumable and
    /// hash-checked. Shows size, source and licence and asks first; --yes is the consent.
    Download {
        plugin: String,
        model: Option<String>,
        /// Consent without the prompt (size, source and licence are still printed).
        #[arg(long, short = 'y')]
        yes: bool,
        /// JSON-lines progress events on stdout.
        #[arg(long)]
        json: bool,
    },
    /// Stop a running download (what arrived is kept; the next download resumes it).
    Cancel { plugin: String, model: String },
    /// The Hugging Face token for gated models, kept in the OS keychain only.
    Token {
        #[command(subcommand)]
        cmd: TokenCmd,
    },
}

#[derive(Subcommand)]
pub enum TokenCmd {
    /// Read the token from stdin (one line) and store it in the OS keychain.
    Set,
    /// Remove the stored token.
    Clear,
    /// Whether a token is stored (it is never printed).
    Status,
}

#[derive(Subcommand)]
pub enum EnvCmd {
    Status,
    /// What a sync would download, with sizes and the disk check; downloads nothing.
    Plan,
    /// Build or update the Python environments (this command is the consent for their downloads):
    /// uv when none is found, the managed Python, PyTorch and the plugins' packages.
    Sync {
        plugin: Option<String>,
        /// Also print every line uv prints.
        #[arg(long, short)]
        verbose: bool,
    },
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
    /// Write a graph and every input file it names as a portable bundle (a .zip file or a new folder).
    Export {
        /// A graph file or a Graft PNG.
        graph: PathBuf,
        /// The .zip file to write, or the folder to create.
        out: PathBuf,
        /// Also put the source of every git plugin it uses into the bundle (opens offline).
        #[arg(long)]
        vendor_plugins: bool,
    },
    /// Open a bundle (a .zip is unpacked first) and print the path of its workflow document.
    Import {
        bundle: PathBuf,
        /// Unpack a .zip into this folder (default: a folder named after it, next to it).
        #[arg(long)]
        into: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
pub enum PluginCmd {
    /// Create a plugin folder with an example node, a README and a manifest, ready to run.
    New {
        /// Dotted lower-case plugin name, e.g. acme.hello.
        name: String,
        /// Create the folder inside this directory (default: the working directory).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Do not build the plugin's environment and manifest (this command is the consent for what building the environment downloads).
        #[arg(long)]
        no_build: bool,
    },
    /// Install a plugin from git (github.com/owner/repo[//dir][@version], owner/repo, any host/path, a
    /// URL, a local repository) or from a plugin folder. Shows repository, version and commit and asks.
    Add {
        source: String,
        /// For a plugin folder: link to it instead of copying, so edits show at the next reload.
        #[arg(long)]
        link: bool,
        /// latest (default), v1 / v1.2 (newest matching tag), a tag, a branch or a commit.
        #[arg(long)]
        version: Option<String>,
        /// Pin it (update leaves it alone).
        #[arg(long)]
        pin: bool,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// The tags and branches of a plugin's git repository.
    Versions {
        source: String,
        #[arg(long)]
        json: bool,
    },
    /// Pin an installed git plugin at a version (a tag, branch or commit); update leaves it there.
    Pin {
        name: String,
        version: String,
        #[arg(long, short)]
        yes: bool,
    },
    /// Install every plugin a workflow records that is missing or different, exactly as recorded.
    Sync {
        /// A graph file, a Graft PNG or a bundle folder's workflow.graft.
        workflow: PathBuf,
        #[arg(long, short)]
        yes: bool,
    },
    /// The installed plugins: name, version, source, environment, node count, errors.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Move a git plugin to the newest version its request allows (newest tag, or its branch's newest
    /// commit); copy a folder plugin again. Shows the new version and commit and asks.
    Update {
        name: String,
        /// Move it to this version instead (and unpin it).
        #[arg(long)]
        to: Option<String>,
        #[arg(long, short)]
        yes: bool,
    },
    /// Remove a plugin installed with `plugin add`.
    Remove { name: String },
    /// Delete the plugin versions in the store that no plugins.lock entry and no open document uses. Lists them with their size and asks.
    Gc {
        #[arg(long, short)]
        yes: bool,
    },
    /// Re-read the plugins: rebuild manifests whose code changed, update the running engine, restart changed workers.
    Reload {
        /// Only rebuild the manifests of these plugins.
        plugins: Vec<String>,
        /// Only re-read the manifests as they are.
        #[arg(long)]
        no_regenerate: bool,
        #[arg(long)]
        json: bool,
    },
}

fn parse_grant(s: &str) -> Result<Grant, String> {
    match s.split_once('=').map_or(s, |(kind, _)| kind) {
        "load_unsafe_model" => {
            eprintln!("note: --approve {s} is no longer needed: pickle model files load without approval");
            Ok(Grant(None))
        }
        "side_effect" => {
            eprintln!("note: --approve {s} is no longer needed: side-effect nodes run on your own runs");
            Ok(Grant(None))
        }
        "download" => Err("a run never downloads models: `graft models download <plugin>` does, after its question".into()),
        "install_plugin" => Err("a run never installs plugins: `graft plugin add <source>` or `graft plugin sync <workflow>` does".into()),
        "remove_plugin_versions" => Err("a run never removes plugin versions: `graft plugin gc` does".into()),
        _ => s.parse().map(|g| Grant(Some(g))),
    }
}
