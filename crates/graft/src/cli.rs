//! The command line, as clap definitions. Behaviour lives in the command modules.

use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "graft",
    version,
    about = "Local generative media node graphs",
    args_conflicts_with_subcommands = true
)]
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
        /// Print the diagnostics as JSON.
        #[arg(long)]
        json: bool,
    },
    /// MCP server on stdio; attaches to the running app, else runs the core headless.
    Mcp {
        /// Fail when no Graft app is running instead of starting a headless core.
        #[arg(long, conflicts_with = "headless")]
        attach_only: bool,
        /// Never attach to the app: run the core in this process.
        #[arg(long)]
        headless: bool,
        /// The tools of the assistant's chat, for the program that answers in it. The app starts this.
        #[arg(long, hide = true, conflicts_with_all = ["attach_only", "headless"])]
        chat: bool,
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
    /// Variables the Variable node reads (Preferences > Variables); secret values stay in the keychain.
    Vars {
        #[command(subcommand)]
        cmd: VarsCmd,
    },
    /// Your assets: pictures, videos, sounds and texts kept under a name, which a prompt uses as @name.
    Assets {
        #[command(subcommand)]
        cmd: AssetsCmd,
    },
    /// The room Graft takes on the disk: temporary files (previews) and the disk cache, with their limits.
    Storage {
        #[command(subcommand)]
        cmd: StorageCmd,
    },
}

#[derive(Subcommand)]
pub enum AssetsCmd {
    /// List the assets, those used last first.
    List {
        /// Only those with these words in their name, tags, labels or description.
        query: Vec<String>,
        /// Only one type: character, place, object, style, picture, video, sound, text or other.
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        tag: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Everything about one asset: its files and where they are, and the workflows that use it.
    Show {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Make an asset of files. They are copied into the library.
    Add(AddAssetArgs),
    /// Change an asset. What its prompts and files were before stays in its versions.
    Edit(EditAssetArgs),
    /// Delete an asset, after asking. It waits 30 days in Deleted, in the app.
    Delete {
        name: String,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// Write assets with their files into one .assets.zip, for another computer.
    Export {
        #[arg(required = true)]
        names: Vec<String>,
        #[arg(long, short)]
        output: PathBuf,
        /// Earlier versions too, not only the newest.
        #[arg(long)]
        all_versions: bool,
    },
    /// Take the assets of an .assets.zip, or a Character card, into the library.
    Import { file: PathBuf },
}

#[derive(clap::Args)]
pub struct AddAssetArgs {
    #[arg(required = true)]
    pub files: Vec<PathBuf>,
    /// What prompts call it: mira for @mira.
    #[arg(long)]
    pub name: String,
    /// What each file shows (face, voice), in the order of the files; without it the file's name.
    #[arg(long)]
    pub label: Vec<String>,
    /// The type; without it Graft reads it off the files.
    #[arg(long)]
    pub kind: Option<String>,
    /// What a prompt says in its place ("a woman with a green raincoat").
    #[arg(long)]
    pub called: Option<String>,
    #[arg(long)]
    pub description: Option<String>,
    #[arg(long)]
    pub tag: Vec<String>,
    /// Leave the files where they are instead of copying them.
    #[arg(long)]
    pub link: bool,
}

#[derive(clap::Args)]
pub struct EditAssetArgs {
    pub name: String,
    #[arg(long)]
    pub rename: Option<String>,
    #[arg(long)]
    pub kind: Option<String>,
    #[arg(long)]
    pub called: Option<String>,
    #[arg(long)]
    pub description: Option<String>,
    /// The tags it has from now on; --tag "" for none.
    #[arg(long)]
    pub tag: Vec<String>,
    /// Add a file; one with the label of a file it has takes that one's place, after asking.
    #[arg(long, value_name = "FILE")]
    pub add: Vec<PathBuf>,
    /// The labels of the added files, in their order.
    #[arg(long)]
    pub label: Vec<String>,
    /// Remove the file with this label, after asking.
    #[arg(long, value_name = "LABEL")]
    pub remove: Vec<String>,
    /// Leave added files where they are instead of copying them.
    #[arg(long)]
    pub link: bool,
    /// Do not ask (the command line is the consent).
    #[arg(long, short)]
    pub yes: bool,
}

#[derive(Subcommand)]
pub enum StorageCmd {
    /// Sizes, limits, the free space, and whether the queue is paused for it. The limits are `[storage]` and
    /// `[cache] disk_gb` in the config file.
    Status {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Whether runs save a details file (`<file>.graft-manifest.json`: the workflow and the settings that made it) beside
    /// each output; `on` or `off` changes it from the next run on (`[outputs] details_file` in the config file). Off,
    /// Graft still knows what made each output.
    DetailsFiles { set: Option<OnOff> },
    /// Delete the temporary files nothing uses (old previews of the running Graft), or empty the disk cache, after
    /// asking. Saved outputs are never touched.
    Clear {
        what: ClearWhat,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OnOff {
    On,
    Off,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ClearWhat {
    Previews,
    Cache,
}

#[derive(Subcommand)]
pub enum VarsCmd {
    /// List the variables: plain values, and for secrets only their sites and whether a value is saved.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Set a plain variable to VALUE, or with --secret a secret whose value is read from standard input.
    Set {
        name: String,
        /// The value of a plain variable.
        #[arg(required_unless_present = "secret")]
        value: Option<String>,
        /// A secret: its value is read from standard input (one line; nothing typed keeps the saved one).
        #[arg(long, conflicts_with = "value")]
        secret: bool,
        /// A site the secret may be sent to (repeat for more): api.example.com.
        #[arg(long = "send-to", requires = "secret")]
        send_to: Vec<String>,
    },
    /// Remove a variable (and a secret's keychain entry).
    #[command(visible_aliases = ["clear", "delete"])]
    Remove { name: String },
}

#[derive(Args)]
pub struct RunArgs {
    /// A graph file or a Graft PNG (its embedded graph is restored).
    pub graph: PathBuf,
    /// Interface input override: name=value (the value is JSON when it parses, else text). Repeat for more.
    #[arg(long = "input", visible_alias = "inputs")]
    pub inputs: Vec<String>,
    /// Constant override: node:port=<json>. Repeat for more.
    #[arg(long = "set")]
    pub sets: Vec<String>,
    /// A node id to run, or `interface`; default every output node. Repeat for more, or separate them with commas.
    #[arg(long = "target", visible_alias = "targets", value_delimiter = ',')]
    pub targets: Vec<String>,
    /// How many runs to queue (1 to 9999). Random seeds change every run, increment seeds advance by one.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=graft_core::MAX_RUN_COUNT as i64))]
    pub count: u32,
    /// Directory for the outputs (default: the configured outputs folder). A save node with a folder of its own
    /// writes there; a relative one is inside this directory.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Run the graph once per file: a glob (`photos/**/*.png`), a comma-separated list of files and
    /// globs, or one .csv file read as rows (a header row; the column named like --each-input, else the
    /// first, holds the file; the other columns are --input name=value for that row). Each run's saved
    /// files are named after the input file's stem. A failed file is reported and the rest still run
    /// (exit 1 at the end).
    #[arg(long, conflicts_with = "watch")]
    pub each: Option<String>,
    /// Watch a folder and run the graph once for each file that appears in it (until Ctrl-C). Files
    /// already there are run only with --skip-existing.
    #[arg(long)]
    pub watch: Option<PathBuf>,
    /// The interface input that receives the file with --each or --watch (default: the graph's only
    /// Image, Video, Audio or File input).
    #[arg(long = "each-input")]
    pub each_input: Option<String>,
    /// With --each or --watch: skip a file whose outputs (`<stem>_NNNNN.*`) already exist where the run saves.
    #[arg(long = "skip-existing")]
    pub skip_existing: bool,
    /// Cache use: use | refresh | off.
    #[arg(long, default_value = "use", value_parser = ["use", "refresh", "off"])]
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
    /// needs (or run `graft env sync` first). Nothing else asks: nodes with side effects run on your own runs, and
    /// model files load without approval.
    #[arg(long = "approve", value_parser = parse_grant)]
    pub approve: Vec<Grant>,
}

impl RunArgs {
    /// The grants given with `--approve`.
    pub fn grants(&self) -> Vec<graft_core::ApprovalGrant> {
        self.approve.iter().map(|g| g.0.clone()).collect()
    }
}

/// One `--approve` value. The kinds a run never asks for are refused, with the command that does ask for them when
/// there is one.
#[derive(Clone, Debug)]
pub struct Grant(pub graft_core::ApprovalGrant);

#[derive(Subcommand)]
pub enum NodesCmd {
    /// Every node type: id, category and title.
    List {
        /// Print the full node specs as JSON.
        #[arg(long)]
        json: bool,
    },
    /// The inputs, outputs and options of one node type.
    Describe {
        /// A type id (graft.std@1.0/Seed) or a unique short id (Seed).
        ty: String,
    },
}

#[derive(Subcommand)]
pub enum ModelsCmd {
    /// Re-read the model folders now and update the model index.
    Scan,
    /// The indexed models: kind, architecture, size and path.
    List {
        /// Only models of this kind (checkpoint, vae, lora, controlnet, ...).
        #[arg(long)]
        kind: Option<String>,
        /// Only model folders (ModelDir).
        #[arg(long, conflicts_with = "files")]
        folders: bool,
        /// Only single model files.
        #[arg(long)]
        files: bool,
        /// Print the entries as JSON.
        #[arg(long)]
        json: bool,
    },
    /// SHA-256 of a model file, or the content hash of a model folder.
    Hash {
        /// A model file or a model folder.
        file: PathBuf,
    },
    /// The models the installed plugins declare: size, source, licence, installed or not.
    Declared {
        /// Print the declarations as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Download a model a plugin declares (or every missing one of the plugin): resumable and
    /// hash-checked. Shows size, source and licence and asks first; --yes is the consent.
    Download {
        /// The plugin that declares the model.
        plugin: String,
        /// The declared model's name (default: every missing model of the plugin).
        model: Option<String>,
        /// Consent without the prompt (size, source and licence are still printed).
        #[arg(long, short = 'y')]
        yes: bool,
        /// JSON-lines progress events on stdout.
        #[arg(long)]
        json: bool,
    },
    /// Stop a download running in the Graft app (what arrived is kept; the next download resumes it).
    /// Needs the running app: a `graft models download` in a terminal stops with Ctrl+C.
    Cancel {
        /// The plugin that declares the model.
        plugin: String,
        /// The declared model's name.
        model: String,
    },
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
    #[command(visible_aliases = ["clear", "delete"])]
    Remove,
    /// Whether a token is stored (it is never printed).
    Status,
}

#[derive(Subcommand)]
pub enum EnvCmd {
    /// Each Python environment: id, state, plugins and interpreter path.
    Status {
        /// Print the environments, and the plugins that are turned off, as JSON.
        #[arg(long)]
        json: bool,
    },
    /// What a sync would download, with sizes and the disk check; downloads nothing.
    Plan {
        /// Print the plan as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Build or update the Python environments (this command is the consent for their downloads):
    /// uv when none is found, the managed Python, PyTorch and the plugins' packages.
    Sync {
        /// Only the environment of this plugin (default: every environment but those built on demand, which only a
        /// workflow that uses them or their plugin's name here builds).
        plugin: Option<String>,
        /// Also print every line uv prints.
        #[arg(long, short)]
        verbose: bool,
        /// Do not ask before building an environment that is built on demand (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// Delete environments nothing uses any more, from an earlier version of Graft or another set of plugins: lists
    /// them with their size, then asks. Going back to the older version builds its environment again.
    Gc {
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
}

#[derive(Subcommand)]
pub enum GraphCmd {
    /// Write a graph with the names and versions its nodes have in the installed plugins.
    Migrate {
        /// The graph file to migrate.
        input: PathBuf,
        /// Write the result here (default: print it on stdout).
        #[arg(long, short)]
        output: Option<PathBuf>,
    },
    /// Extract the graph embedded in a Graft PNG into a graph file.
    FromPng {
        /// A PNG written by Graft.
        png: PathBuf,
        /// The graph file to write (an existing file is refused).
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Write a graph and every input file it names as a portable bundle (a .zip file or a new folder).
    Export {
        /// A graph file or a Graft PNG.
        graph: PathBuf,
        /// The .zip file to write, or the folder to create.
        out: PathBuf,
        /// Also put the source of every git plugin it uses into the bundle (Graft asks before it uses them, and only when a repository cannot be reached).
        #[arg(long)]
        vendor_plugins: bool,
        /// Whether the files of the assets it names go along. A workflow with assets is not exported without a word on this.
        #[arg(long)]
        assets: Option<AssetFiles>,
    },
    /// Open a bundle (a .zip is unpacked first) and print the path of its workflow document.
    Import {
        /// A bundle .zip file or bundle folder.
        bundle: PathBuf,
        /// Unpack a .zip into this folder (default: a folder named after it, next to it).
        #[arg(long)]
        into: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum AssetFiles {
    /// Their files, descriptions and spoken texts, for a computer that does not have them.
    Include,
    /// Only their names and the fingerprints of their files.
    LeaveOut,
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
        /// Start in the environment of the built-in packs, with `graft_core.toolkit` and PyTorch: for a model family
        /// or anything else that works on models.
        #[arg(long)]
        toolkit: bool,
        /// Do not build the plugin's environment and manifest (this command is the consent for what building the environment downloads).
        #[arg(long)]
        no_build: bool,
    },
    /// Install a plugin from git (github.com/owner/repo[//dir][@version], owner/repo, any host/path, a
    /// URL, a local repository) or from a plugin folder. Shows repository, version and commit and asks.
    Add {
        /// A git source (owner/repo, host/path, URL, local repository) or a plugin folder.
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
        /// A git source, as for `plugin add`.
        source: String,
        /// Print the tags and branches as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Pin an installed git plugin at a version (a tag, branch or commit); update leaves it there.
    Pin {
        /// The installed plugin's name.
        name: String,
        /// A tag, branch or commit.
        version: String,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// Install every plugin a workflow records that is missing or different, exactly as recorded.
    Sync {
        /// A graph file, a Graft PNG or a bundle folder's workflow.graft.
        workflow: PathBuf,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// The installed plugins: name, version, source, environment, node count, errors.
    List {
        /// Print the plugins as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Move a git plugin to the newest version its request allows (newest tag, or its branch's newest
    /// commit); copy a folder plugin again. Shows the new version and commit and asks.
    Update {
        /// The installed plugin's name.
        name: String,
        /// Move it to this version instead (and unpin it).
        #[arg(long)]
        to: Option<String>,
        /// Do not ask (the command line is the consent).
        #[arg(long, short)]
        yes: bool,
    },
    /// Remove a plugin installed with `plugin add`.
    #[command(visible_aliases = ["clear", "delete"])]
    Remove {
        /// The installed plugin's name.
        name: String,
    },
    /// Delete the plugin versions in the store that no plugins.lock entry and no open document uses. Lists them with their size and asks.
    Gc {
        /// Do not ask (the command line is the consent).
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
        /// Print the reload report as JSON.
        #[arg(long)]
        json: bool,
    },
}

fn parse_grant(s: &str) -> Result<Grant, String> {
    match s.split_once('=').map_or(s, |(kind, _)| kind) {
        "load_unsafe_model" => Err("model files load without approval: leave it out".into()),
        "side_effect" => Err("nodes with side effects run on your own runs without approval: leave it out".into()),
        "download" => Err("a run never downloads models: `graft models download <plugin>` does, after its question".into()),
        "install_plugin" => Err("a run never installs plugins: `graft plugin add <source>` or `graft plugin sync <workflow>` does".into()),
        _ => s.parse().map(Grant),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `remove` is the word for taking an entry away in all three commands; `clear` and `delete` still work.
    #[test]
    fn remove_is_the_name_and_clear_and_delete_are_aliases() {
        for verb in ["remove", "clear", "delete"] {
            let vars = Cli::try_parse_from(["graft", "vars", verb, "NAME"]).expect(verb);
            assert!(
                matches!(
                    vars.command,
                    Some(Command::Vars {
                        cmd: VarsCmd::Remove { .. }
                    })
                ),
                "vars {verb}"
            );
            let token = Cli::try_parse_from(["graft", "models", "token", verb]).expect(verb);
            assert!(
                matches!(
                    token.command,
                    Some(Command::Models {
                        cmd: ModelsCmd::Token {
                            cmd: TokenCmd::Remove
                        }
                    })
                ),
                "token {verb}"
            );
            let plugin = Cli::try_parse_from(["graft", "plugin", verb, "acme.demo"]).expect(verb);
            assert!(
                matches!(
                    plugin.command,
                    Some(Command::Plugin {
                        cmd: PluginCmd::Remove { .. }
                    })
                ),
                "plugin {verb}"
            );
        }
    }

    #[test]
    fn the_help_shows_remove() {
        use clap::CommandFactory;
        let cli = Cli::command();
        let sub = |path: &[&str]| {
            path.iter()
                .fold(&cli, |c, n| c.find_subcommand(n).expect(n))
                .get_name()
                .to_owned()
        };
        assert_eq!(sub(&["vars", "remove"]), "remove");
        assert_eq!(sub(&["vars", "clear"]), "remove");
        assert_eq!(sub(&["models", "token", "delete"]), "remove");
        assert_eq!(sub(&["plugin", "clear"]), "remove");
    }
}
