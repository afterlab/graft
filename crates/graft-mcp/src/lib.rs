//! `graft mcp`: an rmcp server over stdio, generic over `EngineApi` (attached `IpcEngine` or
//! headless `LocalEngine`). Static tools plus one `recipe_<slug>` tool per published recipe.
//! Tool list and schemas: `docs/contracts/mcp-cli.md`.
//!
//! - [`call_tool`]: one tool by name, for a [`call::Caller`]: an MCP client's request, or the assistant in the app.
//! - [`tools`]: the static tool definitions. [`statics`], [`jobs`], [`outputs`]: their bodies.
//! - [`wait`]: waiting for jobs with progress notifications and client cancellation.
//! - [`assets`]: the user's library, and what of it a caller may see; [`names`]: what "@name" in a workflow became;
//!   [`shown`]: results that are an asset as it is.
//! - [`tidy`], [`picture`]: how a workflow is arranged, and a picture of it.
//! - [`edit_ops`]: the ops of `edit_graph`, in full, as a client gets them, and as a refusal explains them.
//! - [`lines`]: a workflow in short lines.
//! - [`look`]: results as a picture. [`runs`]: the queue. [`texts`]: long texts in pages. [`workflows`]: copies, files and
//!   comparing. [`memory`]: memory and disks.
//! - [`recipes`]: dynamic recipe tools and the `tools/list_changed` watcher.

mod args;
mod arranged;
pub mod assets;
pub mod call;
mod edit_ops;
mod handler;
pub mod jobs;
pub mod lines;
pub mod look;
pub mod memory;
pub mod models;
pub mod names;
pub mod outputs;
pub mod picture;
pub mod plugins;
pub mod prepare;
pub mod recipes;
pub mod reply;
pub mod results;
pub mod runs;
pub mod shown;
pub mod statics;
pub mod texts;
pub mod tidy;
pub mod tools;
pub mod wait;
pub mod workflows;

use call::Call;
use graft_core::EngineApi;
use reply::ToolResult;
use rmcp::{ServiceExt, transport::stdio};
use std::sync::{Arc, Mutex};

/// Static tool names, in listing order.
pub(crate) const STATIC_TOOLS: &[&str] = &[
    "search_nodes",
    "describe_node",
    "list_documents",
    "open_graph",
    "list_templates",
    "open_template",
    "get_graph",
    "edit_graph",
    "tidy_workflow",
    "view_workflow",
    "set_selection",
    "validate_graph",
    "save_graph",
    "run",
    "job_status",
    "cancel_job",
    "queue",
    "get_outputs",
    "view_result",
    "list_assets",
    "edit_asset",
    "list_outputs",
    "mark_outputs",
    "close_document",
    "set_active_document",
    "export_workflow",
    "list_plugins",
    "reload_plugins",
    "plugin_versions",
    "plugin_capabilities",
    "plugin_gc",
    "check_plugins",
    "install_plugin",
    "sync_plugins",
    "list_models",
    "import_model",
    "list_variables",
    "list_declared_models",
    "list_model_cards",
    "installed_models",
    "download_models",
    "prepare_workflow",
    "list_downloads",
    "memory",
];

#[derive(Default)]
pub(crate) struct Shared {
    /// Fingerprint of the recipe tools last sent to the client.
    pub(crate) fingerprint: Arc<Mutex<u64>>,
    /// What this client may see of the user's assets.
    pub(crate) assets: assets::Access,
    watcher: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl Shared {
    pub(crate) fn set_watcher(&self, h: tokio::task::JoinHandle<()>) {
        if let Some(old) = self.watcher.lock().expect("watcher lock").replace(h) {
            old.abort();
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(h) = self.watcher.lock().expect("watcher lock").take() {
            h.abort();
        }
    }
}

/// Told the MCP client's name and version once it initialized (`graft mcp` passes them to the app).
pub(crate) type ClientHook = Arc<dyn Fn(&str, &str) + Send + Sync>;

/// Runs one tool; `None` for a name no tool has. A caller in the process picks which names it lets through: this
/// runs them all.
pub async fn call_tool(
    c: &Call<'_>,
    name: &str,
    mut args: Option<serde_json::Map<String, serde_json::Value>>,
) -> Option<ToolResult> {
    if let Err(refused) = assets::refill(c, &mut args).await {
        return Some(Err(refused));
    }
    // The workflow file it is about, when it is none that is open.
    let asked = args.as_ref().and_then(|a| a.get("path")?.as_str());
    let asked = asked.map(std::path::PathBuf::from);
    let answer = route(c, name, args).await?;
    if !c.assets.leaves() {
        return Some(answer);
    }
    let fine = answer.is_ok();
    let (Ok(mut reply) | Err(mut reply)) = answer;
    for block in &mut reply.content {
        if let rmcp::model::ContentBlock::Text(t) = block {
            t.text = assets::without_places_of(c.engine, c.assets, &t.text, asked.as_deref()).await;
        }
    }
    Some(if fine { Ok(reply) } else { Err(reply) })
}

async fn route(
    c: &Call<'_>,
    name: &str,
    args: Option<serde_json::Map<String, serde_json::Value>>,
) -> Option<ToolResult> {
    Some(match name {
        "search_nodes" => statics::search_nodes(c, args).await,
        "describe_node" => statics::describe_node(c, args).await,
        "list_documents" => statics::list_documents(c, args).await,
        "open_graph" => statics::open_graph(c, args).await,
        "list_templates" => statics::list_templates(c, args).await,
        "open_template" => statics::open_template(c, args).await,
        "get_graph" => statics::get_graph(c, args).await,
        "edit_graph" => statics::edit_graph(c, args).await,
        "tidy_workflow" => tidy::tidy_workflow(c, args).await,
        "view_workflow" => picture::view_workflow(c, args).await,
        "set_selection" => statics::set_selection(c, args).await,
        "validate_graph" => statics::validate_graph(c, args).await,
        "save_graph" => statics::save_graph(c, args).await,
        "run" => jobs::run(c, args).await,
        "job_status" => jobs::job_status(c, args).await,
        "cancel_job" => jobs::cancel_job(c, args).await,
        "queue" => runs::queue(c, args).await,
        "view_result" => look::view_result(c, args).await,
        "memory" => memory::memory(c, args).await,
        "get_outputs" => outputs::get_outputs(c, args).await,
        "list_assets" => assets::list_assets(c, args).await,
        "edit_asset" => assets::edit_asset(c, args).await,
        "list_outputs" => outputs::list_outputs(c, args).await,
        "mark_outputs" => outputs::mark_outputs(c, args).await,
        "list_models" => statics::list_models(c, args).await,
        "import_model" => models::import_model(c, args).await,
        "list_variables" => statics::list_variables(c, args).await,
        "close_document" => statics::close_document(c, args).await,
        "set_active_document" => statics::set_active_document(c, args).await,
        "export_workflow" => statics::export_workflow(c, args).await,
        "list_plugins" => statics::list_plugins(c, args).await,
        "reload_plugins" => statics::reload_plugins(c, args).await,
        "list_declared_models" => models::list_declared_models(c, args).await,
        "list_model_cards" => models::list_model_cards(c, args).await,
        "installed_models" => models::installed_models(c, args).await,
        "download_models" => models::download_models(c, args).await,
        "prepare_workflow" => prepare::prepare_workflow(c, args).await,
        "list_downloads" => prepare::list_downloads(c, args).await,
        "plugin_versions" => plugins::plugin_versions(c, args).await,
        "plugin_capabilities" => plugins::plugin_capabilities(c, args).await,
        "plugin_gc" => plugins::plugin_gc(c, args).await,
        "check_plugins" => plugins::check_plugins(c, args).await,
        "install_plugin" => plugins::install_plugin(c, args).await,
        "sync_plugins" => plugins::sync_plugins(c, args).await,
        _ => {
            let slug = name.strip_prefix(recipes::PREFIX)?;
            recipes::call(c, slug, args).await
        }
    })
}

/// Hand-written `rmcp::ServerHandler` (`list_tools`/`call_tool`) because recipe tools are dynamic.
pub struct GraftMcp {
    pub engine: Arc<dyn EngineApi>,
    /// True when the engine is the running app (approvals are decided there); false when headless
    /// (anything not already remembered is denied, with an explanation).
    attached: Arc<std::sync::atomic::AtomicBool>,
    shared: Arc<Shared>,
    on_client: Option<ClientHook>,
}

impl GraftMcp {
    pub fn new(engine: Arc<dyn EngineApi>, attached: bool) -> Self {
        Self {
            engine,
            attached: Arc::new(attached.into()),
            shared: Arc::default(),
            on_client: None,
        }
    }

    /// Calls `hook` with the client's name and version after its `initialize`.
    pub fn with_client_hook(mut self, hook: ClientHook) -> Self {
        self.on_client = Some(hook);
        self
    }

    /// The attached state, shared with the caller: a headless session that moves to the app after a
    /// handover sets it, so instructions and approval wording follow.
    pub fn attached_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.attached.clone()
    }

    pub(crate) fn is_attached(&self) -> bool {
        self.attached.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Serve over stdin/stdout until the client disconnects.
    pub async fn serve_stdio(self) -> Result<(), rmcp::ErrorData> {
        let running = self
            .serve(stdio())
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(format!("mcp transport: {e}"), None))?;
        running
            .waiting()
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(format!("mcp session: {e}"), None))?;
        Ok(())
    }
}
