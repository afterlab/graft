//! `leaxer mcp`: an rmcp server over stdio, generic over `EngineApi` (attached `IpcEngine` or
//! headless `LocalEngine`). Static tools plus one `recipe_<slug>` tool per published recipe.
//! Tool list and schemas: `docs/contracts/mcp-cli.md`.

use leaxer_core::EngineApi;
use std::sync::Arc;

/// Static tool names, in listing order.
pub const STATIC_TOOLS: &[&str] = &[
    "search_nodes",
    "describe_node",
    "list_documents",
    "open_graph",
    "get_graph",
    "edit_graph",
    "set_selection",
    "validate_graph",
    "save_graph",
    "run",
    "job_status",
    "cancel_job",
    "get_outputs",
    "list_models",
];

/// Hand-written `rmcp::ServerHandler` (`list_tools`/`call_tool`) because recipe tools are dynamic.
pub struct LeaxerMcp {
    pub engine: Arc<dyn EngineApi>,
    pub attached: bool,
}

impl LeaxerMcp {
    pub fn new(engine: Arc<dyn EngineApi>, attached: bool) -> Self {
        Self { engine, attached }
    }
    /// Serve over stdin/stdout until the client disconnects.
    pub async fn serve_stdio(self) -> Result<(), rmcp::ErrorData> {
        todo!("mcp lane")
    }
}
