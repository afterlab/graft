//! The `ServerHandler`: lists static and recipe tools, routes calls, keeps the recipe watcher.

use crate::{GraftMcp, STATIC_TOOLS, call::Call, jobs, outputs, recipes, statics, tools};
use rmcp::{
    ErrorData, RoleServer, ServerHandler,
    model::{
        CallToolRequestParams, CallToolResponse, ErrorCode, Implementation, ListToolsResult,
        PaginatedRequestParams, ServerCapabilities, ServerConfig,
    },
    service::{NotificationContext, RequestContext},
};

const INSTRUCTIONS_ATTACHED: &str = "Graft node-graph editor. The user's editor is open: your edits appear in it live and share its undo history; use set_selection to point at things. Read first (search_nodes, describe_node, get_graph), then edit_graph with typed ops, validate_graph, run. Risky actions (downloads, installs, environment builds, runs with side-effect nodes) raise an approval dialog in the app and the call waits for the user, unless the user allowed agent actions in Preferences > Agents and Approvals; you cannot approve them yourself.";
const INSTRUCTIONS_HEADLESS: &str = "Graft node-graph engine, headless (the editor is not open). Read first (search_nodes, describe_node, get_graph), then edit_graph with typed ops, validate_graph, run. Risky actions (downloads, installs, environment builds, runs with side-effect nodes) are denied unless the user allowed agent actions in Preferences > Agents and Approvals or approved them once in the Graft app with \"remember\". You cannot approve them yourself; a denied call explains this.";

impl GraftMcp {
    fn call_ctx<'a>(&'a self, ctx: &'a RequestContext<RoleServer>) -> Call<'a> {
        Call {
            engine: &self.engine,
            ctx,
            attached: self.is_attached(),
        }
    }

    async fn all_tools(&self) -> Vec<rmcp::model::Tool> {
        let mut list = tools::static_tools();
        debug_assert!(
            list.iter()
                .map(|t| &*t.name)
                .eq(STATIC_TOOLS.iter().copied())
        );
        let found = recipes::collect(&self.engine).await;
        let recipe_tools = recipes::definitions(&self.engine, &found).await;
        *self.shared.fingerprint.lock().expect("fingerprint lock") =
            recipes::fingerprint(&recipe_tools);
        list.extend(recipe_tools);
        list
    }

    async fn dispatch(
        &self,
        c: &Call<'_>,
        name: &str,
        args: Option<serde_json::Map<String, serde_json::Value>>,
    ) -> Option<crate::reply::ToolResult> {
        Some(match name {
            "search_nodes" => statics::search_nodes(c, args).await,
            "describe_node" => statics::describe_node(c, args).await,
            "list_documents" => statics::list_documents(c, args).await,
            "open_graph" => statics::open_graph(c, args).await,
            "get_graph" => statics::get_graph(c, args).await,
            "edit_graph" => statics::edit_graph(c, args).await,
            "set_selection" => statics::set_selection(c, args).await,
            "validate_graph" => statics::validate_graph(c, args).await,
            "save_graph" => statics::save_graph(c, args).await,
            "run" => jobs::run(c, args).await,
            "job_status" => jobs::job_status(c, args).await,
            "cancel_job" => jobs::cancel_job(c, args).await,
            "get_outputs" => outputs::get_outputs(c, args).await,
            "list_models" => statics::list_models(c, args).await,
            "list_variables" => statics::list_variables(c, args).await,
            "close_document" => statics::close_document(c, args).await,
            "set_active_document" => statics::set_active_document(c, args).await,
            "export_workflow" => statics::export_workflow(c, args).await,
            "list_plugins" => statics::list_plugins(c, args).await,
            "reload_plugins" => statics::reload_plugins(c, args).await,
            "list_declared_models" => crate::models::list_declared_models(c, args).await,
            "download_models" => crate::models::download_models(c, args).await,
            "plugin_versions" => crate::plugins::plugin_versions(c, args).await,
            "plugin_capabilities" => crate::plugins::plugin_capabilities(c, args).await,
            "plugin_gc" => crate::plugins::plugin_gc(c, args).await,
            "check_plugins" => crate::plugins::check_plugins(c, args).await,
            "install_plugin" => crate::plugins::install_plugin(c, args).await,
            "sync_plugins" => crate::plugins::sync_plugins(c, args).await,
            _ => {
                let slug = name.strip_prefix(recipes::PREFIX)?;
                recipes::call(c, slug, args).await
            }
        })
    }
}

impl ServerHandler for GraftMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_tool_list_changed()
                .build(),
        )
        .with_server_info(Implementation::new("graft", env!("CARGO_PKG_VERSION")))
        .with_instructions(if self.is_attached() {
            INSTRUCTIONS_ATTACHED
        } else {
            INSTRUCTIONS_HEADLESS
        })
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _ctx: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(self.all_tools().await))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let c = self.call_ctx(&ctx);
        let outcome = self.dispatch(&c, &request.name, request.arguments).await;
        match outcome {
            Some(Ok(reply)) | Some(Err(reply)) => Ok(reply.into_response()),
            None => Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                format!("unknown tool {:?}", request.name),
                None,
            )),
        }
    }

    async fn on_initialized(&self, ctx: NotificationContext<RoleServer>) {
        if let (Some(hook), Some(info)) = (&self.on_client, ctx.peer.peer_info()) {
            hook(&info.client_info.name, &info.client_info.version);
        }
        let engine = self.engine.clone();
        // Recipe tools only exist for the client's first tools/list; remember what it will see.
        let shared = self.shared.clone();
        let fp = recipes::fingerprint(
            &recipes::definitions(&engine, &recipes::collect(&engine).await).await,
        );
        *shared.fingerprint.lock().expect("fingerprint lock") = fp;
        let handle = tokio::spawn(recipes::watch(
            engine,
            ctx.peer.clone(),
            shared.fingerprint.clone(),
        ));
        shared.set_watcher(handle);
    }
}
