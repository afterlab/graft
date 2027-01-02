//! Graft's tools for a program of another vendor: an MCP server over stdio, as every such program knows it. The program
//! starts `graft mcp --chat`, which does nothing but pass bytes to a socket of the app ([`graft_ipc::side`]: this user only,
//! no port, a key made for this session). The tools themselves run in the app, through the turn: on the chat's document,
//! in the turn's undo step, with Graft's own questions.

use crate::agent::{definitions, opened};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use graft_ipc::side::{self, SideListener};
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
        ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::{
    io::{AsyncWriteExt, copy},
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

/// The server's name: the programs call a tool `mcp__graft__run` or `graft.run`.
pub const NAME: &str = "graft";
/// How `graft mcp --chat` learns where to go.
pub const ENDPOINT: &str = "GRAFT_CHAT";
pub const KEY: &str = "GRAFT_CHAT_KEY";
/// The longer side of a result picture the program is shown.
const PICTURE: u32 = 1_024;
/// Of a picture of the workflow or of results beside each other: what is in it is small.
const VIEW: u32 = 1_568;
const CLOSED: &str = "No message of the user is being answered in Graft now, so nothing was done. Wait for the next message.";

/// What the program starts to reach the tools.
#[derive(Clone, Debug)]
pub struct Way {
    pub command: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// One call of a tool. Dropped without an answer it is refused.
pub(crate) struct Ask {
    pub name: String,
    pub args: Value,
    pub answer: oneshot::Sender<Told>,
}

pub(crate) struct Told {
    pub text: String,
    pub failed: bool,
    pub pictures: Vec<PathBuf>,
}

/// The app's end. Dropped, the socket is gone and the tools with it.
pub(crate) struct Bridge {
    pub way: Way,
    pub asks: mpsc::UnboundedReceiver<Ask>,
    open: Arc<AtomicBool>,
    serving: JoinHandle<()>,
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.serving.abort();
    }
}

impl Bridge {
    pub async fn open(data: &Path, graft: PathBuf) -> std::io::Result<Self> {
        let side = SideListener::open(data).await?;
        let way = Way {
            command: graft,
            args: vec!["mcp".into(), "--chat".into()],
            env: vec![
                (ENDPOINT.into(), side.endpoint().into()),
                (KEY.into(), side.key().into()),
            ],
        };
        let (tx, asks) = mpsc::unbounded_channel();
        let open = Arc::new(AtomicBool::new(false));
        let tools = Tools {
            asks: tx,
            open: open.clone(),
        };
        let serving = tokio::spawn(async move {
            // A program may start the server again, and its helpers may have one each.
            let mut clients = tokio::task::JoinSet::new();
            while let Ok(stream) = side.accept().await {
                let tools = tools.clone();
                clients.spawn(async move {
                    match tools.serve(tokio::io::split(stream)).await {
                        Ok(running) => drop(running.waiting().await),
                        Err(e) => tracing::debug!("the chat's tools: {e}"),
                    }
                });
            }
        });
        Ok(Self {
            way,
            asks,
            open,
            serving,
        })
    }

    /// Only while a turn goes on is a call let in: there is nobody else to answer for it.
    pub fn let_in(&self, yes: bool) {
        self.open.store(yes, Ordering::SeqCst);
    }
}

#[derive(Clone)]
struct Tools {
    asks: mpsc::UnboundedSender<Ask>,
    open: Arc<AtomicBool>,
}

impl ServerHandler for Tools {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(NAME, env!("CARGO_PKG_VERSION")))
            .with_instructions(crate::context::RULES.trim())
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(tools()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let refused = || CallToolResult::error(vec![ContentBlock::text(CLOSED)]);
        if !self.open.load(Ordering::SeqCst) {
            return Ok(CallToolResponse::Complete(refused()));
        }
        let (answer, told) = oneshot::channel();
        let ask = Ask {
            name: request.name.into_owned(),
            args: Value::Object(request.arguments.unwrap_or_default()),
            answer,
        };
        let side = match opened(&ask.name, &ask.args).0.as_str() {
            "view_workflow" | "view_result" => VIEW,
            _ => PICTURE,
        };
        let _ = self.asks.send(ask);
        let told = tokio::select! {
            told = told => told,
            () = ctx.ct.cancelled() => return Ok(CallToolResponse::Complete(refused())),
        };
        let result = match told {
            Err(_) => refused(),
            Ok(told) => {
                let mut content = vec![ContentBlock::text(told.text)];
                for path in told.pictures {
                    let small = move || picture(&path, side);
                    if let Ok(Some((bytes, mime))) = tokio::task::spawn_blocking(small).await {
                        content.push(ContentBlock::image(STANDARD.encode(bytes), mime));
                    }
                }
                match told.failed {
                    true => CallToolResult::error(content),
                    false => CallToolResult::success(content),
                }
            }
        };
        Ok(CallToolResponse::Complete(result))
    }
}

/// A picture no larger than `side`. A JPEG was made for the program already (`view_result`): as PNG it would be larger.
fn picture(path: &Path, side: u32) -> Option<(Vec<u8>, &'static str)> {
    if side == VIEW && path.extension().is_some_and(|e| e == "jpg") {
        return Some((std::fs::read(path).ok()?, "image/jpeg"));
    }
    let png = graft_mcp::outputs::thumbnail(path, side).ok()?;
    Some((png, "image/png"))
}

/// [`TOOLS`](crate::agent::TOOLS), as the local model gets them.
fn tools() -> Vec<Tool> {
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let tool = |d: Value| {
        let schema = d["parameters"].as_object().cloned().unwrap_or_default();
        Tool::new(text(&d["name"]), text(&d["description"]), schema)
    };
    definitions().into_iter().map(tool).collect()
}

/// `graft mcp --chat`: passes stdin to the app and its answers to stdout, until one of them ends.
pub async fn pipe() -> std::io::Result<()> {
    let of = |name: &str| {
        std::env::var(name).map_err(|_| {
            std::io::Error::other("`graft mcp --chat` is started by Graft's assistant, not by hand")
        })
    };
    let stream = side::connect(&of(ENDPOINT)?, &of(KEY)?).await?;
    let (mut from, mut to) = tokio::io::split(stream);
    let (mut stdin, mut stdout) = (tokio::io::stdin(), tokio::io::stdout());
    tokio::select! {
        sent = copy(&mut stdin, &mut to) => sent?,
        got = copy(&mut from, &mut stdout) => got?,
    };
    stdout.flush().await
}

#[cfg(test)]
mod tests {
    /// A program of another vendor is given the tools the local model has, the tidy one included.
    #[test]
    fn the_bridge_lists_graft_s_tools() {
        let names: Vec<String> = super::tools().iter().map(|t| t.name.to_string()).collect();
        assert_eq!(names, crate::agent::TOOLS);
        let tidy = super::tools()
            .into_iter()
            .find(|t| t.name == "tidy_workflow")
            .unwrap();
        assert!(tidy.input_schema.contains_key("properties"));
    }
}
