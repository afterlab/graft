//! App IPC (attach): a local socket (Unix) / named pipe (Windows) served by the running app, so
//! `leaxer mcp` and `leaxer run --attach` drive the same engine and agent edits appear live.
//! No TCP, no ports. Framing = the worker protocol framing. Normative prose:
//! `docs/contracts/mcp-cli.md` §App IPC.

use leaxer_core::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const IPC_PROTOCOL: &str = "leaxer-ipc";
pub const IPC_VERSION: (u16, u16) = (1, 0);

/// Linux: `$XDG_RUNTIME_DIR/leaxer/engine.sock` (fallback `<data>/run/engine.sock`, dir 0700);
/// macOS: `<data>/run/engine.sock`; Windows: `\\.\pipe\leaxer-engine-<hash of user SID>` with a
/// DACL granting only the current user. An explicit `LEAXER_DATA_DIR` switches every OS to
/// `<data>/run/engine.sock` (Windows: the pipe name adds a hash of the data dir).
pub fn endpoint(data_dir: &std::path::Path) -> String {
    let _ = data_dir;
    todo!("mcp lane")
}

/// Random 32-byte token in `<data>/run/engine.token` (user-only permissions); clients present it.
pub fn token_path(data_dir: &std::path::Path) -> PathBuf {
    data_dir.join("run").join("engine.token")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    Hello { protocol: String, version: (u16, u16), token: String, client: String },
    Request { id: u64, call: ApiCall },
    Subscribe,
    /// Sent by a starting GUI to a headless engine holding the lock.
    Handover,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    Welcome { version: (u16, u16), headless: bool },
    Response { id: u64, result: Result<serde_json::Value, CoreError> },
    Event { event: EngineEvent },
    /// The server is handing over to a GUI; reconnect after it closes.
    Handover { reconnect_after_ms: u32 },
}

/// One variant per `EngineApi` method.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum ApiCall {
    SearchNodes { q: NodeQuery },
    DescribeNode { ty: types::NodeTypeRef },
    ListDocuments,
    OpenDocument { src: DocSource },
    SaveDocument { doc: DocId, path: Option<PathBuf> },
    GetGraph { doc: DocId },
    EditGraph { doc: DocId, tx: graph::Transaction, base: Option<graph::Revision>, origin: graph::Origin },
    SetSelection { doc: DocId, op: graph::SelectOp, origin: graph::Origin },
    Undo { doc: DocId, origin: graph::Origin },
    Redo { doc: DocId, origin: graph::Origin },
    Validate { src: GraphSource },
    Run { req: RunRequest },
    Cancel { job: JobId },
    JobStatus { job: JobId },
    Outputs { job: JobId },
    ListModels { q: ModelQuery },
    ListRecipes,
    RequestApproval { req: ApprovalRequest },
}

/// Serves an engine on the endpoint. The GUI holds `<data>/engine.lock`.
pub struct IpcServer;

impl IpcServer {
    pub async fn serve(engine: std::sync::Arc<dyn EngineApi>, data_dir: PathBuf) -> std::io::Result<Self> {
        let _ = (engine, data_dir);
        todo!("mcp lane")
    }
}

/// `EngineApi` over the socket.
pub struct IpcEngine {
    pub endpoint: String,
}

impl IpcEngine {
    /// `Ok(None)` when nothing is listening (caller falls back to a headless `LocalEngine`).
    pub async fn connect(data_dir: &std::path::Path, client: &str) -> std::io::Result<Option<Self>> {
        let _ = (data_dir, client);
        todo!("mcp lane")
    }
}
