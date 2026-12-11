//! Worker protocol (contract C5): host ⇄ worker messages, framing, schema.
//!
//! Frame = u32 little-endian payload length ‖ msgpack map (named fields), internally tagged by
//! `"type"`. The Rust types here are the single definition; `protocol/worker.schema.json` and the
//! Python `leaxer_worker/_protocol.py` are generated from them (`cargo xtask schema`).
//! Normative prose: `docs/contracts/worker-protocol.md`.

pub mod framing;
pub mod messages;
pub mod values;

pub use framing::*;
pub use messages::*;
pub use values::*;

pub const PROTOCOL_ID: &str = "leaxer-worker";
pub const PROTOCOL_VERSION: (u16, u16) = (1, 0);
/// Default maximum frame payload; larger data never goes inline.
pub const DEFAULT_MAX_FRAME: u32 = 64 * 1024 * 1024;

/// JSON Schema of every message in both directions.
pub fn worker_schema() -> schemars::Schema {
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    #[schemars(title = "LeaxerWorkerProtocol")]
    struct WorkerProtocol {
        host_to_worker: HostMsg,
        worker_to_host: WorkerMsg,
    }
    schemars::schema_for!(WorkerProtocol)
}
