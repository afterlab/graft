//! App IPC (attach): a local socket (Unix) / named pipe (Windows) served by the running app, so
//! `graft mcp` and `graft run --attach` drive the same engine and agent edits appear live.
//! No TCP, no ports. Framing = the worker protocol framing. Normative prose:
//! `docs/contracts/mcp-cli.md` §App IPC.
//!
//! - [`endpoint`], [`token_path`]: where the engine listens and where the token lives.
//! - [`IpcServer`]: serves any `EngineApi`; holds the engine lock; headless servers hand over.
//! - [`IpcEngine`]: `EngineApi` over the endpoint; reconnects after a handover.
//! - [`handover`]: what a starting GUI calls to take over from a headless engine.

pub mod client;
pub mod endpoint;
pub mod handover;
pub mod lock;
pub mod messages;
#[cfg(test)]
mod older_tests;
pub mod server;
pub mod side;
#[cfg(test)]
mod start_tests;
pub mod token;

pub use client::IpcEngine;
pub use endpoint::{endpoint, token_path};
pub use handover::{HandoverReport, Takeover};
pub use messages::AGENT_CLIENT;
pub use server::{Hook, IpcServer, ServeOptions};
