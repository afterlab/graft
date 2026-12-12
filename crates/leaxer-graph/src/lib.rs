//! The graph document and the only write path to it (contracts C2 and C3).
//!
//! The UI, MCP and CLI change a graph only by submitting a [`Transaction`] to a [`Session`].
//! Transactions are atomic, validated, invertible and labelled with their [`Origin`].
//! Normative prose: `docs/contracts/graph-format.md` and `docs/contracts/core-api.md`.

// `EditError` is the contract's error type and carries typed context; edits are not a hot path.
#![allow(clippy::result_large_err)]

mod apply;
mod changes;
pub mod constant;
pub mod diag;
pub mod doc;
pub mod files;
pub mod flow;
pub mod fragment;
pub mod history;
pub mod migrate;
pub mod ops;
pub mod selection;
pub mod session;
pub mod sources;
mod topology;
mod typer;
mod validate;

pub use constant::*;
pub use diag::*;
pub use doc::*;
pub use files::{FileSite, file_sites, rewrite_in_place, rewrite_ops};
pub use flow::{FlowKind, flow_body, flow_ports};
pub use fragment::*;
pub use history::*;
pub use migrate::{MigrateError, migrate_document, migrate_layout, upgrade_node};
pub use ops::*;
pub use selection::*;
pub use session::*;
pub use sources::*;
pub use typer::resolve_spec;
