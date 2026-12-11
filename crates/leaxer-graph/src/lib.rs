//! The graph document and the only write path to it (contracts C2 and C3).
//!
//! The UI, MCP and CLI change a graph only by submitting a [`Transaction`] to a [`Session`].
//! Transactions are atomic, validated, invertible and labelled with their [`Origin`].
//! Normative prose: `docs/contracts/graph-format.md` and `docs/contracts/core-api.md`.

pub mod diag;
pub mod doc;
pub mod ops;
pub mod session;

pub use diag::*;
pub use doc::*;
pub use ops::*;
pub use session::*;
