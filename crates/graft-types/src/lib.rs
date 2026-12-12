//! Graft type system, constant values, node specs and the plugin manifest.
//!
//! Contracts C1 (types) and C4 (node specs / plugin manifest). The normative prose is in
//! `docs/contracts/types.md` and `docs/contracts/plugin-manifest.md`; the structs here are the
//! normative shapes. Everything is plain data: no I/O, no async, no UI toolkit.

pub mod arch;
pub mod docfile;
pub mod assign;
pub mod ids;
pub mod legacy;
mod macros;
pub mod models;
pub mod spec;
pub mod types;
pub mod typing;
pub mod value;

pub use arch::*;
pub use assign::*;
pub use ids::*;
pub use models::*;
pub use spec::*;
pub use types::*;
pub use typing::*;
pub use value::*;
