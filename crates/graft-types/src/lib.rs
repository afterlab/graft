//! Graft type system, constant values, node specs and the plugin manifest.
//!
//! Contracts C1 (types) and C4 (node specs / plugin manifest). The normative prose is in
//! `docs/contracts/types.md` and `docs/contracts/plugin-manifest.md`; the structs here are the
//! normative shapes. Everything is plain data (no async, no UI toolkit), plus the file helpers of
//! [`fs_util`] and the child-process helper of [`process`] every crate shares.

pub mod arch;
pub mod asset;
pub mod asset_names;
pub mod assign;
pub mod cards;
pub mod docfile;
pub mod folder;
pub mod fs_util;
pub mod ids;
pub mod log_file;
mod macros;
mod manifest_hash;
pub mod models;
mod named_files;
pub mod process;
pub mod reach;
pub mod spec;
pub mod test_run;
pub mod types;
pub mod typing;
pub mod value;

pub use arch::*;
pub use asset::*;
pub use assign::*;
pub use cards::*;
pub use ids::*;
pub use manifest_hash::{interface_hash, nodes_hash};
pub use models::*;
pub use reach::Reach;
pub use spec::*;
pub use types::*;
pub use typing::*;
pub use value::*;
