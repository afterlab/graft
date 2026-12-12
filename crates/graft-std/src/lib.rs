//! Rust primitive and control-flow nodes, run in-process so graphs of primitives never start
//! Python and the compiler can fold constants. Plugins `graft.std` and `graft.flow`.
//! Catalog: `docs/contracts/std-nodes.md`.
//!
//! - [`std_manifest`] / [`flow_manifest`]: the compiled-in manifests (final word on defaults).
//! - [`node`]: the implementation of a Rust entry id; [`StdFolder`] runs the pure ones at compile time.
//! - [`expand_wildcards`], [`parse_bank`], [`BankSource`]: the wildcard engine.

mod args;
mod banks;
mod fold;
mod manifest;
mod nodes;
mod rng;
mod value;
mod wildcard;

pub use banks::{parse_bank, BankSource, MAX_BANK_BYTES};
pub use fold::StdFolder;
pub use manifest::{flow_manifest, std_manifest};
/// Entry ids of the memory nodes the engine runs itself (they talk to the worker pool).
pub use manifest::memory::{FREE_VRAM, UNLOAD_MODEL};
pub use nodes::node;
pub use value::{HandleId, NodeError, RValue, RustCtx, RustNode};
pub use wildcard::{expand_wildcards, MAX_DEPTH};

pub const STD_PLUGIN: &str = "graft.std";
pub const FLOW_PLUGIN: &str = "graft.flow";
