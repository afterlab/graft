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
pub mod svg;
mod value;
mod wildcard;

pub use args::Args;
pub use banks::{BankSource, parse_bank};
pub use fold::StdFolder;
/// Entry ids of the memory nodes the engine runs itself (they talk to the worker pool).
pub use manifest::memory::{FREE_VRAM, UNLOAD_MODEL};
/// Entry id of the Pick node the engine runs itself (it reads the batch from its worker).
pub use manifest::pick::PICK;
/// Entry ids of the publishing nodes the app implements (`graft-publish`): they read variables and the network.
pub use manifest::publish::{HTTP_REQUEST, OBJECT_UPLOAD, VARIABLE};
/// Entry id of the Remesh node the engine runs itself (it reads the mesh from its worker, shows progress and stops).
pub use manifest::remesh::REMESH;
pub use manifest::{flow_manifest, std_manifest};
pub use nodes::node;
pub use value::{HandleId, NodeError, RValue, RunFn, RustCtx, RustNode, WantFn};
pub use wildcard::{MAX_DEPTH, expand_wildcards};
