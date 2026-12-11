//! Execution: job queue, scheduler (model-swap minimising, GPU chains co-located), executor with
//! control-flow regions, memory + disk caches, outputs, manifests and PNG metadata.

pub mod jobs;
pub mod manifest;
pub mod runtime;

pub use jobs::*;
pub use manifest::*;
pub use runtime::*;
