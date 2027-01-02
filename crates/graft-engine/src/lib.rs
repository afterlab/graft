//! Execution: job queue, scheduler (model-swap minimising, GPU chains co-located), executor with
//! control-flow regions, memory + disk caches, outputs, manifests and PNG metadata.
//! Contract: `docs/contracts/core-api.md` §6, §8, §9 and `graph-format.md` §4, §5.

mod cache;
mod exec;
pub mod facts;
mod fault;
mod hold;
pub mod holding;
pub mod jobs;
mod ledger;
pub mod limits;
pub mod manifest;
pub mod memory;
mod outputs;
mod pause;
pub mod png_meta;
mod queue;
pub mod records;
pub mod runs;
pub mod runtime;
mod sched;
mod session;
mod shared;
pub mod step;
pub mod storage;
mod turns;
mod value;

#[cfg(test)]
mod keep_tests;
#[cfg(test)]
mod region_tests;
#[cfg(test)]
mod shared_tests;

pub use holding::Holding;
pub use jobs::*;
pub use limits::ResultLimits;
pub use manifest::*;
pub use memory::{
    ClearReport, FreeReport, MemUse, MemoryState, ResidentModel, ResultsUse, UnloadReport,
};
pub use queue::RunOutline;
pub use records::{Details, DetailsFrom, Records, workflow_of};
pub use runs::{BatchState, LoggedRun, RunState};
pub use runtime::*;
pub use sched::RunOrder;
pub use step::{StepEvent, StepRequest, StepRun, StepStop, StepWriter};
pub use storage::{
    OpenDocuments, PauseReason, QueueFault, QueuePause, StorageChange, StorageCleared,
    StorageLimits, StorageState, StorageUse,
};

/// Lock a std mutex, recovering the data if a panicking task poisoned it (every critical section
/// leaves the state consistent).
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The first 12 hex digits of a cache key (logs).
pub(crate) fn short(key: &graft_compile::CacheKey) -> String {
    key.to_string()[..12].to_owned()
}
