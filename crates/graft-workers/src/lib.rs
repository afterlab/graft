//! Python environments (uv), the worker supervisor, shared memory and value transfer.
//! The engine talks to workers only through [`WorkerPool`] and [`WorkerHandle`]; values move with
//! `export` / `import` (see [`transfer`]).

mod cpu;
pub mod env;
pub mod fanout;
pub mod host;
mod platform;
pub mod pool;
pub mod shm;
pub mod transfer;

pub use env::*;
pub use platform::{long_path, worker_path};
pub use pool::*;
pub use transfer::{HostData, HostTensor, HostValue, TensorBundle};

/// Lock a std mutex, recovering the data if a panicking thread poisoned it: every critical section
/// here leaves the state consistent, and a supervisor must keep supervising.
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
