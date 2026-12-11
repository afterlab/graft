//! Python environments (uv), the worker supervisor, shared memory and value transfer.
//! The engine talks to workers only through [`WorkerPool`] and [`WorkerHandle`].

pub mod env;
mod fanout;
mod platform;
pub mod pool;
pub mod shm;

pub use env::*;
pub use pool::*;

/// Lock a std mutex, recovering the data if a panicking thread poisoned it: every critical section
/// here leaves the state consistent, and a supervisor must keep supervising.
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
