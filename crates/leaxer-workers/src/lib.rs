//! Python environments (uv), the worker supervisor, shared memory and value transfer.
//! The engine talks to workers only through [`WorkerPool`] and [`WorkerHandle`].

pub mod env;
pub mod pool;
pub mod shm;

pub use env::*;
pub use pool::*;
