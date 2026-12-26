//! Meshes on the CPU, without Python: the readers of the 3-D viewer ([`load`]), clean-up of meshes made by
//! models ([`clean`]), remeshing into quads or triangles after Instant Meshes ([`remesh`]) and writers that keep
//! polygon faces ([`write`]).

pub mod bvh;
pub mod clean;
mod instant;
pub mod load;
mod ply;
pub mod remesh;
pub mod vec;
pub mod write;

/// Runs `f` with one thread fewer than the computer has, so the window and the other work keep one.
pub fn on_most_cores<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    match rayon::ThreadPoolBuilder::new()
        .num_threads((cores - 1).max(1))
        .build()
    {
        Ok(pool) => pool.install(f),
        Err(_) => f(),
    }
}

pub use remesh::{Output, PolyMesh, Remeshed, Settings, Stop, Target, Watch, remesh};
