//! The user's library of assets under `<data>/assets` (shapes: [`graft_types::asset`], names:
//! [`graft_types::asset_names`], contract: `docs/contracts/core-api.md`, section Assets).

mod facts;
mod memory;
mod mp4;
mod ops;
mod query;
mod sound;

pub use memory::MemoryLibrary;

pub type Result<T, E = graft_types::AssetError> = std::result::Result<T, E>;
