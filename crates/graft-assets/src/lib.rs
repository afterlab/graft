//! The user's library of assets under `<data>/assets` (shapes: [`graft_types::asset`], names:
//! [`graft_types::asset_names`], contract: `docs/contracts/core-api.md`, section Assets).
//!
//! It holds people's own files, so these rules come first:
//!
//! * A file is copied under a temporary name, synced and renamed; only then the item that names it is written, the same
//!   way. A crash or a full disk leaves the state before or the state after, and at most a copy nothing names.
//! * Every write holds one lock all Grafts share, reads the item again and compares its revision.
//! * An item that cannot be read is listed, never written over, and as long as there is one, no copy is removed.
//! * Deleting happens in one place ([`disk::remove`]), inside the assets folder only. Linked originals are only read.

mod bundle;
mod calls;
mod card;
mod disk;
mod facts;
mod look;
mod mp4;
mod ops;
mod query;
mod sound;
mod store;
mod take;
mod thumbs;
mod tidy;
pub mod uses;

pub use facts::has_sound;
pub use look::Look;
pub use store::{KEEP_FREE, Library, LoraFinder, Options};
pub use tidy::DELETED_DAYS;

pub type Result<T, E = graft_types::AssetError> = std::result::Result<T, E>;

#[cfg(test)]
mod tests;
