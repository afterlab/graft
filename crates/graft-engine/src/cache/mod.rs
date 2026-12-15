//! Memory and disk caches (`docs/contracts/core-api.md` §6, §8).

pub(crate) mod disk;
pub(crate) mod memory;
mod safetensors;

pub(crate) use disk::{DiskCache, Item};
pub(crate) use memory::{MemoryCache, Pins, Usage};
