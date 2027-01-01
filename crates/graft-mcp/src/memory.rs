//! `memory`: what memory and disks hold, and freeing some of it.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult},
};
use graft_core::MemoryAsk;
use serde_json::{Map, Value};

pub async fn memory(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::Memory = parse("memory", a)?;
    let req = MemoryAsk {
        free: a.free,
        origin: c.origin(),
    };
    Ok(Reply::json(&c.engine.memory(req).await?))
}
