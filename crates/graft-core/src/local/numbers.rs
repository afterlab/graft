//! What memory and disks hold, and freeing some of it (`memory`).

use super::LocalEngine;
use crate::{MemoryAsk, MemoryReport, Result, not_built};

impl LocalEngine {
    pub(super) async fn numbers(&self, _req: MemoryAsk) -> Result<MemoryReport> {
        Err(not_built("memory"))
    }
}
