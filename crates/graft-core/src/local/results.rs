//! Results by name, with what made them (`find_results`).

use super::LocalEngine;
use crate::{FoundResult, Result, ResultFind, not_built};

impl LocalEngine {
    pub(super) async fn results_of(&self, _req: ResultFind) -> Result<Vec<FoundResult>> {
        Err(not_built("find_results"))
    }
}
