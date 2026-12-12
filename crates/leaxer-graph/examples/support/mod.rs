//! Shared by the edit demos: fixture node specs and a transaction builder.
#![allow(dead_code)]

mod build;
mod fixtures;
mod group;

pub use build::transaction_from;
pub use fixtures::Fixtures;
pub use group::group_with_layout;

use leaxer_graph::{GraphDoc, LoadReport, Session};
use std::sync::Arc;

/// A session over the fixture specs and models.
pub fn session(doc: GraphDoc) -> (Session, LoadReport) {
    let fx = Arc::new(Fixtures::load());
    Session::new(doc, fx.clone(), fx)
}
