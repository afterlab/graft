//! The executor: one job's plan evaluated on demand. Each body instance (the root, a map element, a
//! loop iteration, an `If` branch, a retry attempt) evaluates a node the first time something reads
//! it, as its own task, so independent nodes and map elements run concurrently while every worker
//! task still waits its turn in the worker's run queue (`sched`).

mod body;
mod convert;
pub(crate) mod job;
mod memory;
mod node;
mod pick;
mod reach;
mod regions;
mod remesh;
mod rust;
pub(crate) mod saved;
mod store;
mod worker;

pub(crate) use body::{BodyData, Instance};
pub(crate) use job::{Cancel, JobCtx, JobState};

use crate::value::Value;
use graft_types::PortName;
use std::collections::BTreeMap;

/// A node's outputs by port.
pub(crate) type Outs = BTreeMap<PortName, Value>;

/// Why a node produced no value.
#[derive(Clone, Debug)]
pub(crate) enum Fail {
    Error {
        node: Option<String>,
        kind: String,
        message: String,
        detail: Option<String>,
    },
    Cancelled,
    /// A node whose input a region did not produce (an output fed by a side effect that did not
    /// run): the node does not run.
    Skipped,
    /// The run holds this node (`Holding`): what needs it does not run either, and that is no failure.
    Held {
        node: String,
    },
}

impl Fail {
    pub fn error(node: &str, kind: &str, message: impl Into<String>) -> Self {
        Self::Error {
            node: Some(node.to_owned()),
            kind: kind.to_owned(),
            message: message.into(),
            detail: None,
        }
    }
}
