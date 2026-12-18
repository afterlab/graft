//! Values and the node interface shared by the folder and the engine.

use crate::BankSource;
use crate::args::Args;
use graft_types::*;
use std::collections::BTreeMap;

/// Opaque handle to a value that lives in a worker; Rust nodes may route it (Switch, ListIndex,
/// MakeList) without its bytes ever reaching the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HandleId(pub u64);

#[derive(Clone, Debug, PartialEq)]
pub enum RValue {
    Const(ConstValue),
    Handle { id: HandleId, ty: Type },
    List(Vec<RValue>),
}

impl RValue {
    /// A constant as a run-time value; constant lists become `List`, so both forms of one list agree.
    pub fn from_const(c: &ConstValue) -> Self {
        match c {
            ConstValue::List(items) => Self::List(items.iter().map(Self::from_const).collect()),
            c => Self::Const(c.clone()),
        }
    }

    /// The constant behind this value, if it holds no handle.
    pub(crate) fn to_const(&self) -> Option<ConstValue> {
        match self {
            Self::Const(c) => Some(c.clone()),
            Self::Handle { .. } => None,
            Self::List(items) => items
                .iter()
                .map(Self::to_const)
                .collect::<Option<Vec<_>>>()
                .map(ConstValue::List),
        }
    }

    pub fn string(s: impl Into<String>) -> Self {
        Self::Const(ConstValue::String(s.into()))
    }
}

/// Context for one Rust node execution.
pub struct RustCtx<'a> {
    pub node_path: &'a str,
    /// Wildcard banks: the document's `banks` section, then the configured folders.
    pub banks: &'a BankSource,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    /// The session's temporary folder, where preview nodes write their files (`None` while folding).
    pub temp_dir: Option<&'a std::path::Path>,
    /// The `ValueMeta` JSON of a worker value behind a handle (shapes, arch, model summary), so a
    /// node can describe a value without pulling its bytes to the host.
    pub describe: Option<&'a (dyn Fn(HandleId) -> Option<serde_json::Value> + Sync)>,
    /// Shows what a long-running node is doing on its card and in the queue ("waiting 30 s: the server
    /// asked to slow down"); `None` while folding.
    pub activity: Option<&'a (dyn Fn(&str) + Sync)>,
}

impl<'a> RustCtx<'a> {
    /// Shows `what` as the node's activity (nothing while folding).
    pub fn report(&self, what: &str) {
        if let Some(f) = self.activity {
            f(what);
        }
    }

    /// A context without a temporary folder or value descriptions (folding, demos).
    pub fn new(
        node_path: &'a str,
        banks: &'a BankSource,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Self {
        Self {
            node_path,
            banks,
            cancelled,
            temp_dir: None,
            describe: None,
            activity: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("{0}")]
    Invalid(String),
    #[error("cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Outputs = BTreeMap<PortName, RValue>;

/// A node's Rust implementation: the inputs (lazy ones only once `want` asked for them) to the outputs.
pub type RunFn = fn(&RustCtx<'_>, &Args<'_>) -> Result<Outputs, NodeError>;
/// For lazy-input nodes: which lazy inputs to evaluate given the eager ones.
pub type WantFn = fn(&Args<'_>) -> Vec<PortName>;

/// A node implemented in Rust (`worker: "rust"` in its manifest).
pub struct RustNode {
    pub spec: NodeSpec,
    pub run: RunFn,
    pub want: Option<WantFn>,
}

impl RustNode {
    pub fn spec(&self) -> &NodeSpec {
        &self.spec
    }

    pub fn run(
        &self,
        ctx: &RustCtx<'_>,
        inputs: BTreeMap<PortName, RValue>,
    ) -> Result<Outputs, NodeError> {
        if (ctx.cancelled)() {
            return Err(NodeError::Cancelled);
        }
        (self.run)(ctx, &Args(&inputs))
    }

    pub fn want(&self, eager: &BTreeMap<PortName, RValue>) -> Vec<PortName> {
        self.want.map_or_else(Vec::new, |w| w(&Args(eager)))
    }
}
