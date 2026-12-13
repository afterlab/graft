//! The compiler's `Folder` over the pure Rust nodes: the same code the engine runs, fed constants.

use crate::BankSource;
use crate::value::{RValue, RustCtx};
use graft_compile::{Folder, PlanNode};
use graft_types::*;
use std::collections::BTreeMap;

/// Folds `graft.std` nodes whose inputs are constant. Wildcards and `RandomChoice` read their banks
/// from `banks` (the document's `banks` section and the configured folders), so build one folder per
/// compile; folding sees resolved seeds, so a changed seed gives a new text and a new cache key.
pub struct StdFolder {
    banks: BankSource,
}

impl StdFolder {
    pub fn new(banks: BankSource) -> Self {
        Self { banks }
    }

    pub fn banks(&self) -> &BankSource {
        &self.banks
    }

    fn entry(node: &PlanNode) -> Option<&str> {
        node.spec
            .implementations
            .iter()
            .find(|i| i.worker == WorkerKind::Rust)
            .map(|i| i.entry.as_str())
    }
}

fn values(inputs: &BTreeMap<PortName, ConstValue>) -> BTreeMap<PortName, RValue> {
    inputs
        .iter()
        .map(|(p, v)| (p.clone(), RValue::from_const(v)))
        .collect()
}

impl Folder for StdFolder {
    fn fold(
        &self,
        node: &PlanNode,
        inputs: &BTreeMap<PortName, ConstValue>,
    ) -> Result<Option<BTreeMap<PortName, ConstValue>>, String> {
        let Some(imp) = Self::entry(node).and_then(crate::node) else {
            return Ok(None);
        };
        if !imp.spec().pure {
            return Ok(None);
        }
        let path = node.path.to_string();
        let ctx = RustCtx::new(&path, &self.banks, &|| false);
        let outputs = imp
            .run(&ctx, values(inputs))
            .map_err(|e| format!("{}: {e}", node.spec.title))?;
        outputs
            .into_iter()
            .map(|(p, v)| v.to_const().map(|c| (p, c)))
            .collect::<Option<BTreeMap<_, _>>>()
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "{} produced a value that is not a constant",
                    node.spec.title
                )
            })
    }

    fn want(
        &self,
        node: &PlanNode,
        eager: &BTreeMap<PortName, ConstValue>,
    ) -> Option<Vec<PortName>> {
        Some(
            Self::entry(node)
                .and_then(crate::node)?
                .want(&values(eager)),
        )
    }
}
