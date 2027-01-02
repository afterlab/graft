//! `memory`: what memory and disks hold, and freeing some of it.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult},
};
use graft_core::{MemoryAsk, MemoryReport};
use serde_json::{Map, Value};

/// An agent reads the answer whole, so it stays short however many models are loaded.
const MOST: usize = 1_500;

pub async fn memory(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::Memory = parse("memory", a)?;
    let req = MemoryAsk {
        free: a.free,
        origin: c.origin(),
    };
    Ok(Reply::json(&short(c.engine.memory(req).await?)))
}

/// Leaves out the smallest models, and counts them, until the answer is short enough.
fn short(mut report: MemoryReport) -> MemoryReport {
    let long = |r: &MemoryReport| serde_json::to_string(r).is_ok_and(|s| s.len() > MOST);
    while long(&report) && report.models.pop().is_some() {
        report.more_models += 1;
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_core::{CardUse, DiskHolds, DiskUse, KeptResults, LoadedModel};

    #[test]
    fn many_loaded_models_are_cut_to_the_largest() {
        let model = |i: u64| LoadedModel {
            name: format!("a_model_with_a_long_name_{i:02}.safetensors"),
            bytes: 30_000_000_000 - i,
            tier: serde_json::from_value("gpu".into()).unwrap(),
            in_use: false,
        };
        let disk = |holds| DiskUse {
            holds,
            path: "D:\\Graft\\a folder with a fairly long name".into(),
            free: 900_000_000_000,
        };
        let report = MemoryReport {
            card: Some(CardUse {
                name: Some("NVIDIA GeForce RTX 4090".into()),
                ..Default::default()
            }),
            disks: vec![disk(DiskHolds::Outputs), disk(DiskHolds::Models)],
            models: (0..40).map(model).collect(),
            results: KeptResults::default(),
            ..Default::default()
        };
        let cut = short(report.clone());
        assert!(serde_json::to_string(&cut).unwrap().len() <= MOST);
        assert_eq!(cut.more_models + cut.models.len(), 40);
        assert!(cut.models.len() >= 5);
        assert_eq!(cut.models[..], report.models[..cut.models.len()]);

        let few = MemoryReport {
            models: vec![model(0)],
            ..report
        };
        assert_eq!(short(few.clone()), few);
    }
}
