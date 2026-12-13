//! Validation of constants on ports whose declared bounds are unordered or partial.
//!
//! `cargo run -p graft-graph --example bounds_demo`: one node type with a port declared
//! `min 1.0, max 0.0` (an empty range; the manifest contract promises no ordering), one with only a
//! `max`, and one with ordered bounds. Opening a document that holds an out-of-range constant on each
//! must report `input.range` and never panic; a clamp fix is offered only where a value fits.

use graft_graph::{Diagnostic, GraphDoc, ModelTypes, Session, SpecSource};
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

const PLUGIN: &str = "demo.bounds";

struct Specs(Vec<Arc<NodeSpec>>);

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { plugin, name, .. } = ty else {
            return None;
        };
        (plugin.as_str() == PLUGIN)
            .then(|| self.0.iter().find(|s| s.id == *name).cloned())
            .flatten()
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        arch.parent()
    }
}

struct NoModels;

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

/// A node type with one Float input `x` carrying `constraints`.
fn spec(id: &str, constraints: Value) -> Arc<NodeSpec> {
    let v = json!({
        "id": id, "version": "1.0", "title": id, "category": "demo",
        "inputs": [{"name": "x", "ty": "Float", "constraints": constraints}],
        "outputs": [], "type_params": [], "implementations": [],
    });
    Arc::new(serde_json::from_value(v).unwrap_or_else(|e| panic!("spec {id}: {e}")))
}

fn show(d: &Diagnostic) {
    let at = d.node.as_ref().map(|n| n.to_string()).unwrap_or_default();
    let fix = d.fix.as_ref().map_or_else(
        || "no fix".to_owned(),
        |f| format!("fix {}", serde_json::to_string(&f.ops).unwrap_or_default()),
    );
    println!(
        "   {:<7} {:<12} {:<10} {} ({fix})",
        format!("{:?}", d.severity).to_lowercase(),
        d.code,
        at,
        d.message
    );
}

fn main() {
    let specs = Specs(vec![
        spec("Swapped", json!({"min": 1.0, "max": 0.0})),
        spec("MaxOnly", json!({"max": 0.25})),
        spec("Ordered", json!({"min": 0.0, "max": 1.0})),
    ]);
    let node = |ty: &str, x: f64| json!({"type": format!("{PLUGIN}@1.0/{ty}"), "inputs": {"x": {"value": x}}});
    let text = json!({
        "format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-00000000b0d5",
        "meta": {"title": "bounds"},
        "nodes": {"n_swapped": node("Swapped", 0.5), "n_max_only": node("MaxOnly", 0.5), "n_ordered": node("Ordered", 2.0)},
        "subgraphs": {},
    });
    let doc = GraphDoc::load(&text.to_string()).expect("document loads");
    println!(
        "Session::new over three constants out of range (Swapped min 1 max 0, MaxOnly max 0.25, Ordered 0..1):"
    );
    let (_session, report) = Session::new(doc, Arc::new(specs), Arc::new(NoModels));
    for d in &report.diagnostics.0 {
        show(d);
    }
    println!(
        "opened without a panic; {} diagnostic(s)",
        report.diagnostics.0.len()
    );
}
