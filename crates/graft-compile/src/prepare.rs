//! Step 1 (document level): declarative migrations of older majors, interface overrides
//! (`RunRequest.inputs`) and `node:port` overrides (`RunRequest.set`), applied to a working copy.

use crate::CompileOptions;
use crate::diags::Diags;
use graft_graph::{GraphDoc, Input, Scope, Severity, SpecSource, check_const, migrate_document};
use graft_types::*;
use serde_json::{Value, json};

pub(crate) fn prepare(
    doc: &mut GraphDoc,
    specs: &dyn SpecSource,
    opts: &CompileOptions<'_>,
    diags: &mut Diags,
) {
    for (scope, node, before) in migrate_document(doc, specs) {
        let msg = format!("{node} in {scope} was upgraded from {before}");
        diags.root(Severity::Info, "migration.applied", msg, None);
    }
    for (name, value) in &opts.inputs {
        let Some(input) = doc
            .interface
            .inputs
            .iter()
            .find(|i| &i.port.name == name)
            .cloned()
        else {
            diags.root(
                Severity::Error,
                "interface.bind",
                format!("the graph has no interface input {name}"),
                Some(name),
            );
            continue;
        };
        // A size input also takes any `WxH` the bound node supports (`graft_graph::size`).
        if let Some(sets) = graft_graph::size::size_overrides(doc, specs, &input, value) {
            match sets {
                Ok(sets) => sets.iter().for_each(|(to, v)| set(doc, to, v, diags)),
                Err(e) => diags.root(
                    Severity::Error,
                    "type.mismatch",
                    format!("interface input {name}: {e}"),
                    Some(name),
                ),
            }
            continue;
        }
        let port: PortSpec = serde_json::from_value(
            json!({"name": name, "ty": input.port.ty, "constraints": input.port.constraints,
            "widget": input.port.widget}),
        )
        .expect("an interface port is always a valid port spec");
        // A bare number for a Seed input (`graft run --input seed=7`) is that seed, fixed.
        let fixed;
        let value = match (input.port.ty.concrete(), value.as_u64()) {
            (Some(Type::Seed), Some(n)) => {
                fixed = json!({"mode": "fixed", "value": n});
                &fixed
            }
            _ => value,
        };
        if let Err(e) = check_const(input.port.ty.concrete(), &port, value) {
            diags.root(
                Severity::Error,
                "type.mismatch",
                format!("interface input {name}: {e}"),
                Some(name),
            );
            continue;
        }
        for b in &input.bind {
            set(doc, b, value, diags);
        }
    }
    for (to, value) in &opts.set {
        set(doc, to, value, diags);
    }
}

fn set(doc: &mut GraphDoc, to: &InPortRef, value: &Value, diags: &mut Diags) {
    match doc.node_mut(&Scope::Root, &to.node) {
        Some(node) => {
            node.inputs.insert(
                to.port.clone(),
                Input::Const {
                    value: value.clone(),
                },
            );
        }
        None => diags.root(
            Severity::Error,
            "interface.bind",
            format!("{to} does not exist"),
            Some(&to.port),
        ),
    }
}
