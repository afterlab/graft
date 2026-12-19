//! Step 1 (document level): migrations and old names (`migrate_document`), interface overrides
//! (`RunRequest.inputs`) and `node:port` overrides (`RunRequest.set`), applied to a working copy.

use crate::CompileOptions;
use crate::diags::Diags;
use graft_graph::loaders::settle_encoder_families;
use graft_graph::{
    GraphDoc, Input, Scope, Severity, SpecSource, check_const, current_input, migrate_document,
    raise_given,
};
use graft_types::*;
use serde_json::{Value, json};

pub(crate) fn prepare(
    doc: &mut GraphDoc,
    specs: &dyn SpecSource,
    opts: &CompileOptions<'_>,
    diags: &mut Diags,
) {
    let migrated = migrate_document(doc, specs);
    for m in &migrated {
        diags.root(Severity::Info, "migration.applied", m.message(), None);
    }
    let mut inputs = opts.inputs.clone();
    let mut sets = opts.set.clone();
    for (to, _) in &mut sets {
        *to = current_input(doc, specs, to);
    }
    raise_given(doc, &migrated, &mut inputs, &mut sets);
    for (name, value) in &inputs {
        let Some(input) = doc
            .interface
            .inputs
            .iter()
            .find(|i| &i.port.name == name)
            .or_else(|| {
                let mut all = doc.interface.inputs.iter();
                all.find(|i| i.port.aliases.contains(name))
            })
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
        let value = &input
            .port
            .constraints
            .current_choice(value)
            .unwrap_or_else(|| value.clone());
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
    for (to, value) in &sets {
        set(doc, to, value, diags);
    }
    settle_encoder_families(doc, specs, &crate::Types(opts.models));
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
