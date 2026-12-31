//! Document-level ops: wildcard banks and the graph interface (recipes, MCP recipe tools).

use super::*;
use crate::constant::check_const;

pub(super) fn set_bank(
    w: &mut Work,
    name: &str,
    bank: &Option<Bank>,
) -> Result<Inverse, EditError> {
    if name.is_empty() {
        return Err(w.bad("a bank needs a name"));
    }
    let prev = match bank {
        Some(b) => w.doc.banks.insert(name.to_owned(), b.clone()),
        None => w.doc.banks.remove(name),
    };
    Ok(vec![EditOp::SetBank {
        name: name.to_owned(),
        bank: prev,
    }])
}

/// Another version or asset for a name that is bound already takes its place.
pub(super) fn bind_asset(
    w: &mut Work,
    name: &str,
    id: &AssetId,
    version: u32,
    asset: &Option<AssetBinding>,
) -> Result<Inverse, EditError> {
    let known = asset
        .as_ref()
        .filter(|b| b.id == *id && b.version == version);
    let Some(binding) = known.cloned() else {
        return Err(w.bad(format!(
            "there is no asset {id} with a version {version} on this PC"
        )));
    };
    let name = asset_names::check_name(name).map_err(|e| w.bad(e))?;
    let old = crate::assets::entry(&w.doc.assets, &name).map(|(n, _)| n.clone());
    let previous = old.and_then(|n| w.doc.assets.remove(&n).map(|b| (n, b)));
    w.doc.assets.insert(name.clone(), binding);
    let mut undo = vec![EditOp::UnbindAsset { name }];
    undo.extend(previous.map(|(name, b)| EditOp::BindAsset {
        name,
        id: b.id.clone(),
        version: b.version,
        asset: Some(b),
    }));
    Ok(undo)
}

pub(super) fn unbind_asset(w: &mut Work, name: &str) -> Result<Inverse, EditError> {
    let old = crate::assets::entry(&w.doc.assets, name).map(|(n, _)| n.clone());
    let Some((name, b)) = old.and_then(|n| w.doc.assets.remove(&n).map(|b| (n, b))) else {
        return Err(w.bad(format!("this workflow has no asset called @{name}")));
    };
    Ok(vec![EditOp::BindAsset {
        name,
        id: b.id.clone(),
        version: b.version,
        asset: Some(b),
    }])
}

/// A root node port must exist for an interface bind or output to point at it.
fn root_in_port(w: &Work, r: &InPortRef) -> Result<PortSpec, EditError> {
    let typer = w.typer();
    let (_, spec) = typer.node_spec(&Scope::Root, &r.node)?;
    spec.input_port(&r.port)
        .cloned()
        .ok_or_else(|| EditError::UnknownPort {
            node: r.node.clone(),
            port: r.port.clone(),
        })
}

pub(super) fn expose_input(w: &mut Work, input: &InterfaceInput) -> Result<Inverse, EditError> {
    let name = &input.port.name;
    if w.doc.interface.inputs.iter().any(|i| &i.port.name == name) {
        return Err(EditError::DuplicateId {
            id: name.to_string(),
        });
    }
    if !w.trusted {
        match input.port.ty.concrete() {
            Some(t) if t.is_constant_capable() => {}
            _ => {
                return Err(EditError::InterfaceType {
                    name: name.clone(),
                    ty: input.port.ty.to_string(),
                });
            }
        }
        let ty = input.port.ty.concrete().expect("checked above");
        for bind in &input.bind {
            let port = root_in_port(w, bind)?;
            let bound = w.typer().typing(&Scope::Root, &bind.node).and_then(|t| {
                t.inputs
                    .iter()
                    .find(|(n, _)| n.as_str() == bind.port.base())
                    .and_then(|(_, t)| t.clone())
            });
            if let Some(bound) = bound
                && let Err(m) = assignable(
                    ty,
                    &TypeExpr::Concrete(bound.clone()),
                    &mut Bindings::default(),
                )
            {
                return Err(w.bad(format!(
                    "interface input {name} is {ty} but {bind} takes {bound}: {m}"
                )));
            }
            if let Some(default) = &input.port.default {
                check_const(input.port.ty.concrete(), &port, default)
                    .map_err(|p| w.bad(format!("default of {name}: {p}")))?;
            }
        }
    }
    w.doc.interface.inputs.push(input.clone());
    Ok(vec![EditOp::UnexposeInput { name: name.clone() }])
}

pub(super) fn unexpose_input(w: &mut Work, name: &PortName) -> Result<Inverse, EditError> {
    let undo = EditOp::Restore {
        scopes: Vec::new(),
        interface: Some(w.doc.interface.clone()),
    };
    let before = w.doc.interface.inputs.len();
    w.doc.interface.inputs.retain(|i| &i.port.name != name);
    if w.doc.interface.inputs.len() == before {
        return Err(w.bad(format!("no interface input named {name}")));
    }
    Ok(vec![undo])
}

pub(super) fn expose_output(w: &mut Work, output: &InterfaceOutput) -> Result<Inverse, EditError> {
    if w.doc
        .interface
        .outputs
        .iter()
        .any(|o| o.name == output.name)
    {
        return Err(EditError::DuplicateId {
            id: output.name.to_string(),
        });
    }
    if !w.trusted {
        let typer = w.typer();
        let (_, spec) = typer.node_spec(&Scope::Root, &output.from.node)?;
        if !spec.outputs.iter().any(|o| o.name == output.from.port) {
            return Err(typer.no_output(&Scope::Root, &output.from));
        }
    }
    w.doc.interface.outputs.push(output.clone());
    Ok(vec![EditOp::UnexposeOutput {
        name: output.name.clone(),
    }])
}

pub(super) fn unexpose_output(w: &mut Work, name: &PortName) -> Result<Inverse, EditError> {
    let undo = EditOp::Restore {
        scopes: Vec::new(),
        interface: Some(w.doc.interface.clone()),
    };
    let before = w.doc.interface.outputs.len();
    w.doc.interface.outputs.retain(|o| &o.name != name);
    if w.doc.interface.outputs.len() == before {
        return Err(w.bad(format!("no interface output named {name}")));
    }
    Ok(vec![undo])
}
