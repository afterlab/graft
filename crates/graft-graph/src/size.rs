//! Size inputs. An interface input bound to a node's size preset (a String input with a `custom` choice
//! beside Int `width` and `height` inputs, as `EmptyLatent` has) also takes any `WxH` within the
//! node's width and height limits. The exact size also goes to the `crop_to` input of the decoders
//! downstream, so a size the model cannot sample directly is sampled at the next valid size up and
//! cropped back.

use crate::{GraphDoc, Input, InterfaceInput, InterfacePort, Scope, SpecSource, check_const};
use graft_types::*;
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

/// The decoder input that receives the exact size (`VAEDecode.crop_to`).
pub const CROP_PORT: &str = "crop_to";

/// `"1920x1080"` (also `×`) as width and height.
pub fn parse_size(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once(['x', 'X', '×'])?;
    let (w, h) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// A String interface input whose choices are sizes (`WxH`, maybe `custom`): one that takes any `WxH`.
pub fn is_size_input(port: &InterfacePort) -> bool {
    let c = &port.constraints.choices;
    matches!(port.ty.concrete(), Some(Type::String))
        && c.iter().any(|s| parse_size(s).is_some())
        && c.iter().all(|s| s == "custom" || parse_size(s).is_some())
}

/// The installed spec of a plugin node type (newest compatible minor).
fn spec_of(specs: &dyn SpecSource, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
    let NodeTypeRef::Plugin {
        plugin,
        version,
        name,
    } = ty
    else {
        return None;
    };
    specs.spec(ty).or_else(|| {
        specs
            .versions(plugin, name)
            .into_iter()
            .filter(|s| s.version.major == version.major && s.version.minor >= version.minor)
            .max_by_key(|s| s.version.minor)
    })
}

/// The node inputs a size value sets: per bound preset the preset itself when the node offers it, else
/// `custom` with width and height; then the size on every `crop_to` input downstream. `None` when the
/// value is not `WxH` or a bound port is not a size preset (the value is then set as it is).
pub fn size_overrides(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    input: &InterfaceInput,
    value: &Value,
) -> Option<Result<Vec<(InPortRef, Value)>, String>> {
    let text = value.as_str()?;
    let (w, h) = parse_size(text)?;
    if input.bind.is_empty() {
        return None;
    }
    let exact = format!("{w}x{h}");
    let mut sets = Vec::new();
    for b in &input.bind {
        let spec = spec_of(specs, &doc.node(&Scope::Root, &b.node)?.ty)?;
        let preset = spec.input_port(&b.port)?;
        let side = |n: &str| spec.inputs.iter().find(|p| p.name.as_str() == n);
        let (Some(wp), Some(hp)) = (side("width"), side("height")) else {
            return None;
        };
        if !preset.constraints.choices.iter().any(|c| c == "custom") {
            return None;
        }
        if preset.constraints.choices.contains(&exact) {
            sets.push((b.clone(), json!(exact)));
            continue;
        }
        for (p, n) in [(wp, w), (hp, h)] {
            if let Err(e) = check_const(Some(&Type::Int), p, &json!(n)) {
                return Some(Err(format!("size {exact}: {} {e}", p.name)));
            }
        }
        let at = |p: &PortSpec| InPortRef {
            node: b.node.clone(),
            port: p.name.clone(),
        };
        sets.push((b.clone(), json!("custom")));
        sets.push((at(wp), json!(w)));
        sets.push((at(hp), json!(h)));
    }
    sets.extend(
        crop_ports(doc, specs, &input.bind)
            .into_iter()
            .map(|to| (to, json!(exact))),
    );
    Some(Ok(sets))
}

/// The `crop_to` inputs of the first nodes downstream of the bound nodes that have one (root scope).
fn crop_ports(doc: &GraphDoc, specs: &dyn SpecSource, from: &[InPortRef]) -> Vec<InPortRef> {
    let Some(nodes) = doc.scope_nodes(&Scope::Root) else {
        return Vec::new();
    };
    let crop = PortName::new(CROP_PORT);
    let mut seen: BTreeSet<NodeId> = from.iter().map(|b| b.node.clone()).collect();
    let mut queue: Vec<NodeId> = seen.iter().cloned().collect();
    let mut out = Vec::new();
    while let Some(id) = queue.pop() {
        for (cid, node) in nodes.iter() {
            let fed = node
                .inputs
                .values()
                .any(|i| matches!(i, Input::Link { from } if from.node == id));
            if !fed || !seen.insert(cid.clone()) {
                continue;
            }
            if spec_of(specs, &node.ty).is_some_and(|s| s.input_port(&crop).is_some()) {
                out.push(InPortRef {
                    node: cid.clone(),
                    port: crop.clone(),
                });
            } else {
                queue.push(cid.clone());
            }
        }
    }
    out
}
