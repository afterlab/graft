//! Picture sizes. A node that makes a latent of a `width` x `height` (`EmptyLatent`, `WanImageToVideo`)
//! is asked for an exact size, by a preset, by the two numbers or by an interface input bound to either.
//! When the family cannot sample that size (1080 is no multiple of 16) the compiler samples the next
//! valid one and has the decoder crop it back (`graft-compile`, `sizes`); this module reads what was asked.
//!
//! An interface input bound to a node's size preset (a String input with a `custom` choice beside Int
//! `width` and `height` inputs) also takes any `WxH` within the node's width and height limits.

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

/// The exact size a node is asked for, when it makes a latent of a given size: the preset's, or its
/// `width` and `height`. `value` gives an input's constant. `None` for any other node, for a size that is
/// wired, and for a node that hands its size on (`width` and `height` outputs: what follows scales to it).
pub fn asked_size<'a>(
    spec: &'a NodeSpec,
    value: impl Fn(&'a PortSpec) -> Option<&'a Value>,
) -> Option<(u32, u32)> {
    let latent = |t: &TypeExpr| {
        matches!(
            t,
            TypeExpr::Concrete(Type::Latent(_))
                | TypeExpr::ArchVar {
                    ctor: ArchCtor::Latent,
                    ..
                }
        )
    };
    if !spec.outputs.iter().any(|o| latent(&o.ty))
        || spec.outputs.iter().any(|o| o.name.as_str() == "width")
    {
        return None;
    }
    let side = |name: &str| {
        let p = spec.inputs.iter().find(|p| p.name.as_str() == name)?;
        matches!(p.ty.concrete(), Some(Type::Int)).then_some(p)
    };
    let (w, h) = (side("width")?, side("height")?);
    for p in &spec.inputs {
        let choices = &p.constraints.choices;
        if is_preset(choices) {
            match value(p)?.as_str()? {
                "custom" => {}
                preset => return parse_size(preset),
            }
        } else if choices.iter().any(|c| c == "to_size") && value(p)?.as_str()? != "to_size" {
            return None; // scaled by a factor: the size asked for is the one upstream
        }
    }
    let px = |p| u32::try_from(value(p)?.as_u64()?).ok().filter(|n| *n > 0);
    Some((px(w)?, px(h)?))
}

/// The input that chooses a size from a list, or `custom` for width and height.
pub fn size_preset(spec: &NodeSpec) -> Option<&PortSpec> {
    spec.inputs
        .iter()
        .find(|p| is_preset(&p.constraints.choices))
}

fn is_preset(choices: &[String]) -> bool {
    choices.iter().any(|c| c == "custom")
        && choices.iter().any(|c| parse_size(c).is_some())
        && choices
            .iter()
            .all(|c| c == "custom" || parse_size(c).is_some())
}

/// The choices to offer on a node's size preset when its family is not made for all of them
/// (`LatentSpec.max_pixels`); the chosen one stays in the list. `None`: offer every choice. `value` gives
/// an input's constant.
pub fn offered_sizes<'a>(
    spec: &'a NodeSpec,
    port: &'a PortSpec,
    specs: &dyn SpecSource,
    value: impl Fn(&'a PortSpec) -> Option<&'a Value>,
) -> Option<Vec<String>> {
    let choices = &port.constraints.choices;
    if !is_preset(choices) {
        return None;
    }
    let most = spec
        .type_params
        .iter()
        .find_map(|t| match &t.bind {
            Some(BindRule::FromInput(p)) => spec.input_port(p),
            _ => None,
        })
        .and_then(|p| value(p)?.as_str().filter(|s| ArchId::is_valid(s)))
        .and_then(|a| specs.latent(&ArchId::new(a))?.max_pixels)?;
    let set = value(port).and_then(Value::as_str);
    let fits = |c: &str| parse_size(c).is_none_or(|(w, h)| u64::from(w) * u64::from(h) <= most);
    let list = choices.iter().filter(|c| set == Some(*c) || fits(c));
    Some(list.cloned().collect())
}

/// The installed spec of a plugin node type (newest compatible minor).
pub fn spec_of(specs: &dyn SpecSource, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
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
/// `custom` with width and height. A `crop_to` the document sets downstream was for another size: it is
/// emptied, so the compiler works it out again. `None` when the value is not `WxH` or a bound port is not
/// a size preset (the value is then set as it is).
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
        set_crops(doc, specs, &input.bind)
            .into_iter()
            .map(|to| (to, json!(""))),
    );
    Some(Ok(sets))
}

/// The `crop_to` inputs the document sets on the first nodes downstream of the bound nodes that have one
/// (root scope).
fn set_crops(doc: &GraphDoc, specs: &dyn SpecSource, from: &[InPortRef]) -> Vec<InPortRef> {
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
                if matches!(node.inputs.get(&crop), Some(Input::Const { value }) if value.as_str().is_some_and(|s| !s.trim().is_empty()))
                {
                    out.push(InPortRef {
                        node: cid.clone(),
                        port: crop.clone(),
                    });
                }
            } else {
                queue.push(cid.clone());
            }
        }
    }
    out
}
