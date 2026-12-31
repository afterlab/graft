//! The LoRAs of an asset: applied once on the model of each sampler the prompt goes to, as Load LoRA does.

use super::find::Found;
use super::{add, downstream};
use crate::Ctx;
use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use graft_graph::AssetLoraUse;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Families whose LoRAs change the text encoder too.
const WITH_ENCODER: [&str; 2] = ["sd15", "sdxl"];

/// What happened to the LoRAs of one asset.
#[derive(Default)]
pub(crate) struct Applied {
    pub loras: Vec<AssetLoraUse>,
    /// The trigger words of those that hold.
    pub words: Vec<String>,
    /// Why one does not.
    pub left_out: Vec<String>,
}

pub(crate) fn apply(
    cx: &Ctx<'_>,
    flat: &mut Flat,
    t: &Typed,
    encoder: Idx,
    found: &Found,
    touched: &mut BTreeSet<Idx>,
) -> Applied {
    let mut out = Applied::default();
    for lora in &found.loras {
        let mut mine = AssetLoraUse {
            name: lora.name.clone(),
            sha256: lora.sha256.clone(),
            strength: lora.strength,
            used: false,
            wired: false,
        };
        match one(cx, flat, t, encoder, lora, touched) {
            Ok(wired) => {
                (mine.used, mine.wired) = (true, wired);
                let words = lora.words.trim();
                if !words.is_empty() {
                    out.words.push(words.to_owned());
                }
            }
            Err(why) => out.left_out.push(format!(
                "@{}: the LoRA {} is not used. {why}",
                found.name, lora.name
            )),
        }
        out.loras.push(mine);
    }
    out
}

/// Whether the workflow loads it itself on every path; it is added on the others.
fn one(
    cx: &Ctx<'_>,
    flat: &mut Flat,
    t: &Typed,
    encoder: Idx,
    lora: &AssetLora,
    touched: &mut BTreeSet<Idx>,
) -> Result<bool, String> {
    let family = ArchId::new(lora.family.as_str());
    let is_model = |ty: &TypeExpr| {
        matches!(
            ty,
            TypeExpr::ArchVar {
                ctor: ArchCtor::Model,
                ..
            } | TypeExpr::Concrete(Type::Model(_))
        )
    };
    let mut samplers: Vec<(Idx, PortName)> = Vec::new();
    for (i, _) in downstream(flat, encoder) {
        let models = flat.nodes[i].spec.inputs.iter().filter(|p| is_model(&p.ty));
        for p in models {
            if flat.nodes[i].inputs.contains_key(&p.name)
                && !samplers.contains(&(i, p.name.clone()))
            {
                samplers.push((i, p.name.clone()));
            }
        }
    }
    if samplers.is_empty() {
        return Err("No sampler reads this prompt here".into());
    }
    let reference = ModelRef {
        sha256: Some(lora.sha256.clone()),
        name: lora.name.clone(),
        kind: ModelKind::new("lora"),
        arch: None,
        size: None,
        folder: false,
        sources: Vec::new(),
    };
    let installed = cx
        .model(&reference)
        .is_some_and(|m| m.sha256 == lora.sha256);
    // Everything is looked at before anything changes.
    let mut to_add: Vec<(Idx, PortName, FIn, ArchId)> = Vec::new();
    for (i, port) in &samplers {
        let v = flat.chase(&flat.nodes[*i].inputs[port]);
        let FIn::Link(from, out) = &v else {
            return Err("Its model comes from outside this part of the workflow, where the LoRA cannot be put. Add Load LoRA behind the model".into());
        };
        let arch = match t.outs.get(*from).and_then(|o| o.get(out)) {
            Some(Type::Model(a)) => a.clone(),
            // One that this step put there.
            None if *from >= t.outs.len() => family.clone(),
            _ => return Err("The model here is not known, so it cannot be told whether the LoRA fits. Add Load LoRA behind the model".into()),
        };
        let fits = cx.opts.models.fits(&reference, &arch);
        if !fits.unwrap_or_else(|| arch.is_within(&family) || family.is_within(&arch)) {
            return Err(format!(
                "It was made for {family}, and the model here is {arch}"
            ));
        }
        if !loaded(cx, flat, &v, lora) {
            to_add.push((*i, port.clone(), v, arch));
        }
    }
    if to_add.is_empty() {
        return Ok(true);
    }
    if !installed {
        let page = lora.source.as_ref().map(|s| format!(" from {s}"));
        return Err(format!(
            "The file is not on this PC. Get it{} and put it with your LoRAs",
            page.unwrap_or_default()
        ));
    }
    let core = PluginName::new(super::CORE);
    let mut made: Vec<(FIn, Idx)> = Vec::new();
    for (sampler, port, model, arch) in to_add {
        let n = match made.iter().find(|(m, _)| *m == model) {
            Some((_, n)) => *n,
            None => {
                let mut inputs = vec![
                    (super::port("model"), model.clone()),
                    (super::port("lora"), FIn::Const(json!(reference))),
                    (
                        super::port("strength_model"),
                        FIn::Const(json!(lora.strength)),
                    ),
                ];
                let clip = super::port("clip");
                let encodes = WITH_ENCODER.contains(&arch.family());
                let source = flat.nodes[encoder]
                    .inputs
                    .get(&clip)
                    .filter(|_| encodes)
                    .map(|v| flat.chase(v));
                if let Some(clip) = &source {
                    inputs.push((super::port("clip"), clip.clone()));
                    inputs.push((
                        super::port("strength_clip"),
                        FIn::Const(json!(lora.strength)),
                    ));
                }
                let n = add(cx, flat, encoder, (&core, "LoadLoRA"), inputs)?;
                // Every prompt of this sampler is read by the changed encoder.
                if let Some(source) = source {
                    let mut readers = upstream(flat, sampler);
                    readers.insert(encoder);
                    for r in readers {
                        let node = &flat.nodes[r];
                        let encodes = super::conditioning_out(&node.spec).is_some();
                        if encodes
                            && node
                                .inputs
                                .get(&clip)
                                .is_some_and(|v| flat.chase(v) == source)
                        {
                            flat.nodes[r]
                                .inputs
                                .insert(clip.clone(), FIn::Link(n, clip.clone()));
                            touched.insert(r);
                        }
                    }
                }
                made.push((model, n));
                n
            }
        };
        flat.nodes[sampler]
            .inputs
            .insert(port, FIn::Link(n, super::port("model")));
        touched.insert(sampler);
    }
    Ok(false)
}

fn upstream(flat: &Flat, from: Idx) -> BTreeSet<Idx> {
    let mut seen = BTreeSet::new();
    let mut stack = flat.sources(from);
    while let Some(i) = stack.pop() {
        if seen.insert(i) {
            stack.extend(flat.sources(i));
        }
    }
    seen
}

/// Whether the LoRA is on the way to this model already: a node that loads the file, or a tag in a prompt.
fn loaded(cx: &Ctx<'_>, flat: &Flat, model: &FIn, lora: &AssetLora) -> bool {
    let is_handle = |ty: &TypeExpr| {
        matches!(
            ty,
            TypeExpr::ArchVar {
                ctor: ArchCtor::Model,
                ..
            } | TypeExpr::Concrete(Type::Model(_))
        )
    };
    let stem = |name: &str| {
        let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
        file.rsplit_once('.')
            .map_or(file, |(s, _)| s)
            .to_lowercase()
    };
    let tag = format!("<lora:{}", stem(&lora.name));
    let mut stack = vec![model.clone()];
    let mut seen = BTreeSet::new();
    while let Some(v) = stack.pop() {
        let FIn::Link(i, _) = flat.chase(&v) else {
            continue;
        };
        if !seen.insert(i) {
            continue;
        }
        let node = &flat.nodes[i];
        for (port, v) in &node.inputs {
            let v = flat.chase(v);
            match &v {
                FIn::Const(value) => {
                    if holds(cx, value, &lora.sha256) {
                        return true;
                    }
                    let text = value.as_str().unwrap_or_default().to_lowercase();
                    let after = text
                        .split(&tag)
                        .skip(1)
                        .any(|rest| rest.starts_with([':', '>', '.']));
                    if after {
                        return true;
                    }
                }
                v if node.spec.input_port(port).is_some_and(|p| is_handle(&p.ty)) => {
                    stack.push(v.clone())
                }
                _ => {}
            }
        }
    }
    false
}

/// A model reference to the file, also in a list.
fn holds(cx: &Ctx<'_>, value: &Value, sha: &Sha256) -> bool {
    match value {
        Value::Array(items) => items.iter().any(|v| holds(cx, v, sha)),
        Value::Object(o) if o.contains_key("kind") && o.contains_key("name") => {
            let reference = serde_json::from_value::<ModelRef>(value.clone()).ok();
            reference
                .and_then(|r| cx.model(&r))
                .is_some_and(|m| m.sha256 == *sha)
        }
        Value::Object(o) => o.values().any(|v| holds(cx, v, sha)),
        _ => false,
    }
}
