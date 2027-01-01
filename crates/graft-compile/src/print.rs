//! A readable listing of a plan (`compile_demo`, `graft graph compile`): one block per node with
//! its inputs, output types, placement, resources and cache key; region bodies indented below their node.

use crate::{Body, ExecTarget, Plan, PlanInput, PlanNode, Region, RegionKind};
use graft_types::ConstValue;
use std::fmt::Write;

impl Plan {
    pub fn render(&self) -> String {
        let mut out = String::new();
        let body = Body {
            nodes: self.nodes.clone(),
            regions: self.regions.clone(),
            outputs: self.outputs.clone(),
            given: Vec::new(),
        };
        let _ = writeln!(
            out,
            "plan for graph {}: {} nodes, {} regions, {} outputs",
            self.graph_id,
            self.nodes.len(),
            self.regions.len(),
            self.outputs.len()
        );
        body.render_into(&mut out, "  ");
        if !self.seeds.is_empty() {
            let seeds: Vec<String> = self.seeds.iter().map(|(p, s)| format!("{p}={s}")).collect();
            let _ = writeln!(out, "  seeds: {}", seeds.join(", "));
        }
        for d in &self.diagnostics.0 {
            let _ = writeln!(out, "  {:?} {}: {}", d.severity, d.code, d.message);
        }
        out
    }
}

impl Body {
    pub(crate) fn render_into(&self, out: &mut String, pad: &str) {
        for (i, n) in self.nodes.iter().enumerate() {
            node(out, pad, i, n, &self.regions);
        }
        let outs: Vec<String> = self
            .outputs
            .iter()
            .map(|o| match &o.name {
                Some(name) => format!("{name} <- #{}.{}", o.node, o.port),
                None => format!("#{}.{}", o.node, o.port),
            })
            .chain((self.given.iter()).map(|(name, v)| format!("{name} <- {}", input(v))))
            .collect();
        let _ = writeln!(
            out,
            "{pad}outputs: {}",
            if outs.is_empty() {
                "none".to_owned()
            } else {
                outs.join(", ")
            }
        );
    }
}

/// The first 12 hex digits of a key, or `uncached`.
pub fn short_key(n: &PlanNode) -> String {
    n.key
        .map_or_else(|| "uncached".to_owned(), |k| k.to_string()[..12].to_owned())
}

fn node(out: &mut String, pad: &str, i: usize, n: &PlanNode, regions: &[Region]) {
    let exec = match &n.exec {
        ExecTarget::Rust { entry } => format!("rust {entry}"),
        ExecTarget::Worker { env, entry, .. } => format!("worker[{env}] {entry}"),
        ExecTarget::Region(r) => format!(
            "region {r}: {}",
            regions.get(*r).map_or_else(String::new, |r| kind(&r.kind))
        ),
    };
    let _ = writeln!(
        out,
        "{pad}#{i} {}  {}  [{exec}]  key {}",
        n.path,
        n.ty,
        short_key(n)
    );
    for (port, v) in &n.inputs {
        let coerce = n
            .coercions
            .get(port)
            .map_or_else(String::new, |c| format!("  ({c:?})"));
        let _ = writeln!(out, "{pad}     {port} = {}{coerce}", input(v));
    }
    let outs: Vec<String> = n
        .output_types
        .iter()
        .map(|(p, t)| format!("{p}: {t}"))
        .collect();
    let _ = writeln!(out, "{pad}     -> {}", outs.join(", "));
    let r = &n.resources;
    if !r.models.is_empty() || r.chain || r.vram_hint_mb.is_some() {
        let models: Vec<&str> = r
            .models
            .iter()
            .map(|m| &m.as_str()[..8.min(m.as_str().len())])
            .collect();
        let gb = r.model_bytes as f64 / 1e9;
        let chain = if r.chain { ", chain" } else { "" };
        let _ = writeln!(
            out,
            "{pad}     resources: {:?}{chain}, models [{}] {gb:.2} GB",
            r.device,
            models.join(", ")
        );
    }
    if let Some(e) = &n.effect {
        let _ = writeln!(out, "{pad}     effect: idempotency {}", &e.0[..16]);
    }
    if let ExecTarget::Region(r) = &n.exec
        && let Some(region) = regions.get(*r)
    {
        let inner = format!("{pad}   | ");
        if let RegionKind::If { otherwise, chosen } = &region.kind {
            let _ = writeln!(
                out,
                "{pad}   then{}:",
                if *chosen == Some(false) {
                    " (not taken)"
                } else {
                    ""
                }
            );
            region.body.render_into(out, &inner);
            let _ = writeln!(
                out,
                "{pad}   else{}:",
                if *chosen == Some(true) {
                    " (not taken)"
                } else {
                    ""
                }
            );
            otherwise.render_into(out, &inner);
        } else {
            region.body.render_into(out, &inner);
        }
    }
}

fn kind(k: &RegionKind) -> String {
    match k {
        RegionKind::Map { over } => format!(
            "map over [{}]",
            over.iter()
                .map(|p| p.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        RegionKind::Loop => "loop".into(),
        RegionKind::If { chosen, .. } => match chosen {
            Some(c) => format!("if (constant {c})"),
            None => "if".into(),
        },
        RegionKind::Retry { on_exhausted } => format!("retry (on exhausted: {on_exhausted:?})"),
    }
}

fn input(v: &PlanInput) -> String {
    match v {
        PlanInput::Const(c) => constant(c),
        PlanInput::Link { node, port } => format!("#{node}.{port}"),
        PlanInput::Lazy(inner) => format!("lazy {}", input(inner)),
        PlanInput::RegionParam(p) => format!("${p}"),
    }
}

fn constant(c: &ConstValue) -> String {
    let text = match c {
        ConstValue::ModelFile(m) => format!("model {:?} ({})", m.name, m.kind),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    if text.chars().count() > 72 {
        format!("{}…", text.chars().take(72).collect::<String>())
    } else {
        text
    }
}
