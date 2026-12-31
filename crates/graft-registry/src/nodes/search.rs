//! Node search: free text plus the `accepts` / `produces` type filters the palette and MCP use.

use super::{NodeQuery, NodeRegistry, NodeSummary};
use crate::RegistryError;
use graft_types::*;

/// Manifest nodes and plugin subgraph nodes (`FaceDetailer`); `models` types the ports of the latter.
pub fn run(
    reg: &NodeRegistry,
    q: &NodeQuery,
    models: &dyn graft_graph::ModelTypes,
) -> Result<Vec<NodeSummary>, RegistryError> {
    let accepts = parse_type(q.accepts.as_deref(), "accepts")?;
    let produces = parse_type(q.produces.as_deref(), "produces")?;
    // Paths are kebab case; `loaders/diffusion_model` is the same path.
    let path = |c: &str| c.to_lowercase().replace('_', "-");
    let category = q.category.as_deref().map(path);

    let mut hits: Vec<(u32, NodeSummary)> = Vec::new();
    let subgraphs = reg.subgraph_specs(models);
    for (plugin, spec) in reg
        .latest_nodes()
        .chain(subgraphs.iter().map(|(p, s)| (p, s)))
    {
        if spec.deprecated.is_some() {
            continue;
        }
        if let Some(c) = &category {
            let have = path(&spec.category);
            if have != *c && !have.starts_with(&format!("{c}/")) {
                continue;
            }
        }
        if accepts.as_ref().is_some_and(|t| !accepts_type(spec, t))
            || produces.as_ref().is_some_and(|t| !produces_type(spec, t))
        {
            continue;
        }
        let Some(score) = rank(spec, &q.query) else {
            continue;
        };
        let ty = NodeTypeRef::Plugin {
            plugin: plugin.clone(),
            version: spec.version,
            name: spec.id.clone(),
        };
        hits.push((
            score,
            NodeSummary {
                ty: ty.to_string(),
                title: spec.title.clone(),
                category: spec.category.clone(),
                description: spec.description.clone(),
                signature: signature(spec),
                aliases: spec.aliases.clone(),
            },
        ));
    }
    hits.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.title.cmp(&b.1.title))
            .then_with(|| a.1.ty.cmp(&b.1.ty))
    });
    let limit = q.limit.map_or(usize::MAX, |l| l as usize);
    Ok(hits.into_iter().take(limit).map(|(_, s)| s).collect())
}

fn parse_type(text: Option<&str>, what: &str) -> Result<Option<Type>, RegistryError> {
    text.map(|t| {
        t.parse::<Type>()
            .map_err(|e| RegistryError::Invalid(format!("{what}: {e}")))
    })
    .transpose()
}

/// How well a node answers a search, `None` when a word of it appears nowhere: the window and MCP order by this. The title
/// as it was typed comes first ("load image"), then the node that had this name before or has it in ComfyUI ("load
/// diffusion model", "UNETLoader"), then titles and keywords that go on from there.
pub fn rank(spec: &NodeSpec, query: &str) -> Option<u32> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let phrase = words.join(" ");
    let score = score(spec, &words)?;
    if phrase.is_empty() {
        return Some(score);
    }
    let squash = |s: &str| s.to_lowercase().replace([' ', '-', '_'], "");
    let typed = squash(&phrase);
    let title = spec.title.to_lowercase();
    let names = || {
        let class = spec.comfy.iter().map(|c| &c.class_type);
        spec.aliases.iter().chain(class).map(|n| squash(n))
    };
    let bonus = if title == phrase {
        1000
    } else if names().any(|n| n == typed) {
        500
    } else if title.starts_with(&phrase) || spec.keywords.iter().any(|k| squash(k) == typed) {
        50
    } else {
        0
    };
    let begins = names().any(|n| n.starts_with(&typed));
    // One word found in the name says more than the same word among the keywords or in the description. Several words
    // are a phrase, which the names a node had before and its keywords answer above ("load model").
    let named = words.len() == 1 && title.contains(phrase.as_str());
    Some(score + bonus + if begins { 25 } else { 0 } + if named { 120 } else { 0 })
}

/// Every word must appear somewhere; the score favours id and title hits.
fn score(spec: &NodeSpec, words: &[String]) -> Option<u32> {
    if words.is_empty() {
        return Some(0);
    }
    let id = spec.id.to_lowercase();
    let title = spec.title.to_lowercase();
    let category = spec.category.to_lowercase();
    let description = spec.description.to_lowercase();
    // Other names for the node: its keywords, the ids it had before and its ComfyUI class, also without spaces ("ultimate sd upscale").
    let aliases: Vec<String> = spec
        .keywords
        .iter()
        .chain(&spec.aliases)
        .map(|k| k.to_lowercase())
        .chain(spec.comfy.iter().map(|c| c.class_type.to_lowercase()))
        .collect();
    let squashed: Vec<String> = aliases
        .iter()
        .map(|a| a.replace([' ', '-', '_'], ""))
        .collect();
    // Port ids and their labels: a port is found by the words it has now and by the id it always had.
    let ports: String = spec
        .inputs
        .iter()
        .flat_map(|p| [Some(p.name.as_str()), p.label.as_deref()])
        .chain(
            spec.outputs
                .iter()
                .flat_map(|p| [Some(p.name.as_str()), p.label.as_deref()]),
        )
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut total = 0;
    for w in words {
        let s = if id == *w || title == *w {
            100
        } else if title.starts_with(w.as_str()) || id.starts_with(w.as_str()) {
            60
        } else if aliases.iter().chain(&squashed).any(|a| a == w) {
            90
        } else if aliases
            .iter()
            .chain(&squashed)
            .any(|a| a.starts_with(w.as_str()))
        {
            55
        } else if title.contains(w.as_str()) || id.contains(w.as_str()) {
            40
        } else if aliases
            .iter()
            .chain(&squashed)
            .any(|a| a.contains(w.as_str()))
        {
            35
        } else if category.contains(w.as_str()) {
            15
        } else if ports.contains(w.as_str()) {
            10
        } else if description.contains(w.as_str()) {
            5
        } else {
            return None;
        };
        total += s;
    }
    Some(total)
}

/// Some input could take a value of type `t` (a link is allowed, including coercions and maps).
fn accepts_type(spec: &NodeSpec, t: &Type) -> bool {
    let env = Bindings::for_spec(spec);
    spec.inputs
        .iter()
        .filter(|p| !p.const_only)
        .any(|p| connectable(t, &p.ty, &env).is_allowed())
}

/// Some output could be used as a `t`.
fn produces_type(spec: &NodeSpec, t: &Type) -> bool {
    spec.outputs.iter().any(|o| output_yields(spec, &o.ty, t))
}

fn output_yields(spec: &NodeSpec, out: &TypeExpr, want: &Type) -> bool {
    match out {
        TypeExpr::Concrete(c) => {
            c == want
                || assignable(
                    c,
                    &TypeExpr::Concrete(want.clone()),
                    &mut Bindings::default(),
                )
                .is_ok_and(|co| co != Coercion::ImplicitMap)
        }
        TypeExpr::ArchVar { ctor, bound, .. } => want
            .arch_parts()
            .is_some_and(|(c, a)| c == *ctor && bound.as_ref().is_none_or(|b| a.is_within(b))),
        TypeExpr::Var(v) => {
            let one_of = spec
                .type_params
                .iter()
                .find(|p| &p.name == v)
                .and_then(|p| match &p.kind {
                    TypeParamKind::Type { one_of } if !one_of.is_empty() => Some(one_of),
                    _ => None,
                });
            one_of.is_none_or(|set| set.contains(want))
        }
        TypeExpr::List(elem) => {
            matches!(want, Type::List(inner) if output_yields(spec, elem, inner))
        }
    }
}

/// `model: Model<A>, positive: Conditioning<A>, seed?: Seed -> latent: Latent<A>`.
pub fn signature(spec: &NodeSpec) -> String {
    let inputs: Vec<String> = spec
        .inputs
        .iter()
        .map(|p| {
            let mark = if p.variadic.is_some() {
                "..."
            } else if p.optional {
                "?"
            } else {
                ""
            };
            format!("{}{mark}: {}", p.name, p.ty)
        })
        .collect();
    let outputs: Vec<String> = spec
        .outputs
        .iter()
        .map(|o| format!("{}: {}", o.name, o.ty))
        .collect();
    format!("{} -> {}", inputs.join(", "), outputs.join(", "))
}
