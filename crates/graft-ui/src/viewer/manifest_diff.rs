//! Manifest diff: what differs between two runs, grouped the way a person asks "what changed":
//! node inputs first (the resolved graph), then seeds, models, plugins, workers, cache and timings.
//! Output file hashes always differ between two outputs and are left out.

use graft_engine::RunManifest;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    Inputs,
    Seeds,
    Models,
    Plugins,
    Workers,
    Run,
}

impl Section {
    pub fn title(self) -> &'static str {
        match self {
            Section::Inputs => "Node inputs",
            Section::Seeds => "Seeds",
            Section::Models => "Models",
            Section::Plugins => "Plugins",
            Section::Workers => "Workers",
            Section::Run => "Run",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Changed,
    /// Only the second run has it.
    Added,
    /// Only the first run has it.
    Removed,
}

#[derive(Clone, Debug)]
pub struct DiffRow {
    pub section: Section,
    pub label: String,
    pub a: Option<String>,
    pub b: Option<String>,
    pub change: Change,
}

#[derive(Clone, Debug, Default)]
pub struct ManifestDiff {
    pub rows: Vec<DiffRow>,
    /// Fields compared that were equal.
    pub same: usize,
}

/// A value as one short line: seeds read `fixed 1234`, links `from n_x:port`, long text is cut.
pub fn short(value: &Value) -> String {
    const LIMIT: usize = 72;
    let text = match value {
        Value::String(s) => s.clone(),
        Value::Object(o) if o.contains_key("from") => format!("from {}", o["from"].as_str().unwrap_or("?")),
        Value::Object(o) if o.contains_key("mode") && o.contains_key("value") => {
            format!("{} {}", o["mode"].as_str().unwrap_or("?"), short(&o["value"]))
        }
        Value::Object(o) if o.len() == 1 && o.contains_key("value") => short(&o["value"]),
        other => other.to_string(),
    };
    if text.chars().count() > LIMIT {
        let cut: String = text.chars().take(LIMIT).collect();
        format!("{cut}\u{2026}")
    } else {
        text
    }
}

type Flat = BTreeMap<String, String>;

/// What a person calls each root node of the graphs compared: its title (`titled` gives the usual one of a type),
/// with the id only when two nodes have the same one.
pub fn names(
    graphs: &[&Value],
    titled: impl Fn(&Value, &str) -> Option<String>,
) -> HashMap<String, String> {
    let mut titles: BTreeMap<String, String> = BTreeMap::new();
    for graph in graphs {
        for (id, node) in graph.get("nodes").and_then(Value::as_object).into_iter().flatten() {
            let own = node.get("title").and_then(Value::as_str).map(str::to_owned);
            let title = own.or_else(|| titled(graph, node.get("type")?.as_str()?));
            // The first graph's name stands for both.
            titles.entry(id.clone()).or_insert_with(|| title.unwrap_or_else(|| id.clone()));
        }
    }
    let mut same: HashMap<&str, usize> = HashMap::new();
    titles.values().for_each(|t| *same.entry(t).or_default() += 1);
    let name = |(id, title): (&String, &String)| {
        let name = match same[title.as_str()] > 1 && id != title {
            true => format!("{title} ({id})"),
            false => title.clone(),
        };
        (id.clone(), name)
    };
    titles.iter().map(name).collect()
}

/// A field's label with the node's name in place of its id (`n_1.seed`, `n_1 type`, `n_1 ms`, `n_1/inner`).
pub fn named_label(label: &str, names: &HashMap<String, String>) -> String {
    let end = label.find(['.', ' ', '/']).unwrap_or(label.len());
    match names.get(&label[..end]) {
        Some(name) => format!("{name}{}", &label[end..]),
        None => label.to_owned(),
    }
}

/// A value with the node's name in the link it may be (`from n_1:port`).
pub fn named_value(value: &str, names: &HashMap<String, String>) -> String {
    let link = value.strip_prefix("from ").and_then(|v| v.split_once(':'));
    match link.and_then(|(id, port)| Some((names.get(id)?, port))) {
        Some((name, port)) => format!("from {name}:{port}"),
        None => value.to_owned(),
    }
}

/// `node.input` and `node (type)` lines of the graph's root nodes.
fn flatten_inputs(graph: &Value) -> Flat {
    let mut out = Flat::new();
    let Some(nodes) = graph.get("nodes").and_then(Value::as_object) else { return out };
    for (id, node) in nodes {
        out.insert(format!("{id} type"), node.get("type").map(short).unwrap_or_default());
        if let Some(mode) = node.get("mode").and_then(Value::as_str) {
            out.insert(format!("{id} mode"), mode.to_owned());
        }
        if let Some(inputs) = node.get("inputs").and_then(Value::as_object) {
            for (name, input) in inputs {
                out.insert(format!("{id}.{name}"), short(input));
            }
        }
        if let Some(props) = node.get("props").and_then(Value::as_object) {
            for (name, value) in props {
                out.insert(format!("{id}.props.{name}"), short(value));
            }
        }
    }
    out
}

/// Input names that hold what a picture was asked for, the surest first.
const PROMPTS: [&str; 6] = ["prompt", "positive", "positive_prompt", "caption", "instruction", "text"];

/// The prompt of a run: the longest text in an input of its graph that is named like one, typed there or in the text
/// node linked to it. Never a negative one.
pub fn prompt(graph: &Value) -> Option<String> {
    let nodes = graph.get("nodes")?.as_object()?;
    let inputs = |node: &Value| node.get("inputs").and_then(Value::as_object).cloned().unwrap_or_default();
    let source = |input: &Value| Some(input.get("from")?.as_str()?.split(':').next()?.to_owned());
    // What goes into a negative input, directly or through a text encoder, is no prompt.
    let negative: std::collections::HashSet<String> = nodes
        .values()
        .flat_map(inputs)
        .filter(|(name, _)| name.contains("negative"))
        .filter_map(|(_, input)| source(&input))
        .collect();
    let text = |input: &Value| -> Option<String> {
        let typed = |input: &Value| input.get("value").and_then(Value::as_str).filter(|t| !t.trim().is_empty()).map(str::to_owned);
        typed(input).or_else(|| {
            let from = source(input).filter(|id| !negative.contains(id))?;
            inputs(nodes.get(&from)?).into_iter().filter(|(name, _)| matches!(name.as_str(), "value" | "text" | "string")).find_map(|(_, i)| typed(&i))
        })
    };
    PROMPTS.iter().find_map(|wanted| {
        let named = nodes.iter().filter(|(id, _)| !negative.contains(*id)).filter_map(|(_, node)| text(inputs(node).get(*wanted)?));
        named.max_by_key(String::len)
    })
}

fn flatten(manifest: &RunManifest) -> Vec<(Section, Flat)> {
    let seeds: Flat = manifest.seeds.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
    let models: Flat = manifest
        .models
        .iter()
        .map(|m| {
            let hash = m.sha256.as_ref().map(|h| h.to_string()).unwrap_or_default();
            let hash = hash.get(..12).unwrap_or(&hash).to_owned();
            (format!("{} {}", m.kind.as_str(), m.name), if hash.is_empty() { "unhashed".into() } else { hash })
        })
        .collect();
    let plugins: Flat =
        manifest.plugins.iter().map(|p| (p.name.clone(), format!("{} code {}", p.version, p.code_hash.get(..10).unwrap_or(&p.code_hash)))).collect();
    let workers: Flat = manifest
        .workers
        .iter()
        .flat_map(|w| {
            let env = w.env.clone();
            [
                (format!("{env} python"), w.python.clone()),
                (format!("{env} torch"), w.torch.clone()),
                (format!("{env} device"), w.device.clone()),
                (format!("{env} lock"), Some(w.lock_hash.get(..10).unwrap_or(&w.lock_hash).to_owned())),
            ]
        })
        .filter_map(|(k, v)| Some((k, v?)))
        .collect();
    let mut run: Flat = Flat::new();
    run.insert("app version".into(), manifest.app.version.clone());
    run.insert("app os".into(), manifest.app.os.clone());
    run.insert("cache hits".into(), manifest.cache.hits.to_string());
    run.insert("cache misses".into(), manifest.cache.misses.to_string());
    run.insert("total ms".into(), manifest.timings.total_ms.to_string());
    for (node, ms) in &manifest.timings.nodes {
        run.insert(format!("{node} ms"), ms.to_string());
    }
    vec![
        (Section::Inputs, flatten_inputs(&manifest.graph)),
        (Section::Seeds, seeds),
        (Section::Models, models),
        (Section::Plugins, plugins),
        (Section::Workers, workers),
        (Section::Run, run),
    ]
}

/// Every field of one manifest, for the single-output view.
pub fn describe(manifest: &RunManifest) -> Vec<(Section, String, String)> {
    flatten(manifest).into_iter().flat_map(|(s, flat)| flat.into_iter().map(move |(k, v)| (s, k, v))).collect()
}

/// Compare two manifests field by field.
pub fn diff(a: &RunManifest, b: &RunManifest) -> ManifestDiff {
    let mut out = ManifestDiff::default();
    for ((section, fa), (_, fb)) in flatten(a).into_iter().zip(flatten(b)) {
        let keys: BTreeSet<&String> = fa.keys().chain(fb.keys()).collect();
        for key in keys {
            let (va, vb) = (fa.get(key), fb.get(key));
            let change = match (va, vb) {
                (Some(x), Some(y)) if x == y => {
                    out.same += 1;
                    continue;
                }
                (Some(_), Some(_)) => Change::Changed,
                (None, Some(_)) => Change::Added,
                _ => Change::Removed,
            };
            out.rows.push(DiffRow { section, label: key.clone(), a: va.cloned(), b: vb.cloned(), change });
        }
    }
    out
}

#[cfg(test)]
mod name_tests {
    use super::{named_label, named_value, names};
    use serde_json::{Value, json};

    #[test]
    fn nodes_are_called_by_title_and_by_id_only_where_two_share_one() {
        let graph = json!({"nodes": {
            "n_seed": {"type": "std/Seed"},
            "n_a": {"type": "std/Text"},
            "n_b": {"type": "std/Text"},
            "n_mine": {"type": "std/Text", "title": "Scene"}
        }});
        let titled = |_: &Value, ty: &str| ty.strip_prefix("std/").map(str::to_owned);
        let names = names(&[&graph, &graph], titled);
        assert_eq!(named_label("n_seed.seed", &names), "Seed.seed");
        assert_eq!(named_label("n_a.value", &names), "Text (n_a).value");
        assert_eq!(named_label("n_b ms", &names), "Text (n_b) ms");
        assert_eq!(named_label("n_mine type", &names), "Scene type");
        assert_eq!(named_label("app os", &names), "app os");
        assert_eq!(named_value("from n_mine:text", &names), "from Scene:text");
        assert_eq!(named_value("from the sea: a gull", &names), "from the sea: a gull");
    }
}

#[cfg(test)]
mod prompt_tests {
    use super::prompt;
    use serde_json::json;

    #[test]
    fn the_prompt_is_the_one_asked_for_never_the_negative() {
        let graph = json!({"nodes": {
            "n_1": {"type": "Encode", "inputs": {"text": {"value": "a lighthouse at dusk"}}},
            "n_2": {"type": "Encode", "inputs": {"text": {"value": "blurry, low quality, watermark, extra fingers"}}},
            "n_3": {"type": "Sampler", "inputs": {"positive": {"from": "n_1:out"}, "negative": {"from": "n_2:out"}}}
        }});
        assert_eq!(prompt(&graph).as_deref(), Some("a lighthouse at dusk"));
        let linked = json!({"nodes": {
            "n_1": {"type": "Text", "inputs": {"value": {"value": "two cats"}}},
            "n_2": {"type": "Generate", "inputs": {"prompt": {"from": "n_1:text"}, "steps": {"value": 4}}}
        }});
        assert_eq!(prompt(&linked).as_deref(), Some("two cats"));
        assert_eq!(prompt(&json!({"nodes": {"n_1": {"type": "Upscale", "inputs": {"scale": {"value": 2}}}}})), None);
    }
}
