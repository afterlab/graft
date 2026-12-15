//! Recognising ComfyUI files: a workflow (UI format: "nodes" and "links"; API format: an object of
//! nodes with "class_type" and "inputs") as a .json file, pasted text, or the "workflow" / "prompt"
//! text chunks of a ComfyUI PNG. Graft does not convert the graph here (workflow conversion is its own
//! importer); it says what the file is and which of its node types Graft has, so the drop or open is
//! never silent, and it reads the prompt and settings of the first sampler (KSampler and its
//! CLIPTextEncode, EmptyLatentImage, checkpoint and LoRA loaders) so they open the way an A1111 image's do.

use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

use super::a1111::{LoraTag, Params};

/// What a ComfyUI document holds: the format, the node class types in it and the settings of its sampler.
#[derive(Clone, Debug, PartialEq)]
pub struct ComfyDoc {
    pub api_format: bool,
    pub nodes: usize,
    pub class_types: BTreeSet<String>,
    /// The prompt, seed, steps, CFG, sampler, scheduler, size, model and LoRAs of the first sampler, when the
    /// document has one whose prompt could be read.
    pub settings: Option<Params>,
}

/// The ComfyUI document in 'text', if it is one (a Graft graph or any other JSON is not).
pub fn recognise(text: &str) -> Option<ComfyDoc> {
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let obj = v.as_object()?;
    if obj.contains_key("format") {
        return None;
    }
    if let (Some(nodes), Some(_)) = (obj.get("nodes").and_then(Value::as_array), obj.get("links")) {
        let class_types = nodes
            .iter()
            .filter_map(|n| n.get("type")?.as_str().map(str::to_owned))
            .collect();
        return Some(ComfyDoc {
            api_format: false,
            nodes: nodes.len(),
            class_types,
            settings: settings(&ui_to_api(obj)),
        });
    }
    let api: Vec<&str> = obj
        .values()
        .map(|n| {
            n.get("class_type")
                .and_then(Value::as_str)
                .filter(|_| n.get("inputs").is_some_and(Value::is_object))
        })
        .collect::<Option<_>>()?;
    (!api.is_empty()).then(|| ComfyDoc {
        api_format: true,
        nodes: api.len(),
        class_types: api.into_iter().map(str::to_owned).collect(),
        settings: settings(obj),
    })
}

/// The widget names of the node types whose settings are read, in a UI-format file's `widgets_values` order
/// (`None`: a widget that is not read, such as KSampler's "control after generate").
fn widget_names(class_type: &str) -> &'static [Option<&'static str>] {
    match class_type {
        "KSampler" => &[
            Some("seed"),
            None,
            Some("steps"),
            Some("cfg"),
            Some("sampler_name"),
            Some("scheduler"),
            Some("denoise"),
        ],
        "KSamplerAdvanced" => &[
            None,
            Some("noise_seed"),
            None,
            Some("steps"),
            Some("cfg"),
            Some("sampler_name"),
            Some("scheduler"),
        ],
        "CLIPTextEncode" => &[Some("text")],
        "EmptyLatentImage" | "EmptySD3LatentImage" => &[Some("width"), Some("height")],
        "CheckpointLoaderSimple" => &[Some("ckpt_name")],
        "UNETLoader" => &[Some("unet_name")],
        "LoraLoader" => &[
            Some("lora_name"),
            Some("strength_model"),
            Some("strength_clip"),
        ],
        "LoraLoaderModelOnly" => &[Some("lora_name"), Some("strength_model")],
        "CLIPSetLastLayer" => &[Some("stop_at_clip_layer")],
        "FluxGuidance" => &[Some("guidance")],
        _ => &[],
    }
}

/// A UI-format workflow as API-format nodes: links become `[source id, slot]` inputs, widget values named inputs
/// (for the node types [`widget_names`] knows).
fn ui_to_api(obj: &Map<String, Value>) -> Map<String, Value> {
    let mut links: BTreeMap<i64, (String, i64)> = BTreeMap::new();
    for l in obj
        .get("links")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(a) = l.as_array()
            && let (Some(id), Some(from), Some(slot)) = (
                a.first().and_then(Value::as_i64),
                a.get(1).and_then(id_text),
                a.get(2).and_then(Value::as_i64),
            )
        {
            links.insert(id, (from, slot));
        }
    }
    let mut out = Map::new();
    for n in obj
        .get("nodes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let (Some(id), Some(ty)) = (
            n.get("id").and_then(id_text),
            n.get("type").and_then(Value::as_str),
        ) else {
            continue;
        };
        let mut inputs = Map::new();
        match n.get("widgets_values") {
            Some(Value::Array(values)) => {
                let names = widget_names(ty);
                // An old KSampler without "control after generate": the values move up by one.
                let shifted = ty == "KSampler" && values.get(1).is_some_and(|v| !v.is_string());
                let mut values = values.iter();
                for (i, name) in names.iter().enumerate() {
                    if shifted && i == 1 {
                        continue;
                    }
                    match (name, values.next()) {
                        (Some(name), Some(v)) => {
                            inputs.insert((*name).to_owned(), v.clone());
                        }
                        (_, None) => break,
                        (None, Some(_)) => {}
                    }
                }
            }
            Some(Value::Object(named)) => inputs.extend(named.clone()),
            _ => {}
        }
        for input in n
            .get("inputs")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let (Some(name), Some(link)) = (
                input.get("name").and_then(Value::as_str),
                input.get("link").and_then(Value::as_i64),
            ) && let Some((from, slot)) = links.get(&link)
            {
                inputs.insert(name.to_owned(), serde_json::json!([from, slot]));
            }
        }
        out.insert(
            id,
            serde_json::json!({ "class_type": ty, "inputs": inputs }),
        );
    }
    out
}

/// A node id as text (UI files number them, API files key them by string).
fn id_text(v: &Value) -> Option<String> {
    v.as_i64()
        .map(|n| n.to_string())
        .or_else(|| v.as_str().map(str::to_owned))
}

/// The API-format node an input links to (`[id, slot]`).
fn linked<'a>(nodes: &'a Map<String, Value>, input: Option<&Value>) -> Option<&'a Value> {
    nodes.get(&id_text(input?.as_array()?.first()?)?)
}

fn class(node: &Value) -> &str {
    node.get("class_type").and_then(Value::as_str).unwrap_or("")
}

fn input<'a>(node: &'a Value, name: &str) -> Option<&'a Value> {
    node.get("inputs")?.get(name)
}

/// A text input: the string itself, or the string a primitive / string node it links to holds.
fn text_of(nodes: &Map<String, Value>, node: &Value, name: &str) -> Option<String> {
    let v = input(node, name)?;
    if let Some(s) = v.as_str() {
        return Some(s.to_owned());
    }
    let src = linked(nodes, Some(v))?;
    ["text", "value", "string", "prompt"]
        .iter()
        .find_map(|k| input(src, k).and_then(Value::as_str))
        .map(str::to_owned)
}

/// The prompt behind a conditioning input: CLIPTextEncode's text (SDXL's text_g), followed through FluxGuidance
/// and other single-conditioning nodes; the guidance a FluxGuidance node sets.
fn prompt_of(
    nodes: &Map<String, Value>,
    link: Option<&Value>,
    guidance: &mut Option<f64>,
) -> Option<String> {
    let mut node = linked(nodes, link)?;
    for _ in 0..8 {
        match class(node) {
            "CLIPTextEncode" => return text_of(nodes, node, "text"),
            "CLIPTextEncodeSDXL" => return text_of(nodes, node, "text_g"),
            "CLIPTextEncodeFlux" => {
                *guidance = guidance.or(input(node, "guidance").and_then(Value::as_f64));
                return text_of(nodes, node, "t5xxl").or_else(|| text_of(nodes, node, "clip_l"));
            }
            "FluxGuidance" => {
                *guidance = guidance.or(input(node, "guidance").and_then(Value::as_f64))
            }
            _ => {}
        }
        node = linked(nodes, input(node, "conditioning"))?;
    }
    None
}

/// The prompt and settings of the first KSampler (or KSamplerAdvanced) of API-format nodes, in the shape the A1111
/// import takes; `None` when there is no sampler or its positive prompt cannot be read.
pub fn settings(nodes: &Map<String, Value>) -> Option<Params> {
    let mut samplers: Vec<(&String, &Value)> = nodes
        .iter()
        .filter(|(_, n)| matches!(class(n), "KSampler" | "KSamplerAdvanced"))
        .collect();
    samplers.sort_by_key(|(id, _)| id.parse::<i64>().unwrap_or(i64::MAX));
    let (_, ks) = samplers.first()?;
    let num = |name: &str| input(ks, name).and_then(Value::as_f64);
    let mut guidance = None;
    let positive = prompt_of(nodes, input(ks, "positive"), &mut guidance)?;
    let negative = prompt_of(nodes, input(ks, "negative"), &mut None).unwrap_or_default();
    let mut p = Params {
        positive,
        negative,
        steps: num("steps").map(|s| s as u32),
        cfg: num("cfg"),
        seed: input(ks, "seed")
            .or_else(|| input(ks, "noise_seed"))
            .and_then(Value::as_i64),
        sampler: input(ks, "sampler_name")
            .and_then(Value::as_str)
            .map(str::to_owned),
        schedule: input(ks, "scheduler")
            .and_then(Value::as_str)
            .map(str::to_owned),
        ..Params::default()
    };
    // The latent: an empty one gives the size; an encoded image makes these image-to-image settings.
    if let Some(latent) = linked(nodes, input(ks, "latent_image")) {
        let side = |n: &str| input(latent, n).and_then(Value::as_u64).map(|v| v as u32);
        if let (Some(w), Some(h)) = (side("width"), side("height")) {
            p.size = Some((w, h));
        }
        if class(latent).starts_with("VAEEncode") {
            p.denoise = num("denoise").filter(|d| *d < 1.0);
        }
    }
    // The model: back through the LoRA loaders to the checkpoint or diffusion model loader.
    let mut model = linked(nodes, input(ks, "model"));
    for _ in 0..32 {
        let Some(m) = model else { break };
        match class(m) {
            "CheckpointLoaderSimple" | "CheckpointLoader" => {
                p.model = text_of(nodes, m, "ckpt_name");
                break;
            }
            "UNETLoader" => {
                p.model = text_of(nodes, m, "unet_name");
                break;
            }
            "LoraLoader" | "LoraLoaderModelOnly" => {
                if let Some(name) = text_of(nodes, m, "lora_name") {
                    let unet = input(m, "strength_model")
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0);
                    let te = input(m, "strength_clip")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    p.loras.insert(0, LoraTag { name, te, unet });
                }
            }
            _ => {}
        }
        model = linked(nodes, input(m, "model"));
    }
    if let Some(stop) = nodes
        .values()
        .find(|n| class(n) == "CLIPSetLastLayer")
        .and_then(|n| input(n, "stop_at_clip_layer"))
        .and_then(Value::as_i64)
        .filter(|s| *s < -1)
    {
        p.clip_skip = Some(stop.unsigned_abs() as u32);
    }
    p.distilled_cfg = guidance;
    p.version = Some(super::COMFY.to_owned());
    Some(p)
}

/// The ComfyUI document of a file's text (a .json), read only when it is small enough.
pub fn recognise_file(path: &std::path::Path) -> Option<ComfyDoc> {
    const MAX: u64 = 32 << 20;
    if std::fs::metadata(path).ok()?.len() > MAX {
        return None;
    }
    recognise(&std::fs::read_to_string(path).ok()?)
}

/// What to tell the user about a ComfyUI document named 'what' ("cat.png", "the clipboard"):
/// 'known(class_type)' says whether a Graft node declares that ComfyUI class type.
pub fn explain(what: &str, doc: &ComfyDoc, known: impl Fn(&str) -> bool) -> String {
    let format = if doc.api_format {
        "API format"
    } else {
        "workflow"
    };
    let nodes = if doc.nodes == 1 {
        "1 node".to_owned()
    } else {
        format!("{} nodes", doc.nodes)
    };
    // UI-only types (notes, reroutes, groups) are not counted either way.
    let counted: Vec<&String> = doc
        .class_types
        .iter()
        .filter(|t| {
            !matches!(
                t.as_str(),
                "Note" | "MarkdownNote" | "Reroute" | "PrimitiveNode"
            )
        })
        .collect();
    let missing: Vec<&str> = counted
        .iter()
        .filter(|t| !known(t))
        .map(|t| t.as_str())
        .collect();
    let have = counted.len() - missing.len();
    let mut msg = format!(
        "{what} holds a ComfyUI {format} ({nodes}). Graft does not convert ComfyUI workflows yet: build it with Graft nodes (the node search finds ComfyUI names such as KSampler). {have} of its {} node types have a Graft node",
        counted.len()
    );
    if missing.is_empty() {
        msg.push('.');
    } else {
        let shown: Vec<&str> = missing.iter().take(6).copied().collect();
        let more = missing.len().saturating_sub(shown.len());
        msg.push_str(&format!(
            "; not yet: {}{}.",
            shown.join(", "),
            if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            }
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        let ui = r#"{"last_node_id": 9, "nodes": [{"id": 1, "type": "KSampler"}, {"id": 2, "type": "CheckpointLoaderSimple"}, {"id": 3, "type": "Note"}, {"id": 4, "type": "FancyCustomNode"}], "links": [], "version": 0.4}"#;
        let doc = recognise(ui).unwrap();
        assert_eq!((doc.api_format, doc.nodes), (false, 4));
        let msg = explain("x.json", &doc, |t| {
            t == "KSampler" || t == "CheckpointLoaderSimple"
        });
        assert!(
            msg.contains("2 of its 3 node types") && msg.ends_with("not yet: FancyCustomNode."),
            "{msg}"
        );
        let api = r#"{"3": {"class_type": "KSampler", "inputs": {"seed": 1}}, "4": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}"#;
        assert_eq!(recognise(api).unwrap().nodes, 2);
        assert!(recognise(r#"{"format": "graft.graph", "nodes": {}, "links": []}"#).is_none());
        assert!(recognise(r#"{"a": 1}"#).is_none());
        assert!(recognise("not json").is_none());
    }

    #[test]
    fn settings_from_api_and_ui() {
        let api = r#"{
            "3": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 25, "cfg": 6.5, "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1, "model": ["10", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "example_xl.safetensors"}},
            "10": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors", "strength_model": 0.8, "strength_clip": 0.5, "model": ["4", 0], "clip": ["4", 1]}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox in snow", "clip": ["10", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["10", 1]}}
        }"#;
        let p = recognise(api).unwrap().settings.unwrap();
        assert_eq!(
            (p.positive.as_str(), p.negative.as_str()),
            ("a fox in snow", "blurry")
        );
        assert_eq!((p.seed, p.steps, p.cfg), (Some(42), Some(25), Some(6.5)));
        assert_eq!(
            (p.sampler.as_deref(), p.schedule.as_deref()),
            (Some("dpmpp_2m"), Some("karras"))
        );
        assert_eq!(
            (p.size, p.model.as_deref(), p.denoise),
            (Some((832, 1216)), Some("example_xl.safetensors"), None)
        );
        assert_eq!(
            (p.loras.len(), p.loras[0].name.as_str(), p.loras[0].unet),
            (1, "style.safetensors", 0.8)
        );

        let ui = r#"{"nodes": [
            {"id": 3, "type": "KSampler", "inputs": [{"name": "model", "link": 1}, {"name": "positive", "link": 4}, {"name": "negative", "link": 6}, {"name": "latent_image", "link": 2}], "widgets_values": [7, "randomize", 20, 7, "euler", "normal", 1]},
            {"id": 4, "type": "CheckpointLoaderSimple", "widgets_values": ["example_15.safetensors"]},
            {"id": 5, "type": "EmptyLatentImage", "widgets_values": [512, 768, 1]},
            {"id": 6, "type": "CLIPTextEncode", "widgets_values": ["a castle"]},
            {"id": 7, "type": "CLIPTextEncode", "widgets_values": ["lowres"]}
        ], "links": [[1, 4, 0, 3, 0, "MODEL"], [2, 5, 0, 3, 3, "LATENT"], [4, 6, 0, 3, 1, "CONDITIONING"], [6, 7, 0, 3, 2, "CONDITIONING"]]}"#;
        let p = recognise(ui).unwrap().settings.unwrap();
        assert_eq!(
            (p.positive.as_str(), p.negative.as_str()),
            ("a castle", "lowres")
        );
        assert_eq!(
            (p.seed, p.steps, p.cfg, p.size),
            (Some(7), Some(20), Some(7.0), Some((512, 768)))
        );
        assert_eq!(
            (p.sampler.as_deref(), p.model.as_deref()),
            (Some("euler"), Some("example_15.safetensors"))
        );
    }
}
