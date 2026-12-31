//! The canvas fixture as a graph document: one node type per fixture template in a development
//! manifest (`graft.fixture`), the nodes with their constants and links, and the layout
//! (positions, reroutes on routes, frames). Opened like any document, so gestures on the 1,200-node
//! fixture are transactions on the core session.

use graft_graph::{Frame as DocFrame, GraphDoc, Input, Node, NodeLayout, NodeMode, ScopeLayout};
use graft_tokens::{self as tk, Size, SocketRole, SocketShape};
use graft_types::*;
use serde_json::{Value as Json, json};
use std::collections::BTreeMap;

use super::fixture;
use super::model::{CanvasNode, PortSpec as Port, WidgetKind};
use super::values;

pub const PLUGIN: &str = "graft.fixture";

fn type_of(p: &Port) -> String {
    let base = match p.role {
        SocketRole::Model => "Model<sdxl>",
        SocketRole::Clip => "Clip<sdxl>",
        SocketRole::Vae => "Vae<sdxl>",
        SocketRole::Conditioning => "Conditioning<sdxl>",
        SocketRole::Latent => "Latent<sdxl>",
        SocketRole::Image => "Image",
        SocketRole::Mask => "Mask",
        SocketRole::Int => "Int",
        SocketRole::Seed => "Seed",
        SocketRole::Float => "Float",
        SocketRole::Bool => "Bool",
        SocketRole::Opaque => "Opaque<detections>",
        SocketRole::File => "File<image/png>",
        SocketRole::Audio => "Audio",
        SocketRole::Video => "Video",
        // The fixture's file pickers are option lists of placeholder names.
        SocketRole::String | SocketRole::ModelFile => "String",
    };
    if p.shape == SocketShape::Ring { format!("List<{base}>") } else { base.to_owned() }
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The widget hint and constraints that make the projection show this widget again.
fn hint(kind: &WidgetKind) -> (Json, Json) {
    match kind {
        WidgetKind::Slider { min, max, step, .. } => (json!({"slider": {"log": false}}), json!({"min": finite(*min), "max": finite(*max), "step": step})),
        WidgetKind::Number { min, max, step, .. } => (json!({"number": {}}), json!({"min": finite(*min), "max": finite(*max), "step": step})),
        WidgetKind::Toggle => (json!({"toggle": {}}), json!({})),
        WidgetKind::Select { options } => (json!({"select": {}}), json!({"choices": options.iter().map(|o| o.to_string()).collect::<Vec<_>>()})),
        WidgetKind::Seed => (json!({"seed": {}}), json!({})),
        WidgetKind::Text { multiline } => (json!({"text": {}}), json!({"multiline": multiline})),
        WidgetKind::Prompt => (json!({"prompt": {}}), json!({"multiline": true})),
        WidgetKind::Color => (json!({"color": {"alpha": false}}), json!({})),
        WidgetKind::File { extensions, .. } => (json!({"file": {"extensions": extensions.to_vec()}}), json!({})),
        WidgetKind::Folder { .. } => (json!({"folder": {}}), json!({})),
        WidgetKind::Mask { .. } => (json!({"mask_painter": {}}), json!({})),
        WidgetKind::Curve { rgb } => (json!({"curve": {"channels": if *rgb { "rgb" } else { "master" }}}), json!({})),
        WidgetKind::Pose { .. } => (json!({"pose": {}}), json!({})),
        WidgetKind::Bbox { single, .. } => (json!({"bbox": {"single": single}}), json!({})),
        WidgetKind::Points { .. } => (json!({"points": {}}), json!({})),
        WidgetKind::Crop { min, max, step, .. } => (json!({"crop": {}}), json!({"min": finite(*min), "max": finite(*max), "step": step})),
        WidgetKind::Model { kind, .. } => (json!({"model": {"kind": kind.as_ref()}}), json!({})),
        WidgetKind::Abc => (json!({"abc_score": {}}), json!({"multiline": true})),
        WidgetKind::Lyrics { max_chars, max_tokens } => (json!({"lyrics": {"max_chars": max_chars, "max_tokens": max_tokens}}), json!({"multiline": true})),
        WidgetKind::Caption => (json!({"structured_caption": {}}), json!({"multiline": true})),
        WidgetKind::Rows { .. } => (json!({"repeat_rows": {"columns": []}}), json!({})),
        WidgetKind::Variable => (json!({"variable": {}}), json!({})),
        WidgetKind::Fields => (json!({"fields": {}}), json!({})),
        // No hint asks for it: the canvas knows the Asset node and the sockets for one.
        WidgetKind::Asset { .. } => (json!({"text": {}}), json!({})),
    }
}

fn spec_id(title: &str) -> String {
    title.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w[..1].to_uppercase() + &w[1..]).collect()
}

fn spec_of(n: &CanvasNode) -> Json {
    let inputs: Vec<Json> = n
        .inputs
        .iter()
        .map(|r| {
            let mut p = json!({"name": r.port.name.as_ref(), "ty": type_of(&r.port), "optional": r.port.optional});
            if let Some(kind) = &r.widget {
                let (widget, constraints) = hint(kind);
                p["widget"] = widget;
                p["constraints"] = constraints;
            }
            p
        })
        .collect();
    let outputs: Vec<Json> = n.outputs.iter().map(|o| json!({"name": o.name.as_ref(), "ty": type_of(o)})).collect();
    json!({
        "id": spec_id(&n.title), "version": "1.0", "title": n.title.as_ref(), "category": "fixture",
        "inputs": inputs, "outputs": outputs, "implementations": [],
    })
}

/// The manifest and document of a fixture of `nodes` nodes.
pub fn build(nodes: usize) -> (PluginManifest, GraphDoc) {
    let g = fixture::build(nodes);
    let mut specs: BTreeMap<String, Json> = BTreeMap::new();
    for n in &g.nodes {
        specs.entry(spec_id(&n.title)).or_insert_with(|| spec_of(n));
    }
    let manifest = json!({
        "manifest_version": MANIFEST_VERSION, "name": PLUGIN, "version": "0.1.0", "title": "Canvas fixture", "license": "",
        "sdk": "*", "archs": [{"id": "sdxl", "title": "SDXL"}], "opaque_types": [{"kind": "detections", "title": "Detections"}],
        "nodes": specs.into_values().collect::<Vec<_>>(), "manifest_hash": "",
    });
    let manifest: PluginManifest = serde_json::from_value(manifest).expect("the fixture manifest is well formed");
    let mut doc = GraphDoc::new("Canvas fixture");
    let mut layout = ScopeLayout::default();
    let default_width = tk::size(Size::NodeCardWidth);
    for n in &g.nodes {
        let ty: NodeTypeRef = format!("{PLUGIN}@1.0/{}", spec_id(&n.title)).parse().expect("fixture type refs parse");
        let inputs = n
            .inputs
            .iter()
            .filter_map(|r| Some((PortName::new(r.port.name.as_ref()), Input::Const { value: values::to_json(r.widget.as_ref()?, &r.value, None) })))
            .collect();
        doc.nodes.insert(NodeId::new(n.id.as_ref()), Node { ty, inputs, title: None, mode: NodeMode::Active, props: BTreeMap::new(), extra: BTreeMap::new() });
        let width = (n.width != default_width).then_some(n.width);
        layout.nodes.insert(NodeId::new(n.id.as_ref()), NodeLayout { pos: [n.pos.x, n.pos.y], width, ..NodeLayout::default() });
    }
    for r in &g.reroutes {
        layout.reroutes.insert(RerouteId::new(r.id.as_ref()), [r.pos.x, r.pos.y]);
    }
    for w in &g.wires {
        let (src, dst) = (&g.nodes[w.from.0 as usize], &g.nodes[w.to.0 as usize]);
        let from = OutPortRef { node: NodeId::new(src.id.as_ref()), port: PortName::new(src.outputs[w.from.1 as usize].name.as_ref()) };
        let port = PortName::new(dst.inputs[w.to.1 as usize].port.name.as_ref());
        if !w.route.is_empty() {
            let via = w.route.iter().map(|r| RerouteId::new(g.reroutes[*r as usize].id.as_ref())).collect();
            layout.routes.insert(format!("{}:{port}", dst.id), via);
        }
        if let Some(node) = doc.nodes.get_mut(&NodeId::new(dst.id.as_ref())) {
            node.inputs.insert(port, Input::Link { from });
        }
    }
    for f in &g.frames {
        let rect = [f.bounds.origin.x, f.bounds.origin.y, f.bounds.size.width, f.bounds.size.height];
        layout.frames.insert(FrameId::new(f.id.as_ref()), DocFrame { rect, title: f.title.to_string(), color: TokenName::new(format!("label{}", f.label)), locked: false, mode: f.mode, extra: Default::default() });
    }
    doc.layout.0.insert("root".into(), layout);
    (manifest, doc)
}
