//! Media widgets and node views in manifests: the widget a port gets by type, a compare view, a view
//! naming a port that does not exist (dropped with a warning) and a view kind this build does not
//! know (read as absent).
//!
//! `cargo run -p graft-registry --example views_demo`

use graft_registry::NodeRegistry;
use graft_types::{NodeTypeRef, PluginManifest, Type, WidgetHint};
use serde_json::json;

fn main() {
    println!("default widget by type (no widget declared):");
    for (ty, choices) in [
        ("Int", false),
        ("Float", false),
        ("String", false),
        ("String", true),
        ("Bool", false),
        ("Seed", false),
        ("ModelFile<controlnet>", false),
        ("File<image/*>", false),
        ("File<video/*>", false),
        ("File<audio/*>", false),
        ("File<text/*>", false),
        ("File<application/zip>", false),
        ("Image", false),
    ] {
        let t: Type = ty.parse().expect("type");
        let w = WidgetHint::default_for(&t, choices)
            .map(|w| serde_json::to_string(&w).unwrap_or_default());
        println!(
            "  {ty:<24} choices={choices:<5} -> {}",
            w.unwrap_or_else(|| "none (links only)".into())
        );
    }

    let file_in = |name: &str, ty: &str, widget: serde_json::Value| json!({"name": name, "ty": ty, "widget": widget});
    let out = |name: &str, ty: &str| json!({"name": name, "ty": ty});
    let node = |id: &str,
                inputs: serde_json::Value,
                outputs: serde_json::Value,
                view: serde_json::Value| {
        let mut n = json!({"id": id, "version": "1.0", "title": id, "category": "media", "inputs": inputs, "outputs": outputs,
            "implementations": [{"worker": "python", "entry": format!("demo:{id}")}], "output_node": true});
        if !view.is_null() {
            n["view"] = view;
        }
        n
    };
    let manifest = json!({
        "manifest_version": 1, "name": "demo.media", "version": "1.0.0", "title": "Media demo", "license": "MIT", "sdk": "^0.1",
        "environment": {"kind": "python", "group": "demo", "python": "3.13"}, "manifest_hash": "",
        "nodes": [
            node("LoadVideo", json!([file_in("file", "File<video/*>", json!({"video": {}}))]), json!([out("frames", "Image")]), json!(null)),
            node("LoadAudio", json!([file_in("file", "File<audio/*>", json!({"audio": {}}))]), json!([out("audio", "File<audio/*>")]), json!(null)),
            node("LoadText", json!([file_in("file", "File<text/*>", json!({"text_file": {"extensions": ["txt", "md", "json", "csv"]}}))]), json!([out("text", "String")]), json!(null)),
            node("CompareImages", json!([{"name": "a", "ty": "Image"}, {"name": "b", "ty": "Image"}, {"name": "mode", "ty": "String", "default": "wipe"}]),
                json!([out("a", "List<File<image/png>>"), out("b", "List<File<image/png>>")]),
                json!({"compare": {"a": "a", "b": "b", "media": "image", "mode_input": "mode"}})),
            node("BadView", json!([{"name": "a", "ty": "Image"}]), json!([out("a", "File<video/*>")]),
                json!({"compare": {"a": "a", "b": "missing", "media": "video"}})),
            node("FutureView", json!([{"name": "a", "ty": "Image"}]), json!([out("a", "File<image/png>")]), json!({"hologram": {"depth": 3}})),
        ],
    });
    let m: PluginManifest = serde_json::from_value(manifest).expect("manifest parses");
    let reg = NodeRegistry::load(vec![m], &[]).expect("registry");
    println!("\nregistry diagnostics:");
    for d in reg.diagnostics() {
        println!("  {:?} {}", d.severity, d.message);
    }
    println!("\nresolved specs:");
    for id in [
        "LoadVideo",
        "LoadAudio",
        "LoadText",
        "CompareImages",
        "BadView",
        "FutureView",
    ] {
        let ty: NodeTypeRef = format!("demo.media@1.0/{id}").parse().expect("ref");
        let spec = reg.resolve(&ty).expect("spec");
        let widgets: Vec<String> = spec
            .inputs
            .iter()
            .filter_map(|p| {
                p.widget.as_ref().map(|w| {
                    format!(
                        "{}={}",
                        p.name,
                        serde_json::to_string(w).unwrap_or_default()
                    )
                })
            })
            .collect();
        println!(
            "  {id:<14} widgets {widgets:?} view {}",
            serde_json::to_string(&spec.view).unwrap_or_default()
        );
    }
    let compare = reg
        .resolve(&"demo.media@1.0/CompareImages".parse().expect("ref"))
        .expect("spec");
    println!(
        "\nCompareImages as written back: {}",
        serde_json::to_string(&compare.view).unwrap_or_default()
    );
}
