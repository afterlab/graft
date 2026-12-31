//! Reading a plugin manifest that may come from a newer SDK: what this build does not know costs as little as
//! possible (a control, a node) and is said.

use super::Severity;
use crate::RegistryError;
use graft_types::*;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// What reading a manifest had to leave out, for the registry's diagnostics.
pub type Note = (Severity, String);

pub(super) const NEWER: &str = "it was made for a newer Graft";

pub(super) struct Parsed {
    pub manifest: PluginManifest,
    /// Its `manifest_hash` matches its nodes.
    pub fresh: bool,
    pub notes: Vec<Note>,
}

/// The manifest without the entries this build cannot read. A newer `manifest_version` is read first and gives
/// a manifest of that version without nodes, which the registry disables.
pub(super) fn parse(text: &str) -> Result<Parsed, RegistryError> {
    let mut raw: Value = serde_json::from_str(text)?;
    let version = raw["manifest_version"].as_u64().unwrap_or_default();
    if version > u64::from(MANIFEST_VERSION) {
        let newer = || RegistryError::Invalid(format!("{NEWER} (manifest version {version})"));
        let manifest = json!({
            "manifest_version": version, "name": raw["name"], "version": raw["version"], "title": raw["name"],
            "license": "", "sdk": "*", "nodes": [], "manifest_hash": ""
        });
        return Ok(Parsed {
            manifest: serde_json::from_value(manifest).map_err(|_| newer())?,
            fresh: true,
            notes: Vec::new(),
        });
    }
    // Both hashes from the nodes as written, so host and worker agree whatever this build makes of them.
    let nodes = raw.get("nodes").cloned().unwrap_or_default();
    let fresh = raw["manifest_hash"].as_str() == Some(nodes_hash(&nodes).as_str());
    let mut notes = Vec::new();
    for node in raw["nodes"].as_array_mut().into_iter().flatten() {
        default_controls(node, &mut notes);
    }
    keep_readable::<NodeSpec>(&mut raw, "nodes", "node", &mut notes);
    keep_readable::<SubgraphNodeSpec>(&mut raw, "subgraph_nodes", "subgraph node", &mut notes);
    keep_readable::<ArchSpec>(&mut raw, "archs", "architecture", &mut notes);
    keep_readable::<OpaqueTypeSpec>(&mut raw, "opaque_types", "opaque type", &mut notes);
    keep_readable::<ModelRuleSpec>(&mut raw, "model_rules", "model rule", &mut notes);
    keep_readable::<DeclaredModel>(&mut raw, "models", "model", &mut notes);
    keep_readable::<ModelCard>(&mut raw, "cards", "model card", &mut notes);
    let mut manifest: PluginManifest = serde_json::from_value(raw.clone())?;
    let mut unknown = BTreeSet::new();
    unknown_fields(&raw, &serde_json::to_value(&manifest)?, "", &mut unknown);
    if !unknown.is_empty() {
        let names = unknown.into_iter().collect::<Vec<_>>().join(", ");
        let text = format!("its manifest has fields this Graft does not know and ignores: {names}");
        notes.push((Severity::Info, text));
    }
    manifest.interface_hash = interface_hash(&nodes);
    Ok(Parsed {
        manifest,
        fresh,
        notes,
    })
}

/// How a manifest entry is called in a message: its id (and version), else its kind.
fn name_of(entry: &Value) -> String {
    let text = |key: &str| entry[key].as_str().unwrap_or_default();
    match (text("id"), text("version")) {
        ("", _) => text("kind").to_owned(),
        (id, "") => id.to_owned(),
        (id, version) => format!("{id}@{version}"),
    }
}

/// What could not be read, without the list of everything that could ("unknown variant `dial`, expected one of …").
fn without_choices(why: &serde_json::Error) -> String {
    let why = why.to_string();
    let end = why.find(", expected ").unwrap_or(why.len());
    why[..end].to_owned()
}

/// An input whose control this build does not have gets the control of its type.
fn default_controls(node: &mut Value, notes: &mut Vec<Note>) {
    let name = name_of(node);
    for port in node["inputs"].as_array_mut().into_iter().flatten() {
        let Some(widget) = port.get("widget").filter(|w| !w.is_null()) else {
            continue;
        };
        let Err(why) = serde_json::from_value::<WidgetHint>(widget.clone()) else {
            continue;
        };
        let input = port["name"].as_str().unwrap_or_default();
        let text = format!(
            "{name}.{input} gets the default control of its type: {}",
            without_choices(&why)
        );
        notes.push((Severity::Warning, text));
        if let Some(port) = port.as_object_mut() {
            port.remove("widget");
        }
    }
}

/// Takes the entries of the list `key` that do not parse out of it.
fn keep_readable<T: DeserializeOwned>(
    raw: &mut Value,
    key: &str,
    what: &str,
    notes: &mut Vec<Note>,
) {
    let Some(list) = raw.get_mut(key).and_then(Value::as_array_mut) else {
        return;
    };
    list.retain(|entry| match serde_json::from_value::<T>(entry.clone()) {
        Ok(_) => true,
        Err(why) => {
            let name = name_of(entry);
            let text = format!(
                "{what} {name} is disabled, because this Graft cannot read it: {}",
                without_choices(&why)
            );
            notes.push((Severity::Error, text));
            false
        }
    });
}

/// The fields of `raw` that are not in `read` (the same manifest as this build writes it), by path.
fn unknown_fields(raw: &Value, read: &Value, path: &str, out: &mut BTreeSet<String>) {
    match (raw, read) {
        (Value::Object(raw), Value::Object(read)) => {
            for (key, value) in raw {
                let path = match path {
                    "" => key.clone(),
                    _ => format!("{path}.{key}"),
                };
                match read.get(key) {
                    Some(known) => unknown_fields(value, known, &path, out),
                    None if unsaid(key, value) => {}
                    None => {
                        out.insert(path);
                    }
                }
            }
        }
        (Value::Array(raw), Value::Array(read)) => {
            for (value, known) in raw.iter().zip(read) {
                unknown_fields(value, known, path, out);
            }
        }
        _ => {}
    }
}

/// A field left out when written because it holds its default: an empty value, or the image kind of a latent.
fn unsaid(key: &str, value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => true,
        Value::String(s) => s.is_empty() || (key == "kind" && s == "image"),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}
