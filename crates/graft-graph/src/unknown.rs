//! What a document holds that this build does not know: it costs the part it is in and nothing else, and is written back
//! unchanged. Most structs keep unknown fields in their `extra`. A node input, a port's widget and its constraints have no
//! `extra` of their own: what is unknown in them is in the `extra` of the node or port, under the field's own name
//! (`inputs`, `widget`, `constraints`), and is put back where it came from on save.

use crate::{Extra, Input, InterfacePort, Node, NodeMode};
use graft_types::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::Error as _};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

const INPUTS: &str = "inputs";
const WIDGET: &str = "widget";
const CONSTRAINTS: &str = "constraints";

/// What `raw` holds that `read`, the same value as this build writes it, does not.
fn unread(raw: &Value, read: &Value) -> Option<Value> {
    match (raw, read) {
        (Value::Object(raw), Value::Object(read)) => {
            let left: Map<String, Value> = raw
                .iter()
                .filter_map(|(key, value)| {
                    let left = match read.get(key) {
                        Some(known) => unread(value, known)?,
                        None => value.clone(),
                    };
                    Some((key.clone(), left))
                })
                .collect();
            (!left.is_empty()).then_some(Value::Object(left))
        }
        (Value::Array(raw), Value::Array(read)) if raw.len() == read.len() => {
            let left: Vec<Value> = raw
                .iter()
                .zip(read)
                .map(|(value, known)| unread(value, known).unwrap_or(Value::Null))
                .collect();
            left.iter().any(|v| !v.is_null()).then_some(left.into())
        }
        _ => None,
    }
}

/// Adds what [`unread`] kept to `written`; what is there already wins.
fn put_back(written: &mut Value, kept: &Value) {
    match (written, kept) {
        (Value::Object(written), Value::Object(kept)) => {
            for (key, value) in kept {
                match written.get_mut(key) {
                    Some(known) => put_back(known, value),
                    None => {
                        written.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (Value::Array(written), Value::Array(kept)) if written.len() == kept.len() => {
            for (value, kept) in written.iter_mut().zip(kept) {
                put_back(value, kept);
            }
        }
        _ => {}
    }
}

/// A node as it is in the file.
#[derive(Serialize, Deserialize)]
struct NodeFile {
    #[serde(rename = "type")]
    ty: NodeTypeRef,
    #[serde(default)]
    inputs: BTreeMap<PortName, Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default, skip_serializing_if = "NodeMode::is_active")]
    mode: NodeMode,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    props: BTreeMap<String, Value>,
    #[serde(flatten)]
    extra: Extra,
}

/// An input and the fields beside its link or value.
fn read_input(mut fields: Map<String, Value>) -> Option<(Input, Map<String, Value>)> {
    let link = fields
        .get("from")
        .and_then(|from| serde_json::from_value::<OutPortRef>(from.clone()).ok());
    let input = match link {
        Some(from) => {
            fields.remove("from");
            Input::Link { from }
        }
        None => Input::Const {
            value: fields.remove("value")?,
        },
    };
    Some((input, fields))
}

impl<'de> Deserialize<'de> for Node {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let file = NodeFile::deserialize(d)?;
        let mut extra = file.extra;
        let mut inputs = BTreeMap::new();
        let mut kept = Map::new();
        for (port, fields) in file.inputs {
            let (input, unknown) = read_input(fields).ok_or_else(|| {
                D::Error::custom(format!(
                    "input {port} is neither {{\"from\": \"node:output\"}} nor {{\"value\": ...}}"
                ))
            })?;
            if !unknown.is_empty() {
                kept.insert(port.to_string(), Value::Object(unknown));
            }
            inputs.insert(port, input);
        }
        if !kept.is_empty() {
            extra.insert(INPUTS.to_owned(), Value::Object(kept));
        }
        Ok(Self {
            ty: file.ty,
            inputs,
            title: file.title,
            mode: file.mode,
            props: file.props,
            extra,
        })
    }
}

impl Serialize for Node {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut extra = self.extra.clone();
        let kept = extra.remove(INPUTS).unwrap_or_default();
        let mut inputs = BTreeMap::new();
        for (port, input) in &self.inputs {
            let mut fields = serde_json::to_value(input).map_err(S::Error::custom)?;
            if let Some(kept) = kept.get(port.as_str()) {
                put_back(&mut fields, kept);
            }
            if let Value::Object(fields) = fields {
                inputs.insert(port.clone(), fields);
            }
        }
        NodeFile {
            ty: self.ty.clone(),
            inputs,
            title: self.title.clone(),
            mode: self.mode,
            props: self.props.clone(),
            extra,
        }
        .serialize(s)
    }
}

/// Moves what is unknown in a node's inputs along when the inputs get other names (`None` drops it).
pub(crate) fn move_inputs(node: &mut Node, moved: &dyn Fn(&PortName) -> Option<PortName>) {
    let Some(Value::Object(kept)) = node.extra.remove(INPUTS) else {
        return;
    };
    let now: Map<String, Value> = kept
        .into_iter()
        .filter_map(|(port, fields)| Some((moved(&PortName::new(port))?.to_string(), fields)))
        .collect();
    if !now.is_empty() {
        node.extra.insert(INPUTS.to_owned(), Value::Object(now));
    }
}

/// An interface port as it is in the file.
#[derive(Serialize, Deserialize)]
struct PortFile {
    name: PortName,
    #[serde(rename = "type")]
    ty: TypeExpr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    widget: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    constraints: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    aliases: Vec<PortName>,
    #[serde(flatten)]
    extra: Extra,
}

impl<'de> Deserialize<'de> for InterfacePort {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let file = PortFile::deserialize(d)?;
        let mut extra = file.extra;
        let widget = file.widget.and_then(|raw| {
            let hint = serde_json::from_value::<WidgetHint>(raw.clone()).ok();
            let left = match &hint {
                Some(hint) => unread(&raw, &serde_json::to_value(hint).ok()?),
                None => Some(raw),
            };
            extra.extend(left.map(|v| (WIDGET.to_owned(), v)));
            hint
        });
        let constraints = match file.constraints {
            Some(raw) => {
                let known: Constraints =
                    serde_json::from_value(raw.clone()).map_err(D::Error::custom)?;
                let written = serde_json::to_value(&known).map_err(D::Error::custom)?;
                extra.extend(unread(&raw, &written).map(|v| (CONSTRAINTS.to_owned(), v)));
                known
            }
            None => Constraints::default(),
        };
        Ok(Self {
            name: file.name,
            ty: file.ty,
            default: file.default,
            label: file.label,
            widget,
            constraints,
            group: file.group,
            aliases: file.aliases,
            extra,
        })
    }
}

impl Serialize for InterfacePort {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut extra = self.extra.clone();
        let left = extra.remove(WIDGET);
        let widget = match &self.widget {
            Some(hint) => {
                let mut hint = serde_json::to_value(hint).map_err(S::Error::custom)?;
                // Only what was beside this same control: the port may have got another one since.
                let same = |kept: &&Value| {
                    let tag = hint.as_object().and_then(|o| o.keys().next());
                    tag.is_some_and(|tag| kept.get(tag).is_some())
                };
                if let Some(kept) = left.as_ref().filter(same) {
                    put_back(&mut hint, kept);
                }
                Some(hint)
            }
            // A control this build does not have. The rest of one it has goes with it.
            None => left.filter(|v| serde_json::from_value::<WidgetHint>(v.clone()).is_err()),
        };
        let mut constraints = serde_json::to_value(&self.constraints).map_err(S::Error::custom)?;
        if let Some(kept) = extra.remove(CONSTRAINTS) {
            put_back(&mut constraints, &kept);
        }
        PortFile {
            name: self.name.clone(),
            ty: self.ty.clone(),
            default: self.default.clone(),
            label: self.label.clone(),
            widget,
            constraints: Some(constraints).filter(|c| c.as_object().is_some_and(|o| !o.is_empty())),
            group: self.group.clone(),
            aliases: self.aliases.clone(),
            extra,
        }
        .serialize(s)
    }
}
