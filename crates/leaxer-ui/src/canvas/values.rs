//! Widget kinds and values ⇄ document constants. A port's widget comes from its spec (the widget
//! hint, constraints and type); a row's value is read from the node's constant (or the port default)
//! and written back as the JSON constant `SetInput` takes, keeping the parts of the old constant the
//! widget does not show (a seed's mode, a model reference's hash).

use gpui_kit::SharedString;
use leaxer_types::{PortSpec, Type, WidgetHint};
use serde_json::{Value as Json, json};
use std::rc::Rc;

use super::model::{SEED_MAX, Value, WidgetKind};

/// Wide bounds for a number whose spec gives none (exact in f64).
const OPEN: f64 = SEED_MAX as f64;

fn number(port: &PortSpec, integer: bool) -> WidgetKind {
    let c = &port.constraints;
    let step = c.step.unwrap_or(if integer { 1.0 } else { 0.01 });
    WidgetKind::Number { min: c.min.unwrap_or(-OPEN), max: c.max.unwrap_or(OPEN), step, integer }
}

fn choices(items: &[String]) -> WidgetKind {
    WidgetKind::Select { options: items.iter().map(|s| SharedString::from(s.clone())).collect::<Rc<[_]>>() }
}

/// A model reference shows as a one-option list holding its name (the model picker is A4's).
fn model_choice(value: Option<&Json>) -> WidgetKind {
    let name = value.and_then(|v| v.get("name")).and_then(Json::as_str).unwrap_or("none");
    choices(&[name.to_owned()])
}

/// The widget an unlinked input shows, or `None` for link-only and non-constant types.
pub fn widget_for(port: &PortSpec, ty: Option<&Type>, value: Option<&Json>) -> Option<WidgetKind> {
    if port.link_only {
        return None;
    }
    let ty = ty.or(port.ty.concrete());
    let integer = matches!(ty, Some(Type::Int));
    let c = &port.constraints;
    let by_hint = port.widget.as_ref().map(|hint| match hint {
        WidgetHint::Slider { .. } if integer => number(port, true),
        WidgetHint::Slider { .. } => {
            WidgetKind::Slider { min: c.min.unwrap_or(0.0), max: c.max.unwrap_or(1.0), step: c.step.unwrap_or(0.01) }
        }
        WidgetHint::Number {} => number(port, integer),
        WidgetHint::Select {} => choices(&c.choices),
        WidgetHint::Toggle {} => WidgetKind::Toggle,
        WidgetHint::Seed {} => WidgetKind::Seed,
        WidgetHint::Model { .. } => model_choice(value),
        _ => WidgetKind::Text,
    });
    if by_hint.is_some() {
        return by_hint;
    }
    Some(match ty? {
        Type::Int => number(port, true),
        Type::Float if c.min.is_some() && c.max.is_some() => {
            WidgetKind::Slider { min: c.min.unwrap_or(0.0), max: c.max.unwrap_or(1.0), step: c.step.unwrap_or(0.01) }
        }
        Type::Float => number(port, false),
        Type::String if !c.choices.is_empty() => choices(&c.choices),
        Type::String | Type::File(_) => WidgetKind::Text,
        Type::Bool => WidgetKind::Toggle,
        Type::Seed => WidgetKind::Seed,
        Type::ModelFile(_) => model_choice(value),
        _ => return None,
    })
}

/// The value a row shows for a constant (`None`: the input is unset).
pub fn value_of(kind: &WidgetKind, json: Option<&Json>) -> Value {
    let num = json.and_then(Json::as_f64);
    match kind {
        WidgetKind::Slider { min, .. } => Value::Float(num.unwrap_or(*min)),
        WidgetKind::Number { integer: false, .. } => Value::Float(num.unwrap_or_default()),
        WidgetKind::Number { .. } => Value::Int(num.map_or(0, |v| v as i64)),
        WidgetKind::Toggle => Value::Bool(json.and_then(Json::as_bool).unwrap_or(false)),
        WidgetKind::Seed => {
            let v = json.and_then(|j| j.get("value").and_then(Json::as_f64).or(j.as_f64()));
            Value::Int(v.map_or(0, |v| v as i64))
        }
        WidgetKind::Select { options } => {
            let text = json.and_then(|j| j.as_str().or_else(|| j.get("name").and_then(Json::as_str)));
            Value::Choice(text.and_then(|t| options.iter().position(|o| o.as_ref() == t)).unwrap_or(0))
        }
        WidgetKind::Text => Value::Text(match json {
            None | Some(Json::Null) => SharedString::default(),
            Some(Json::String(s)) => s.clone().into(),
            Some(j) => j.get("path").and_then(Json::as_str).map_or_else(|| j.to_string(), str::to_owned).into(),
        }),
    }
}

/// The constant `SetInput` writes for a row value; `previous` is the constant it replaces.
pub fn to_json(kind: &WidgetKind, value: &Value, previous: Option<&Json>) -> Json {
    match (kind, value) {
        (WidgetKind::Seed, v) => {
            let mode = previous.and_then(|p| p.get("mode")).cloned().unwrap_or_else(|| json!("fixed"));
            json!({"mode": mode, "value": v.as_f64().max(0.0) as u64})
        }
        (WidgetKind::Select { options }, Value::Choice(i)) => {
            let text = options.get(*i).map(|s| s.to_string()).unwrap_or_default();
            match previous {
                // A model reference keeps its hash, kind and arch when its name is picked again.
                Some(p) if p.get("name").and_then(Json::as_str) == Some(text.as_str()) => p.clone(),
                _ => json!(text),
            }
        }
        (_, Value::Float(v)) => json!(v),
        (_, Value::Int(v)) => json!(v),
        (_, Value::Bool(v)) => json!(v),
        (_, Value::Choice(i)) => json!(i),
        (_, Value::Text(s)) => match previous {
            Some(p) if p.get("path").is_some() => json!({"path": s.as_ref()}),
            _ => json!(s.as_ref()),
        },
    }
}
