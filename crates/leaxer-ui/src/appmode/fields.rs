//! One form field per interface input: which editor its type and widget hint call for, its starting
//! value (the interface default, else what the bound node input holds, else the type's zero), and how
//! the editor's entity is read back into a JSON run input.

use gpui_kit::component::input::{InputState, TextareaState};
use gpui_kit::component::slider::SliderState;
use gpui_kit::*;
use leaxer_graph::{GraphDoc, Input, InterfaceInput};
use leaxer_types::WidgetHint;
use serde_json::{Value, json};

pub(super) enum Editor {
    Text(Entity<InputState>),
    Prompt(Entity<TextareaState>),
    Slider(Entity<SliderState>),
    Number(Entity<InputState>),
    Choice(Vec<String>),
    Toggle,
    Seed(Entity<InputState>),
    Model { kind: String },
    File(Entity<InputState>),
    /// A type app mode has no editor for: shown, not editable.
    Fixed,
}

pub(super) struct Field {
    pub input: InterfaceInput,
    pub label: String,
    pub group: String,
    pub integer: bool,
    pub editor: Editor,
    pub value: Value,
    /// Shown under the field: a bad value or the diagnostic a run came back with.
    pub error: Option<String>,
}

pub(super) const SEED_MODES: [&str; 3] = ["fixed", "random", "increment"];

/// What kind of editor an input gets.
pub(super) enum Kind {
    Text,
    Prompt,
    Slider { integer: bool, min: f64, max: f64, step: f64 },
    Number { integer: bool },
    Choice(Vec<String>),
    Toggle,
    Seed,
    Model(String),
    File,
    Fixed,
}

pub(super) fn kind_of(input: &InterfaceInput) -> Kind {
    let p = &input.port;
    let ty = p.ty.to_string();
    if !p.constraints.choices.is_empty() {
        return Kind::Choice(p.constraints.choices.clone());
    }
    match ty.as_str() {
        "Bool" => Kind::Toggle,
        "Seed" => Kind::Seed,
        "Int" | "Float" => {
            let integer = ty == "Int";
            match (p.constraints.min, p.constraints.max) {
                (Some(min), Some(max)) if max > min && !matches!(p.widget, Some(WidgetHint::Number {})) => {
                    let step = p.constraints.step.unwrap_or(if integer { 1.0 } else { (max - min) / 100.0 });
                    Kind::Slider { integer, min, max, step }
                }
                _ => Kind::Number { integer },
            }
        }
        "String" => {
            if matches!(p.widget, Some(WidgetHint::Prompt {})) || p.constraints.multiline {
                Kind::Prompt
            } else {
                Kind::Text
            }
        }
        t if t.starts_with("ModelFile<") => Kind::Model(t.trim_start_matches("ModelFile<").trim_end_matches('>').to_owned()),
        t if t.starts_with("File<") => Kind::File,
        _ => Kind::Fixed,
    }
}

/// The value the form starts with.
pub(super) fn initial_value(doc: &GraphDoc, input: &InterfaceInput, kind: &Kind) -> Value {
    if let Some(v) = &input.port.default {
        return v.clone();
    }
    for bind in &input.bind {
        if let Some(Input::Const { value }) = doc.nodes.get(&bind.node).and_then(|n| n.inputs.get(&bind.port)) {
            return value.clone();
        }
    }
    match kind {
        Kind::Text | Kind::Prompt => json!(""),
        Kind::Slider { min, .. } => json!(min),
        Kind::Number { integer: true } => json!(0),
        Kind::Number { integer: false } => json!(0.0),
        Kind::Choice(c) => json!(c.first().cloned().unwrap_or_default()),
        Kind::Toggle => json!(false),
        Kind::Seed => json!({"mode": "random", "value": 0}),
        Kind::Model(_) | Kind::File | Kind::Fixed => Value::Null,
    }
}

pub(super) fn number_json(text: &str, integer: bool) -> Option<Value> {
    let t = text.trim();
    if integer { t.parse::<i64>().ok().map(Value::from) } else { t.parse::<f64>().ok().filter(|v| v.is_finite()).map(Value::from) }
}

/// A short text of a value for number, text and path inputs.
pub(super) fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Object(o) => o.get("path").and_then(Value::as_str).or_else(|| o.get("value").and_then(|v| v.as_str())).map_or_else(|| o.get("value").map(Value::to_string).unwrap_or_default(), str::to_owned),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
