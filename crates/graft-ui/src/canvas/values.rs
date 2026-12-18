//! Widget kinds and values ⇄ document constants. A port's widget comes from its spec (the widget
//! hint, constraints and type); a row's value is read from the node's constant (or the port default)
//! and written back as the JSON constant `SetInput` takes, keeping the parts of the old constant the
//! widget does not show (a seed's mode, a model reference's hash).

use gpui_kit::SharedString;
use graft_types::{CurveChannels, PortSpec, Type, WidgetHint};
use serde_json::{Value as Json, json};
use std::rc::Rc;

use super::model::{FileKind, SEED_MAX, Value, WidgetKind};

/// Wide bounds for a number whose spec gives none (exact in f64).
const OPEN: f64 = SEED_MAX as f64;

fn number(port: &PortSpec, integer: bool) -> WidgetKind {
    let c = &port.constraints;
    let step = c.step.unwrap_or(if integer { 1.0 } else { 0.01 });
    WidgetKind::Number { min: c.min.unwrap_or(-OPEN), max: c.max.unwrap_or(OPEN), step, integer }
}

/// A slider over the port's range. An end the port does not set is only where the track ends: a typed number may
/// go past it.
fn slider(port: &PortSpec) -> WidgetKind {
    let c = &port.constraints;
    WidgetKind::Slider {
        min: c.min.unwrap_or(0.0),
        max: c.max.unwrap_or(1.0),
        step: c.step.unwrap_or(0.01),
        limits: (c.min.unwrap_or(f64::NEG_INFINITY), c.max.unwrap_or(f64::INFINITY)),
    }
}

fn extensions(items: &[String]) -> Rc<[String]> {
    items.iter().cloned().collect::<Rc<[_]>>()
}

pub(super) fn choices(items: &[String]) -> WidgetKind {
    WidgetKind::Select { options: items.iter().map(|s| SharedString::from(s.clone())).collect::<Rc<[_]>>() }
}

/// A model input shows a trigger that opens the model picker for its kind of file.
fn model(kind: &str, arch: Option<&str>, folder: bool) -> WidgetKind {
    WidgetKind::Model { kind: SharedString::from(kind.to_owned()), folder, arch: arch.map(|a| SharedString::from(a.to_owned())) }
}

/// The widget an unlinked input shows, or `None` for link-only and non-constant types.
pub fn widget_for(port: &PortSpec, ty: Option<&Type>) -> Option<WidgetKind> {
    if port.link_only {
        return None;
    }
    let ty = ty.or(port.ty.concrete());
    let integer = matches!(ty, Some(Type::Int));
    let c = &port.constraints;
    let by_hint = port.widget.as_ref().map(|hint| match hint {
        WidgetHint::Slider { .. } if integer => number(port, true),
        WidgetHint::Slider { .. } => slider(port),
        WidgetHint::Number {} => number(port, integer),
        WidgetHint::Select {} => choices(&c.choices),
        WidgetHint::Toggle {} => WidgetKind::Toggle,
        WidgetHint::Seed {} => WidgetKind::Seed,
        WidgetHint::Model { kind, arch, .. } => model(kind.as_str(), arch.as_ref().map(|a| a.as_str()), matches!(ty, Some(Type::ModelDir(_)))),
        WidgetHint::Prompt {} => WidgetKind::Prompt,
        WidgetHint::Color { .. } => WidgetKind::Color,
        WidgetHint::Image {} => WidgetKind::File { kind: FileKind::Image, extensions: extensions(&[]) },
        WidgetHint::MaskPainter { image_port } => WidgetKind::Mask { image_port: image_port.as_ref().map(|p| SharedString::from(p.to_string())) },
        WidgetHint::Curve { channels } => WidgetKind::Curve { rgb: matches!(channels, CurveChannels::Rgb) },
        WidgetHint::Pose { image_port } => WidgetKind::Pose { image_port: image_port.as_ref().map(|p| SharedString::from(p.to_string())) },
        WidgetHint::Bbox { image_port, single } => WidgetKind::Bbox { image_port: image_port.as_ref().map(|p| SharedString::from(p.to_string())), single: *single },
        WidgetHint::Points { image_port } => WidgetKind::Points { image_port: image_port.as_ref().map(|p| SharedString::from(p.to_string())) },
        WidgetHint::Crop { image_port } => {
            let WidgetKind::Number { min, max, step, .. } = number(port, true) else { unreachable!() };
            WidgetKind::Crop { image_port: image_port.as_ref().map(|p| SharedString::from(p.to_string())), min, max, step }
        }
        WidgetHint::File { extensions: ext } => WidgetKind::File { kind: FileKind::of_extensions(ext), extensions: extensions(ext) },
        WidgetHint::Folder {} => WidgetKind::Folder { usual: SharedString::default() },
        WidgetHint::Text {} => WidgetKind::Text { multiline: c.multiline },
        WidgetHint::Video {} => WidgetKind::File { kind: FileKind::Video, extensions: extensions(&[]) },
        WidgetHint::Audio {} => WidgetKind::File { kind: FileKind::Audio, extensions: extensions(&[]) },
        WidgetHint::TextFile { extensions: ext } => WidgetKind::File { kind: FileKind::Text, extensions: extensions(ext) },
        WidgetHint::AbcScore {} => WidgetKind::Abc,
        // Seconds: a number row; the audio input's waveform draws and edits the region.
        WidgetHint::TimeRange { .. } => number(port, false),
        WidgetHint::Lyrics { max_chars, max_tokens } => WidgetKind::Lyrics { max_chars: *max_chars, max_tokens: *max_tokens },
        WidgetHint::StructuredCaption {} => WidgetKind::Caption,
        WidgetHint::Variable {} => WidgetKind::Variable,
        WidgetHint::Fields {} => WidgetKind::Fields,
        WidgetHint::RepeatRows { columns, files, tags_from } => WidgetKind::Rows {
            columns: super::controls::repeat_rows::columns(columns),
            list: matches!(ty, Some(Type::List(_))),
            files: files.as_ref().map(|f| SharedString::from(f.to_string())),
            tags_from: tags_from.as_ref().map(|f| SharedString::from(f.to_string())),
        },
    });
    if by_hint.is_some() {
        return by_hint;
    }
    Some(match ty? {
        Type::Int => number(port, true),
        Type::Float if c.min.is_some() && c.max.is_some() => slider(port),
        Type::Float => number(port, false),
        Type::String if !c.choices.is_empty() => choices(&c.choices),
        Type::String if c.multiline => WidgetKind::Prompt,
        Type::String => WidgetKind::Text { multiline: false },
        Type::File(mime) => WidgetKind::File { kind: FileKind::of_mime(&mime.to_string()), extensions: extensions(&[]) },
        Type::Bool => WidgetKind::Toggle,
        Type::Seed => WidgetKind::Seed,
        Type::ModelFile(kind) => model(&kind.to_string(), None, false),
        Type::ModelDir(kind) => model(&kind.to_string(), None, true),
        _ => return None,
    })
}

/// The value a row shows for a constant (`None`: the input is unset).
pub fn value_of(kind: &WidgetKind, json: Option<&Json>) -> Value {
    let num = json.and_then(Json::as_f64);
    match kind {
        WidgetKind::Slider { min, .. } => Value::Float(num.unwrap_or(*min)),
        WidgetKind::Number { integer: false, .. } => Value::Float(num.unwrap_or_default()),
        WidgetKind::Number { .. } | WidgetKind::Crop { .. } => Value::Int(num.map_or(0, |v| v as i64)),
        WidgetKind::Toggle => Value::Bool(json.and_then(Json::as_bool).unwrap_or(false)),
        WidgetKind::Seed => {
            let v = json.and_then(|j| j.get("value").and_then(Json::as_f64).or(j.as_f64()));
            Value::Int(v.map_or(0, |v| v as i64))
        }
        WidgetKind::Select { options } => {
            let text = json.and_then(|j| j.as_str().or_else(|| j.get("name").and_then(Json::as_str)));
            // A value that is none of the options (or none at all) stays what it is: never the first option.
            match options.iter().position(|o| Some(o.as_ref()) == text) {
                Some(i) => Value::Choice(i),
                None => Value::Text(text.unwrap_or_default().to_owned().into()),
            }
        }
        WidgetKind::Model { .. } => Value::Text(json.and_then(|j| j.as_str().or_else(|| j.get("name").and_then(Json::as_str))).unwrap_or_default().to_owned().into()),
        WidgetKind::Text { .. } | WidgetKind::Prompt | WidgetKind::Abc | WidgetKind::Lyrics { .. } | WidgetKind::Caption | WidgetKind::Color | WidgetKind::File { .. } | WidgetKind::Folder { .. } | WidgetKind::Mask { .. } | WidgetKind::Curve { .. } | WidgetKind::Pose { .. } | WidgetKind::Bbox { .. } | WidgetKind::Points { .. } | WidgetKind::Rows { .. } | WidgetKind::Variable | WidgetKind::Fields => Value::Text(match json {
            None | Some(Json::Null) => SharedString::default(),
            Some(Json::String(s)) => s.clone().into(),
            Some(j) => j.get("path").and_then(Json::as_str).map_or_else(|| j.to_string(), str::to_owned).into(),
        }),
    }
}

/// The mode a seed constant names (`fixed` when it names none).
pub fn seed_mode_of(json: Option<&Json>) -> super::model::SeedMode {
    json.and_then(|j| j.get("mode")).and_then(Json::as_str).and_then(super::model::SeedMode::parse).unwrap_or_default()
}

/// The constant `SetInput` writes for a row value; `previous` is the constant it replaces.
pub fn to_json(kind: &WidgetKind, value: &Value, previous: Option<&Json>) -> Json {
    match (kind, value) {
        (WidgetKind::Seed, v) => {
            let mode = previous.and_then(|p| p.get("mode")).cloned().unwrap_or_else(|| json!("fixed"));
            json!({"mode": mode, "value": v.as_f64().max(0.0) as u64})
        }
        (WidgetKind::File { .. } | WidgetKind::Mask { .. }, Value::Text(s)) => {
            let mut file = previous.filter(|p| p.is_object()).cloned().unwrap_or_else(|| json!({}));
            file["path"] = json!(s.as_ref());
            file
        }
        (WidgetKind::Select { options }, Value::Choice(i)) => {
            let text = options.get(*i).map(|s| s.to_string()).unwrap_or_default();
            match previous {
                // A model reference keeps its hash, kind and arch when its name is picked again.
                Some(p) if p.get("name").and_then(Json::as_str) == Some(text.as_str()) => p.clone(),
                _ => json!(text),
            }
        }
        // A list of model references is stored as the JSON array itself, rows on a String port as text.
        (WidgetKind::Rows { list: true, .. }, Value::Text(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!([])),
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
