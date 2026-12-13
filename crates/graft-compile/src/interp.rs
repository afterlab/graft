//! Constants interpreted against their port type (`docs/contracts/types.md` §5): `1` on a `Float`
//! port is `1.0`, so the canonical encoding (and the cache key) does not depend on how JSON wrote it.

use graft_types::*;
use serde_json::Value;

/// The typed value of a constant; an unresolved type keeps the JSON shape.
pub(crate) fn interpret(ty: Option<&Type>, v: &Value) -> ConstValue {
    let typed = match (ty, v) {
        (_, Value::Null) => Some(ConstValue::Null),
        (Some(Type::Int), v) => v
            .as_i64()
            .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))
            .map(ConstValue::Int),
        (Some(Type::Float), v) => v.as_f64().map(ConstValue::Float),
        (Some(Type::Bool), Value::Bool(b)) => Some(ConstValue::Bool(*b)),
        (Some(Type::String), Value::String(s)) => Some(ConstValue::String(s.clone())),
        (Some(Type::Seed), v) => serde_json::from_value(v.clone()).ok().map(ConstValue::Seed),
        (Some(Type::ModelFile(_)), v) => serde_json::from_value(v.clone())
            .ok()
            .map(ConstValue::ModelFile),
        (Some(Type::ModelDir(_)), v) => serde_json::from_value::<ModelRef>(v.clone())
            .ok()
            .map(|m| ConstValue::ModelFile(ModelRef { folder: true, ..m })),
        (Some(Type::File(_)), v) => serde_json::from_value(v.clone()).ok().map(ConstValue::File),
        (Some(Type::List(e)), Value::Array(items)) => Some(ConstValue::List(
            items.iter().map(|i| interpret(Some(e), i)).collect(),
        )),
        _ => None,
    };
    typed.unwrap_or_else(|| serde_json::from_value(v.clone()).unwrap_or(ConstValue::Null))
}

/// A value chosen by the compiler (an `arch_defaults` entry) in the JSON form of the port type:
/// `512` on a `String` port becomes `"512"`.
pub(crate) fn conform(ty: Option<&Type>, v: &Value) -> Value {
    match (ty, v) {
        (Some(Type::String), Value::Number(n)) => Value::String(n.to_string()),
        (Some(Type::Int | Type::Float), Value::String(s)) => s
            .parse::<serde_json::Number>()
            .map(Value::Number)
            .unwrap_or_else(|_| v.clone()),
        _ => v.clone(),
    }
}
