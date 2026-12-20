//! Constants are plain JSON in documents; this checks one against the type and constraints of the
//! port it sits on (`docs/contracts/types.md` §5).

use graft_types::*;
use serde_json::Value;

/// Why a constant is refused. The variants map to the diagnostic codes `type.mismatch`,
/// `input.range` and `input.choice`.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ConstProblem {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Range(String),
    #[error("{0}")]
    Choice(String),
}

fn invalid(s: impl Into<String>) -> ConstProblem {
    ConstProblem::Invalid(s.into())
}

/// Checks `value` against the (bound) type of `port`. `ty` is `None` while a type variable is still
/// unbound; only the constraints that do not depend on the type are checked then.
pub fn check_const(ty: Option<&Type>, port: &PortSpec, value: &Value) -> Result<(), ConstProblem> {
    if value.is_null() {
        // A null on a variadic port is an empty slot added with `add_variadic_port`.
        return if port.variadic.is_some() {
            Ok(())
        } else {
            Err(invalid(
                "a constant cannot be null; reset the input to use its default",
            ))
        };
    }
    let Some(ty) = ty else { return Ok(()) };
    check_typed(ty, port, value)
}

fn check_typed(ty: &Type, port: &PortSpec, value: &Value) -> Result<(), ConstProblem> {
    match ty {
        Type::Int => {
            let n = value.as_i64().map(|n| n as f64).or_else(|| {
                value
                    .as_f64()
                    .filter(|f| f.fract() == 0.0 && f.abs() < 9.0e15)
            });
            range(
                port,
                n.ok_or_else(|| invalid(format!("expected an integer, found {value}")))?,
            )
        }
        Type::Float => range(
            port,
            value
                .as_f64()
                .ok_or_else(|| invalid(format!("expected a number, found {value}")))?,
        ),
        Type::Bool => value
            .is_boolean()
            .then_some(())
            .ok_or_else(|| invalid(format!("expected true or false, found {value}"))),
        Type::String => string(port, value),
        Type::Seed => {
            let s: SeedSpec = serde_json::from_value(value.clone()).map_err(|_| {
                invalid(format!(
                    "expected a whole number from 0 up or {{\"mode\", \"value\"}}, found {value}"
                ))
            })?;
            if s.value > SeedSpec::MAX {
                Err(invalid("a seed must be below 2^63"))
            } else {
                Ok(())
            }
        }
        Type::ModelFile(kind) | Type::ModelDir(kind) => {
            let m: ModelRef = serde_json::from_value(value.clone())
                .map_err(|e| invalid(format!("expected a model reference: {e}")))?;
            if FileRef::is_absolute_anywhere(&m.name)
                || m.name.split(['/', '\\']).any(|p| p == "..")
            {
                // Graph references are portable: a registry name (relative to a model root) or a hash, never a path.
                return Err(invalid(format!(
                    "model reference {:?} is a path; use the model's name from the registry",
                    m.name
                )));
            }
            if &m.kind != kind {
                Err(invalid(format!(
                    "expected a {kind} model, found a {} model",
                    m.kind
                )))
            } else if m.folder && matches!(ty, Type::ModelFile(_)) {
                Err(invalid("expected a model file, found a model folder"))
            } else {
                Ok(())
            }
        }
        Type::File(_) => {
            let f: FileRef = serde_json::from_value(value.clone())
                .map_err(|e| invalid(format!("expected {{\"path\": …}}: {e}")))?;
            if f.path.is_empty() {
                Err(invalid("the file path is empty"))
            } else {
                Ok(())
            }
        }
        Type::List(elem) => {
            let items = value
                .as_array()
                .ok_or_else(|| invalid(format!("expected a list, found {value}")))?;
            items.iter().try_for_each(|v| check_typed(elem, port, v))
        }
        other => Err(invalid(format!(
            "{other} has no constant form; connect a node instead"
        ))),
    }
}

fn range(port: &PortSpec, n: f64) -> Result<(), ConstProblem> {
    let c = &port.constraints;
    match (c.min, c.max) {
        (Some(min), _) if n < min => Err(ConstProblem::Range(format!(
            "{n} is below the minimum {min}"
        ))),
        (_, Some(max)) if n > max => Err(ConstProblem::Range(format!(
            "{n} is above the maximum {max}"
        ))),
        _ => Ok(()),
    }
}

fn string(port: &PortSpec, value: &Value) -> Result<(), ConstProblem> {
    let s = value
        .as_str()
        .ok_or_else(|| invalid(format!("expected text, found {value}")))?;
    let choices = &port.constraints.choices;
    let auto = s == "auto" && !port.arch_defaults.is_empty();
    if !choices.is_empty() && !auto && !choices.iter().any(|c| c == s) {
        if let Some(plugin) = port.constraints.plugin_of(s) {
            return Err(ConstProblem::Choice(format!(
                "{s} comes from the plugin {plugin}, which is not installed or is turned off"
            )));
        }
        return Err(ConstProblem::Choice(format!(
            "{s:?} is not one of {}",
            choices.join(", ")
        )));
    }
    if let Some(pattern) = &port.constraints.regex {
        // Bounded compile size keeps a hostile pattern from exhausting memory.
        let re = regex::RegexBuilder::new(pattern)
            .size_limit(1 << 20)
            .build()
            .map_err(|e| {
                invalid(format!(
                    "the port's pattern {pattern:?} is not a valid regular expression: {e}"
                ))
            })?;
        if !re.is_match(s) {
            return Err(invalid(format!(
                "{s:?} does not match the pattern {pattern}"
            )));
        }
    }
    if matches!(port.widget, Some(WidgetHint::Color { .. })) {
        let hex = s
            .strip_prefix('#')
            .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()));
        if !matches!(hex.map(str::len), Some(6 | 8)) {
            return Err(invalid("expected #RRGGBB or #RRGGBBAA"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The step is how far a slider moves; only the limits bind a value.
    #[test]
    fn a_number_between_steps_is_taken() {
        let port: PortSpec = serde_json::from_value(json!({"name": "v", "ty": "Float",
            "constraints": {"min": 0.0, "max": 1.0, "step": 0.01}}))
        .unwrap();
        let check = |v: f64| check_const(Some(&Type::Float), &port, &json!(v));
        assert_eq!(check(0.537), Ok(()));
        assert!(matches!(check(1.001), Err(ConstProblem::Range(_))));
    }

    /// What an `Int` input saved stays a value of it when the input becomes a `Seed`.
    #[test]
    fn a_whole_number_is_a_fixed_seed() {
        let port: PortSpec = serde_json::from_value(json!({"name": "seed", "ty": "Seed"})).unwrap();
        let read = |v: Value| {
            check_const(Some(&Type::Seed), &port, &v).map_err(|e| e.to_string())?;
            let s: SeedSpec = serde_json::from_value(v).map_err(|e| e.to_string())?;
            Ok::<_, String>((s.mode, s.value))
        };
        let max = i64::MAX as u64;
        for n in [0, 7, (1 << 53) + 1, max] {
            assert_eq!(read(json!(n)), Ok((SeedMode::Fixed, n)));
            let object = json!({"mode": "increment", "value": n});
            assert_eq!(read(object), Ok((SeedMode::Increment, n)));
        }
        assert_eq!(read(json!(42.0)), Ok((SeedMode::Fixed, 42)));
        for bad in [
            json!(-1),
            json!(1.5),
            json!(max + 1),
            json!("7"),
            json!({"value": 7}),
        ] {
            assert!(read(bad.clone()).is_err(), "{bad}");
        }
    }
}
