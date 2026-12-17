//! The Variable node: a plain variable's text, or a secret by name (its value stays in the keychain until a
//! request is sent).

use crate::vars::{self, VarKind, Variables};
use graft_std::{Args, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, PortName};
use std::collections::BTreeMap;

pub fn run_with(
    a: &Args<'_>,
    vars: &dyn Variables,
) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let name = a.opt_string("name")?.unwrap_or("").trim().to_owned();
    if name.is_empty() {
        return Err(NodeError::Invalid(
            "choose a variable: its NAME as in Preferences > Variables".into(),
        ));
    }
    if !vars::valid_name(&name) {
        return Err(NodeError::Invalid(format!(
            "{name:?} is not a variable name (letters, digits and _, not starting with a digit)"
        )));
    }
    let mut o = BTreeMap::new();
    match vars.lookup(&name).map_err(NodeError::Invalid)? {
        None => return Err(NodeError::Invalid(vars::not_set(&name))),
        Some(VarKind::Plain(text)) => {
            o.insert(PortName::new("text"), RValue::string(text));
            o.insert(PortName::new("secret"), RValue::Const(ConstValue::Null));
        }
        Some(VarKind::Secret { .. }) => {
            // Only the name travels; nothing reads the keychain here.
            o.insert(PortName::new("text"), RValue::Const(ConstValue::Null));
            o.insert(PortName::new("secret"), RValue::string(name));
        }
    }
    Ok(o)
}

pub(crate) fn run(_: &RustCtx<'_>, a: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let vars = vars::installed().map_err(NodeError::Invalid)?;
    run_with(a, &*vars)
}
