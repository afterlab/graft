//! Typed access to a node's inputs, with one-sentence errors that name the port.

use crate::value::{NodeError, Outputs, RValue};
use graft_types::*;
use std::collections::BTreeMap;

/// A node's inputs by port name.
pub struct Args<'a>(pub &'a BTreeMap<PortName, RValue>);

fn bad(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

impl Args<'_> {
    pub fn get(&self, name: &str) -> Option<&RValue> {
        self.0
            .get(&PortName::new(name))
            .filter(|v| !matches!(v, RValue::Const(ConstValue::Null)))
    }

    fn required(&self, name: &str) -> Result<&RValue, NodeError> {
        self.get(name)
            .ok_or_else(|| bad(format!("{name} has no value")))
    }

    fn constant(&self, name: &str) -> Result<&ConstValue, NodeError> {
        match self.required(name)? {
            RValue::Const(c) => Ok(c),
            _ => Err(bad(format!("{name} must be a plain value"))),
        }
    }

    pub fn int(&self, name: &str) -> Result<i64, NodeError> {
        match self.constant(name)? {
            ConstValue::Int(i) => Ok(*i),
            ConstValue::Seed(s) => {
                i64::try_from(s.value).map_err(|_| bad(format!("{name} is too large")))
            }
            _ => Err(bad(format!("{name} must be an Int"))),
        }
    }

    pub fn float(&self, name: &str) -> Result<f64, NodeError> {
        match self.constant(name)? {
            ConstValue::Float(f) => Ok(*f),
            ConstValue::Int(i) => Ok(*i as f64),
            _ => Err(bad(format!("{name} must be a Float"))),
        }
    }

    pub fn bool(&self, name: &str) -> Result<bool, NodeError> {
        match self.constant(name)? {
            ConstValue::Bool(b) => Ok(*b),
            _ => Err(bad(format!("{name} must be a Bool"))),
        }
    }

    pub fn string(&self, name: &str) -> Result<&str, NodeError> {
        match self.constant(name)? {
            ConstValue::String(s) => Ok(s),
            _ => Err(bad(format!("{name} must be a String"))),
        }
    }

    pub(crate) fn opt_string(&self, name: &str) -> Result<Option<&str>, NodeError> {
        self.get(name).map(|_| self.string(name)).transpose()
    }

    pub(crate) fn opt_file(&self, name: &str) -> Result<Option<&FileRef>, NodeError> {
        match self.get(name) {
            None => Ok(None),
            Some(RValue::Const(ConstValue::File(f))) => Ok(Some(f)),
            Some(_) => Err(bad(format!("{name} must be a File"))),
        }
    }

    /// A seed port as a number; an `Int` is accepted too (the compiler coerces links).
    pub fn seed(&self, name: &str) -> Result<u64, NodeError> {
        match self.constant(name)? {
            ConstValue::Seed(s) => Ok(s.value),
            ConstValue::Int(i) => {
                u64::try_from(*i).map_err(|_| bad(format!("{name} must not be negative")))
            }
            _ => Err(bad(format!("{name} must be a Seed"))),
        }
    }

    /// The instances `name.N` of a variadic input that hold anything, in index order.
    pub fn variadic(&self, name: &str) -> Vec<(u32, &RValue)> {
        let mut items: Vec<(u32, &RValue)> = self
            .0
            .iter()
            .filter(|(p, _)| p.base() == name)
            .filter(|(_, v)| !matches!(v, RValue::Const(ConstValue::Null)))
            .filter_map(|(p, v)| Some((p.variadic_index()?, v)))
            .collect();
        items.sort_by_key(|(i, _)| *i);
        items
    }

    pub(crate) fn variadic_strings(&self, name: &str) -> Result<Vec<&str>, NodeError> {
        self.variadic(name)
            .into_iter()
            .map(|(i, v)| match v {
                RValue::Const(ConstValue::String(s)) => Ok(s.as_str()),
                _ => Err(bad(format!("{} {i} must be text", part(name)))),
            })
            .collect()
    }

    /// A list input (constant lists and run-time lists alike).
    pub fn list(&self, name: &str) -> Result<Vec<RValue>, NodeError> {
        match self.required(name)? {
            RValue::List(items) => Ok(items.clone()),
            RValue::Const(ConstValue::List(items)) => {
                Ok(items.iter().map(RValue::from_const).collect())
            }
            _ => Err(bad(format!("{name} must be a List"))),
        }
    }
}

/// "Part" for the input `parts`, as the card calls its rows.
pub(crate) fn part(name: &str) -> String {
    let one = name.strip_suffix('s').unwrap_or(name);
    let (first, rest) = one.split_at(one.len().min(1));
    first.to_uppercase() + rest
}

/// One output port.
pub(crate) fn out(port: &str, v: RValue) -> Outputs {
    BTreeMap::from([(PortName::new(port), v)])
}

pub(crate) fn text(s: impl Into<String>) -> RValue {
    RValue::string(s)
}

pub(crate) fn int(i: i64) -> RValue {
    RValue::Const(ConstValue::Int(i))
}
