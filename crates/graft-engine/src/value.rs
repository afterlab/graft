//! Run-time values. Scalars live on the host as constants; tensors, models and opaque values stay in
//! the worker that made them (the host holds the descriptor); a disk-cache hit is a host bundle that is
//! imported into a worker only when one reads it. Every value carries an identity digest (a Merkle hash
//! of the node type and its inputs) that names it in the effects ledger.

use crate::hold::{Hold, Holder};
use graft_compile::canonical_const;
use graft_protocol::{ValueDesc, ValueMeta, ValueRepr};
use graft_types::*;
use graft_workers::{EnvId, HostValue};
use std::{path::Path, str::FromStr, sync::Arc};

pub(crate) type Ident = [u8; 32];

#[derive(Clone, Debug)]
pub(crate) enum Val {
    Const(ConstValue),
    /// Produced by a worker of `env` (resident handle, file, bytes, structured inline value).
    Worker {
        env: EnvId,
        desc: Arc<ValueDesc>,
        /// Keeps a resident value in its worker; none for files, inline values and descriptors read back
        /// from the disk cache.
        hold: Option<Arc<Hold>>,
    },
    /// Materialised on the host (a disk-cache hit).
    Host(Arc<HostValue>),
    List(Vec<Value>),
}

#[derive(Clone, Debug)]
pub(crate) struct Value {
    pub v: Val,
    pub id: Ident,
}

/// Memory a value keeps: a worker's resident value or a bundle on the host.
pub(crate) enum Held<'a> {
    Worker(&'a Arc<Hold>),
    Host(&'a Arc<HostValue>),
}

pub(crate) fn digest(parts: &[&[u8]]) -> Ident {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Lower-case hex of an identity digest.
pub(crate) fn hex(id: &Ident) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// The identity of a node or region run: its type and its inputs' identities; `fresh` (a `cache: none`
/// node, whose output is not a function of its inputs) mixes in a new UUID every time.
pub(crate) fn run_ident(
    ty: &str,
    inputs: &std::collections::BTreeMap<PortName, Value>,
    fresh: bool,
) -> Ident {
    let mut parts: Vec<Vec<u8>> = vec![ty.as_bytes().to_vec()];
    for (p, v) in inputs {
        parts.push(p.as_str().as_bytes().to_vec());
        parts.push(v.id.to_vec());
    }
    if fresh {
        parts.push(uuid::Uuid::now_v7().as_bytes().to_vec());
    }
    digest(&parts.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

/// The identity of item `index` of a list (or of output `tag` of a node).
pub(crate) fn sub_ident(id: &Ident, tag: &str, index: u64) -> Ident {
    digest(&[id, tag.as_bytes(), &index.to_le_bytes()])
}

impl Value {
    pub fn constant(c: ConstValue) -> Self {
        let id = digest(&[b"const", &canonical_const(&c)]);
        Self {
            v: Val::Const(c),
            id,
        }
    }

    /// Its identity is its content: no code and no file behind it can have made another value of the same identity.
    pub(crate) fn tells_its_content(&self) -> bool {
        fn names_a_model(c: &ConstValue) -> bool {
            match c {
                ConstValue::ModelFile(_) => true,
                ConstValue::List(items) => items.iter().any(names_a_model),
                _ => false,
            }
        }
        (self.as_const())
            .is_some_and(|c| !names_a_model(c) && Self::constant(c.clone()).id == self.id)
    }

    pub(crate) fn from_items(items: Vec<Value>, id: Ident) -> Self {
        Self {
            v: Val::List(items),
            id,
        }
    }

    /// A worker result: scalar inline values become constants, lists are split into items.
    pub(crate) fn from_worker(holder: &Holder, desc: ValueDesc, id: Ident) -> Self {
        match desc.repr {
            ValueRepr::Inline { ref value } if is_scalar(&desc.ty) => Self {
                v: Val::Const(scalar(&desc.ty, value)),
                id,
            },
            ValueRepr::List { items } => {
                let items = items
                    .into_iter()
                    .enumerate()
                    .map(|(i, d)| Self::from_worker(holder, d, sub_ident(&id, "item", i as u64)))
                    .collect();
                Self {
                    v: Val::List(items),
                    id,
                }
            }
            _ => {
                let hold = match &desc.repr {
                    ValueRepr::Resident { id, worker, .. } if **worker == *holder.worker => {
                        Some(holder.hold(*id))
                    }
                    _ => None,
                };
                Self {
                    v: Val::Worker {
                        env: holder.env.clone(),
                        desc: Arc::new(desc),
                        hold,
                    },
                    id,
                }
            }
        }
    }

    /// Visits what this value keeps in memory.
    pub(crate) fn held(&self, f: &mut dyn FnMut(Held<'_>)) {
        match &self.v {
            Val::Worker { hold: Some(h), .. } => f(Held::Worker(h)),
            Val::Host(h) => f(Held::Host(h)),
            Val::List(items) => items.iter().for_each(|i| i.held(f)),
            Val::Worker { .. } | Val::Const(_) => {}
        }
    }

    pub fn ty(&self) -> Option<Type> {
        match &self.v {
            Val::Const(c) => const_type(c),
            Val::Worker { desc, .. } => Some(desc.ty.clone()),
            Val::Host(h) => Some(h.ty.clone()),
            Val::List(items) => items
                .first()
                .and_then(Value::ty)
                .map(|t| Type::List(Box::new(t))),
        }
    }

    /// The items of a list value (a constant list, a list of values or a worker list).
    pub fn items(&self) -> Option<Vec<Value>> {
        match &self.v {
            Val::List(items) => Some(items.clone()),
            Val::Const(ConstValue::List(items)) => Some(
                items
                    .iter()
                    .enumerate()
                    .map(|(i, c)| Self {
                        v: Val::Const(c.clone()),
                        id: sub_ident(&self.id, "item", i as u64),
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    pub(crate) fn as_const(&self) -> Option<&ConstValue> {
        match &self.v {
            Val::Const(c) => Some(c),
            _ => None,
        }
    }

    /// Worker values that a stale worker id makes unreadable: resident values without a descriptor.
    /// False when the value names a file that is gone (a preview that made room for newer ones; a cached output of
    /// a workflow whose folder was moved still points at the old input path): such a cache entry must not be reused.
    /// A relative path is one of the input folder, which is looked up when the file is read.
    pub(crate) fn files_present(&self) -> bool {
        match &self.v {
            Val::Worker { desc, hold, .. } => {
                let there = |p: &String| Path::new(p).exists();
                repr_files_present(&desc.repr)
                    && hold.as_ref().is_none_or(|h| h.files().iter().all(there))
                    && match (&desc.meta, hold) {
                        // What a node view plays of a sound this session made.
                        (ValueMeta::Audio { preview, .. }, Some(_)) => {
                            preview.as_ref().is_none_or(there)
                        }
                        _ => true,
                    }
            }
            Val::List(items) => items.iter().all(Value::files_present),
            Val::Const(c) => const_files_present(c),
            Val::Host(_) => true,
        }
    }

    /// Visits the paths this value names or still reads from.
    pub(crate) fn files(&self, f: &mut dyn FnMut(&str)) {
        match &self.v {
            Val::Worker { desc, hold, .. } => {
                desc_files(desc, f);
                if let Some(h) = hold {
                    h.files().iter().for_each(|p| f(p));
                }
            }
            Val::List(items) => items.iter().for_each(|i| i.files(f)),
            Val::Const(c) => const_files(c, f),
            Val::Host(_) => {}
        }
    }

    pub(crate) fn residents(&self, out: &mut Vec<(EnvId, String, u64, bool)>) {
        match &self.v {
            Val::Worker { env, desc, .. } => {
                if let ValueRepr::Resident {
                    id,
                    worker,
                    descriptor,
                } = &desc.repr
                {
                    out.push((env.clone(), worker.clone(), *id, descriptor.is_some()));
                }
            }
            Val::List(items) => items.iter().for_each(|i| i.residents(out)),
            _ => {}
        }
    }
}

fn const_files(c: &ConstValue, f: &mut dyn FnMut(&str)) {
    match c {
        ConstValue::File(file) => f(&file.path),
        ConstValue::List(items) => items.iter().for_each(|c| const_files(c, f)),
        _ => {}
    }
}

fn const_files_present(c: &ConstValue) -> bool {
    let mut there = true;
    const_files(c, &mut |p| {
        let path = Path::new(p);
        there &= !path.is_absolute() || path.exists();
    });
    there
}

/// Every text in some JSON: a path can be anywhere in what a node says about its file (a poster, a texture).
pub(crate) fn json_texts(v: &serde_json::Value, f: &mut dyn FnMut(&str)) {
    match v {
        serde_json::Value::String(s) => f(s),
        serde_json::Value::Array(items) => items.iter().for_each(|v| json_texts(v, f)),
        serde_json::Value::Object(map) => map.values().for_each(|v| json_texts(v, f)),
        _ => {}
    }
}

fn desc_files(desc: &ValueDesc, f: &mut dyn FnMut(&str)) {
    if let ValueMeta::Audio {
        preview: Some(p), ..
    } = &desc.meta
    {
        f(p);
    }
    match &desc.repr {
        ValueRepr::File { path, meta, .. } => {
            f(path);
            json_texts(meta, f);
        }
        ValueRepr::Inline { value } => json_texts(value, f),
        ValueRepr::List { items } => items.iter().for_each(|d| desc_files(d, f)),
        _ => {}
    }
}

fn repr_files_present(repr: &ValueRepr) -> bool {
    match repr {
        ValueRepr::File { path, tensors, .. } if tensors.is_empty() => {
            std::path::Path::new(path).exists()
        }
        ValueRepr::Inline { value } => value
            .get("path")
            .and_then(|p| p.as_str())
            .is_none_or(|p| std::path::Path::new(p).exists()),
        ValueRepr::List { items } => items.iter().all(|d| repr_files_present(&d.repr)),
        _ => true,
    }
}

pub(crate) fn is_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Int | Type::Float | Type::String | Type::Bool | Type::Seed
    )
}

fn scalar(ty: &Type, v: &serde_json::Value) -> ConstValue {
    match ty {
        Type::Int => v.as_i64().map_or(ConstValue::Null, ConstValue::Int),
        Type::Float => v.as_f64().map_or(ConstValue::Null, ConstValue::Float),
        Type::Bool => v.as_bool().map_or(ConstValue::Null, ConstValue::Bool),
        Type::String => v
            .as_str()
            .map_or(ConstValue::Null, |s| ConstValue::String(s.to_owned())),
        Type::Seed => match v.as_u64() {
            Some(value) => ConstValue::Seed(SeedSpec {
                mode: SeedMode::Fixed,
                value,
            }),
            None => serde_json::from_value(v.clone()).map_or(ConstValue::Null, ConstValue::Seed),
        },
        _ => ConstValue::Null,
    }
}

/// A JSON constant read back against its type (the inverse of serialising a `ConstValue`).
pub(crate) fn typed_const(ty: Option<&Type>, v: &serde_json::Value) -> ConstValue {
    match ty {
        Some(t) if is_scalar(t) => scalar(t, v),
        Some(Type::ModelFile(_)) => {
            serde_json::from_value(v.clone()).map_or(ConstValue::Null, ConstValue::ModelFile)
        }
        Some(Type::ModelDir(_)) => serde_json::from_value::<graft_types::ModelRef>(v.clone())
            .map_or(ConstValue::Null, |m| {
                ConstValue::ModelFile(graft_types::ModelRef { folder: true, ..m })
            }),
        Some(Type::File(_)) => {
            serde_json::from_value(v.clone()).map_or(ConstValue::Null, ConstValue::File)
        }
        Some(Type::List(e)) => match v.as_array() {
            Some(items) => {
                ConstValue::List(items.iter().map(|i| typed_const(Some(e), i)).collect())
            }
            None => ConstValue::Null,
        },
        _ => serde_json::from_value(v.clone()).unwrap_or(ConstValue::Null),
    }
}

pub(crate) fn const_type(c: &ConstValue) -> Option<Type> {
    Some(match c {
        ConstValue::Null => return None,
        ConstValue::Bool(_) => Type::Bool,
        ConstValue::Int(_) => Type::Int,
        ConstValue::Float(_) => Type::Float,
        ConstValue::String(_) => Type::String,
        ConstValue::Seed(_) => Type::Seed,
        ConstValue::ModelFile(m) => m.port_type(),
        ConstValue::File(_) => Type::from_str("File<application/octet-stream>").ok()?,
        ConstValue::List(items) => Type::List(Box::new(items.first().and_then(const_type)?)),
    })
}

/// Applies a link coercion to a constant (`IntToFloat`, `SeedToInt`, `IntToSeed`).
pub(crate) fn coerce(v: Value, c: Coercion) -> Value {
    let id = v.id;
    let out = match (c, v.as_const()) {
        (Coercion::IntToFloat, Some(ConstValue::Int(i))) => ConstValue::Float(*i as f64),
        (Coercion::SeedToInt, Some(ConstValue::Seed(s))) => ConstValue::Int(s.value as i64),
        (Coercion::IntToSeed, Some(ConstValue::Int(i))) => ConstValue::Seed(SeedSpec {
            mode: SeedMode::Fixed,
            value: (*i).max(0) as u64,
        }),
        _ => return v,
    };
    Value {
        v: Val::Const(out),
        id,
    }
}
