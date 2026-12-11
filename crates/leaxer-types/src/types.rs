//! Port types (contract C1). Text form: `Int`, `Latent<sdxl>`, `Model<A: flux1>`, `List<Image>`,
//! `Opaque<leaxer.detect.detections>`, `File<image/*>`, `ModelFile<lora>`, `T`.
//! Identifiers starting with an upper-case ASCII letter inside `<…>` (or alone) are type variables.

use crate::{string_id, string_serde, VarName};
use std::{collections::BTreeMap, fmt, str::FromStr};

string_id!(
    /// Dotted architecture path. A descendant is accepted where an ancestor is required:
    /// `flux1.dev` fits `flux1`. Registered by plugins (`ArchSpec`).
    ArchId
);
string_id!(
    /// `<plugin>.<kind>`, e.g. `leaxer.detect.detections`.
    OpaqueKind
);
string_id!(
    /// MIME type or pattern: `image/png`, `image/*`, `*/*`.
    Mime
);
string_id!(
    /// Model file kind: `checkpoint`, `diffusion_model`, `vae`, `lora`, `text_encoder`, `upscale`,
    /// `detector`, `sam`, `lut`, … (open set). One identifier, never a union: variants of a kind
    /// (detector `bbox` / `segm`) are a registry attribute (`Detected::subtype`), not part of the type.
    ModelKind
);

impl ArchId {
    /// True when `self` equals `ancestor` or descends from it (`flux1.dev` within `flux1`).
    pub fn is_within(&self, ancestor: &ArchId) -> bool {
        let (s, a) = (self.as_str(), ancestor.as_str());
        s == a || (s.len() > a.len() && s.starts_with(a) && s.as_bytes()[a.len()] == b'.')
    }
    /// The root family: `flux1` for `flux1.dev`.
    pub fn family(&self) -> &str {
        self.as_str().split('.').next().unwrap_or_default()
    }
}

impl Mime {
    /// `image/png` matches `image/*` and `*/*`.
    pub fn matches(&self, pattern: &Mime) -> bool {
        let (p, s) = (pattern.as_str(), self.as_str());
        p == "*/*" || p == s || p.strip_suffix("/*").is_some_and(|top| s.split('/').next() == Some(top))
    }
}

/// Constructors that take an architecture parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ArchCtor {
    Model,
    Clip,
    Vae,
    Conditioning,
    Latent,
}

impl ArchCtor {
    pub fn name(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Clip => "Clip",
            Self::Vae => "Vae",
            Self::Conditioning => "Conditioning",
            Self::Latent => "Latent",
        }
    }
    fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "Model" => Self::Model,
            "Clip" => Self::Clip,
            "Vae" => Self::Vae,
            "Conditioning" => Self::Conditioning,
            "Latent" => Self::Latent,
            _ => return None,
        })
    }
    pub fn apply(self, arch: ArchId) -> Type {
        match self {
            Self::Model => Type::Model(arch),
            Self::Clip => Type::Clip(arch),
            Self::Vae => Type::Vae(arch),
            Self::Conditioning => Type::Conditioning(arch),
            Self::Latent => Type::Latent(arch),
        }
    }
}

/// A concrete port type.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Type {
    Int,
    Float,
    String,
    Bool,
    Seed,
    /// Batch tensor `[B,H,W,C]` float 0..1, C = 3 or 4.
    Image,
    /// Batch tensor `[B,H,W]` float 0..1.
    Mask,
    /// Declared for product scope.
    Audio,
    /// Declared for product scope.
    Video,
    Model(ArchId),
    Clip(ArchId),
    Vae(ArchId),
    Conditioning(ArchId),
    Latent(ArchId),
    /// A sequence of separate values (sizes may differ). Distinct from a batch.
    List(Box<Type>),
    Opaque(OpaqueKind),
    File(Mime),
    /// Hash-addressed reference to a model file (`ModelRef` value).
    ModelFile(ModelKind),
}

impl Type {
    pub fn arch(&self) -> Option<&ArchId> {
        match self {
            Self::Model(a) | Self::Clip(a) | Self::Vae(a) | Self::Conditioning(a) | Self::Latent(a) => Some(a),
            _ => None,
        }
    }
}

/// What node specs declare: a type that may contain variables.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TypeExpr {
    Concrete(Type),
    /// `Latent<A>`, `Model<A: flux1>`.
    ArchVar { ctor: ArchCtor, var: VarName, bound: Option<ArchId> },
    /// `T`.
    Var(VarName),
    /// `List<T>` when the element contains a variable.
    List(Box<TypeExpr>),
}

/// How a source type was made to fit a destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Coercion {
    None,
    IntToFloat,
    SeedToInt,
    IntToSeed,
    /// `List<T>` into a `T` port: the node is mapped over the list (zip; length 1 broadcasts).
    ImplicitMap,
}

/// Why a link is refused. Display text is shown in the UI and returned verbatim over MCP.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Mismatch {
    #[error("architecture mismatch: expected {expected}, found {found}")]
    Arch { expected: String, found: String },
    #[error("type mismatch: expected {expected}, found {found}")]
    Kind { expected: String, found: String },
    #[error("{var} is already bound to {bound}, cannot also be {found}")]
    Binding { var: String, bound: String, found: String },
    #[error("unbound type variable {var}")]
    Unbound { var: String },
    #[error("{var} must be one of {allowed}, found {found}")]
    Bound { var: String, allowed: String, found: String },
}

/// Per-node-instance variable bindings built while type checking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub archs: BTreeMap<VarName, ArchId>,
    pub types: BTreeMap<VarName, Type>,
    /// `one_of` bounds of whole-type variables, seeded from the node's `type_params` before checking.
    pub type_bounds: BTreeMap<VarName, Vec<Type>>,
}

/// Can `src` feed `dst`? Binds variables in `env`. The one rule used by wire snapping, the
/// `Connect` edit op, validation and the compiler (see `docs/contracts/types.md` §Assignability).
pub fn assignable(src: &Type, dst: &TypeExpr, env: &mut Bindings) -> Result<Coercion, Mismatch> {
    let _ = (src, dst, env);
    todo!("core lane: assignability and unification")
}

/// Substitute bindings into an expression; `None` while a variable is unbound.
pub fn substitute(expr: &TypeExpr, env: &Bindings) -> Option<Type> {
    let _ = (expr, env);
    todo!("core lane: substitution")
}

fn is_var(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !matches!(s, "Int" | "Float" | "String" | "Bool" | "Seed" | "Image" | "Mask" | "Audio" | "Video")
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int => f.write_str("Int"),
            Self::Float => f.write_str("Float"),
            Self::String => f.write_str("String"),
            Self::Bool => f.write_str("Bool"),
            Self::Seed => f.write_str("Seed"),
            Self::Image => f.write_str("Image"),
            Self::Mask => f.write_str("Mask"),
            Self::Audio => f.write_str("Audio"),
            Self::Video => f.write_str("Video"),
            Self::Model(a) => write!(f, "Model<{a}>"),
            Self::Clip(a) => write!(f, "Clip<{a}>"),
            Self::Vae(a) => write!(f, "Vae<{a}>"),
            Self::Conditioning(a) => write!(f, "Conditioning<{a}>"),
            Self::Latent(a) => write!(f, "Latent<{a}>"),
            Self::List(t) => write!(f, "List<{t}>"),
            Self::Opaque(k) => write!(f, "Opaque<{k}>"),
            Self::File(m) => write!(f, "File<{m}>"),
            Self::ModelFile(k) => write!(f, "ModelFile<{k}>"),
        }
    }
}

impl fmt::Display for TypeExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Concrete(t) => t.fmt(f),
            Self::ArchVar { ctor, var, bound: Some(b) } => write!(f, "{}<{var}: {b}>", ctor.name()),
            Self::ArchVar { ctor, var, bound: None } => write!(f, "{}<{var}>", ctor.name()),
            Self::Var(v) => v.fmt(f),
            Self::List(e) => write!(f, "List<{e}>"),
        }
    }
}

impl FromStr for TypeExpr {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim();
        let bad = || format!("bad type expression {s:?}");
        let Some(open) = s.find('<') else {
            return Ok(match s {
                "Int" => Self::Concrete(Type::Int),
                "Float" => Self::Concrete(Type::Float),
                "String" => Self::Concrete(Type::String),
                "Bool" => Self::Concrete(Type::Bool),
                "Seed" => Self::Concrete(Type::Seed),
                "Image" => Self::Concrete(Type::Image),
                "Mask" => Self::Concrete(Type::Mask),
                "Audio" => Self::Concrete(Type::Audio),
                "Video" => Self::Concrete(Type::Video),
                v if is_var(v) => Self::Var(VarName::new(v)),
                _ => return Err(bad()),
            });
        };
        let inner = s.strip_suffix('>').ok_or_else(bad)?[open + 1..].trim();
        Ok(match &s[..open] {
            "List" => match inner.parse::<TypeExpr>()? {
                Self::Concrete(t) => Self::Concrete(Type::List(Box::new(t))),
                e => Self::List(Box::new(e)),
            },
            "Opaque" => Self::Concrete(Type::Opaque(OpaqueKind::new(inner))),
            "File" => Self::Concrete(Type::File(Mime::new(inner))),
            "ModelFile" => Self::Concrete(Type::ModelFile(ModelKind::new(inner))),
            c => {
                let ctor = ArchCtor::from_name(c).ok_or_else(bad)?;
                let (head, bound) = match inner.split_once(':') {
                    Some((v, b)) => (v.trim(), Some(ArchId::new(b.trim()))),
                    None => (inner, None),
                };
                if is_var(head) {
                    Self::ArchVar { ctor, var: VarName::new(head), bound }
                } else if bound.is_none() && !head.is_empty() {
                    Self::Concrete(ctor.apply(ArchId::new(head)))
                } else {
                    return Err(bad());
                }
            }
        })
    }
}

impl FromStr for Type {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.parse::<TypeExpr>()? {
            TypeExpr::Concrete(t) => Ok(t),
            _ => Err(format!("{s:?} is not a concrete type")),
        }
    }
}

string_serde!(Type, "Type");
string_serde!(TypeExpr, "TypeExpr");
