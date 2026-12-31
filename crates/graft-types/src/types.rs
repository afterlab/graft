//! Port types (contract C1). Text form: `Int`, `Latent<sdxl>`, `Model<A: flux1>`, `List<Image>`,
//! `Opaque<graft.detect.detections>`, `File<image/*>`, `ModelFile<lora>`, `ModelDir<text_encoder>`, `T`.
//! Identifiers starting with an upper-case ASCII letter inside `<…>` (or alone) are type variables.

use crate::{VarName, string_id, string_serde};
use std::{fmt, str::FromStr};

string_id!(
    /// Dotted architecture path. A descendant is accepted where an ancestor is required:
    /// `flux1.dev` fits `flux1`. Registered by plugins (`ArchSpec`).
    ArchId
);
string_id!(
    /// `<plugin>.<kind>`, e.g. `graft.detect.detections`.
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
    /// The dotted parent: `flux1` for `flux1.dev`, `None` for a family.
    pub fn parent(&self) -> Option<ArchId> {
        self.as_str().rsplit_once('.').map(|(p, _)| ArchId::new(p))
    }
    /// Number of segments: 1 for `flux1`, 2 for `flux1.dev`.
    pub fn depth(&self) -> usize {
        self.as_str().split('.').count()
    }
    /// `[a-z0-9_]+` segments joined by dots, the first starting with a letter.
    pub fn is_valid(s: &str) -> bool {
        s.starts_with(|c: char| c.is_ascii_lowercase())
            && s.split('.').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            })
    }
    /// Of two architectures on one ancestor chain, the more specific; `None` when they are on
    /// different chains (`sdxl` and `flux1`, or `flux1.dev` and `flux1.schnell`).
    pub(crate) fn more_specific<'a>(&'a self, other: &'a ArchId) -> Option<&'a ArchId> {
        if self.is_within(other) {
            Some(self)
        } else if other.is_within(self) {
            Some(other)
        } else {
            None
        }
    }
}

impl Mime {
    /// `image/png` matches `image/*` and `*/*`.
    pub fn matches(&self, pattern: &Mime) -> bool {
        let (p, s) = (pattern.as_str(), self.as_str());
        p == "*/*"
            || p == s
            || p.strip_suffix("/*")
                .is_some_and(|top| s.split('/').next() == Some(top))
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
    /// Batch tensor `[B,H,W,3]` float 0..1, RGB, sRGB-encoded.
    Image,
    /// Batch tensor `[B,H,W]` float 0..1.
    Mask,
    /// Batch tensor `[B,C,S]` float32 -1..1 at a `sample_rate`, optional stem `labels` per channel.
    /// Clips of different lengths or rates are a `List<Audio>`.
    Audio,
    /// Frames `[F,H,W,C]` float32 0..1 (stored as uint8 or fp16 behind it) at `fps`
    /// (`fps_num/fps_den` when exact), optional `audio: Audio`; the frames may stay on disk as a
    /// lazy source (a file and a frame range) until a node reads them.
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
    /// Reference to a model folder (a Hugging Face or diffusers-style repo: `config.json`, sharded
    /// weights, tokenizer files, sub-models), addressed by a content hash over its files (`ModelRef`
    /// value with `folder: true`). Nodes receive the folder path.
    ModelDir(ModelKind),
}

/// The opaque kind of a Secret value (a variable's name, resolved from the system keychain only at the moment
/// a request is sent): `Opaque<graft.secret>`. It fits Secret inputs only, never a type variable, so a
/// secret cannot reach a text, preview, save or prompt input.
pub const SECRET_KIND: &str = "graft.secret";

impl Type {
    /// The Secret type (`Opaque<graft.secret>`).
    pub fn secret() -> Type {
        Type::Opaque(OpaqueKind::new(SECRET_KIND))
    }

    /// A Secret, or a list of Secrets.
    pub fn is_secret(&self) -> bool {
        match self {
            Type::Opaque(k) => k.as_str() == SECRET_KIND,
            Type::List(t) => t.is_secret(),
            _ => false,
        }
    }

    pub fn arch(&self) -> Option<&ArchId> {
        self.arch_parts().map(|(_, a)| a)
    }
    /// Constructor and architecture of an arch-parametrised type (`Model<flux1.dev>`).
    pub fn arch_parts(&self) -> Option<(ArchCtor, &ArchId)> {
        Some(match self {
            Self::Model(a) => (ArchCtor::Model, a),
            Self::Clip(a) => (ArchCtor::Clip, a),
            Self::Vae(a) => (ArchCtor::Vae, a),
            Self::Conditioning(a) => (ArchCtor::Conditioning, a),
            Self::Latent(a) => (ArchCtor::Latent, a),
            _ => return None,
        })
    }
    /// The kind of a model reference type (`ModelFile<kind>` or `ModelDir<kind>`) and whether it names
    /// a folder.
    pub fn model_kind(&self) -> Option<(&ModelKind, bool)> {
        match self {
            Self::ModelFile(k) => Some((k, false)),
            Self::ModelDir(k) => Some((k, true)),
            _ => None,
        }
    }
    /// Types with a constant (JSON) form (`docs/contracts/types.md` §5): scalars, `Seed`,
    /// `ModelFile`, `File` and lists of those. Only these may be graph interface inputs.
    pub fn is_constant_capable(&self) -> bool {
        match self {
            Self::Int
            | Self::Float
            | Self::String
            | Self::Bool
            | Self::Seed
            | Self::ModelFile(_)
            | Self::ModelDir(_)
            | Self::File(_) => true,
            Self::List(t) => t.is_constant_capable(),
            _ => false,
        }
    }
}

impl TypeExpr {
    /// The concrete type when the expression has no variables.
    pub fn concrete(&self) -> Option<&Type> {
        match self {
            Self::Concrete(t) => Some(t),
            _ => None,
        }
    }
    /// The type variable in the expression (`A` in `List<Latent<A>>`), if it has one.
    pub fn var(&self) -> Option<&VarName> {
        match self {
            Self::Concrete(_) => None,
            Self::ArchVar { var, .. } | Self::Var(var) => Some(var),
            Self::List(e) => e.var(),
        }
    }
    /// True for `List<…>` expressions, concrete or not.
    pub(crate) fn is_list(&self) -> bool {
        matches!(self, Self::List(_) | Self::Concrete(Type::List(_)))
    }
}

/// What node specs declare: a type that may contain variables.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TypeExpr {
    Concrete(Type),
    /// `Latent<A>`, `Model<A: flux1>`.
    ArchVar {
        ctor: ArchCtor,
        var: VarName,
        bound: Option<ArchId>,
    },
    /// `T`.
    Var(VarName),
    /// `List<T>` when the element contains a variable.
    List(Box<TypeExpr>),
}

impl TypeExpr {
    /// Whether this type has the variable `var` in it.
    pub fn names(&self, var: &VarName) -> bool {
        match self {
            Self::Concrete(_) => false,
            Self::ArchVar { var: v, .. } | Self::Var(v) => v == var,
            Self::List(inner) => inner.names(var),
        }
    }
}

fn is_var(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !matches!(
            s,
            "Int" | "Float" | "String" | "Bool" | "Seed" | "Image" | "Mask" | "Audio" | "Video"
        )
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
            Self::ModelDir(k) => write!(f, "ModelDir<{k}>"),
        }
    }
}

impl fmt::Display for TypeExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Concrete(t) => t.fmt(f),
            Self::ArchVar {
                ctor,
                var,
                bound: Some(b),
            } => write!(f, "{}<{var}: {b}>", ctor.name()),
            Self::ArchVar {
                ctor,
                var,
                bound: None,
            } => write!(f, "{}<{var}>", ctor.name()),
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
            "ModelDir" => Self::Concrete(Type::ModelDir(ModelKind::new(inner))),
            c => {
                let ctor = ArchCtor::from_name(c).ok_or_else(bad)?;
                let (head, bound) = match inner.split_once(':') {
                    Some((v, b)) => (v.trim(), Some(ArchId::new(b.trim()))),
                    None => (inner, None),
                };
                if is_var(head) {
                    Self::ArchVar {
                        ctor,
                        var: VarName::new(head),
                        bound,
                    }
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
