//! `cargo xtask python-protocol [check]`: generate the Python protocol module (dataclasses plus
//! dict encode/decode helpers) from the worker schema. The Rust types stay the one definition; this
//! reads the schema they emit, never a hand-kept copy. The runtime helpers are the fixed template
//! `pyproto_runtime.py`; everything else comes from the schema.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};

const OUT: &str = "python/graft-worker/src/graft_worker/_protocol.py";
const RUNTIME: &str = include_str!("pyproto_runtime.py");
const KEYWORDS: &[&str] = &[
    "from", "import", "class", "def", "type", "in", "is", "not", "pass", "return", "global",
    "lambda",
];

/// A schema type reduced to what the wire needs.
#[derive(Clone, Debug)]
enum Ty {
    Int,
    Float,
    Str,
    Bool,
    Any,
    Bytes,
    List(Box<Ty>),
    Tuple(Vec<Ty>),
    Map(Box<Ty>),
    Opt(Box<Ty>),
    Ref(String),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Enum,
    Struct,
    Union,
    Any,
}

struct Field {
    name: String,
    ty: Ty,
    required: bool,
    default: Option<Value>,
    doc: Option<String>,
}

struct Class {
    name: String,
    doc: Option<String>,
    fields: Vec<Field>,
}

struct Union {
    name: String,
    key: String,
    /// (tag, class name)
    variants: Vec<(String, String)>,
}

struct Gen<'a> {
    defs: &'a Map<String, Value>,
    kinds: BTreeMap<String, Kind>,
    classes: Vec<Class>,
    unions: Vec<Union>,
}

fn pascal(s: &str) -> String {
    s.split('_')
        .map(|w| w[..1].to_uppercase() + &w[1..])
        .collect()
}

fn def_name(r: &str) -> &str {
    r.rsplit('/').next().unwrap_or(r)
}

fn classify(v: &Value) -> Kind {
    if v.get("enum").is_some() {
        Kind::Enum
    } else if v.get("oneOf").is_some() {
        Kind::Union
    } else if v.get("properties").is_some() {
        Kind::Struct
    } else {
        Kind::Any
    }
}

fn is_null(v: &Value) -> bool {
    v.get("type").and_then(Value::as_str) == Some("null")
}

fn parse_ty(v: &Value) -> Result<Ty> {
    if v.is_boolean() {
        return Ok(Ty::Any);
    }
    if let Some(r) = v.get("$ref").and_then(Value::as_str) {
        return Ok(Ty::Ref(def_name(r).to_string()));
    }
    if let Some(any) = v.get("anyOf").and_then(Value::as_array) {
        let rest: Vec<&Value> = any.iter().filter(|x| !is_null(x)).collect();
        if rest.len() == 1 && any.len() == 2 {
            return Ok(Ty::Opt(Box::new(parse_ty(rest[0])?)));
        }
        bail!("unsupported anyOf: {v}");
    }
    match v.get("type") {
        Some(Value::Array(ts)) => {
            let names: Vec<&str> = ts.iter().filter_map(Value::as_str).collect();
            if names.len() == 2 && names.contains(&"null") {
                let other = names.iter().find(|n| **n != "null").expect("one non-null");
                let mut inner = v.clone();
                inner["type"] = Value::String((*other).to_string());
                return Ok(Ty::Opt(Box::new(parse_ty(&inner)?)));
            }
            bail!("unsupported type list: {v}")
        }
        Some(Value::String(t)) => Ok(match t.as_str() {
            "integer" => Ty::Int,
            "number" => Ty::Float,
            "boolean" => Ty::Bool,
            "string" if v.get("format").and_then(Value::as_str) == Some("binary") => Ty::Bytes,
            "string" => Ty::Str,
            "array" => match v.get("prefixItems").and_then(Value::as_array) {
                Some(items) => Ty::Tuple(items.iter().map(parse_ty).collect::<Result<_>>()?),
                None => Ty::List(Box::new(parse_ty(
                    v.get("items").context("array without items")?,
                )?)),
            },
            "object" => Ty::Map(Box::new(parse_ty(
                v.get("additionalProperties")
                    .context("object without additionalProperties")?,
            )?)),
            other => bail!("unsupported type {other}"),
        }),
        // no type: free-form JSON (serde_json::Value, Descriptor)
        _ => Ok(Ty::Any),
    }
}

impl Gen<'_> {
    fn kind(&self, name: &str) -> Kind {
        self.kinds[name]
    }

    fn py_type(&self, t: &Ty) -> String {
        match t {
            Ty::Int => "int".into(),
            Ty::Float => "float".into(),
            Ty::Str => "str".into(),
            Ty::Bool => "bool".into(),
            Ty::Any => "Any".into(),
            Ty::Bytes => "bytes".into(),
            Ty::List(i) => format!("list[{}]", self.py_type(i)),
            Ty::Tuple(ts) => format!(
                "tuple[{}]",
                ts.iter()
                    .map(|t| self.py_type(t))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Ty::Map(i) => format!("dict[str, {}]", self.py_type(i)),
            Ty::Opt(i) => format!("{} | None", self.py_type(i)),
            Ty::Ref(n) if self.kind(n) == Kind::Any => "Any".into(),
            Ty::Ref(n) => n.clone(),
        }
    }

    /// Expression evaluating to a decode function.
    fn dec(&self, t: &Ty) -> String {
        match t {
            Ty::Int => "_int".into(),
            Ty::Float => "_float".into(),
            Ty::Str => "_str".into(),
            Ty::Bool => "_bool".into(),
            Ty::Any => "_id".into(),
            Ty::Bytes => "_bytes".into(),
            Ty::List(i) => format!("_list({})", self.dec(i)),
            Ty::Tuple(ts) => format!(
                "_tuple({})",
                ts.iter()
                    .map(|t| self.dec(t))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Ty::Map(i) => format!("_map({})", self.dec(i)),
            Ty::Opt(i) => format!("_opt({})", self.dec(i)),
            Ty::Ref(n) => match self.kind(n) {
                Kind::Any => "_id".into(),
                Kind::Struct => format!("{n}.from_wire"),
                Kind::Enum | Kind::Union => format!("_dec_{n}"),
            },
        }
    }

    /// Expression evaluating to an encode function; `None` means the value is already wire-ready.
    fn enc(&self, t: &Ty) -> Option<String> {
        match t {
            Ty::Int | Ty::Float | Ty::Str | Ty::Bool | Ty::Any | Ty::Bytes => None,
            Ty::List(i) => self.enc(i).map(|e| format!("_elist({e})")),
            Ty::Map(i) => self.enc(i).map(|e| format!("_emap({e})")),
            Ty::Opt(i) => self.enc(i).map(|e| format!("_eopt({e})")),
            Ty::Tuple(ts) => {
                let encs: Vec<Option<String>> = ts.iter().map(|t| self.enc(t)).collect();
                encs.iter().any(Option::is_some).then(|| {
                    format!(
                        "_etuple({})",
                        encs.into_iter()
                            .map(|e| e.unwrap_or_else(|| "_id".into()))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })
            }
            Ty::Ref(n) => match self.kind(n) {
                Kind::Any | Kind::Enum => None,
                Kind::Struct => Some(format!("{n}.to_wire")),
                Kind::Union => Some(format!("_enc_{n}")),
            },
        }
    }

    /// Python source for a schema default of a field of type `t`; callables build fresh values.
    fn default_src(&self, t: &Ty, d: &Value) -> String {
        let scalar = matches!(
            d,
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_)
        );
        if scalar {
            return match d {
                Value::Null => "None".into(),
                Value::Bool(b) => if *b { "True" } else { "False" }.into(),
                other => other.to_string(),
            };
        }
        let json = serde_json::to_string(d).expect("default json");
        let lit = format!("_json.loads({json:?})");
        format!("lambda: {}({lit})", self.dec(t))
    }

    fn parse_fields(
        &self,
        props: &Map<String, Value>,
        required: &[&str],
        skip: &str,
    ) -> Result<Vec<Field>> {
        let mut out = vec![];
        for (name, p) in props {
            if name == skip {
                continue;
            }
            if KEYWORDS.contains(&name.as_str()) {
                bail!("field name {name} is a Python keyword");
            }
            let ty = parse_ty(p)?;
            let required = required.contains(&name.as_str());
            let default = p
                .get("default")
                .cloned()
                .or_else(|| (!required).then_some(Value::Null));
            out.push(Field {
                name: name.clone(),
                ty,
                required,
                default,
                doc: p
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            });
        }
        Ok(out)
    }

    fn struct_class(&self, name: &str, v: &Value, skip: &str) -> Result<Class> {
        let empty = Map::new();
        let props = v
            .get("properties")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let required: Vec<&str> = v
            .get("required")
            .and_then(Value::as_array)
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        Ok(Class {
            name: name.to_string(),
            doc: v
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            fields: self.parse_fields(props, &required, skip)?,
        })
    }

    fn collect_union(&mut self, name: &str, v: &Value) -> Result<()> {
        let prefix = name.strip_suffix("Msg").unwrap_or(name);
        let mut key = None::<String>;
        let mut variants = vec![];
        for var in v["oneOf"].as_array().context("oneOf")? {
            let props = var
                .get("properties")
                .and_then(Value::as_object)
                .context("variant without properties")?;
            let (k, tag) = props
                .iter()
                .find_map(|(k, p)| {
                    p.get("const")
                        .and_then(Value::as_str)
                        .map(|t| (k.clone(), t.to_string()))
                })
                .with_context(|| format!("{name}: variant without a const tag"))?;
            if *key.get_or_insert(k.clone()) != k {
                bail!("{name}: variants use different tag keys");
            }
            let class = match var.get("$ref").and_then(Value::as_str) {
                Some(r) => def_name(r).to_string(),
                None => {
                    let cname = format!("{prefix}{}", pascal(&tag));
                    let class = self.struct_class(&cname, var, &k)?;
                    self.classes.push(class);
                    self.kinds.insert(cname.clone(), Kind::Struct);
                    cname
                }
            };
            variants.push((tag, class));
        }
        self.unions.push(Union {
            name: name.to_string(),
            key: key.context("empty union")?,
            variants,
        });
        Ok(())
    }
}

fn doc_comment(out: &mut String, indent: &str, text: &str) {
    for line in text.lines() {
        let _ = writeln!(out, "{indent}# {}", line.trim_end());
    }
}

fn emit_class(g: &Gen, c: &Class, out: &mut String) {
    let _ = writeln!(
        out,
        "\n\n@dataclass(kw_only=True, slots=True)\nclass {}:",
        c.name
    );
    if let Some(d) = &c.doc {
        let _ = writeln!(
            out,
            "    \"\"\"{}\"\"\"\n",
            d.replace("\"\"\"", "'''").replace('\n', "\n    ")
        );
    }
    if c.fields.is_empty() {
        out.push_str("    pass\n");
    }
    for f in &c.fields {
        if let Some(d) = &f.doc {
            doc_comment(out, "    ", d);
        }
        let ann = g.py_type(&f.ty);
        match (&f.required, &f.default) {
            (true, _) => {
                let _ = writeln!(out, "    {}: {ann}", f.name);
            }
            (false, Some(d)) => {
                let src = g.default_src(&f.ty, d);
                if src.starts_with("lambda") {
                    let _ = writeln!(out, "    {}: {ann} = field(default_factory={src})", f.name);
                } else {
                    let _ = writeln!(out, "    {}: {ann} = {src}", f.name);
                }
            }
            (false, None) => unreachable!("optional fields always carry a default"),
        }
    }
    let _ = writeln!(
        out,
        "\n    @classmethod\n    def from_wire(cls, d: Any) -> {}:\n        d = _map_of(d)",
        c.name
    );
    if c.fields.is_empty() {
        out.push_str("        return cls()\n");
    } else {
        out.push_str("        return cls(\n");
        for f in &c.fields {
            let dec = g.dec(&f.ty);
            if f.required {
                let _ = writeln!(
                    out,
                    "            {n}=_field(d, \"{n}\", {dec}, \"{}\"),",
                    c.name,
                    n = f.name
                );
            } else {
                let src = g.default_src(&f.ty, f.default.as_ref().expect("default"));
                let _ = writeln!(
                    out,
                    "            {n}=_field_or(d, \"{n}\", {dec}, \"{}\", {src}),",
                    c.name,
                    n = f.name
                );
            }
        }
        out.push_str("        )\n");
    }
    out.push_str("\n    def to_wire(self) -> dict[str, Any]:\n");
    if c.fields.is_empty() {
        out.push_str("        return {}\n");
    } else {
        out.push_str("        return {\n");
        for f in &c.fields {
            match g.enc(&f.ty) {
                Some(e) => writeln!(out, "            \"{n}\": {e}(self.{n}),", n = f.name),
                None => writeln!(out, "            \"{n}\": self.{n},", n = f.name),
            }
            .expect("write to string");
        }
        out.push_str("        }\n");
    }
}

/// Render the Python module for `schema` (the full `GraftWorkerProtocol` schema).
pub fn render(schema: &Value) -> Result<String> {
    let defs = schema
        .get("$defs")
        .and_then(Value::as_object)
        .context("schema without $defs")?;
    let mut g = Gen {
        defs,
        kinds: BTreeMap::new(),
        classes: vec![],
        unions: vec![],
    };
    for (n, v) in defs {
        g.kinds.insert(n.clone(), classify(v));
    }
    let mut enums = vec![];
    for (n, v) in g.defs {
        match g.kinds[n] {
            Kind::Struct => {
                let c = g.struct_class(n, v, "")?;
                g.classes.push(c);
            }
            Kind::Union => g.collect_union(n, v)?,
            Kind::Enum => enums.push((
                n.clone(),
                v["enum"]
                    .as_array()
                    .context("enum")?
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
            )),
            Kind::Any => {}
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for c in &g.classes {
        if !seen.insert(c.name.clone()) {
            bail!("duplicate Python class {}", c.name);
        }
    }

    let mut out = String::new();
    out.push_str("\"\"\"GENERATED from protocol/worker.schema.json by `cargo xtask python-protocol`. Do not edit.\n\n");
    out.push_str("Worker protocol (contract C5) as dataclasses with `from_wire` / `to_wire` over plain dicts; msgpack and\n");
    out.push_str("framing live in `io.py`. Unknown fields are ignored on decode; an unknown message type raises\n");
    out.push_str("`UnknownVariant`.\n\"\"\"\n\n");
    out.push_str("from __future__ import annotations\n\nimport json as _json\n");
    out.push_str(RUNTIME);
    let _ = writeln!(
        out,
        "\n\nPROTOCOL = {:?}\nPROTOCOL_VERSION = ({}, {})\nDEFAULT_MAX_FRAME = {}",
        graft_protocol::PROTOCOL_ID,
        graft_protocol::PROTOCOL_VERSION.0,
        graft_protocol::PROTOCOL_VERSION.1,
        graft_protocol::DEFAULT_MAX_FRAME
    );

    out.push_str("\n\n# ---- enums (wire strings) ----\n");
    for (n, vals) in &enums {
        let lits = vals
            .iter()
            .map(|v| format!("{v:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let upper = n.chars().fold(String::new(), |mut s, c| {
            if c.is_uppercase() && !s.is_empty() {
                s.push('_');
            }
            s.push(c.to_ascii_uppercase());
            s
        });
        let fallback = if vals.iter().any(|v| v == "unknown") {
            "\"unknown\""
        } else {
            "None"
        };
        let _ = writeln!(
            out,
            "\n{n} = Literal[{lits}]\n{upper}_VALUES: tuple[str, ...] = ({lits},)\n_dec_{n} = _enum({n:?}, {upper}_VALUES, {fallback})"
        );
    }

    out.push_str("\n\n# ---- structs ----");
    let defs_names: std::collections::BTreeSet<&str> = defs.keys().map(String::as_str).collect();
    let (plain, inline): (Vec<&Class>, Vec<&Class>) = g
        .classes
        .iter()
        .partition(|c| defs_names.contains(c.name.as_str()));
    for c in &plain {
        emit_class(&g, c, &mut out);
    }
    out.push_str("\n\n# ---- inline union variants ----");
    for c in &inline {
        emit_class(&g, c, &mut out);
    }

    out.push_str("\n\n# ---- unions (internally tagged) ----\n");
    for u in &g.unions {
        let members = u
            .variants
            .iter()
            .map(|v| v.1.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "\n{} = {members}", u.name);
        let _ = writeln!(
            out,
            "_dec_{n} = _union_dec({n:?}, {k:?}, {{",
            n = u.name,
            k = u.key
        );
        for (tag, class) in &u.variants {
            let _ = writeln!(out, "    {tag:?}: {class}.from_wire,");
        }
        let _ = writeln!(
            out,
            "}})\n_enc_{n} = _union_enc({n:?}, {k:?}, {{",
            n = u.name,
            k = u.key
        );
        for (tag, class) in &u.variants {
            let _ = writeln!(out, "    {class}: {tag:?},");
        }
        out.push_str("})\n");
        let _ = writeln!(
            out,
            "_TAGS_{n} = {{{}}}",
            u.variants
                .iter()
                .map(|(t, c)| format!("{c}: {t:?}"))
                .collect::<Vec<_>>()
                .join(", "),
            n = u.name
        );
    }

    out.push_str(
        "\n\ndef decode_host_msg(d: Any) -> HostMsg:\n    return _dec_HostMsg(d)\n\n\ndef encode_host_msg(m: HostMsg) -> dict[str, Any]:\n    return _enc_HostMsg(m)\n\n\ndef decode_worker_msg(d: Any) -> WorkerMsg:\n    return _dec_WorkerMsg(d)\n\n\ndef encode_worker_msg(m: WorkerMsg) -> dict[str, Any]:\n    return _enc_WorkerMsg(m)\n\n\ndef message_type(m: HostMsg | WorkerMsg) -> str:\n    \"\"\"The wire `type` tag of a message object.\"\"\"\n    return (_TAGS_HostMsg.get(type(m)) or _TAGS_WorkerMsg[type(m)])\n",
    );
    Ok(out)
}

pub fn run(root: &Path, check: bool) -> Result<()> {
    let schema = serde_json::to_value(graft_protocol::worker_schema())?;
    let text = render(&schema)?;
    let path = root.join(OUT);
    if check {
        if fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            bail!("{OUT} is stale: run `cargo xtask python-protocol`");
        }
        println!("{OUT} is up to date");
        return Ok(());
    }
    fs::write(&path, text)?;
    println!("wrote {OUT}");
    Ok(())
}
