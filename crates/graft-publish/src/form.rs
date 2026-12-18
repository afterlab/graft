//! The request body of HTTP request: field rows, the multipart form (as a browser or Python's requests
//! writes it: the text fields in row order, then the file), and JSON or text bodies from a template.

use serde_json::Value;

/// One row's value after its kind was applied.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    Text(String),
    Bool(bool),
    List(Vec<String>),
}

impl FieldValue {
    /// The text a form field carries: lists as compact JSON (`["a","b"]`), yes-no as `true` / `false`.
    pub fn form_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Bool(b) => b.to_string(),
            Self::List(items) => Value::from(items.clone()).to_string(),
        }
    }

    pub fn json(&self) -> Value {
        match self {
            Self::Text(s) => Value::String(s.clone()),
            Self::Bool(b) => Value::Bool(*b),
            Self::List(items) => Value::from(items.clone()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub value: FieldValue,
}

/// `{0}`, `{1}` … in a row's value take the wired values; other braces stay as written.
fn fill_wired(value: &str, wired: &[(u32, &str)]) -> Result<String, String> {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after.as_bytes().get(digits) == Some(&b'}') {
            let index: u32 = after[..digits]
                .parse()
                .map_err(|_| "a value number is too large".to_owned())?;
            let v = wired
                .iter()
                .find(|(i, _)| *i == index)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("a row uses {{{index}}}, but value {index} is not wired"))?;
            out.push_str(v);
            rest = &after[digits + 1..];
        } else {
            out.push('{');
            rest = after;
        }
    }
    out.push_str(rest);
    Ok(out)
}

fn yes_no(name: &str, v: &str) -> Result<bool, String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" | "" => Ok(false),
        other => Err(format!(
            "{name} is a yes-no field, but its value is {other:?} (yes or no, true or false)"
        )),
    }
}

/// Parses the rows (`[{"name", "value", "kind"}]`, kind `text`, `yes-no` or `list`).
pub fn fields(rows: &str, wired: &[(u32, &str)]) -> Result<Vec<Field>, String> {
    let rows = rows.trim();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let parsed: Value = serde_json::from_str(rows)
        .map_err(|e| format!("the fields are not a JSON list of rows: {e}"))?;
    let Value::Array(items) = parsed else {
        return Err("the fields are not a JSON list of rows".to_owned());
    };
    let mut out = Vec::new();
    for (i, row) in items.iter().enumerate() {
        let name = row
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .ok_or_else(|| format!("row {} of the fields has no name", i + 1))?;
        let raw = match row.get("value") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Bool(b)) => b.to_string(),
            Some(other) => other.to_string(),
        };
        let raw = fill_wired(&raw, wired)?;
        let kind = row.get("kind").and_then(Value::as_str).unwrap_or("text");
        let value = match kind.to_ascii_lowercase().replace(['_', ' '], "-").as_str() {
            "text" | "" => FieldValue::Text(raw),
            "yes-no" | "yesno" | "bool" | "boolean" => FieldValue::Bool(yes_no(name, &raw)?),
            "list" => FieldValue::List(
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect(),
            ),
            other => {
                return Err(format!(
                    "{name} has the kind {other:?}; the kinds are text, yes-no and list"
                ));
            }
        };
        out.push(Field {
            name: name.to_owned(),
            value,
        });
    }
    Ok(out)
}

/// Fills `{name}` places of a template with the rows of that name. In a JSON body (`json` true) a place
/// becomes the row's JSON value (a quoted place, `"{name}"`, too); in a text body its text. Braces that do
/// not name a row are left alone, so the template's own JSON objects need no escaping.
pub fn fill_template(template: &str, fields: &[Field], json: bool) -> String {
    let find = |name: &str| fields.iter().find(|f| f.name == name);
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let after = &rest[open + 1..];
        let len = after
            .chars()
            .take_while(|c| ident(*c))
            .map(char::len_utf8)
            .sum::<usize>();
        let field = (len > 0 && after[len..].starts_with('}'))
            .then(|| find(&after[..len]))
            .flatten();
        let Some(field) = field else {
            out.push_str(&rest[..=open]);
            rest = after;
            continue;
        };
        let mut head = &rest[..open];
        let mut tail = &after[len + 1..];
        let text = if json {
            // A quoted place takes the whole JSON value, quotes and all.
            if head.ends_with('"') && tail.starts_with('"') {
                head = &head[..head.len() - 1];
                tail = &tail[1..];
            }
            field.value.json().to_string()
        } else {
            field.value.form_text()
        };
        out.push_str(head);
        out.push_str(&text);
        rest = tail;
    }
    out.push_str(rest);
    out
}

/// A JSON body: the filled template, or an object of the rows; always valid JSON.
pub fn json_body(template: &str, fields: &[Field]) -> Result<Vec<u8>, String> {
    if template.trim().is_empty() {
        let obj: serde_json::Map<String, Value> = fields
            .iter()
            .map(|f| (f.name.clone(), f.value.json()))
            .collect();
        return Ok(Value::Object(obj).to_string().into_bytes());
    }
    let filled = fill_template(template, fields, true);
    serde_json::from_str::<Value>(&filled)
        .map_err(|e| format!("the JSON body is not valid JSON once its places are filled: {e}"))?;
    Ok(filled.into_bytes())
}

/// A name or file name inside a form header: quotes and line breaks escaped as browsers do.
fn header_text(s: &str) -> String {
    s.replace('"', "%22")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

/// The multipart form up to the file's bytes (`head`) and after them (`tail`); without a file, `tail`
/// is empty and `head` is the whole body.
pub struct Multipart {
    pub boundary: String,
    pub head: Vec<u8>,
    pub tail: Vec<u8>,
}

pub struct FormFile<'a> {
    pub field: &'a str,
    pub filename: &'a str,
    pub content_type: &'a str,
}

pub fn multipart(boundary: &str, fields: &[Field], file: Option<&FormFile<'_>>) -> Multipart {
    let mut head = Vec::new();
    for f in fields {
        head.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n",
                header_text(&f.name)
            )
            .as_bytes(),
        );
        head.extend_from_slice(f.value.form_text().as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    let mut tail = Vec::new();
    match file {
        Some(file) => {
            head.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n",
                    header_text(file.field),
                    header_text(file.filename),
                    file.content_type
                )
                .as_bytes(),
            );
            tail.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        }
        None => head.extend_from_slice(format!("--{boundary}--\r\n").as_bytes()),
    }
    Multipart {
        boundary: boundary.to_owned(),
        head,
        tail,
    }
}

/// A boundary nobody's data contains: `graft-` and 32 hex digits from the time and a counter.
pub fn boundary() -> String {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let seed = format!(
        "{now}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    );
    format!(
        "graft-{}",
        &crate::sigv4::hex(&Sha256::digest(seed.as_bytes()))[..32]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_turn_text_into_values() {
        let rows = r#"[{"name": "title", "value": "Sunset {0}"}, {"name": "tags", "value": "a, b ,, c", "kind": "list"},
            {"name": "isMature", "value": "no", "kind": "yes-no"}, {"name": "isAiGenerated", "value": true, "kind": "yes-no"}]"#;
        let f = fields(rows, &[(0, "#2")]).unwrap();
        assert_eq!(f[0].value, FieldValue::Text("Sunset #2".into()));
        assert_eq!(f[1].value.form_text(), r#"["a","b","c"]"#);
        assert_eq!(f[2].value.form_text(), "false");
        assert_eq!(f[3].value.form_text(), "true");
        assert!(
            fields(
                r#"[{"name": "x", "value": "maybe", "kind": "yes-no"}]"#,
                &[]
            )
            .is_err()
        );
        assert!(
            fields(r#"[{"name": "x", "value": "{3}"}]"#, &[])
                .unwrap_err()
                .contains("value 3 is not wired")
        );
        assert!(fields(r#"[{"value": "x"}]"#, &[]).is_err());
        assert_eq!(fields("", &[]).unwrap(), Vec::new());
        assert_eq!(
            fields(r#"[{"name": "j", "value": "{\"a\": 1}"}]"#, &[]).unwrap()[0].value,
            FieldValue::Text("{\"a\": 1}".into())
        );
    }

    #[test]
    fn templates_escape_their_places() {
        let f = fields(
            r#"[{"name": "prompt", "value": "say \"hi\"\nnow"}, {"name": "tags", "value": "x, y", "kind": "list"}, {"name": "on", "value": "yes", "kind": "yes-no"}]"#,
            &[],
        )
        .unwrap();
        let t = r#"{"model": "m", "messages": [{"role": "user", "content": {prompt}}], "t": "{tags}", "stream": {on}, "keep": "{other}"}"#;
        let body = String::from_utf8(json_body(t, &f).unwrap()).unwrap();
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["messages"][0]["content"], "say \"hi\"\nnow");
        assert_eq!(v["t"], serde_json::json!(["x", "y"]));
        assert_eq!(v["stream"], true);
        assert_eq!(v["keep"], "{other}");
        let whole: Value = serde_json::from_slice(&json_body("", &f).unwrap()).unwrap();
        assert_eq!(
            whole,
            serde_json::json!({"on": true, "prompt": "say \"hi\"\nnow", "tags": ["x", "y"]})
        );
        assert!(json_body("{prompt", &f).is_err());
        assert_eq!(
            fill_template("Hello {prompt}!", &f[..1], false),
            "Hello say \"hi\"\nnow!"
        );
    }
}
