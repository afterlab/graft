//! The hashes of a plugin manifest's `nodes`, as the SDK computes them (`graft.manifest.manifest_hash` and
//! `graft.manifest.interface_hash`).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// sha256 of the canonical JSON of `nodes`: ordered by id, sorted keys, no whitespace, floats
/// written as Python writes them.
pub fn nodes_hash(nodes: &Value) -> String {
    let mut out = String::new();
    match nodes {
        Value::Array(items) => {
            let mut ordered: Vec<&Value> = items.iter().collect();
            ordered.sort_by_key(|n| n.get("id").and_then(Value::as_str).unwrap_or_default());
            write_array(ordered.into_iter(), &mut out);
        }
        other => write_value(other, &mut out),
    }
    format!("{:x}", Sha256::digest(out.as_bytes()))
}

/// sha256 over what a run needs host and worker to agree on, per node: its entries, id and version, the
/// name, type and list flag of every input, the name and type of every output. Texts, defaults, limits and
/// port order are left out, so a plugin keeps working when the SDK words one of its own inputs anew.
pub fn interface_hash(nodes: &Value) -> String {
    let text = |v: &Value, key: &str| v[key].as_str().unwrap_or_default().to_owned();
    let list = |v: &Value, key: &str| v[key].as_array().cloned().unwrap_or_default();
    let port = |p: &Value| {
        let ty: String = text(p, "ty").split_whitespace().collect();
        (text(p, "name"), ty)
    };
    let mut rows: Vec<_> = nodes
        .as_array()
        .into_iter()
        .flatten()
        .map(|n| {
            let mut inputs: Vec<_> = list(n, "inputs")
                .iter()
                .map(|p| (port(p), !p["variadic"].is_null()))
                .collect();
            let mut outputs: Vec<_> = list(n, "outputs").iter().map(port).collect();
            inputs.sort();
            outputs.sort();
            let entries: Vec<_> = list(n, "implementations")
                .iter()
                .map(|i| text(i, "entry"))
                .collect();
            let inputs: Vec<_> = inputs.iter().map(|((n, t), l)| json!([n, t, l])).collect();
            let key = (text(n, "id"), text(n, "version"));
            let row = json!([key.0, key.1, entries, inputs, outputs]);
            (key, row)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::new();
    write_array(rows.iter().map(|(_, row)| row), &mut out);
    format!("{:x}", Sha256::digest(out.as_bytes()))
}

fn write_value(v: &Value, out: &mut String) {
    match v {
        // serde_json keeps insertion order when any crate in the build enables `preserve_order` (the
        // GUI toolkit does), so sort here.
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by_key(|(k, _)| k.as_str());
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::from(k.as_str()).to_string());
                out.push(':');
                write_value(v, out);
            }
            out.push('}');
        }
        Value::Array(items) => write_array(items.iter(), out),
        Value::Number(n) if n.is_f64() => out.push_str(&float(n.as_f64().unwrap_or_default())),
        other => out.push_str(&other.to_string()),
    }
}

fn write_array<'a>(items: impl Iterator<Item = &'a Value>, out: &mut String) {
    out.push('[');
    for (i, v) in items.enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_value(v, out);
    }
    out.push(']');
}

/// Python's `repr` of a float: the shortest digits that read back as the same number, with an exponent
/// of at least two digits and a sign below 1e-4 and from 1e16 up (`1e-05`; serde_json writes `1e-5`).
fn float(f: f64) -> String {
    let sci = format!("{f:e}");
    let Some((digits, exp)) = sci
        .split_once('e')
        .and_then(|(d, e)| Some((d, e.parse::<i32>().ok()?)))
    else {
        return sci;
    };
    if (-4..16).contains(&exp) {
        let plain = f.to_string();
        return if plain.contains('.') {
            plain
        } else {
            plain + ".0"
        };
    }
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exp.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made with the SDK: `json.dumps(nodes, ensure_ascii=False)` and `graft.manifest.manifest_hash(nodes)`
    /// (small, large, negative and random floats, the integer limits, a name outside ASCII).
    const NODES: &str = r#"[{"title": "Upscale × 2", "id": "B", "inputs": [{"name": "step", "values": [1e-05, 0.0001, 1.5e-05, 2.5e-07, 1e-08, 1e-100, 5e-324, 0.1, 0.30000000000000004, 1.0, -0.0, 100000.0, 1000000000000000.0, 9999999999999998.0, 1e+16, 1.2345678901234568e+16, 1.8446744073709552e+19, 1e+22, 1e+23, 1.7976931348623157e+308, -1e-05, 0.00012345, -1.989032661366619e+244, 7.761117632285041e+178, 3.980498358697587e-249, -1.5432835417340557e+88, 1.3647584518757569e-192, -1.3701135617873088e-206, -1.7160537630466207e+197, 6.294675241195386e-44, 1.0613447212142254e-202, 4.708325160387546e+207]}]}, {"id": "A", "max": 18446744073709551615, "min": -9223372036854775808, "on": true, "none": null}]"#;
    const HASH: &str = "b3b88018f29994e161a35ea8f93b5d0873301bece8ee5d90858df04ed2a6fa81";

    #[test]
    fn floats_read_and_write_as_python_does() {
        let (_, list) = NODES.split_once(r#""values": ["#).expect("values");
        let (list, _) = list.split_once(']').expect("end of values");
        for text in list.split(", ") {
            let v: Value = serde_json::from_str(text).expect(text);
            assert_eq!(float(v.as_f64().expect(text)), text);
        }
    }

    /// The same file is checked against the SDK in `python/graft-worker/tests/test_plugins.py`.
    #[test]
    fn the_interface_hash_is_the_sdks() {
        let file = include_str!("../../../python/graft-worker/tests/fixtures/interface_hash.json");
        let cases: Value = serde_json::from_str(file).expect("fixture");
        for case in cases.as_array().expect("cases") {
            assert_eq!(
                interface_hash(&case["nodes"]),
                case["hash"].as_str().expect("hash"),
                "{}",
                case["why"]
            );
        }
    }

    #[test]
    fn the_hash_is_the_sdks() {
        let nodes: Value = serde_json::from_str(NODES).expect("nodes");
        assert_eq!(nodes_hash(&nodes), HASH);
    }
}
