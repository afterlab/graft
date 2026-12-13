//! Canonical msgpack encoding of constants.
//!
//! `cargo run -p graft-compile --example canonical_demo`: prints the canonical bytes of values
//! that must (or must not) encode alike, and decodes every encoding with an independent msgpack
//! reader to show it is valid msgpack carrying the same value.

use graft_compile::{canonical, canonical_const};
use graft_types::{ConstValue, ModelRef, SeedMode, SeedSpec};
use serde_json::{Value, json};

fn hex(b: &[u8]) -> String {
    let s: Vec<String> = b.iter().map(|x| format!("{x:02x}")).collect();
    if s.len() > 24 {
        format!("{} … ({} bytes)", s[..24].join(" "), s.len())
    } else {
        s.join(" ")
    }
}

fn show(label: &str, v: &Value) -> Vec<u8> {
    let bytes = canonical(v);
    let back: Value = rmp_serde::from_slice(&bytes).expect("canonical bytes are valid msgpack");
    let same = back == *v || back.as_f64().zip(v.as_f64()).is_some_and(|(a, b)| a == b);
    println!(
        "   {label:<34} {:<52} decodes back: {}",
        hex(&bytes),
        if same {
            "same value".into()
        } else {
            format!("{back}")
        }
    );
    bytes
}

fn main() {
    println!("== integers: smallest width, unsigned family for >= 0");
    for n in [
        json!(0),
        json!(127),
        json!(128),
        json!(255),
        json!(256),
        json!(65535),
        json!(65536),
        json!(4294967296u64),
        json!(u64::MAX),
        json!(-1),
        json!(-32),
        json!(-33),
        json!(-128),
        json!(-129),
        json!(-32769),
        json!(i64::MIN),
    ] {
        show(&n.to_string(), &n);
    }
    println!("== floats: always float 64; 1 and 1.0 stay distinct");
    show("1.0", &json!(1.0));
    show("1 (integer)", &json!(1));
    show("0.1", &json!(0.1));
    show("1.0f32 widened", &json!(1.0f32 as f64));
    println!("== strings: NFC, smallest header");
    let composed = show("\"caf\\u{e9}\" (composed é)", &json!("caf\u{e9}"));
    let decomposed = canonical(&json!("cafe\u{301}"));
    println!(
        "   \"cafe\\u{{301}}\" (e + combining acute)  {:<52} equal to composed: {}",
        hex(&decomposed),
        decomposed == composed
    );
    show("31 chars", &json!("a".repeat(31)));
    show("32 chars", &json!("a".repeat(32)));
    show("300 chars", &json!("a".repeat(300)));
    println!("== maps: keys sorted, insertion order irrelevant");
    let a: Value = serde_json::from_str(
        r#"{"steps": 28, "cfg": 6.5, "sampler": "euler", "nested": {"z": [1, 2], "a": null}}"#,
    )
    .unwrap();
    let b: Value = serde_json::from_str(
        r#"{"nested": {"a": null, "z": [1, 2]}, "sampler": "euler", "cfg": 6.5, "steps": 28}"#,
    )
    .unwrap();
    let ab = show("{steps, cfg, sampler, nested}", &a);
    let bb = canonical(&b);
    println!(
        "   {:<34} {:<52} equal: {}",
        "{nested, sampler, cfg, steps}",
        hex(&bb),
        ab == bb
    );
    show(
        "16 keys (map16 header)",
        &Value::Object((0..16).map(|i| (format!("k{i:02}"), json!(i))).collect()),
    );
    show(
        "16 items (array16 header)",
        &json!((0..16).collect::<Vec<_>>()),
    );
    println!("== typed constants");
    let seed = ConstValue::Seed(SeedSpec {
        mode: SeedMode::Fixed,
        value: 1234,
    });
    let model = ConstValue::ModelFile(ModelRef {
        folder: false,
        sha256: Some("ab".repeat(32).as_str().into()),
        name: "checkpoint-a.safetensors".into(),
        kind: "checkpoint".into(),
        arch: Some("sdxl".into()),
        size: None,
        sources: vec![],
    });
    for (label, c) in [
        ("Seed fixed 1234", seed),
        ("ModelRef", model),
        ("Float 1.0", ConstValue::Float(1.0)),
        ("Int 1", ConstValue::Int(1)),
    ] {
        println!("   {label:<34} {}", hex(&canonical_const(&c)));
    }
}
