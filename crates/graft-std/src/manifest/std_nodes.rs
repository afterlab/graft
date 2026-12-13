//! The `graft.std` node specs (`docs/contracts/std-nodes.md`).

use super::{input, node, output, with};
use serde_json::{Value, json};

const COMPARE_OPS: [&str; 6] = ["eq", "ne", "lt", "le", "gt", "ge"];
const MATH_OPS: [&str; 12] = [
    "add", "sub", "mul", "div", "pow", "min", "max", "mod", "abs", "floor", "ceil", "round",
];

fn seed_port() -> Value {
    with(
        input("seed", "Seed"),
        json!({"default": {"mode": "random", "value": 0}, "widget": {"seed": {}}}),
    )
}

fn choices(op_default: &str, ops: &[&str]) -> Value {
    with(
        input("op", "String"),
        json!({"default": op_default, "constraints": {"choices": ops}, "widget": {"select": {}}}),
    )
}

fn type_var(one_of: Option<&[&str]>) -> Value {
    match one_of {
        Some(types) => json!({"name": "T", "kind": {"type": {"one_of": types}}}),
        None => json!({"name": "T", "kind": {"type": {}}}),
    }
}

fn primitive(id: &str, ty: &str, default: Value, widget: Value) -> Value {
    let port = with(input("value", ty), json!({"default": default}));
    node(
        id,
        id,
        "utils/primitives",
        &format!("A constant {ty}."),
        &format!("std.{}", id.to_lowercase()),
        vec![with(port, widget)],
        vec![output("value", ty)],
    )
}

/// A Rust output node that writes one preview file: not pure (it writes), never folded.
fn preview(
    id: &str,
    title: &str,
    description: &str,
    entry: &str,
    port: Value,
    file: &str,
    generic: bool,
) -> Value {
    let mut n = node(
        id,
        title,
        "preview",
        description,
        entry,
        vec![port],
        vec![output("file", file)],
    );
    n["pure"] = json!(false);
    n["output_node"] = json!(true);
    if generic {
        n["type_params"] = json!([type_var(None)]);
    }
    n
}

pub(super) fn nodes() -> Vec<Value> {
    vec![
        primitive("Int", "Int", json!(0), json!({"widget": {"number": {}}})),
        primitive(
            "Float",
            "Float",
            json!(0),
            json!({"widget": {"number": {}}}),
        ),
        primitive(
            "String",
            "String",
            json!(""),
            json!({"widget": {"text": {}}, "constraints": {"multiline": true}}),
        ),
        primitive(
            "Bool",
            "Bool",
            json!(false),
            json!({"widget": {"toggle": {}}}),
        ),
        node(
            "Seed",
            "Seed",
            "utils/primitives",
            "A seed: fixed, random for every run, or incrementing; the compiler fixes it and records the value.",
            "std.seed",
            vec![seed_port()],
            vec![output("seed", "Seed")],
        ),
        node(
            "StringTemplate",
            "String template",
            "text/combine",
            "Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces.",
            "std.string_template",
            vec![
                with(
                    input("template", "String"),
                    json!({"widget": {"prompt": {}}, "constraints": {"multiline": true}}),
                ),
                with(input("values", "String"), json!({"variadic": {"min": 0}})),
                with(
                    input("names", "String"),
                    json!({"default": "", "advanced": true, "description": "Comma-separated names for values.0, values.1, … so the template can say {subject}."}),
                ),
            ],
            vec![output("text", "String")],
        ),
        node(
            "StringConcat",
            "String concat",
            "text/combine",
            "Joins the parts with a separator.",
            "std.string_concat",
            vec![
                with(input("parts", "String"), json!({"variadic": {"min": 1}})),
                with(input("separator", "String"), json!({"default": ""})),
            ],
            vec![output("text", "String")],
        ),
        node(
            "Wildcard",
            "Wildcard",
            "text/select",
            "Expands {a|b|c} alternatives and __bank__ references with a seeded random stream.",
            "std.wildcard",
            vec![
                with(
                    input("text", "String"),
                    json!({"widget": {"prompt": {}}, "constraints": {"multiline": true}}),
                ),
                seed_port(),
            ],
            vec![output("text", "String")],
        ),
        {
            let mut n = node(
                "RandomChoice",
                "Random choice",
                "text/select",
                "Picks entries from a bank given as text and/or as a file (one entry per line; entries separated by --- may span lines).",
                "std.random_choice",
                vec![
                    with(
                        input("bank", "String"),
                        json!({"optional": true, "widget": {"prompt": {}}, "constraints": {"multiline": true}}),
                    ),
                    with(
                        input("bank_file", "File<text/plain>"),
                        json!({"optional": true, "widget": {"file": {"extensions": [".txt"]}}}),
                    ),
                    seed_port(),
                    with(
                        input("count", "Int"),
                        json!({"default": 1, "constraints": {"min": 1, "max": 1024}, "widget": {"number": {}}}),
                    ),
                    with(
                        input("unique", "Bool"),
                        json!({"default": false, "widget": {"toggle": {}}}),
                    ),
                ],
                vec![
                    output("choice", "String"),
                    output("choices", "List<String>"),
                ],
            );
            n["require_any"] = json!([["bank", "bank_file"]]);
            n
        },
        {
            let mut n = node(
                "Switch",
                "Switch",
                "utils/logic",
                "Passes on values.<index>; only that input is evaluated.",
                "std.switch",
                vec![
                    with(
                        input("index", "Int"),
                        json!({"default": 0, "constraints": {"min": 0}}),
                    ),
                    with(
                        input("values", "T"),
                        json!({"variadic": {"min": 1}, "lazy": true}),
                    ),
                ],
                vec![output("value", "T")],
            );
            n["type_params"] = json!([type_var(None)]);
            n
        },
        node(
            "Math",
            "Math",
            "utils/math",
            "Arithmetic on a and b (abs, floor, ceil and round read only a). `int` is the result truncated toward zero; mod takes the sign of b.",
            "std.math",
            vec![
                choices("add", &MATH_OPS),
                with(input("a", "Float"), json!({"default": 0})),
                with(input("b", "Float"), json!({"default": 0})),
            ],
            vec![output("float", "Float"), output("int", "Int")],
        ),
        {
            let mut n = node(
                "Compare",
                "Compare",
                "utils/logic",
                "Compares two Int, Float or String values (strings by Unicode code points).",
                "std.compare",
                vec![
                    choices("eq", &COMPARE_OPS),
                    input("a", "T"),
                    input("b", "T"),
                ],
                vec![output("result", "Bool")],
            );
            n["type_params"] = json!([type_var(Some(&["Int", "Float", "String"]))]);
            n
        },
        {
            let mut n = node(
                "MakeList",
                "Make list",
                "utils/lists",
                "Collects the items into a list.",
                "std.make_list",
                vec![with(input("items", "T"), json!({"variadic": {"min": 1}}))],
                vec![output("list", "List<T>")],
            );
            n["type_params"] = json!([type_var(None)]);
            n
        },
        {
            let mut n = node(
                "ListIndex",
                "List index",
                "utils/lists",
                "The item at index; a negative index counts from the end.",
                "std.list_index",
                vec![
                    input("list", "List<T>"),
                    with(input("index", "Int"), json!({"default": 0})),
                ],
                vec![output("item", "T")],
            );
            n["type_params"] = json!([type_var(None)]);
            n
        },
        preview(
            "PreviewText",
            "Preview text",
            "Shows the text inline and in Outputs (a session-temp text file).",
            "std.preview_text",
            input("text", "String"),
            "File<text/plain>",
            false,
        ),
        preview(
            "PreviewAny",
            "Preview value",
            "Shows any value inline and in Outputs: constants as JSON, worker values (images, models, …) by their metadata, never their bytes.",
            "std.preview_any",
            input("value", "T"),
            "File<application/vnd.graft.value+json>",
            true,
        ),
        {
            let mut n = node(
                "ListLength",
                "List length",
                "utils/lists",
                "The number of items.",
                "std.list_length",
                vec![input("list", "List<T>")],
                vec![output("length", "Int")],
            );
            n["type_params"] = json!([type_var(None)]);
            n
        },
    ]
}
