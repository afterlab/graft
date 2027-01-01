//! The `graft.std` node specs (`docs/contracts/std-nodes.md`).

use super::{input, node, output, with};
use serde_json::{Value, json};

const COMPARE_OPS: [&str; 6] = ["eq", "ne", "lt", "le", "gt", "ge"];
const MATH_OPS: [&str; 22] = [
    "add", "sub", "mul", "div", "pow", "min", "max", "mod", "abs", "floor", "ceil", "round", "sin",
    "cos", "tan", "atan2", "sqrt", "log", "log2", "log10", "hypot", "sign",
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

fn text_in(name: &str, extra: Value) -> Value {
    with(input(name, "String"), extra)
}

fn pattern_ports() -> Vec<Value> {
    vec![
        with(input("pattern", "String"), json!({"default": ""})),
        with(
            input("ignore_case", "Bool"),
            json!({"default": false, "advanced": true, "widget": {"toggle": {}}}),
        ),
    ]
}

fn bool_in(name: &str, default: bool) -> Value {
    with(
        input(name, "Bool"),
        json!({"default": default, "widget": {"toggle": {}}}),
    )
}

fn path_node(id: &str, title: &str, description: &str, entry: &str, out_name: &str) -> Value {
    node(
        id,
        title,
        "utils/path",
        description,
        entry,
        vec![with(input("path", "String"), json!({"default": ""}))],
        vec![output(out_name, "String")],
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
    n["writes"] = json!("session");
    if generic {
        n["type_params"] = json!([type_var(None)]);
    }
    n
}

/// The name of a named wire: a constant, never a link.
fn name_port() -> Value {
    with(
        input("name", "String"),
        json!({"default": "", "const_only": true, "widget": {"text": {}}}),
    )
}

/// Set and Get (named wires): virtual nodes the compiler replaces with links (`graft_graph::named`).
fn named(id: &str, description: &str, inputs: Vec<Value>, outputs: Vec<Value>) -> Value {
    let mut n = node(
        id,
        id,
        "utils/flow",
        description,
        &format!("std.{}", id.to_lowercase()),
        inputs,
        outputs,
    );
    n["type_params"] = json!([type_var(None)]);
    n
}

/// The Asset node: the compiler puts the loaders of its files in its place (`graft_compile`, step "assets").
fn asset() -> Value {
    let name = with(
        input("asset", "String"),
        json!({"const_only": true, "description": "The asset, by its name in this workflow."}),
    );
    let mut inputs = vec![name];
    for (port, label, what) in [
        ("picture", "Picture", "picture"),
        ("video", "Video", "video"),
        ("sound", "Sound", "sound"),
        ("text", "Text", "text"),
        ("file", "File", "file"),
    ] {
        let description = format!("Which {what} it gives, by its label. Empty: the first one.");
        let extra = json!({"default": "", "label": label, "optional": true, "const_only": true, "description": description});
        inputs.push(with(input(port, "String"), extra));
    }
    let labelled =
        |name: &str, ty: &str, label: &str| with(output(name, ty), json!({"label": label}));
    let mut n = node(
        "Asset",
        "Asset",
        "utils/assets",
        "Files of an asset from the Assets tab: a picture, a video, a sound, a text or any file, or the whole asset for a node that takes one. The workflow keeps the version it was made with. Writing @name in a prompt does the same without a node.",
        "std.asset",
        inputs,
        vec![
            labelled("picture", "Image", "Picture"),
            labelled("video", "Video", "Video"),
            labelled("sound", "Audio", "Sound"),
            labelled("text", "String", "Text"),
            labelled("file", "File<*/*>", "File"),
            labelled("asset", "Opaque<graft.asset>", "Asset"),
        ],
    );
    n["pure"] = json!(false);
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
        {
            let mut n = node(
                "SvgToPng",
                "SVG to PNG",
                "image/io",
                "Draws an SVG file into a PNG picture for the picture nodes. Width and height 0 take the drawing's size; give one and the other keeps its shape; give both and the drawing is centred in the picture. The background fills what the drawing leaves; empty keeps it transparent. Scripts are not run and nothing outside the file is loaded.",
                "std.svg_to_png",
                vec![
                    with(
                        input("file", "File<image/svg+xml>"),
                        json!({"widget": {"file": {"extensions": [".svg"]}}}),
                    ),
                    with(
                        input("width", "Int"),
                        json!({"default": 0, "constraints": {"min": 0, "max": 16384}, "widget": {"number": {}}}),
                    ),
                    with(
                        input("height", "Int"),
                        json!({"default": 0, "constraints": {"min": 0, "max": 16384}, "widget": {"number": {}}}),
                    ),
                    with(
                        input("background", "String"),
                        json!({"default": "", "description": "#RRGGBB or #RRGGBBAA; empty keeps it transparent."}),
                    ),
                ],
                vec![output("image", "File<image/png>")],
            );
            n["pure"] = json!(false);
            n
        },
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
                "Passes on the value that index picks, counted from 0; only that input is evaluated.",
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
        named(
            "Set",
            "Gives the value on its input a name; every Get of that name in this graph (not across subgraph boundaries) reads it, as if wired. Resolved by the compiler into direct links: nothing runs.",
            vec![name_port(), input("value", "T")],
            vec![],
        ),
        named(
            "Get",
            "Reads the value the Set of the same name holds, with its type. Resolved by the compiler into a direct link: nothing runs.",
            vec![name_port()],
            vec![output("value", "T")],
        ),
        asset(),
        node(
            "Math",
            "Math",
            "utils/math",
            "Arithmetic and trigonometry on a and b. abs, floor, ceil, round, sign, sin, cos, tan (radians), sqrt, log (natural), log2 and log10 read only a; atan2 is atan2(a, b). `int` is the result truncated toward zero; mod takes the sign of b.",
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
        node(
            "StringReplace",
            "String replace",
            "text/transform",
            "Replaces `pattern` in the text. Literal by default; with `regex` on, the pattern is a regular expression and the replacement may use $1 or ${name} for captures ($$ writes a dollar sign). `count` limits the replacements (0 = all).",
            "std.string_replace",
            [
                vec![text_in(
                    "text",
                    json!({"widget": {"prompt": {}}, "constraints": {"multiline": true}}),
                )],
                pattern_ports(),
                vec![
                    with(input("replacement", "String"), json!({"default": ""})),
                    bool_in("regex", false),
                    with(
                        input("count", "Int"),
                        json!({"default": 0, "advanced": true, "constraints": {"min": 0}}),
                    ),
                ],
            ]
            .concat(),
            vec![output("text", "String")],
        ),
        node(
            "RegexMatch",
            "Regex match",
            "text/transform",
            "Tests the text against a regular expression. `groups` holds the whole first match, then its capture groups (empty for a group that did not take part); it is empty when nothing matches.",
            "std.regex_match",
            [
                vec![text_in("text", json!({"constraints": {"multiline": true}}))],
                pattern_ports(),
            ]
            .concat(),
            vec![output("matched", "Bool"), output("groups", "List<String>")],
        ),
        node(
            "RegexExtract",
            "Regex extract",
            "text/transform",
            "Pulls `group` (0 = the whole match) out of the first match (`first`) and out of every match (`matches`).",
            "std.regex_extract",
            [
                vec![text_in("text", json!({"constraints": {"multiline": true}}))],
                pattern_ports(),
                vec![with(
                    input("group", "Int"),
                    json!({"default": 0, "constraints": {"min": 0}}),
                )],
            ]
            .concat(),
            vec![
                output("first", "String"),
                output("found", "Bool"),
                output("matches", "List<String>"),
            ],
        ),
        node(
            "Trim",
            "Trim",
            "text/transform",
            "Removes whitespace (or the characters listed in `chars`) from both ends, the start or the end.",
            "std.trim",
            vec![
                text_in("text", json!({"constraints": {"multiline": true}})),
                with(
                    input("mode", "String"),
                    json!({"default": "both", "constraints": {"choices": ["both", "start", "end"]}, "widget": {"select": {}}}),
                ),
                with(
                    input("chars", "String"),
                    json!({"optional": true, "advanced": true}),
                ),
            ],
            vec![output("text", "String")],
        ),
        node(
            "Split",
            "Split",
            "text/transform",
            "Splits the text at every separator into a list of strings.",
            "std.split",
            vec![
                text_in("text", json!({"constraints": {"multiline": true}})),
                with(input("separator", "String"), json!({"default": ","})),
                bool_in("trim", false),
                bool_in("skip_empty", false),
            ],
            vec![output("list", "List<String>")],
        ),
        node(
            "Join",
            "Join",
            "text/transform",
            "Joins a list of strings with a separator.",
            "std.join",
            vec![
                input("list", "List<String>"),
                with(input("separator", "String"), json!({"default": ", "})),
            ],
            vec![output("text", "String")],
        ),
        node(
            "Case",
            "Case",
            "text/transform",
            "Changes the case: lower, upper, title (each word) or sentence (each sentence).",
            "std.case",
            vec![
                text_in("text", json!({"constraints": {"multiline": true}})),
                with(
                    input("mode", "String"),
                    json!({"default": "lower", "constraints": {"choices": ["lower", "upper", "title", "sentence"]}, "widget": {"select": {}}}),
                ),
            ],
            vec![output("text", "String")],
        ),
        node(
            "PathJoin",
            "Path join",
            "utils/path",
            "Joins path parts with /; \\ is read as /, and an absolute part (/x or C:/x) starts over. Paths are plain text, so graphs give the same result on every system.",
            "std.path_join",
            vec![with(
                input("parts", "String"),
                json!({"variadic": {"min": 1}}),
            )],
            vec![output("path", "String")],
        ),
        path_node(
            "PathStem",
            "Path stem",
            "The file name without its last extension.",
            "std.path_stem",
            "text",
        ),
        path_node(
            "PathName",
            "Path name",
            "The file name with its extension.",
            "std.path_name",
            "text",
        ),
        path_node(
            "PathParent",
            "Path parent",
            "The folder part of a path (empty when there is none).",
            "std.path_parent",
            "text",
        ),
        path_node(
            "PathExtension",
            "Path extension",
            "The last extension without the dot (empty when there is none).",
            "std.path_extension",
            "text",
        ),
        node(
            "And",
            "And",
            "utils/logic",
            "True when every value is true.",
            "std.and",
            vec![with(
                input("values", "Bool"),
                json!({"variadic": {"min": 2}}),
            )],
            vec![output("result", "Bool")],
        ),
        node(
            "Or",
            "Or",
            "utils/logic",
            "True when at least one value is true.",
            "std.or",
            vec![with(
                input("values", "Bool"),
                json!({"variadic": {"min": 2}}),
            )],
            vec![output("result", "Bool")],
        ),
        node(
            "Not",
            "Not",
            "utils/logic",
            "Flips a Bool.",
            "std.not",
            vec![with(input("value", "Bool"), json!({"default": false}))],
            vec![output("result", "Bool")],
        ),
        node(
            "Xor",
            "Xor",
            "utils/logic",
            "True when exactly one of a and b is true.",
            "std.xor",
            vec![
                with(input("a", "Bool"), json!({"default": false})),
                with(input("b", "Bool"), json!({"default": false})),
            ],
            vec![output("result", "Bool")],
        ),
        node(
            "Clamp",
            "Clamp",
            "utils/math",
            "Limits value to the range min to max (min above max is an error).",
            "std.clamp",
            vec![
                with(input("value", "Float"), json!({"default": 0})),
                with(input("min", "Float"), json!({"default": 0})),
                with(input("max", "Float"), json!({"default": 1})),
            ],
            vec![output("float", "Float"), output("int", "Int")],
        ),
    ]
}
