//! Display labels and search keywords of the built-in nodes. The categories sit in the node specs; the
//! labels match the ones every Python plugin declares in its `[tool.graft.category_labels]`, so the Add Node
//! tree reads the same whichever plugin a node comes from.

use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Category path (or segment) to display label, for the categories the built-in plugins use.
pub(super) const LABELS: &[(&str, &str)] = &[
    ("text", "Text and Prompts"),
    ("text/combine", "Combine"),
    ("text/select", "Select and Random"),
    ("text/transform", "Transform"),
    ("preview", "Preview and Compare"),
    ("image", "Image"),
    ("image/io", "Load and Save"),
    ("utils", "Utilities"),
    ("utils/primitives", "Primitives"),
    ("utils/math", "Math"),
    ("utils/logic", "Logic"),
    ("utils/lists", "Lists"),
    ("utils/path", "Paths"),
    ("utils/flow", "Flow"),
    ("utils/memory", "Memory"),
    ("utils/assets", "Assets"),
    ("publish", "Publish and Web"),
    ("3d", "3D"),
    ("3d/mesh", "Mesh"),
];

/// Search keywords: synonyms and the names other tools use for the node.
const KEYWORDS: &[(&str, &[&str])] = &[
    (
        "Asset",
        &[
            "character",
            "element",
            "reference image",
            "image asset",
            "library",
            "@name",
            "voice",
        ],
    ),
    ("Int", &["PrimitiveInt", "integer", "number"]),
    ("Float", &["PrimitiveFloat", "decimal", "number"]),
    (
        "String",
        &["PrimitiveString", "text value", "string constant"],
    ),
    (
        "Bool",
        &["PrimitiveBoolean", "boolean", "true false", "toggle"],
    ),
    ("Seed", &["random seed", "noise seed", "seed generator"]),
    (
        "StringTemplate",
        &["format string", "template", "prompt template", "f-string"],
    ),
    (
        "StringConcat",
        &[
            "join",
            "concat",
            "StringConcatenate",
            "ConcatenateString",
            "concatenate string",
        ],
    ),
    (
        "Wildcard",
        &["dynamic prompts", "wildcards", "random prompt", "bank"],
    ),
    ("RandomChoice", &["random pick", "choose", "random line"]),
    ("Switch", &["select input", "if else", "ImpactSwitch"]),
    (
        "Math",
        &["calculator", "add", "multiply", "SimpleMath", "expression"],
    ),
    (
        "Compare",
        &["equals", "greater than", "less than", "compare values"],
    ),
    ("MakeList", &["list", "array", "collect"]),
    (
        "StringReplace",
        &["replace", "substitute", "find and replace", "regex replace"],
    ),
    (
        "RegexMatch",
        &["regex", "regular expression", "matches", "test"],
    ),
    ("RegexExtract", &["regex", "capture", "extract", "group"]),
    ("Trim", &["strip", "whitespace"]),
    ("Split", &["split string", "tokenize", "explode"]),
    ("Join", &["join list", "implode", "concatenate list"]),
    (
        "Case",
        &[
            "lowercase",
            "uppercase",
            "title case",
            "sentence case",
            "capitalize",
        ],
    ),
    ("PathJoin", &["join path", "filename", "folder"]),
    ("PathStem", &["basename", "file name without extension"]),
    ("PathName", &["basename", "file name"]),
    ("PathParent", &["dirname", "folder", "directory"]),
    ("PathExtension", &["suffix", "file type"]),
    ("And", &["logic", "all true"]),
    ("Or", &["logic", "any true"]),
    ("Not", &["logic", "invert", "negate"]),
    ("Xor", &["logic", "either"]),
    ("Clamp", &["limit", "range", "min max"]),
    ("ListIndex", &["get item", "list item", "index"]),
    ("ListLength", &["count", "length", "size"]),
    ("PreviewText", &["ShowText", "show text", "display text"]),
    (
        "SvgToPng",
        &[
            "rasterize svg",
            "svg to image",
            "render svg",
            "vector to picture",
        ],
    ),
    (
        "PreviewAny",
        &["PreviewAny", "show anything", "debug", "inspect value"],
    ),
    (
        "FreeVRAM",
        &[
            "free memory",
            "clear vram",
            "empty cache",
            "unload models",
            "FreeMemory",
        ],
    ),
    ("UnloadModel", &["unload", "free model", "drop model"]),
    (
        "Set",
        &["named wire", "SetNode", "set variable", "broadcast", "send"],
    ),
    ("Get", &["named wire", "GetNode", "get variable", "receive"]),
    ("Map", &["for each", "iterate", "loop over list"]),
    ("Loop", &["repeat", "for loop", "iterate"]),
    ("If", &["conditional", "branch", "if else"]),
    ("Retry", &["retry until", "attempts"]),
    (
        "Variable",
        &["env", "environment variable", "secret", "api key", "token"],
    ),
    (
        "HttpRequest",
        &["http", "api", "upload", "post", "webhook", "rest", "fetch"],
    ),
    (
        "JsonValue",
        &["json", "parse json", "json path", "read json"],
    ),
    (
        "UploadObjectStorage",
        &["s3", "r2", "bucket", "upload", "minio", "seaweedfs"],
    ),
    (
        "Remesh",
        &[
            "instant meshes",
            "retopology",
            "retopo",
            "quad remesh",
            "quads",
            "QuadriFlow",
            "simplify mesh",
            "topology",
        ],
    ),
];

/// The label table of the nodes' categories (every path prefix of every category in `nodes`).
pub(super) fn labels_for(nodes: &[Value]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for n in nodes {
        let Some(cat) = n["category"].as_str() else {
            continue;
        };
        let parts: Vec<&str> = cat.split('/').filter(|s| !s.is_empty()).collect();
        for i in 1..=parts.len() {
            let path = parts[..i].join("/");
            if let Some((_, label)) = LABELS.iter().find(|(k, _)| *k == path) {
                out.insert(path, (*label).to_owned());
            }
        }
    }
    out
}

/// Sets the keywords and the applicable category labels on every node.
pub(super) fn apply(nodes: &mut [Value]) -> BTreeMap<String, String> {
    let table = labels_for(nodes);
    for n in nodes {
        if let Some((_, words)) = KEYWORDS.iter().find(|(id, _)| n["id"].as_str() == Some(id)) {
            n["keywords"] = json!(words);
        }
        let cat = n["category"].as_str().unwrap_or_default().to_owned();
        let parts: Vec<&str> = cat.split('/').filter(|s| !s.is_empty()).collect();
        let own: BTreeMap<&String, &String> = table
            .iter()
            .filter(|(k, _)| {
                (1..=parts.len()).any(|i| parts[..i].join("/") == **k)
                    || parts.contains(&k.as_str())
            })
            .collect();
        if !own.is_empty() {
            n["category_labels"] = json!(own);
        }
    }
    table
}
