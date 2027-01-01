//! The publishing nodes (`docs/variables.md`): Variable, HTTP request, JSON value and Upload to object storage.
//! JSON value is pure and runs here; the other three read variables and the network, so their
//! implementations live in `graft-publish` and the app registers them with the engine. Requests are
//! side effects: never cached, your own runs send them, an agent's runs ask first, and the effects ledger
//! skips one that already succeeded.

use super::{input, node, output, with};
use serde_json::{Value, json};

pub const VARIABLE: &str = "publish.variable";
pub const HTTP_REQUEST: &str = "publish.http_request";
pub const OBJECT_UPLOAD: &str = "publish.object_upload";
pub const JSON_VALUE: &str = "std.json_value";

/// The Secret port type (`graft_types::SECRET_KIND`).
const SECRET: &str = "Opaque<graft.secret>";

fn text(name: &str, default: &str, extra: Value) -> Value {
    with(
        with(input(name, "String"), json!({"default": default})),
        extra,
    )
}

fn select(name: &str, default: &str, choices: &[&str], extra: Value) -> Value {
    let choice = json!({"constraints": {"choices": choices}, "widget": {"select": {}}});
    with(text(name, default, choice), extra)
}

fn secret(name: &str, label: &str, optional: bool, description: &str) -> Value {
    with(
        input(name, SECRET),
        json!({"label": label, "optional": optional, "link_only": true, "description": description}),
    )
}

fn toggle(name: &str, default: bool, description: &str) -> Value {
    with(
        input(name, "Bool"),
        json!({"default": default, "widget": {"toggle": {}}, "description": description}),
    )
}

/// A node that sends: not pure, never cached, an output node (it runs with nothing downstream), a side
/// effect that an agent's run asks for.
fn sender(mut n: Value) -> Value {
    n["pure"] = json!(false);
    n["cache"] = json!("none");
    n["output_node"] = json!(true);
    // An answer that is a file goes to the session's folder.
    n["writes"] = json!("session");
    n["effect"] = json!({"kind": "network", "requires_approval": true});
    n
}

pub(crate) fn nodes() -> Vec<Value> {
    let mut variable = node(
        "Variable",
        "Variable",
        "publish",
        "A value from Preferences > Variables, by its NAME. A plain variable gives its text on Text; a secret gives a Secret on Secret, which fits only the Secret inputs of HTTP request and Upload to object storage. Only the name is kept in the workflow, its files and its records; a secret's value is read from the system keychain at the moment a request is sent, and only to the sites its \"Only send to\" names.",
        VARIABLE,
        vec![text(
            "name",
            "",
            json!({"const_only": true, "widget": {"variable": {}}, "description": "The variable's NAME, as in Preferences > Variables (ISEKAI_URL, ISEKAI_KEY)."}),
        )],
        vec![
            with(output("text", "String"), json!({"label": "Text"})),
            with(output("secret", SECRET), json!({"label": "Secret"})),
        ],
    );
    variable["pure"] = json!(false);
    variable["cache"] = json!("none");

    let http = sender(node(
        "HttpRequest",
        "HTTP request",
        "publish",
        "Sends one request to a web API: a file as a form (one request per file, in order), JSON or text. Sign-in with a Bearer key, a key in a header of your choice, or a user and password; the key is a Secret from a Variable. Redirects are not followed. Pictures go without their metadata (the workflow and prompt Graft writes into them) unless Strip metadata is off. Retried only when no connection was made or the server says too many requests (429, waiting as long as it asks); never after a timeout.",
        HTTP_REQUEST,
        vec![
            text(
                "url",
                "",
                json!({"label": "Address", "description": "https://example.com, typed or from a Variable's Text."}),
            ),
            text(
                "path",
                "",
                json!({"description": "Added to the address: /api/upload."}),
            ),
            select(
                "method",
                "POST",
                &["GET", "POST", "PUT", "PATCH", "DELETE"],
                json!({}),
            ),
            select(
                "auth",
                "none",
                &["none", "bearer", "header", "basic"],
                json!({"label": "Sign-in", "description": "none; bearer: Authorization: Bearer <key>; header: the key in the header named below; basic: user and password."}),
            ),
            secret(
                "key",
                "Key",
                true,
                "The key or password the sign-in sends: a Variable's Secret.",
            ),
            text(
                "auth_header",
                "",
                json!({"label": "Header name", "advanced": true, "description": "For sign-in header: X-API-Key."}),
            ),
            text(
                "user",
                "",
                json!({"advanced": true, "description": "For sign-in basic."}),
            ),
            with(
                input("file", "File<*/*>"),
                json!({"optional": true, "description": "The file to send (a list sends one request per file, in order)."}),
            ),
            text(
                "file_field",
                "file",
                json!({"label": "File field", "advanced": true, "description": "The form field the file goes in."}),
            ),
            text(
                "fields",
                "[]",
                json!({"widget": {"fields": {}}, "description": "The rows: [{\"name\": \"title\", \"value\": \"Sunset\", \"kind\": \"text\"}]. kind text, yes-no (true / false) or list (\"a, b, c\" becomes [\"a\",\"b\",\"c\"]). A value {0} takes the wired value 0."}),
            ),
            with(
                input("values", "String"),
                json!({"variadic": {"min": 0}, "description": "Wired values for the rows: {0}, {1} …"}),
            ),
            select(
                "body",
                "form",
                &["form", "json", "text", "none"],
                json!({"description": "form: the rows and the file as a multipart form; json: the template, or an object of the rows; text: the template; none."}),
            ),
            text(
                "template",
                "",
                json!({"constraints": {"multiline": true}, "description": "JSON or text body; {name} places take the row of that name (JSON-escaped in a JSON body)."}),
            ),
            text(
                "headers",
                "",
                json!({"constraints": {"multiline": true}, "advanced": true, "description": "Extra headers, one per line: Name: value."}),
            ),
            with(
                input("timeout", "Int"),
                json!({"default": 60, "constraints": {"min": 1, "max": 3600}, "advanced": true, "description": "Seconds for the whole request."}),
            ),
            toggle(
                "strip_metadata",
                true,
                "Send PNG, JPEG and WebP files without their metadata (the saved file keeps it).",
            ),
            select(
                "on_error",
                "stop",
                &["stop", "continue"],
                json!({"label": "On error", "description": "stop: the run stops with the server's message; continue: ok is false."}),
            ),
        ],
        vec![
            output("ok", "Bool"),
            output("status", "Int"),
            output("text", "String"),
            output("file", "File<*/*>"),
        ],
    ));

    let json_value = node(
        "JsonValue",
        "JSON value",
        "publish",
        "Reads one value out of JSON text by its path: data.0.url is the url of the first item of data. Text comes out as it is, anything else as JSON; found is false when the path leads nowhere.",
        JSON_VALUE,
        vec![
            with(
                input("text", "String"),
                json!({"constraints": {"multiline": true}}),
            ),
            text(
                "path",
                "",
                json!({"description": "Keys and list positions joined by dots (data.0.url); empty: the whole text."}),
            ),
        ],
        vec![output("text", "String"), output("found", "Bool")],
    );

    let upload = sender(node(
        "UploadObjectStorage",
        "Upload to object storage",
        "publish",
        "Puts a file into an S3-compatible bucket (Cloudflare R2, AWS S3, SeaweedFS, MinIO …) with one signed PUT (AWS Signature V4, path-style address, up to 5 GB, streamed). No ACL header is sent. An object of the same name is kept and the new one gets -2, -3 … unless Replace is on. Pictures go without their metadata unless Strip metadata is off.",
        OBJECT_UPLOAD,
        vec![
            text(
                "endpoint",
                "",
                json!({"description": "https://<account>.r2.cloudflarestorage.com, or http://localhost:8333."}),
            ),
            text("region", "auto", json!({})),
            text("bucket", "", json!({})),
            secret("access_key", "Access key", false, "A Variable's Secret."),
            secret("secret_key", "Secret key", false, "A Variable's Secret."),
            with(
                input("file", "File<*/*>"),
                json!({"description": "The file to upload (a list uploads each, in order)."}),
            ),
            text(
                "name",
                "{date}/{filename}",
                json!({"description": "The object's name: {date} (YYYY-MM-DD), {filename}, {stem}, {ext}."}),
            ),
            text(
                "public_url",
                "",
                json!({"label": "Public address", "description": "The bucket's public address (https://pub-….r2.dev); the address output uses it."}),
            ),
            toggle(
                "replace",
                false,
                "Replace an object of the same name (off: name-2, name-3 …).",
            ),
            toggle(
                "strip_metadata",
                true,
                "Upload PNG, JPEG and WebP files without their metadata (the saved file keeps it).",
            ),
        ],
        vec![
            with(output("address", "String"), json!({"label": "Address"})),
            output("key", "String"),
        ],
    ));

    vec![variable, http, json_value, upload]
}
