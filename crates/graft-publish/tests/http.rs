//! HTTP request against a local test server: the form Isekai Core takes, byte for byte; the field kinds;
//! answers 201, 400, 401, 403, 413 and 429; a timeout sends exactly one request; a redirect to another host
//! never carries the key; a secret for another site is refused before any request; secrets never show up in
//! outputs or errors.

#[path = "support/pictures.rs"]
mod pictures;
mod support;

use graft_publish::{MemoryVariables, http, strip};
use graft_std::{BankSource, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, FileRef, PortName};
use std::{collections::BTreeMap, path::Path, sync::Mutex, time::Duration};
use support::{Reply, Server};

const KEY: &str = "isk_live_7f3a9c21e0b84d55";
const BOUNDARY: &str = "graft-test-boundary-0123456789";

fn s(v: &str) -> ConstValue {
    ConstValue::String(v.to_owned())
}

struct Run {
    vars: MemoryVariables,
    dir: std::path::PathBuf,
    activity: Mutex<Vec<String>>,
}

impl Run {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("graft-publish-http-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vars = MemoryVariables::default();
        vars.set_secret("ISEKAI_KEY", KEY, &["127.0.0.1"]);
        Self {
            vars,
            dir,
            activity: Mutex::default(),
        }
    }

    fn file(&self, name: &str, bytes: &[u8]) -> ConstValue {
        let p = self.dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        ConstValue::File(FileRef {
            path: p.to_string_lossy().into_owned(),
            sha256: None,
        })
    }

    fn run(&self, inputs: &[(&str, ConstValue)]) -> Result<BTreeMap<PortName, RValue>, NodeError> {
        let map: BTreeMap<PortName, RValue> = inputs
            .iter()
            .map(|(k, v)| (PortName::new(k), RValue::from_const(v)))
            .collect();
        let banks = BankSource::empty();
        let cancelled = || false;
        let report = |what: &str| self.activity.lock().unwrap().push(what.to_owned());
        let mut ctx = RustCtx::new("n_http", &banks, &cancelled);
        let temp = self.dir.join("session");
        ctx.temp_dir = Some(&temp);
        ctx.activity = Some(&report);
        http::run_with(
            &ctx,
            &graft_std::Args(&map),
            &self.vars,
            Some(BOUNDARY.to_owned()),
        )
    }
}

fn out_str(o: &BTreeMap<PortName, RValue>, k: &str) -> String {
    match o.get(&PortName::new(k)) {
        Some(RValue::Const(ConstValue::String(s))) => s.clone(),
        other => panic!("{k}: {other:?}"),
    }
}

fn out_int(o: &BTreeMap<PortName, RValue>, k: &str) -> i64 {
    match o.get(&PortName::new(k)) {
        Some(RValue::Const(ConstValue::Int(i))) => *i,
        other => panic!("{k}: {other:?}"),
    }
}

fn out_bool(o: &BTreeMap<PortName, RValue>, k: &str) -> bool {
    match o.get(&PortName::new(k)) {
        Some(RValue::Const(ConstValue::Bool(b))) => *b,
        other => panic!("{k}: {other:?}"),
    }
}

const ISEKAI_ROWS: &str = r#"[
  {"name": "title", "value": "Lighthouse {0}", "kind": "text"},
  {"name": "description", "value": "Made with Graft", "kind": "text"},
  {"name": "tags", "value": "lighthouse, dusk ,, sea", "kind": "list"},
  {"name": "isMature", "value": "no", "kind": "yes-no"},
  {"name": "matureLevel", "value": "moderate", "kind": "text"},
  {"name": "isAiGenerated", "value": "yes", "kind": "yes-no"},
  {"name": "reviewPolicy", "value": "manual_review", "kind": "text"}
]"#;

fn isekai_inputs(server: &Server, file: ConstValue) -> Vec<(&'static str, ConstValue)> {
    vec![
        ("url", s(&server.url())),
        ("path", s("/api/comfyui/upload")),
        ("method", s("POST")),
        ("auth", s("bearer")),
        ("key", s("ISEKAI_KEY")),
        ("file", file),
        ("file_field", s("file")),
        ("fields", s(ISEKAI_ROWS)),
        ("values.0", s("#2")),
        ("body", s("form")),
        ("strip_metadata", ConstValue::Bool(true)),
        ("on_error", s("stop")),
    ]
}

/// The form exactly as Isekai Core reads it (and as isekai-comfy-node sends it): the text fields first, then
/// the file, CRLF line ends.
fn expected_form(file_name: &str, content_type: &str, data: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    for (k, v) in [
        ("title", "Lighthouse #2"),
        ("description", "Made with Graft"),
        ("tags", r#"["lighthouse","dusk","sea"]"#),
        ("isMature", "false"),
        ("matureLevel", "moderate"),
        ("isAiGenerated", "true"),
        ("reviewPolicy", "manual_review"),
    ] {
        b.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    b.extend_from_slice(
        format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: {content_type}\r\n\r\n").as_bytes(),
    );
    b.extend_from_slice(data);
    b.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    b
}

#[test]
fn isekai_form_byte_for_byte() {
    let server = Server::start(|_, _| {
        Reply::json(
            201,
            r#"{"deviationId": "dv_123", "status": "review", "message": "Uploaded"}"#,
        )
    });
    let run = Run::new("form");
    for (name, bytes, ct) in [
        ("lighthouse 01.png", pictures::png(), "image/png"),
        ("lighthouse.jpg", pictures::jpeg(), "image/jpeg"),
        (
            "clip.webm",
            b"\x1aE\xdf\xa3 not really a clip".to_vec(),
            "video/webm",
        ),
    ] {
        let before = server.count();
        let out = run
            .run(&isekai_inputs(&server, run.file(name, &bytes)))
            .unwrap();
        assert!(out_bool(&out, "ok"));
        assert_eq!(out_int(&out, "status"), 201);
        assert!(out_str(&out, "text").contains("dv_123"));
        let req = &server.requests()[before];
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/comfyui/upload");
        assert_eq!(
            req.header("authorization"),
            Some(format!("Bearer {KEY}").as_str())
        );
        assert_eq!(
            req.header("content-type"),
            Some(format!("multipart/form-data; boundary={BOUNDARY}").as_str())
        );
        assert_eq!(
            req.header("content-length"),
            Some(req.body.len().to_string().as_str())
        );
        let sent = strip::strip(&bytes)
            .map(|r| r.unwrap())
            .unwrap_or(bytes.clone());
        assert_eq!(
            req.body,
            expected_form(name, ct, &sent),
            "{name}: the form differs"
        );
        for m in pictures::MARKS {
            assert!(!pictures::contains(&req.body, m), "{name}: {m} was sent");
        }
    }
    // The file on disk keeps its metadata.
    assert!(pictures::contains(
        &std::fs::read(run.dir.join("lighthouse 01.png")).unwrap(),
        "PROMPT-MARK"
    ));
}

#[test]
fn strip_metadata_off_sends_the_file_as_it_is() {
    let server = Server::start(|_, _| Reply::json(201, "{}"));
    let run = Run::new("nostrip");
    let png = pictures::png();
    let mut inputs = isekai_inputs(&server, run.file("a.png", &png));
    inputs.retain(|(k, _)| *k != "strip_metadata");
    inputs.push(("strip_metadata", ConstValue::Bool(false)));
    run.run(&inputs).unwrap();
    assert_eq!(
        server.requests()[0].body,
        expected_form("a.png", "image/png", &png)
    );
}

#[test]
fn statuses_stop_with_the_servers_message_and_hide_the_key() {
    let server = Server::start(|req, _| match req.path.as_str() {
        "/400" => Reply::json(400, r#"{"error": "title must be 1 to 200 characters"}"#),
        // A server that echoes the key it was given.
        "/401" => Reply::json(401, &format!(r#"{{"error": "invalid API key {KEY}"}}"#)),
        "/403" => Reply::json(
            403,
            r#"{"error": {"message": "direct_to_draft is not allowed"}}"#,
        ),
        "/413" => Reply::new(413, "text/html", "<h1>Request Entity Too Large</h1>"),
        _ => Reply::json(404, "{}"),
    });
    let run = Run::new("status");
    for (path, said) in [
        ("/400", "title must be 1 to 200 characters"),
        ("/401", "invalid API key [ISEKAI_KEY]"),
        ("/403", "direct_to_draft is not allowed"),
        ("/413", "Request Entity Too Large"),
    ] {
        let mut inputs = isekai_inputs(&server, run.file("a.png", &pictures::png()));
        inputs.retain(|(k, _)| *k != "path");
        inputs.push(("path", s(path)));
        let err = run.run(&inputs).unwrap_err().to_string();
        let code = &path[1..];
        assert!(err.contains(&format!("answered {code}")), "{err}");
        assert!(err.contains(said), "{err}");
        assert!(!err.contains(KEY), "the key is in the error: {err}");
        // With continue the run goes on: ok is false, and the text has no key either.
        inputs.retain(|(k, _)| *k != "on_error");
        inputs.push(("on_error", s("continue")));
        let out = run.run(&inputs).unwrap();
        assert!(!out_bool(&out, "ok"));
        assert_eq!(out_int(&out, "status").to_string(), code);
        assert!(!out_str(&out, "text").contains(KEY));
    }
}

#[test]
fn too_many_requests_waits_as_told_then_sends_again() {
    let server = Server::start(|_, n| match n {
        0 => Reply::json(429, r#"{"error": "Too many uploads"}"#).header("Retry-After", "1"),
        _ => Reply::json(201, r#"{"deviationId": "dv_2"}"#),
    });
    let run = Run::new("429");
    let started = std::time::Instant::now();
    let out = run
        .run(&isekai_inputs(&server, run.file("a.png", &pictures::png())))
        .unwrap();
    assert!(out_bool(&out, "ok"));
    assert_eq!(server.count(), 2);
    assert!(started.elapsed() >= Duration::from_secs(1));
    let activity = run.activity.lock().unwrap().join("\n");
    assert!(
        activity.contains("waiting 1 s: the server asked to slow down (429)"),
        "{activity}"
    );
}

#[test]
fn too_many_requests_for_too_long_is_the_answer() {
    let server = Server::start(|_, _| {
        Reply::json(429, r#"{"error": "Too many uploads"}"#).header("Retry-After", "86400")
    });
    let run = Run::new("429long");
    let err = run
        .run(&isekai_inputs(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("answered 429") && err.contains("Too many uploads"),
        "{err}"
    );
    assert_eq!(server.count(), 1);
}

#[test]
fn a_timeout_sends_exactly_one_request() {
    let server = Server::start(|_, _| Reply::json(201, "{}").delayed(Duration::from_secs(3)));
    let run = Run::new("timeout");
    let mut inputs = isekai_inputs(&server, run.file("a.png", &pictures::png()));
    inputs.push(("timeout", ConstValue::Int(1)));
    let err = run.run(&inputs).unwrap_err().to_string();
    assert!(err.contains("did not answer within 1 s"), "{err}");
    std::thread::sleep(Duration::from_millis(2500));
    assert_eq!(server.count(), 1, "a timed-out request was sent again");
}

#[test]
fn a_redirect_to_another_host_is_not_followed_and_carries_no_key() {
    let other = Server::start(|_, _| Reply::json(201, "{}"));
    // "localhost" is another host than 127.0.0.1, which the key is for.
    let target = format!("http://localhost:{}/steal", other.port);
    let server = Server::start(move |_, _| Reply::json(302, "{}").header("Location", &target));
    let run = Run::new("redirect");
    let err = run
        .run(&isekai_inputs(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("answered 302") && err.contains("does not follow"),
        "{err}"
    );
    assert_eq!(server.count(), 1);
    assert_eq!(other.count(), 0, "the redirect was followed");
}

#[test]
fn a_secret_for_another_site_is_refused_before_any_request() {
    let server = Server::start(|_, _| Reply::json(201, "{}"));
    let run = Run::new("site");
    run.vars
        .set_secret("ISEKAI_KEY", KEY, &["isekai.example.com"]);
    let err = run
        .run(&isekai_inputs(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("ISEKAI_KEY may only be sent to isekai.example.com, not to 127.0.0.1"),
        "{err}"
    );
    assert!(!err.contains(KEY));
    // A secret without any site is refused too.
    run.vars.set_secret("ISEKAI_KEY", KEY, &[]);
    let err = run
        .run(&isekai_inputs(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(err.contains("has no \"Only send to\" site"), "{err}");
    assert_eq!(server.count(), 0);
}

#[test]
fn missing_and_plain_variables_are_named() {
    let server = Server::start(|_, _| Reply::json(201, "{}"));
    let run = Run::new("missing");
    let mut inputs = isekai_inputs(&server, run.file("a.png", &pictures::png()));
    inputs.retain(|(k, _)| *k != "key");
    inputs.push(("key", s("NOT_THERE")));
    let err = run.run(&inputs).unwrap_err().to_string();
    assert_eq!(graft_publish::not_set_name(&err), Some("NOT_THERE"));
    run.vars.set_plain("ISEKAI_URL", "http://127.0.0.1");
    inputs.retain(|(k, _)| *k != "key");
    inputs.push(("key", s("ISEKAI_URL")));
    assert!(
        run.run(&inputs)
            .unwrap_err()
            .to_string()
            .contains("not a secret")
    );
    inputs.retain(|(k, _)| *k != "key");
    assert!(
        run.run(&inputs)
            .unwrap_err()
            .to_string()
            .contains("needs a Key")
    );
    assert_eq!(server.count(), 0);
}

#[test]
fn json_bodies_and_other_sign_ins() {
    let server = Server::start(|req, _| {
        Reply::json(
            200,
            &format!(
                r#"{{"content": [{{"text": "hello"}}], "echo": {:?}}}"#,
                req.header("x-api-key").unwrap_or("")
            ),
        )
    });
    let run = Run::new("json");
    run.vars
        .set_secret("ANTHROPIC_KEY", "sk-ant-0123456789abcdef", &["127.0.0.1"]);
    let out = run
        .run(&[
            ("url", s(&server.url())),
            ("path", s("v1/messages")),
            ("method", s("POST")),
            ("auth", s("header")),
            ("auth_header", s("x-api-key")),
            ("key", s("ANTHROPIC_KEY")),
            ("fields", s(r#"[{"name": "prompt", "value": "{0}"}]"#)),
            ("values.0", s("Say \"hi\"\nplease")),
            ("body", s("json")),
            ("template", s(r#"{"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "{prompt}"}]}"#)),
            ("headers", s("anthropic-version: 2023-06-01")),
        ])
        .unwrap();
    let req = &server.requests()[0];
    assert_eq!(req.path, "/v1/messages");
    assert_eq!(req.header("x-api-key"), Some("sk-ant-0123456789abcdef"));
    assert_eq!(req.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(req.header("content-type"), Some("application/json"));
    assert!(req.header("authorization").is_none());
    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
    assert_eq!(body["messages"][0]["content"], "Say \"hi\"\nplease");
    // The answer echoed the key: the text output has its name instead.
    let text = out_str(&out, "text");
    assert!(
        text.contains("[ANTHROPIC_KEY]") && !text.contains("sk-ant-0123456789abcdef"),
        "{text}"
    );
    assert_eq!(graft_std_json(&text, "content.0.text"), "hello");

    // Basic sign-in: user and password in Base64.
    run.vars
        .set_secret("PASS", "hunter2-hunter2", &["127.0.0.1"]);
    run.run(&[
        ("url", s(&server.url())),
        ("method", s("GET")),
        ("auth", s("basic")),
        ("user", s("me")),
        ("key", s("PASS")),
        ("body", s("none")),
    ])
    .unwrap();
    let req = &server.requests()[1];
    assert_eq!(req.method, "GET");
    assert_eq!(
        req.header("authorization"),
        Some(format!("Basic {}", graft_publish::base64(b"me:hunter2-hunter2")).as_str())
    );
    assert!(req.body.is_empty());
}

fn graft_std_json(text: &str, path: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let mut cur = &v;
    for seg in path.split('.') {
        cur = match seg.parse::<usize>() {
            Ok(i) => &cur[i],
            Err(_) => &cur[seg],
        };
    }
    cur.as_str().unwrap().to_owned()
}

#[test]
fn a_downloaded_answer_is_a_file() {
    let png = pictures::png();
    let body = png.clone();
    let server = Server::start(move |_, _| Reply::new(200, "image/png", body.clone()));
    let run = Run::new("download");
    let out = run
        .run(&[
            ("url", s(&server.url())),
            ("method", s("GET")),
            ("body", s("none")),
        ])
        .unwrap();
    assert_eq!(out_str(&out, "text"), "");
    let Some(RValue::Const(ConstValue::File(f))) = out.get(&PortName::new("file")) else {
        panic!()
    };
    assert!(f.path.ends_with(".png"));
    assert_eq!(std::fs::read(Path::new(&f.path)).unwrap(), png);
}

#[test]
fn files_go_in_form_bodies_only() {
    let server = Server::start(|_, _| Reply::json(201, "{}"));
    let run = Run::new("formonly");
    let err = run
        .run(&[
            ("url", s(&server.url())),
            ("file", run.file("a.png", &pictures::png())),
            ("body", s("json")),
        ])
        .unwrap_err()
        .to_string();
    assert!(err.contains("set Body to form"), "{err}");
    assert_eq!(server.count(), 0);
}

/// An address can hold a user, a password and a token in its query; what is said about the request names the host and
/// the port only.
#[test]
fn messages_about_a_request_hold_no_password_and_no_query() {
    let server = Server::start(|seen, _| match seen.path.split('?').next().unwrap() {
        "/slow" => Reply::json(200, "{}").delayed(Duration::from_secs(3)),
        "/away" => Reply::json(302, "{}").header(
            "Location",
            "https://ann:letmein@elsewhere.example/x?ticket=abc123",
        ),
        _ => Reply::json(400, r#"{"error":"no"}"#),
    });
    let closed = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let at = |scheme: &str, host: String, path: &str| {
        format!("{scheme}://bob:hunter2@{host}{path}?token=s3cr3t")
    };
    let here = format!("127.0.0.1:{}", server.port);
    let cases = [
        at("http", here.clone(), "/refused-by-server"),
        at("http", here.clone(), "/slow"),
        at("http", here.clone(), "/away"),
        at("http", format!("127.0.0.1:{closed}"), "/closed"),
        at("http", "no-such-host.invalid".into(), "/x"),
        at("ftp", here.clone(), "/x"),
        at("http", String::new(), "/x"),
        at("http", "a b".into(), "/x"),
        "bob:hunter2@host/x?token=s3cr3t".to_owned(),
    ];
    let run = Run::new("address");
    for url in cases {
        for stop in ["stop", "continue"] {
            let got = run.run(&[
                ("url", s(&url)),
                ("method", s("GET")),
                ("body", s("none")),
                ("timeout", ConstValue::Int(1)),
                ("on_error", s(stop)),
            ]);
            let said = match got {
                Err(e) => e.to_string(),
                Ok(outputs) => format!("{outputs:?}"),
            };
            let activity = run.activity.lock().unwrap().join("\n");
            for secret in ["bob", "hunter2", "s3cr3t", "letmein", "abc123"] {
                assert!(!said.contains(secret), "{url} ({stop}): {said}");
                assert!(!activity.contains(secret), "{url} ({stop}): {activity}");
            }
        }
    }
}
