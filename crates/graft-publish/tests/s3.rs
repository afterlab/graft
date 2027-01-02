//! Upload to object storage against a local stand-in for S3 that checks every request's AWS Signature V4 the
//! way a real service does: path-style addresses, the payload hash, no ACL header, numbered names, errors.

#[path = "support/pictures.rs"]
mod pictures;
mod support;

use graft_publish::{MemoryVariables, s3, sigv4, strip};
use graft_std::{BankSource, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, FileRef, PortName};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use support::{Reply, Seen, Server};

const ACCESS: &str = "GRAFTTESTACCESSKEY01";
const SECRET: &str = "graft/test/secret+key/0123456789abcdefABCD";

type Store = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

/// Checks the signature the way S3 does; `None` when it holds.
fn bad_signature(req: &Seen) -> Option<String> {
    let auth = req.header("authorization")?;
    let rest = auth.strip_prefix("AWS4-HMAC-SHA256 Credential=")?;
    let (cred, rest) = rest.split_once(", SignedHeaders=")?;
    let (signed, _) = rest.split_once(", Signature=")?;
    let parts: Vec<&str> = cred.split('/').collect();
    if parts[0] != ACCESS {
        return Some("InvalidAccessKeyId".into());
    }
    let headers: Vec<(&str, &str)> = signed
        .split(';')
        .map(|h| (h, req.header(h).unwrap_or("")))
        .collect();
    let date = req.header("x-amz-date")?;
    let expected = sigv4::authorization(
        &sigv4::Request {
            method: &req.method,
            path: &req.path,
            query: &[],
            headers: &headers,
            payload_sha256: req.header("x-amz-content-sha256")?,
        },
        &sigv4::Credentials {
            access_key: ACCESS,
            secret_key: SECRET,
            region: parts[2],
            service: "s3",
        },
        date,
    );
    (expected != auth).then(|| "SignatureDoesNotMatch".into())
}

fn s3_error(status: u16, code: &str) -> Reply {
    Reply::new(
        status,
        "application/xml",
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>{code}</Code><Message>{code} message</Message></Error>"
        ),
    )
}

fn fake_s3(store: Store, fail_first_puts: usize) -> Server {
    let failed = Arc::new(Mutex::new(0usize));
    Server::start(move |req, _| {
        if req.header("x-amz-acl").is_some() {
            return s3_error(400, "AclNotSupported");
        }
        if let Some(code) = bad_signature(req) {
            return s3_error(403, &code);
        }
        let Some(rest) = req.path.strip_prefix("/media/") else {
            return s3_error(404, "NoSuchBucket");
        };
        let key = rest.to_owned();
        match req.method.as_str() {
            "HEAD" => match store.lock().unwrap().contains_key(&key) {
                true => Reply::new(200, "image/png", Vec::new()),
                false => Reply::new(404, "application/xml", Vec::new()),
            },
            "PUT" => {
                if sigv4::sha256_hex(&req.body) != req.header("x-amz-content-sha256").unwrap_or("")
                {
                    return s3_error(400, "XAmzContentSHA256Mismatch");
                }
                let mut f = failed.lock().unwrap();
                if *f < fail_first_puts {
                    *f += 1;
                    return s3_error(500, "InternalError");
                }
                store.lock().unwrap().insert(key, req.body.clone());
                Reply::new(200, "application/xml", Vec::new()).header("ETag", "\"x\"")
            }
            _ => s3_error(405, "MethodNotAllowed"),
        }
    })
}

struct Run {
    vars: MemoryVariables,
    dir: std::path::PathBuf,
}

impl Run {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("graft-publish-s3-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vars = MemoryVariables::default();
        vars.set_secret("S3_ACCESS", ACCESS, &["127.0.0.1"]);
        vars.set_secret("S3_SECRET", SECRET, &["127.0.0.1"]);
        Self { vars, dir }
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
        let ctx = RustCtx::new("n_upload", &banks, &cancelled);
        s3::run_with(&ctx, &graft_std::Args(&map), &self.vars)
    }
}

fn s(v: &str) -> ConstValue {
    ConstValue::String(v.to_owned())
}

fn base(server: &Server, file: ConstValue) -> Vec<(&'static str, ConstValue)> {
    vec![
        ("endpoint", s(&server.url())),
        ("region", s("auto")),
        ("bucket", s("media")),
        ("access_key", s("S3_ACCESS")),
        ("secret_key", s("S3_SECRET")),
        ("file", file),
        ("name", s("{date}/{filename}")),
    ]
}

fn out(o: &BTreeMap<PortName, RValue>, k: &str) -> String {
    match o.get(&PortName::new(k)) {
        Some(RValue::Const(ConstValue::String(s))) => s.clone(),
        other => panic!("{k}: {other:?}"),
    }
}

#[test]
fn uploads_signed_path_style_without_acl_and_metadata() {
    let store: Store = Arc::default();
    let server = fake_s3(store.clone(), 0);
    let run = Run::new("put");
    let png = pictures::png();
    let file = run.file("Leuchtturm 灯台 01.png", &png);
    let o = run.run(&base(&server, file)).unwrap();
    let key = s3::object_name(
        "{date}/{filename}",
        std::path::Path::new("Leuchtturm 灯台 01.png"),
        s3::now(),
    )
    .unwrap();
    assert_eq!(out(&o, "key"), key);
    let stored = store
        .lock()
        .unwrap()
        .get(&sigv4::uri_encode(&key, true))
        .cloned()
        .expect("stored under its encoded name");
    assert_eq!(
        stored,
        strip::strip(&png).unwrap().unwrap(),
        "the picture went without its metadata"
    );
    assert_eq!(
        out(&o, "address"),
        format!("{}/media/{}", server.url(), sigv4::uri_encode(&key, true))
    );
    let reqs = server.requests();
    let put = reqs.iter().find(|r| r.method == "PUT").unwrap();
    assert_eq!(put.header("content-type"), Some("image/png"));
    assert!(put.header("x-amz-acl").is_none());
    assert_eq!(
        put.header("content-length"),
        Some(stored.len().to_string().as_str())
    );
    // A public address names the object there.
    let o = run
        .run(
            &[
                base(&server, run.file("b.png", &png)),
                vec![("public_url", s("https://pub.example.com/"))],
            ]
            .concat(),
        )
        .unwrap();
    assert!(out(&o, "address").starts_with("https://pub.example.com/"));
}

/// Somebody may hand on the address of a result: what the endpoint holds to sign in is not in it, and goes nowhere else.
#[test]
fn the_address_of_a_result_names_no_user_password_or_key_of_the_endpoint() {
    let store: Store = Arc::default();
    let server = fake_s3(store.clone(), 0);
    let run = Run::new("address");
    let host = server.url().replacen("http://", "", 1);
    let plain = [
        base(&server, run.file("a.png", &pictures::png())),
        vec![("name", s("a.png")), ("replace", ConstValue::Bool(true))],
    ]
    .concat();
    for endpoint in [
        format!("http://ann:pass-word@{host}"),
        format!("http://ann:pass-word@{host}/"),
        format!("http://{host}?key=pass-word"),
        format!("http://ann@{host}/?key=pass-word"),
    ] {
        let mut inputs = plain.clone();
        inputs.retain(|(name, _)| *name != "endpoint");
        inputs.push(("endpoint", s(&endpoint)));
        let o = run.run(&inputs).unwrap();
        assert_eq!(out(&o, "address"), format!("http://{host}/media/a.png"));
        // The same endpoint, copied into the public address.
        inputs.push(("public_url", s(&endpoint)));
        let o = run.run(&inputs).unwrap();
        assert_eq!(out(&o, "address"), format!("http://{host}/a.png"));
    }
    for seen in server.requests() {
        let host_sent = seen.header("host").unwrap_or_default();
        assert_eq!(
            (seen.path.as_str(), host_sent),
            ("/media/a.png", host.as_str())
        );
    }
    // One that is no whole address stays as it was written.
    let public = [plain, vec![("public_url", s("pub.example.com/x/"))]].concat();
    let o = run.run(&public).unwrap();
    assert_eq!(out(&o, "address"), "pub.example.com/x/a.png");
}

#[test]
fn a_taken_name_gets_a_number_unless_replacing() {
    let store: Store = Arc::default();
    let server = fake_s3(store.clone(), 0);
    let run = Run::new("numbered");
    let inputs = |replace: bool| {
        [
            base(&server, run.file("a.mp4", b"\x00\x00\x00\x18ftypmp42 clip")),
            vec![
                ("name", s("clips/{filename}")),
                ("replace", ConstValue::Bool(replace)),
            ],
        ]
        .concat()
    };
    assert_eq!(out(&run.run(&inputs(false)).unwrap(), "key"), "clips/a.mp4");
    assert_eq!(
        out(&run.run(&inputs(false)).unwrap(), "key"),
        "clips/a-2.mp4"
    );
    assert_eq!(
        out(&run.run(&inputs(false)).unwrap(), "key"),
        "clips/a-3.mp4"
    );
    let heads = server
        .requests()
        .iter()
        .filter(|r| r.method == "HEAD")
        .count();
    assert_eq!(out(&run.run(&inputs(true)).unwrap(), "key"), "clips/a.mp4");
    assert_eq!(
        server
            .requests()
            .iter()
            .filter(|r| r.method == "HEAD")
            .count(),
        heads,
        "replace checks nothing"
    );
    assert_eq!(store.lock().unwrap().len(), 3);
    let put = server
        .requests()
        .into_iter()
        .rfind(|r| r.method == "PUT")
        .unwrap();
    assert_eq!(put.header("content-type"), Some("video/mp4"));
    assert_eq!(put.body, b"\x00\x00\x00\x18ftypmp42 clip");
}

#[test]
fn wrong_keys_and_missing_buckets_are_named_without_secrets() {
    let server = fake_s3(Arc::default(), 0);
    let run = Run::new("errors");
    run.vars
        .set_secret("S3_SECRET", "not-the-secret-key-at-all", &["127.0.0.1"]);
    let inputs = [
        base(&server, run.file("a.png", &pictures::png())),
        vec![("replace", ConstValue::Bool(true))],
    ]
    .concat();
    let err = run.run(&inputs).unwrap_err().to_string();
    assert!(
        err.contains("403") && err.contains("SignatureDoesNotMatch"),
        "{err}"
    );
    assert!(
        !err.contains("not-the-secret-key-at-all") && !err.contains(ACCESS),
        "{err}"
    );
    // Without replace the check of the name fails first, as clearly.
    let err = run
        .run(&base(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("403") && err.contains("access denied"),
        "{err}"
    );

    run.vars.set_secret("S3_SECRET", SECRET, &["127.0.0.1"]);
    let mut inputs = [
        base(&server, run.file("a.png", &pictures::png())),
        vec![("replace", ConstValue::Bool(true))],
    ]
    .concat();
    inputs.retain(|(k, _)| *k != "bucket");
    inputs.push(("bucket", s("nothere")));
    let err = run.run(&inputs).unwrap_err().to_string();
    assert!(
        err.contains("NoSuchBucket") && err.contains("bucket name"),
        "{err}"
    );
}

#[test]
fn a_server_error_is_tried_again_with_the_same_name_and_bytes() {
    let store: Store = Arc::default();
    let server = fake_s3(store.clone(), 1);
    let run = Run::new("retry");
    let o = run
        .run(
            &[
                base(&server, run.file("a.png", &pictures::png())),
                vec![("replace", ConstValue::Bool(true))],
            ]
            .concat(),
        )
        .unwrap();
    let puts: Vec<Seen> = server
        .requests()
        .into_iter()
        .filter(|r| r.method == "PUT")
        .collect();
    assert_eq!(puts.len(), 2);
    assert_eq!(puts[0].path, puts[1].path);
    assert_eq!(puts[0].body, puts[1].body);
    assert_eq!(store.lock().unwrap().len(), 1);
    assert!(!out(&o, "key").is_empty());
}

#[test]
fn keys_for_another_site_are_refused_before_any_request() {
    let server = fake_s3(Arc::default(), 0);
    let run = Run::new("site");
    run.vars
        .set_secret("S3_SECRET", SECRET, &["account.r2.cloudflarestorage.com"]);
    let err = run
        .run(&base(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("S3_SECRET may only be sent to account.r2.cloudflarestorage.com"),
        "{err}"
    );
    assert_eq!(server.count(), 0);
    // A plain variable is no key.
    run.vars.set_plain("S3_SECRET", SECRET);
    let err = run
        .run(&base(&server, run.file("a.png", &pictures::png())))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("not a secret") && !err.contains(SECRET),
        "{err}"
    );
    assert_eq!(server.count(), 0);
}
