//! Upload to Object Storage against a real S3-compatible server in Docker (SeaweedFS), nothing else: upload,
//! download, compare hashes. Run it with `tools/s3-test.sh`, which starts a throwaway container of its own and
//! removes it; CI does the same on Linux. The tests read the server from the environment:
//! GRAFT_S3_TEST_ENDPOINT (http://127.0.0.1:PORT), GRAFT_S3_TEST_ACCESS, GRAFT_S3_TEST_SECRET and optionally
//! GRAFT_S3_TEST_REGION. Without an endpoint they print that they were skipped (a plain `cargo test` needs no
//! Docker), unless GRAFT_S3_TEST_REQUIRED is set, which makes a missing server a failure (CI, the script).

#[path = "support/pictures.rs"]
mod pictures;

use graft_publish::{MemoryVariables, s3, sigv4, strip};
use graft_std::{BankSource, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, FileRef, PortName};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::PathBuf,
    sync::OnceLock,
};

struct Server {
    endpoint: String,
    authority: String,
    access: String,
    secret: String,
    region: String,
}

fn server() -> Option<Server> {
    let Ok(endpoint) = std::env::var("GRAFT_S3_TEST_ENDPOINT") else {
        assert!(
            std::env::var("GRAFT_S3_TEST_REQUIRED").is_err(),
            "GRAFT_S3_TEST_ENDPOINT is not set, but the object storage tests are required"
        );
        eprintln!("skipped: GRAFT_S3_TEST_ENDPOINT is not set (tools/s3-test.sh starts a server)");
        return None;
    };
    let need = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
    let endpoint = endpoint.trim_end_matches('/').to_owned();
    let authority = endpoint
        .split_once("://")
        .map_or(endpoint.as_str(), |(_, r)| r)
        .to_owned();
    Some(Server {
        endpoint,
        authority,
        access: need("GRAFT_S3_TEST_ACCESS"),
        secret: need("GRAFT_S3_TEST_SECRET"),
        region: std::env::var("GRAFT_S3_TEST_REGION").unwrap_or_else(|_| "us-east-1".into()),
    })
}

impl Server {
    /// A signed request of this server's own (to make a bucket, read an object back), outside the node under test.
    fn signed(&self, method: &str, path: &str, sha: &str) -> Vec<(&'static str, String)> {
        let date = sigv4::amz_date(s3::now());
        let headers = [
            ("host", self.authority.as_str()),
            ("x-amz-content-sha256", sha),
            ("x-amz-date", date.as_str()),
        ];
        let auth = sigv4::authorization(
            &sigv4::Request {
                method,
                path,
                query: &[],
                headers: &headers,
                payload_sha256: sha,
            },
            &sigv4::Credentials {
                access_key: &self.access,
                secret_key: &self.secret,
                region: &self.region,
                service: "s3",
            },
            &date,
        );
        vec![
            ("x-amz-content-sha256", sha.to_owned()),
            ("x-amz-date", date),
            ("authorization", auth),
        ]
    }

    fn create_bucket(&self, bucket: &str) {
        let path = format!("/{bucket}");
        let mut req = ureq::put(format!("{}{path}", self.endpoint));
        for (k, v) in self.signed("PUT", &path, sigv4::EMPTY_SHA256) {
            req = req.header(k, v);
        }
        let resp = req.send_empty().expect("creating the bucket");
        assert!(resp.status().is_success(), "{}", resp.status());
    }

    /// The object at `address` (what the node returned), as (length, sha256 hex), streamed.
    fn download(&self, address: &str) -> (u64, String) {
        let path = address
            .strip_prefix(&self.endpoint)
            .expect("an address on this server");
        let mut req = ureq::get(address);
        for (k, v) in self.signed("GET", path, sigv4::EMPTY_SHA256) {
            req = req.header(k, v);
        }
        let mut resp = req.call().expect("downloading the object");
        let mut reader = resp.body_mut().as_reader();
        let (mut hash, mut len, mut buf) = (Sha256::new(), 0u64, vec![0u8; 1 << 20]);
        loop {
            let n = reader.read(&mut buf).expect("reading the object");
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            len += n as u64;
        }
        (len, sigv4::hex(&hash.finalize()))
    }
}

/// One bucket for the whole run (every bucket makes SeaweedFS reserve volumes of its own); the tests keep apart
/// by the folder each one writes to.
fn bucket(server: &Server) -> String {
    static BUCKET: OnceLock<String> = OnceLock::new();
    BUCKET
        .get_or_init(|| {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos());
            let name = format!("graft-test-{}-{nanos}", std::process::id());
            server.create_bucket(&name);
            name
        })
        .clone()
}

struct Run<'a> {
    server: &'a Server,
    vars: MemoryVariables,
    dir: PathBuf,
    bucket: String,
    /// The folder of this test in the bucket.
    tag: String,
}

impl<'a> Run<'a> {
    fn new(server: &'a Server, tag: &str) -> Self {
        let bucket = bucket(server);
        let dir =
            std::env::temp_dir().join(format!("graft-docker-s3-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vars = MemoryVariables::default();
        vars.set_secret("S3_ACCESS", &server.access, &["127.0.0.1", "localhost"]);
        vars.set_secret("S3_SECRET", &server.secret, &["127.0.0.1", "localhost"]);
        Self {
            server,
            vars,
            dir,
            bucket,
            tag: tag.to_owned(),
        }
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn inputs(&self, file: &std::path::Path, name: &str) -> Vec<(&'static str, ConstValue)> {
        let s = |v: &str| ConstValue::String(v.to_owned());
        let name = format!("{}/{name}", self.tag);
        vec![
            ("endpoint", s(&self.server.endpoint)),
            ("region", s(&self.server.region)),
            ("bucket", s(&self.bucket)),
            ("access_key", s("S3_ACCESS")),
            ("secret_key", s("S3_SECRET")),
            (
                "file",
                ConstValue::File(FileRef {
                    path: file.to_string_lossy().into_owned(),
                    sha256: None,
                }),
            ),
            ("name", s(&name)),
        ]
    }

    /// Runs the node; (address, key) or its error text.
    fn run(&self, inputs: &[(&str, ConstValue)]) -> Result<(String, String), String> {
        let map: BTreeMap<PortName, RValue> = inputs
            .iter()
            .map(|(k, v)| (PortName::new(k), RValue::from_const(v)))
            .collect();
        let banks = BankSource::empty();
        let cancelled = || false;
        let ctx = RustCtx::new("n_upload", &banks, &cancelled);
        let out = s3::run_with(&ctx, &graft_std::Args(&map), &self.vars)
            .map_err(|e: NodeError| e.to_string())?;
        let get = |k: &str| match out.get(&PortName::new(k)) {
            Some(RValue::Const(ConstValue::String(s))) => s.clone(),
            other => panic!("{k}: {other:?}"),
        };
        Ok((get("address"), get("key")))
    }
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn sha_of(bytes: &[u8]) -> String {
    sigv4::sha256_hex(bytes)
}

#[test]
fn pictures_arrive_without_their_metadata_and_with_the_same_pixels() {
    let Some(server) = server() else { return };
    let run = Run::new(&server, "pictures");
    for (name, original) in [
        ("lighthouse.png", pictures::png()),
        ("lighthouse.jpg", pictures::jpeg()),
        ("lighthouse.webp", pictures::webp()),
    ] {
        let path = run.file(name, &original);
        let (address, key) = run.run(&run.inputs(&path, "pictures/{filename}")).unwrap();
        assert_eq!(key, format!("pictures/pictures/{name}"));
        let sent = strip::strip(&original).unwrap().expect("a stripped copy");
        let (len, sha) = server.download(&address);
        assert_eq!((len, sha), (sent.len() as u64, sha_of(&sent)), "{name}");
        assert!(sent.len() < original.len(), "{name}: metadata went");
        for mark in pictures::MARKS {
            assert!(!pictures::contains(&sent, mark), "{name} still has {mark}");
        }
    }
    // With stripping off, the bytes are the file's own.
    let png = pictures::png();
    let path = run.file("original.png", &png);
    let mut inputs = run.inputs(&path, "{filename}");
    inputs.push(("strip_metadata", ConstValue::Bool(false)));
    let (address, _) = run.run(&inputs).unwrap();
    assert_eq!(server.download(&address), (png.len() as u64, sha_of(&png)));
}

#[test]
fn names_with_spaces_and_other_alphabets_come_back_byte_for_byte() {
    let Some(server) = server() else { return };
    let run = Run::new(&server, "names");
    let names = [
        "Leuchtturm 灯台 01.png",
        "фото на закате №2.png",
        "my photo (final) + 100% & more=1.png",
        "ملف اختبار.png",
        "café crème ñandú.png",
        "sunrise 🌅 ✨.png",
    ];
    let png = pictures::png();
    let want = strip::strip(&png).unwrap().unwrap();
    for name in names {
        let path = run.file(name, &png);
        let (address, key) = run
            .run(&run.inputs(&path, "альбом 相册/{date}/{filename}"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            key.ends_with(name) && key.starts_with("names/альбом 相册/"),
            "{key}"
        );
        assert!(address.is_ascii(), "the address is encoded: {address}");
        assert_eq!(
            server.download(&address),
            (want.len() as u64, sha_of(&want)),
            "{name}"
        );
    }
}

#[test]
fn a_taken_name_gets_a_number_and_replacing_overwrites() {
    let Some(server) = server() else { return };
    let run = Run::new(&server, "numbers");
    let first = run.file("same name.mp4", b"\x00\x00\x00\x18ftypmp42 first clip");
    let inputs = run.inputs(&first, "clips/{filename}");
    assert_eq!(run.run(&inputs).unwrap().1, "numbers/clips/same name.mp4");
    assert_eq!(run.run(&inputs).unwrap().1, "numbers/clips/same name-2.mp4");
    assert_eq!(run.run(&inputs).unwrap().1, "numbers/clips/same name-3.mp4");
    // Replace: the same name, new bytes.
    let second = run.file(
        "same name.mp4",
        b"\x00\x00\x00\x18ftypmp42 second clip, longer",
    );
    let mut inputs = run.inputs(&second, "clips/{filename}");
    inputs.push(("replace", ConstValue::Bool(true)));
    let (address, key) = run.run(&inputs).unwrap();
    assert_eq!(key, "numbers/clips/same name.mp4");
    let want = b"\x00\x00\x00\x18ftypmp42 second clip, longer";
    assert_eq!(server.download(&address), (want.len() as u64, sha_of(want)));
}

/// 100 MB of unpredictable bytes behind an MP4 header, written to a file without holding them in memory.
fn make_clip(path: &std::path::Path, mb: usize) -> (u64, String) {
    let mut file = std::fs::File::create(path).unwrap();
    let mut hash = Sha256::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut chunk = vec![0u8; 1 << 20];
    let mut len = 0u64;
    for i in 0..mb {
        for w in chunk.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            w.copy_from_slice(&state.to_le_bytes()[..w.len()]);
        }
        if i == 0 {
            chunk[..12].copy_from_slice(b"\x00\x00\x00\x18ftypmp42");
        }
        file.write_all(&chunk).unwrap();
        hash.update(&chunk);
        len += chunk.len() as u64;
    }
    (len, sigv4::hex(&hash.finalize()))
}

#[test]
fn a_100_mb_clip_arrives_with_the_same_hash() {
    let Some(server) = server() else { return };
    let run = Run::new(&server, "clip");
    let path = run.dir.join("big clip ビデオ.mp4");
    let want = make_clip(&path, 100);
    assert_eq!(want.0, 100 << 20);
    let (address, key) = run.run(&run.inputs(&path, "video/{filename}")).unwrap();
    assert_eq!(key, "clip/video/big clip ビデオ.mp4");
    assert_eq!(server.download(&address), want);
}

#[test]
fn a_wrong_key_is_refused_by_the_server_and_named_without_the_secret() {
    let Some(server) = server() else { return };
    let run = Run::new(&server, "wrongkey");
    let png = pictures::png();
    let path = run.file("a.png", &png);

    let wrong_secret = "not-the-secret-key-at-all-0000000000";
    run.vars
        .set_secret("S3_SECRET", wrong_secret, &["127.0.0.1", "localhost"]);
    let err = run.run(&run.inputs(&path, "{filename}")).unwrap_err();
    assert!(err.contains("403"), "{err}");
    assert!(
        !err.contains(wrong_secret) && !err.contains(&server.secret),
        "{err}"
    );

    run.vars
        .set_secret("S3_SECRET", &server.secret, &["127.0.0.1", "localhost"]);
    let wrong_access = "WRONGACCESSKEY000001";
    run.vars
        .set_secret("S3_ACCESS", wrong_access, &["127.0.0.1", "localhost"]);
    let err = run.run(&run.inputs(&path, "{filename}")).unwrap_err();
    assert!(err.contains("403"), "{err}");
    assert!(
        !err.contains(wrong_access) && !err.contains(&server.access),
        "{err}"
    );

    // Nothing was stored by the refused tries, and the right keys still work.
    run.vars
        .set_secret("S3_ACCESS", &server.access, &["127.0.0.1", "localhost"]);
    assert_eq!(
        run.run(&run.inputs(&path, "{filename}")).unwrap().1,
        "wrongkey/a.png"
    );
}

#[test]
fn a_bucket_the_server_refuses_is_named_without_the_secrets() {
    let Some(server) = server() else { return };
    let mut run = Run::new(&server, "badbucket");
    run.bucket = "Not_A_Bucket!".to_owned();
    let path = run.file("a.png", &pictures::png());
    let err = run.run(&run.inputs(&path, "{filename}")).unwrap_err();
    // Which status depends on the server (MinIO 400 InvalidBucketName, SeaweedFS 500): the error carries it.
    assert!(
        ["400", "404", "500"].iter().any(|c| err.contains(c)),
        "the error carries the status: {err}"
    );
    assert!(
        !err.contains(&server.secret) && !err.contains(&server.access),
        "{err}"
    );
}

#[test]
fn a_missing_bucket_is_named_where_the_server_refuses_it() {
    // SeaweedFS makes a missing bucket on the first PUT, MinIO answers NoSuchBucket (tests/s3.rs has the same
    // case against a fake server that always does).
    let Some(server) = server() else { return };
    if std::env::var("GRAFT_S3_TEST_SERVER").as_deref() != Ok("minio") {
        eprintln!("skipped: this server makes a missing bucket instead of refusing it");
        return;
    }
    let mut run = Run::new(&server, "nobucket");
    run.bucket = format!("{}-missing", run.bucket);
    let path = run.file("a.png", &pictures::png());
    let err = run.run(&run.inputs(&path, "{filename}")).unwrap_err();
    assert!(err.contains("404") && err.contains("NoSuchBucket"), "{err}");
    assert!(
        err.to_lowercase().contains("bucket"),
        "the error says what is missing: {err}"
    );
    assert!(
        !err.contains(&server.secret) && !err.contains(&server.access),
        "{err}"
    );
}
