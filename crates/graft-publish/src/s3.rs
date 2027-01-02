//! Upload to object storage: one signed PUT (AWS Signature V4, path-style `<endpoint>/<bucket>/<key>`) to any
//! S3-compatible service. No ACL header (R2 has none). Objects of the same name are kept unless replacing is
//! allowed: the new one gets -2, -3 … A PUT is safe to send again (same name, same bytes), so a dropped
//! connection, a timeout or a server error is tried again.

use crate::http::{self as h, Env, Stop};
use crate::mime;
use crate::sigv4::{self, Credentials};
use crate::vars::{self, Secret, Variables};
use graft_std::{Args, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, PortName};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
    time::Duration,
};
use ureq::http;

/// The most one PUT takes.
pub const MAX_PUT: u64 = 5 << 30;
const ATTEMPTS: u32 = 3;
/// Names tried for a free one: name, name-2 … name-1000.
const MAX_SUFFIX: u32 = 1000;

pub struct Upload<'a> {
    pub endpoint: String,
    pub region: String,
    pub bucket: String,
    pub access_key: &'a Secret,
    pub secret_key: &'a Secret,
    pub file: PathBuf,
    pub name: String,
    pub public_url: String,
    pub replace: bool,
    pub strip: bool,
}

pub struct Uploaded {
    pub address: String,
    pub key: String,
}

/// The object name: `{date}` (UTC, YYYY-MM-DD), `{filename}`, `{stem}`, `{ext}`; slashes make folders.
pub fn object_name(template: &str, file: &Path, unix: u64) -> Result<String, String> {
    let filename = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = file
        .file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = file
        .extension()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (y, m, d) = sigv4::civil(unix / 86_400);
    let template = if template.trim().is_empty() {
        "{date}/{filename}"
    } else {
        template.trim()
    };
    let name = template
        .replace("{date}", &format!("{y:04}-{m:02}-{d:02}"))
        .replace("{filename}", &filename)
        .replace("{stem}", &stem)
        .replace("{ext}", &ext)
        .replace('\\', "/");
    let parts: Vec<&str> = name
        .split('/')
        .filter(|p| !p.is_empty() && *p != ".")
        .collect();
    if parts.is_empty() || parts.contains(&"..") {
        return Err(format!("{template:?} gives no usable object name"));
    }
    Ok(parts.join("/"))
}

/// `name-2.ext`: the number before the last extension of the last part.
pub fn numbered(key: &str, n: u32) -> String {
    let (dir, last) = match key.rsplit_once('/') {
        Some((d, l)) => (format!("{d}/"), l),
        None => (String::new(), key),
    };
    match last.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => format!("{dir}{stem}-{n}.{ext}"),
        _ => format!("{dir}{last}-{n}"),
    }
}

/// What is uploaded: a stripped copy in memory or the file itself, streamed.
enum Payload {
    Bytes(Vec<u8>),
    File(PathBuf, u64),
}

impl Payload {
    fn len(&self) -> u64 {
        match self {
            Self::Bytes(b) => b.len() as u64,
            Self::File(_, n) => *n,
        }
    }

    fn sha256(&self) -> Result<String, String> {
        match self {
            Self::Bytes(b) => Ok(sigv4::sha256_hex(b)),
            Self::File(p, _) => {
                let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
                let mut h = Sha256::new();
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = f.read(&mut buf).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    h.update(&buf[..n]);
                }
                Ok(sigv4::hex(&h.finalize()))
            }
        }
    }
}

struct Target {
    scheme: String,
    authority: String,
    host: String,
    base: String,
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(120)))
        .timeout_per_write(Some(Duration::from_secs(120)))
        .user_agent(concat!("graft/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// `<Code>` and `<Message>` of an S3 error answer.
fn s3_message(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let tag = |t: &str| {
        let open = format!("<{t}>");
        let start = text.find(&open)? + open.len();
        let end = text[start..].find(&format!("</{t}>"))? + start;
        Some(text[start..end].trim().to_owned())
    };
    match (tag("Code"), tag("Message")) {
        (Some(c), Some(m)) => format!("{c}: {m}"),
        (Some(c), None) => c,
        (None, Some(m)) => m,
        (None, None) => text.trim().chars().take(300).collect(),
    }
}

struct Signer<'a> {
    t: &'a Target,
    up: &'a Upload<'a>,
    agent: ureq::Agent,
    hidden: Vec<Secret>,
}

impl Signer<'_> {
    fn path(&self, key: &str) -> String {
        format!(
            "{}/{}/{}",
            self.t.base,
            sigv4::uri_encode(&self.up.bucket, false),
            sigv4::uri_encode(key, true)
        )
    }

    fn request(
        &self,
        method: &str,
        key: &str,
        payload_sha: &str,
        content_type: Option<&str>,
    ) -> Result<http::request::Builder, Stop> {
        let path = self.path(key);
        let date = sigv4::amz_date(now());
        let mut signed: Vec<(&str, &str)> = vec![
            ("host", &self.t.authority),
            ("x-amz-content-sha256", payload_sha),
            ("x-amz-date", &date),
        ];
        if let Some(ct) = content_type {
            signed.push(("content-type", ct));
        }
        let region = if self.up.region.trim().is_empty() {
            "auto"
        } else {
            self.up.region.trim()
        };
        let auth = sigv4::authorization(
            &sigv4::Request {
                method,
                path: &path,
                query: &[],
                headers: &signed,
                payload_sha256: payload_sha,
            },
            &Credentials {
                access_key: self.up.access_key.value(),
                secret_key: self.up.secret_key.value(),
                region,
                service: "s3",
            },
            &date,
        );
        let uri = format!("{}://{}{path}", self.t.scheme, self.t.authority);
        let mut b = http::Request::builder().method(method).uri(uri);
        for (k, v) in signed.iter().filter(|(k, _)| *k != "host") {
            b = b.header(*k, *v);
        }
        Ok(b.header("authorization", auth))
    }

    fn redact(&self, s: &str) -> String {
        h::redact_all(s, &self.hidden)
    }

    /// Whether an object of this name exists (HEAD).
    fn exists(&self, key: &str, env: &Env<'_>) -> Result<bool, Stop> {
        let mut tries = 0;
        loop {
            let req = self
                .request("HEAD", key, sigv4::EMPTY_SHA256, None)?
                .body(ureq::SendBody::none())
                .map_err(|e| Stop::Refused(self.redact(&e.to_string())))?;
            match self.agent.run(req) {
                Ok(r) => {
                    return match r.status().as_u16() {
                        200 => Ok(true),
                        404 => Ok(false),
                        s => Err(Stop::Refused(self.redact(&format!(
                            "could not check whether {key} is in {}: the server answered {s}{} (turn Replace on to upload without checking)",
                            self.up.bucket,
                            match s {
                                403 => ", access denied",
                                400 => ", a bad request (is the region right?)",
                                _ => "",
                            }
                        )))),
                    };
                }
                Err(e) if tries + 1 < ATTEMPTS => {
                    tries += 1;
                    (env.report)(&self.redact(&format!("{e}; trying again")));
                    sleep(env, Duration::from_secs(1 << tries))?;
                }
                Err(e) => {
                    return Err(Stop::Refused(
                        self.redact(&format!("could not reach {}: {e}", self.t.host)),
                    ));
                }
            }
        }
    }

    fn put(&self, key: &str, payload: &Payload, sha: &str, env: &Env<'_>) -> Result<(), Stop> {
        let content_type = mime::of_path(&self.up.file);
        let mut tries = 0;
        loop {
            if (env.cancelled)() {
                return Err(Stop::Cancelled);
            }
            let b = self.request("PUT", key, sha, Some(content_type))?;
            let refuse = |e: http::Error| Stop::Refused(e.to_string());
            let res = match payload {
                Payload::Bytes(bytes) => self.agent.run(b.body(bytes.as_slice()).map_err(refuse)?),
                Payload::File(path, _) => {
                    let f = std::fs::File::open(path).map_err(|e| Stop::Refused(e.to_string()))?;
                    self.agent.run(b.body(f).map_err(refuse)?)
                }
            };
            let retry = match res {
                Ok(r) if r.status().is_success() => return Ok(()),
                Ok(r) if r.status().is_server_error() => {
                    let s = r.status();
                    let body = r
                        .into_body()
                        .with_config()
                        .limit(1 << 20)
                        .read_to_vec()
                        .unwrap_or_default();
                    format!("{s}: {}", s3_message(&body))
                }
                Ok(r) => {
                    let s = r.status();
                    let body = r
                        .into_body()
                        .with_config()
                        .limit(1 << 20)
                        .read_to_vec()
                        .unwrap_or_default();
                    let hint = match s.as_u16() {
                        403 => {
                            " (check the access key, the secret key and that the key may write to this bucket)"
                        }
                        404 => " (is the bucket name right?)",
                        _ => "",
                    };
                    return Err(Stop::Refused(self.redact(&format!(
                        "uploading {key} to {} answered {s}: {}{hint}",
                        self.up.bucket,
                        s3_message(&body)
                    ))));
                }
                Err(e) => e.to_string(),
            };
            tries += 1;
            if tries >= ATTEMPTS {
                return Err(Stop::Refused(self.redact(&format!(
                    "uploading {key} to {} failed {ATTEMPTS} times: {retry}",
                    self.t.host
                ))));
            }
            (env.report)(&self.redact(&format!("upload failed ({retry}); trying again")));
            sleep(env, Duration::from_secs(1 << tries))?;
        }
    }
}

fn sleep(env: &Env<'_>, d: Duration) -> Result<(), Stop> {
    let until = std::time::Instant::now() + d;
    while std::time::Instant::now() < until {
        if (env.cancelled)() {
            return Err(Stop::Cancelled);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// Uploads one file and gives its address and name.
pub fn upload(up: &Upload<'_>, env: &Env<'_>) -> Result<Uploaded, Stop> {
    let refuse = Stop::Refused;
    let endpoint = up.endpoint.trim().trim_end_matches('/');
    if endpoint.is_empty() {
        return Err(refuse("the endpoint is empty".into()));
    }
    let bucket = up.bucket.trim();
    if bucket.is_empty() || bucket.contains('/') {
        return Err(refuse("the bucket is a name without slashes".into()));
    }
    let (uri, host, port) = h::target(endpoint).map_err(refuse)?;
    for s in [up.access_key, up.secret_key] {
        s.check_site(&host, port).map_err(refuse)?;
    }
    let t = Target {
        scheme: uri.scheme_str().unwrap_or("https").to_owned(),
        authority: h::site(&uri).to_owned(),
        host: host.clone(),
        base: uri.path().trim_end_matches('/').to_owned(),
    };
    let payload = match h::upload_bytes(&up.file, up.strip).map_err(refuse)? {
        Some(bytes) => Payload::Bytes(bytes),
        None => {
            let len = std::fs::metadata(&up.file)
                .map_err(|e| refuse(format!("{} could not be read: {e}", up.file.display())))?
                .len();
            Payload::File(up.file.clone(), len)
        }
    };
    if payload.len() > MAX_PUT {
        return Err(refuse(format!(
            "{} is larger than 5 GB, the most one upload takes",
            up.file.display()
        )));
    }
    let base_key = object_name(&up.name, &up.file, now()).map_err(refuse)?;
    let signer = Signer {
        t: &t,
        up,
        agent: agent(),
        hidden: vec![up.access_key.clone(), up.secret_key.clone()],
    };
    (env.report)("hashing");
    let sha = payload.sha256().map_err(refuse)?;
    let mut key = base_key.clone();
    if !up.replace {
        let mut n = 1;
        while signer.exists(&key, env)? {
            n += 1;
            if n > MAX_SUFFIX {
                return Err(refuse(format!(
                    "{base_key} and {MAX_SUFFIX} numbered names are taken"
                )));
            }
            key = numbered(&base_key, n);
        }
    }
    (env.report)(&format!("uploading {key}"));
    signer.put(&key, &payload, &sha, env)?;
    let encoded = sigv4::uri_encode(&key, true);
    let address = match up.public_url.trim() {
        "" => {
            let bucket = sigv4::uri_encode(bucket, false);
            format!(
                "{}://{}{}/{bucket}/{encoded}",
                t.scheme, t.authority, t.base
            )
        }
        public => {
            let public = match h::target(public) {
                Ok((uri, ..)) => h::shown(&uri),
                Err(_) => public.to_owned(),
            };
            format!("{}/{encoded}", public.trim_end_matches('/'))
        }
    };
    Ok(Uploaded { address, key })
}

fn invalid(m: impl Into<String>) -> NodeError {
    NodeError::Invalid(m.into())
}

pub fn run_with(
    ctx: &RustCtx<'_>,
    a: &Args<'_>,
    vars: &dyn Variables,
) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let s = |name: &str| -> Result<String, NodeError> {
        Ok(a.opt_string(name)?.unwrap_or("").to_owned())
    };
    let secret = |port: &str, label: &str| -> Result<Secret, NodeError> {
        let name = h::secret_name(a, port)?
            .ok_or_else(|| invalid(format!("{label} needs a Variable's Secret")))?;
        vars::resolve_secret(vars, name).map_err(invalid)
    };
    let access_key = secret("access_key", "Access key")?;
    let secret_key = secret("secret_key", "Secret key")?;
    let file = a
        .opt_file("file")?
        .ok_or_else(|| invalid("file has no value"))?;
    let flag = |name: &str, default: bool| -> Result<bool, NodeError> {
        match a.get(name) {
            Some(_) => a.bool(name),
            None => Ok(default),
        }
    };
    let up = Upload {
        endpoint: s("endpoint")?,
        region: s("region")?,
        bucket: s("bucket")?,
        access_key: &access_key,
        secret_key: &secret_key,
        file: PathBuf::from(&file.path),
        name: s("name")?,
        public_url: s("public_url")?,
        replace: flag("replace", false)?,
        strip: flag("strip_metadata", true)?,
    };
    let report = |what: &str| ctx.report(what);
    let env = Env {
        cancelled: ctx.cancelled,
        report: &report,
        temp_dir: ctx.temp_dir,
        boundary: None,
    };
    let done = upload(&up, &env).map_err(|e| match e {
        Stop::Cancelled => NodeError::Cancelled,
        Stop::Refused(m) => invalid(m),
    })?;
    let mut o = BTreeMap::new();
    o.insert(PortName::new("address"), RValue::string(done.address));
    o.insert(
        PortName::new("key"),
        RValue::Const(ConstValue::String(done.key)),
    );
    Ok(o)
}

pub(crate) fn run(
    ctx: &RustCtx<'_>,
    a: &Args<'_>,
) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let vars = vars::installed().map_err(invalid)?;
    run_with(ctx, a, &*vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_from_the_template() {
        let f = Path::new("/out/My pic 01.png");
        // 2026-12-17 00:00:00 UTC
        let t = 1_797_465_600;
        assert_eq!(
            object_name("{date}/{filename}", f, t).unwrap(),
            "2026-12-17/My pic 01.png"
        );
        assert_eq!(object_name("", f, t).unwrap(), "2026-12-17/My pic 01.png");
        assert_eq!(
            object_name("/a//{stem}.{ext}", f, t).unwrap(),
            "a/My pic 01.png"
        );
        assert!(object_name("../{filename}", f, t).is_err());
        assert_eq!(numbered("2026-12-17/a.png", 2), "2026-12-17/a-2.png");
        assert_eq!(numbered("dir.x/noext", 3), "dir.x/noext-3");
        assert_eq!(numbered(".hidden", 2), ".hidden-2");
    }

    #[test]
    fn s3_errors_read_code_and_message() {
        let body = b"<?xml version=\"1.0\"?><Error><Code>NoSuchBucket</Code><Message>The specified bucket does not exist</Message></Error>";
        assert_eq!(
            s3_message(body),
            "NoSuchBucket: The specified bucket does not exist"
        );
    }
}
