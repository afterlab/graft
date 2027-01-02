//! HTTP request: one request per file to any web API, with a sign-in from a Secret.
//!
//! Before anything is sent the address is read, every secret is checked against its "Only send to" sites and
//! the body is built, so a refusal never reaches the network. Redirects are not followed. A request is sent
//! again only when no connection was made or the server answered 429 (after the wait it asks for); never after
//! a timeout, since the server may have taken it (Isekai Core, for one, has no duplicate protection).

use crate::form::{self, Field};
use crate::vars::{self, Secret, Variables};
use crate::{mime, strip};
use graft_std::{Args, NodeError, RValue, RustCtx};
use graft_types::{ConstValue, FileRef, PortName};
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
use ureq::http;

/// Waits for 429 answers, at most this many.
const BUSY_RETRIES: u32 = 3;
/// A wait longer than this is not waited for: the 429 is the answer.
const LONGEST_WAIT: Duration = Duration::from_secs(15 * 60);
/// Without Retry-After.
const DEFAULT_WAIT: Duration = Duration::from_secs(30);
/// Attempts after a connection that could not be made.
const CONNECT_RETRIES: u32 = 2;
/// Answers up to this size are read.
const ANSWER_LIMIT: u64 = 256 << 20;
/// A form whose file is larger than this is assembled in a temporary file rather than in memory.
const IN_MEMORY: u64 = 64 << 20;

pub enum Auth<'a> {
    None,
    Bearer(&'a Secret),
    Header(String, &'a Secret),
    Basic(String, &'a Secret),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Form,
    Json,
    Text,
    None,
}

pub struct Request<'a> {
    pub method: String,
    pub url: String,
    pub auth: Auth<'a>,
    pub file: Option<PathBuf>,
    pub file_field: String,
    pub fields: Vec<Field>,
    pub body: BodyKind,
    pub template: String,
    pub headers: Vec<(String, String)>,
    pub timeout: Duration,
    pub strip: bool,
}

/// What a node gives a request: cancellation, the activity line, the session folder.
pub struct Env<'a> {
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    pub report: &'a (dyn Fn(&str) + Sync),
    pub temp_dir: Option<&'a Path>,
    /// A fixed multipart boundary (tests); otherwise a fresh one.
    pub boundary: Option<String>,
}

#[derive(Debug)]
pub struct Answer {
    pub status: u16,
    pub reason: String,
    pub content_type: String,
    pub location: Option<String>,
    pub body: Vec<u8>,
}

#[derive(Debug)]
pub enum Outcome {
    Answer(Answer),
    /// No answer: the connection failed or the time ran out.
    Failed(String),
}

#[derive(Debug)]
pub enum Stop {
    /// Refused before anything was sent.
    Refused(String),
    Cancelled,
}

/// The address and the path joined by one slash.
pub fn join_url(address: &str, path: &str) -> Result<String, String> {
    let address = address.trim();
    let path = path.trim();
    if address.is_empty() {
        return Err("the address is empty".to_owned());
    }
    Ok(if path.is_empty() {
        address.to_owned()
    } else {
        format!(
            "{}/{}",
            address.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    })
}

/// Scheme, host and port of an address; only http and https.
pub fn target(url: &str) -> Result<(http::Uri, String, Option<u16>), String> {
    let uri: http::Uri = url
        .parse()
        .map_err(|_| format!("{} is not a web address", bare(url)))?;
    match uri.scheme_str() {
        Some("http") | Some("https") => {}
        _ => {
            return Err(format!(
                "{} is not an http:// or https:// address",
                bare(url)
            ));
        }
    }
    let host = uri
        .host()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| format!("{} has no host", bare(url)))?
        .to_owned();
    let port = uri.port_u16();
    Ok((uri, host, port))
}

/// An address as messages name it: without a user, a password, a query or a fragment. For any text, also one that is no
/// address: everything up to the last `@` goes.
fn bare(url: &str) -> String {
    let url = url.split(['?', '#']).next().unwrap_or_default();
    let (scheme, rest) = match url.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, url),
    };
    let rest = rest.rsplit('@').next().unwrap_or_default();
    match scheme {
        Some(scheme) => format!("{scheme}://{rest}"),
        None => rest.to_owned(),
    }
}

/// Host and port, without a user and a password.
pub(crate) fn site(uri: &http::Uri) -> &str {
    let authority = uri.authority().map(|a| a.as_str()).unwrap_or_default();
    authority.rsplit('@').next().unwrap_or_default()
}

/// The host, port and path of an address: for messages, and for whom it is handed on to.
pub(crate) fn shown(uri: &http::Uri) -> String {
    format!(
        "{}://{}{}",
        uri.scheme_str().unwrap_or("https"),
        site(uri),
        uri.path()
    )
}

/// The bytes a file is sent with: a copy without metadata when asked and it is a picture.
pub fn upload_bytes(path: &Path, strip_metadata: bool) -> Result<Option<Vec<u8>>, String> {
    if !strip_metadata {
        return Ok(None);
    }
    let mut head = [0u8; 12];
    let n = {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| file_err(path, e))?;
        f.read(&mut head).map_err(|e| file_err(path, e))?
    };
    if strip::sniff(&head[..n]).is_none() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|e| file_err(path, e))?;
    strip::strip(&bytes).transpose()
}

fn file_err(path: &Path, e: std::io::Error) -> String {
    format!("{} could not be read: {e}", path.display())
}

enum Body {
    Empty,
    Bytes(Vec<u8>),
    File(PathBuf),
}

/// A temporary file removed when dropped.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn build_body(
    req: &Request<'_>,
    env: &Env<'_>,
) -> Result<(Body, Option<String>, Option<TempFile>), String> {
    if req.file.is_some() && req.body != BodyKind::Form {
        return Err("a file is sent in a form body: set Body to form".to_owned());
    }
    Ok(match req.body {
        BodyKind::None => (Body::Empty, None, None),
        BodyKind::Json => (
            Body::Bytes(form::json_body(&req.template, &req.fields)?),
            Some("application/json".to_owned()),
            None,
        ),
        BodyKind::Text => (
            Body::Bytes(form::fill_template(&req.template, &req.fields, false).into_bytes()),
            Some("text/plain; charset=utf-8".to_owned()),
            None,
        ),
        BodyKind::Form => {
            let boundary = env.boundary.clone().unwrap_or_else(form::boundary);
            let content_type = format!("multipart/form-data; boundary={boundary}");
            let Some(path) = &req.file else {
                let m = form::multipart(&boundary, &req.fields, None);
                return Ok((Body::Bytes(m.head), Some(content_type), None));
            };
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "file".to_owned());
            let part = form::FormFile {
                field: &req.file_field,
                filename: &name,
                content_type: mime::of_path(path),
            };
            let m = form::multipart(&boundary, &req.fields, Some(&part));
            let stripped = upload_bytes(path, req.strip)?;
            let size = match &stripped {
                Some(b) => b.len() as u64,
                None => std::fs::metadata(path)
                    .map_err(|e| file_err(path, e))?
                    .len(),
            };
            if stripped.is_some() || size <= IN_MEMORY {
                let data = match stripped {
                    Some(b) => b,
                    None => std::fs::read(path).map_err(|e| file_err(path, e))?,
                };
                let mut all = m.head;
                all.extend_from_slice(&data);
                all.extend_from_slice(&m.tail);
                (Body::Bytes(all), Some(content_type), None)
            } else {
                // A large file: the form goes through a temporary file, so its length is known and the
                // file is never read into memory whole.
                let dir = env
                    .temp_dir
                    .map(Path::to_path_buf)
                    .unwrap_or_else(std::env::temp_dir);
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let tmp = TempFile(dir.join(format!("form-{boundary}.part")));
                let mut out = std::fs::File::create(&tmp.0).map_err(|e| e.to_string())?;
                out.write_all(&m.head).map_err(|e| e.to_string())?;
                let mut src = std::fs::File::open(path).map_err(|e| file_err(path, e))?;
                std::io::copy(&mut src, &mut out).map_err(|e| file_err(path, e))?;
                out.write_all(&m.tail).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                (Body::File(tmp.0.clone()), Some(content_type), Some(tmp))
            }
        }
    })
}

/// Splits "Name: value" lines; the headers HTTP itself sets are refused.
pub fn parse_headers(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| format!("the header line {line:?} has no colon (Name: value)"))?;
        let name = name.trim();
        if ["host", "content-length", "transfer-encoding", "connection"]
            .contains(&name.to_ascii_lowercase().as_str())
        {
            return Err(format!("the {name} header is set by Graft"));
        }
        out.push((name.to_owned(), value.trim().to_owned()));
    }
    Ok(out)
}

fn secrets<'a>(auth: &Auth<'a>) -> Vec<&'a Secret> {
    match auth {
        Auth::None => Vec::new(),
        Auth::Bearer(s) | Auth::Header(_, s) | Auth::Basic(_, s) => vec![*s],
    }
}

/// Every secret value this request carries, for redaction: the secret itself and, for basic sign-in, the
/// `user:password` pair in Base64.
fn redactions(auth: &Auth<'_>) -> Vec<Secret> {
    let mut out: Vec<Secret> = secrets(auth).into_iter().cloned().collect();
    if let Auth::Basic(user, s) = auth {
        out.push(Secret::internal(&s.name, &format!("{user}:{}", s.value())));
    }
    out
}

pub(crate) fn redact_all(text: &str, secrets: &[Secret]) -> String {
    vars::redact(text, &secrets.iter().collect::<Vec<_>>())
}

fn sleep(env: &Env<'_>, d: Duration) -> Result<(), Stop> {
    let until = std::time::Instant::now() + d;
    while std::time::Instant::now() < until {
        if (env.cancelled)() {
            return Err(Stop::Cancelled);
        }
        std::thread::sleep(Duration::from_millis(50).min(until - std::time::Instant::now()));
    }
    Ok(())
}

fn retry_after(h: &http::HeaderMap) -> Duration {
    h.get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_WAIT, Duration::from_secs)
}

/// True when the request never left: no address found, the connection refused or unreachable.
fn nothing_sent(e: &ureq::Error) -> bool {
    use std::io::ErrorKind as K;
    match e {
        ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(io) => matches!(
            io.kind(),
            K::ConnectionRefused | K::AddrNotAvailable | K::NetworkUnreachable | K::HostUnreachable
        ),
        _ => false,
    }
}

fn transport_message(e: &ureq::Error, target: &str, timeout: Duration) -> String {
    match e {
        ureq::Error::Timeout(_) => format!(
            "{target} did not answer within {} s; it is not sent again, since the server may have received it",
            timeout.as_secs()
        ),
        ureq::Error::HostNotFound => format!("{target}: the host was not found"),
        e if nothing_sent(e) => format!("could not connect to {target}: {e}"),
        e => format!("{target}: {e}"),
    }
}

pub fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .timeout_global(Some(timeout))
        .user_agent(concat!("graft/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// Sends one request (and again only as the rules above allow).
pub fn send(req: &Request<'_>, env: &Env<'_>) -> Result<Outcome, Stop> {
    let refuse = Stop::Refused;
    let method: http::Method = match req.method.to_ascii_uppercase().as_str() {
        m @ ("GET" | "POST" | "PUT" | "PATCH" | "DELETE") => {
            m.parse().map_err(|_| refuse("bad method".into()))?
        }
        other => {
            return Err(refuse(format!(
                "{other} is not one of GET, POST, PUT, PATCH, DELETE"
            )));
        }
    };
    let (uri, host, port) = target(&req.url).map_err(refuse)?;
    for s in secrets(&req.auth) {
        s.check_site(&host, port).map_err(refuse)?;
    }
    let (body, content_type, _temp) = build_body(req, env).map_err(refuse)?;
    let mut headers: Vec<(String, String)> = req.headers.clone();
    match &req.auth {
        Auth::None => {}
        Auth::Bearer(s) => headers.push(("Authorization".into(), format!("Bearer {}", s.value()))),
        Auth::Header(name, s) => {
            let name = name.trim();
            if name.is_empty() {
                return Err(refuse(
                    "sign-in header needs a Header name (X-API-Key)".into(),
                ));
            }
            headers.push((name.to_owned(), s.value().to_owned()))
        }
        Auth::Basic(user, s) => headers.push((
            "Authorization".into(),
            format!(
                "Basic {}",
                crate::base64(format!("{user}:{}", s.value()).as_bytes())
            ),
        )),
    }
    if let Some(ct) = &content_type
        && !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
    {
        headers.push(("Content-Type".into(), ct.clone()));
    }
    let hidden = redactions(&req.auth);
    let label = format!("{method} {}", shown(&uri));
    let agent = agent(req.timeout);
    let (mut busy, mut tries) = (0, 0);
    loop {
        if (env.cancelled)() {
            return Err(Stop::Cancelled);
        }
        let mut b = http::Request::builder()
            .method(method.clone())
            .uri(uri.clone());
        for (k, v) in &headers {
            b = b.header(k.as_str(), v.as_str());
        }
        let sent = match &body {
            Body::Empty => b
                .body(ureq::SendBody::none())
                .map_err(|e| {
                    refuse(redact_all(
                        &format!("the request could not be made: {e}"),
                        &hidden,
                    ))
                })
                .map(|r| agent.run(r)),
            Body::Bytes(bytes) => b
                .body(bytes.as_slice())
                .map_err(|e| {
                    refuse(redact_all(
                        &format!("the request could not be made: {e}"),
                        &hidden,
                    ))
                })
                .map(|r| agent.run(r)),
            Body::File(path) => {
                let f = std::fs::File::open(path).map_err(|e| refuse(e.to_string()))?;
                b.body(f)
                    .map_err(|e| {
                        refuse(redact_all(
                            &format!("the request could not be made: {e}"),
                            &hidden,
                        ))
                    })
                    .map(|r| agent.run(r))
            }
        }?;
        match sent {
            Ok(resp) => {
                let status = resp.status();
                if status.as_u16() == 429 && busy < BUSY_RETRIES {
                    let wait = retry_after(resp.headers());
                    if wait <= LONGEST_WAIT {
                        busy += 1;
                        (env.report)(&format!(
                            "waiting {} s: the server asked to slow down (429), try {} of {BUSY_RETRIES}",
                            wait.as_secs(),
                            busy + 1
                        ));
                        sleep(env, wait)?;
                        continue;
                    }
                }
                let header = |name: &str| {
                    resp.headers()
                        .get(name)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned)
                };
                let content_type = header("content-type").unwrap_or_default();
                let location = header("location");
                let reason = status.canonical_reason().unwrap_or_default().to_owned();
                let body = resp
                    .into_body()
                    .with_config()
                    .limit(ANSWER_LIMIT)
                    .read_to_vec();
                return Ok(match body {
                    Ok(body) => Outcome::Answer(Answer {
                        status: status.as_u16(),
                        reason,
                        content_type,
                        location,
                        body,
                    }),
                    Err(e) => Outcome::Failed(redact_all(
                        &format!(
                            "{label} answered {status}, but the answer could not be read: {e}"
                        ),
                        &hidden,
                    )),
                });
            }
            Err(e) if nothing_sent(&e) && tries < CONNECT_RETRIES => {
                tries += 1;
                let wait = Duration::from_secs(1 << tries);
                (env.report)(&format!(
                    "no connection to {host}; trying again in {} s",
                    wait.as_secs()
                ));
                sleep(env, wait)?;
            }
            Err(e) => {
                return Ok(Outcome::Failed(redact_all(
                    &transport_message(&e, &label, req.timeout),
                    &hidden,
                )));
            }
        }
    }
}

/// The server's own message: `error`, `message` or `detail` of a JSON answer, else the start of its text.
pub fn server_message(a: &Answer) -> String {
    let text = String::from_utf8_lossy(&a.body);
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
        for key in ["error", "message", "detail", "msg"] {
            match v.get(key) {
                Some(serde_json::Value::String(s)) if !s.is_empty() => return s.clone(),
                Some(o @ serde_json::Value::Object(_)) => {
                    if let Some(m) = o.get("message").and_then(|m| m.as_str()) {
                        return m.to_owned();
                    }
                }
                _ => {}
            }
        }
    }
    let t = text.trim();
    if t.is_empty() || !mime::is_text(&a.content_type) && !a.content_type.is_empty() {
        return a.reason.clone();
    }
    let mut cut: String = t.chars().take(300).collect();
    if cut.len() < t.len() {
        cut.push('…');
    }
    cut
}

/// What the node gives for an answer or a failure.
pub struct Response {
    pub ok: bool,
    pub status: i64,
    pub text: String,
    pub file: Option<PathBuf>,
}

/// Sends and turns the outcome into outputs; `Err` when the run must stop (`stop` on error, a refusal).
pub fn perform(
    req: &Request<'_>,
    env: &Env<'_>,
    stop_on_error: bool,
) -> Result<Response, NodeError> {
    let hidden = redactions(&req.auth);
    let outcome = match send(req, env) {
        Ok(o) => o,
        Err(Stop::Cancelled) => return Err(NodeError::Cancelled),
        Err(Stop::Refused(m)) => return Err(NodeError::Invalid(redact_all(&m, &hidden))),
    };
    let label = target(&req.url)
        .map(|(u, ..)| format!("{} {}", req.method.to_ascii_uppercase(), shown(&u)))
        .unwrap_or_default();
    match outcome {
        Outcome::Failed(m) => {
            if stop_on_error {
                return Err(NodeError::Invalid(m));
            }
            Ok(Response {
                ok: false,
                status: 0,
                text: m,
                file: None,
            })
        }
        Outcome::Answer(a) => {
            let ok = (200..300).contains(&a.status);
            let text = if mime::is_text(&a.content_type)
                || (a.content_type.is_empty() && std::str::from_utf8(&a.body).is_ok())
            {
                redact_all(&String::from_utf8_lossy(&a.body), &hidden)
            } else {
                String::new()
            };
            if !ok && stop_on_error {
                let why = if (300..400).contains(&a.status) {
                    format!(
                        "a redirect to {}, which Graft does not follow",
                        a.location.as_deref().map_or("another address".into(), bare)
                    )
                } else {
                    server_message(&a)
                };
                return Err(NodeError::Invalid(redact_all(
                    &format!("{label} answered {} {}: {why}", a.status, a.reason),
                    &hidden,
                )));
            }
            let file = match (env.temp_dir, a.body.is_empty()) {
                (Some(dir), false) => {
                    use sha2::{Digest, Sha256};
                    // A text answer is saved with its secrets taken out, like the text output.
                    let data = if text.is_empty() {
                        a.body
                    } else {
                        text.clone().into_bytes()
                    };
                    let sha = crate::sigv4::hex(&Sha256::digest(&data));
                    std::fs::create_dir_all(dir)?;
                    let path = dir.join(format!(
                        "answer-{}.{}",
                        &sha[..16],
                        mime::extension(&a.content_type)
                    ));
                    if !path.is_file() {
                        graft_types::fs_util::write_atomic(&path, &data)?;
                    }
                    Some(path)
                }
                _ => None,
            };
            Ok(Response {
                ok,
                status: i64::from(a.status),
                text,
                file,
            })
        }
    }
}

fn invalid(m: impl Into<String>) -> NodeError {
    NodeError::Invalid(m.into())
}

/// The name a Secret socket carries.
pub(crate) fn secret_name<'a>(a: &'a Args<'_>, port: &str) -> Result<Option<&'a str>, NodeError> {
    match a.get(port) {
        None => Ok(None),
        Some(RValue::Const(ConstValue::String(name))) => Ok(Some(name.as_str())),
        Some(_) => Err(invalid(format!("{port} takes a Variable's Secret"))),
    }
}

pub(crate) fn outputs(r: Response) -> BTreeMap<PortName, RValue> {
    let mut o = BTreeMap::new();
    o.insert(PortName::new("ok"), RValue::Const(ConstValue::Bool(r.ok)));
    o.insert(
        PortName::new("status"),
        RValue::Const(ConstValue::Int(r.status)),
    );
    o.insert(PortName::new("text"), RValue::string(r.text));
    o.insert(
        PortName::new("file"),
        RValue::Const(match r.file {
            Some(p) => ConstValue::File(FileRef {
                path: p.to_string_lossy().into_owned(),
                sha256: None,
            }),
            None => ConstValue::Null,
        }),
    );
    o
}

/// The node, with the variables given (the registered node uses the app's).
pub fn run_with(
    ctx: &RustCtx<'_>,
    a: &Args<'_>,
    vars: &dyn Variables,
    boundary: Option<String>,
) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let s = |name: &str| -> Result<String, NodeError> {
        Ok(a.opt_string(name)?.unwrap_or("").to_owned())
    };
    let url = join_url(&s("url")?, &s("path")?).map_err(invalid)?;
    let key = match secret_name(a, "key")? {
        Some(name) => Some(vars::resolve_secret(vars, name).map_err(invalid)?),
        None => None,
    };
    let auth_kind = s("auth")?;
    let auth = match (auth_kind.as_str(), &key) {
        ("none" | "", None) => Auth::None,
        ("none" | "", Some(k)) => {
            return Err(invalid(format!(
                "{} is wired to Key, but Sign-in is none: choose bearer, header or basic",
                k.name
            )));
        }
        (kind, None) => {
            return Err(invalid(format!(
                "sign-in {kind} needs a Key: wire a Variable's Secret"
            )));
        }
        ("bearer", Some(k)) => Auth::Bearer(k),
        ("header", Some(k)) => Auth::Header(s("auth_header")?, k),
        ("basic", Some(k)) => Auth::Basic(s("user")?, k),
        (other, _) => {
            return Err(invalid(format!(
                "{other} is not a sign-in (none, bearer, header, basic)"
            )));
        }
    };
    let wired: Vec<(u32, String)> = a
        .variadic("values")
        .into_iter()
        .map(|(i, v)| match v {
            RValue::Const(ConstValue::String(s)) => Ok((i, s.clone())),
            _ => Err(invalid(format!("value {i} must be text"))),
        })
        .collect::<Result<_, _>>()?;
    let wired: Vec<(u32, &str)> = wired.iter().map(|(i, s)| (*i, s.as_str())).collect();
    let fields = form::fields(&s("fields")?, &wired).map_err(invalid)?;
    let body = match s("body")?.as_str() {
        "form" | "" => BodyKind::Form,
        "json" => BodyKind::Json,
        "text" => BodyKind::Text,
        "none" => BodyKind::None,
        other => {
            return Err(invalid(format!(
                "{other} is not a body (form, json, text, none)"
            )));
        }
    };
    let timeout = match a.get("timeout") {
        Some(_) => a.int("timeout")?.clamp(1, 3600) as u64,
        None => 60,
    };
    let strip_metadata = match a.get("strip_metadata") {
        Some(_) => a.bool("strip_metadata")?,
        None => true,
    };
    let stop = match s("on_error")?.as_str() {
        "stop" | "" => true,
        "continue" => false,
        other => {
            return Err(invalid(format!(
                "{other} is not an error choice (stop, continue)"
            )));
        }
    };
    let file_field = s("file_field")?;
    let req = Request {
        method: match s("method")? {
            m if m.is_empty() => "POST".to_owned(),
            m => m,
        },
        url,
        auth,
        file: a.opt_file("file")?.map(|f| PathBuf::from(&f.path)),
        file_field: if file_field.trim().is_empty() {
            "file".to_owned()
        } else {
            file_field
        },
        fields,
        body,
        template: s("template")?,
        headers: parse_headers(&s("headers")?).map_err(invalid)?,
        timeout: Duration::from_secs(timeout),
        strip: strip_metadata,
    };
    let report = |what: &str| ctx.report(what);
    let env = Env {
        cancelled: ctx.cancelled,
        report: &report,
        temp_dir: ctx.temp_dir,
        boundary,
    };
    perform(&req, &env, stop).map(outputs)
}

pub(crate) fn run(
    ctx: &RustCtx<'_>,
    a: &Args<'_>,
) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let vars = vars::installed().map_err(invalid)?;
    run_with(ctx, a, &*vars, None)
}
