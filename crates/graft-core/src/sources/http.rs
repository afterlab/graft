//! The small JSON and HEAD requests a lookup makes, on Graft's download agent (timeouts, proxy from the
//! environment, no status-as-error). A key or token is attached only for its own host.

use graft_registry::download::{DownloadError, ErrorKind, agent};

/// Who a request may carry a secret for.
pub(super) enum Bearer<'a> {
    None,
    /// Sent only when the URL's host is huggingface.co (or a subdomain).
    HuggingFace(Option<&'a str>),
    /// Sent only when the URL's host is civitai.com (or a subdomain).
    Civitai(Option<&'a str>),
}

pub(super) fn host_of(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    rest.split(['/', '?', '#', ':'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn is_host(url: &str, domain: &str) -> bool {
    url.starts_with("https://") && {
        let h = host_of(url);
        h == domain || h.ends_with(&format!(".{domain}"))
    }
}

fn header(url: &str, bearer: &Bearer<'_>) -> Option<String> {
    match bearer {
        Bearer::HuggingFace(Some(t)) if is_host(url, "huggingface.co") => {
            Some(format!("Bearer {t}"))
        }
        Bearer::Civitai(Some(k)) if is_host(url, "civitai.com") => Some(format!("Bearer {k}")),
        _ => None,
    }
}

/// The query part dropped: presigned and keyed links never reach an error text.
pub(super) fn clean(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}

fn network_error(url: &str, e: impl std::fmt::Display) -> DownloadError {
    let text = e.to_string();
    let lower = text.to_ascii_lowercase();
    let kind = if lower.contains("dns") || lower.contains("resolve") || lower.contains("lookup") {
        ErrorKind::Offline
    } else if lower.contains("proxy") {
        ErrorKind::Proxy
    } else if lower.contains("certificate") || lower.contains("tls") {
        ErrorKind::Tls
    } else {
        ErrorKind::Network
    };
    DownloadError::new(kind, format!("{}: {text}", clean(url)))
}

/// HTTP status and body of a GET (at most a few MB: listings and model cards).
pub(super) fn get_text(url: &str, bearer: &Bearer<'_>) -> Result<(u16, String), DownloadError> {
    let mut req = agent().get(url);
    if let Some(h) = header(url, bearer) {
        req = req.header("Authorization", h);
    }
    let resp = req.call().map_err(|e| network_error(url, e))?;
    let status = resp.status().as_u16();
    let text = resp
        .into_body()
        .read_to_string()
        .map_err(|e| network_error(url, e))?;
    Ok((status, text))
}

/// A GET that must answer 200 with JSON.
pub(super) fn get_json(url: &str, bearer: &Bearer<'_>) -> Result<serde_json::Value, DownloadError> {
    let (status, text) = get_text(url, bearer)?;
    if status != 200 {
        return Err(status_error(url, status));
    }
    serde_json::from_str(&text).map_err(|e| {
        DownloadError::new(
            ErrorKind::Other,
            format!("{} did not answer with JSON: {e}", clean(url)),
        )
    })
}

/// What a HEAD request says about a file: its size and the name the server suggests.
pub(super) struct Head {
    pub status: u16,
    pub size: Option<u64>,
    pub file_name: Option<String>,
}

pub(super) fn head(url: &str, bearer: &Bearer<'_>) -> Result<Head, DownloadError> {
    let mut req = agent().head(url);
    if let Some(h) = header(url, bearer) {
        req = req.header("Authorization", h);
    }
    let resp = req.call().map_err(|e| network_error(url, e))?;
    let status = resp.status().as_u16();
    let headers = resp.headers();
    let size = headers
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse().ok());
    let file_name = headers
        .get("content-disposition")
        .and_then(|v| v.to_str().ok())
        .and_then(disposition_name);
    Ok(Head {
        status,
        size,
        file_name,
    })
}

/// `attachment; filename="x.safetensors"` (or `filename*=UTF-8''x.safetensors`).
fn disposition_name(v: &str) -> Option<String> {
    for part in v.split(';').map(str::trim) {
        if let Some(n) = part.strip_prefix("filename*=") {
            let n = n.rsplit("''").next().unwrap_or(n);
            return Some(percent_decode(n.trim_matches('"')));
        }
    }
    for part in v.split(';').map(str::trim) {
        if let Some(n) = part.strip_prefix("filename=") {
            return Some(n.trim_matches('"').to_owned());
        }
    }
    None
}

pub(super) fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(hex) = b.get(i + 1..i + 3)
            && let Ok(v) = u8::from_str_radix(&String::from_utf8_lossy(hex), 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A sentence for a status a lookup did not expect.
pub(super) fn status_error(url: &str, status: u16) -> DownloadError {
    let (kind, why) = match status {
        401 | 403 => (
            ErrorKind::Unauthorized,
            "the source wants you signed in for this (a token or an API key)",
        ),
        404 => (
            ErrorKind::NotFound,
            "not found (check the name, the version or the link)",
        ),
        429 => (
            ErrorKind::Network,
            "too many requests; wait a minute and retry",
        ),
        500..=599 => (ErrorKind::Network, "the server had a problem; retry later"),
        _ => (ErrorKind::Other, "unexpected answer"),
    };
    DownloadError::new(kind, format!("{}: HTTP {status}: {why}", clean(url)))
}
