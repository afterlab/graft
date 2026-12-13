//! Setup failures a user can act on: offline, a proxy that does not answer, a full disk, a timeout,
//! a certificate problem, a corrupted download. uv's and Graft's own error texts are read into one
//! of these kinds so the app and the CLI can say what happened and what to do next.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    Offline,
    Proxy,
    Timeout,
    DiskFull,
    Certificate,
    Checksum,
    Conflict,
    Other,
}

impl FailureKind {
    /// Network trouble that may pass: the setup retries these by itself before it gives up.
    pub fn is_transient(self) -> bool {
        matches!(self, Self::Offline | Self::Proxy | Self::Timeout)
    }
}

/// A failed setup step, worded for the user.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SetupFailure {
    pub kind: FailureKind,
    /// One line: what went wrong.
    pub title: String,
    /// What to do about it.
    pub hint: String,
    /// The underlying error (the last lines uv printed, the I/O error).
    pub detail: String,
}

impl fmt::Display for SetupFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}. {}", self.title, self.hint)?;
        if !self.detail.is_empty() {
            write!(f, "\n{}", self.detail)?;
        }
        Ok(())
    }
}

impl std::error::Error for SetupFailure {}

/// The proxy downloads go through, from the variables uv and Graft both honour.
pub(crate) fn proxy_in_use() -> Option<(String, String)> {
    [
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ]
    .iter()
    .find_map(|name| {
        std::env::var(name)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| (name.to_string(), v))
    })
}

const DISK: [&str; 6] = [
    "no space left on device",
    "os error 28",
    "os error 112",
    "disk full",
    "not enough space",
    "there is not enough space",
];
const CERT: [&str; 5] = [
    "certificate",
    "unknownissuer",
    "invalid peer certificate",
    "tls handshake",
    "ssl error",
];
const TIMEOUT: [&str; 4] = [
    "timed out",
    "timeout",
    "deadline has elapsed",
    "os error 110",
];
const OFFLINE: [&str; 14] = [
    "dns error",
    "failed to lookup address",
    "name or service not known",
    "temporary failure in name resolution",
    "no such host",
    "network is unreachable",
    "connection refused",
    "no route to host",
    "connection reset",
    "connection aborted",
    "broken pipe",
    "error sending request",
    "client error (connect)",
    "peer disconnected",
];

/// The error part of a uv output tail: from its first `error` line on (the lines before it are
/// ordinary progress, whose package names must not be read as the cause).
pub(crate) fn error_part(tail: &str) -> &str {
    let mut offset = 0;
    for line in tail.split_inclusive('\n') {
        let l = line.trim_start().to_ascii_lowercase();
        if l.starts_with("error") || l.starts_with("×") || l.starts_with("caused by") {
            return &tail[offset..];
        }
        offset += line.len();
    }
    tail
}

/// Reads an error text into a kind. A connection failure while a proxy is configured is the proxy's.
pub fn classify(text: &str) -> FailureKind {
    let t = text.to_ascii_lowercase();
    let any = |words: &[&str]| words.iter().any(|w| t.contains(w));
    if any(&DISK) {
        FailureKind::DiskFull
    } else if t.contains("proxy") || t.contains(" 407") || t.contains("tunnel") {
        FailureKind::Proxy
    } else if any(&CERT) {
        FailureKind::Certificate
    } else if any(&OFFLINE)
        || any(&TIMEOUT)
        || t.contains("failed to fetch")
        || t.contains("failed to download")
    {
        if proxy_in_use().is_some() {
            FailureKind::Proxy
        } else if any(&TIMEOUT) {
            FailureKind::Timeout
        } else {
            FailureKind::Offline
        }
    } else if t.contains("checksum") || t.contains("hash mismatch") {
        FailureKind::Checksum
    } else if t.contains("no solution found") {
        FailureKind::Conflict
    } else {
        FailureKind::Other
    }
}

/// The user-facing words for a failure of `kind`; `data_dir` is where the disk space is needed.
pub fn failure(
    kind: FailureKind,
    detail: impl Into<String>,
    data_dir: &std::path::Path,
) -> SetupFailure {
    let kept = "What was already downloaded is kept, so a retry continues from there.";
    let (title, hint) = match kind {
        FailureKind::Offline => ("No internet connection".to_string(), format!("Graft could not reach the download servers. Check the connection, then retry. {kept}")),
        FailureKind::Proxy => {
            let via = proxy_in_use().map_or_else(|| "the configured proxy".to_string(), |(name, value)| format!("the proxy {value} (from {name})"));
            ("The proxy did not answer".to_string(), format!("Downloads go through {via}. Check that it is running and its address is right, or unset the variable, then retry. {kept}"))
        }
        FailureKind::Timeout => ("The download timed out".to_string(), format!("The server stopped answering. Check the connection, then retry. {kept}")),
        FailureKind::DiskFull => ("Not enough disk space".to_string(), format!("Free up space on the drive that holds {}, then retry.", data_dir.display())),
        FailureKind::Certificate => (
            "A secure connection could not be made".to_string(),
            "A firewall or proxy may be inspecting HTTPS. Ask for its certificate, or set UV_NATIVE_TLS=1 so the system certificates are used, then retry.".to_string(),
        ),
        FailureKind::Checksum => ("A download was corrupted".to_string(), "The file did not match its expected checksum and was deleted. Retry downloads it again.".to_string()),
        FailureKind::Conflict => ("Plugin dependencies conflict".to_string(), "Two plugins need versions of a package that cannot be installed together. Update or remove one of them.".to_string()),
        FailureKind::Other => ("Setup failed".to_string(), "See the details below. A retry runs the failed step again.".to_string()),
    };
    SetupFailure {
        kind,
        title,
        hint,
        detail: detail.into(),
    }
}
