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
    /// A download that started and then dropped, or a server error answer (HTTP 5xx, 429).
    Interrupted,
    DiskFull,
    Certificate,
    Checksum,
    Conflict,
    Other,
}

impl FailureKind {
    /// Network trouble that may pass: the setup retries these by itself before it gives up.
    pub fn is_transient(self) -> bool {
        matches!(
            self,
            Self::Offline | Self::Proxy | Self::Timeout | Self::Interrupted
        )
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

impl SetupFailure {
    /// The cause in one line, for the dialog, the step row and the log: see [`reason`].
    pub fn reason(&self) -> String {
        // uv explains it in many steps, of which no single one says what happened.
        if self
            .detail
            .to_ascii_lowercase()
            .contains("no solution found")
        {
            return NO_VERSIONS.into();
        }
        reason(&self.detail)
    }

    /// The title with the cause after it ("Setup failed: ... (uv sync --frozen, exit status: 2)").
    pub fn headline(&self) -> String {
        match self.reason() {
            r if r.is_empty() => self.title.clone(),
            r => format!("{}: {r}", self.title),
        }
    }
}

const REASON_CHARS: usize = 300;
const NO_VERSIONS: &str = "There is no set of versions that suits all plugins and the PyTorch build of this computer. Nothing is wrong with the computer.";

/// The cause of a failure in one line, read from its detail (a uv output tail or an I/O error):
/// the root cause uv reported (its last `Caused by:` line, else its first error line, else the
/// last line), the HTTP status when the text has one, and the uv step with its exit code. Empty
/// for an empty detail.
pub fn reason(detail: &str) -> String {
    let lines: Vec<&str> = error_part(detail)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let lower = |l: &str| l.to_ascii_lowercase();
    let cause = lines
        .iter()
        .rev()
        .find(|l| lower(l).starts_with("caused by:"))
        .map(|l| l["caused by:".len()..].trim())
        .or_else(|| {
            lines
                .iter()
                .find(|l| lower(l).starts_with("error") || l.starts_with('×'))
                .map(|l| {
                    l.trim_start_matches('×')
                        .trim_start_matches(|c: char| c.is_ascii_alphabetic())
                        .trim_start_matches(':')
                        .trim()
                })
        })
        .or_else(|| lines.last().copied())
        .unwrap_or("");
    let mut out = cause.to_string();
    if let Some(code) = http_status(detail).filter(|c| !out.contains(c.as_str())) {
        out = format!("{out} (HTTP {code})");
    }
    if let Some((cmd, status)) = uv_step(detail) {
        out = if out.is_empty() {
            format!("{cmd} failed ({status})")
        } else {
            format!("{out} ({cmd}, {status})")
        };
    }
    match out.char_indices().nth(REASON_CHARS) {
        Some((cut, _)) => format!("{}…", &out[..cut]),
        None => out,
    }
}

/// An HTTP error status (4xx or 5xx) the text names: "(503 Service Unavailable)", "status: 502",
/// "status code 429", "HTTP 500".
fn http_status(text: &str) -> Option<String> {
    let t = text.to_ascii_lowercase();
    let b = t.as_bytes();
    (0..b.len().saturating_sub(2)).find_map(|i| {
        let digits = &b[i..i + 3];
        let next = b.get(i + 3).copied().unwrap_or(b' ');
        if !(digits.iter().all(u8::is_ascii_digit) && (digits[0] == b'4' || digits[0] == b'5'))
            || next.is_ascii_digit()
            || (i > 0 && b[i - 1].is_ascii_digit())
        {
            return None;
        }
        let before = t[..i].trim_end_matches([' ', ':', '=']);
        let named = (before.ends_with('(') && next == b' ')
            || ["status", "status code", "http"]
                .iter()
                .any(|w| before.ends_with(w));
        named.then(|| t[i..i + 3].to_string())
    })
}

/// The uv step and its exit status from a uv failure's first line ("uv sync --frozen failed (exit
/// status: 2):").
fn uv_step(text: &str) -> Option<(String, String)> {
    let line = text.lines().find(|l| l.trim_start().starts_with("uv "))?;
    let (cmd, rest) = line.trim().split_once(" failed (")?;
    let status = rest.split_once(')')?.0;
    Some((cmd.to_string(), status.to_string()))
}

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
/// A transfer that started and broke off, or a server that answered with an error.
const INTERRUPTED: [&str; 17] = [
    "error decoding response body",
    "request or response body error",
    "error reading a body from connection",
    "unexpected eof",
    "unexpected end of file",
    "incomplete message",
    "connection closed before message completed",
    "end of file before message length reached",
    "stream closed",
    "http status server error",
    "500 internal server error",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway",
    "429 too many requests",
    "too many requests",
    "failed to read from stream",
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
    } else if any(&INTERRUPTED) {
        FailureKind::Interrupted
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
        FailureKind::Interrupted => (
            "A download was interrupted".to_string(),
            format!("The connection dropped part-way, or the server answered with an error, and Graft's own retries did not get past it. Retry in a moment. {kept}"),
        ),
        FailureKind::DiskFull => ("Not enough disk space".to_string(), format!("Free up space on the drive that holds {}, then retry.", data_dir.display())),
        FailureKind::Certificate => (
            "A secure connection could not be made".to_string(),
            "A firewall or proxy may be inspecting HTTPS. Ask for its certificate, or set UV_NATIVE_TLS=1 so the system certificates are used, then retry.".to_string(),
        ),
        FailureKind::Checksum => ("A download was corrupted".to_string(), "The file did not match its expected checksum and was deleted. Retry downloads it again.".to_string()),
        FailureKind::Conflict => ("The Python packages do not fit together".to_string(), "Look for an update of Graft and of the plugins you added, or remove the plugin that the lines below name, then retry. If it stays, report it with these lines.".to_string()),
        FailureKind::Other => ("Setup failed".to_string(), "See the details below. A retry runs the failed step again.".to_string()),
    };
    SetupFailure {
        kind,
        title,
        hint,
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DROPPED: &str = "uv sync --frozen failed (exit status: 2):
Downloading torch (846.1MiB)
error: Failed to download `torch==2.14.1+cu130`
  Caused by: Request failed after 3 retries
  Caused by: error decoding response body
  Caused by: request or response body error";

    #[test]
    fn a_dropped_download_is_transient() {
        let kind = classify(error_part(DROPPED));
        assert_eq!(kind, FailureKind::Interrupted);
        assert!(kind.is_transient());
        let gateway = "error: Failed to fetch: `https://example.invalid/simple/torch/`
  Caused by: HTTP status server error (502 Bad Gateway) for url (https://example.invalid/simple/torch/)";
        assert_eq!(classify(gateway), FailureKind::Interrupted);
        assert_eq!(
            classify("error: No solution found when resolving dependencies"),
            FailureKind::Conflict
        );
        assert!(!FailureKind::Other.is_transient());
    }

    #[test]
    fn the_reason_names_the_cause_the_status_and_the_exit_code() {
        assert_eq!(
            reason(DROPPED),
            "request or response body error (uv sync --frozen, exit status: 2)"
        );
        let gateway = "uv lock failed (exit status: 1):
error: Failed to fetch: `https://example.invalid/simple/torch/`
  Caused by: HTTP status server error (503 Service Unavailable) for url (https://example.invalid/simple/torch/)";
        let r = reason(gateway);
        assert!(r.starts_with("HTTP status server error (503"), "{r}");
        assert!(r.ends_with("(uv lock, exit status: 1)"), "{r}");
        assert_eq!(
            http_status("status code 429 from the server"),
            Some("429".into())
        );
        assert_eq!(http_status("2503 packages, 404"), None);
        assert_eq!(
            reason("io: permission denied (os error 13)"),
            "io: permission denied (os error 13)"
        );
        assert_eq!(reason(""), "");
        let none = failure(
            FailureKind::Conflict,
            "uv lock failed (exit code: 1):\nerror: No solution found when resolving dependencies\nAnd because your project depends on torch>=2.9, we can conclude that your project's requirements are unsatisfiable.",
            std::path::Path::new("."),
        );
        assert_eq!(
            none.headline(),
            format!("The Python packages do not fit together: {NO_VERSIONS}")
        );
        let f = failure(
            FailureKind::Other,
            "uv sync --frozen failed (exit status: 1):\nerror: something broke",
            std::path::Path::new("."),
        );
        assert_eq!(
            f.headline(),
            "Setup failed: something broke (uv sync --frozen, exit status: 1)"
        );
    }
}
