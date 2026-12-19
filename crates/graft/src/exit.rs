//! Exit codes and the error type every command returns.

use graft_core::CoreError;

pub const OK: u8 = 0;
pub const FAILED: u8 = 1;
pub const INVALID: u8 = 2;
pub const CANCELLED: u8 = 3;
pub const USAGE: u8 = 4;

/// By name, for `tools/freeze.py`: scripts branch on them.
#[allow(dead_code)]
pub const CODES: [(&str, u8); 5] = [
    ("ok", OK),
    ("failed", FAILED),
    ("invalid", INVALID),
    ("cancelled", CANCELLED),
    ("usage", USAGE),
];

/// A failure with the exit code it maps to; the message goes to stderr.
#[derive(Debug)]
pub struct CliError {
    pub code: u8,
    pub message: String,
}

pub type CliResult<T = u8> = Result<T, CliError>;

impl CliError {
    pub fn new(code: u8, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
    pub fn failed(message: impl Into<String>) -> Self {
        Self::new(FAILED, message)
    }
    pub fn usage(message: impl Into<String>) -> Self {
        Self::new(USAGE, message)
    }
}

impl From<CoreError> for CliError {
    fn from(e: CoreError) -> Self {
        let code = if matches!(e, CoreError::Invalid { .. }) {
            INVALID
        } else {
            FAILED
        };
        let mut message = e.to_string();
        // The errors: `graft run` printed the warnings before it started (the pre-flight `graft validate` shares).
        if let CoreError::Invalid { diagnostics } = &e {
            let errors = diagnostics.has_errors();
            for d in diagnostics
                .0
                .iter()
                .filter(|d| !errors || d.severity == graft_graph::Severity::Error)
            {
                message.push_str(&format!("\n  {}", crate::diag::line(d)));
            }
        }
        Self { code, message }
    }
}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        Self::failed(e.to_string())
    }
}
