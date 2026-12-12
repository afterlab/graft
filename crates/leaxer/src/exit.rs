//! Exit codes and the error type every command returns.

use leaxer_core::CoreError;

pub const OK: u8 = 0;
pub const FAILED: u8 = 1;
pub const INVALID: u8 = 2;
pub const CANCELLED: u8 = 3;
pub const USAGE: u8 = 4;

/// A failure with the exit code it maps to; the message goes to stderr.
#[derive(Debug)]
pub struct CliError {
    pub code: u8,
    pub message: String,
}

pub type CliResult<T = u8> = Result<T, CliError>;

impl CliError {
    pub fn new(code: u8, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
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
        let code = if matches!(e, CoreError::Invalid { .. }) { INVALID } else { FAILED };
        let mut message = e.to_string();
        if let CoreError::Invalid { diagnostics } = &e {
            for d in &diagnostics.0 {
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
