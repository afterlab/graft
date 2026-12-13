//! Tool results. Errors meant for the agent are tool results with `is_error` (never protocol
//! errors), so the agent reads them: edit errors and diagnostics verbatim, denials with their reason.

use graft_core::CoreError;
use rmcp::model::{CallToolResponse, CallToolResult, ContentBlock};
use serde::Serialize;

/// Content blocks plus the error flag; what every tool returns.
#[derive(Debug, Default)]
pub struct Reply {
    pub content: Vec<ContentBlock>,
    pub is_error: bool,
}

/// `Err` carries a tool-level error reply (`is_error`), so `?` works inside tool bodies.
pub(crate) type ToolResult = Result<Reply, Reply>;

impl Reply {
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(s)],
            is_error: false,
        }
    }

    /// One compact JSON text block (agents read it as the structured result).
    pub fn json<T: Serialize>(value: &T) -> Self {
        match serde_json::to_string(value) {
            Ok(s) => Self::text(s),
            Err(e) => Self::error(format!("could not encode the result: {e}")),
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(message)],
            is_error: true,
        }
    }

    pub fn image(mut self, base64_png: String, mime: &str) -> Self {
        self.content.push(ContentBlock::image(base64_png, mime));
        self
    }

    pub(crate) fn flag_error(mut self, is_error: bool) -> Self {
        self.is_error = is_error;
        self
    }

    pub(crate) fn into_response(self) -> CallToolResponse {
        CallToolResponse::Complete(if self.is_error {
            CallToolResult::error(self.content)
        } else {
            CallToolResult::success(self.content)
        })
    }
}

/// The display sentence first (verbatim from the core), then the structured error.
impl From<CoreError> for Reply {
    fn from(e: CoreError) -> Self {
        let mut r = Reply::error(e.to_string());
        if let Ok(s) = serde_json::to_string(&e) {
            r.content.push(ContentBlock::text(s));
        }
        r
    }
}

/// Bad tool arguments: tell the agent what was wrong, in one sentence.
pub(crate) fn bad_args(tool: &str, e: impl std::fmt::Display) -> Reply {
    Reply::error(format!("invalid arguments for {tool}: {e}"))
}
