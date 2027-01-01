//! Tool results. Errors meant for the agent are tool results with `is_error` (never protocol
//! errors), so the agent reads them: edit errors and diagnostics verbatim, denials with their reason.

use graft_core::CoreError;
use rmcp::model::{CallToolResponse, CallToolResult, ContentBlock};
use serde::Serialize;
use serde_json::{Value, json};

/// Content blocks plus the error flag; what every tool returns.
#[derive(Debug, Default)]
pub struct Reply {
    pub content: Vec<ContentBlock>,
    pub is_error: bool,
    /// The first block is JSON; the name a list goes by where only an object will do ([`Self::structured`]).
    list: Option<&'static str>,
}

/// `Err` carries a tool-level error reply (`is_error`), so `?` works inside tool bodies.
pub type ToolResult = Result<Reply, Reply>;

impl Reply {
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(s)],
            is_error: false,
            list: None,
        }
    }

    /// One compact JSON text block (agents read it as the structured result).
    pub fn json<T: Serialize>(value: &T) -> Self {
        Self::named("items", value)
    }

    /// [`Self::json`] of a list that is called `list` in the structured answer.
    pub fn named<T: Serialize>(list: &'static str, value: &T) -> Self {
        match serde_json::to_string(value) {
            Ok(s) => Self {
                list: Some(list),
                ..Self::text(s)
            },
            Err(e) => Self::error(format!("could not encode the result: {e}")),
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(message)],
            is_error: true,
            list: None,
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

    /// The size of its texts and pictures, for the log.
    pub(crate) fn bytes(&self) -> usize {
        let size = |b: &ContentBlock| match b {
            ContentBlock::Text(t) => t.text.len(),
            ContentBlock::Image(i) => i.data.len(),
            _ => 0,
        };
        self.content.iter().map(size).sum()
    }

    /// What kind of refusal it is, for the log: never its words.
    pub(crate) fn code(&self) -> String {
        if !self.is_error {
            return "ok".into();
        }
        let error = self.content.iter().skip(1).find_map(|b| match b {
            ContentBlock::Text(t) => serde_json::from_str::<Value>(&t.text).ok(),
            _ => None,
        });
        let code = error.and_then(|e| Some(e.get("error")?.as_str()?.to_owned()));
        code.unwrap_or_else(|| "refused".into())
    }

    /// The JSON of the text as a value, for `structuredContent`: the same, whichever of the two a client shows. It is made
    /// of the finished text, so what was taken out of that is not here either. None for words, for an error, and beside
    /// pictures: a client that shows only this part would lose them.
    fn structured(&self) -> Option<Value> {
        let list = self.list.filter(|_| !self.is_error)?;
        let [ContentBlock::Text(text)] = self.content.as_slice() else {
            return None;
        };
        match serde_json::from_str(&text.text) {
            Ok(v @ Value::Object(_)) => Some(v),
            Ok(v) => Some(json!({ list: v })),
            Err(e) => {
                tracing::warn!("a JSON answer is no JSON any more: {e}");
                None
            }
        }
    }

    /// `structured`: the client's protocol has structured answers.
    pub(crate) fn into_response(self, structured: bool) -> CallToolResponse {
        let value = structured.then(|| self.structured()).flatten();
        let mut result = if self.is_error {
            CallToolResult::error(self.content)
        } else {
            CallToolResult::success(self.content)
        };
        result.structured_content = value;
        CallToolResponse::Complete(result)
    }
}

/// The kind of an error, for the log: its words can hold paths and titles.
pub(crate) fn code(e: CoreError) -> String {
    Reply::from(e).code()
}

/// The display sentence first (verbatim from the core), then the structured error.
impl From<CoreError> for Reply {
    fn from(e: CoreError) -> Self {
        let mut r = Reply::error(e.to_string());
        if let Ok(mut v) = serde_json::to_value(&e) {
            type_key(&mut v);
            r.content.push(ContentBlock::text(v.to_string()));
        }
        r
    }
}

/// Type fields are `type` in every MCP result, as in graph documents (the core's errors and node specs
/// say `ty`).
pub(crate) fn type_key(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(o) => {
            if !o.contains_key("type")
                && let Some(t) = o.remove("ty")
            {
                o.insert("type".into(), t);
            }
            o.values_mut().for_each(type_key);
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(type_key),
        _ => {}
    }
}

/// Bad tool arguments: tell the agent what was wrong, in one sentence.
pub(crate) fn bad_args(tool: &str, e: impl std::fmt::Display) -> Reply {
    Reply::error(format!("invalid arguments for {tool}: {e}"))
}
