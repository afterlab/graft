//! Chats: what was said and done in each workflow, kept over restarts.
//!
//! Nothing here is in the form of one model: a chat goes on with another one ([`crate::context`] makes the messages).

mod store;

pub use store::{Chats, Head};

use crate::outside::{Agent, Steps};
use graft_core::types::AssetId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// One conversation about one workflow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chat {
    #[serde(flatten)]
    pub head: Head,
    pub entries: Vec<Entry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "entry", rename_all = "snake_case")]
pub enum Entry {
    /// What the user wrote, and everything the assistant did about it.
    Turn(Turn),
    /// The line "Now using …".
    Switched { model: String },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Turn {
    /// Unique over all chats; the edits of the turn are found by it ([`Turn::key`]).
    pub id: String,
    pub draft: Draft,
    /// The title of the model that answers.
    pub model: String,
    pub parts: Vec<Part>,
    /// `None` while it goes on. One the app was closed in is `Stopped` when it is read again.
    pub end: Option<End>,
    /// How many edits it made to the workflow and to assets: more than none has an Undo.
    pub changes: u32,
    /// What the model wrote for it, and in how many seconds.
    pub tokens: u64,
    pub writing_seconds: f64,
}

/// What the user sends.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Draft {
    pub text: String,
    pub pictures: Vec<PathBuf>,
    /// Nodes named with @, by id.
    pub nodes: Vec<String>,
    /// Text files, with what stood in them when they were attached.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<TextFile>,
}

/// A text or code file in a message. Its text is kept, so that the chat stays the same when the file changes or goes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextFile {
    pub path: PathBuf,
    pub text: String,
    /// Bytes of the whole file.
    pub size: u64,
}

impl TextFile {
    /// Bytes of text one message may bring: about a quarter of the smallest model's memory for a chat.
    pub const MOST: usize = 24 << 10;

    /// The start of a file, at most `most` bytes. `None`: it is no text.
    pub fn read(path: &Path, most: usize) -> std::io::Result<Option<Self>> {
        use std::io::Read as _;
        let file = std::fs::File::open(path)?;
        let size = file.metadata()?.len();
        let mut bytes = Vec::new();
        file.take(most as u64).read_to_end(&mut bytes)?;
        let end = match std::str::from_utf8(&bytes) {
            Ok(_) => bytes.len(),
            // The cut went through a letter.
            Err(e) if e.error_len().is_none() && size > bytes.len() as u64 => e.valid_up_to(),
            Err(_) => return Ok(None),
        };
        bytes.truncate(end);
        let text = String::from_utf8(bytes).unwrap_or_default();
        Ok((!text.contains('\0')).then(|| Self {
            path: path.to_owned(),
            text,
            size,
        }))
    }

    /// Only the start of the file is here.
    pub fn is_cut(&self) -> bool {
        (self.text.len() as u64) < self.size
    }

    pub fn name(&self) -> String {
        let name = self.path.file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    }
}

impl Draft {
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.pictures.is_empty() && self.files.is_empty()
    }

    /// The files of the message: its pictures, then its texts.
    pub fn attached(&self) -> Vec<PathBuf> {
        let texts = self.files.iter().map(|f| f.path.clone());
        self.pictures.iter().cloned().chain(texts).collect()
    }

    /// What the model reads: the words, then each text file between marks.
    pub fn said(&self) -> String {
        let mut out = self.text.trim().to_owned();
        for file in &self.files {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            let name = file.name().replace('"', "'");
            // What stands in it cannot end it.
            let text = file.text.trim_end().replace("</file>", r"<\/file>");
            out.push_str(&format!("<file name=\"{name}\">\n{text}\n</file>"));
            if file.is_cut() {
                let (read, size) = (file.text.len(), file.size);
                out.push_str(&format!(
                    "\n(Only the first {read} of {size} bytes of {name} are here.)"
                ));
            }
        }
        out
    }
}

impl From<&str> for Draft {
    fn from(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "part", rename_all = "snake_case")]
pub enum Part {
    /// Shown folded.
    Thinking {
        text: String,
    },
    /// Markdown.
    Text {
        text: String,
    },
    Tool(ToolUse),
}

/// One tool call, as the chat shows it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolUse {
    /// One of the names of [`crate::agent::TOOLS`], or `own_…` ([`crate::outside::Kind::name`]) when `title` is set.
    pub name: String,
    /// What a program of another vendor did with a tool of its own: the command, the file, the address, or
    /// "server · tool". Empty for Graft's tools. No model reads such a call; `arguments` is what it was called with when
    /// Graft has no kind for it, else null.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub title: String,
    /// Which step of the turn asked for it: calls of one step belong to one message.
    pub step: u32,
    pub arguments: Value,
    pub state: ToolState,
    /// What the model read of it, word for word.
    pub result: String,
    /// Pictures it was shown with the result.
    pub pictures: Vec<PathBuf>,
    /// The runs it started.
    pub jobs: Vec<String>,
    /// The preparation it began ([`graft_core::Preparation`]): its card stands here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preparation: Option<String>,
    /// The assets it made or changed, for their pictures.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<AssetTouch>,
    pub seconds: f64,
}

/// An asset a tool changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetTouch {
    pub id: AssetId,
    /// As it was called after that.
    pub name: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolState {
    /// Its name is known, its arguments are still being written.
    #[default]
    Writing,
    Running,
    Done,
    /// It refused, or what it did failed: the result says why.
    Failed,
    Stopped,
}

/// How a turn ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "end", rename_all = "snake_case")]
pub enum End {
    Answered,
    Stopped,
    /// It used up its tool calls or its time: "Continue?".
    Limit,
    /// The same call failed three times; the sentence says which.
    Repeated {
        message: String,
    },
    Failed(Failure),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    pub help: Help,
    /// One sentence for the user.
    pub message: String,
    /// What helps someone who looks into it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// What to offer after a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Help {
    TryAgain,
    /// It does not fit the memory.
    SmallerModel,
    /// Its file is gone or cannot be used.
    ChooseModel,
    /// Graft's Python packages are not set up.
    SetUp,
    /// Claude Code or Codex is not here. [`Help::steps`] and Try again.
    Install(Agent),
    /// Nobody is signed in to it. [`Help::steps`] and Try again.
    SignIn(Agent),
}

impl Help {
    /// What to do in the vendor's own program: a command to copy and a page to open.
    pub fn steps(self) -> Option<Steps> {
        match self {
            Self::Install(agent) => Some(agent.install()),
            Self::SignIn(agent) => Some(agent.sign_in()),
            _ => None,
        }
    }
}

impl Turn {
    /// The key its edits carry in the history of a document.
    pub fn key(&self) -> graft_core::graph::CoalesceKey {
        graft_core::graph::CoalesceKey::turn(&self.id)
    }
}

impl Chat {
    pub fn turns(&self) -> impl DoubleEndedIterator<Item = &Turn> {
        self.entries.iter().filter_map(|e| match e {
            Entry::Turn(t) => Some(t),
            Entry::Switched { .. } => None,
        })
    }

    /// Every file attached in it, in order: `attachment:1` is the first.
    pub fn attached(&self) -> Vec<PathBuf> {
        self.turns().flat_map(|t| t.draft.attached()).collect()
    }

    pub fn turn_mut(&mut self, id: &str) -> Option<&mut Turn> {
        self.entries.iter_mut().find_map(|e| match e {
            Entry::Turn(t) if t.id == id => Some(t),
            _ => None,
        })
    }
}
