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
use std::sync::Arc;

/// One conversation about one workflow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chat {
    #[serde(flatten)]
    pub head: Head,
    pub entries: Vec<Entry>,
    /// Written while an answer came and kept for after it, the next one first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waiting: Vec<Waiting>,
}

/// A message that waits for the end of the answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Waiting {
    pub id: String,
    pub draft: Draft,
    /// It was meant for the turn that went on, which ended before it was read: the next turn begins with it, and
    /// "Continue" takes it along.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub steer: bool,
}

impl Waiting {
    pub(crate) fn new(draft: Draft, steer: bool) -> Self {
        let id = uuid::Uuid::now_v7().to_string();
        Self { id, draft, steer }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "entry", rename_all = "snake_case")]
pub enum Entry {
    /// What the user wrote, and everything the assistant did about it. Shared by the copies of a chat: only a turn that
    /// changes is copied, when somebody still has it as it was ([`Chat::turn_mut`]).
    Turn(Arc<Turn>),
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

impl From<Turn> for Entry {
    fn from(turn: Turn) -> Self {
        Self::Turn(Arc::new(turn))
    }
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
    /// What the user said while the turn went on, at the place where it was read. Those not read yet are the last parts
    /// of the turn: what goes on meanwhile stands before them.
    Said(Said),
}

/// A message into the running turn.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Said {
    pub id: String,
    pub draft: Draft,
    pub state: SaidState,
    /// The program that answers takes no message on its way: it was stopped for this one and went on with it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaidState {
    /// With Graft: it can be taken back.
    #[default]
    Waiting,
    /// The program has it and reads it at its next step.
    Given,
    Read,
}

impl Said {
    pub(crate) fn new(draft: Draft) -> Self {
        Self {
            id: uuid::Uuid::now_v7().to_string(),
            draft,
            ..Self::default()
        }
    }

    pub fn is_read(&self) -> bool {
        self.state == SaidState::Read
    }
}

/// One tool call, as the chat shows it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolUse {
    /// One of the names of [`crate::agent::TOOLS`] and [`crate::agent::MORE`], or `own_…` ([`crate::outside::Kind::name`]) when `title` is set.
    pub name: String,
    /// What a program of another vendor did with a tool of its own: the command, the file, the address, or
    /// "server · tool". Empty for Graft's tools. No model reads such a call; `arguments` is what it was called with when
    /// Graft has no kind for it, else null.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub title: String,
    /// It was called through `more_tools` ([`crate::agent::MORE`]): `name` and `arguments` are those of the tool behind it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub more: bool,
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

    /// The parts without the messages nobody has read yet.
    pub fn work(&self) -> &[Part] {
        let unread = |p: &&Part| matches!(p, Part::Said(s) if !s.is_read());
        let unread = self.parts.iter().rev().take_while(unread).count();
        &self.parts[..self.parts.len() - unread]
    }

    /// What the user said while it went on, in order.
    pub fn said(&self) -> impl Iterator<Item = &Said> {
        self.parts.iter().filter_map(|p| match p {
            Part::Said(s) => Some(s),
            _ => None,
        })
    }

    pub(crate) fn said_mut(&mut self, id: &str) -> Option<&mut Said> {
        self.parts.iter_mut().find_map(|p| match p {
            Part::Said(s) if s.id == id => Some(s),
            _ => None,
        })
    }

    /// Adds what the assistant does, before the messages it has not read. Its place among the parts.
    pub(crate) fn put(&mut self, part: Part) -> usize {
        let at = self.work().len();
        self.parts.insert(at, part);
        at
    }

    /// This message is read now: it keeps its place from here on.
    pub(crate) fn read(&mut self, id: &str, stopped: bool) {
        let is = |p: &Part| matches!(p, Part::Said(s) if s.id == id && !s.is_read());
        let Some(at) = self.parts.iter().position(is) else {
            return;
        };
        let to = self.work().len();
        let mut part = self.parts.remove(at);
        if let Part::Said(said) = &mut part {
            (said.state, said.stopped) = (SaidState::Read, stopped);
        }
        self.parts.insert(to, part);
    }

    /// Takes out what was not read.
    pub(crate) fn take_unread(&mut self) -> Vec<Draft> {
        let unread = self.parts.split_off(self.work().len());
        let draft = |p| match p {
            Part::Said(s) => Some(s.draft),
            _ => None,
        };
        unread.into_iter().filter_map(draft).collect()
    }
}

impl Chat {
    pub fn turns(&self) -> impl DoubleEndedIterator<Item = &Turn> {
        self.entries.iter().filter_map(|e| match e {
            Entry::Turn(t) => Some(&**t),
            Entry::Switched { .. } => None,
        })
    }

    /// Every file attached in it, in order: `attachment:1` is the first. Those of a message that can still be taken back
    /// have no number yet.
    pub fn attached(&self) -> Vec<PathBuf> {
        let said = |t: &Turn| -> Vec<PathBuf> {
            let given = t.said().filter(|s| s.state != SaidState::Waiting);
            given.flat_map(|s| s.draft.attached()).collect()
        };
        self.turns()
            .flat_map(|t| t.draft.attached().into_iter().chain(said(t)))
            .collect()
    }

    /// The runs its tools began, in order.
    pub fn runs(&self) -> Vec<String> {
        let parts = self.turns().flat_map(|t| &t.parts);
        let runs = parts.filter_map(|p| match p {
            Part::Tool(u) => Some(&u.jobs),
            _ => None,
        });
        runs.flatten().cloned().collect()
    }

    /// What a turn that is over left unread waits before everything else.
    pub(crate) fn hold_unread(&mut self, unread: Vec<Draft>) {
        let unread = unread.into_iter().map(|d| Waiting::new(d, true));
        self.waiting.splice(0..0, unread);
    }

    pub fn turn_mut(&mut self, id: &str) -> Option<&mut Turn> {
        self.entries.iter_mut().find_map(|e| match e {
            Entry::Turn(t) if t.id == id => Some(Arc::make_mut(t)),
            _ => None,
        })
    }
}
