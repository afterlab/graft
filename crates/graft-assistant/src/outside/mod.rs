//! The user's own Claude Code or Codex in the chat, in place of a model on the card (`docs/outside-agents.md`).
//!
//! The rules this code keeps: the vendor's own, unmodified program with the login the user made in it. Graft has no
//! login, opens no file of the vendors, sets no key and no token, takes no login method away, and answers none of the
//! program's questions by itself.
//!
//! - [`Agent`]: the two of them, their words and their vendors' commands. [`Agents`]: what is on this PC.
//! - [`Backend`] and [`Session`]: the small surface the chat needs. [`acp`] talks to Claude's official adapter,
//!   [`codex`] to Codex's app-server.
//! - [`bridge`]: Graft's tools for the program, as an MCP server. [`adapter`]: the one file Claude needs besides.

mod acp;
pub(crate) mod adapter;
pub mod bridge;
mod codex;
mod find;
mod process;

use graft_core::types::fs_util::size_label;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A program of another vendor that can answer in the chat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Agent {
    #[serde(rename = "claude")]
    Claude,
    #[serde(rename = "codex")]
    Codex,
}

/// What the user does in the vendor's own program, and where the vendor explains it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Steps {
    /// To copy into a terminal.
    pub command: String,
    pub link: String,
}

impl Agent {
    pub const ALL: [Self; 2] = [Self::Claude, Self::Codex];

    /// As the config keeps it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.id() == id)
    }

    /// Its name in the picker and in the chat. Anthropic's rules for products on the Agent SDK, which the official
    /// adapter is, allow "Claude Agent" in a menu and not "Claude Code"; [`Self::about`] says in plain words what runs.
    pub fn title(self) -> &'static str {
        match self {
            Self::Claude => "Claude Agent",
            Self::Codex => "Codex",
        }
    }

    /// The program the user installed, by its vendor's name.
    pub fn program(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex",
        }
    }

    /// One line for the picker.
    pub fn about(self) -> &'static str {
        match self {
            Self::Claude => "Runs Claude Code on this PC",
            Self::Codex => "Runs Codex on this PC",
        }
    }

    pub fn company(self) -> &'static str {
        match self {
            Self::Claude => "Anthropic",
            Self::Codex => "OpenAI",
        }
    }

    fn account(self) -> &'static str {
        match self {
            Self::Claude => "Claude",
            Self::Codex => "ChatGPT",
        }
    }

    /// Where the words go. Under its row in the picker, and asked before the first message.
    pub fn notice(self) -> String {
        format!(
            "Your messages and details of the workflow go to {} under your {} account",
            self.company(),
            self.account()
        )
    }

    /// How the user signs in: in the vendor's program, never in Graft.
    pub fn sign_in(self) -> Steps {
        let (command, link) = match self {
            Self::Claude => (
                "claude auth login",
                "https://code.claude.com/docs/en/authentication",
            ),
            Self::Codex => ("codex login", "https://learn.chatgpt.com/docs/auth"),
        };
        Steps {
            command: command.into(),
            link: link.into(),
        }
    }

    pub fn install(self) -> Steps {
        let (command, link) = match (self, cfg!(windows)) {
            (Self::Claude, true) => (
                "irm https://claude.ai/install.ps1 | iex",
                "https://code.claude.com/docs/en/setup",
            ),
            (Self::Claude, false) => (
                "curl -fsSL https://claude.ai/install.sh | bash",
                "https://code.claude.com/docs/en/setup",
            ),
            (Self::Codex, true) => (
                "powershell -ExecutionPolicy ByPass -c \"irm https://chatgpt.com/codex/install.ps1 | iex\"",
                "https://learn.chatgpt.com/docs/codex/cli",
            ),
            (Self::Codex, false) => (
                "curl -fsSL https://chatgpt.com/codex/install.sh | sh",
                "https://learn.chatgpt.com/docs/codex/cli",
            ),
        };
        Steps {
            command: command.into(),
            link: link.into(),
        }
    }
}

/// Why a program cannot answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// Nobody is signed in to it.
    SignedOut,
    /// It could not be started, ended by itself, or refused; the sentence is its own where it has one (a usage limit).
    Failed {
        message: String,
        detail: Option<String>,
    },
}

impl Trouble {
    pub(crate) fn failed(message: impl Into<String>) -> Self {
        Self::Failed {
            message: message.into(),
            detail: None,
        }
    }
}

/// A message to the program.
#[derive(Clone, Debug, Default)]
pub struct Message {
    pub text: String,
    /// Files of pictures the user attached.
    pub pictures: Vec<PathBuf>,
}

/// The longer side of a picture that had to be made smaller or turned into PNG.
const PICTURE_SIDE: u32 = 1_568;

/// A picture Graft opens and the programs do not: it goes to them as PNG.
fn odd_picture(path: &std::path::Path) -> bool {
    let ending = path.extension().unwrap_or_default().to_ascii_lowercase();
    ["bmp", "tif", "tiff"].iter().any(|e| ending == *e)
}

/// What the program does with a message, in the order it happens.
pub enum Heard {
    Text {
        thinking: bool,
        text: String,
    },
    /// It is about to call this one of Graft's tools; the call itself comes through the [`bridge`].
    Calls(String),
    /// A tool of its own: new, or more of one that is there already.
    Own(Own),
    /// It may do this only when the user says so. Dropped without an answer it is a no.
    Asks {
        what: Own,
        /// The program's own reason for asking.
        why: Option<String>,
        answer: Box<dyn FnOnce(bool) + Send>,
    },
    /// What became of the message with this id that [`Session::steer`] gave it.
    Steered(String, Steered),
    /// The answer is complete (`true`), or it was cut off by a limit of the program's own.
    Done(bool),
    Stopped,
    Failed(Trouble),
}

/// What became of a message into a running turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Steered {
    /// The program has it, and reads it at its next step.
    Taken,
    /// It is read: what comes now knows it.
    Read,
    /// The turn was over already: it was not taken, and is the next message.
    Late,
    /// This program takes none while it works. It was not taken.
    Refused,
}

/// What one of the program's own tools does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Own {
    /// The program's id of the call.
    pub id: String,
    pub kind: Option<Kind>,
    /// What it works on, whole: the command, the file, the address; "server · tool" for a tool of an MCP server.
    pub title: Option<String>,
    /// What it was called with, of a tool Graft has no kind for.
    pub arguments: Option<Value>,
    /// What came of it.
    pub result: Option<String>,
    pub state: Option<OwnState>,
}

/// A tool of an MCP server, as its step is named.
pub(crate) fn served(server: &str, tool: &str) -> String {
    format!("{server} · {tool}")
}

/// Arguments that say something: `null` and `{}` do not.
fn given(arguments: &Value) -> Option<Value> {
    let empty = arguments.is_null() || arguments.as_object().is_some_and(serde_json::Map::is_empty);
    (!empty).then(|| arguments.clone())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnState {
    Running,
    Done,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Command,
    Read,
    Change,
    Web,
    Search,
    Other,
}

impl Kind {
    /// The `name` of its line in the chat.
    pub fn name(self) -> &'static str {
        match self {
            Self::Command => "own_command",
            Self::Read => "own_read",
            Self::Change => "own_change",
            Self::Web => "own_web",
            Self::Search => "own_search",
            Self::Other => "own_tool",
        }
    }

    /// "Claude Agent wants to ..."
    pub fn wants(self) -> &'static str {
        match self {
            Self::Command => "run a command on this PC",
            Self::Read => "read a file",
            Self::Change => "change a file",
            Self::Web => "open a web page",
            Self::Search => "search",
            Self::Other => "use a tool",
        }
    }
}

/// What a session needs.
pub struct Start {
    /// The user's installed program.
    pub program: PathBuf,
    /// What carries the protocol to it, when that is another program.
    pub adapter: Option<PathBuf>,
    /// An empty folder of Graft's.
    pub folder: PathBuf,
    /// How it behaves in Graft: the same rules the local model gets.
    pub rules: &'static str,
    /// Graft's tools.
    pub tools: bridge::Way,
    /// Only for scripted programs in tests.
    pub args: Vec<String>,
}

/// One way to talk to a program.
#[async_trait::async_trait]
pub trait Backend: Send + Sync {
    /// Starts the program and a conversation in it. Dropped half way it ends the program.
    async fn open(&self, start: Start) -> Result<Box<dyn Session>, Trouble>;
}

/// A running program with one conversation. Dropped, the program ends.
#[async_trait::async_trait]
pub trait Session: Send {
    /// Sends a message; [`Self::hear`] until `Done`, `Stopped` or `Failed` tells what comes of it.
    fn say(&mut self, message: Message);
    /// The next thing it does. May be dropped and called again: nothing is lost.
    async fn hear(&mut self) -> Heard;
    /// Says something into the turn that goes on; [`Heard::Steered`] with this id tells what comes of it. Only while
    /// [`Self::hear`] has not told the end.
    fn steer(&mut self, id: &str, message: Message);
    /// It shall stop what it does; `Stopped` follows when it listens.
    fn stop(&mut self);
}

/// One row of the picker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub agent: Agent,
    pub title: &'static str,
    pub about: &'static str,
    pub notice: String,
    /// "209 MB, once": what Graft has to download before the first message, after asking.
    pub download: Option<String>,
}

/// The programs of this PC.
#[derive(Clone)]
pub struct Agents {
    data: PathBuf,
    /// Graft itself, which passes its tools on (`graft mcp --chat`).
    graft: PathBuf,
    /// A scripted program with its arguments in place of both.
    scripted: Option<(PathBuf, Vec<String>)>,
}

impl Agents {
    pub fn new(data: PathBuf) -> Self {
        Self {
            data,
            graft: std::env::current_exe().unwrap_or_else(|_| "graft".into()),
            scripted: None,
        }
    }

    /// With a program that plays both of them, and passes the tools on as well: for tests and a development build.
    pub fn scripted(data: PathBuf, program: PathBuf, args: &[&str]) -> Self {
        Self {
            data,
            graft: program.clone(),
            scripted: Some((program, args.iter().map(ToString::to_string).collect())),
        }
    }

    /// The installed program. Looks at names in folders, runs nothing.
    pub fn installed(&self, agent: Agent) -> Option<PathBuf> {
        match &self.scripted {
            Some((_, args)) if args.iter().any(|a| a == "--not-installed") => None,
            Some((program, _)) => Some(program.clone()),
            None => find::program(agent),
        }
    }

    /// What the picker offers beside the local models: the programs that are here.
    pub fn rows(&self) -> Vec<Row> {
        let here = |a: &Agent| self.can_run(*a) && self.installed(*a).is_some();
        let row = |agent: Agent| Row {
            agent,
            title: agent.title(),
            about: agent.about(),
            notice: agent.notice(),
            download: self
                .missing(agent)
                .map(|a| format!("{}, once", size_label(a.size))),
        };
        Agent::ALL.into_iter().filter(here).map(row).collect()
    }

    /// Claude's adapter is not made for every system.
    fn can_run(&self, agent: Agent) -> bool {
        agent != Agent::Claude || self.scripted.is_some() || adapter::ARCHIVE.is_some()
    }

    /// What has to be downloaded first.
    pub(crate) fn missing(&self, agent: Agent) -> Option<&'static adapter::Archive> {
        let needed = agent == Agent::Claude && self.scripted.is_none();
        let archive = adapter::ARCHIVE.as_ref().filter(|_| needed)?;
        (!archive.installed(&self.data).is_file()).then_some(archive)
    }

    pub(crate) fn data(&self) -> &std::path::Path {
        &self.data
    }

    pub(crate) fn graft(&self) -> PathBuf {
        self.graft.clone()
    }

    /// Everything but the tools.
    pub(crate) fn start(
        &self,
        agent: Agent,
        tools: bridge::Way,
        rules: &'static str,
    ) -> Result<(Arc<dyn Backend>, Start), Trouble> {
        let folder = self.data.join("assistant").join("outside").join(agent.id());
        std::fs::create_dir_all(&folder)
            .map_err(|e| Trouble::failed(format!("{}: {e}", folder.display())))?;
        let program = self.installed(agent).ok_or_else(|| {
            Trouble::failed(format!("{} is not installed on this PC", agent.program()))
        })?;
        let (backend, adapter): (Arc<dyn Backend>, _) = match agent {
            Agent::Codex => (Arc::new(codex::Codex), None),
            Agent::Claude => {
                let adapter = match (&self.scripted, adapter::ARCHIVE.as_ref()) {
                    (Some((program, _)), _) => Some(program.clone()),
                    (None, archive) => archive.map(|a| a.installed(&self.data)),
                };
                (Arc::new(acp::Acp), adapter)
            }
        };
        let args = self.scripted.as_ref().map(|(_, args)| args.clone());
        let start = Start {
            program,
            adapter,
            folder,
            rules,
            tools,
            args: args.unwrap_or_default(),
        };
        Ok((backend, start))
    }
}

#[cfg(test)]
mod tests;
