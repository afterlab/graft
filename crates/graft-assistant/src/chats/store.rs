//! One file per chat in `<data>/assistant/chats`: a line with the head, then a line for each entry. The list reads the
//! first lines only. A file that cannot be read is left where it is and not listed.

use super::{Chat, Draft, End, Entry, Part, ToolState, Waiting};
use graft_core::types::fs_util;
use serde::{Deserialize, Serialize};
use std::{
    io::{self, BufRead},
    path::{Path, PathBuf},
    sync::Arc,
};

/// Raised when an older Graft could not read the file.
const VERSION: u32 = 1;
/// A chat with a message into a running turn: Graft 0.1.5 and older cannot read it.
const STEERED: u32 = 2;
const EXTENSION: &str = "jsonl";
/// Characters of the first message that name a chat.
const TITLE: usize = 60;

/// What the list of chats shows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Head {
    pub version: u32,
    pub id: String,
    /// The id inside the workflow's file: the chat stays with it when the file is moved or renamed.
    pub graph: String,
    /// The workflow's title when the chat was last written.
    pub workflow: String,
    /// Its file, to open it from the list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The start of the first message, or the name the user gave. Empty: nothing was said yet.
    #[serde(default)]
    pub title: String,
    pub created: String,
    pub updated: String,
}

/// The stored chats.
#[derive(Clone, Debug)]
pub struct Chats {
    dir: PathBuf,
}

impl Chats {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            dir: data_dir.join("assistant").join("chats"),
        }
    }

    /// A new chat. Nothing is written before something is said in it.
    pub fn start(&self, graph: &str, workflow: &str, path: Option<PathBuf>) -> Chat {
        let now = fs_util::rfc3339_now();
        Chat {
            head: Head {
                version: VERSION,
                id: uuid::Uuid::now_v7().to_string(),
                graph: graph.to_owned(),
                workflow: workflow.to_owned(),
                path,
                title: String::new(),
                created: now.clone(),
                updated: now,
            },
            entries: Vec::new(),
            waiting: Vec::new(),
        }
    }

    /// Every chat, those of this workflow first, then the newest.
    pub fn list(&self, graph: &str) -> Vec<Head> {
        let files = std::fs::read_dir(&self.dir).into_iter().flatten().flatten();
        let mut heads: Vec<Head> = files.filter_map(|f| head(&f.path()).ok()).collect();
        heads.sort_by(|a, b| {
            let key = |h: &Head| (h.graph == graph, h.updated.clone(), h.id.clone());
            key(b).cmp(&key(a))
        });
        heads
    }

    /// The chat a workflow opens with: its newest.
    pub fn latest(&self, graph: &str) -> Option<Chat> {
        let newest = self.list(graph).into_iter().next()?;
        (newest.graph == graph).then(|| self.load(&newest.id).ok())?
    }

    pub fn load(&self, id: &str) -> io::Result<Chat> {
        let path = self.path(id)?;
        let text = std::fs::read_to_string(&path)?;
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let first = lines.next().unwrap_or_default();
        let head = parse_head(first)?;
        let Waits { waiting } = serde_json::from_str(first)?;
        let entries = lines.map(serde_json::from_str);
        let mut entries: Vec<Entry> = entries.collect::<Result<_, _>>()?;
        let unread: Vec<Draft> = entries.iter_mut().flat_map(close).collect();
        let mut chat = Chat {
            head,
            entries,
            waiting,
        };
        chat.hold_unread(unread);
        Ok(chat)
    }

    /// Writes the chat whole, or not at all. One without a word in it is not written.
    pub fn save(&self, chat: &mut Chat) -> io::Result<()> {
        let Some(first) = chat.turns().next() else {
            return Ok(());
        };
        if chat.head.title.is_empty() {
            let file = first.draft.files.first().map(super::TextFile::name);
            chat.head.title = match file.filter(|_| first.draft.text.trim().is_empty()) {
                Some(name) => title(&name),
                None => title(&first.draft.text),
            };
        }
        chat.head.updated = fs_util::rfc3339_now();
        self.write(chat)
    }

    pub fn rename(&self, id: &str, title: &str) -> io::Result<()> {
        let mut chat = self.load(id)?;
        chat.head.title = title.trim().to_owned();
        // Not a new word in it: its place in the list stays.
        self.write(&chat)
    }

    /// The pictures of workflows that were looked at in it go too.
    pub fn delete(&self, id: &str) -> io::Result<()> {
        let chat = self.load(id).ok();
        std::fs::remove_file(self.path(id)?)?;
        let views = self.dir.with_file_name("views");
        let parts = chat.iter().flat_map(Chat::turns).flat_map(|t| &t.parts);
        let pictures = parts.filter_map(|p| match p {
            Part::Tool(u) if u.name == "view_workflow" => Some(&u.pictures),
            _ => None,
        });
        for picture in pictures.flatten().filter(|p| p.parent() == Some(&views)) {
            let _ = std::fs::remove_file(picture);
        }
        Ok(())
    }

    fn write(&self, chat: &Chat) -> io::Result<()> {
        let steered = chat.turns().any(|t| t.said().next().is_some());
        let head = Head {
            version: if steered { STEERED } else { VERSION },
            ..chat.head.clone()
        };
        // With the head, so that an older Graft leaves them out and reads the rest.
        let mut first = serde_json::to_value(&head)?;
        if !chat.waiting.is_empty() {
            first["waiting"] = serde_json::to_value(&chat.waiting)?;
        }
        let mut text = first.to_string();
        for entry in &chat.entries {
            text.push('\n');
            text.push_str(&serde_json::to_string(entry)?);
        }
        text.push('\n');
        std::fs::create_dir_all(&self.dir)?;
        fs_util::write_atomic(&self.path(&chat.head.id)?, text.as_bytes())
    }

    fn path(&self, id: &str) -> io::Result<PathBuf> {
        // An id is a UUID: never a way out of the folder.
        let id = uuid::Uuid::parse_str(id).map_err(|e| invalid(e.to_string()))?;
        Ok(self.dir.join(format!("{id}.{EXTENSION}")))
    }
}

/// What the first line holds beside the head.
#[derive(Deserialize)]
struct Waits {
    #[serde(default)]
    waiting: Vec<Waiting>,
}

fn invalid(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

fn head(path: &Path) -> io::Result<Head> {
    if path.extension().is_none_or(|e| e != EXTENSION) {
        return Err(invalid("not a chat"));
    }
    let mut line = String::new();
    io::BufReader::new(std::fs::File::open(path)?).read_line(&mut line)?;
    parse_head(&line)
}

fn parse_head(line: &str) -> io::Result<Head> {
    let head: Head = serde_json::from_str(line)?;
    match head.version {
        VERSION | STEERED => Ok(head),
        v => Err(invalid(format!("written by a newer Graft (form {v})"))),
    }
}

/// A turn that was going on when the app ended is over. Gives what it had not read.
fn close(entry: &mut Entry) -> Vec<Draft> {
    let Entry::Turn(turn) = entry else {
        return Vec::new();
    };
    if turn.end.is_some() {
        return Vec::new();
    }
    let turn = Arc::make_mut(turn);
    turn.end = Some(End::Stopped);
    for part in &mut turn.parts {
        if let Part::Tool(t) = part
            && matches!(t.state, ToolState::Writing | ToolState::Running)
        {
            t.state = ToolState::Stopped;
        }
    }
    turn.take_unread()
}

/// The first line of a message, cut at a word.
fn title(text: &str) -> String {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty());
    let line = line.unwrap_or("Picture");
    if line.chars().count() <= TITLE {
        return line.to_owned();
    }
    let cut: String = line.chars().take(TITLE).collect();
    let whole = cut.rsplit_once(' ').map_or(cut.as_str(), |(w, _)| w);
    format!("{}…", whole.trim_end())
}

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
