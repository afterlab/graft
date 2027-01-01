//! Graft's built-in assistant without its window: the models it offers, the loop over Graft's tools, the chats. A window
//! needs [`Assistant`], [`Talk`], [`Event`], [`Snapshot`] and what is in [`chats`] and [`models`]; nothing here knows gpui.
//!
//! # One assistant, a talk per chat
//!
//! ```no_run
//! # use graft_assistant::{Assistant, Event, State, models::Choice};
//! # use std::sync::Arc;
//! # async fn f(engine: Arc<graft_core::LocalEngine>, doc: graft_core::DocId) {
//! let choice = Choice::from(&engine.config.assistant);
//! let assistant = Assistant::new(engine, choice); // once, kept by the app
//! let talk = assistant.talk(&doc).expect("an open document"); // the chat this workflow shows
//! let events = talk.events(); // first the events, then the snapshot: nothing is missed
//! let shown = talk.snapshot();
//! talk.send("Make the picture wider".into());
//! while let Ok(event) = events.recv().await {
//!     match event {
//!         Event::State(state) => { /* the line under the chat, Send or Stop */ }
//!         Event::Text { text, .. } => { /* append to the last part */ }
//!         Event::Changed => { /* talk.snapshot() again */ }
//!         Event::Moved(doc) => { /* a template was opened: show that tab, the talk belongs to it now */ }
//!     }
//! }
//! # }
//! ```
//!
//! No call waits, so all of them are fine on the window's thread but these, which read many or large files or start a
//! program: [`Assistant::chats`], [`Assistant::open_chat`], [`models::found`], [`models::Pc::look`]. [`Assistant::talk`] reads
//! the first lines of the stored chats, and one chat, the first time it is asked for a workflow.
//!
//! # Chats
//!
//! A workflow shows one chat at a time: [`Assistant::talk`] gives it, [`Assistant::new_chat`] and [`Assistant::open_chat`]
//! show another one, and the window takes the talk they give (its events, its snapshot). Nothing is stopped by that: a chat
//! whose turn goes on keeps it and answers on its own, and [`Assistant::answering`] says which chats do. There is one model,
//! so a message sent in another chat meanwhile waits as `Queued`. A chat of a workflow that is not open is
//! [`Snapshot::read_only`] until [`Talk::continue_here`]; [`Assistant::delete_chat`] stops a chat that answers, and its
//! workflow shows its newest other chat.
//!
//! # A turn
//!
//! A chat is a list of [`chats::Entry`]. A [`chats::Turn`] is the user's message and everything that came of it, as
//! [`chats::Part`]s in the order they came: thoughts, text, tool calls. `end` is `None` while it goes on.
//!
//! | [`State`] | Shown as | What the user can do |
//! |---|---|---|
//! | `Idle` | nothing; the last turn's `end` says how it went | write ([`Talk::prepare`] at the first letter), [`Talk::send`], [`Talk::edit`], [`Talk::undo`] |
//! | `Queued` | another chat goes first ([`Assistant::at_work`]) | [`Talk::stop`] |
//! | `WaitingForRun` | "Waiting for the run to finish" | stop |
//! | `Loading`, `Reading` | the model is loaded, the conversation is read; with numbers when known | stop |
//! | `Thinking`, `Writing` | text comes as [`Event::Text`] | stop; [`Talk::steer`] says something into the turn, [`Talk::send`] keeps a message for after it |
//! | `Tool` | the tool part whose state is `Running`; `jobs` are in it when the run has ended | stop |
//! | `Question` | the question in the chat; never in the window-wide dialog while the chat is open | [`Talk::answer`], stop |
//! | `Stopping` | under a second | |
//!
//! | [`chats::End`] | Offer |
//! |---|---|
//! | `Answered` | Copy, Try again ([`Talk::edit`] with the same draft) |
//! | `Stopped`, `Limit` | Continue ([`Talk::go_on`]): it goes on from the last word |
//! | `Repeated` | its sentence; go on |
//! | `Failed` | its sentence, and what [`chats::Help`] says: try again ([`Talk::go_on`]), a smaller or another model, the Python setup |
//!
//! # A message while a turn goes on
//!
//! [`Talk::steer`] puts it into the turn as [`chats::Part::Said`]: the model on this PC reads it before its next step (what it
//! writes at that moment ends there), a program of another vendor is handed it on its way. Until it is read it is the last part
//! of the turn, and [`Talk::take`] gets it back while its state is `Waiting`. One the turn ended before reading becomes the next
//! message. [`Talk::send`] keeps a message in [`chats::Chat::waiting`] instead: sent when the turn has answered, in order; it
//! can be taken back, moved ([`Talk::move_waiting`]) and sent now ([`Talk::send_now`]). After a Stop or a failure everything unread
//! is there; the window puts it back into the box after the user's own Stop ([`Talk::take_waiting`]).
//!
//! After a turn with `changes > 0`, [`Talk::edits`] says whether its Undo is there ([`Talk::undo`]), has become Redo, or is
//! grey because the user changed the workflow since. Ask again when the document changes.
//!
//! The words for a tool's line are the window's: `name` and `arguments` are what was asked, `result` is what the model
//! read (for the details), `state` and `seconds` how it went.
//!
//! # Models
//!
//! [`models::MODELS`] is the list for download, [`models::Pc`] what this PC has, [`models::Model::fit`] whether one runs here,
//! [`models::Pc::recommended`] the default, [`models::found`] what is here already, [`models::Model::resolved`] what Graft's
//! downloader takes. [`Assistant::use_model`] switches at any time; write [`models::Choice::to_section`] into the config.
//!
//! # The user's own Claude Code or Codex
//!
//! [`outside`] offers them beside the models: [`Assistant::outside`] gives the picker's rows, [`models::Choice::Outside`] chooses
//! one, [`models::Pc::offer`] says what a PC without a fitting card is offered first. Everything else stays the same. Three
//! things are theirs alone: a question of kind `AgentAccount` before the first message and `AgentTool` for each tool of their
//! own, a line in the chat whose [`chats::ToolUse::title`] is set, and [`chats::Help::steps`] after a failure.
//!
//! # Without a model
//!
//! [`Assistant::scripted`] gives recorded answers ([`fake::Fake`]) and keeps everything else real. For tests of the window,
//! and for a development build: `Fake::from_json(&std::fs::read_to_string(path)?)`.

pub mod agent;
pub mod chats;
pub mod context;
pub mod fake;
pub mod models;
pub mod outside;
pub mod tasks;

pub use agent::{Assistant, Event, Limits, Snapshot, State, Talk};

/// Ends the line of a file in a run's answer that is a preview: it goes away with the session.
pub const PREVIEW_MARK: &str = " (preview)";

/// Begins what a run answers when the user said something before it was done: it goes on, and its card stays.
pub const GOES_ON: &str = "The run goes on";
