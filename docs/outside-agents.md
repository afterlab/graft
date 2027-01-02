# Claude Agent and Codex in the chat

The assistant answers with a model on your graphics card. If you have Claude Code or Codex on this computer, it can answer
with that program instead: the chat, the history, Undo and the questions stay the same. It uses no memory of your card and
works while a workflow runs, so it is also the way to have the assistant on a PC without an NVIDIA card.

Choose it in the model picker. Only programs that are installed are shown there. The local model stays the default, and
nothing is sent to anybody unless you choose one of these.

| In the picker | What runs | Where your messages go |
|---|---|---|
| Claude Agent | the Claude Code on this PC | Anthropic, under your Claude account |
| Codex | the Codex on this PC | OpenAI, under your ChatGPT account |

## Before the first message

1. **Install the program** from its vendor: [Claude Code](https://code.claude.com/docs/en/setup),
   [Codex](https://learn.chatgpt.com/docs/codex/cli).
2. **Sign in, in the program itself**: `claude auth login` or `codex login` in a terminal. Graft has no login of its own. When
   nobody is signed in, the chat says so, with the command and a link to the vendor's page.
3. Graft asks once whether your messages and details of the workflow may go to the vendor.
4. Claude needs a small program between it and Graft, its [official adapter](https://github.com/agentclientprotocol/claude-agent-acp)
   (Apache 2.0). Graft asks before it downloads it, once, about 210 MB. Most of that is a copy of Claude Code, which Graft neither
   unpacks nor runs: your own is used, 2.1.327 or newer. The adapter is made for Linux and Windows on x86-64. Codex needs nothing more.

## What it can do

- **In the workflow:** the same tools the local model has, on the workflow of the chat (and a copy or another tab when it opens one, where the chat goes along). Every message is one Undo.
  Runs that act outside Graft and downloads ask as always.
- **On your computer:** the program has tools of its own, for commands, files and web pages. Each use is a question in the chat with the
  whole command or file in it. No setting and no "remember" answers it for you. It starts in an empty folder in Graft's data
  folder, not in your home or a project. Codex's commands, web search, picture tool and connectors are off in
  Graft, because Codex uses them without a question; it asks before it changes a file.
- **With your assets:** see the next section.
- **What each use shows.** Every use of a tool of its own is a line in the chat: the command, the file, the address or the search,
  and for a tool of an MCP server of yours its server and name (`node_repl · js`). Open the line for what it was called with and
  what came back, or the error. The question before an MCP tool shows the same arguments.
- **What is not asked.** Graft shows the questions the program has; it cannot add any. Claude Code reads files in its own empty folder without a
  question. And what you have allowed for good in the program's own settings stays allowed here.
- **Limits** are the vendor's. When one is used up, the chat shows the vendor's message as it came.

Switching in the middle of a chat is fine in both directions: the conversation so far goes along as text. What the program did with
tools of its own stays in the chat and its file (their arguments whole, the last 4,000 characters of a result), but another model is
not told of it.

## What it is told, and what it sees

The first message of a conversation describes the workflow; of a large one, the part round what you selected and the problems in groups. Each later message says only
what changed since the one before, and what the program changed itself is not told to it again unless somebody else edited in between.

The pictures of runs it began, and results you attached or named, go to it as before. Before it looks at any other result, Graft asks once in the chat
("wants to see results it did not make"). Only your answer counts. A result that shows an asset keeps the asset's own question.

Before an edit or a run of it brings in a file or folder that the workflow does not use yet, Graft asks too ("wants to use the file ...", with the
full path), once for each in a chat. What is in the workflow's own folder, what you attached and what its own runs made needs no question.
After a no nothing is changed, and the program is not told what is in the file or whether it is there.

## What of your assets goes to it

The program works with your [assets](assets.md) by their names, and Graft sends no more than this:

| What | When |
|---|---|
| Name, type, labels and version of the assets the open workflow uses | with the workflow, which you agreed to before the first message |
| Name, type, labels and description of an asset you write as @name in a message | with that message; the box says so before you send it |
| The rest of the list: names, types, tags and the start of each description | after the question "Claude Agent wants to read your asset list", once per chat |
| Pictures (512 pixels at most), what is said in sounds, whole texts and descriptions | after a question that shows them, for each asset, for this chat |
| The files themselves, sound, video, where they are on this PC, what the files are called, earlier versions, which workflows use an asset | never |

Only you answer these questions: "Agent actions: Allow" and "remember" do not count here. After a no the program is refused until your next
message, without another question. Deleting an asset and removing or replacing its files is a question as well.

The local model may read all of your library, because nothing leaves this PC. When you switch to a program in the middle of a chat, what its
tools said of assets is left out of the conversation that goes along; what was said in the answers is part of it. A result of a run that
the program began it sees as it always did. A result that is the asset itself, with no model between (an Asset
node wired to a preview), needs the same yes as looking at the asset. What the program does with something it was allowed to see is between you and its vendor.

## What Graft never does

It runs the vendor's own, unmodified program with the login you made there. It does not open, copy or change the vendor's files,
read a login or a key, set a key or a token, or choose a way to sign in for you. Usage counts for your account with the vendor, under the
vendor's terms. Graft is not connected with Anthropic or OpenAI.

## How it works

For contributors; the code is `crates/graft-assistant/src/outside`.

- `Backend` and `Session` are the surface the chat needs: open, say, steer, hear, stop. `acp.rs` speaks the
  [Agent Client Protocol](https://agentclientprotocol.com) with Claude's adapter, through the Rust SDK of the protocol. `codex.rs` speaks to
  `codex app-server`, the interface [OpenAI documents](https://learn.chatgpt.com/docs/app-server) for other programs: Codex's adapter for the
  Agent Client Protocol needs an installation of Node.
- Both are child processes that talk over stdin and stdout and end with the chat's session. Their environment is Graft's own; for Claude's adapter
  `CLAUDE_CODE_EXECUTABLE` is added, the path of your program.
- The tools are an MCP server. The program starts `graft mcp --chat`, which passes bytes to the app over a private socket or pipe of this user, with a key made
  for that session, and nothing else. Outside a turn every call is refused.
- Claude is put into its mode "default" and Codex into its sandbox "read-only" with approvals "on-request" and without its tools `shell_tool`, `view_image` and `apps`, for this conversation only. If the program
  does not agree to that, it is not used. Yes is always "once", so nothing is written into the vendor's settings.
- A message while it works goes to Codex with `turn/steer` and the id of the turn, and to Claude with `_session/steering`, an extension its adapter
  announces in its first answer. Codex shows the message where it reads it. Claude's adapter does not, so it counts as read once Claude writes or calls something after the
  next result of a tool or the next message. While a tool of Graft works, the message goes out before the tool's answer, so both are read together.
  A program that knows neither (an older version, a turn that takes nothing) is stopped when no tool works and gets the message in the same conversation.
  When the turn was over already, it is the next message.
- `agent/outside.rs` is the turn. The limits of the local model (20 tools, 5 minutes, the same refusal three times) are not applied: these programs have
  their own, and Stop ends everything within a second.
- What a reader may see of the assets is decided in `crates/graft-mcp/src/assets.rs`, for these programs, for MCP clients and for the local model alike.
  The tests read every line the program was sent, by Graft and by its tools, and look for what must not be there.
- `tests/outside.rs` runs everything over both protocols with a scripted program (`tests/bin/scripted_agent.rs`); no vendor's program is needed.
