# The Assistant

The Assistant is a chat beside the canvas: the third tab of the right sidebar, or Ctrl+I. Ask in plain words, such as "make a picture of a
red fox in the snow", "why is it so slow?" or "it does not run any more, can you fix it?". It opens templates, adds and connects nodes,
changes settings, runs the workflow and explains what it did. Each step it takes is a line in the chat, and every answer is one Undo.

## Where it runs

On your own graphics card, in Graft's own worker, with the same memory manager as your workflows. Nothing is sent anywhere.
The first time, one card sets up Graft's Python parts and the model together. Graft suggests the model that fits your card:

- 24 GB: Qwen3.8 27B
- 16 GB: Gemma 4 12B, thinking on
- 12 GB: Qwen3.5 9B, high quality
- 8 GB: Qwen3.5 9B
- less: Qwen3.5 4B

Qwen4 35B-A3B is in the list too: it has 256 experts a layer and uses 8 of them for each word, keeps the ones it uses most on the card and the
rest in RAM, and needs a 24 GB card and 64 GB of RAM. In Graft's 20 assistant tasks it solved as many as Qwen3.8 27B, in about twice the
time, so it is not suggested by itself; thinking did not solve more and is off.

No NVIDIA card? The Assistant can answer with your own Claude Code or Codex instead ([Claude Agent and Codex](outside-agents.md)).

## Choose a model

The button under the message box names the model that answers; an arrow in front of the name says that messages leave this PC. It opens the
list, in this order:

- **In use:** the model that answers now.
- **Ready on this PC:** models you have, and files of your own.
- **Your own programs:** Claude Agent and Codex, where your messages go, and whether you are signed in. Graft does not ask the program for the
  sign-in: it knows it from the last answer, and gives you the command to copy when you are signed out.
- **Download:** the size, whether the model fits your card and what it is good at. A download shows its progress in its row, with pause,
  resume and cancel; the button under the box shows the percentage while no model answers yet. Only its Download button starts one, never a
  click beside it. It is the same download as in the Models panel.
- One line for the models this PC cannot run. Click it to see them.
- **Use a model file…** for a language model you have as a file.

Type to search. The arrow keys, Page Up, Page Down, Home and End move, Enter uses the model, Tab goes to its buttons
(Download among them), Delete moves it to the trash after a question,
Escape closes the list.

## Attach pictures and files

The plus button, paste, or a drop anywhere on the panel: several files at once, from your file manager, from Outputs, or nodes dragged over
from the canvas (their results are attached, the nodes stay where they were).

- **Pictures:** PNG, JPEG, WebP, GIF, BMP and TIFF. Every model in the list can look at them. A model file of your own may not: the box says so
  before you send, and offers a model that can.
- **Text and code:** the message holds up to 24 KB of text. Of a longer file the beginning is sent, and the model is told so.
- **Not:** video, sound, 3D files, PDF and office documents. The box says why and what to attach instead. For a workflow file it offers to open
  it, since the Assistant works on the workflow on screen.

Each attachment is a tile with its name and size. Click it, here or in a sent message, to see it large; there, the arrow keys go to the next
one, and a double click or the button opens it in your system's app. The × removes a tile. With the keyboard: Backspace in an empty box goes to
the last tile, the arrows move, Enter shows it large, Delete removes it, Escape goes back to the box. When a picture's file is gone, the box
says so before you send.

## Your assets

The Assistant knows the pictures, voices and texts you keep under a name ([Assets](assets.md)). Write the name in a message or in a prompt: "put @mira on the
beach". Or let it work for you: "which of my characters has a green coat?", "save the last picture as harbour", "the attached file is
the voice of @mira", "call her Mira Holm". Making, renaming and describing happen at once, and Undo of the message takes them back, unless you
changed the asset since. Before it deletes an asset, or removes or replaces a file of one, it asks. A model that cannot see pictures reads their descriptions instead,
and says so when there are none.

After an edit it knows what each name became: which picture or voice the model gets, or why it does not get one. A word such as "@mirra" that is no
asset stays text, and it is told which asset is called almost so.

With Claude Agent or Codex more questions come, because then something leaves this PC
([what goes to them](outside-agents.md#what-of-your-assets-goes-to-it)).

## Large workflows

Of a large workflow the Assistant reads only a part with each message: what you selected and the problems, in groups. It reads more when it needs it. In
a later message Claude Agent and Codex are told only what changed since the one before. It can read a long prompt or text whole, and it takes
back one edit of its own even after you made others; what you changed since stays. How much room the problems take is `problem_bytes` under
`[assistant]` in the config file (1500).

## Runs

Say "run it" and a card follows the run. A run the Assistant tries to check its work sends, uploads and saves nothing; what would do so is
skipped and named.

- **Runs that go on.** For long work it starts the runs and answers at once. The card shows the node at work, the step and "2 of 6 done", with **Stop**
  or **Stop All**. When they are over it shows the pictures, each with what sets it apart ("Seed 3"), at most 12, and "and 4 more in Outputs"; texts
  stand with their values. The chat's own Stop leaves these runs going.
- **Other values.** "Try it with 20, 30 and 40 steps" runs once for each, with the same seed and the workflow left as it is. The Queue and the
  history show the values of each run. Ask it to take the one you like: it sets its values and its seed, and the next run
  gives the same result.
- **The queue.** It can list the runs and the time left, say why one failed, run failed ones again with the same seeds and values, put runs first,
  cancel, pause and resume. A pause you made stays.
- **You are asked** before it starts more than 8 runs with one call, cancels runs of yours, puts other runs before yours, or frees memory while your runs
  wait. For all but the first only your own answer counts.

## Look at results

It looks at results before it judges them: a picture, moments of a film, a sound as a curve, a text, or up to nine side by side, with the same
part of each at full size. It also reads what made a result: prompts, seeds, models, settings and times. Claude Agent and Codex get to see results of runs
they began and what you attached or named; for anything else you are asked once in a chat, because the picture leaves this PC.

## Subgraphs, copies and more

- It makes a subgraph from nodes, dissolves one, adds, renames, removes and orders its sockets, and gives one call a copy of its own. It writes notes.
- It opens, lists and saves workflows (a file is saved only when you ask), opens one from ComfyUI, and compares two. To try something risky it works on a
  copy in a tab beside yours.
- It tells what the card, RAM and disk have free and which models are loaded, and frees them.
- Give it the path of a model file and it says what it is, then brings it into Graft's folders after your yes.

Tools that are seldom needed stand behind one called `more_tools`, so the model reads less before each answer. The chat shows each step by what it did.

## Steer an answer while it comes

You need not wait for an answer, or stop it, to say something. Write in the box while it comes: the round button becomes **Steer**, with Stop beside it.

- **Enter** sends your message into the answer; while it works the box says "Add something while it works". It shows at once under the work that goes on ("Waiting to be read"). The assistant reads it at its next step, normally after the
  tool that works now; a long text it is writing ends there. It goes on with your message in the same answer, so nothing it did is lost and one
  Undo still takes all of it back. The message then stands where it was read ("Read"). Several messages are read in the order you sent them.
- **Ctrl+Enter keeps it for after this answer.** These messages stand in a list over the box, where you can send one now, edit, move and
  remove it. They are sent one by one, each after the answer to the one before. The arrow beside Steer has both ways too.
- **Change your mind:** until a message is read, it has Edit, Send after this answer and Remove under it. Up in an empty box takes the newest one back.
- **A question in the chat stays.** Your message waits for your answer to it. Or choose **Answer the Question With This** behind the arrow: that is a no to
  what was asked, with your words as the reason.
- **A run or a download goes on** while your message is read. Its card keeps showing how far it is, and only you stop it.
- **Stop** puts everything that was not read back into the box. After an error, and when you close Graft in between, it stands over the box ("Not sent
  yet") and nothing is sent by itself. **Continue** and **Try again** take along what was meant for that answer.

A message that comes as the answer ends is the next message. Pictures, files, nodes and assets in such a message go by the same rules as in any other.
With Claude Agent and Codex it goes into their running conversation; a version that takes none is stopped at the next safe point and goes on with your message, and
the line under it says so ([how](outside-agents.md#how-it-works)). A chat with such messages cannot be opened by Graft 0.1.5 or older.

## Chats

Each workflow has its own chats. The clock button in the panel's header shows the list: this workflow's chats first, then the others, by
day, each with its title, its workflow and when it was last written. In a wide panel the list stands at the panel's left side and stays;
fold it away with its arrow and drag its edge to make it wider or narrower (both are kept). In a narrow panel it opens over the chat and
closes after you pick one.

Pick a chat to switch to it. Switching never stops an answer: a chat that answers goes on by itself, and its row says "Answering". New
chat (the plus button) opens an empty chat at the top of the list at once, also while an answer goes on. There is one model, so a message
you send in another chat meanwhile waits ("Waiting") and is answered next. Each chat keeps what you wrote and did not send yet, with its
pictures and the nodes you named, and with Claude Agent or Codex each chat keeps its own conversation.

A chat of another workflow opens that workflow's tab, and the chat in it. A chat whose workflow file is gone, or was never saved, opens
read-only in the workflow on screen; "Continue in this workflow" makes it a chat of that workflow, and you can go on in it.

The pencil renames a chat in place (Enter keeps the name, Escape leaves it as it was). The bin removes it for good, after a question over the window; a chat
that answers is stopped first, and the question says so. When the chat on screen is removed, the newest other chat of the workflow comes, or a
new empty one. Chats written by Graft 0.1.1 to 0.1.3 are listed and go on as before.

## Tidy a workflow

Ask "tidy this workflow into three stages" or "lay it out and call it Portrait". The Assistant moves the nodes, puts each stage in a
band of its own, the stages side by side from left to right (or one below the other, if you ask for rows), lays out each stage's nodes so they read left
to right, every node right of the nodes it takes from, kept close to its links, puts a frame titled with the stage's name round each named
stage, and names the tab. Links, settings, modes and node titles stay as they are; locked nodes and locked frames stay where they are, and
the step says which. The whole tidy is one Undo. A workflow that is not saved yet gets the name as its title in the same Undo; a saved
one gets its file renamed in its folder, as the tab's Rename does, after a question in the chat (that is not undone). A shipped example
keeps its file. Its line reads "Tidied the workflow: 23 nodes in 3 stages", and it opens to the stages and their nodes.

Frames go along. A new stage takes over the frame that held most of its nodes and keeps its color; an earlier stage, a frame left empty and one that would
cut through the others are removed, and the step says so. A group of yours inside a stage stays. Ask for a frame by name, too: "put a blue frame round the
two loaders", "rename Output to Result", "remove the frame, keep the nodes". A bypassed or muted frame keeps its nodes.

"It is cluttered" is enough. The Assistant looks at the workflow first: a list of what overlaps, which frame is empty and which wires are hard to follow,
and, when the model can see pictures, a picture of the canvas. That picture is at the line "Looked at the workflow" in the chat. It looks again after
arranging and mends what is still wrong. For Claude Agent and Codex your results and the pictures of your assets are blank in it unless you showed them
that one before.

## What it asks first

Downloads, the Python setup, renaming a saved workflow's file and runs that send something out are questions in the chat, with the size, the source and the licence.
Nothing is fetched or sent without your answer.

## Install what a workflow needs

Ask "install what this workflow needs". The Assistant lists every missing model with its size, source and licence, picks the size that
fits your card, and asks once. The downloads go on in the background (also after a restart) and the model inputs are filled in. Then
press Run.

## Other ways in

Ask the Assistant from a node's menu, about a failed node or run, from the Start page or from the Help menu: the question is written
into the message box for you, and nothing is sent until you press Enter.
