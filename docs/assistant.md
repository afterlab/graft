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

The model button under the message box opens the picker: the models on this PC, models to download (pause, resume, cancel, remove), a
file of your own, and Claude Agent or Codex. Gemma 4 can also look at pictures you add to a message. Qwen4 35B-A3B is in the list too: it
has 256 experts a layer and uses 8 of them for each word, keeps the ones it uses most on the card and the rest in RAM, and needs a 24 GB card
and 64 GB of RAM. In Graft's 20 assistant tasks it solved as many as Qwen3.8 27B, in about twice the time, so it is not suggested by itself;
thinking did not solve more and is off.

No NVIDIA card? The Assistant can answer with your own Claude Code or Codex instead ([Claude Agent and Codex](outside-agents.md)).

## Tidy a workflow

Ask "tidy this workflow into three stages" or "lay it out and call it Portrait". The Assistant moves the nodes, puts each stage in a
band of its own, the stages one below the other (or side by side, if you ask for columns), lays out each stage's nodes so they read left
to right, every node right of the nodes it takes from, kept close to its links, puts a frame titled with the stage's name round each named
stage, and names the tab. Links, settings, modes and node titles stay as they are; locked nodes and locked frames stay where they are, and
the step says which. The whole tidy is one Undo. A workflow that is not saved yet gets the name as its title in the same Undo; a saved
one gets its file renamed in its folder, as the tab's Rename does, after a question in the chat (that is not undone). A shipped example
keeps its file. Its line reads "Tidied the workflow: 23 nodes in 3 stages", and it opens to the stages and their nodes.

## What it asks first

Downloads, the Python setup, renaming a saved workflow's file and runs that send something out are questions in the chat, with the size, the source and the licence.
Nothing is fetched or sent without your answer.

## Install what a workflow needs

Ask "install what this workflow needs". The Assistant lists every missing model with its size, source and licence, picks the size that
fits your card, and asks once. The downloads go on in the background (also after a restart) and the model inputs are filled in. Then
press Run.

## Other ways in

Ask the Assistant from a node's menu, about a failed node or run, from the start screen or from the Help menu: the question is written
into the message box for you, and nothing is sent until you press Enter. Earlier chats are under the clock button, by workflow and day,
and can be renamed and deleted.
