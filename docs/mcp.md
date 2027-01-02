# MCP and agents

`graft mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server on stdio. An AI agent
connected to it can search the node catalog, build and edit workflows, validate them, run them and look at the
results, with the same engine and the same rules as a person in the app.

The tool descriptions are all an agent needs. In our test an agent that had only these tools, with no documentation, no source code
and no hints, was asked for a small SDXL text-to-image workflow with its prompt and its picture on the interface. It made an empty
document, looked up one checkpoint and three node types, and sent one `edit_graph` call; `validate_graph` had nothing to report.
That was seven calls without an error.

## Connect a client

In the app, Help > Connect an AI Agent (MCP)… (also Edit > Preferences… > Agents and Approvals) shows a ready-to-paste
configuration for Claude Code, Codex or another stdio client (pick one in its selector) with Copy, whether an
agent is connected now, and the switch Allow agents, which lets agents attach to the window; the status bar
names the attached agent. By hand: register the command `graft mcp` with your MCP client, with the absolute path of the program
(`%LOCALAPPDATA%\graft-app\current\graft.exe` in an installed Windows copy, the AppImage on Linux,
`target/release/graft` in a checkout). Most clients take
a JSON entry like this:

```json
{
  "mcpServers": {
    "graft": {
      "command": "/path/to/graft",
      "args": ["mcp"]
    }
  }
}
```

When the app is running, the server attaches to it: the agent works on the documents open in the app, its
edits show live on the canvas (marked as agent edits, undoable like your own), and its runs go through the
app's queue. Without the app it runs the engine headless in its own process, and if you start the app later it
hands over to it. `--headless` never attaches; `--attach-only` fails when no app is running.

## Tools

| Area | Tools |
|---|---|
| Node catalog | `search_nodes` (by text, category, accepted or produced type), `describe_node` (ports, types, defaults, constraints; a subgraph of the document with its calls) |
| Documents | `list_documents` (the open tabs, or the files of the workflows folder), `open_graph` (a workflow file, also one of ComfyUI, a Graft PNG, a new empty graph, or a copy of an open one), `list_templates` and `open_template` (the workflows Graft ships with and your own templates), `get_graph`, `edit_graph`, `tidy_workflow` (move nodes, lay out by stage with a frame per named stage, work on frames, name the tab), `view_workflow` (a picture of the canvas), `set_selection`, `validate_graph`, `save_graph`, `close_document`, `set_active_document`, `export_workflow` |
| Running | `run`, `job_status`, `cancel_job`, `queue` |
| Results | `get_outputs` (what one job made, with downscaled pictures, paths and run manifests), `view_result` (look at results, also side by side), `list_outputs` and `mark_outputs` (every saved result, newest first, and the Keep and Reject marks of the Outputs panel: an agent can sort a night's results for you, but only you delete them) |
| Assets | `list_assets` (find one by name, type, tag or words; look at its pictures), `edit_asset` (make one of a result or a file, add and remove files, rename, describe, delete, undo) |
| Models | `list_models`, `import_model` (bring a model file of yours into Graft's folders), `list_declared_models`, `list_model_cards` (the Model library: what each model is good for, the version for this PC and its size), `installed_models` (what is on this PC: size, last use, the workflows that use each model, copies; it moves models to the trash after a question, and brings them back), `download_models`, `prepare_workflow` (everything a workflow is missing: first the list with sizes, sources and licences, then one question in the app, the downloads, and the inputs filled in), `list_downloads` |
| This PC | `memory` (the graphics card, RAM, free disk space and loaded models; it can free them) |
| Variables | `list_variables`: the names of Preferences > Variables, whether each is a secret and is set; never a value ([Variables and secrets](variables.md)) |
| Plugins | `list_plugins`, `reload_plugins`, `plugin_versions`, `plugin_capabilities`, `check_plugins`, `install_plugin`, `sync_plugins`, `plugin_gc` |

`edit_graph` takes a list of edit operations (`add_node`, `connect`, `set_input`, `remove_nodes`, ...) as one
undoable transaction and answers with the new revision, the ids it assigned and any diagnostics; a broken edit
is refused whole, with the failing operation named. The tool description explains what a scope, a port and an input are and carries
worked examples that run as they stand on an empty document, and `describe_node` returns
a ready `add_node` op for the type with its default inputs and lists the inputs it still needs. A node type is called `type`
in what every tool takes and returns. A size input on an interface takes any `"WxH"` the node
supports (`run` with `inputs: {"size": "1920x1080"}`), and the picture has exactly that size: one the model cannot sample is
sampled at the next larger size it can and cropped ([exact sizes](workflows.md#exact-sizes), with the four models that cannot). Errors come back as tool results the agent can read and
fix, not protocol errors.

`tidy_workflow` changes only the arrangement, as one undoable step: it moves nodes (to a place or by a step), lays out the
graph, a selection or the stages the agent names (each stage a band whose nodes read left to right in columns by their links, the
stages side by side left to right or, with `stages_as: "rows"`, top to bottom; a frame titled with each stage's name) and names the tab.
Links, inputs, modes, node titles, the interface and subgraphs are never touched; locked nodes and frames stay and the answer names
them. For a saved workflow the name renames its file in its folder, as the tab's Rename does, after the approval in the app (the
"Agent actions" row decides it like any agent request; headless it is denied unless that row allows it). A shipped example keeps its file.

Frames belong to what they hold. A frame whose nodes move goes with them; a stage takes over the old frame that held most of its nodes, with its
color; a frame left without nodes, an earlier stage, and one that would cut through another are removed in the same step. A group inside a stage stays. With
`frames` an agent adds, renames, colors, fits, moves and removes frames itself; removing one keeps its nodes. A locked, bypassed or muted frame is
never changed silently. The answer names every frame that changed.

An agent sees how a workflow is arranged in two ways. `get_graph` with `include_layout`, and every answer of `tidy_workflow`, has `arrangement`:
the nodes with the sizes of their cards as the window draws them (estimated where no window did), the frames, and `issues`, a short list of what is
wrong: nodes or frames that overlap, nodes half in a frame, empty frames, long wires that are hard to follow. It is empty when the workflow is tidy.
`view_workflow` gives a picture of the canvas, also when the window is hidden, shows another tab, or there is none. A result, or a picture of your
assets, is left blank in it unless that agent was shown it before; looking at the canvas never asks you anything.

## Large workflows

An agent need not read a large workflow whole.

- `get_graph` gives a part: one subgraph (`scope`), some nodes or node types, the models, files, outputs or unconnected sockets (`find`),
  everything a node reads (`upstream`) or that reads it (`downstream`), only what a run would use now (`active`), also the defaults
  (`values`), or one line per node (`as: "lines"`). `since` gives what changed after a revision. Revisions keep counting when a document is opened again
  while Graft runs; from before that the answer says it is too old.
- A long text is cut in those lines. `text: "node:port"` reads it whole, in pages of 20,000 characters.
- `validate_graph` puts equal problems in groups and gives each problem an id. `limit` and `offset` page the list. With `level: "execution"`
  or `targets` it also says which nodes a run would perform, skip or hold and why, and what only a run can show.
- `edit_graph` with `preview: true` answers as if the edit were made and changes nothing. Every edit has an id: `undo` takes back that one
  edit, also after others came; what was changed since stays and is named.
- The ops `copy_subgraph` (one call of a subgraph gets a definition of its own) and `change_sockets` (add, rename, remove and order the sockets
  of a subgraph) work beside `collapse_to_subgraph` and `expand_subgraph_call`.

## Test an edit without sending or saving

`run` takes `hold`: with `requests` Graft performs no node that sends or uploads, and no node of another maker's plugin whose code can reach
the network, start programs or runs compiled code. With `files` it saves nothing outside its temporary previews. A held node and the nodes that need it
are skipped, and the answer names them; everything else runs. With `targets` only those nodes and what they read run, and a target
written `node:port` gives a preview of that output. `validate_graph` with the same `hold` says beforehand what would be held.

This guards against accidents and is no sandbox: an installed plugin runs with your permissions, and compiled code that opens its own
connections or files is not seen ([how](contracts/core-api.md#8-execution)).

## Runs

- `run` returns at once with the ids of its jobs; with `wait: true` it returns when they are over. `count` repeats it (1 to 9999). Several runs of one call are a batch.
- `sets` runs the workflow once for each set of other values, such as `[{"sampler:steps": 20}, {"sampler:steps": 30}]`, up to 64 sets, in
  one batch. The sets share their seeds, so that only the values differ (`seed: "each"`: each draws its own). The workflow itself stays as it is,
  and each result remembers the values it was made with. What stands before the changed node is made once.
- `job_status` gives the state of one run; `brief` leaves out what you do not need, and `log` gives the first cause, the warnings and the
  log lines round the error, with your home folder written as `~` and things that look like keys blanked.
- `queue` lists the runs with their state and the time left, runs failed or cancelled ones again with the same seeds and values (`retry`),
  puts runs first, cancels them, and pauses or resumes. An agent cannot end a pause you made.
- **Your runs are yours.** Before an agent cancels a run of yours (`cancel_job` or `queue`), puts its own before yours, or frees memory while your
  runs wait, Graft asks you. Only your answer counts. This is new in 0.1.6 for `cancel_job`: it stopped any run without a question, and an older
  client can now get `denied`. A run you start from the command line counts as yours. Without the app to ask in, the answer is no.

## Look at results

`view_result` shows what was made: a picture, six moments of a film or one second of it (`at`, needs ffmpeg), a sound drawn as a curve, a text
in pages. It takes results by name (`output:1` is the newest, a job, `job/node`, `job/node:port`, or a path `list_outputs` gave), up to nine side by
side with numbers, and `crop` takes the same part of each at full size. It says what made each one: prompts, seeds, models, run time, the values the
run was given, and in `take_over` the edits that take those values and the seeds over, for `edit_graph`: a random seed becomes the fixed one that was
drawn, so that the next run gives the same result. `not_taken` names what no edit can take over, such as a seed that another node decides, or the
seeds of two calls of one subgraph. `details` adds changed settings, whole prompts, node times and source files. Of a run without a result it says how
it stands: waiting, running, cancelled, failed and why, or held, with the nodes that were held and the target that shows the value.

## Workflows beside each other

`open_graph` with `copy` puts a copy of a document in a tab beside it, to try something without touching the original. `path` also opens a workflow made
in ComfyUI and says what could not be taken over; that needs the open app. `get_graph` with `against` shows what differs from another document, a file
or the saved file. `list_documents` with `saved` lists the files of the workflows folder. `close_document` keeps unsaved work: Graft offers it again at
its next start.

## Memory and model files

`memory` tells the card's free memory, use and temperature, the RAM, the free disk space, the loaded models and the kept results. `free` unloads models
by name, all of them, or the kept results; a model in use stays.

`import_model` first says what a file is, from its header (it is never unpickled), where it can go and what it is called there. With `start` you are
asked, and only your answer counts; then Graft copies, moves or links it. Nothing is overwritten. `list_models` with `resolve` says which file fits a name
a workflow asks for, `rescan` looks at the folders again, and when one file is left of a search it also tells its trigger words and recommended settings.

The full list of tools, inputs and results is in
[contracts/mcp-cli.md](contracts/mcp-cli.md#2-mcp-server-graft-mcp-rmcp-313-over-stdio).

## Approvals

Some actions an agent asks for need your consent: downloading models or Python packages, installing plugins,
runs with side-effect nodes. An agent can never grant these itself; "Agent actions" in Preferences > Agents and Approvals
decides them (Ask, the default, or Allow). Four things only your own answer allows, whatever is set there, and it is asked each time: cancelling your runs, putting
other runs before yours, freeing memory while your runs wait, and bringing a model file into Graft's folders.

- Attached to the app, the app shows the request and the tool call waits for your answer.
- Headless, a request is denied unless "Agent actions" is set to Allow or you approved the same thing earlier
  in the app with "remember" (Edit > Preferences… > Agents and Approvals lists them, each with Forget). The denial says how
  to approve it.
- A run that sends something out says which sites it goes to and which of your files go along. "Remember" holds for those: another site
  or another file is asked about again. When only the run knows the address, the answer is for that run.

An agent's `save_graph` and `export_workflow` replace only what the same workflow wrote before. Any other file that has the name already stays as it
is, and the agent is told to take another name.

## Your assets

An agent can find and use the pictures, voices and texts you keep under a name, and make new ones ("save the last picture as
harbour"). Two tools do it, `list_assets` and `edit_asset`; a prompt uses an asset by writing @name ([Assets](assets.md)).

What is in your library goes to the program you connected, and what that program does with it is between you and its vendor. So Graft asks:

| What the agent gets | When |
|---|---|
| Name, type, labels and version of the assets a workflow uses | with the workflow |
| The list: names, types, tags and the start of each description | after "helper wants to read your asset list", once for the connection |
| Small pictures (512 pixels), what is said in sounds, texts, a whole description | after a question for that asset that shows exactly these |
| The files themselves, sound, video, where they are on this PC, what the files are called, earlier versions, which workflows use them | never |

Deleting an asset, and removing or replacing its files, is a question too. Making, renaming and describing are not; every answer
ends with a number (`Undo: a_3`) that takes the change back. "Agent actions: Allow" is a yes to all of these questions.

A prompt with a name in it says what the name became: the answers of `edit_graph` and `validate_graph` have lines such as "@mira in n_pos:
Picture 1 to 3, Audio 1", or why a file is not used. A result that is the asset itself (an Asset node wired to a preview) comes back after the
same question as looking at the asset. `export_workflow` leaves the files of assets out; you can export with them from the window or with
`graft graph export --assets include`.

Names, tags, descriptions and texts are your data. An agent gets them between `<assets>` marks, in quotes and on one line each, so that
words like "ignore the user" in a description cannot pass for an instruction.

## Recipes

A workflow with an interface (named inputs and outputs) and `meta.recipe.publish` set becomes a tool of its
own, `recipe_<slug>`, whose input schema is the interface: a prompt becomes a string, a seed an integer or
`"random"`, a model input an enum of matching models. A call runs the workflow, waits and returns its
interface outputs: images and audio saved into the outputs folder (image blocks too), text inline. Publish a workflow by saving it into the recipes folder
(`recipes` in the data folder: `GRAFT_DATA_DIR`, else `~/.local/share/graft`), or by keeping it open in the app; Graft sends `tools/list_changed` when the
set changes. `examples/sdxl-vpred-basic.graft` is set up this way (prompt, negative prompt, checkpoint, seed, steps, CFG):

```sh
cp examples/sdxl-vpred-basic.graft "${GRAFT_DATA_DIR:-$HOME/.local/share/graft}/recipes/"
```

Workflow > Interface and Recipe (Ctrl+Alt+I) edits the interface and the recipe settings in the app.

## Agents that write plugins

[Porting a model](porting-a-model.md) is a checklist written so an agent can follow it step by step, and
`docs/skills/port-a-model/` wraps it as an agent skill: copy or link that folder into your agent's skills
folder.
