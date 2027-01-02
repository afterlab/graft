# Workflows

A workflow is a graph of nodes saved as a `.graft` file: plain JSON that the app, the command line and the
MCP server all read and write. This page covers how workflows are put together, how to run them without the
app, and how to share them. The exact format is specified in [contracts/graph-format.md](contracts/graph-format.md).

## Nodes, ports and types

Every node has typed input and output ports. An input holds either a constant (shown as a widget on the node)
or a link from an output; there is no separate "widget" and "input" kind. Types carry the model family:
`Model<sdxl>` cannot be linked into a node that wants `Model<flux1>`, so a wrong link is refused while
you edit instead of failing in the middle of a run. A list reaching an input that wants one item runs the
node once per item.

Other parts of a graph:

- **Subgraphs** (Workflow > Convert to Subgraph, Ctrl+G) fold a group of nodes into one node with its own inputs
  and outputs ([below](#the-sockets-of-a-subgraph)). Plugins ship node types made this way (the face detailer of
  `graft.detect` is one).
- **Control flow**: `graft.flow` has Map, Loop, If and Retry, for example "run the detailer again until the
  detector finds exactly one face" (`examples/retry-single-face.graft`).
- **Frames** group nodes visually; **reroutes** shape long wires. Frames are structure: a new, resized, fitted
  or grown frame lands on the canvas's dot grid, rounding outward, so frames around similar nodes line up. With
  Snap to Grid on (the default; View menu, or the magnet under the minimap) nodes, frames and
  reroutes also move by whole grid cells while you drag them (Alt held bypasses it). Workflow > Align to Grid puts the
  selection, or everything when nothing is selected, back on the grid in one undoable step; opening a file never
  moves anything.
- **Interface**: named inputs and outputs of the whole workflow (Workflow > Interface and Recipe, Ctrl+Alt+I),
  bound to node ports. They are what `graft run --input` sets and what an agent sees when the workflow is
  published as a recipe ([MCP and agents](mcp.md#recipes)).

### Typing exact numbers

The number beside a slider is a field: click it, or reach it with Tab, and type. Enter keeps the number, and so do Tab and
a click elsewhere; Escape puts the old one back.

- A number between the slider's steps is kept as you typed it and is what the node gets. The card shows up to four
  decimals; the field and the number's tooltip show all of them. Dragging the slider still moves by its steps.
- Up and Down change the number by one step, with Shift by ten. This works in number fields without a slider too.
- A comma works as the decimal sign. What is not a number puts the old value back and says so.
- Past a limit of the input, the field names the limit ("Maximum 1.00") and the number is held there.
- The strengths in the rows of a LoRA node work the same way: click one to type, or drag it sideways.
- One edit is one undo step, however many keys it took. Looking at a number, or leaving it without typing, changes
  nothing.

### Exact sizes

A model can only draw sizes whose sides are multiples of some number, 16 for FLUX.1 for example. You do not have to know it: ask for
1920x1080 and you get 1920x1080. Graft draws the next size up (1920x1088) and crops the picture back around its centre.

- It works for a size preset, for separate width and height on a node, for `--input size=1920x1080` and `--set` on the command line,
  and for an agent's `run`.
- A size input of a workflow takes any `WxH` within the limits of the node. Its list shows the presets the model is made for.
- A workflow that draws a second time at a larger size (hires fix) crops at the end. A picture that is decoded, encoded and drawn
  again on the way is not cropped.
- Wan Animate, InfiniteTalk, Wan S2V and Qwen-Image-Layered cannot crop. Ask them for a size the model can make.

### Nodes that take a list

String template, String concat, Switch, Make list, Path join, And, Or, Combine conditioning, Image batch, Batch latents
and the Wan HuMo and MAGREF nodes take any number of parts, up to the node's maximum.

- **Add**: the "Add part" row (or "Add image", "Add value") at the end of the list. Click it for an empty part, or drop a
  wire on it to add and connect one. With the node selected, Alt+A or Workflow > Add Part does the same. At the maximum
  the row is gone. A node with two lists (the views and masks of Pixal3D multi-view prompt) takes the part in the list
  under the pointer, else in the first.
- **Remove**: the x that shows on a part under the pointer, Remove in its menu, or Alt+Shift+A for the last one. The
  parts below move up with their wires and values. The node keeps the fewest it needs.
- **Disconnect**: pulling a wire off leaves the part in its place, empty, so the numbers of the others stay.
- Parts count from 0: "{0}" in a String template and "Index 0" of a Switch are the first. With names in the template's
  names input the rows show them ("{subject}").
- Text, numbers and switches can be typed on the part itself.

A part left empty is ignored when the workflow runs. Where the node needs it, the message names it: "Value 1 is empty:
And needs at least 2 values". Workflows saved by earlier versions, whose parts start at 1, open as they were and give the
same results.

### The sockets of a subgraph

Open a subgraph (double-click its node) and its sockets are on two cards: Inputs on the left, Outputs on the right. Wires
go from and to these cards as on any node.

- **Add**: the "Add input" and "Add output" rows. Drop a wire from a node inside on one, and the socket takes over the
  port's type, name, control, limits and value, so the node outside shows the same field. Click the row to pick one of
  the free ports inside, or a type for a socket you wire up yourself. One input can feed several nodes.
- **Rename, move, remove**: the buttons on a socket under the pointer, its menu, or the keyboard: Alt+I steps through the
  sockets (Alt+Up and Alt+Down move the lit one, Enter or F2 renames it, Delete removes it, Enter on an "Add" row opens
  its list).
- The menu of the node outside has the same commands. Every node that runs the subgraph follows, and keeps its wires and
  values for the sockets that stay.
- Removing a socket that is in use asks first and lists the nodes that lose a wire. One undo brings it all back.
- A name that is taken gets a number. Sockets that a Map, Loop, If or Retry needs for its body cannot be removed; the
  message says why. Both bodies of an If always have the same sockets, so they change together.

**A dropdown of your own.** A String input can be a list to pick from: "Text or Dropdown…" in the socket's menu, inside the
subgraph or on the node outside, also for an input that is a dropdown already.

- Give the input a name, choose Dropdown and type the options. Enter goes to the next one; a list you paste becomes one
  option per line. The round button before an option makes it the default. The arrows (or Alt+Up and Alt+Down) change the
  order, the x removes an option.
- An option is the text that the nodes inside get, letter for letter. No name has a special meaning: an option called
  "Random" gives the text "Random".
- Every node that runs the subgraph shows the new list at once. A value that was picked follows its option to a new name.
  When you remove an option that is picked somewhere or is the default, the dialog says where and what the value becomes
  before you press Save. One undo takes it all back.
- A value that is not in the list, for example typed before the list was made, stays and is shown as "… (not an option)"
  until you pick one. A wire into the input can carry any text.

Workflow > Interface and Recipe is something else: the inputs and outputs of the whole workflow.

Results are cached per node: change one input and only the nodes downstream of it run again. Expensive
results (text encodings, decoded images) can also be cached on disk across sessions.

## Your workflow files

The **Workflows** tab of the left sidebar (Ctrl+6) is a tree of real folders. At the top are the workflows opened last, then the
workflows folder, then every folder you opened. The workflows folder is `Graft Workflows` in your documents until you choose
another one in Preferences > General; it is made when you first save a workflow. The portable app keeps it beside its data.

- **Open Folder…** (File menu, and the + button of the tab) adds a folder; **Remove from Sidebar** in its menu takes it out
  again and leaves the files alone.
- **Right-click** a folder or a workflow for New Workflow, New Folder, Rename (F2), Duplicate (workflows), Move to Trash (Del), Show in
  Folder and Copy Path. Drag a workflow or a folder into another folder to move it.
- An open workflow that is renamed or moved keeps its tab and its unsaved changes. Files it names by a relative path are
  still found: a path that would break is written in full. A name that is taken is refused.
- **Keep Outputs in This Folder**, in the menu of an opened folder, makes it a project: its workflows save into its own
  `outputs` folder. It writes `graft-project.json` there.
- The tree shows folders and workflows, no other files, and follows what other programs change. Links to folders are not
  followed. The search looks into closed folders too.

The **Templates** tab (Ctrl+8) has your own templates and the workflows that come with Graft. Opening one makes a new workflow,
so the original stays as it is.

### Your own templates

To start new work from one of your workflows, make it a template: right-click its tab, or the workflow in the Workflows tab, and
choose **Save as Template…**. It is in the File menu and under Ctrl+K too.

<p align="center">
  <img src="images/save-as-template.jpg" alt="Save as Template over the window: fields for the name and the description, the newest picture of the workflow with Choose File… and No Picture, and the templates already saved under Yours at the left">
</p>

- Give it a name, a description if you like, and a picture: the newest one the workflow made, another file, or none.
- It takes what is on the canvas, unsaved changes too, with values, notes, frames, subgraphs and assets. The workflow you have
  open stays as it is: its file, its name and its unsaved changes. Results of runs and the undo history are not part of a template.
- Files the workflow names by a relative path are named in full in the template, so they are found wherever you save the new
  workflow. They are not copied: a file you delete or move is missing in the template too.
- When you have a template of that name, Graft asks before it replaces it. The old one goes to the trash.

Your templates are the first group, **Yours**, in the Templates tab and on the Start page, the newest first. The search finds them
by name, description and model, and the Assistant and connected agents find them too.

- **Open** (or a double click) makes a new workflow with the template's name. Save asks where to put it, and never writes into the
  template.
- **Edit Template** opens the template itself. Its tab has a star and says "template"; Save changes the template.
- **Rename and Description…** (F2), **Change Picture…**, **Show in Folder** and **Move to Trash** (Del) are in the same right-click
  menu.

A template is a plain `.graft` file in the `templates` folder of Graft's data, with its picture beside it under the same name.
Show in Folder opens that folder. A workflow file you put there is a template too, and one Graft cannot read is listed with the
reason. Updates of Graft leave the folder alone.

## Workflow tabs

Every open workflow is a tab over the canvas, with the icon of the Workflows panel at its left and its close button at the
right. The active tab has the colour of the canvas. A dot in place of the close button means unsaved changes. While a run
works a turning spinner stands in place of the icon (with reduced motion it stands still), a clock means the run waits,
the pause sign that the queue is paused, and an exclamation mark a run that failed while you were elsewhere; it goes
when you look at the tab. Two workflows with one name show their folders. Rest on a tab for its full name and file.

- **Preview.** A single click on an entry of Workflows or Templates shows it in a preview tab, its name in italics, and the
  next single click takes its place. Editing or running it, double-clicking the tab or the entry, or dragging the tab keeps
  it. Preferences > Canvas > Preview workflows turns previews off; a double click opens an entry either way.
- **Pin.** Right-click > Pin Tab puts a tab at the left end with a pin in place of its close button. Close Others, Close
  Left, Close Right, Close Saved and Close All leave it open.
- **Close and reopen.** Closing several workflows asks once about all that have unsaved changes. After a close the tab you
  used before it comes on screen. Ctrl+Shift+T brings back the tab closed last, where it was. Closing a workflow
  does not stop its runs: they finish and their files are saved. Only Run Until Stopped starts no further run then.
- **Arrange.** Drag a tab to another place; a line shows where it lands. Drop a `.graft` file on the row to open it there.
  When the tabs do not fit, scroll the row with the wheel, or pick one from the list at its right end.
- **Right-click** a tab also for Copy Path, Show in Folder, Rename (the file in its folder, or the title of a workflow that
  has no file yet) and Duplicate (an unsaved copy in a new tab).

The open tabs, their order, the pinned ones and the one on screen are there again at the next start. Graft asks about unsaved
changes before it quits.

### After a crash

Every 30 seconds Graft writes a copy of each workflow with unsaved changes. After a crash, a power cut or the end of the desktop
session the next start opens these tabs again as they were, still unsaved, and one line over the canvas says which. Nothing has to
be answered: go on working, save or close them as usual. **Discard** in that line shows the saved files again and closes what has
none; Ctrl+Shift+T takes that back. What you saved, closed or discarded yourself does not come back.

When the file of a workflow was saved later, in another program for example, its tab shows the file, and the unsaved work opens
beside it as "name (recovered)".

The copies are in the `recovery` folder of Graft's data folder. If Graft ever fails to start because of one, move it out of there.

| Keys | What they do |
|---|---|
| Ctrl+Tab, Ctrl+Shift+Tab | the list of open workflows, last used first: hold Ctrl, press Tab until the right one is marked, let go |
| Ctrl+PageDown, Ctrl+PageUp | the next or the previous tab |
| Alt+1 to Alt+9 | a tab by its place |
| Ctrl+Alt+-, Ctrl+Alt+Shift+- | back and forward through the workflows you visited, like the arrows at the left end of the row and a mouse's side buttons |
| Ctrl+W, Ctrl+Alt+T | close this workflow, close the others |
| Ctrl+Shift+T | reopen the workflow closed last |

Preferences > Keyboard Shortcuts changes them and gives keys to the other tab commands.

## Batch runs in the app

The Run widget floats in the canvas (bottom centre at first; drag it to any edge or corner the minimap does not hold,
or pick a place in View > Run Widget Position; View > Run Widget hides it). Left to right it holds the Run button
(Add while its runs go), minus, the Run count, plus, and a three-dots button for the Run menu. The Run count is a
number field, 1 to 9999: click it and type or pick one from its list, press plus for twice as many or minus for half (hold to
repeat), scroll over it or use the Up and Down keys (Run > Run Count… puts the keyboard in it). Run and Ctrl+Enter queue
that many runs at once, each with its own seeds by the same rule as `--count`. Each workflow keeps its own
count, saved in the file with the view (`layout.root.run_count`). Run > Run Until Stopped (also in the
widget's menu) queues one run, then the next whenever the last one finishes, for an overnight batch; it
stops at Stop, when a run fails, and when another run would make nothing new (nothing in the workflow varies).
The runs of one batch go one after the other, in their order. The Queue shows a batch as one row ("portrait: 3 of 10"; a `--count` from the
command line or an agent's `count` too), the status bar reads "Run 3 of 10", and every run saves its own outputs, each
with its manifest and seed, in Outputs.

While runs go, the part of the widget beyond its row has Stop, also Run > Stop (Ctrl+.). Four things stop runs, each named for what
it stops:

- **Stop** is for the workflow on screen. It ends the only run at once; with more to come it asks whether to stop this run and go
  on with the next, or all that are left ([the Run widget](window.md#run-widget)).
- **Stop Run** (in the Queue; Run > Stop This Run) stops one run. The rest of its batch goes on.
- **Stop Batch** (in the Queue and in the Run menu) stops the runs of that batch and nothing else.
- **Stop All Runs** (in the Run menu; Ctrl+. too when the workflow on screen has no runs) stops everything that waits or goes, in
  every tab and also what an agent or the command line queued.

A running job stops mid-node (between sampler steps, upscale tiles or VAE decode tiles, within about a second). A node that does
not stop within 5 seconds has its worker stopped and restarted. **Bring Back** (in the Queue, the status bar and the Run menu;
**Resume** when they are the runs the Run widget offers to resume) queues again what the last stop took out, each run in its place
of its batch and with its seeds; press it again for the stop before that.

### Pause, resume and what is kept

- **Pause** (in the Run widget; Run > Pause the Queue) lets the run that goes end and starts no other, of any workflow, until
  **Resume** (in the widget, the Queue or the Run menu). Runs you add meanwhile wait too. Graft never ends a pause you made, and an
  agent cannot either. When the disk is short of room Graft pauses by itself and goes on when there is room again.
- **Graft also pauses by itself** when Python does not start, and when two runs in a row stop with the same error that has nothing to do with
  their own values. It says once what is wrong, and the runs that wait keep their places. **Repair** puts Graft's own files back and
  tries Python again, **Resume** goes on with the next run, and **Show Details** opens the run that failed. A run that fails for a reason of its own, such as
  a bad value or one broken picture, does not stop the others.
- **Stop, then Stop All** keeps the runs that have not ended, the one it stopped too. The widget says "Stopped at 137" with **Resume 256**: they go
  on in the same count, with the same settings and seeds, whatever you changed in the workflow since. The cross lets them go, with an
  Undo for a few seconds.
- **After Graft was closed, or ended by a crash or a power cut,** the runs you started that had not ended are there again at the
  next start, held in the same way. Nothing starts by itself: Resume does. The run that was going begins again from its start.
  Runs of agents and of the command line are not kept, and of Run Until Stopped only the run that was going.
- **Undo** in the widget takes back the runs you just added, as if they had never been queued.

Esc never stops a run. On the canvas it leaves what is open or selected; while runs go it says once that they go on.

Quitting or closing the window while runs wait or go asks first, and says how many are kept for the next start and how many end.

Queue Another Run (and Queue N More Runs) is in the widget's menu.

## The Queue

The Queue, under the canvas (Window > Queue), has three stages, and a job is in one of them:

- **Running** says which node runs, its step and the time left, with Cancel. A batch also says how many of its runs are done,
  failed and cancelled, the time so far and about how long is left.
- **Up next** has the waiting jobs, numbered: Run next, the up and down arrows and the x change the order or take a job out.
- **History** has the finished jobs by day, also those of earlier sessions (the last 5000 runs), with a picture, how long each
  took and the time of day. A batch keeps its counts when the oldest of its runs leave the list, and a failed run never leaves
  before a successful one of its batch. Failed shows only the failed ones, Clear asks, then empties the list (the saved files stay).

The selected job's details are beside the list (in a panel under 700 px wide they cover it, and the arrow at the top goes
back). A failed job begins with its error: the node's name, the message, Show on Canvas, and Copy for the full text. Then
come the result pictures (a click shows one in Outputs) and the timeline, with one bar per node and the slowest marked; a
click on a node shows it on the canvas. For a batch, the numbers switch between its runs (All or Failed), Previous Failed and
Next Failed go through the failed ones, and Run N Failed Again queues them as a new batch, each with the workflow, inputs and
seeds it had. Run Again does so for one failed run. Both also work after a restart, for runs of 0.1.5 and later. Open Workflow
opens the workflow as it ran in a new tab.

An agent and the Assistant see the same queue and can run a workflow with other values without changing it; each such run shows its values here and keeps them
with its results ([MCP](mcp.md#runs), [The Assistant](assistant.md#runs)).

When a queue of several runs has ended, one notification says how many finished and how many failed. The status bar keeps the
same summary until you open it; a click shows the first failed run.

With the Queue clicked, Up and Down go through the jobs and Enter opens the details, or the workflow when they show.

## Where outputs go

Every save node has a **Folder** field. Empty, it saves into the outputs folder, which the field shows in grey: the
folder's own for a workflow in an opened folder that keeps its outputs, else the one in Edit > Preferences… > General > Outputs
folder. Type a folder or pick one with the button in the field to save somewhere else. A relative folder
(`shots/day 1`) is inside the outputs folder, a missing one is made, and a folder that cannot be written to fails the
node with its path. Outputs lists these folders too, showing only the files Graft wrote there.

In a folder set on the node, saving never replaces a file Graft did not write: the nodes that can overwrite (Save text,
Save image sequence with `overwrite`, Save character) stop with the name of the file in the way. In the outputs folder they
replace any file of that name.

A new outputs folder in Preferences applies to the next run, without a restart.

Merge checkpoints and Bake LoRAs into checkpoint save into `merges` inside the outputs folder. Graft searches that folder for models
by itself, so the new file is in the pickers when the run ends.

## Running from the command line

```sh
graft validate examples/sdxl-vpred-basic.graft
graft run examples/sdxl-vpred-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-vpred-model.safetensors", "kind": "checkpoint"}' --input prompt="a red bicycle leaning on a brick wall" --input steps=20
```

| Option | Meaning |
|---|---|
| `--input name=value` | set an interface input of the workflow |
| `--set node:port=value` | set any input of any node; the value is JSON when it parses as JSON, else text |
| `--target n1` | (repeat for more, or `n1,n2`; `--targets` is the same) run only what these nodes need (`interface`: the interface outputs; images and audio are saved into the outputs folder, text is printed) |
| `--count N` | queue the workflow N times, 1 to 9999: a random seed is new every run, an increment seed goes up by one per run, a fixed seed stays |
| `--each FILES` | run the workflow once per file: a pattern (`'photos/*.png'`), a list with commas, or a `.csv` file with a row per run, whose columns are the workflow's inputs. The outputs carry the name of the file |
| `--watch DIR` | run the workflow for each file that appears in a folder, until Ctrl+C |
| `--each-input name` | the input that gets the file of `--each` or `--watch`, when the workflow has more than one file input |
| `--skip-existing` | with `--each` or `--watch`: skip a file whose outputs are there already. With `--watch` it also runs the files that are in the folder at the start |
| `--out DIR` | write the outputs to this folder (a save node with a folder of its own writes there; a relative one is inside DIR). Change a node's folder with `--set 'n_save:folder="shots"'` |
| `--cache use\|refresh\|off` | use the cache (default), recompute everything and keep that instead, or neither read nor write it |
| `--json` | print one JSON event per line on stdout instead of progress lines |
| `--logs` | also print worker logs and the memory picture |
| `--attach` / `--headless` | send the job to the running app, or always run in this process |
| `--approve sync_environment[=env]` | let this run build a Python environment it needs (`graft env sync` does it ahead) |

Exit codes: 0 done, 1 the run failed, 2 the workflow is invalid, 3 cancelled (Ctrl+C), 4 usage error (also
`graft <name>` when the name is neither a command nor a file). A relative file path given with `--set` or
`--input` (`{"path": "photo.png"}`) is read from the current directory; input files named inside a workflow
(`inputs/photo.png`) are read relative to the workflow file. A `Seed` input takes a plain number
(`--input seed=7`: that seed, fixed). Side-effect nodes run on your own runs without a question; a run an
agent starts over MCP asks first (Preferences > Agents and Approvals, "Agent actions"). The publishing nodes read the
variables Graft keeps (`graft vars list`, `set` and `remove`; [Variables and secrets](variables.md)).

`graft validate` prints every problem with its node and port (`error[model.missing] n_ckpt.ckpt: ...`) and
exits 2 when there is an error; `--json` prints the same as a list. It makes the checks `graft run` makes
before it starts, so a workflow that validates is not refused, and it says what the app says of a workflow
[from elsewhere](variables.md#a-workflow-from-someone-else): its files outside its folder are missing until
they are located, while `graft run` reads them and lists them on stderr. `graft run` prints the same warnings (a
changed bank file, `bank.hash_changed`) before it runs. What a node warns about during the run, such as a
setting that had no effect, is printed as `<node>: warning: ...`.

## Workflows inside images

Every PNG that Save Image writes carries the workflow that made it and a run manifest (models with their
hashes, seeds, timings). Drop such a PNG on the app to open its workflow, or extract it:

```sh
graft graph from-png ~/.local/share/graft/outputs/sdxl-basic_00001.png -o ~/restored.graft
graft validate ~/restored.graft
```

`graft run` and `graft validate` also take the PNG itself.

Who gets such a PNG gets the workflow and its settings with it. To give away a picture without them, use Copy in Outputs, which copies
the picture alone.

## What made an output

Graft remembers the workflow, prompt, seeds and models of every output, whatever its kind: Outputs shows them, compares two outputs by
them and opens the workflow again. It keeps them in its own data folder (`output-records`), so your outputs folder holds only
outputs. A run takes a few kB there. The details follow an output that you move or copy in Graft, or rename, move or copy in your file
manager, and come back with it from the trash. When another program changes the file, they are no longer shown. They go 30 days after
the file is gone; those of files on a disk that is not connected stay.

To have them beside each output as well, turn on **Save a details file beside each output** in Preferences > General. Each saved
file then gets a `<file>.graft-manifest.json`. That is useful to share a clip, sound or 3D model together with its workflow, and for other
programs that read it. It holds from the next run on. The same in the config file, or with `graft storage details-files on`:

```toml
[outputs]
details_file = true   # off unless you turn it on
```

Like the record and the PNG, a details file names models by name and hash, never by where they are on your disk.

Graft up to 0.1.5 wrote these files always. They keep working where they are. **Tidy Up…** in Preferences > General says how many there are and how
large they are, takes each one into Graft's own records, checks that it reads back the same, and moves the file to the trash. It
leaves files that are not Graft's, and those whose output is gone or was changed.

## Sharing a workflow

A workflow records the plugins its nodes come from (`requires.plugins`: source, version and commit for git
plugins). Opening it where a plugin is missing offers to install exactly that version; from the command line,
`graft plugin sync <workflow>` does the same. What came with Graft itself is never offered: a workflow saved with another version of Graft just opens, and
for a node this Graft does not have the message names the version that has it. Nothing in the workflow is lost meanwhile, also when you save it.

To hand a workflow to someone together with the files it reads (input images, masks, wildcard banks), export
a bundle, a zip file or a new folder:

```sh
graft graph export examples/sdxl-basic.graft ~/sdxl-basic.zip
graft graph import ~/sdxl-basic.zip
```

`import` unpacks next to the zip (or `--into DIR`) and prints the path of the workflow inside. In the app
these are File > Export Workflow and File > Open. File > Export Workflow with Plugin Sources (and
`graft graph export --vendor-plugins`) also packs the source of every git plugin the workflow uses, for when a
repository cannot be reached: the app then asks whether to use the copy ([Plugins](plugins.md)). A workflow that uses assets asks what becomes of them: `--assets include` packs their files and descriptions,
`--assets leave-out` only their names and fingerprints ([Assets](assets.md#another-pc-and-sharing)). Model files are never put in a bundle; the workflow names them by name and hash.

## The examples

The `examples/` folder holds reference workflows. Their model inputs name a kind, an architecture and a file-name
pattern, not a file: opening, validating or running one fills each loader with an installed file of that kind
([types.md](contracts/types.md)). Pick another file in the loader, or use `--set`, as above.

| File | Shows |
|---|---|
| `sdxl-basic` | the smallest SDXL text-to-image graph |
| `sdxl-hires-fix` | SDXL with a latent upscale and a second pass |
| `sdxl-vpred-basic` | a v-prediction SDXL graph with an interface (prompt, seed, steps, CFG) |
| `sdxl-vpred-ztsnr` | v-prediction with zero-terminal SNR |
| `sdxl-vpred-full` | LoRAs, wildcards, hires fix, face detailer, tiled upscale and a LUT |
| `retry-single-face` | Retry: accept an attempt only when the detector finds exactly one face |
| `dust-laptop-joints` | Dust 9B (non-commercial licence) writes a Sand3D program with a hinge for a laptop sized by its bounding box; Retry keeps the first program that runs, and the hinge goes into the GLB and the `.usda` (this example has not been run with the model) |
| `flux-schnell-fp8-offload` | FLUX.1 schnell in fp8, sequential offload, T5 on the CPU, 4 steps |
| `flux-dev-gguf-q4ks` | FLUX.1 dev from a Q4_K_S GGUF transformer |
| `flux-dev-gguf-sdxl-detail` | a FLUX base pass, an SDXL face detail pass and a model upscale |
| `flux-free-vram-sdxl` | a FLUX base pass, Free VRAM, then an SDXL img2img refine |
| `flux-inpaint` | FLUX masked inpainting with a grown, feathered mask |
| `flux-krea-dev` | FLUX.1 Krea dev at 1024x1024, 28 steps, guidance 4.5 |
| `flux-kontext-edit` | FLUX.1 Kontext dev edits a picture from an instruction |
| `flux-speed-lora` | FLUX.1 dev with a published speed LoRA at 8 steps |
| `zimage-turbo` | Z-Image Turbo at 1024x1024, 9 steps, CFG 1 |
| `zimage-turbo-lora` | Z-Image Turbo with a Z-Image LoRA at strength 0.8 |
| `sdxl-lora` | SDXL with one LoRA |
| `sdxl-lora-stack` | SDXL with a LoRA Stack node |
| `sd15-basic` | the smallest Stable Diffusion 1.5 text-to-image graph |
| `zimage-turbo-nag` | Z-Image Turbo with NAG guidance, giving a negative prompt at CFG 1 |
| `krea-2-turbo` | Krea 2 Turbo, few steps |
| `krea-2-raw-turbo-lora` | Krea 2 Raw text to image with the Turbo LoRA |
| `krea-2-raw-apg` | Krea 2 Raw with APG guidance |
| `qwen-image-21-turbo` | Qwen-Image 2.1 Turbo text-to-image |
| `qwen-image-21-turbo-lora` | Qwen-Image 2.1 with a step LoRA |
| `qwen-image-21-edit` | Qwen-Image 2.1 edit with condition images |
| `qwen-image-21-vae-alpha` | an image with alpha through the Qwen-Image 2.1 RGBA VAE |
| `qwen-image-vae-round-trip` | a Qwen-Image VAE (Wan 2.1 architecture) encode and decode round trip |
| `folder-batch` | Load Images from Folder: one run per image of a folder |
| `model-merge` | two SDXL checkpoints merged half and half, and a LoRA baked into the first one; both new files land in `merges` in the outputs folder |
| `image-scale-letterbox` | Scale Image to a size with letterbox bars |
| `image-scale-megapixels` | Scale Image to a megapixel count |
| `anima` | Anima base text to image at 1024x1024: Qwen3 0.6B prompt and negative, 30 er_sde steps, CFG 4.5 |
| `anima-lllite` | Anima following a Depth Anything 3 depth map through an Anima ControlNet-LLLite depth patch, CFG 4.5 |
| `anima-turbo` | An Anima turbo model or a turbo-style merge: 12 Euler steps at CFG 1 |
| `birefnet-remove-background` | BiRefNet: a hard mask and a soft matte with cleaned edge colours, previewed over the picture |
| `flux-dev-attention-backends` | FLUX.1 dev with a chosen attention backend: FLUX.1 dev fp8, 1024x1024, 20 Euler steps, with Model attention between the loader and the sampler |
| `flux-dev-compile-blocks` | FLUX.1 dev with compiled blocks: FLUX.1 dev fp8, 1024x1024, 20 Euler steps, with Compile model (blocks) between the loader and the sampler: one compiled function serves every double and single block, so only the first run pays the compile time |
| `flux-dev-step-cache` | FLUX.1 dev with a step cache: FLUX.1 dev fp8, 1024x1024, 28 Euler steps, fixed seed, with Step cache (First Block Cache, threshold 0.12) between the loader and the sampler: on steps where the first double block changes little the remaining blocks are skipped and their cached residual is added |
| `flux-pulid` | FLUX.1 dev PuLID, keep a face: A reference face is rendered first (FLUX.1 dev, fixed seed); Apply PuLID (v0.9 for FLUX, weight 1.0) keeps that face in a new scene, without CFG |
| `flux-redux-variation` | FLUX.1 dev Redux, variations of a picture: FLUX.1 dev with the Redux style model: a picture goes through SigLIP and Redux and its 729 tokens join the (empty) prompt, so FLUX draws a variation of it. 20 Euler steps, distilled guidance 3.5, strength 1.0 (try 0.5 for a looser variation, or attn_bias) |
| `flux2-dev` | FLUX.2 dev from a Q3 GGUF with the Mistral-Small-3 text encoder (4-bit), guidance 4, 20 steps |
| `flux2-klein-4b` | FLUX.2 klein 4B: Qwen3-4B text encoder, 1024x1024, 4 steps at CFG 1 |
| `flux2-klein-9b-gguf` | FLUX.2 klein 9B from a Q4_K_M GGUF with the Qwen3-8B text encoder, 4 steps |
| `flux2-klein-edit` | FLUX.2 klein two-reference edit: two pictures as references 1 and 2 (`input/source.png` and a crop of it) |
| `flux2-vae-roundtrip` | A picture through the FLUX.2 VAE and its small-decoder variant (encode, decode, save both) |
| `flux3-klein` | FLUX 3 Image Klein (distilled, Q4_K_M GGUF): Qwen3-VL-4B text encoder, FLUX.2 VAE, 1024x1024, 16 steps at CFG 1 |
| `flux3-klein-base` | FLUX 3 Image Klein base (Q4_K_M GGUF): 50 steps at CFG 3.5 with an empty negative prompt |
| `flux3-klein-edit` | FLUX 3 two-reference edit (`input/source.png` and a crop of it) with a layout box that adds an element |
| `flux3-upsampler` | The FLUX 3 prompt upsampler expands a request and an edit instruction (from the first picture, kept whole and cropped back), both rendered |
| `image-captions` | Describe (Qwen3-VL), Caption (Florence-2) and Tag image (WD tagger) of one picture, saved as a `.txt` beside the saved picture and as numbered text files |
| `krea-2-edit` | Krea 2 Turbo with a Krea 2 edit LoRA edits `input/source.png` from an instruction (grounded prompt, reference fitted to the output) |
| `moss` | MOSS-Image text to image, 28 steps: MOSS-Image SFT text to image at 1024x1024: Qwen3.5-9B prompt and negative, 28 Euler steps on the simple schedule (sigma shift 5), CFG 3 with the negative side skipping block 22, the FLUX.2 VAE, fixed seed |
| `moss-edit` | MOSS-Image edit a picture, fixed seed: Edit one picture with the MOSS edit LoRA on MOSS-Image SFT: the source scaled to one megapixel and encoded, added as the reference of both the prompt and the negative (reference tokens at t = 0, attending only to themselves), the output the size of the source (its latent at denoise 1), 30 Euler steps at CFG 4 with the negative side skipping block 22 |
| `ideogram-4.6-2-step-lora` | Ideogram 4.6 dev with the 2-step DMD2 LoRA: its own schedule at 2 steps, no guidance, 1024x1024 (licence with a revenue limit) |
| `ideogram-4.6-3-step-lora` | Ideogram 4.6 dev with the 3-step eDMD LoRA: 3 steps, no guidance, 1824x1024 (licence with a revenue limit) |
| `ideogram-4.6-magic-prompt` | the Ideogram 4.6 magic prompt (its LoRA on the Qwen3-VL-8B) writes the JSON caption of a short prompt, drawn at 2048x2048 in 12 steps and saved beside the picture (licence with a revenue limit) |
| `ideogram-4.6-outpaint-lora` | Ideogram 4.6 dev with the outpaint LoRA at 0.5: `input/fox.jpg` on a gray 1600x736 canvas as the reference, the gray filled with more of the scene, snapback puts the picture's pixels back (licence with a revenue limit) |
| `ideogram-4.6-upscale-lora` | Ideogram 4.6 dev with the restore LoRA: `input/speaker-low-res.jpg` at one megapixel as the reference, redrawn sharp at 2656x1488 (licence with a revenue limit) |
| `prompt-enhancer-qwen-image-21` | the Qwen-Image 2.1 prompt enhancer rewrites a short prompt (greedy), saved with Save text |
| `qwen-image` | Qwen-Image 2512 (Q4_K_M GGUF) at 1024x1024, 30 steps, true CFG 4, the transformer at a 12 GB VRAM budget |
| `qwen-image-21-fun-controlnet` | Qwen-Image 2.1 Turbo following a Depth Anything 3 depth map through the Qwen-Image 2.1 Fun ControlNet Union patch |
| `qwen-image-edit` | Qwen-Image-Edit 2511 (Q4_K_M GGUF) edits a picture by instruction at about 1 MP in its aspect, 20 steps, true CFG 4 |
| `qwen-image-edit-two-images` | Qwen-Image-Edit 2511 combines two pictures (Picture 1, Picture 2) by instruction |
| `qwen-image-fun-controlnet` | Qwen-Image 2512 (Q4_K_M GGUF) following a canny map through the 2512 Fun ControlNet Union patch on both prompts, true CFG 4 |
| `qwen-image-layered` | Qwen-Image-Layered splits a picture into 4 RGBA layers at the 640 bucket, 30 steps; one transparent PNG per layer |
| `qwen-image-lightning` | Qwen-Image text to image with the Lightning LoRA, 8 steps: 8 steps, CFG 1, fixed shift mu = ln 3 (set the LoRA file) |
| `regional-flux-schnell` | FLUX.1 schnell regional prompts, two characters: FLUX.1 schnell fp8 (4 euler steps, one pass) with regional conditioning: a scene prompt and one prompt per half, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the scene prompt fills what the masks leave. 1024x1024, fixed seed |
| `regional-sdxl` | SDXL regional prompts, two characters: sdxl-basic with regional conditioning: a background prompt for the scene and one prompt per half of the picture, each limited by a feathered rectangle mask (Conditioning set mask) and joined with Combine conditioning; the background fills what the masks leave. 1024x1024, 30 dpmpp_2m karras steps, CFG 6, fixed seed |
| `regional-zimage-area` | Z-Image Turbo regional prompts, one area: Z-Image Turbo (9 euler steps, CFG 1) with an area entry: the scene prompt covers the picture and a second prompt is limited to the right 40% (Conditioning set area (percent)); the model runs that prompt on the cropped latent and pastes it back with a soft edge. 1024x1024, fixed seed |
| `sam3-segment` | SAM 3: every instance of a text prompt, and an exemplar box with a negative point, previewed as mask overlays |
| `sam3-track-video` | SAM 3: find an object on one frame of `input/pan.mp4` and follow it both ways |
| `sdxl-detail-daemon` | SDXL with a Detail daemon (amount 0.3) on the model and its schedule curve saved; set the amount to 0 for the plain render |
| `sdxl-detail-pass` | SDXL group image, SAM 3 finds the people, Detail Pass redraws each at denoise 0.4, then a 2x upscale colour matched back (needs a SAM 3 file) |
| `sdxl-instantid` | SDXL InstantID, keep a face: A reference face is rendered first (SDXL, fixed seed); Apply InstantID then keeps that face in a new scene (IP-Adapter identity tokens at 0.8 and the IdentityNet on the face keypoints at 0.8) |
| `sdxl-named-wires` | SDXL text to image with named wires: sdxl-basic with the checkpoint's model, clip and vae carried by Set and Get (named wires) instead of long links: it compiles to the same plan as the wired graph |
| `sdxl-prompt-schedule` | SDXL with a scheduled prompt (`[cabin:castle:0.4]`) and a Variation seed at strength 0.15 |
| `sdxl-pulid` | SDXL PuLID, keep a face: A reference face is rendered first (SDXL, fixed seed); Apply PuLID (v1.1, fidelity, weight 1.0) keeps that face in a new scene |
| `sdxl-step-cache` | SDXL with a step cache: sdxl-basic, 30 dpmpp_2m karras steps at CFG 6 and a fixed seed, with Step cache (TeaCache, threshold 0.1) on the model: while the estimated change of the UNet output (its input change times the rate measured between computed calls) stays under the threshold the call is skipped and the last denoised estimate is reused |
| `sensenova-u1.6-4-step-lora` | SenseNova U1.6 with the release's 4-step LoRA (ComfyUI names) at strength 1: 4 steps at CFG 1, the model card's quick-start prompt at 4 megapixels, 4:3 |
| `sensenova-u1.6-8-step-lora` | SenseNova U1.6 with the 8-step LoRA (Comfy-Org) at strength 1: 8 steps at CFG 1, the model card's quick-start prompt at 4 megapixels, 4:3 |
| `sensenova-u1.6-self-correct` | SenseNova U1.6 self-correction: a concert poster titled MIDNIGHT JAZZ, the model's critique of it (shown on the node) and the revised poster, both saved; 50 steps, CFG 4, 9:16 |
| `zimage-turbo-dype-2048` | Z-Image Turbo text to image at 2048x2048 with DyPE: Z-Image Turbo text to image at 2048x2048 (four times its native area), twice from the same seed: once plain and once through DyPE (YaRN, base 1024, kappa = t^2), so the two pictures show what the position extrapolation changes: one composition instead of repeated or stretched subjects. 9 Euler steps, simple schedule, CFG 1; Qwen3-4B text encoder and the FLUX.1 autoencoder |
| `zimage-turbo-fun-controlnet` | Z-Image Turbo following the canny edges of `input/source.png` through the Fun ControlNet Union 2.1 lite patch (Apply control patch, strength 0.75) |
| `flux2-dev-fun-controlnet` | FLUX.2 dev (Q3 or Q4 GGUF or fp8, memory mode auto: the transformer partly resident, the rest streamed) following a Depth Anything 3 depth map of input/source.png through the FLUX.2 dev Fun ControlNet Union patch (Apply control patch, strength 0.75): Mistral-Small-3 text encoder, 1024x1024, 20 steps at guidance 4 (CFG 1), FLUX.2 VAE. The control map is saved beside the picture. |
| `h3-continue` | Continues a clip (input/fox-walk.mp4, 81 frames at 640x384 without sound; or the output of the h3-t2va example) by FL2VA: its last frame is the first keyframe of a new 640x384, 124-frame clip with sound, 20 steps at CFG 1, joined after it without the repeated frame. |
| `h3-fl2va` | MiniMax H3 FL2VA: input/source.png cropped to the canvas aspect as the first keyframe and a closer centre crop of it as the last one (Frame guide nodes at frames 0 and -1), a 4-step FL2V turbo LoRA, 448x256, 90 frames at 24 fps with stereo 32 kHz sound, 4 steps at CFG 1. The keyframes are read by the Qwen3-VL encoder (vision blocks before the prompt) and encoded by the video VAE as the anchors of the run. |
| `h3-fun-controlnet` | MiniMax H3 text to video with sound following a depth video through the MiniMax H3 Fun ControlNet Union 2.0 patch: the depth map of input/source.png (Depth Anything 3) moved by its own depth for a 124-frame dolly-in (Parallax) as the control frames, encoded by the H3 video VAE (Apply control patch, strength 0.8); 640x384, 124 frames at 24 fps (5.2 s) with stereo 32 kHz sound, 20 steps at CFG 1. The depth video is saved beside the clip. |
| `h3-image-edit` | MiniMax H3-Image edit a picture: input/source.png as Picture 1, read by the Qwen3-VL encoder (a vision block) and by the VAE (a reference latent at its own size), the prompt refers to it as Picture 1; 2048x2048 canvas, 6 fixed steps, no guidance. |
| `h3-image-vae-roundtrip` | Encode a picture with the MiniMax H3-Image VAE and decode it again at 2048x2048 (spatial tiling on, as upstream), next to the scaled input: a check of the VAE alone, no diffusion model. |
| `h3-image` | MiniMax H3-Image (step-distilled, w4a8 or another single file): the Qwen3-VL-32B text encoder (unloaded after the prompt), 2048x2048, its own 6-step grid with one output head per step, no guidance and no negative prompt, H3-Image VAE. |
| `h3-ref2va-turbo` | The h3-ref2va example with the 4-step Ref2V turbo LoRA at 4 steps: input/source.png as Picture 1, 3 s of input/speech.wav as Audio 1, 640x384, 124 frames, CFG 1. |
| `h3-ref2va` | MiniMax H3 Ref2VA (its own transformer file): input/source.png as Picture 1 and 3 s of input/speech.wav as Audio 1 (MiniMax H3 reference nodes, in that order), 640x384, 124 frames at 24 fps with stereo 32 kHz sound, 20 steps at CFG 1. The picture is read by the Qwen3-VL encoder (a vision block after "<Picture 1>: ") and encoded by the video VAE at the clip's pixel area; the speech is encoded by the audio VAE; both anchor the whole run. |
| `h3-t2va` | MiniMax H3 (T2VA, guidance-distilled; GGUF or another single file) with the Qwen3-VL-32B text encoder (unloaded after the prompt): 448x256, 90 frames at 24 fps (3.75 s) with stereo 32 kHz sound, 20 steps at CFG 1 (video on a sigma shift of 12, sound on 3, one pass per step), decoded by the H3 video VAE and the H3 audio VAE into one MP4. No negative prompt. |
| `ltx-2.5-audio-to-video` | Video made for a given sound: the audio clip is encoded by the LTX audio VAE and joined with the video part of an empty LTX-2.5 latent; Audio-video part sampling (part audio, denoise 0) keeps the audio as it is while the video is generated to follow it. 768x512, 121 frames at 24 fps (5.04 s of audio), 8 distilled steps at CFG 1; the saved MP4 carries the original sound. The sound is input/drums.flac, a drum beat; pick your own on Load audio. |
| `ltx-2.5-dfr` | DFR text to video with sound: stage 1 at 384x256 generates the clip (49 frames at 24 fps) with one extra keyframe at every segment border; the spatial upscaler doubles the canvas and its keyframes and stage 2 refines it at 768x512; one temporal round doubles the frames (97 at 48 fps) in tiles cut on the keyframe seams, the stage-1 sound frozen; the canvas is doubled again with the keyframes rebuilt as pictures, and the spatial epilogue refines 1536x1024 in 2 x 2 x 2 tiles with the keyframes pinned. LTX DFR trim cuts the padded canvas before decoding. |
| `ltx-2.5-i2v-two-stage` | Image to video with sound: the picture is the first frame (strength 1, re-compressed at H.264 CRF 18 as LTX was trained). Stage 1 samples 768x512, 49 frames, 8 distilled steps; the spatial latent upscaler doubles it to 1536x1024 and stage 2 refines on the last three distilled sigmas (0.909375, 0.725, 0.421875) with the picture placed again at the new size. The picture is input/fox.jpg; pick your own on Load image. |
| `ltx-2.5-ic-lora-control` | Video with sound that follows a control video: an LTX-2.5 IC-LoRA (canny, depth or pose; pick the file on Load LoRA) is applied to the model, and the control video (already a canny, depth or pose video that matches the LoRA) goes in as a Frame guide with role control, shown to the model beside the clip by LTX frame guides (at 1/downscale of the clip's size, which the LoRA's reference_downscale_factor sets when it records one). 768x512, 49 frames at 24 fps, 8 distilled steps at CFG 1. The control video is input/depth.mp4, the depth map of the dance in input/driving.mp4; pick your own on Load video. |
| `ltx-2.5-t2v-distilled` | LTX-2.5 22B distilled (GGUF) with the Gemma 4 12B text encoder: 768x512, 49 frames at 24 fps with matching audio, 8 steps at CFG 1 on the saved distilled schedule, decoded by the LTX video VAE and the audio VAE (48 kHz stereo) into one MP4. The negative prompt is not used at CFG 1. |
| `ltx-2.5-video-to-audio` | Sound made for a given video: the clip (121 frames at 768x512, 24 fps) is encoded by the LTX video VAE and joined with the audio part of an empty LTX-2.5 latent; Audio-video part sampling (part video, denoise 0) keeps the video as it is while the audio is generated to follow it. 8 distilled steps at CFG 1; the saved MP4 is the original frames with the new sound. The video is input/driving.mp4; pick your own on Load video. |
| `sana-video-2.5-4-step` | SANA-Video 2.5 few-step model on its saved 4-step sigmas, no guidance: 1344x768, 5 s at 24 fps with 32 kHz stereo sound, decoded by the LTX-2.5 video VAE and the MiniMax H3 audio VAE into one MP4 (few-step files: MiniMax H3 Community License) |
| `sana-video-2.5-base` | SANA-Video 2.5 base model as released: 30 stochastic steps (flow_renoise, eta 0.6) on the uniform grid at shifts 12 / 3, video guidance 3 then 6 with rescale 0.7, sound guidance 7, the empty prompt as the negative |
| `sana-video-2.5-dialogue` | SANA-Video 2.5, the release card's restaurant kitchen prompt: two shots, two speakers with a line each, 10 s at 1344x768, 8 steps |
| `parallax-from-depth` | Turns one still into a short camera move: Depth Anything 3 makes the depth map and Parallax (video) renders a slow dolly in with real parallax; the background that the move uncovers is continued from what is around it. The picture is input/source.png; pick your own on the Load image node. Needs a Depth Anything 3 model.safetensors. |
| `reframe-follow-person` | Finds the person in every frame of a clip (a segmentation detector run once per frame through Map), turns the per-frame masks into a batch and crops the clip to 9:16 with a smoothed window that follows them; also saves the clip cropped to 1:1 for comparison. The clip is input/driving.mp4; pick your own on the Load video node. Needs a detector model with a person class. |
| `sdxl-pick` | Four SDXL candidates stop at Pick. Pick one (or several) by number and run again: the sampler and decode come from the cache and only the picked image is saved. |
| `wan-humo-1.7b` | HuMo 1.7B: input/speaker.jpg as the reference picture and input/speech.wav (its first 4 s) for a 97-frame 832x480 clip at 25 fps, 50 UniPC steps, text scale 7, audio scale 7.5, image scale 4; Whisper-large-v3 audio features; the reference frame is trimmed before decoding and the speech is muxed into the mp4. |
| `wan-humo-17b` | HuMo 17B: input/speaker.jpg as the reference picture and input/speech.wav (its first 4 s) for a 97-frame 832x480 clip at 25 fps, 30 UniPC steps, text scale 5, audio scale 5.5; Whisper-large-v3 audio features; the reference frame is trimmed before decoding and the speech is muxed into the mp4. |
| `wan21-flf2v-14b` | Wan 2.1 first and last frame to video, 832x480: a 33-frame clip at 832x480 from input/source.png (first frame) to its centre crop (last frame: a push-in), both pictures' CLIP ViT-H features, 20 UniPC steps at CFG 5 (shift 16); saved as mp4 at 16 fps. |
| `wan21-i2v-14b-streamed` | Wan 2.1 I2V 14B (any file: the scaled fp8 release works) with a 10 GB VRAM budget, so most of the 14B model streams block by block: input/fox.jpg as the first frame of a 33-frame clip at 832x480 with its CLIP ViT-H features, 20 UniPC steps at CFG 5 (shift 5); saved as mp4 at 16 fps. The run log gives the streaming plan. |
| `wan21-infinitetalk-14b` | InfiniteTalk (single speaker) on Wan 2.1 I2V 14B 480p: a reference picture (input/speaker.jpg) speaks a speech clip (input/speech.wav, about 6 s of one voice), two 81-frame clips at 832x480 and 25 fps, the second continuing from the first one's last 9 frames (153 frames in all), 20 Euler steps at text guidance 5 and audio guidance 4 (shift 7), chinese-wav2vec2-base speech features, the Wan 2.1 VAE; the speech is muxed into the mp4. |
| `wan21-magref-references` | Wan MAGREF: input/speaker.jpg as the subject on the reference canvas, in a close shot, 33 frames at 832x480 (9 latent frames), 20 UniPC steps at CFG 5, sigma shift 3, umT5-XXL prompt and the release's negative prompt, CLIP ViT-H on the canvas; saved as mp4 at 16 fps. |
| `wan21-scail2-animate` | SCAIL-2 animation: the character of input/character.jpg (its mask from Remove background) moves as the first 33 frames of input/driving.mp4 show: the clip itself drives the character, with the mask of its person from Remove background; 704x704, 30 UniPC steps at CFG 5 (shift 3), empty negative prompt, saved as mp4 at 16 fps. Use your own by choosing a full-body picture of a person and a clip of one person moving. Needs graft.detect and graft.media, a BiRefNet file and CLIP vision H. |
| `wan21-scail2-long` | SCAIL-2 animation of a 61-frame clip in two 33-frame segments, as SCAIL-2's own long-clip sampling: the character of input/character.jpg (its mask from Remove background) moves as the first 61 frames of input/driving.mp4 show: the clip itself drives the character, with the mask of its person from Remove background. The second segment starts at clip frame 28 with the first segment's last 5 decoded frames as clean history; its first 5 frames are trimmed and the two segments joined. 704x704, 30 UniPC steps at CFG 5 (shift 3), empty negative prompt, 16 fps. Use your own by choosing a full-body picture of a person and a clip of one person moving. Needs graft.detect and graft.media, a BiRefNet file and CLIP vision H. |
| `wan21-t2v-1.3b` | Wan 2.1 T2V 1.3B: 33 frames at 832x480 (9 latent frames), 20 UniPC steps at CFG 6 on the 1.3B schedule (shift 8), umT5-XXL prompt and the release's negative prompt, the Wan 2.1 VAE; saved as mp4 at the model's 16 fps. |
| `wan21-vace-1.3b` | Wan 2.1 VACE 1.3B: input/fox.jpg is the reference picture and becomes a 33-frame dolly-in depth video (Depth Anything 3 + Parallax) that drives the motion; 832x480, 20 UniPC steps at CFG 5 (shift 16), the reference frame trimmed after sampling, saved as mp4 at 16 fps next to the depth video. Needs graft.control, graft.utils and graft.media, a Depth Anything 3 model. |
| `wan21-video-vae-tiling` | Encodes 49 frames of a clip at 832x480 with the Wan 2.1 / Qwen-Image VAE (13 latent frames) and decodes the same latent twice: with the default memory plan, and one latent frame per chunk in 256 px spatial tiles. Both decodes and the input are saved (mp4, quality 100, yuv444p) for a PSNR comparison; the run log gives each plan and time. The clip is input/driving.mp4; pick your own on the Load video node. |
| `wan22-animate-14b` | Wan 2.2 Animate 14B: the character in input/character-close.jpg performs the motion of a driving clip (input/driving-close.mp4, one person) at its own frame rate: YOLOv10m + ViTPose-H (ONNX) give the pose and 512x512 face videos, one 77-frame segment at 832x480, 20 DPM++ steps at CFG 1 (shift 5), the CLIP ViT-H features of the character, the Wan 2.1 VAE. |
| `wan22-fun-control-5b` | Wan 2.2 Fun Control 5B: input/fox.jpg becomes a 33-frame dolly-in clip (Depth Anything 3 + Parallax), its depth video drives the motion and the still is the reference picture; 832x480, 25 Euler steps at CFG 6 (shift 5), saved as mp4 at 24 fps next to the depth video. Needs graft.control, graft.utils and graft.media, a Depth Anything 3 model.safetensors. |
| `wan22-fun-vace-a14b` | Wan 2.2 VACE Fun A14B (high- and low-noise experts, hand-off at 0.875): the person of input/character.jpg moves as the first 33 frames of input/driving.mp4 show, through a DWPose pose video; 832x480, 20 Euler steps at CFG 5 (shift 12), the reference frame trimmed after sampling, saved as mp4 at 16 fps next to the pose video. Use your own by choosing a full-body picture of a person and a clip of one person moving. Needs graft.control and graft.media and the DWPose ONNX files. |
| `wan22-i2v-a14b-4-step` | Wan 2.2 I2V A14B (the two Q4_K_M GGUF experts work) with the lightx2v 4-step LoRA on each expert: input/fox.jpg as the first frame of a 33-frame clip at 832x480, 4 Euler steps at CFG 1, the hand-off to the low-noise expert at model time 0.9 (2 + 2 steps at shift 5); saved as mp4 at 16 fps. |
| `wan22-s2v-14b` | Wan 2.2 S2V 14B: a reference picture (input/speaker.jpg) speaks a speech clip (the first 3 s of input/speech.wav): 48 frames at 832x480 and 16 fps, 20 UniPC steps at CFG 4.5 (shift 3), wav2vec2-large speech features, the release's negative prompt, the Wan 2.1 VAE; the speech is muxed into the mp4. |
| `wan22-ti2v-5b-image-to-video` | Wan 2.2 TI2V 5B (any file: the Q8_0 GGUF works): input/fox.jpg becomes latent frame 0 of a 41-frame clip at 1280x704 on the 48-channel Wan 2.2 latent (11 latent frames), kept clean while the rest is generated; 20 UniPC steps at CFG 5 (shift 5); saved as mp4 at 24 fps. |
| `wan22-vae-round-trip` | Encodes a picture at 1280x704 with the Wan 2.2 VAE (48 channels, x16) and decodes the same latent twice: whole, and in 512 px tiles with 128 px overlap. The run log gives each decode's plan (tiles, chunk length, memory estimate) and time; compare both outputs with the input and with each other. |

Each image family also ships text to image, image to image, hires fix and tiled upscale templates, and each video family its text to video, image to video and first and last frame templates (the Templates
tab, or the Start page). Image to image and tiled upscale start from your picture: pick it in Load Image. Family pages with files, nodes, defaults and limits are in [families](families/).

The built-in packs ship more under `python/plugins/*/examples/` (ControlNet, IP-Adapter, video and audio). The audio packs
bring `ace-step-text2music-repaint-extract`, `ace-flash-streamed-song`, `yue2-song`, `minimax-music3-song`, `stable-audio-3-proof` and `moss-sfx-chinese-and-ambience`
(`graft-music`), `stems-vocals` and `stems-demucs-karaoke` (`graft-stems`), `mmaudio-sound-for-video` (`graft-mmaudio`), and
`kokoro-voices`, `chatterbox-clone`, `qwen3-tts-voices`, `voxcpm2-clone`, `omnivoice-languages`, `whisper-subtitles` and `cohere-align-lyrics` (`graft-tts`). Templates for the audio families
(`ace-step-song`, `ace-flash-song`, `yue2-song`, `minimax-music3-song`, `stable-audio-3-music`, `moss-sound-effect`, `stems-vocals`, `stems-demucs-karaoke`,
`mmaudio-sound-for-video`, `kokoro-speech`, `chatterbox-clone`, `qwen3-tts-clone`, `voxcpm2-voice-design`, `omnivoice-clone`, `whisper-subtitles`, `cohere-transcribe-subtitles`) are in Library sidebar > Templates.

### 3D and restoration

The 3D packs (`graft-3d`, `graft-sand3d`) and the restoration pack (`graft-restore`) bring these:

| File | Shows |
|---|---|
| [`trellis2-image-to-glb-512`](../python/plugins/graft-3d/examples/trellis2-image-to-glb-512.graft) | TRELLIS.2 at 512: a PNG of an object with a transparent background to a textured GLB (500,000 faces, 2048 px textures) |
| [`trellis2-image-to-glb-1024`](../python/plugins/graft-3d/examples/trellis2-image-to-glb-1024.graft) | the same through the 1024 cascade, for finer shape and texture |
| [`trellis2-decode-512`](../python/plugins/graft-3d/examples/trellis2-decode-512.graft) | the 512 pipeline up to the decoders: the full surface with its colours on the vertices |
| [`trellis2-structure-512`](../python/plugins/graft-3d/examples/trellis2-structure-512.graft) | the first stages only: which voxels the object fills, saved as a blocky GLB |
| [`pixal3d-image-1024`](../python/plugins/graft-3d/examples/pixal3d-image-1024.graft) | Pixal3D from one picture to a textured GLB, through the 1024 cascade |
| [`pixal3d-multiview-1024`](../python/plugins/graft-3d/examples/pixal3d-multiview-1024.graft) | the same from four views of one object (the release's example views) |
| [`direct3d-v3-clay-render`](../python/plugins/graft-3d/examples/direct3d-v3-clay-render.graft) | Direct3D-V3: Qwen-Image 2.1 Turbo redraws a picture as a clay render (non-commercial licence), and Direct3D-V3 refines TRELLIS.2's mesh of the object guided by it |
| [`hunyuan3d-shape`](../python/plugins/graft-3d/examples/hunyuan3d-shape.graft) | Hunyuan3D 2.1: picture to an untextured GLB |
| [`hunyuan3d-paint`](../python/plugins/graft-3d/examples/hunyuan3d-paint.graft) | Hunyuan3D 2.1: picture to shape, then painted from six views and baked to a textured GLB |
| [`sharp-camera-move`](../python/plugins/graft-3d/examples/sharp-camera-move.graft) | Apple Sharp: a photo to a splat, filmed by the release's camera move in metres, and saved as PLY (research-only weights) |
| [`flito-cut-out-png`](../python/plugins/graft-3d/examples/flito-cut-out-png.graft) | Apple FLiTo: a cut-out PNG to a splat (PLY) and a mesh (GLB) from one load (research-only weights) |
| [`splat-polish-from-rings`](../python/plugins/graft-3d/examples/splat-polish-from-rings.graft) | a trained splat rendered on camera rings, matted again and fine-tuned on them |
| [`sand3d-nature-jelly-ear`](../python/plugins/graft-sand3d/examples/sand3d-nature-jelly-ear.graft) | Sand3D: a program from Sandflow/sand3d-nature (CC BY 4.0, credit Sandflow) to a GLB and a `.usda`: a jelly ear fungus |
| [`sand3d-cad-boss-plate`](../python/plugins/graft-sand3d/examples/sand3d-cad-boss-plate.graft) | the same from Sandflow/sand3d-cad (CC BY 4.0, from Zero-To-CAD): a plate with bosses |
| [`sand3d-articraft-yaw-module`](../python/plugins/graft-sand3d/examples/sand3d-articraft-yaw-module.graft) | the same from Sandflow/sand3d-articraft (CC BY 4.0, from Articraft Data): a rotary module with one revolute joint, kept in the USD |
| [`seedvr2-upscale-image`](../python/plugins/graft-restore/examples/seedvr2-upscale-image.graft) | SeedVR2 3B: a picture 2x, beside a plain bicubic 2x |
| [`seedvr2-upscale-video`](../python/plugins/graft-restore/examples/seedvr2-upscale-video.graft) | SeedVR2 3B: 16 frames of a clip 2x, with its sound |
| [`relayvsr-upscale-video-x4`](../python/plugins/graft-restore/examples/relayvsr-upscale-video-x4.graft) | RelayVSR: 16 frames at 320x240 to 1280x960 |
| [`obssplat-upscale-video-x8`](../python/plugins/graft-restore/examples/obssplat-upscale-video-x8.graft) | ObsSplat: a 60-frame 240x136 GoPro clip 8x, to 1920x1088 |
| [`overtone-restore-video-sound`](../python/plugins/graft-restore/examples/overtone-restore-video-sound.graft) | Overtone: the low-bitrate sound of a 4 s clip restored to 48 kHz stereo and joined back to its pictures |
| [`kandinsky-imagesr-upscale-2.0`](../python/plugins/graft-restore/examples/kandinsky-imagesr-upscale-2.0.graft) | Kandinsky ImageSR 2.0: a picture 2x in 1024 px tiles, beside a plain bicubic 2x |
| [`kandinsky-vsr-upscale-video-x4`](../python/plugins/graft-restore/examples/kandinsky-vsr-upscale-video-x4.graft) | Kandinsky 6.0 VSR 2.0: a 33-frame 384x384 clip 4x, to 1536x1536 |
| [`taomate-refvsr-x3-two-references`](../python/plugins/graft-restore/examples/taomate-refvsr-x3-two-references.graft) | TaoMate-RefVSR on MiniMax H3 Ref2VA: a 33-frame 384x384 clip 3x to 1152x1152, with two reference pictures and an HD opening frame (licence without commercial use) |
| [`sdxl-face-restore`](../python/plugins/graft-restore/examples/sdxl-face-restore.graft) | an SDXL portrait made small and large again, then restored by GFPGAN v1.4 and by RestoreFormer++ |
| [`video-cleanup`](../python/plugins/graft-restore/examples/video-cleanup.graft) | a clip with black bars, interlacing, grain, flicker and shake, cleaned in the order that works best; no model needed |
| [`perspective-correct`](../python/plugins/graft-restore/examples/perspective-correct.graft) | a page photographed at an angle made flat, and a leaning building straightened; no model needed |

Their templates are `trellis2-image-to-3d`, `pixal3d-image-to-3d`, `direct3d-v3-image-to-3d`, `hunyuan3d-image-to-3d`, `sand3d-program`, `dust-image-to-3d`, `dust-views-to-3d`, `dust-text-to-3d`, `sharp-image-to-splat`, `flito-image-to-splat`, `flito-image-to-mesh`, `splat-orbit-video-to-splat`, `splat-camera-guides`, `h3-image-to-splat`, `h3-splat-polish`, `h3-image-to-splat-one-click`, `seedvr2-upscale`, `relayvsr-video-upscale`,
`kandinsky-imagesr-upscale`, `kandinsky-vsr-video-upscale`, `taomate-refvsr-upscale`, `obssplat-upscale-video`, `overtone-restore-audio` and `face-restore`. The 3D ones start from an ordinary photo and cut the object out first; the examples want a picture whose
background is already transparent.

<p align="center">
  <img src="images/template-3d.jpg" alt="The TRELLIS.2 template on the canvas, its nodes moved closer together and the ones that load models folded: a photo of an old lorry, background removal, the structure, shape and texture steps, the decoders, the textured mesh and Save 3D model">
</p>
