# Changelog

All notable changes to Graft are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.7] - 2027-01-03

Fixes, and more care with files that come from somebody else. Workflows, plugins and scripts of 0.1.x keep working.

### Changed

- **A workflow from elsewhere reads only its own folder.** When this computer did not make or save a workflow, a file or folder that it names anywhere else is shown as
  missing until you choose it with **Locate** or **Choose Folder**; Graft remembers that. Workflows you made, saved or ran here read files anywhere, as before. One you
  sync from a second computer counts as from elsewhere the first time ([A workflow from someone else](docs/variables.md#a-workflow-from-someone-else)).
- **The question before a workflow sends something names your files too,** and it is the same whether you or an agent opened the workflow. When a site was added to a
  workflow of yours outside this Graft, Graft asks about that site alone.
- **Plugins in a bundle come from their repository.** Opening a bundle installs nothing. Only when the repository cannot be reached does Graft offer the copy in the
  bundle, each time with a question of its own. Without the app that copy is refused, so `graft plugin sync` needs the network for it
  ([Plugins](docs/plugins.md)).
- **Answers you told Graft to remember are asked for once more** where something is sent. The new question says to which sites and with which of your files, and
  "remember" now holds for exactly those.
- **Claude Agent and Codex ask before they bring in a file** or folder that the workflow does not use yet, once for each in a chat.
- **Agents replace only their own files.** `save_graph` and `export_workflow` overwrite what the same workflow wrote before; for any other file the agent is told to take
  another name.
- **Several LoRAs on fp8 or int8 models give slightly other pictures** for the same seed. Where LoRAs are baked into such weights, their changes are added up and
  rounded once, which is more exact, and the order of plain LoRAs no longer matters. One plain LoRA gives the same picture as before.
- **A batch of pictures is decoded whole** where one of them fits. Graft planned for the whole batch at once and cut the pictures into tiles without need.
- **The first run after the update can save one more copy** of a result you have already. Graft now also looks at the code and the model files that made it.
- **Motion in the window slows to half the pace beside a run** on the graphics card: the glow, the wires, the spinner and the light in the chat. So it does where the
  window's pictures come late.
- **Saved pictures no longer carry folder names.** The workflow in a picture names its files by name and content. Opened on this computer it finds them again; pictures
  saved before stay as they are.
- **Check for Updates asks before it restarts.** With an update waiting it first looks for a newer one. The notice in the status bar restarts as before.
- Runs that wait read their input files, LoRAs and seeds shortly before they start, two ahead, so a change you make meanwhile counts for the rest. A run whose results are
  all there already goes ahead of others only once it is one of these two.
- A streamed model stays on the card between two pictures, with its LoRAs, and gives up only as much as something else needs.
- Depth Anything 3 Large 1.1 is no longer shown as free for commercial use: its model card names Apache-2.0, its authors' GitHub page CC BY-NC 4.0.
- The Python setup asks for less free disk space where packages are linked and not copied.
- `graft run` lists the files outside the workflow's folder that it reads. `graft validate` judges a workflow from elsewhere as the app does.

### Security

- What a workflow may read is decided before the disk is asked, with links followed, and it holds for validating, running, saving and exporting. Files that a material or a 3D
  file names count too.
- A question about a plugin always shows the address its code comes from. Plugins installed before stay as they are.
- Messages about a request show host and port, never a user name, a password or a key from the address.
- Removing the metadata of a JPEG removes everything that is not the picture.
- Files that only you can read stay so when Graft saves them again.

### Fixed

- **Nothing slips from your hand on the canvas.** A drag, a slider, an open list or a menu goes on with its own node when a run ends or an agent edits the workflow, and
  ends when that node is gone.
- **Changed code or a replaced model file gives a new result.** Output nodes went on showing the file they had saved before.
- Recomputing with `--cache refresh` replaces the kept result. The old one came back after a restart.
- **A download goes on as long as it gets further.** Six lost connections in all ended it; now it takes six without progress. It asks for free space for the rest only, and says
  "Checking what is here", which you can cancel.
- **A model drive that was away is found again** within half a minute, and its files are not read anew when they are as they were.
- **Graft says when unsaved work cannot be kept.** When it cannot write its recovery copy it tells you, and when the workflow closes it puts the copy beside the file.
- **An update that does not go through brings back the version you had,** which says so. Graft also goes on looking for a newer one while an update waits.
- A model that was loaded to the card or moved off it by hand no longer fails at its next run.
- A message about a file shows its path as it is; a folder named like an input was written with a capital.
- Unloading or moving a model that fails gives its error; it no longer ends the worker with the models in it.
- Counting seeds have no holes after cancelled runs, and no two runs share one when stopped runs come back.
- Two runs that come to the same request at the same time send it once.
- A file that is being copied into a model folder is read once, when it is whole. A running download no longer holds back what else changes there.
- On Windows too, weights that leave the card are read from their file again and are not kept as a copy in RAM.
- The size of int8 and other uncommon weights is estimated right.
- Many cancelled runs no longer push the good ones out of the run list.
- Large results are written to the disk cache and read from it in pieces, without a second copy in memory.
- Outputs keeps the old picture until the next one is read. Thousands of chosen outputs, a long queue and a long chat are drawn without going through all of them each time.
- The LoRA picker and the card of a completed LoRA read their notes in the background and show a changed note.
- Saving over a link keeps the link, and the file keeps its permissions.
- When a Python setup works but its note cannot be written, it is used and not built again in the same session.
- When a plugin's repository cannot be reached, the message gives git's reason.
- Two unsaved workflows made from one file both come back after an update or a restart.
- An answer to another question no longer closes the one in the chat.

## [0.1.6] - 2027-01-02

### Added

- **Steer an answer while it comes.** Enter in the Assistant's box sends your message into the running answer: the assistant reads it at its next step and goes on
  with it, nothing it did is lost, and one Undo still takes back all of it. It works with the models on this PC, Codex and Claude Agent
  ([Steer an answer](docs/assistant.md#steer-an-answer-while-it-comes)).
- **A list of messages for after the answer.** Ctrl+Enter keeps a message until the answer is done. What waits stands over the box and can be sent now, edited, moved
  and removed.
- A message can answer a question in the chat, and a run or a download goes on while the assistant reads what you wrote.
- **Templates of your own.** Right-click a workflow's tab and choose **Save as Template…**: it is under Yours in Templates and on the Start page, and the
  Assistant finds it too ([Your own templates](docs/workflows.md#your-own-templates)).
- **The Assistant starts runs and goes on.** For long work it answers at once, and a card in the chat shows how far the runs are, with **Stop**, and then
  their results with what tells them apart ([Runs](docs/assistant.md#runs)). It can list the queue, say why a run failed, run failed ones again and put runs first.
- **Runs with other values:** "try it with 20, 30 and 40 steps" runs the workflow once for each, with the same seed, and leaves the workflow as it is. The
  Queue, the history and each result keep the values (MCP: `run` with `sets`).
- **The Assistant and agents can look at results:** pictures, moments of a film, a sound drawn as a curve and texts, up to nine side by side, with the
  prompt, seed, models and settings that made each (MCP: `view_result`; [Look at results](docs/assistant.md#look-at-results)).
- **Test a workflow without sending or saving anything.** An agent or the Assistant can run a part of it, or all of it, with everything that would
  send, upload or save held back and named. It is a guard against accidents, not a sandbox.
- **Large workflows are read in parts.** The Assistant gets what you selected and the problems in groups; later, Claude Agent and Codex are told only what changed.
  Agents can ask for one part of a workflow, what a node reads or feeds, what changed, and a long text whole.
- **See an edit before it is made, and take one back.** An agent can preview an edit and undo one edit of its own after others; what you changed since stays.
- **Problems before a run:** an agent can check what a run would do, skip or miss (missing models, Python parts, disk space), each problem with an id.
- **Subgraphs and copies:** the Assistant makes and dissolves subgraphs, changes their sockets, gives one call a copy of its own and writes notes. It opens, lists,
  saves and compares workflows, opens those of ComfyUI, and tries things on a copy in a tab beside yours.
- **Memory and model files:** what the card, RAM and disk have free and which models are loaded, and unloading them; and a model file of yours brought into
  Graft's folders after your yes (MCP: `memory`, `import_model`; `list_models` also tells trigger words and recommended settings).
- MCP: `job_status` with `brief` or `log`, `queue` with `list`, `retry`, `first` and `cancel`, `list_documents` of saved files, `list_outputs` with words and pages.
- **Tidy up old details files:** Preferences > General says how many older versions left beside your outputs and how large they are, and moves
  them to the trash once Graft has taken in what they say.
- `graft storage details-files [on|off]`, and `[outputs] details_file` in the config file.

### Changed

- **An agent asks before it cancels your runs.** `cancel_job` of a run you started is now a question, as are cancelling with `queue`, putting runs before
  yours and freeing memory while yours wait; only your answer counts, and an older agent can get "denied". Runs it started itself it cancels as before.
- The Assistant asks before it starts more than 8 runs with one call, and Claude Agent and Codex ask once in a chat before they see results they did not make.
- An agent that closes a workflow with unsaved changes no longer loses them: Graft offers them at its next start.
- A problem in a part of a workflow that a run does not use, such as the branch a switch leaves out, is a warning and no longer stops the run.
- Enter while an answer comes steers it. Before, it kept the message for after the answer; that is Ctrl+Enter now.
- Stop puts messages that were not read back into the box.
- **Questions stand in the middle of the window.** Deleting an output, removing a chat, a model of the Assistant or the history of the Queue, stopping one of many
  runs, replacing an answer that changed the workflow and removing a socket in use asked in a corner of their own panel, under the picture or in the row. They now ask over the window with
  the rest dimmed, as everything else does, and name what they are about: an output with its picture, several with their number and the first few
  ([Questions](docs/window.md#questions-before-something-happens)).
- **Your outputs folder holds only outputs.** Graft no longer writes a `.graft-manifest.json` beside every file it saves, also after an
  update. It keeps the workflow and settings of each output itself, so Outputs shows, compares and opens them as before, for every kind of
  file, also after you rename, move or restore it. To have the files again, turn on Preferences > General > **Save a details file beside
  each output** ([What made an output](docs/workflows.md#what-made-an-output)).
- A question with more than three answers, or with answers too long for one line, has them one below the other: the usual one first, Cancel last. Before, the
  main button could slip to a second line.
- A click beside a question cancels it. A button is red only when something goes for good; what the trash or Undo brings back is not.
- Stop waits for your answer as long as you like. Its question used to close after 6 seconds.
- Asking whether to delete an output no longer selects it.
- The Python setup says which PyTorch build your computer gets and why, and when a newer driver would give you a newer build. When no versions of the
  Python packages fit together, it says so in plain words first.

### Fixed

- An agent that stops waiting for a run no longer cancels a run that somebody else began.
- `validate_graph` and `run` with a `path` find the files that stand beside that workflow.
- A run answered from the cache shows the previews of every element of a list again.
- A download cancelled in the moment before it began no longer runs on.
- With the keyboard, Tab from a question in the chat reaches its buttons.
- Enter that is still held down when a question opens no longer answers it.
- Assets on a narrow Start page opens the assets; the link did nothing.
- A tooltip no longer stays over a question, a menu or a list that opens, and none opens for what lies behind it.
- A message with Undo no longer lies over a question, and Quit no longer asks behind one.
- A question closes when what it is about is gone.
- A clip, sound or text shows its settings in Outputs as soon as its run is done. It said that they were missing until Graft was started again.
- When another program replaced an output, Outputs no longer shows the settings of the file before.
- A list whose items are all known before the run is run through item by item, like any other. Nodes that read it did not run at all, and nothing said so.
- The body of a Map, Loop, If or Retry gives out a value that is known before the run, and an input it hands on. Both went missing without a word, and a
  Retry whose **accept** was known failed with "the Retry body has no accept output".
- **Python setup works with older NVIDIA drivers and cards.** With a driver from before 580, or a GTX 900, GTX 10 or TITAN V card with any driver,
  it ended with "requirements are unsatisfiable". These computers now get PyTorch for CUDA 12.6, in the same version as everybody else, and RTX 50
  cards with a driver from 570 to 579 get the one for CUDA 12.8 ([which drivers and cards work](docs/getting-started.md#which-drivers-and-cards-work)).
  A setup that works is not built again.
- The setup for computers without an NVIDIA card installs the PyTorch that Graft is tested with. It took the newest one there was.
- Pose and face models on onnxruntime use the card with the CUDA 12 builds too. Where onnxruntime cannot use the card, the log says that they run on the
  processor.
- A run that waits for the Python setup goes on waiting when the setup fails, and goes when **Retry** worked. It used to fail with it.
- After a failed setup, PyTorch no longer shows a bar as if it went on.
- A frame that the Assistant or an agent puts round a node without a saved place goes round that node. It went round whatever stood at the canvas's origin.
- Ultralytics, which finds objects and faces, keeps its settings in Graft's data folder. It wrote them into your own settings folder (`~/.config/Ultralytics`).
- The hint on an empty canvas is centred and whole in a narrow canvas and at large sizes, and no longer touches the Run widget.
- While runs go that save no picture, their card in the chat no longer shows an empty square for one.

## [0.1.5] - 2027-01-01

### Added

- **A new Start page.** Someone who comes back finds the last workflows first, each with its last picture. At the first start a card gets
  the first picture ready: it names the model that fits your graphics card, downloads it with Python in one go, shows how far it is and opens the
  workflow. Below are good first choices and all templates by kind, with a search by name, model or task, and all of it works with the
  keyboard ([The window](docs/window.md#start-page)).
- **Find an Action (Ctrl+K)** finds every menu item, recent workflow and setting by typing a part of its name.
- **What's New:** after an update Graft says once which version it is, with a button that shows what is new in short. Help > What's New shows
  it again.
- **The tour points at what it is about:** the prompt, Run, Outputs, Models and the Assistant, on a real workflow. It goes back too, and works
  with the keyboard.
- **Memory limits in Preferences > Performance:** how models use the graphics card, and how much RAM models, results and other programs get.
- File > Import… opens workflows made in ComfyUI and pictures that carry one.
- **The Model library:** Window > Model library opens a tab with every model Graft can run, by what you want to make, with a picture, film or sound
  made by each. A model's page shows its versions with the right one for your card chosen, what is downloaded, the licence in plain words and what works well with
  it. **Try it** downloads what is missing and opens the workflow of the picture, ready to run ([Models](docs/models.md#the-model-library)).
- **Installed, a real manager for your models:** in the library, one line for each model with its size, when a run last used it, which workflows use it and
  where it lies, with search, types, sorting and your own files below. It finds files with the same content, shows what no run used for 30 days, and moves
  models to the trash and back. A part another model needs stays, a file in use asks first, and what ComfyUI shares or a folder only read holds is never
  touched ([Installed](docs/models.md#installed)).
- **A page for each file of your own:** its picture, or a cover for its type, trigger words, notes, start values, and Use in the workflow.
- MCP: `list_model_cards` lists the library, with the version and the download size for your PC. `installed_models` says what is here, how long it was not
  used and what is there twice, and moves models to the trash after a question.
- **The Assistant sees your workflow and keeps it tidy.** Say "it is cluttered": it looks at a picture of the canvas and at a list of what overlaps, arranges
  the nodes and mends what is still wrong. It can add, rename, color, fit, move and remove frames. The line of that step shows what it saw. Results and
  pictures of your assets stay blank for programs you did not show them to ([The Assistant](docs/assistant.md#tidy-a-workflow)).
- MCP: `view_workflow` gives a picture of the canvas, `tidy_workflow` takes `frames`, and it and `get_graph` with `include_layout` say how large the cards are
  and what is wrong with the arrangement.
- **The Assets tab:** Window > Assets keeps the characters, places, objects, styles, pictures, videos, sounds and texts you use again and again, for every
  workflow. Drop the files of a character and they are one asset, labelled by their file names. Tag, search, edit, duplicate, export and import them, see
  which workflows use one, look at earlier versions, and let a model on your PC suggest a description. **Use** or dragging a card puts it in the
  workflow. A deleted asset comes back with Undo or from Deleted. All of it works with the keyboard ([Assets](docs/assets.md),
  [The window](docs/window.md#assets)).
- **A library of assets on your PC:** characters, places, objects, styles, pictures, videos, sounds and texts in one place under `<data>/assets`, with versions, labels,
  tags, search, Undo, 30 days in Deleted, links to large files, small pictures, and export and import as `.assets.zip` or from a Character card. Prompts,
  the Assistant, agents and the command line use it ([contract](docs/contracts/core-api.md#11-assets-provisional)).
- **Assets for the Assistant and other agents:** it finds an asset by name, type, tag or description, looks at it, uses it as @name, and makes new ones
  of a result or an attachment ("save the last picture as harbour"). Undo of the message takes that back too, and deleting or replacing asks first.
  Two tools do it, `list_assets` and `edit_asset`, for the local model, for Claude Agent and Codex in the chat and for MCP clients. A program that is
  not on this PC gets names of what the workflow uses; your list, and pictures and texts of an asset, only after a question that says what goes where; and
  never a file, a path or a file name ([what goes](docs/outside-agents.md#what-of-your-assets-goes-to-it), [MCP](docs/mcp.md#your-assets)).
  After an edit it is told what each @name became.
- **Results become assets** in Outputs, the viewer and full view, on a node, in compare, in the chat and in the details of a run: **Save as
  Asset…** or **Add to Asset**, for one or several, also of a temporary preview, with Undo. **From Assets…** fills any file field. In the chat,
  **@** names assets, nodes and results, a tile says what goes to which company before it is sent, and assets the Assistant made or changed
  have a card with their picture and Undo ([The window](docs/window.md#assets)).
- `graft assets` lists, shows, adds, edits, deletes, exports and imports assets from the command line. `graft validate` says what each name becomes, and
  `graft graph export --assets include|leave-out` says whether the files of assets go along.
- **@name in a prompt:** write "@mira walks in the rain" and the model gets Mira's files: with MiniMax H3 (Ref2VA) the pictures, videos and voice as numbered
  references, with Qwen-Image-Edit the pictures. `@mira.face` is one file. A model that reads words only gets the description, a text asset puts its text in with every model, and a
  LoRA of the asset is loaded with its words when it fits the model. Nothing is left out without a message that says what and why, and the results are the
  same, cache included, as of a workflow wired by hand. It works through wildcards, templates, weights, schedules and Prompt LoRAs.
- **Assets with every model that takes references:** FLUX.2, FLUX 3, FLUX.1 Kontext, Krea 2 edit, Ideogram 4.6, MOSS-Image, H3-Image edit, Qwen-Image
  2.1 edit, SenseNova, TaoMate, Wan (MAGREF, HuMo, VACE, SCAIL-2, Animate, S2V, InfiniteTalk, Fun Control). In a speech node a name at the start of the
  text chooses the voice. A plain encoder that reads words only names the node that takes files.
- **The "@" list:** @ in any prompt, text node or the larger editor shows your assets with their pictures at once; Enter puts the name in, the Right arrow
  chooses one file. A name is coloured and says what the model gets of it, and a chip under the prompt shows the same with a way out when something is
  wrong: a missing asset, no description, a later version, another name. **What the model gets** shows the references and the text as they are sent. Assets and
  results can be dropped on the canvas, a prompt, a file field or a socket, and each of these is in a menu too
  ([The window](docs/window.md#names-in-a-prompt)).
- **Asset node** (`Utilities > Assets`): the files of an asset as picture, video, sound, text or file, or the whole asset for the new node "MiniMax H3 references
  of an asset". Dropping an asset on "References" of MiniMax H3's prompt node, or From Assets… in that socket's menu, puts that node in between.
- A workflow keeps the version of an asset it was made with, in the new table `assets`; only names in it are assets, so an "@word" in an older workflow stays the text it was.
  Exporting a workflow with assets asks whether their files go along. The run manifest lists the assets a run used and the texts as the model got them.
- The log file has no names of assets in it ("@…"), and the question before a workflow from someone else sends to a site names an asset of yours that goes there.
- Plugins say how a node takes reference files with `g.node(references=g.refs.slots(...))`, `text_through` and `names_in` (provisional,
  [contract](docs/contracts/plugin-manifest.md#32-references-provisional)).
- **A batch is one thing in the Queue:** its card and its row say how many runs are done, failed and cancelled, the time so far and
  about how long is left; the status bar does too. Its details go to the previous and the next failed run and can show only those.
- **Run failed runs again:** Run Again on a failed run and Run N Failed Again on a batch queue them with the workflow, inputs and
  seeds they had, also after a restart.
- **Stopped runs are kept:** "All 256 left" in the Run widget stops a batch and keeps the runs it had not done. **Resume 256** goes on with
  them, in the same count and with the same settings and seeds, also after Graft was closed, crashed or lost power. Nothing starts by itself
  then. Quit says how many runs are kept. **Bring Back** does the same for runs stopped in the Queue.
- **Pause and Resume:** Pause lets the run that goes end and starts no other until you press Resume: in the Run widget, the Run menu and the Queue.
  Agents can ask for the state of the queue and pause it (`queue` in MCP), and never end a pause you made. A command or an agent that waits
  for a run is told that the queue is paused.
- **Undo for added runs:** for a few seconds after a press of Add, Undo takes those runs back.
- **Problems are known before a run:** the Run widget says that a model, a plugin or a wire is missing, that all runs would be the same (with a button that
  gives each its own seed), that the disk has room for fewer runs, and about how long they will take, once three runs have shown it.
- **What happened overnight:** when a queue of several runs has ended, the status bar keeps "288 done, 12 failed" and the time it took
  until you open it, and one notification says how many failed.
- **Disk space is looked after:** Graft leaves 10 GB of the disk free. Below that it deletes old previews, then the oldest results of the disk
  cache; when that is not enough the queue pauses, says so in the Run widget, the status bar, the Queue, `graft run` and MCP, and goes on by
  itself once there is room, instead of failing run after run.
- `graft storage status` shows what previews and the disk cache take and their limits; `graft storage clear previews` or `cache` empties them.
  The limits are in Preferences > Storage ([Troubleshooting](docs/troubleshooting.md#common-problems)).
- **Full view:** Space on a picture (or F11, a button, or the menu) shows an output over the whole window, with the zoom, the comparisons, the mask
  painter and all thumbnails in a row below.
- **Keep and reject:** K keeps an output, X rejects it, and the next one comes, so a night's results are gone through with the keyboard alone.
  Nothing is deleted until you move the rejected ones to the trash, in one step and after a question. Outputs filters by mark and shows how many
  are left. Marks stay after a restart, and agents read and set them with `list_outputs` and `mark_outputs` (MCP and the Assistant).
- **Several outputs at once:** Shift+click, Ctrl+click, Shift with the arrow keys and Ctrl+A choose them; mark, delete, copy or move them to a folder,
  or copy their paths. Ctrl+Z takes back the last mark, deletion or move.
- Outputs can group the thumbnails by day or by run, and shows a sound as its waveform.
- **Copy Image** (Ctrl+C), **Copy File Path** (Ctrl+Shift+C), **Save a Copy…** and **Move to Folder…** in the menu of an output.
- **Outputs lists everything:** the thumbnails and their search now cover every file of your outputs folders instead of the newest 400. Only
  the rows on screen are drawn, and thumbnails are kept in the cache folder, so a list of thousands opens and scrolls at once.
- **"New output":** a run that finishes no longer takes away what you are doing in Outputs. While you zoom, compare, paint a mask, read the
  settings, play something or look at an older output, a button offers the new one.
- **Double click opens a result in its own app:** on a thumbnail or the large view in Outputs, on the result a node shows and on a result in the
  Queue, for every kind of file (a material opens its folder). O does the same. When no app opens the file, or it is gone, Graft says so.
  A preview opened this way stays until Graft closes.
- **Deleted outputs go to the system's trash** with the files saved beside them, with Undo in the message (Ctrl+Z).
- **Mask painter:** undo and redo, a slider for the brush, and a mask that is not saved stays with its picture when you select another one.
- Outputs shows the time, the models and the prompt of the selected result, and has more keys: up and down by a row, Home, End, Page Up and
  Page Down, Space to play, Enter and Esc for the question whether to delete, Esc out of a comparison. Tab reaches the thumbnails and the
  buttons under the view.
- Dragging a clip, sound, text, SVG drawing, splat or material from Outputs onto the canvas adds the node that loads it.
- **One list for every download:** the Models panel, the list of a node, "This workflow needs", the Assistant's models and agents all
  start and show the same downloads. A button turns into its progress, with Pause, Resume, Retry and Cancel, and time left. Downloads go on after
  a restart from where they were ([Models](docs/models.md#downloads)).
- **Download all** gets everything the open workflow needs in one go, and the button says how much that is.
- A repository with several files lists them, also when a workflow names it.
- **Download on the node:** a model that is not installed is named in the warning colour, its node has a mark in the header, and the field has a
  Download button when Graft knows the file.
- MCP: `list_downloads` shows every download; `prepare_workflow` with its id pauses, resumes or cancels it.
- The Models panel and the model pickers work with the keyboard: arrow keys, Home, End, Enter, Space and Tab.
- **Model cards:** Graft's packs describe their downloads as 84 models with a maker, a line on what each is good for, its versions, what else it
  needs and what its licence allows in one plain sentence. The engine gives them in one call (`list_model_cards`) with what fits your graphics
  card, what is installed and how much there is left to download, for the new model library. Plugins add their own with `g.declare_card` or
  `[[tool.graft.cards]]` ([Plugins](docs/plugins.md#cards-for-the-model-library)). Manifests with cards still load in an older Graft, and
  plugins without cards keep their models listed. The model lists of the command line and MCP name the card a model belongs to.
- **Artwork of the model library:** pictures, loops and sounds for each of the 84 model cards, bundled with the app (`examples/library`, 15 MB). All of
  it is AI-generated, 16 of them with the model of their card and the workflow that made them; the others are drawings. The model, prompt, seed
  and licence of every file are in `index.json`.
- **Living wires:** while a workflow runs, dashes run along the wires that feed the running node, in each wire's own colour, and the outputs
  they come from light up. A node that finishes sends one pulse along its wires to the nodes that read its result; a cached node sends none.
  It works through reroutes, Set and Get, bypassed and collapsed nodes and subgraphs. Preferences > Canvas > Living wires turns it off, and
  reduced motion shows the wires in use without any movement.
- **Nodes by keyboard:** Enter goes into the selected node, Tab and Shift+Tab stay in it and reach its texts, numbers, switches, lists and models,
  and Esc comes back to the canvas. Alt+Left and Alt+Right follow the wires to the next node.
- **Moving around the canvas is easier:** hold Space and drag to pan (a tap still opens Add Node), Shift and the wheel move sideways and Ctrl+Shift and
  the wheel up and down, the arrows move the view with nothing selected, and a node, wire or selection box held at an edge scrolls the canvas.
  A wheel notch now zooms about an eighth instead of a third, the same as Ctrl+= and Ctrl+-, and eases in (not with reduced motion). F with
  nodes selected zooms to them and, pressed again, fits everything; Fit keeps clear of the Run widget; a workflow too large to read opens at
  its left end instead of as blank blocks.
- **Nodes can be read far out:** blocks too small for their content carry the node's name, and a node's title is no longer cut to make room for its
  category. Nodes waiting in the queue keep their normal border; the "queued" tag says it.
- **Finding nodes:** a wire dropped on empty canvas first suggests the nodes the templates connect to that output, and Add Node without a
  history of your own offers the common ones. Search puts a match in the name first ("upscale" finds the upscalers before DyPE), leaves out
  letters-scattered matches when a word is found, and shows names in full. Find Node shows the prompt, model or frame of look-alikes and the
  view follows the row you are on.
- **Tidy Up and Align** (Workflow menu): lays the selection or the whole workflow out by its links, or lines the selected nodes up and spaces
  them evenly, each as one undo step. New frames and subgraphs ask for their name at once.
- **A larger prompt editor** (the button on a prompt, Ctrl+E or Workflow menu): the positive and negative prompts side by side in a wide
  panel, with the same highlighting, completion and token count.
- **Assistant, attachments:** text and code files beside pictures; paste files copied in a file manager, drop files anywhere on the panel, drag
  results from Outputs or a node with a result from the canvas. Tiles show name and size, a click shows one large, and all of it works with
  the keyboard. What the Assistant cannot read (video, sound, 3D, PDF) is refused with what to attach instead.
- Templates "Describe a picture", "Cut out a picture", "Depth map" and "Camera move over a still picture".
- Graft now offers the pose model of Wan 2.2 Animate (ViTPose-H whole-body), Florence-2 large and the WD EVA02 tagger, 249 files in all.
- A line of the Log opens whole with a click, with Copy Line and, for a failed run, Show the Run.
- Text buttons can be reached with Tab and pressed with Enter or Space.
- `tools/frame_times.py` starts Graft and prints the window's frame times every second, to look into stutter.
- **The minimap shows the run:** what is done, cached, waiting and failed, and how far the running node is. A click on a failed or running node goes
  there. It shows wires, frames and the colour of what each node makes too.
- The minimap can be resized at its corner, moved to another corner by its bar, and used with the keyboard alone.

### Changed

- **Clearer tabs and icons:** every workflow tab has the icon of the Workflows panel at its left and its close button at the right, evenly
  spaced, and nothing moves when a run starts or the pointer comes. While a workflow runs a real spinner turns in the icon's place (it
  stands still with reduced motion); a run that waits shows a clock. The cube now stands for Assets and a robot for Models; 3D and objects
  have icons of their own.
- **Lists that fold look and work like a tree:** what is in an open heading or row stands indented under it with a thin line, sizes stay in one
  column, and Right and Left open, close and go to the row above. In Models, Installed, Workflows, Templates, Recent, Add Node, the Queue, the
  Assistant, the details of a model and the Python setup ([The window](docs/window.md)).
- **Model library** is a button at the top of the Models panel and under the list of every model field, with the same name and icon as in the Window menu, on Start
  and in Ctrl+K.
- **Writing in a prompt is instant in any workflow:** a key press looks at the text it changed and no longer at every node. With 1,500 nodes, a prompt of
  2,000 words and 5,000 assets it takes 3 ms instead of 211.
- **Python setup no longer covers the window at every start.** Later is remembered, and a run that needs Python offers it. It says what is
  downloaded and what it takes on the disk. When Python was set up before and an update of Graft needs no more than 50 MB of new packages, they are fetched
  without a question and the status bar says so.
- **Problems are said in plain words**, with one button that helps (Network Settings… or Open Log). The words of a program or a library go to the Log.
- "Workflow" is the one word for what you open, edit and run; the Graph menu is now the Workflow menu. The panels stand in the Window menu in the
  order of their shortcuts.
- The template search finds names and tasks instead of whole groups, and Esc clears it.
- A ComfyUI workflow opens in full view with its note, and no node lies on another one.
- Plugins whose Python is not set up yet say so, instead of "missing".
- **Run stays Run:** while runs go, Run in the Run widget reads Add, in the same place, and queues that many more. Stop is no longer under it
  but in a second part that opens above the row and says what goes on: which run, the time left, the node and its step, and how many failed.
- **Stop and Cancel say what they stop:** Stop in the Run widget and Ctrl+. are for the workflow on screen and ask first when more runs are to
  come: this run, or all that are left. It says "Stopping" until the runs have ended. In the Queue, Stop Run stops one run and Stop Batch
  its batch. Run > Stop All Runs stops everything; before, every one of these did. **Esc no longer stops runs.**
- **The number of runs doubles and halves:** plus doubles it and minus halves it. A click on the number selects it, so typing replaces it, and opens a list of numbers
  with Until stopped. A number over 9999 is refused instead of cut down.
- What keeps a workflow from running, and how many runs failed, stay in sight in the Run widget with a button that shows them. Changing the
  number of runs no longer hides the reason.
- The Queue and the Log no longer open by themselves at a run, which moved the Run widget away from the pointer.
- Quitting or closing the window while runs wait or go asks first and says how many are kept and how many end.
- **The runs of a batch go one after the other.** Those without a Python node all started at once.
- **Run Until Stopped** (was Run Until Cancelled) ends by itself after a run when nothing in the workflow varies, and says so. Pick, Run on Change
  and the Assistant start one run, whatever the number in the Run widget is.
- The history keeps 5000 runs instead of 200, keeps failed runs longest and is written in the background. Clear asks first.
- A failed job shows its error above the runs of its batch, and a long batch scrolls in its own place.
- Graft asks before a download only when there is something to know: a licence with limits or one it does not know, a model that needs your own
  access, or a disk that is too full. Cancel asks before it deletes what has arrived.
- **In the Assistant's model list only the Download button starts a download**, not a click or Enter on the row.
- **The Models panel is small and to the point:** what this workflow needs with one Download all, the downloads that go on, the models you used last
  and two to try. The long list of downloads, the storage page and the details are in the Model library now; memory is in the Run menu.
- **The list on a model field** shows what fits first, with the files you used last on top, and below what you could download for it, the best for your PC first.
- Tabs of the Model library and Assets are there again after a restart, where you left them.
- **Panels leave the canvas its room:** the canvas keeps two fifths of the window. A panel made wide on a large screen is narrower in a smaller window and
  has its width again on the large one. Where a panel has no room for the names of its tabs it shows their icons, with the name when you point at
  one, and the search of the Log stays usable in a narrow panel.
- An open Models panel no longer slows the window down while a workflow runs: in the same test a frame takes 2 to 3 ms to draw instead of 11 to 18, as without
  the panel.
- Escape in the Models panel clears the search first.
- **Preferences has one rule: a Save button means you are in a dialog, everywhere else it is already saved.** Switches, choices and shortcuts
  are saved when you change them, and the row says so. Folders, addresses, keys and variables have a dialog with Save and Cancel; the form
  under the list of variables is gone. Closing a dialog with something typed in it asks first.
- The notes, trigger words and defaults you give a model are saved while you type, without a Save button. **Save Mask** in Outputs is called
  Create Mask File, and **Apply** under separated stems Add the Mix as Nodes: they make something new.
- **Preferences is sorted anew:** clear groups in plain words on every page, a search over all settings that says how many each page has,
  Reset on a changed setting, and Reset Page… for all of them. It works in a small window, at 200 % and with the keyboard alone.
- **Preferences > Storage shows what Graft keeps on the disk:** what previews and kept results take, their limits, Clear…, and how much free space Graft leaves. A queue that
  waits for disk space has a button to it.
- **One kind of dialog:** unsaved work, plugins, Python setup, approvals, About, help and the editors of fields look and work alike: Escape and
  Enter, Tab stays inside, the keyboard goes back to where it was, and what goes for good is never the answer Enter gives.
- The Queue shows a workflow of a thousand nodes as fast as a small one, and the window is drawn again only when something it shows changed.
- The Assistant's lines and its list of models no longer cut the names of model files.
- **One list everywhere:** choices on nodes and in Preferences, prompt completions, the node search, the model and LoRA pickers and long menus share the
  same behaviour: they stay inside the window, open up or down where there is room, scroll with the wheel and a visible bar, take the arrow
  keys, Page Up, Page Down, Home and End, and filter as you type.
- **Undo while typing** goes back by stretches instead of everything since you entered the field.
- **Whole numbers and seeds are typed like slider numbers:** Enter keeps, Esc drops, and a value past a limit is held there with a message.
- Ctrl+click on an input's name no longer resets its value: it selects the node like everywhere else. The button at the end of the row and the
  right-click menu reset.
- The description of a node opens from its info icon. Only a node with a problem or something to report opens its card by itself; the card
  never lies over its own node, lets clicks through and closes on any key, press, pan or zoom.
- The length of a prompt in tokens stands beside the input's name, and a prompt that is longer than its field ends in a fade and three dots.
- **Only what moves is drawn again while a workflow runs.** The glow of the running node, a progress bar without a step count and the mark of an agent's
  edit move at the display's own rate instead of 26 to 28 times a second, also in a window that does not have the focus, and only the moving
  parts are redrawn: the cards, the wires at rest, the minimap and the panels stand still. With nothing moving in view no frame is drawn.
- Every node that runs glows, not only the one that reported last.
- A burst of progress, previews and log lines is one update of the window at most per frame, and preview pictures are made ready off the UI
  thread.
- JPEG, WebP, GIF, BMP and TIFF outputs can be zoomed, compared and masked like PNG.
- Comparing in Outputs has one menu with the modes the two outputs can show, zoom buttons in every picture mode, and pictures of the same
  shape are compared at one size, also in the Compare node.
- Thumbnails show the whole picture, and long names are cut in the middle.
- Double click on a 3D model, splat, material or SVG drawing no longer resets the view; F and the button do.
- **Assistant, reading:** there is always room between the last line and the message box, and a new question goes to the top of the chat while
  its answer grows below it.
- **The Assistant's model list is in groups:** in use, ready on this PC, your own programs, download, and what this PC cannot run on one line, with size,
  fit, sign-in and where messages go, the download in its row, and more keys (Page Up, Page Down, Home, End, Delete).
- **Assistant:** a second message written while an answer comes is added to the one that waits instead of replacing it; a fold of steps says how
  many did not work; a question about a node that sends something names the node as the canvas does.
- The list of starter models is gone: they are the same models as the others. A model you downloaded from it counts as installed.
- When a workflow asks for one size of a model, its other sizes are offered too, and one that is installed is used.
- The templates for Whisper, Cohere Transcribe and OmniVoice cloning start from a short clip that comes with Graft, so they no longer download
  Kokoro to speak a sample.
- **The minimap and the zoom controls are one card** that matches the Run widget, with switches for the map and Snap to Grid, Fit, and minus and plus
  beside the percentage. The map always is the whole workflow and stands still while the view moves; its frame is dragged from where you take it.
- **Memory reads as it is sold:** a 16 GB card says 16 GB in the status bar, in Preferences and in every message, where it said 17.2. RAM is counted the
  same way; files and disks stay in decimal units.
- Fit says whether it goes to the selection or shows everything, and leaves room for the status over Run.
- Where the canvas has little room the minimap folds to its bar and opens over the canvas when you ask for it. It and the Run widget never cover each other.
  In a low canvas (a small window at 200 %) the bar is one button beside the Run widget, so that the workflow keeps the room above them.
- **A first download is told in plain words:** "Getting Python", "Getting the Python parts" and "Setting up Python" instead of the names of packages, with
  speed and time left for Python too. While the models of a workflow are on their way, Run says so with the percentage and the time left instead of "2 models are
  missing", and the Models panel no longer offers to download them.
- A card of Start and the Model library says "and Python" beside its size while Python is not set up, as its button counts it.
- **Write what you want to see** puts the cursor into the prompt.
- `graft run` prints memory as the window does: a GB of memory is 2^30 bytes.

### Fixed

- **A batch no longer fails run by run on a fault all runs share.** When Python does not start, or two runs in a row stop with the same error that is not about
  their own values, the queue pauses, keeps the runs that wait and says once what is wrong, with Repair, Resume and Show Details.
- **Two versions of Graft open at once on Linux** no longer remove each other's Python files. Each build has its own copy, and only copies nobody uses are cleaned up.
- **Graft puts its own plugins back by itself** when their files are gone, and no longer asks to install what it came with. A workflow of another version
  just opens; for a node this Graft does not have, the message names the version that has it.
- A workflow with many missing models no longer stops the window for seconds after an edit.
- The window no longer waits for the disk while unsaved work is kept for recovery.
- A screen reader no longer loses the canvas, the tabs and the lists while they stand still.
- The Models panel offers the sizes that fit your graphics card from the start. Its rows and its button could name different files until the workflow was
  changed.
- A selection box held at the edge of the canvas no longer moves the workflow out of view.
- The Ideogram 4.6 edit, outpaint and upscale templates could not be run: the size latent of "Fit Ideogram 4.6 reference" had no family, so every node
  after it was refused.
- **SeedVR2 at any size:** the upscaler stopped with "Padding size 4 is not supported for 5D input tensor" when a side of the result was not a
  multiple of 16. The same mistake in the Wan video networks, for a latent with an odd side, is gone too.
- A saved video with an odd width or height no longer has a black line at its right or bottom edge.
- The Assistant counted the preview of a saved picture as a second picture ("Made 2 pictures" for one).
- **Arranging leaves nothing behind:** frames go with their nodes or are fitted to them, a new stage takes over the old frame of its nodes, and frames left
  empty are removed in the same undo step and named. Nodes no longer end up half in a frame or on top of each other. Tidy Up in the window does the same.
- **Depth Anything V2 works from its download:** the depth map asked for a config.json that the download does not bring.
- Two places that asked for the same file downloaded it twice; now they share one download.
- A model file that was cut short or has the wrong content is no longer listed as installed.
- A button that looked disabled could still be pressed in some places.
- Starting a download moved the list away under the pointer. A row stayed on "started" after its download had failed.
- Add Loader in the Models panel says whether the loader was added, and why not.
- **Long lists scroll:** a list longer than the window ran past its edge and could not be scrolled.
- A click into a prompt puts the cursor where you clicked, and the text no longer jumps.
- The wheel over a prompt you edit scrolls the prompt instead of zooming the canvas.
- A prompt that grows no longer covers the node below it.
- Esc leaves a text field on a node.
- Duplicating hundreds of nodes takes a third of the time.
- Pictures dropped on the canvas are read and copied in the background, and go to the workflow they were dropped on.
- **A large result no longer makes the window hitch:** Outputs shows its thumbnail at once and then a copy as fine as the view, handed over in
  small tiles, and reads the full size only when you zoom in, which also takes far less memory.
- **A long batch no longer fills the disk with previews:** temporary files take at most 5 GB per session. The oldest runs' previews go first;
  what an open workflow shows, a viewer has open or a run still reads stays. The Queue, Outputs and MCP say "preview no longer kept" for one
  that went, and a cached result whose file went is computed again.
- **Streamed sound:** a node that plays while it generates (ACE-Step Flash, Qwen3-TTS, VoxCPM2 and others) no longer copies the whole
  sound for every new piece, which made long ones stutter and the window stall.
- The options of the Run menu (sound, notification, keep awake, Run on Change) were back to their defaults after every restart.
- Run Until Cancelled chimed and notified after every run instead of once at its end.
- A cancelled run looked like a successful one in the Queue, and a batch stopped near its end was shown as cancelled as a whole.
- A batch that ended with a good run hid that others had failed.
- The right-click menu of a thumbnail, and other menus opened with the right button, take the arrow keys, Enter and Esc.
- The question whether to delete an output no longer stays when another output is selected.
- The numbers under sounds, 3D models, materials and drawings can be read in full in a narrow panel (point at them).
- "Open Files…" says when the system's file dialog does not open.
- **Assistant:** a picture whose file is gone no longer makes every later answer of the chat fail. The time a question waited for you is not
  counted as run time. A run that made only a text shows its start instead of an empty picture frame. Copy on a block of code no longer covers
  its first line, renaming a chat selects its name, and the first screen and the empty chat scroll in a low panel.
- Files that nodes only pass on to each other are deleted when their run ends, not when Graft closes.
- The disk cache makes room before it writes a result, and leaves no half-written files behind on a full disk or after a crash.
- The log of a long session stays under 10 MB, and a full disk no longer leaves an empty Queue history file behind.
- **ObsSplat upscale video** saved a white clip: Save video and Preview video now take clips whose frames are kept as bytes.
- The status bar no longer blinks between two nodes or two runs.
- One long run shows the time left in the Run widget, the same as the status bar says.
- **Loading a model is said:** the node, the Run widget and the status bar read "loading" while a model is read from disk or moved to the card, and
  "Starting Python" while the worker comes up, instead of only the node's name or "Getting ready".
- Comparing the settings of two outputs names nodes by their title, with the id only where two have the same one.
- **No process of the old version stays after an update on Linux:** the runtime of the old AppImage (a small process holding the replaced file) stayed as long as the new
  version ran. From an update made by 0.1.5 on it ends with the old version.
- The state of a node ("Starting Python", "1.4 s", a step count) no longer lies on a long title: it moves up above the card.
- Tidy Up leaves the whole workflow in view, clear of the Run widget and the minimap, and a wide workflow opens clear of them too.
- Start and the Model library say the same about a PC without a graphics card: small picture, sound and speech models work there, slowly.
- **Try it** and **Get it ready** name the whole download, with Python when it is missing.
- A small update of Python parts that cannot be fetched says "Python parts not updated" and why, not "Python setup failed", and Start notices when
  Python is ready.
- A download that ended before 0.1.5 shows no time instead of the time it began.
- A workflow is no longer marked as changed after Undo went back to what is in its file.
- Stop Run and Stop Batch of a running batch are in the Queue once, on its card.
- The live preview of Z-Image shows its real colours, also without the small preview decoder.
- With the Run widget on the left or right edge, the status that opens beside it covered nodes that a fitted view showed.
- The minimap was cut off at a large interface size with the Queue open.
- The names in menus were cut to nothing at 200 % interface size.
- The canvas could be dragged so far that the workflow was lost.
- The reason of a failure that is cut in the Run widget shows whole when the pointer rests on it.
- A download whose connection was lost went on showing its last speed for up to a minute. After five seconds without a byte it says "waiting for the
  connection", and the bar no longer jumps back to the last finished file while it tries again.
- Zoomed out below 60 %, as a workflow opens in a small window, the first click on a field of a node did nothing. One click now goes into a prompt, opens a
  list or turns a switch at every size.
- Shortcuts did nothing after a workflow was opened from the Start page and the tour was skipped, until the first click into the window.
- One download that cannot be read no longer empties the whole list of downloads: the others stay, and the lost one is named.
- When the changed plugin is not one of Graft's own, the status bar says "Update Python parts" too, not "Set up Python".
- Save As and every other button that opens a file dialog says so when the system has none (Linux without a desktop portal), instead of doing nothing.
- A wide workflow in a small window no longer opens with a node under the minimap.

## [0.1.4] - 2026-12-26

### Added

- **Gaussian splats:** Load, Save, Preview and Render splat nodes for 3DGS PLY and SPZ files, and a splat viewer in node bodies and Outputs
  (orbit, pan, zoom, up axis, Save as PLY or SPZ) that also opens dropped `.ply` and `.spz` splats ([Gaussian splats](docs/gaussian-splats.md)).
- **Apple Sharp:** one photo to about 1.2 million 3D Gaussians in metres in one pass, with the focal length read from the photo and the
  release's camera moves filmed by real distances (3D pack, template "Apple Sharp photo to 3D splat"). The weights are under Apple's Machine
  Learning Research Model License: research only, not for commercial use.
- **Apple FLiTo:** one cut-out picture to about 850,000 view-dependent 3D Gaussians, or to a coloured mesh saved as GLB, in one step (3D pack,
  templates "Apple FLiTo photo to 3D splat" and "Apple FLiTo photo to 3D model"). The same research-only licence as Sharp.
- **Splat training:** an orbit video of one subject to a 3D Gaussian splat, as the ComfyUI-H3-Splat workflow does: Solve cameras (Depth
  Anything 3, multi-view) finds every frame's camera and depth, Train splat fits MCMC 3DGS Gaussians, and camera rings, camera guide videos,
  reference views and Fine-tune splat give the next stage (templates "Splat training from an orbit video" and "Splat training camera guides
  and reference views"; DA3-LARGE-1.1, Apache-2.0).
- **H3 Image to Splat:** one picture to a Gaussian splat seen from every side, after tazmannner's workflows (templates for the base, the polish
  and both in one click). MiniMax H3 Ref2VA takes frame guides, H3-Image edit a fourth picture, Relay hires redraws a take at 2 MP, RelayVSR
  has a detail setting, and cameras can be saved and loaded. The MiniMax H3 licences leave out some countries. It is slow and has limits, see below.
- **PBR materials:** the nodes Make material, Split material, Save material, Load material and Preview material, and a material viewer (sphere,
  plane, cube; turn the object or the light; 1 to 3 times tiling; one map alone; Save maps) for outputs, `material.json` files and node bodies.
- **Comfy Tatami:** one picture of a surface, or a text, to a PBR material (base colour, normal, height, roughness, AO) with five LoRAs on
  Qwen-Image-Edit 2509, one step each (core pack, Apache-2.0; the text template draws with MiniMax H3-Image, whose licence has limits). New
  nodes Image to material (Tatami), Load conditioning, Seamless tiling, Seamless tiling (VAE) and Offset image.
- **SVG:** outputs and `.svg` files open in an SVG viewer (sharp at every zoom, pan, fit, background, source, Save as SVG or PNG); new nodes
  Load SVG, SVG from text, Preview SVG, Save SVG and SVG to PNG. Scripts never run and nothing outside a file is loaded. The provisional
  toolkit module `graft_core.toolkit.svg` is for plugins.
- **Unlimited-SVG:** a picture (drawing, diagram, chart or photo) redrawn as an editable SVG, shown while it is written (core pack, template
  "Unlimited-SVG picture to editable SVG", MIT). It reads the release's bf16 folder; GGUF, MLX and fp8 copies are refused.
- **Sand3D:** Run Sand3D program turns a Sand3D program (Sandflow, Apache-2.0) into a GLB and OpenUSD (`.usda`) with the part tree and joints,
  in a new pack `graft.sand3d`; Save Sand3D model keeps GLB, USD and program together. The program runs confined (static check, guard and
  limits; bubblewrap on Linux when installed, a Job Object on Windows). Its environment (bpy 5.2.5, **GPL-3.0**) is built only for workflows
  that use it, after a question. Template "Sand3D program to 3D model"; three examples from Sandflow's datasets (CC BY 4.0).
- **Dust:** Sandflow's Dust writes an editable Sand3D program from one photo, four views or a text: Dust prompt lays out the model card's
  prompt, Write Sand3D program writes it (greedy first, then temperature 0.2 to 0.6), and the templates retry until Check Sand3D program says
  it runs. See the limits for what was run. The Dust weights are **CC BY-NC 4.0: non-commercial use**.
- **Remesh (Instant Meshes):** a light mesh of even quads or triangles from any mesh, by vertex count, face count or edge length, with sharp
  creases, aligned boundaries and the old colours on the new vertices. It runs in Graft itself: no Python, no graphics card, no model file.
  It saves a GLB and an OBJ with real quads. 3D meshes of the packs keep polygon faces, and Save mesh writes them.
- **3D viewer display modes:** Textured, Solid, Wireframe, Solid + wireframe, Colours, Normals, Parts (name under the pointer) or a UV checker,
  from a mode menu or keys 1 to 8 (Z: next). Display has flat shading, back faces shown, culled or tinted, ground grid, axes, bounding box with
  its size, studio or flat lights and a dark, light or checker background; a stats line counts vertices, triangles, polygons, parts, materials,
  textures and the size. The choice holds for the next model and the next start.
- **Chat threads in the Assistant:** a list of chats beside a wide panel (or from the header in a narrow one) to switch, start, rename and
  delete. Switching or New chat never stops an answer, a message in another chat waits its turn, each chat keeps its draft, and a chat whose
  workflow is gone opens read-only with "Continue in this workflow". Chats of 0.1.1 to 0.1.3 are listed and go on.
- **Tidy a workflow:** the Assistant and MCP clients have one tool, `tidy_workflow`: move nodes, lay the graph or a selection out in stages
  with a frame per named stage, and name the tab, as one Undo. The stages stand side by side from left to right (rows when asked), and each
  stage reads left to right.
- **Dockable panels:** every panel tab (Workflows, Templates, Outputs, Models, Assistant, Queue, Log) can be dragged to the left or right
  sidebar or the bottom panel in any order, or moved with its menu (right click, or the menu key on a header), and Graft remembers where.
- Graft now offers downloads for 243 models instead of 218.

### Changed

- The 0.1.x freeze has the new nodes, types, tools and downloads added; nothing that 0.1.3 promised changed.

### Fixed

- Steps of Claude Agent's and Codex's own tools are named and open to what they did; a tool of your own MCP server shows as "server · tool"
  with its arguments and its result or error.
- Stop (also Ctrl-C and MCP cancel) ends a run that waits for the Python setup question, and the setup plan and question name what will
  really be downloaded.

### Known limits

- **H3 Image to Splat** takes about 3.5 hours as shipped, an estimate. Its two trainings are set to 3,000 steps where the authors use 30,000;
  anyone can raise them. In our test of the final training 3,000 and 10,000 steps looked almost the same; the first training was only run
  with 3,000, and 30,000 was never run. It solves 124 frames where the authors solve 170, and its splat is softer than theirs. It has never
  run from start to end in one go at full size.
- **Tatami** draws the corrugation of corrugated metal flatter than the authors' maps show.
- **Remesh** leaves open edges on meshes that are open inside, as those of TRELLIS.2 are.
- **Dust:** of the three templates only the text one was run whole with the model, its Retry node included, and its first program ran. The photo
  and four-view templates were not run whole; their nodes were run one after another. That a later attempt mends a program that does not run
  has not been seen: with answers cut short on purpose all three attempts were rejected and the run ended with the reason.
- **SVG:** a drawing whose patterns, masks, clip paths, filters, markers or uses refer to one another more than 512 deep, in a loop or without
  end, or that would take too much work to draw (about 2 s for a thumbnail, 20 s in the viewer, 2 min for SVG to PNG), is refused with the reason.
- **Sand3D** programs are not sandboxed on macOS (there is no macOS release).
- **Licences:** Apple Sharp and FLiTo are for research only, Dust is for non-commercial use, and the MiniMax licences behind H3 Image to Splat
  leave out the EU, the UK, South Korea and the US.

## [0.1.3] - 2026-12-22

### Added

- **SANA-Video 2.5:** video with synchronised stereo sound and speech from one prompt, 5 to 15 s at 768p, with nodes that write the
  three-part prompt (LTX pack, template "SANA-Video 2.5 text to video with sound"). The few-step files (NVIDIA's bf16 file or an int8 repack)
  are labelled with the MiniMax H3 Community License, the base model with Apache-2.0. The runs used the int8 few-step file; the base model and
  the prompt writer were not run with real weights. Core has the new schedulers `uniform` and `sana_video25_fewstep` and the sampler
  `flow_renoise`.
- **SenseNova U1.6:** one 8B model for text to image, editing with one or more pictures and self-correction (a first picture, the model's
  critique, a revision), with 8-step and 4-step LoRAs (core pack, templates "SenseNova U1.6 text to image" and "SenseNova U1.6 edit a
  picture", Apache-2.0). It reads int8 ConvRot or bf16 single files, the release folder or GGUF; the runs used the int8 file.
- **TaoMate-RefVSR:** video upscaling x2, x3 and x4 on MiniMax H3 Ref2VA with a prompt, up to four reference pictures and an HD opening
  frame (restoration pack, template "TaoMate-RefVSR video upscale"). MiniMax H3 licence, no commercial use. It was run at x2 and x3 on clips of
  up to 81 frames; x4, longer clips, 2K output and the int8 and bf16 bases were not run.
- **Loxi-Edit:** replace the person in a video with the character of one picture, streamed in chunks with the clip's sound kept (core pack,
  template "Loxi-Edit character replacement", 1.3B, four steps, Apache-2.0).
- **ObsSplat:** video upscaling x2 to x8 and up to x8 the frames, with scene cuts, tiles, a region and LoRA adapters (restoration pack, template
  "ObsSplat video upscale and frame interpolation", Apache-2.0).
- **MOSS-SoundEffect v2.0:** sound effects and ambience from English or Chinese text, up to 30 s at 48 kHz (music pack, template
  "MOSS-SoundEffect sound effect", Apache-2.0).
- **Overtone:** compressed or band-limited audio (MP3, AAC, Ogg, Opus, low-passed) restored to 48 kHz stereo in two flow steps, base and
  small models (restoration pack, template "Overtone restore audio", Apache-2.0).
- Graft now offers downloads for 218 models instead of 200.

### Changed

- The 0.1.x freeze has the new nodes, model rules and downloads added; nothing that 0.1.2 promised changed.

### Fixed

- An Assistant answer that went on after a stop, and ended between two looks of the panel, now shows its end.
- With Work offline on, the sizes of a setup are estimated instead of asked for from the package servers.

## [0.1.2] - 2026-12-22

### Added

- **Kandinsky ImageSR 2.0 and 2.0 Flash:** one-step picture clean-up and 2x/4x upscaling with a creativity control (restoration pack,
  template "Kandinsky ImageSR upscale a picture").
- **Kandinsky VSR:** upscale video x2, x2.25 or x4 with Kandinsky 6.0 VSR 2.0 (restoration pack, template "Kandinsky VSR video upscale").
- **Direct3D-V3:** refine a coarse 3D model into a detailed one with a picture of the same view (3D pack, template "Direct3D-V3 photo to
  detailed 3D model", with TRELLIS.2 as the coarse mesh). The example that makes the picture first as a clay render uses Qwen-Image 2.1
  Turbo, whose licence is non-commercial.
- **Cohere Transcribe 2.0 and Nano:** speech to text in 14 languages, word timestamps, verbatim or clean text, and a node that times a
  known text (lyrics) against audio (speech pack, template "Cohere Transcribe subtitles").
- **VoxCPM2:** text to speech in 30 languages at 48 kHz, a voice designed from a description, cloning from a clip with style control, and
  the closest clone from a clip with its transcript; the sound streams while it is made (speech pack, template "VoxCPM2 voice design").
- **Ideogram 4.6 dev:** text to image with text that reads, and picture editing from reference pictures, with its step LoRAs (2 and 3
  steps), outpaint and restore LoRAs, a magic prompt that writes the JSON caption, a caption node and snapback that puts the
  untouched pixels back (core pack, templates "Ideogram 4.6 text to image" and "Ideogram 4.6 edit a picture"). The weights are free to
  use below 1 million USD yearly revenue and need a licence from Ideogram above it, and they are gated: accept the terms on Hugging Face and save
  your token ([Gated models](docs/models.md#gated-models)).
- **OmniVoice:** text to speech in more than 600 languages at 24 kHz, a voice designed from attributes, cloning from a clip with its
  transcript, laughter and other sounds and pronunciation hints in the text (speech pack, template "OmniVoice clone a voice"). The
  weights are for non-commercial use (CC-BY-NC); the audio tokenizer in the download is under Boson's Higgs Audio 2 Community License.
- **Qwen4 35B-A3B** is in the Assistant's model list. It was scored with the Assistant's 20 tasks: as many solved as Qwen3.8 27B but
  slower, so it is not suggested for a card ([The Assistant](docs/assistant.md)).
- Graft now offers downloads for 200 models instead of 180.

### Changed

- The 0.1.x freeze has the new nodes, model rules and downloads added; nothing that 0.1.1 promised changed.
- The docs name the card size they were measured on, not the card's model.

### Fixed

- A compiled model that runs on the processor while a graphics card is present no longer compiles again on its second run (the int8
  rotation tables were prepared for the card instead of the processor).

## [0.1.1] - 2026-12-21

### The big things

- **The Assistant.** A chat beside the canvas (Ctrl+I, the third tab of the right sidebar). Ask in plain words: it builds, changes,
  repairs, explains and runs workflows, shows each step, and every answer is one Undo. It runs on your own card in Graft's own worker and
  sends nothing anywhere. The model that fits your card is suggested: Qwen3.8 27B on 24 GB, Gemma 4 12B with thinking on 16 GB,
  Qwen3.5 9B high quality on 12 GB, Qwen3.5 9B on 8 GB, Qwen3.5 4B below. A PC with nothing yet sets up Python and the model in one step.
- **Your own Claude Code or Codex in the chat.** Choose Claude Agent or Codex in the model picker: the same chat, tools and Undo, under your
  own account there, also on a PC without an NVIDIA card. Graft has no login of its own, reads none of their files, and asks before the first
  message where your words go ([Claude Agent and Codex](docs/outside-agents.md)).
- **"Install what this workflow needs."** The Assistant lists every missing model with size, source and licence, picks the size that fits your
  card, asks once, downloads in the background (pause, resume, also after a restart) and fills the inputs in. MCP clients have the same as
  `prepare_workflow`. Graft now offers downloads for 180 models instead of 44.
- **The Sampler starts with settings that fit the model.** Wiring a model in sets the steps, CFG, sampler and scheduler that fit it (also
  Turbo, Base and other variants), only where a value is unset or still the one of the model before, in the same undo step. The Sampler's menu
  has Use the Model's Settings. Saved workflows are not changed (#171).

### Added

- The Assistant asks its questions in the chat (downloads, Python setup, a node that sends something out), shows a run with its step and
  results, keeps a history of chats you can rename and delete, and can be asked about a node or an error from the canvas, the Queue, the
  status bar, the start screen and the Help menu.
- The model picker shows what is on this PC, models to download with the one for your card marked, Claude Agent and Codex, and a file of your
  own. Downloads pause, resume and cancel.
- The Assistant can use Gemma 4 12B, also to look at pictures, and language models you already have.
- Agents can list and open the workflows Graft ships with: the MCP tools `list_templates` and `open_template`.
- Preferences > Python and Media shows Python environments that nothing uses any more and removes them after a question;
  `graft env gc` does the same (#177).
- For plugins (provisional): add a sampler to the Sampler's list (`register_sampler`), outputs that follow a setting (`Out(when=...)`),
  read a video of any length piece by piece (`open_video`), show sound, pictures and text on a node while it runs (`ctx.stream`),
  `graft.model_folders()`, families declare their sampling settings (`sampling`), and in `graft_core.toolkit`: `cover_crop`, `auto_dtype`,
  `compute_dtype`, `FILE_DTYPES`, `valid_frames`, `latent_frames`, `pixel_frames`, `parse_rule`, `with_inputs`, `cfg_mix`, `SAMPLERS`,
  `FLOW` (#175, #176, #178). `edit_graph` answers with the fitting settings in `fitting`.

### Changed

- Words: labels are in sentence case (CFG rescale, CLIP vision, T5 dtype), the text encoder is called Text encoder everywhere it was CLIP,
  and `remove` takes away a variable, a plugin or the Hugging Face token (`clear` and `delete` still work). Search finds nodes by the old
  and the new words (#179).
- Wan, Fun, video to video, LTX, Trim and fit and Animate share one cover-and-crop, and the frame rules of Wan, Hunyuan, LTX and H3 are read
  in one place. Results are unchanged bit for bit (#176).
- The Sampler names a node whose input the model does not read (Wan image to video on a text to video model, FLUX guidance on schnell)
  instead of dropping it in silence (#175).
- The template "MiniMax H3 regenerate a clip at 1440p" keeps faces, lettering and fine detail of its 768p clip: it enlarges the frames, not
  the latent, and refines in 2 steps from a lower start. Saved workflows keep their own settings (#174).
- RelayVSR upscales a frame that does not fit the card in overlapping parts, so 640x384 to 2560x1536 also runs on 8 GB. Where the whole
  frame fits, the result is unchanged (#172).
- Language models in w4a8 form load in seconds instead of up to two minutes, and GGUF language models open faster.

### Fixed

- Sharp previews (small decoders in `vae_approx`) and `embedding:name` are found in every model folder, also one added in Preferences or
  reached through a link (#173).
- SDXL previews no longer show a violet tint in unfinished steps, and the small decoders for FLUX.1 and Z-Image (taef1) are read.
- Starting Graft right after it was closed or killed opens the window instead of an error (#180).
- On virtual machines that promise AMX without having it (seen on Windows on Azure), a model computed in bf16 on the CPU ended the worker;
  Graft now keeps oneDNN off AMX there (#181).
- A long video loaded with Load video was refused by every node it went to (#178).
- A model that was streamed because memory was short runs whole again as soon as it fits, and after running out of memory on the card the
  next run no longer fails with tensors on two devices.
- A node's warning is also shown for a Sampler result that comes from the disk cache of an earlier session.
- With two graphics cards, the worker numbers them as the driver does, so models are sized for the card they run on.
- Workers no longer let a library look for the network by itself at start.
- Scripts that wait for a job through the engine no longer hang when it has ended already.

## [0.1.0] - 2026-12-20

The first release that promises to stay compatible. Workflows saved by any alpha open and mean the same, and what you make with 0.1.0 (workflows,
plugins, scripts, agents) keeps working in every 0.1.x release. Most of the work went into that, and into running the shipped workflows
again, also with a card limited to 12 and 8 GB.

### Before you update

- **Windows: files you keep in the folder `current`, where the program is.** The update replaces that folder. 0.1.0 moves everything of yours
  out of it first, to `My files` beside `current`, also when an alpha updates or you run the new Setup.exe. Portable mode
  (`graft.portable`, `data`, `workflows`, `config.toml`) goes one folder up and works on. You do not have to move anything yourself. Still, it is
  the alpha's updater that replaces the folder, so make a copy of what you cannot replace.
- **The first start may ask to renew the Python packages.** Choose **Set up**. Most of them are in Graft's cache already, so the download is small.
  Coming from alpha.5 or alpha.6 you get a new Python environment; the one before stays as a folder in `e`, in Graft's data folder, so that you
  can go back. Delete it when you no longer need it.
- **Z-Image and Krea 2 have new CFG numbers**, one higher than before. Your saved workflows and recipes are changed for you and give the same
  pictures. If you type these numbers by hand or in a script, read "CFG is one scale" under Changed.
- **The first run of a workflow can take longer:** the cached results of nodes written in Python are made once more. Nothing else is lost:
  workflows, outputs, settings and encoded prompts stay.
- **Some results differ from before with the same seed.** They are listed under "Results that differ".

### The big things

- **A promise for 0.1.x.** Names and meanings of nodes, files, the plugin SDK, commands and agent tools stay. What is covered and what is not is
  [written down](docs/contracts/README.md#compatibility-in-01x), and every change to Graft is checked against it.
- **Unsaved work comes back after a crash**, a power cut or the end of the desktop session. The next start opens the unsaved tabs again as they
  were; one line says so and offers Discard. When the file of a workflow was saved later, both are kept ([After a crash](docs/workflows.md#after-a-crash)).
- **An update no longer deletes your files.** On Windows this is about the folder `current` (see above), on Linux about workflows saved beside the
  examples, which went with the version they came with. When one of your files is in use, Graft does not update and names it. Running Setup.exe
  again and uninstalling leave your files too. Settings, open tabs and linked plugins follow to the new place
  ([What an update replaces](docs/getting-started.md#what-an-update-replaces)).
- **Large models on small cards.** More of what a run needs is planned ahead. After an out-of-memory error Graft tries again with clearly less of
  the model on the card, at the end with one block at a time, and starts that way when the same model and size run again soon after
  ([Memory](docs/models.md#memory)). [Times and memory](docs/models.md#times-and-memory) lists what ran with a card limited to 12 and 8 GB.
- **MiniMax H3 at 2560x1440** (template "MiniMax H3 regenerate a clip at 1440p") runs on a 24 GB card. It ran out of memory before.
- **One name for one thing.** Inputs, outputs and choices that meant the same had different names from node to node (`length` and `frames`,
  `storage` and `weight_dtype`). They now have one. Old workflows open as before, with links, recipe fields and choices, favourites are found
  again, and `--set` and agents may still use the old names. [Every old and new name](docs/renamed.md).
- **A loader says what it loads.** "Load diffusion model" loaded FLUX.1 and nothing else. It is **Load FLUX.1 model** now, beside Load Wan
  model, Load Z-Image model and one for each other family. A file of another family no longer ends in an error about missing tensors: the
  node names the one that loads it and can put it in its place, with file, wires and values. An imported ComfyUI workflow and a file dragged
  from the Models panel get the right loader by themselves. A search for "load diffusion model", "unet" or "load model" finds every loader.
- **A setting that has no effect is named.** A node that is wired but cannot act in a run (CFG methods on a distilled model, Context windows on a
  picture, a step cache in front of a node with a sampler of its own) did nothing and did not say so. The run goes on as before, and the node
  shows a warning mark. Its hover card, the log and `graft run` say what did nothing, why, and what to do.
- **One broken plugin no longer stops Graft.** It is turned off with the reason, together with the plugins that need it, and everything else
  runs.

### Changed

- **CFG is one scale for every model.** Z-Image and Krea 2 counted from 0. Now CFG 1 is one pass there too (Z-Image Turbo, Krea 2 Turbo), and what
  was 3.5 is 4.5, as in ComfyUI. Where the CFG comes over a wire, or with Perp-Neg or Mahiro guidance, a saved workflow keeps its old loader,
  marked "older CFG scale", and its old numbers. A value you give with `--set` or `--input` to a file that an alpha saved still counts as that
  file does.
- **Load, Save and Preview video and audio** are now the nodes that pass a whole clip (pictures, frame rate and sound) or sound. The older ones
  that pass frames or files still run in saved workflows, but are hidden from Add Node. Save audio writes title, prompt, lyrics and workflow
  tags. All templates use the new ones.
- **Pickled model files** (`.pt`, `.pth`, `.ckpt`, `.bin`) are read for their weights only, in every node. A file that holds anything else is
  refused before any of it runs, with a message that names what it holds; detectors may hold PyTorch and ultralytics network layers
  ([Pickle files](docs/models.md#pickle-files)).
- **Load text encoder** and **Load Wan text encoder** find the model family themselves (`auto`): from the file, or from the model it is used with
  when one encoder serves two. Saved workflows keep the family they ran with.
- **LTX-2.5 picture guides** stop and say so without an ffmpeg that has libx264. Before, the picture was used as it was and gave another
  result. `crf` 0 uses the pictures as they are.
- **VAE decode video** at fps 0 plays a Wan 2.1 clip at its 16 frames per second instead of 24. A rate you set stays.
- **Templates:** the tiled upscales of Krea 2 and Qwen-Image 2.1 use denoise 0.15 instead of 0.35, which redrew each tile in colours of its own;
  these two and the FLUX and Z-Image ones blend their tiles over 64 pixels instead of 8. Hunyuan3D uses CFG 2, and Pixal3D a field of view of 20
  degrees. Saved workflows keep their own values.
- **Model lists:** a model loader lists the files of its family, and preprocessor and face nodes leave out files that are known to be something
  else.
- **Commands:** `graft vars remove` beside `delete`, and `--target` beside `--targets`; `--input`, `--set` and `--target` can all be repeated.
  `--approve side_effect` and `--approve load_unsafe_model`, which did nothing, are refused with the reason: leave them out.

### Results that differ

With the same seed, these do not give the same result as before:

- **Clips with CFG** compute the prompt and the negative prompt one after the other on every card, and **Wan VAEs** (Wan, Qwen-Image, Krea 2, Anima)
  work one latent frame at a time. The result no longer depends on how much memory is free, and the memory a large card used for the
  VAE fell by half. Small things in a clip can move, such as the steps of an animal.
- **Tiled upscale** with a seam fix, **Color match** with "mkl" and **Hunyuan3D paint**, because they were wrong (see Fixed).
- **Runs that combine guidance settings**, because some of them were lost (see Fixed): CFG rescale (or Z-Image's `cfg_normalization`) with APG,
  CFG-Zero*, TCFG, FreSca or Perp-Neg, two guidance nodes in a row, and guidance nodes on InfiniteTalk, HuMo and LTX-2.5. MiniMax H3 with CFG above
  1 and a negative prompt stays as it was, with a warning that it is made for one pass.
- **LTX-2.5 with a keyframe below full strength:** its noise changed with every start of Graft and no longer does.
- **MiniMax H3 above about 14 seconds at 768p, or at 1440p,** works in pieces to save memory and differs by rounding only.

### Added

- **Prompt schedules** (`[fox:cat:0.5]`, `[fox|cat]`) work with Wan, HunyuanVideo 1.5, FLUX 3 and MiniMax H3-Image. MiniMax H3 and LTX-2.5 cannot
  change the prompt on the way and say so in the log. Time codes such as `[00:05]` are plain text
  ([Prompt schedules](docs/prompt-schedules.md)).
- A run that needs a model says which one in plain words and offers **Download** where Graft can get it.
- **Face detailer** and **Detail pass** offer every sampler and scheduler the Sampler has.
- A whole number is a seed wherever one is asked for, up to 9223372036854775807.
- **For scripts and agents:** `graft env status` and `graft env plan` take `--json`, the `graft graph` commands that write a workflow take `--output`,
  and the agent tools `run` and `validate_graph` take the path of a workflow. `graft graph migrate` writes an old workflow with the new names. The
  fields of every JSON answer and the exit codes are part of the promise.

### Fixed

**Updates and files**

- **Restart to Update on Linux** started the new version with the Python nodes of the one before until Graft was started again. 0.1.0 uses
  its own from the first start, also when an alpha updated to it.
- A full disk or a data folder that cannot be written is said with what to do about it, on Linux also in a small window when Graft was started
  from the menu. It no longer empties the favourites, the run options or the state of the Python environment.
- A workflow of a newer Graft keeps the fields this one does not know when it is opened and saved here. A file of a newer format says so.
- **A model file stays what a workflow saved it as**, also when a later Graft or a plugin knows the same file as something else; the
  workflow was refused then. Model lists show such a file under each.
- **Deleted secrets:** on Windows a secret could still be read after it was deleted while others were saved or read at the same moment.

**Memory**

- Running out of memory is no longer taken for something the card cannot do. Int8 layers, compiled blocks, the fast text decoding, attention
  backends and cropped regions turned themselves off for the rest of the session. An int8 layer that does not fit now works in smaller
  parts, with the same numbers (Qwen-Image 2.1 on a card limited to 8 GB: 8 s instead of 19).
- Graft plans for what it left out before: the pictures and the cache of Qwen-Image 2.1 editing, the start picture of Wan 2.2 TI2V 5B, int8
  layers, VAE decode with alpha, and caption, upscale, depth and CLIP vision models. Qwen-Image 2.1 editing with three pictures works with a card
  limited to 8 GB.
- **A large LoRA on a quantised model that streams** no longer fills the card, and it leaves the card with its model, so the decode after it has
  that room.
- **ACE-Step and ACE-Step Flash on a small card** no longer stop with "Expected all tensors to be on the same device". The same mistake is
  fixed in Wan-Animate 2, Wan sound to video, YuE2, Stable Audio 3, TRELLIS.2, Pixal3D, Kokoro, Interpolate frames (RIFE and FILM) and model
  upscaling. A card that holds the whole model makes the same as before.

**Pictures, video and 3D**

- **Tiled upscale** with the seam fix "band" no longer leaves stripes of coloured noise, and all seam fixes fade out on both sides of the seam.
  Without a seam fix the result is the same as before.
- **Color match** with the method "mkl" no longer turns pictures with little colour green and magenta.
- **Latents with picture and sound** (MiniMax H3, LTX-2.5) keep their sound in Upscale latent and Set latent noise mask, where it was lost. Batch
  latents and Batch to list say to split them first.
- Latent, video and audio tools no longer drop the frame rate, the batch numbers or the channel names of what they change; a clip at 29.97 stays
  exactly that.
- **Empty audio-video latent** with MiniMax H3 makes whole clips at every length, with the sound as long as the picture, and Latent info counts
  their frames right.
- **Settings that were lost without a word now act:**
  - Variation seed, Detail daemon, Skip-layer guidance and a LoRA strength schedule on MiniMax H3 and LTX-2.5; APG, CFG-Zero*, FreSca, TCFG and
    Perp-Neg on LTX-2.5, where they stopped the run.
  - CFG rescale together with APG, CFG-Zero*, TCFG, FreSca or Perp-Neg, and perturbed-attention, skip-layer or Mahiro guidance wired in front of one of
    them.
  - CFG rescale and those guidance nodes on InfiniteTalk, HuMo and LTX-2.5 with LTX guidance.
  - Perturbed-attention and skip-layer guidance on Qwen-Image 2.1. Perp-Neg keeps the CFG formula of Z-Image, Krea 2, MOSS-Image and Qwen-Image.
- **Concat conditioning** joins all of a prompt for LTX-2.5, MiniMax H3, HunyuanVideo 1.5 and Qwen-Image 2.1, not only its words.
- **Hunyuan3D paint** keeps the photo's colours (a red robot came out orange), and places none of its six views see take the colour of the part
  they belong to instead of grey patches ([#161](https://github.com/afterlab/graft/issues/161)).
- **Pixal3D's field of view** is explained where you set it: it is the angle of the square around the object, not of the whole photo
  ([#160](https://github.com/afterlab/graft/issues/160)).
- **Merge checkpoints** refuses an eps and a v-pred model and names both files; merges and **Bake LoRAs into checkpoint** keep the prediction
  type in the new file ([#162](https://github.com/afterlab/graft/issues/162)).
- **Load text encoder** in a Krea 2, Z-Image or Qwen-Image workflow saved without a family gets the one its wires need; the workflow was refused.
- **Stabilize** gives the same clip every time, and cancelling it, Deinterlace, Denoise (video) or Detect crop bars ends ffmpeg at once. Reading a
  video's details and the effect nodes stop at a cancel too.

**Sound**

- **Separate stems (RoFormer)** works with a mono checkpoint: it runs on each channel, and the stereo picture stays.
- **Empty audio latent** can be wired to other nodes: every workflow that used its latent was refused.
- **Chatterbox speak** says in the log when a text helper for Japanese, Hebrew, Chinese or Russian is missing, and **Perth watermark detect**
  refuses a batch of clips instead of reading only the first.

**In the window**

- **A finished subgraph** shows the time of everything in it. It showed the time of one node in it.
- A model file that you put into the default models folder shows up by itself. Before, it took Rescan or a restart.
- Files dropped on the window open also right after a key press.
- Model, encoder and tag names read as their makers write them (FLUX.1 dev, TRELLIS.2, LTX-2.5), and **Add Node** names each category once. An
  agent's search for "load image" puts that node first.
- The Log shows your local time. Node help, the tour and About close with Escape. The Plugins window follows a Python setup that ends while
  it is open, and the percentage of that setup no longer says 100% before PyTorch is there.
- Errors from model files and audio nodes say what is wrong without a Python class name, and a message of several lines is no longer cut
  after the first.

**Templates and examples**

- Those that showed nothing of what they are for now do: the face detailers draw a person, "fix the faces" starts from a photo with a face, the
  stem examples have a voice, the sound example has sound, the first and last frame differ, and the Wan 2.1 fox is close enough to see.
- The SDXL ControlNet examples use a union file, which works with any SDXL checkpoint, and the v-prediction examples use Euler.
- The FLUX.2 dev and Wan 2.1 video to video templates save their files under their own name.

### For plugin authors

- **A stable base.** `graft_core.toolkit` has what a plugin may build on: model files, text encoders, LoRA, sampling, tiled VAE runs, saving and
  more. Graft's own packs are built on it too. The [plugin guide](docs/plugins.md) and [Porting a model](docs/porting-a-model.md), which shows a
  model family in code, are written anew for it, and `graft plugin new --toolkit` writes a plugin that uses it.
- **Two lists of names: promised and provisional.** What `graft` and the toolkit promise for 0.1.x is in `__all__`. What follows new models, such
  as sampler hooks, the insides of LoRA files, frame guides, references and ONNX models, is in `PROVISIONAL`: it works, and a later 0.1.x may
  change it. [Both lists](docs/plugins.md#what-a-plugin-may-import).
- **A plugin that requires Graft's core pack always runs beside it.** A different package version in its lock file used to move it into an
  environment without the toolkit, where it could not load. Now Graft's versions win, and the plugin is turned off only when its own version
  ranges exclude one of them, with the package and both versions named. Declare ranges, not exact versions
  ([Environments](docs/plugins.md#environments)).
- **Renaming without breaking workflows:** `was=` and `choices_were=` name what a node, an input, an output or a choice was called before. Saved
  workflows, recipe fields, reroutes, edits, paste, `--set` and agents all take the old names.
- **Names belong to someone.** What a plugin registers (an architecture, a loader, a sampler hook, a text recipe and so on) starts with the
  plugin's own name. When two plugins register the same name, the first keeps it and the second is turned off with a message that names both;
  before, the last one replaced the other in silence. Graft's own packs come first.
- **`python -m graft check`** finds more before a user does: imports outside `graft` and the toolkit, names without an owner, a former name that is
  still in use, a plugin that cannot be imported (file, line and reason), a model input the node does not list, a category outside Graft's tree,
  a dependency with one exact version or no range, types Graft does not know, a default its own input refuses, and a key of `[tool.graft]` that
  does nothing. It also lists the provisional names a plugin uses. Graft loads installed plugins as before.
- **A plugin says which Graft it needs.** `build-manifest` writes the SDK it ran with. An older Graft then loses only the nodes or controls it
  cannot read, or turns the plugin off and says why. A plugin also keeps loading when a newer Graft words one of its own inputs differently.
- **New in the SDK:** a pattern for a text input, a description for an output, "at least one of these inputs", model handles of a plugin's own
  kind, Graft's outputs folder for any node, a latent's small preview picture, the free RAM, and a shared base class of all errors.
- **A model family of a plugin** is among the choices of Empty latent, Load text encoder and Load VAE.
- **`ctx.cache_dir`** is a folder of the plugin alone, as documented. It was one folder for all; a plugin finds a copy of what it kept there.
- **No old result after an edit** of a plugin that another one uses, or of the SDK: the cache now follows their code too.
- A node that gives an Image with a channel count other than 3 gets a warning that names the output. The picture is passed on as before.
- The sample plugins can be copied out of the repository, and have tests that need no window and no graphics card.

### Known limits

- **Windows** was tested by automated tests only, a first start and an update from alpha.7 among them. The packages are not code-signed yet.
- **An NVIDIA card** is needed for making pictures, video, sound and 3D models. There is no macOS version.
- **The 8 and 12 GB runs** were made on a 24 GB card with a limit, not on real small cards, and most of them took the prompt from the cache: how a
  large text encoder behaves on a small card was not measured.
- **TRELLIS.2 and fur:** loose fur, a reddish colour and a cut tail are the model's own limit: the official code gives the same result on the
  same noise. The 1024 cascade does much better than the 512 template ([#159](https://github.com/afterlab/graft/issues/159)).
- **Pixal3D** does not estimate the field of view from the picture: the estimator of the official code may not be used commercially.
- More about single models is in [Models](docs/models.md#known-limits).

## [0.1.0-alpha.7] - 2026-12-19

The 3D and Restoration release: a photo becomes a textured 3D model you can turn in the window, and pictures, clips and faces
are restored and enlarged. A workflow now names the model it needs and offers the download on the node, every size comes out as
you asked for it, and an AI agent can build a workflow from the tool descriptions alone. [Models](docs/models.md) lists what
works out of the box.

### Known limits

- **TRELLIS.2 and fur:** an animal's fur comes out as loose sheets, with a colour that is too red
  ([#159](https://github.com/afterlab/graft/issues/159)). Solid objects come out well, and its template starts from a picture of a boot.
  Pixal3D made a clearly better fox from the same photo.
- **Pixal3D's field of view** is not estimated from the picture. With a wrong one, loose parts can float beside the object; set about 20
  degrees for a product picture taken from a distance ([#160](https://github.com/afterlab/graft/issues/160)). Its models stand as the
  camera saw them, so a photo taken from above gives a tilted one, and the four-view example has a small cracked patch on one cheek.
- **Texture atlases** of TRELLIS.2 and Pixal3D models often have thousands of small charts. They look right on the model but are hard to
  paint on by hand.
- **Restoration:** GFPGAN and RestoreFormer++ draw a likely face, not the lost one, and tend to smooth freckles away. SeedVR2 is a little
  softer in the few frames where two batches of a clip join, and RelayVSR at 2x leaves a very faint grid on flat areas.
- **Small cards:** the 12 GB runs of these models were made with a memory budget on a 24 GB card, not on a real 12 GB card.
- **Hunyuan3D 2.1** has a licence with limits: it does not cover the EU, the UK and South Korea, needs Tencent's permission when
  your products have more than 1 million monthly users, and forbids using its output to improve other AI models. See
  [Models](docs/models.md#3d).
- **Hunyuan3D's paint** shifts some colours (a red robot came out orange) and can leave small grey patches where few of its six views
  see the surface ([#161](https://github.com/afterlab/graft/issues/161)). Like TRELLIS.2, it is weak at fur.
- **Merge checkpoints** does not refuse two SDXL files of different prediction types (eps and v-pred). Their mix renders noise
  ([#162](https://github.com/afterlab/graft/issues/162)).
- **3D models** take one object per run and guess the sides the picture does not show.
- **Video upscaling** with SeedVR2 and RelayVSR holds the whole clip in memory, so keep long or very large clips to a range.
- **Exact sizes:** Wan Animate, InfiniteTalk, Wan S2V and Qwen-Image-Layered cannot crop to an exact size. Ask them for a size the
  model can make.
- **Compressed meshes** (Draco, meshopt) do not open in the mesh viewer; it says which compression the file uses.
- **Windows** was tested by the automated tests only for this release; nobody has looked at the mesh viewer there yet.

### Added

- **3D from a picture.** TRELLIS.2 (512, and the cascade to 1024), Pixal3D (one picture, or several views of the object) and
  Hunyuan3D 2.1 (the shape, then its textures painted from six views). Each has a template that starts from an ordinary photo:
  BiRefNet cuts the object out first. On a 24 GB card the TRELLIS.2 template took 11 seconds from the picture to a GLB with 500,000 faces and
  its textures, the Pixal3D template 23, and the Hunyuan3D template about 50 to 70. With a 12 GB memory budget TRELLIS.2 took 15 seconds and 9.7 GB, and
  Hunyuan3D 64 seconds and 9.1 GB.
- **3D tools.** Save mesh writes GLB or OBJ with a poster picture. TRELLIS.2 textured mesh, which also finishes the Pixal3D models, cleans a
  surface, closes small holes, simplifies it, unwraps it and bakes its colour, metal and roughness textures; Clean up mesh does the
  first steps for any mesh without textures. Render mesh preview draws a still or a turntable. No CUDA mesh library has to be installed.
- **3D in the window.** Outputs opens GLB, glTF and OBJ: drag to turn, right-drag to move, scroll to zoom. The panel's filter has a
  3D entry, the poster is the thumbnail, and deleting a mesh takes its poster, material and textures along. A mesh of 1.1 million
  triangles turns at about 30 pictures per second.
- **Upscaling and restoration.** SeedVR2 (3B and 7B) restores and enlarges pictures and clips in one step: a picture from 512 to 1024 px
  in 1.3 seconds on a 24 GB card. It picks smaller tiles by itself when the card is short of memory, and the 7B ran with a 6 GB budget.
  RelayVSR enlarges clips 4x or 2x and keeps their sound, 46 frames to 1280x768 in 3.1 seconds; its Window blend keeps fine texture
  from jumping at its reference frames. Restore faces finds every face in a picture and repairs it with GFPGAN v1.4 or
  RestoreFormer++. Templates: SeedVR2 restore and upscale a picture, RelayVSR video upscale, Face restoration of a photo.
- **Clean up old footage.** Deinterlace, Denoise (video), Deflicker, Stabilize and Detect crop bars work on any clip without a model.
  Perspective correct flattens a photographed page from its four corners, and Keystone straightens a leaning building. Two examples
  show them.
- **Merge and bake.** Merge checkpoints (weighted or add-difference, two files of one family) and Bake LoRAs into checkpoint write a
  new checkpoint file, also as fp8. It is in the model pickers as soon as the run ends, with no folder to add. An example shows both
  with SDXL.
- **Models offered where they are missing.** A node without its file says what it needs in its own field, such as "needs Qwen3-VL-8B
  text encoder", and its list and the Models panel offer the download with size and licence. An empty slot fills itself when a
  fitting file arrives. 44 models can be downloaded this way, among them every file of the 3D and restoration models.
- **Separate plugins.** Two new ones live in their own repositories: [graft-heic](https://github.com/afterlab/graft-heic) loads HEIC
  photos, and [graft-diarize](https://github.com/afterlab/graft-diarize) finds out who speaks when and names the speakers in subtitles
  ([Plugins](docs/plugins.md#separate-plugins)).
- Each family comes with a template, an example workflow and a family page in `docs/families`.

### Changed

- **Exact sizes.** A width and height the model cannot make directly is drawn at the next size it can and cropped back, so 1920x1080
  gives 1920x1080. It works for a size preset, for separate width and height, in the app, with `--input` and `--set`, and for
  agents. The FLUX.1 templates offer 1920x1080 and 1080x1920, and a list of presets shows only the sizes the model is made for.
- **Text encoder lists** show only the files that fit the model family.
- **Agents (MCP).** `edit_graph` explains its terms and has ten examples that work as they stand, `describe_node` returns a ready
  `add_node` operation and lists the inputs it still needs, and `get_outputs` says what comes back. A node type is called `type`
  everywhere (`ty` is still read). A size input takes any `"WxH"` the model supports. The whole tool list is a third shorter.
- Alt+A and Alt+Shift+A on a node with two lists mean the list under the pointer.

### Fixed

- Two models that loaded at the same moment could leave the worker broken: every run after that failed until it was restarted.
- A step that runs out of graphics memory is tried again with the idle models moved off the card first. A step that uses no model of its
  own met the same full card again before.
- On Windows, deleting a secret checks that it has left the Credential Manager, and says so if it has not.
- A file of the wrong kind in a text encoder node fails with what the file is and which encoder the family needs.
- A model that a plugin declares but Graft cannot accept is named in the log with the reason. It was left out without a word.
- The setup without an NVIDIA card no longer lists CUDA packages on Linux: PyTorch is a 220 MB download there, not 2.7 GB.
- SDXL and SD 1.5 checkpoints with scaled fp8 weights load.
- A command such as `graft validate` leaves no temporary model index files behind.

## [0.1.0-alpha.6] - 2026-12-18

The Audio and music release: music generation, stem separation, sound for video, speech synthesis and transcription, with
the audio tools in the interface to match. It also brings the publishing nodes (variables, secrets, HTTP requests and
uploads to object storage), a ready layout for every shipped workflow, and a second run of the video checks that alpha.5
could not finish. [Models](docs/models.md) lists what works out of the box.

### Known limits

- **MMAudio, 16 kHz model:** on a slideshow of still pictures it gives about 4 seconds of sound and then silence
  (the model's own answer to stills; footage with movement fills the whole clip). The shipped example and template sound a
  moving clip of a barking dog with the 44.1 kHz model. MMAudio's sound is mono.
- **Not for commercial use:** YuE2 and MMAudio (CC BY-NC 4.0), and the CLIP file MMAudio needs (research use only). ACE Music
  V1 Flash, Stable Audio 3 and MiniMax Music 3 have community licences with their own conditions. See
  [Models](docs/models.md#audio).
- ACE-Step 1.5 can end a 30 second song early and leave a few seconds of silence at the end: the model's own ending, the
  official code gives the same.
- Chatterbox Turbo reads the tag `[chuckle]` but the laugh is not always clear. Kokoro's British voice `bm_george` is
  band-limited at about 10 kHz. The 4-source Demucs models give silent guitar and piano stems.
- Stable Audio 3 runs with plain attention; its medium model was not compared with Flash Attention 2.
- Hands and small faces still blur in fast movement in SCAIL-2, VACE 1.3B and Wan Animate; VACE 1.3B breaks them most. In
  a Wan Animate clip of 77 frames the last 4 driving frames are not rendered.
- These can be loaded but have not been checked with the real model files yet: Wan 2.1 text to video 14B and VACE 14B, Wan 2.2
  text to video A14B, Fun Control-Camera, Animate-2, MultiTalk, the LTX-2.5 dev model, and HunyuanVideo 1.5 at 1080p.
- Publishing: no OAuth, logins, cookies or sessions. A run that Isekai Core starts itself (its Generation page) speaks
  ComfyUI's API and cannot reach Graft. A headless Graft cannot read secrets, and the question before a workflow from someone
  else belongs to the window; `graft run` sends without asking. Uploads were tested against SeaweedFS and MinIO in Docker;
  Cloudflare R2 and AWS S3 use the same protocol but were not tried with a real account.
- On Windows, the menus were checked by hand in 0.1.0-alpha.5.1; the new Preferences title bar was tested by the
  automated tests only, and secrets in Credential Manager by one automated round trip on a Windows runner.

### Added

- **Music models.** ACE-Step 1.5 (turbo and base, with the 5 Hz language model; text to music, repaint and extract),
  ACE Music V1 Flash (a song with an ABC score, streamed playback and a re-render with another seed), YuE2 (lyrics to song,
  driven by an editable ABC score), MiniMax Music 3 (caption and lyrics to a 44.1 kHz stereo song) and Stable Audio 3 (small
  music, small sfx and medium; text, variation, inpaint and continuation). Music caption, lyrics formatting and tempo tools
  come with them.
- **Stems and sound for video.** Stem separation (BS-RoFormer, Mel-Band RoFormer and Demucs htdemucs, htdemucs_ft and
  htdemucs_6s) with a karaoke and a vocals template, and MMAudio (the 16 kHz small and 44.1 kHz large models), which
  generates sound for a video.
- **Speech.** Kokoro v1.0, Chatterbox (English, Turbo and multilingual, with voice cloning and a Perth watermark on by default,
  and a Perth detector) and Qwen3-TTS (Base with voice cloning, CustomVoice and VoiceDesign) text to speech.
  They run offline; the checks ran with the network off.
- **Transcription and subtitles.** Whisper large-v3 turbo with word timestamps (a 5 minute clip shows its progress), SRT and
  WebVTT load and save, a segment list for Map, and a Mux Subtitles node for soft subtitles.
- **Interface for sound.** Audio waveforms with zoom and regions, A/B audio compare and streamed audio preview; a stems view
  that plays, solos and mutes each stem and adds the mix as nodes; a lyrics editor with a structured music caption form; an
  ABC score viewer that you edit as text with a live re-render and a sine-wave audition.
- Each family comes with a template, an example workflow and a family page in `docs/families`.
- **Publishing.** Variables and secrets (Preferences > Variables, `graft vars`, the `list_variables` tool for agents): plain
  values, and secrets kept in the system keychain with the sites each may be sent to. Four nodes: **Variable**, **HTTP
  request** (a file as a form, JSON or text, with a fields rows editor), **JSON value** and **Upload to object storage**
  (S3-compatible: R2, S3, SeaweedFS, MinIO; one signed upload up to 5 GB). Pictures go without their metadata unless you turn
  it off. A workflow from someone else asks once, naming the host, before its first run. Two templates, Send a picture to
  an API and Upload to object storage. See [Variables and secrets](docs/variables.md).
- **Layout.** Every shipped workflow now opens laid out left to right, not as one stacked column with tangled wires; a
  test keeps it so. The stems view puts the nodes it adds clear of the existing ones.

### Changed

- **Preferences on Windows** has the same title bar as the main window (logo, name, minimize, maximize and close).
- **Outputs players.** The controls of a sound and of a clip sit on the bottom edge of the viewer and the waveform or clip is
  centred above them, in the same place for both; the menu is on that row. A video A/B compare does the same.
- **Outputs dates** show your local time, as the Queue does. A clip's length reads the same in its thumbnail and in the
  player, and a sound's thumbnail shows its waveform.
- **Video checks run again.** SCAIL-2 (clip, long clip and template), VACE 1.3B, Wan 2.1 first and last frame 14B and
  the Wan 2.2 Animate replacement ran once more on the final code with the real models and passed. The Animate memory plan
  that alpha.5 had not proven on the card holds: no allocator failure (1485 in alpha.5), and it runs in 402 seconds instead
  of 451.

### Fixed

- **Memory.** Unload All Models and Free VRAM release the parsed LoRA files the worker kept (1.4 GB for one large LoRA), and
  the memory card lists them while they are held. A model whose weights sit in file tensors, such as the ACE Music V1
  Flash DiT, is freed when it is dropped (it kept 5.6 GB on the card).
- The example "folder-batch" and `graft run` read a relative folder next to the workflow, not in the directory Graft was
  started from.
- Model folders without a `config.json` (Chatterbox, spaCy, Perth) are listed; the released files of the music, stems and
  MMAudio packs (ACE Flash folders, one Stable Audio 3 checkpoint as both model and VAE, Demucs `.th` files, MMAudio `.pth`
  files) fill their slots; the Whisper picker no longer takes a Florence-2 folder.
- Chatterbox voice cloning ran on the wrong device and failed; Whisper cue times and its progress bar on long clips are right.
- A saved sound now plays in the Save node behind an Encode Audio, a Save video node keeps showing its clip, and Compare
  Audio shows its two sounds as an A/B pair.
- Windows: a menu name in the title bar is cut out of the window's drag area, so a click on it opens the menu (alpha.5.1
  fixed this in the main window; a test now checks it).
- Node titles read "Save Video Clip" and "Save Audio Clip" (not "CLIP"), and the Mix, Mix List and Recombine switch reads
  "Prevent clipping".
- The welcome tour names the right menu: Edit > Add Node.
- A picture in a wide Save node is decoded at the size it shows on screen, so it is no longer blurry when zoomed out.
- A cancelled model download reads "Cancelled" in grey, not as a red error.

## [0.1.0-alpha.5.1] - 2026-12-17

A fix for Windows.

### Fixed

- **Menus on Windows.** In 0.1.0-alpha.5 the menus showed their hover colour but did not open: the new title bar took a
  click on a menu name as the start of a window move. The menu names now take the click; the logo and the empty part of
  the bar still move the window, and a double click there still maximizes it.

## [0.1.0-alpha.5] - 2026-12-17

The Video release, in a new window: video models with sound, long-video and editing tools around them, and Preferences,
Workflows, Templates, Models, Outputs and the Queue built anew. [Models](docs/models.md) lists what works out of the box.

### Known limits

- Hands and small faces blur in fast movement. MAGREF and Wan Animate keep a face only when it is large in the picture.
  More under [Known limits](docs/models.md#known-limits).
- The same seed gives another clip than before with UniPC on Wan models. SCAIL-2, VACE 1.3B, Wan 2.1 first/last frame and
  Wan Animate passed their check before the last sampler and memory changes and were not run again after them.
- These can be loaded but have not been checked with the real model files yet: Wan 2.1 text to video 14B and VACE 14B, Wan 2.2 text to
  video A14B, Fun Control-Camera, Animate-2, MultiTalk, the LTX-2.5 dev model, and HunyuanVideo 1.5 at 1080p.
- The example "folder-batch" looks for its folder in the directory Graft was started from. Pick the folder in its node.
- The new title bar on Windows was tested by the automated tests only.

### Added

- **Video models.** Wan 2.1 and Wan 2.2 (text, image and first/last frame to video, the 14B models streamed from
  disk, the 4-step LoRA pairs); Wan 2.2 Fun Control and Fun Control-Camera, SCAIL-2 (with long-clip segments),
  VACE reference and control, S2V (speech to video), Animate and Animate-2, MAGREF and HuMo; InfiniteTalk and
  MultiTalk talking video; LTX-2.5 (the audio-video transformer with its VAEs, latent upscalers, frame guides and
  DFR passes); HunyuanVideo 1.5 (text and image to video, and the 720p and 1080p super-resolution stage); and MiniMax
  H3 with sound (text, first/last frame, reference-to-video, continuation and Regenerate-2K) with H3-Image.
  Each comes with templates, example workflows and a family page in `docs/families`.
- **Control for new families.** Fun ControlNet Union patches for FLUX.2 dev and MiniMax H3.
- **Video to video.** Partial-denoise video to video for Wan, HunyuanVideo and LTX ([video-to-video.md](docs/video-to-video.md)).
- **Joint audio-video sampling,** and typed Audio and Video load, save and preview nodes with audio editing, loudness,
  audio tags and audio latent helpers.
- **Long video.** Lazy video clips and chunked processing with resume, a Wan 2.2 VAE with chunked, tiled causal
  runs, context windows and segments, image sequences and timecode nodes, and taehv tiny video previews.
- **Delivery and editing.** Save Video as mp4, webm, gif, animated webp, apng or ProRes (alpha, loop, ping-pong,
  encode presets), Remux Video, RIFE and FILM frame interpolation, video edit nodes with OpenTimelineIO and EDL
  export, titles, lower thirds and subtitle burn-in, auto-reframe to 9:16, 4:5 and 1:1 that follows a subject, 2.5D
  parallax camera moves from a depth map, and a GLSL shader node for images and video.
- **Interface.** A frame guides overlay in the viewer; histogram, waveform, vectorscope and pixel readout scopes; run a
  recipe on any output; a Pick node that stops a run at a batch and continues from the cache; character cards with
  Character and Save Character nodes; folders that keep the outputs of their
  workflows.
- **Workflows is a file tree.** The Workflows panel shows the recent workflows, your workflows folder (Graft Workflows in your
  documents, or the one set in Preferences) and every folder added with File > Open Folder…, and follows the disk. Make, rename,
  move by dragging and trash files and folders there, and duplicate workflows; an open workflow keeps its tab, its unsaved changes and its
  input files when it moves. An opened folder can keep the outputs of its workflows
  ([Workflows](docs/workflows.md#your-workflow-files)).
- **Templates is a tab of its own.** Beside Workflows, templates and examples are grouped by model family with their own search,
  the technical tests folded at the end. Opening one makes a new workflow.
- **Command line.** Batch runs with `--each` and `--watch`, Map with continue on error, and a portable mode.
- **Parts on the card.** Nodes that take a list (String template, String concat, Switch, Make list, Path join, And, Or,
  Combine conditioning, Image batch, Batch latents, Wan HuMo and MAGREF, and any plugin's) end with an "Add" row: click
  it or drop a wire on it, up to the maximum. An x takes a part out and the others move up with their wires and values.
  Also in the node's menu and with Alt+A and Alt+Shift+A. Parts can be typed on the card, and their labels match what the
  node uses ("{0}" or the given name, "Index 0").
- **A subgraph's sockets on its cards.** Inside a subgraph the Inputs and Outputs cards end with "Add input" and "Add
  output": drop a wire there, pick a free port or pick a type. Sockets can be renamed, moved and removed there and from
  the node that calls the subgraph; every call keeps its wires and values. Removing one in use first lists what loses a wire.
- The node search, dropping a wire on the canvas and dropping a node on a wire offer nodes that take a list.
- **Exact numbers on sliders.** The number beside every slider is a field now, on node cards, on subgraph nodes, in the rows of
  a LoRA node and for the onion skin's opacity: click it or reach it with Tab, type, and press Enter. A number between the
  steps is kept as typed and reaches the run unchanged; dragging still moves by steps. Up and Down change it by one step, with
  Shift by ten, also in number fields without a slider. A comma works as the decimal sign, and past a limit the field
  says which one ([Workflows](docs/workflows.md#typing-exact-numbers)).
- **A dropdown on a subgraph's input.** "Text or Dropdown…" in a String socket's menu, inside the subgraph and on its node,
  makes the input a list of named options, or text again. Options can be typed, pasted one per line, renamed, put in order
  and removed, and one is the default. Every node that runs the subgraph follows; what happens to values that were picked is
  listed before it happens.
- **A folder on every save node.** Save image, video, audio, text, image sequence, character and the other save nodes have a
  Folder field: empty saves where the project or Preferences say, which the field shows; type a folder or pick one to save
  somewhere else. A relative folder is inside the outputs folder, a missing one is made, and Outputs lists what Graft wrote
  there. It works over MCP and with `--set` too ([Workflows](docs/workflows.md#where-outputs-go)).
- **Where models are downloaded.** The Models panel shows "Downloads to" with the folder, and Change… sets another one.
- **Models in the right sidebar.** Models is a tab beside Outputs (Ctrl+5) with one list and one search: what the workflow on
  screen needs, downloads, the models loaded now with Unload and Free VRAM, everything installed by kind, and what can be
  downloaded, by name or by link. A click shows a model's details in the same place, with Move to Trash for any model.
  Storage, Rescan and the model folders are in its ⋮ menu ([Models](docs/models.md#the-models-panel)).
- **Workflow tabs.** A single click in Workflows or Templates shows a workflow in one preview tab that the next click reuses,
  until you edit, run or double-click it. Tabs can be pinned, dragged into order, renamed, duplicated and closed in groups
  from their right-click menu, with one question for everything unsaved. Ctrl+Shift+T reopens a closed one, the arrows at the
  left go back and forward through the workflows visited, and Ctrl+Tab lists them by last use. A tab shows when its
  workflow runs or failed. The open tabs return at the next start ([Workflows](docs/workflows.md#workflow-tabs)).

### Changed

- **Preferences is a window of its own.** It stays open beside the main window, which keeps working and shows each change at
  once. A search over the list of pages finds settings on every page by name, description and similar words, and each row is
  one setting: name, what it does, the control at the right. Opening it again brings it to the front, Esc and Ctrl+W close
  it, and its size is remembered.
- The Frames panel is gone; Find Node (Ctrl+F) lists the frames of the graph too. Ctrl+8 shows Templates.
- The first save of a workflow starts in the workflows folder.
- Every setting is in one place: model folders, the download folder, the Hugging Face token and the Civitai key on Models;
  notifications, keep awake and update checks on General; ffmpeg with Python; approvals with the agents. The canvas widgets
  have rows to show, hide and place them. Open config.toml opens the file behind it all.
- Folders, programs and mirrors are saved with Enter or when you leave the field; their Save buttons are gone. A row says
  when an environment variable or a development config replaces its setting.
- Step previews (method, interval, size) and the mirrors apply at once, not from the next start. Attention and compile
  apply to the next Python worker, and the row offers the restart while one still runs with the setting before.
- **Run widget.** It is a card with the node cards' radius and a drop shadow: Run (Stop while its runs go), minus, the Run
  count as a number field, plus, and a three-dots button for the Run menu. Type any Run count from 1 to 9999 (it was a
  list of fixed counts up to 100); the list is gone from the Run menu, whose Run Count… puts the keyboard in the field.
- **Minimap, zoom controls and Run widget share one placement.** The minimap takes any corner with its Snap, Fit and
  zoom box on the outer side (one box like the Run widget's, as wide as the minimap; alone in its corner when no
  minimap shows). The Run widget takes any of the eight places the minimap does not hold. Both can be dragged, and
  View has rows to show or hide each and to place them.
- The empty workflow shows a larger logo and two centered lines with Space drawn as a key.
- Windows: the menu row is the title bar, with the window controls at its right edge (no second logo and name).
- The hover and open backgrounds of the menu bar, the dropdowns and the context menus are small rounded boxes with space
  around them, one step brighter so they can be seen, the open menu a little brighter than the hovered one.
- **Outputs, simpler.** The selected output sits in one bordered box: the picture or the player, a row of controls
  under it (Fit, 100 %, zoom out and in with the zoom shown for a picture; the clip's and the sound's own controls
  stay in their players) and its name, size, date, seed and length. The box and the thumbnails are divided by a handle
  you drag; Graft remembers where you left it and a double click puts it back. The thumbnails are plain squares with a
  thin accent edge on the selected one, a clip shows its first frame with a play mark and its length, and the search
  field is the only thing above them. Show in Folder is an icon in the panel header, the kind filter, Open Files and
  Refresh are in its ⋮ menu, and the rest of an output's actions are in the ⋮ button under its picture and the right
  click menu. Restore Graph and Reuse Seed are gone: drop the picture on the canvas or use File > Import Workflow
  from PNG to get its workflow back.
- The floating Models window and the Get models card over the canvas are gone. A workflow with missing models says so on its
  nodes and with a number beside the Models button of the status bar, which also shows how far a download is.
- **Queue, in three stages.** Running, Up next and History look different and a job is in one of them only: the running job
  is tall with its node, step, time left and Cancel, the waiting ones are numbered, the finished ones are listed by day with
  a picture, their length and the time of day, and can be filtered to the failed ones. The selected job's details show beside
  the list (over it in a narrow panel): the error first with the node, Show on Canvas and Copy, then the result pictures and
  a timeline with a time ruler, one bar per node and the slowest marked. Jobs of earlier sessions open too, with the same
  details. Up, Down and Enter work in the list. Recall is called Open Workflow
  ([Workflows](docs/workflows.md#the-queue)).
- The outputs folder and the model download folder in Preferences apply at once, not from the next start. The download
  folder before stays one of the model folders, so its models are still found.
- In a folder set on the node, Save text, Save image sequence with `overwrite` and Save character replace only files Graft
  wrote, and stop with the name of any other file in the way. In the outputs folder they overwrite as before.
- Workflow tabs are flat and open into the canvas, and one line runs under all headers of the window. After closing a tab the
  one used before it comes on screen.
- Ctrl+Tab and Ctrl+Shift+Tab go through the workflows by last use; the next and previous tab are on Ctrl+PageDown and
  Ctrl+PageUp.
- All icons come from one set: the arrows of dropdowns, the marks in fields and menus and the like match the others now.
- Text that was just typed into a field is kept when another workflow comes on screen; a number typed without Enter was lost.
- The parts of a new node count from 0, as `{0}` and a Switch's index always did. Workflows with parts from 1 open and run
  as before.
- Disconnecting a part leaves it empty in its place; an empty part is ignored, or named in plain words where the node
  needs it.
- A selected card shows one border, in the selection colour, and its tag tells the state; a skipped node's border is solid.
- The Interface and Recipe dialog says that it is for the whole workflow when a subgraph is open.
- One icon stands for a workflow everywhere.
- Wan files are told apart by what they are (1.3B or 14B, text, image or first/last frame to video, VACE, Fun, HuMo,
  SCAIL-2, Animate, S2V, and the high and low noise experts), so an example takes the right one, with the LoRA of the same
  expert, when all of them are installed. The model browser shows the variant.
- The Wan examples use the Wan autoencoder when the Qwen-Image one, which has the same layout, is installed too.
- Templates and examples are named one way: the model, always spelled the same, then what the workflow does. Where a
  template and an example do the same thing, the title says how they differ.

### Fixed

- Waiting jobs can be moved and are listed as waiting until their turn. Run next, Up and Down worked only for the short
  time before Graft had read a job's workflow.
- The model download folder could not be changed in Preferences on Windows: a quoted path ("Copy as path") was refused, the
  old folder came back when Preferences was opened again, and the reason stood out of sight. Paths with quotes, forward
  slashes or other letter case work, the reason stands under the field, and a folder dialog that fails says so.
- An outputs or download folder that cannot be opened, such as one on a drive that is not there, no longer stops Graft at the
  start: it uses its own folder and says why.
- A shipped example opens under its title in the tab, the tab list, the switcher and File > Open Recent, like in the Workflows
  panel; your own files go by their file name everywhere. A file is listed once in Your Workflows, and two files of one name
  show their folders. No empty card appears at the bottom right
  while the engine is not running.
- Connecting the first part of And, Or, Combine conditioning or Batch latents no longer hides the other one.
- The border of a running node is even all around (it was thinner above the step count), a selected card's border is
  complete above its tag, and the progress bar meets the border on both sides.
- A dropdown whose value is not one of its options shows that value and says so. It showed the first option, which was not
  what ran.
- Shortcuts such as Ctrl+S work right after opening or leaving a subgraph and after opening, closing or switching workflows,
  also when the cursor was in a field. They did nothing until a click on the canvas.
- **Data loss: looking at a workflow could change it** (in every release since 0.1.0-alpha.1). When a node came on screen
  at full detail, by opening a subgraph or zooming in, its one-line fields wrote back what they could show: a text with
  several lines became one line, without its line breaks and tabs, and a number with more decimals than its step was
  rounded. This also hit colours, boxes, points and file paths that held a line break or tab. The workflow was marked
  as unsaved, and saving it kept the damage; a node that looks up lines, such as Tag Selector, then returned all of its
  lines as one. Now only your own edits change a value. Saved files are not repaired by updating:
  [Troubleshooting](docs/troubleshooting.md#a-text-lost-its-line-breaks) says how to find and restore them.
- A String declared `multiline`, or one whose text has line breaks or tabs, shows in a field of several lines, and line
  breaks of every kind, blank lines and tabs stay as they are when you edit another part of the text. Several lines
  pasted into a one-line text keep their line breaks.
- Undo, or an edit by an agent, is no longer typed back by the field that holds the cursor.
- A number field shows all the decimals of its value instead of rounding them to its step.
- Closing the title field or a note without typing saves nothing.
- The Start screen scrolls, so all templates and the recent workflows under them can be reached.
- Publishing a subgraph to My Nodes again after its sockets changed: an input that nothing inside reads yet stays on the
  node, its help page lists the sockets of now, and the message names the sockets that are gone.
- Wan LoRAs were listed as Anima LoRAs; LTX, HunyuanVideo and diffusers-style MiniMax H3 LoRAs were listed as FLUX.1 or
  unsupported.
- S2V and Animate LoRA skips and regional crops.
- The Wan examples start from pictures the models can move: a photo-like fox, a person and a speaker, with a short dance as
  the driving clip, and prompts that say what the subject does. The flat drawn fox lost an ear and grew a limb.
- A new workflow from a template finds the pictures, clips and speech the template starts with. Some templates named files
  that were never shipped, or a drawn fox where a person has to speak; where a template needs your own clip, the input is
  empty until you pick one.
- Templates show and use the same prompts and settings. VACE, Fun Control and regional prompts opened with empty prompts.
- HunyuanVideo 1.5 plans the memory a call and a decode really take (121 frames at 1280x720 ran the card full), and a long clip is
  encoded in time chunks when it does not fit whole. Wan Animate and video models with LoRAs keep more memory free as well.
- The live preview of HunyuanVideo 1.5 uses its tiny decoder (`taehv1_5`) when it is installed. It always showed the plain
  colour map.
- SCAIL-2 takes the driving clip itself with the person on each of its frames (Remove background), which keeps the character's
  face in fast movement. Replace uses the right masks, cuts the character out of its picture, so the clip keeps its own
  background, and asks for the person to replace. The examples and the template
  run this way and no longer need the DWPose files.
- The Wan 2.2 Fun Control template no longer burns bright colours.
- UniPC on Wan and other flow models is the solver of the model releases. Clips could get streaked backgrounds and burnt
  colours, MAGREF most of all. The same seed gives another clip than before.
- Wan models compute the timestep path and the head in float32, as the releases do. They were rounded to bf16, which shifts the
  whole picture: MAGREF kept a face less well than the release's code.
- Wan S2V: the mouth follows the speech with fp8 files too, and the lips are in time. The S2V, HuMo and InfiniteTalk examples
  come with a short speech clip, so they run as they are, and the HuMo 1.7B example keeps the person of the picture.
- Wan Animate: no thin black bars around a clip that almost fits, no repeated frames, and the result keeps the frame rate of
  the pose video.
- Long Wan clips (HuMo 17B, S2V, Animate) plan their memory before the first step instead of running out of it and starting
  over, and the pose and face models leave the card when the sampler needs the room.
- Before a long or large clip is sampled, models that earlier nodes used leave the card when the sampling needs their room.
  81 frames with SCAIL-2 ran out of memory on a 24 GB card with a mask model and a vision model still there.
- Text encoding and text generation with Qwen, Gemma, Mistral, umT5 and similar models work while another program holds most
  of the graphics card. They stopped with "Expected all tensors to be on the same device" when no layer of the model could
  stay on the card. When a model does not fit at all, the message names it and says how much of the card other programs use,
  and the next try no longer runs on damaged weights.
- The interpolation network runs in the compute dtype on the GPU, and RIFE and FILM files are recognised, so the example
  finds an installed one.
- Files in a kind folder one level below a model folder (`restore/frame_interpolation/`, `comfy/upscale_models/`) get their
  kind when the folder that holds one models folder per family is added as a whole.
- `graft run --set` takes a name pattern for a model (`"*conv*"`) as a graph file does.
- LTX-2.5 clips decoded or encoded in more than one part are no longer smeared for a second around the join, and the
  diffusion video decoder runs at the sizes of the examples instead of asking for 38 GB.
- An LTX-2.5 IC-LoRA trained on a smaller control video gets it at that size, so the clip follows the control instead of
  copying it, and the LTX-2.5 examples and templates have prompts whose sound is heard.
- The Wan 2.2 VAE plans its memory from measured peaks, so a 1280x704 clip no longer runs out of memory and starts over, and
  the first/last frame example moves steadily instead of jumping.
- Regional prompts and the step cache work on joint audio-video latents (MiniMax H3, LTX-2.5), and an area prompt on a
  Wan image-to-video model runs as a weight instead of failing. A model with its own output head for every step
  (H3-Image) says in the log that it cannot reuse steps.
- A picture's menu names its recipes by what they do (Vary, Refine, Upscale, Face fix); in Templates the same
  workflows keep their full titles.
- Templates and examples no longer open with one node lying on another.
- A Pick node that waits for a choice shows its candidates clearly and says "pick one". After the choice the picked
  candidate is the one highlighted and shown large.
- 2.5D parallax shows one subject in front of a background that goes on behind it: no second, torn copy of the subject
  beside it when the camera moves, and what is joined in the photo stays joined. A move that the picture and its depth
  cannot carry is made smaller, and the log and the camera path say by how much.
- LTX-2.5 audio latents have one layout on both sides of the audio-video join, so sound from a file can be joined,
  sampled and decoded.
- Auto-reframe on a clip without a face or subject stays in the centre, and glides over frames where the subject is not
  found instead of jumping.
- A 4-bit (w4a8) model whose 8-bit form would fill most of the card's memory, such as H3-Image, stays 4-bit in memory and
  on the card instead of growing to 8 bits at load. The picture is the same.
- **Graft's engine no longer takes more and more of the computer's memory.** The results kept so that unchanged steps
  need not run again were counted, up to 2048 of them, but not measured, so an evening of large pictures could fill tens
  of gigabytes. They are measured now, in RAM and on the card, and the oldest go first: by default they hold at most
  an eighth of the RAM (1 to 16 GB) and go earlier when the system runs low on memory, never those a running job needs.
  Their memory goes back to the system at once. `[cache] memory_mb`, `memory_vram_mb` and `memory_keep_free_mb` set
  other limits; a config with only `memory_entries` still works ([Models](docs/models.md#memory)).
- Models moved off the card stay within 60 % of the RAM, and idle ones leave it when the system runs low. Before, they were
  not limited unless `[workers] ram_budget_mb` was set.
- Clear Results in the Run menu clears the cached results. The resource card over the status bar only shows: GPU, VRAM
  and RAM with a chart of the last ten minutes each, the temperature and power of the GPU, and the models held. The GPU's
  temperature and power left the status bar for it. Unload All Models says what it freed and what is still held, and `graft run --logs` shows the results next to the models.
- A long session no longer keeps every job with its workflow, every output's thumbnail and every replaced preview in
  memory.
- Scope titles are written in full in a small viewer.
- The viewer's video uses the full width of the panel, the pixel readout wraps in a narrow one, and the menus of the
  viewer's buttons open under them. A search in the Workflows panel starts at the top of its results.

## [0.1.0-alpha.4] - 2026-12-15

The Image models, control and speed release: more image model families, ComfyUI workflow import, the control and
identity tools around them, faster sampling, and a round of interface work.

### Added

- **Image models.** Qwen-Image (20B and 2512) with Edit 2509 and 2511 and Layered (RGBA layers, with Save layers as
  PSD and Load PSD); Anima; MOSS-Image (with its edit LoRA); FLUX.2 klein 4B and 9B and FLUX.2 dev;
  FLUX 3 Image Klein with layout boxes and the prompt upsampler; Krea 2 reference editing. Each comes with
  templates, example workflows and a family page in `docs/families`.
- **Control and identity.** Fun ControlNet Union patches (Z-Image, Qwen-Image) and the Anima LLLite depth patch; SD 1.5
  ControlNet, T2I-Adapter and IP-Adapter, SDXL Union ProMax control types; Depth Anything 3, normal, scribble, M-LSD,
  segmentation and anime line-art preprocessors; a 2D pose editor with Render Pose; InstantID, PuLID and Face
  Similarity; FLUX.1 Redux; SAM 3 (text prompts, exemplar boxes, tracking in video) and BiRefNet background removal.
- **Regional prompting and detail.** Regional conditioning with masks and areas, a Detail Pass node with face
  detailer templates, Detail Daemon, Color Match, Curves, stylise filters and Filter Masks.
- **Prompts and text.** Prompt scheduling and alternation ([cabin:castle:0.4], [a|b]), a Variation seed node and
  LoRA strength per step; prompt autocomplete for embeddings, wildcards and LoRAs; GGUF text encoders, LLMs and
  vision files; Mistral-3, umT5 and T5Gemma text encoders; LLM generate, Describe image, Caption
  (Florence-2), Tag image (WD tagger), Save text and prompt presets.
- **Speed.** Selectable attention backends, regional torch.compile, step cache (First Block Cache, TeaCache), native
  int8 and scaled-fp8 compute, a two-tier text-encoder output cache, bislerp latent resize, sigma tools, and DyPE,
  Deep Shrink and HyperTile for beyond-native resolutions.
- **ComfyUI workflows.** Dropping or opening a ComfyUI workflow or API file converts it into a Graft graph, with a
  note at the top listing what was not carried over. See docs/comfyui-to-graft.md.
- **Interface.** Box, point and crop editors for image inputs; a queue with run next, reorder, remove, recall and kept
  history; sticky notes; named wires (Set and Get cards); node help pages from plugins; publish a subgraph to a
  user pack; rebindable keyboard shortcuts with conflict display and keymap import and export; a first-run tour;
  UI scale, high-contrast colours and a screen-reader tree for the app chrome.
- **Standard nodes.** String, regex, path, logic and math nodes.

### Changed

- ComfyUI files and images now open as a converted graph instead of only their prompt and sampler settings.
- The model slots that templates and examples fill by themselves take a file made for the model they feed, and the
  family's standard release before its edit, turbo, small or tiny variants. When nothing fits, the message names the
  file that is needed.
- **One window structure.** Each column of the window has its full height and one header line: the Left Sidebar
  (Workflows, Frames), the canvas with the workflow tabs and the Bottom Panel (Queue, Log) under it, and the Right
  Sidebar (Outputs). The workflow tabs now sit over the canvas only. Panels open and close with buttons at the ends of
  the status bar, the View menu, or Ctrl+B, Ctrl+J and Ctrl+Alt+B; a closed one leaves no strip behind. The Right
  Sidebar opens by itself at the first output. A layout saved by an earlier version starts with the new default.
- **Outputs** takes over from the Gallery: the selected output on top, the earlier ones in a grid under it, with name
  search, drag to the canvas, delete after a confirmation, and everything else in a right-click menu.
- **Models** has the details of a model beside the list (preview, trigger words, notes, defaults, Civitai lookup) and a
  Storage page (disk use, duplicates, trash, extra folders); they replace the Model Info and Model Files sidebars.
  Model Info on a loader node, or in the model picker, opens the window on that model.
- **Status bar.** One quiet, neutral style for every reading, warning and button. After a failed run it says so; a
  click opens the Queue with the reason.

### Fixed

- Anima, Krea 2 and Qwen-Image no longer take the Qwen-Image-Layered VAE when both are installed.
- InstantID's adapter (`ip-adapter.bin` in an `identity` folder) is recognised, and the InstantID example finds it.
- The two-picture edit examples (Qwen-Image-Edit, FLUX.2 klein, FLUX 3) crop the middle of the picture, not its
  top-left corner.
- Fun ControlNet Union projections work under sequential offload.
- LLM generation steps run on the device of the layers.
- PuLID reads the EVA02-CLIP hidden states before blocks 4, 8, 12, 16 and 20.

## [0.1.0-alpha.3] - 2026-12-15

The Images release: four new image model families, a new engine core underneath them, and a large round of
interface work around models, outputs and workflows.

### Added

- **Image models.** Z-Image (Turbo and Base), Qwen-Image 2.1 (and Turbo, with edit and multi-reference input,
  RGBA output and step LoRAs), Krea 2 (Turbo and Raw), Stable Diffusion 1.5 (with textual-inversion embeddings
  for the CLIP-L and CLIP-G text encoders), and FLUX.1 Krea dev and Kontext dev (reference editing). Each comes
  with a text to image, image to image, hires fix and tiled upscale template, an example and a family page in
  `docs/families`. Their LoRA files (the Krea 2 and Qwen-Image 2.1 Turbo LoRAs among them) are recognised by family.
- **Engine core.** Quantised weights (FP8, INT8, NVFP4, MXFP8 and every GGUF type) decode and run for all
  families, with quantisation badges in the model lists. Large models stream from disk with partial residency
  instead of failing to fit, and large text encoders stream instead of running on the CPU. A decoder-LLM text
  runtime (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5) with picture and video inputs, a Load Text Encoder node, and
  CLIP and SigLIP image encoders. A Wan 2.1 / Qwen-Image VAE family with RGBA variants.
- **Sampling.** N-dimensional flow sampling with shift modes, reference inputs and sampler hooks; guidance
  methods (NAG, APG and others), CFG modes, a two-expert hand-off, new samplers (heun, lcm, res_multistep,
  er_sde), the kl_optimal scheduler and a Model Sampling override. TAESD, TAESDXL, TAEF1 and TAEF2 work as
  preview decoders.
- **LoRA.** More LoRA formats (OFT, BOFT, GLoRA and DiT-family vocabularies), streamed and baked patching,
  model patch files, a LoRA Stack and a Prompt LoRAs node, and a LoRA picker with a repeat-rows control.
- **Models.** A Model Files sidebar (duplicates, disk use, trash, extra folders), a Model Info sidebar with
  notes, trigger words and per-model defaults, model sidecar files with Civitai lookup by hash, starter models
  and install by Hugging Face repository, Civitai version or link, a Network and privacy page, and a list of
  missing models on opening a workflow that records where each one came from and offers to download it.
- **Interface.** Run to Here and Run This Output; gallery and library sidebars (recent outputs with filters,
  open, reveal, drag to canvas and delete; template browser and workflow list); a Frames sidebar with bypass
  and mute modes for the nodes a frame holds; dropping or pasting an image makes a Load Image node; import of
  A1111, Forge and Civitai settings, and of the prompt and sampler settings of ComfyUI files and images (the
  ComfyUI graph itself is explained, not converted); prompt editing aids (Ctrl+Up/Down weight,
  syntax hint, CLIP token count); node favourites and recents, run notifications, keep awake, run on change,
  system info and an error report; GPU status from NVML; alpha shown over a checkerboard.
- **Image nodes.** Alpha end to end (Save and Preview alpha input, Join Image Alpha, Premultiply, Unpremultiply,
  mask from alpha in Load Image), 16-bit PNG and TIFF, DPI and ICC profiles, TIFF and AVIF, Save Image tokens,
  A1111 parameters, an AI label and content credentials, Scale Image modes with letterbox, Load Images from
  Folder, info nodes, image concat and grid, and labelled XY grids with sweep recipes.
- **Presets.** Resolution presets by model family and style presets as data files.
- **Setup.** The PyTorch build is chosen by GPU architecture, a warning appears when the driver falls back to
  system memory, and Graft offers to install ffmpeg. `graft env plan` and `graft env sync` say why the CPU build of
  PyTorch was chosen.

### Changed

- New Graft logo and app icon: the Current symbol in the Volt palette, in the title bar, About, start and setup
  screens, the program and installer icons, the AppImage (now with Graft's own desktop entry and every icon size
  from 16 to 512 pixels), a Setup.exe splash, and the README banner. The brand files and their usage rules are in
  `assets/brand`.
- Node cards are redrawn: 8 px corners, a header with a collapse chevron and an info icon, full-width controls
  under their captions, and larger sockets. Cards with several controls are taller, so tightly packed graphs may
  overlap until nodes are moved.

### Fixed

- FLUX.2 klein transformers were labelled as FLUX.1 Depth.
- Template tags read as family names ("Qwen-Image 2.1", "SD 1.5", "Z-Image"), and imported settings no longer
  stack cards on top of each other.
- Latent Info now reads the latent layout of the model family.
- The node header's phase tag covers the whole category.


## [0.1.0-alpha.2] - 2026-12-14

### Fixed

- **Windows: the first-run setup failed at "Installer (uv)"** with "restarting the download file: Access is
  denied. (os error 5)", so Graft could not set up Python at all on Windows. Every download through Graft's
  own downloader (uv, models, plugin files) now opens its file in a way Windows allows to be restarted and
  resumed.
- **Windows: a machine with an NVIDIA GPU could get the CPU build of PyTorch** and show no VRAM in the status
  bar, when its `nvidia-smi` sits in Program Files\NVIDIA Corporation\NVSMI (older drivers) and not on the
  PATH. Graft now looks in System32 and there too, and the setup's Details say why the CPU build was chosen
  when no usable driver is found. The status bar also shows RAM on Windows before the first run.
- **Windows: every start warned that the built-in plugins' manifests were out of date** and rebuilt them after
  setup, because the package's Python files had Windows line endings. The package now ships them as committed,
  and plugins added from a local git repository are cloned the same way.
- **Windows: rebuilding a plugin manifest failed for user names outside the ANSI code page** (such as "Đorđe"
  or "张伟"): the SDK now runs in UTF-8 mode, as the workers do.
- **Windows: `graft plugin update` and `graft plugin remove` could fail with "Access is denied"**, or leave a
  half-deleted plugin, while the plugin's worker still had a file in its folder open. Its workers are now
  stopped first.
- **Windows: `graft plugin add --link` of a network folder** (a `\\server\share` path or a mapped network
  drive) without Developer Mode reported success and the plugin then failed to load. It now says to turn on
  Developer Mode or add the folder without `--link`.
- **Windows: recent files from 0.1.0-alpha.1 showed up twice** on the start screen after reopening them.
- **Setup on a machine without an NVIDIA GPU (or with an older driver) failed** with "conflicting indexes for
  package torch": the CPU build (and the older CUDA builds) of PyTorch now install.
- **Windows: fewer "file in use" failures.** Replacing, moving and deleting files and folders (downloads,
  the updated uv, model installs, plugin updates, the run cache, saved bundles, environment rebuilds) now
  waits briefly and tries again while an antivirus scanner or a process that has just stopped still holds the
  file.
- **Windows: no console windows** flash up while the setup runs uv or Graft runs git, nvidia-smi or Python.
- **Windows: `graft plugin add --link` works without Developer Mode** (it makes a folder junction when Windows
  refuses a symbolic link), and removing a linked plugin no longer fails with "Access is denied".
- **Windows: paths no longer start with `\\?\`** where Graft hands them on (the Python environments' project
  files, Show in Folder, Open, the agent configuration and recent files).

## [0.1.0-alpha.1] - 2026-12-14

The first public release of Graft: a native node editor, engine and command line for running image models on
your own machine. It is an alpha. File formats and the plugin SDK may still change before 1.0, the Windows
installer is not signed yet (SmartScreen asks before the first start), and it is tested mainly with NVIDIA GPUs.

### Added

- **Installers and updates.** A per-user `Setup.exe` for Windows (Start menu entry, uninstall from Settings,
  `.graft` files open in Graft) and a self-updating AppImage for Linux, both with everything Graft needs beside
  the program. Help > Check for Updates looks for a newer release, it downloads in the background and the
  status bar says when it is ready. Graft never updates while something runs: Restart to Update waits for the
  queue to empty, stops the Python workers, restarts into the new version and leaves your data folder
  (Python environments, models, plugins, settings) as it was.
- **A native node editor.** A GPU-drawn canvas with a dot grid that fades towards the edges, rounded node
  cards and frames, typed wires that refuse a wrong link while you edit, subgraphs, frames and reroutes,
  workflow tabs, undo history, a minimap and image previews inside the nodes. Add Node (Space, Shift+A, a
  double-click, or dropping a wire on empty canvas) searches every node; Find Node (Ctrl+F) finds one in the
  graph. Frames, Fit to Contents and Graph > Align to Grid keep to the grid, and Snap to Grid is on by default.
- **Runs.** A floating Run widget (drag it to any edge or corner) with a Run count of 1 to 100 per workflow
  and Run Until Cancelled; Stop, Esc on the canvas or Ctrl+. stops the running job, the rest of a batch and
  jobs an agent or the command line started. The Queue groups a batch, the status bar shows the node, step and
  "run i of N", Graph > Validate makes the checks Run makes without running, and the Outputs panel shows every
  image with its path and Show in folder.
- **Models.** SDXL checkpoints (eps, v-prediction and zero-terminal SNR, read from the file) and FLUX.1 dev and
  schnell from bf16, fp8 or GGUF files. LoRA in kohya, LyCORIS LoCon, LoHa, LoKr, full-diff and DoRA formats;
  ControlNet with Canny, depth, line art, soft edge, pose and tile preprocessors; IP-Adapter; hires fix, tiled
  upscale, model upscaling, inpainting, face detection, Segment Anything and detailing.
- **Your model folders as they are.** Graft reads file headers in a ComfyUI `models` folder or any other folder,
  never copies or moves a model, and checks hashes. The Models window lists what it found and the models
  plugins declare, with Download. Examples and templates ask for a kind of model, and opening one fills each
  loader with an installed model of that kind.
- **Python without the setup.** On first start a setup screen lists what it downloads (uv, a private Python 3.13,
  the PyTorch build that matches your NVIDIA driver, the packages of the built-in nodes) with sizes and a disk
  check, shows live progress, resumes after a dropped connection and offers Retry. Models stay loaded between
  runs, results are cached per node, and memory modes, offloading and a Free VRAM node fit large workflows
  on smaller cards; the Auto mode plans on the GPU's real free memory.
- **More nodes.** Image adjustments, effects and transforms, text and prompt tools, control flow (Map, Loop, If,
  Retry), and video and audio nodes that load, trim, preview, compare and save media through ffmpeg.
- **Workflows you can share.** `.graft` files, the workflow inside every PNG Graft saves (drop the PNG on the
  window to get the graph back), portable bundles with their plugin sources, a start screen with templates and
  example workflows for SDXL and FLUX.
- **Preferences (Ctrl+,).** Folders and model folders, Python environments, the Hugging Face token (kept in the
  OS keychain), plugins, approvals, agents, media programs, the canvas and keyboard shortcuts in one window.
- **A command line.** `graft run` and `graft validate` run and check the same workflows headless (`--set`,
  `--input`, `--count`, JSON events), with `nodes`, `models`, `env`, `graph` and `plugin` commands beside
  them. `graft <file>` opens a workflow in the app that is already running.
- **Plugins from git.** Install nodes from any git repository at an exact commit after a review of what the
  plugin can do (Window > Plugins or `graft plugin add`); versions are tags, `plugins.lock` records them, and
  workflows record the commit of every plugin they use. Plugins are Python, written against a small SDK
  (`import graft as g`), and `graft plugin new` scaffolds one that runs as it is.
- **Agents over MCP.** `graft mcp` gives AI agents 27 tools for the node catalog, documents, runs, models and
  plugins, with progress notifications; with the app open, an agent's edits appear live on the canvas.
  Downloads, installs and other risky actions wait for your approval (Preferences > Approvals), and Help >
  Connect an AI Agent (MCP) shows a ready-to-paste configuration for Claude Code, Codex or any stdio client.
  Workflows can be published as recipe tools of their own.

[0.1.7]: https://github.com/afterlab/graft/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/afterlab/graft/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/afterlab/graft/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/afterlab/graft/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/afterlab/graft/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/afterlab/graft/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/afterlab/graft/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.7...v0.1.0
[0.1.0-alpha.7]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.6...v0.1.0-alpha.7
[0.1.0-alpha.6]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.5.1...v0.1.0-alpha.6
[0.1.0-alpha.5.1]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.5...v0.1.0-alpha.5.1
[0.1.0-alpha.5]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.4...v0.1.0-alpha.5
[0.1.0-alpha.4]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.3...v0.1.0-alpha.4
[0.1.0-alpha.3]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.2...v0.1.0-alpha.3
[0.1.0-alpha.2]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.1...v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/afterlab/graft/releases/tag/v0.1.0-alpha.1
