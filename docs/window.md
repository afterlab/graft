# The window

The menus (File, Edit, View, Workflow, Run, Window, Help) are in the title bar. On Windows the bar is Graft's own and also holds
the minimize, maximize and close buttons: the menu names take the click, while the logo and the empty part of the bar move the
window, and a double click there maximizes it. The Preferences window has the same bar.

The canvas is in the middle. Around it are three areas that stay closed until you need them.

<p align="center">
  <img src="images/canvas.jpg" alt="The window: Workflows on the left, the canvas with a finished workflow and the Run widget, Outputs on the right">
</p>

| Where | Tabs at first | Open or close |
|---|---|---|
| Left Sidebar | Workflows, Templates | Ctrl+B |
| Right Sidebar | Outputs, Models, Assistant | Ctrl+Alt+B |
| Bottom Panel | Queue, Log | Ctrl+J |

Every tab can go to any of the three, in any order: drag it by its tab to a place in another header (a line shows where it
lands) or onto an area (it goes after the last tab). While you drag, a closed area shows a drop place at its edge of the window.
Without a mouse: Tab to an area's header, choose a tab with the arrow keys, and the menu key (or F10) opens its menu with Move to
Left Sidebar, Right Sidebar or Bottom Panel, Move Left and Move Right; a right click on a tab opens the same menu. An area left
with no tab closes. The canvas stays in the middle.

Whatever shows a panel finds it where it is: the Window menu and its shortcuts, Ctrl+I for the Assistant, the buttons of the
status bar (those of the left area at its left end, those of the bottom and right areas at its right end), and Outputs opening
by itself at the first output. The buttons at both ends of the status bar open the same tabs. Drag the line between two areas to
resize them. Graft remembers where each tab is (the same for a wide, medium and narrow window), the sizes and what was open (for
each of those widths); Window > Reset Layout brings the first layout back. The canvas always keeps two fifths of the window: a
panel that is wider than a smaller window can afford is shown narrower there and has its own width again in the large one. A tab
without room for its name shows an icon; point at it for the name.

## Start page

<p align="center">
  <img src="images/start.jpg" alt="The Start page at the first start: the kinds of work on the left, a card that gets the first picture ready in three steps, and templates to begin with below it">
</p>

Graft opens on the Start page. Help > Start Page (Ctrl+Shift+N) shows it again.

- **Go on with** has your last workflows, the newest first, each with its last picture. At the first start there are none yet, and
  **Make your first picture** stands in their place: it names the model that fits your graphics card and what will be downloaded.
  **Get it ready** fetches Python and the model and shows how far it is. You can go on working, lose the connection or close Graft: it goes on
  from where it was. Then **Write what you want to see** opens the workflow with the cursor in its prompt. The list beside it has other models, and
  **Not now** puts the card away.
- **Yours** has [your own templates](workflows.md#your-own-templates), the newest first, once you have saved one. The list on the left has
  all of them.
- **Good first choices** are templates for a start. The list on the left shows all of them by kind, and the search finds them by name, model or
  task. A card says how much is still to download, or that everything is there. "and Python" beside the size means that Python comes with it, once.
- **By keyboard:** Tab goes through the page, the arrow keys go from card to card, Enter opens one, and Esc clears the search.
- **Take the tour** shows on a workflow where to write, how to run, and where results, models and the Assistant are. It also starts by
  itself with the first workflow you open from this page.

<p align="center">
  <img src="images/own-templates.jpg" alt="The Start page with templates of your own: the newest three under Yours, each with its picture, description and date, above the good first choices, and Yours with their number in the list on the left">
</p>

## Find an action

Ctrl+K (or Help > Find an Action…) finds everything by typing a part of its name: every menu item with its shortcut, your recent workflows, and
every setting. Enter does it, or opens Preferences at that setting. What cannot be used now is grey.

## Canvas

- **Space**, Shift+A or a double click opens Add Node. Before you type, it lists your favourites and recent nodes, or the common ones while
  you have none. Ctrl+F finds a node or a frame that is already in the graph; nodes of the same kind show their prompt, model or frame, and
  the view follows the row you are on (Esc puts it back).
- A wire dropped on an empty spot offers the nodes that fit it, those the templates connect there most under Suggested.
- A model wired into a Sampler gives it the steps, CFG, sampler and scheduler that fit that model (Z-Image Turbo 9 steps at CFG 1, SDXL 28 at CFG 6),
  in the same undo step; a value you typed stays. Right-click the Sampler and choose Use the Model's Settings to have them over your own values too.
- **Moving around:** drag with the middle button, or hold **Space** and drag (a tap of Space still opens Add Node). The wheel zooms, about an
  eighth a notch, as Ctrl+= and Ctrl+- do; Shift and the wheel move sideways, Ctrl+Shift and the wheel up and down, and the arrow keys move
  the view while nothing is selected. A node, a wire or a selection box held near an edge scrolls the canvas until you let go or press Esc.
- F fits the whole graph, clear of the Run widget and the minimap. With nodes selected it zooms to them (the menus say Zoom to Selection),
  and F again fits everything. A workflow too large to read in the window opens at its left end, where it starts. However far you drag, a
  strip of the workflow stays in view.
- **The minimap** is one card with the zoom controls. It shows the whole workflow: wires, frames, a stripe in the colour of what a node makes,
  and what a run does: green is done, teal came from the cache, an outline waits, blue fills up while it runs, red with a cross failed. The
  white frame is what you see; there is none when that is everything.
  - Drag the frame, or press elsewhere to go there. Click a failed or running node to go to it, double-click any node to select it, double-click an empty
    spot to see everything. The wheel zooms where the pointer is.
  - The bar has the switches for the map (Ctrl+Alt+M) and Snap to Grid, Fit, and the zoom: minus, plus, and a menu on the percentage. Drag the bar
    to put the card into another corner, and the card's inner corner to resize it (a double click there resets the size).
  - By keyboard: Tab reaches the map and the buttons. On the map the arrows move the view, + and - zoom, Enter shows everything, Shift and the
    arrows resize it, and Esc goes back to the canvas.
  - In a canvas with little room only the bar stays; its first button opens the map over the canvas until you click elsewhere. In a very low one that
    button is all that stays, beside the Run widget.
- Zoomed far out, where a node has no room for its content, its block still carries its name.
- While a workflow runs, the running node glows and dashes run along the wires that feed it, from the outputs its data comes from. When a
  node finishes, a pulse travels along its wires to the nodes that read the result; a node served from the cache sends none. Preferences >
  Canvas > Living wires turns this off. Beside a run that uses the graphics card, and where the window's pictures come late, all this moves at
  about 30 pictures a second instead of 60, so that it takes less from the run. With `GRAFT_REDUCED_MOTION=1` set, nothing moves: the wires in use only show dashes that stand still.
- **Values on a node:** a click into a prompt puts the cursor where you clicked, and the wheel scrolls the text you edit (Ctrl+wheel still
  zooms). While you write, the length in tokens stands beside the input's name. A long prompt makes its node taller and the nodes under it make
  room on screen; dots at its end say that there is more text than the field shows. Numbers and seeds open with a click: Enter keeps what
  you typed, Esc drops it, Up and Down step (ten steps with Shift), and a number past a limit is held there with a message.
- **Reset** one value with the button that shows at the end of its row, or in its right-click menu. Ctrl+click only adds nodes to
  the selection.
- **Undo** (Ctrl+Z) goes back by stretches of typing: a pause of a second, a paste, a cut, a completion and the change between writing and
  deleting each start a new step.
- **By keyboard:** Enter goes into the selected node, Tab and Shift+Tab go round its fields, Enter or Space presses a switch or opens a
  list, and Esc keeps the text and goes back to the canvas with the node selected. Alt+Left and Alt+Right go to the node wired into this one and
  to the one it is wired into.
- **Lists** (choices, models, nodes, menus, completions) stay inside the window, open up or down where there is room, and scroll with the wheel or
  the bar at their side. The arrow keys, Page Up, Page Down, Home and End move in them, and long ones have a filter field.
- The info icon in a node's header shows what the node does. A node with a problem, or with something to report from its last run, shows
  that when you point at it. A model that is not installed is named in the warning colour, with a Download button when Graft knows the file.
- Files dropped on the canvas are copied in the background, so a pile of large pictures does not hold up the window.
- Right-click a node to bypass or mute it, put it in a frame or convert it to a subgraph. A new frame or subgraph asks for its name; Esc
  keeps the one it has.
- **Tidy Up** and **Align** (Workflow menu) lay the selection, or the whole workflow, out by its links, or line the selected nodes up and space
  them evenly. Each is one Undo; locked nodes stay. Frames go with their nodes, and one that would cut through the others is removed, which a
  notice says. The Assistant and MCP clients tidy with the same code (`tidy_workflow`).
- **A larger prompt editor:** the button on a prompt's name, Ctrl+E or Workflow > Larger Prompt Editor opens the positive and negative prompts
  side by side. What you type is in the workflow at once; Tab goes to the other prompt and Esc closes.
- Sound has its own views inside nodes: a waveform that plays while a run is still making it, the stems of a separation node with
  solo, mute and gain on each (Add the Mix as Nodes writes them into the workflow), a lyrics editor and a music caption form, and an ABC score you edit as text
  with a live re-render ([Stem separation](families/stems.md), [ACE Music V1 Flash](families/ace-flash.md), [YuE2](families/yue2.md)).

## Run widget

The Run widget floats on the canvas. Its row starts work and nothing else: **Run**, how many runs, and a menu with more ways to
run. Above the row (below it at the top edge, beside it at the left and right edges) a second part opens when there is something to
say, and holds everything that stops.

- **How many.** Plus doubles the number (1, 2, 4, 8 up to 9999) and minus halves it; hold one to go on. The wheel, or Up and Down in
  the field, go by 1, with Shift by 10. A click on the number selects it, so you can type another, and opens a list: 1, 4, 10, 50, 100,
  the last other number you used, and **Until stopped**. A number over 9999 is not used, and the widget says so. Every run has its own seeds.
- **Adding.** While runs go, Run reads **Add**: it is in the same place and queues that many more. A double click counts as one press.
  For a few seconds **Undo** takes them back.
- **Before a run** it says what is known: that a model, a plugin or a wire is missing, that all runs would be the same (**Vary the seed**
  gives each its own; Ctrl+Z takes that back), that the disk has room for fewer runs, and about how long they take, once at least three
  runs of the workflow with the same settings have ended.
- **While runs go** it says which run it is, how long the rest takes (of a batch after two finished runs; of a single run from the
  steps its sampler has done, as the status bar says it; click the time for how long it took so far), how many failed, and the node at
  work with its step. The first run after a start reads **Starting Python** while the worker comes up, and **loading** while a model is
  read from disk or moved to the graphics card. The bar is that of the whole batch, or of the run when there is only one.
- **Stopping.** One run stops at once. With more to come, Stop [asks first](#questions-before-something-happens): **Stop This Run** ends the current one
  and goes on with the next, **Stop All 256** ends them all. The runs go on while the question is open, and it counts with them. Then the widget
  reads "Stopping" until the runs have really ended. When others have runs in the queue too, **Stop Every Run** stops those as well.
- **Resume.** The runs that Stop All stopped are kept, also when Graft is closed or crashes: **Resume 256** goes on with them in the same
  count and with their seeds. The cross lets them go ([what is kept](workflows.md#pause-resume-and-what-is-kept)).
- **Pause** lets the run that goes end and starts no other until you press **Resume**. When the disk is short of room Graft pauses by itself
  and says how much is free; a click on that opens the output folder. It also pauses by itself when Python does not start, or when two runs in a
  row stop with the same error, so that a long batch does not fail run by run. **Show details** opens the run that failed
  ([what to do](troubleshooting.md#common-problems)).
- **Afterwards** it says how many are done and how long they took, until the next edit or run. When every result was there
  already it says "Nothing new". Failures stay until you press **Show**, which opens the Queue; **Run 3 again** repeats the failed ones with
  their inputs and seeds.
- **When the workflow cannot run** Run is grey, and **Show** (or a click on Run) selects the node and opens what fixes it.

Drag the widget to another edge or corner, or hide it in the View menu. Ctrl+Enter is Run and Ctrl+. is Stop, wherever the widget is.
Tab and the arrow keys reach every button. Esc never stops
a run. It counts the same runs as the Queue and the status bar; runs you bring back go on where they were stopped.

## Workflows and Templates

**Templates** has a ready workflow for each model, grouped by model, with a search. Small technical tests are folded at the end.
[Your own templates](workflows.md#your-own-templates) are the first group, **Yours**: right-click a workflow's tab and choose **Save as
Template…** to make one.

Lists that fold are trees: what is in an open heading or row stands indented under it, with a thin line. Right opens it and Left closes it, or goes to
the row it is in.

**Workflows** has your own files: the recent ones, your workflows folder, and any other folder you opened. Right-click to make,
rename, duplicate or move files and folders to the trash, and drag to move them
([your workflow files](workflows.md#your-workflow-files)).

A single click shows a workflow in a preview tab that the next click reuses. A double click, an edit or a run keeps it open
([workflow tabs](workflows.md#workflow-tabs)).

## Outputs

Outputs shows the selected picture, clip, sound, 3D model, splat, SVG drawing or material in a box with its controls and its name, size,
date and time (yours), seed, length, models and prompt. Point at the name or the prompt for all of it. Under the box are all results of
your outputs folders as thumbnails, however many there are, with a search. The thumbnail of a sound is its waveform. A clip or a sound is centred in the box and its controls sit on the bottom edge, in the same place
for both: play, time and loop, with the three-dot menu at the right end of the same row.

**Double click** opens a result in the app your system has for it: on a thumbnail, on the large view, on the result a node shows and on a
result in the Queue. The key O and **Open with System App** in the menu do the same. A material opens its folder. When no app opens that kind
of file, or the file is gone, Graft says so and offers **Show in Folder**. A preview that is not saved opens too; Graft tells you that it
is deleted when Graft closes, and **Save…** keeps a copy.

**The full view** shows the output over the whole window: press Space on a picture (Enter on anything), F11 from anywhere, the button with
the four corners under the view, or **Full View** in the menu. It has everything the panel's view has, all thumbnails in a row below, and
Reject and Keep between them. Space or Esc closes it.

**Going through many results.** K keeps the output shown and X rejects it, and the next one comes. Nothing is deleted by it: a rejected output
only gets a mark, and U takes a mark away. Once something is marked, a row over the thumbnails counts all, the kept, the rejected and those
still to go, and a click shows only these. Under **Rejected**, one button moves them all to the trash, after a question that says how many
they are. Ctrl+Z takes back the last step: a mark, a deletion or a move. The marks stay after a restart and belong to the file as it is: a new
file with the same name has none.

**Choosing several.** Shift+click or Shift with the arrow keys chooses a range, Ctrl+click adds one more (the second is compared with the first,
the third makes it a choice of three), Ctrl+A takes all that show, and a click on the heading of a group takes the group. K, X, Delete and the
menu are then for all of them: copy or move them to a folder, copy their paths, or move them to the trash. Files with the same name in that
folder are never overwritten: the new one gets a number.

The button beside the search shows only one kind of file or one mark, and groups the thumbnails by day or by the run or batch that made them.

A run that finishes shows its newest result, unless you are looking at an older one, zoomed in, comparing, painting a mask, reading the
settings or playing something. Then your view stays as it is and a **New output** button over it takes you there.

Keys, after a click in Outputs:

| Key | What it does |
|---|---|
| Arrow keys, Page Up, Page Down, Home, End | Select another output; the thumbnails scroll along |
| Shift with these | Choose all outputs from here to there; Ctrl+A chooses all that show |
| Space, F11 | Open and close the full view (Space on a clip or a sound plays it; Enter opens the full view of anything) |
| K, X, U | Keep, reject, take the mark away; after K and X the next output shows |
| Ctrl+C, Ctrl+Shift+C | Copy the picture (without its workflow); copy the file path |
| O | Open in the system's app |
| Space | Play or pause a clip, a sound or a pair of them |
| F, 1 | Fit the view (or put a model, splat or material back as it was), actual size |
| M | Next view: the output, the comparisons, its settings, the mask painter |
| G | Frame guides and scopes |
| Delete | Move the output, or all chosen ones, to the trash, after a question that shows them (Enter: yes, Esc: no) |
| Ctrl+Z | Take back the last mark, deletion or move; while painting a mask, undo a stroke (Ctrl+Shift+Z: redo) |
| Esc | Leave the choice of several, the comparison, the settings or the mask painter, then the full view |

In the full view Up and Down go to the previous and the next output too, and Page Up and Page Down go ten further.

<p align="center">
  <img src="images/outputs.jpg" alt="The full view of Outputs: one picture of 28, Reject and Keep with their keys under it, a strip of the others with their marks, and how many are kept, rejected and still to go">
</p>

- A sound shows its waveform. Drag on the ruler to select a region, drag its edges to change it, Ctrl+wheel to zoom and Shift+wheel to
  move while zoomed; the tools row has the spectrogram and the region's peak, RMS and loudness. A sound that is still being made plays
  as it arrives.
- A [Gaussian splat](gaussian-splats.md) (PLY or SPZ) turns, pans and zooms in the splat viewer, with its count, an up-axis choice and
  Save as PLY or SPZ. The button at the left end of its row, or F, puts the view back.
- An SVG drawing is drawn sharp at every zoom: drag to move, the wheel to zoom (**Fit** or F fits it, **100 %** or 1 shows
  its own size). The background button changes what lies under it (checkerboard, white, black), **Source** shows its text,
  and **Save…** writes it as SVG or as PNG at a chosen size. Nothing outside the file is loaded.
  A drawing that would take too much work (many blurs over one another, say), or whose patterns, masks, clip paths, filters, markers or uses
  refer to one another more than 512 deep or in a loop, is not drawn, and the viewer says so.
- A material (a `material.json` with its maps) is shown on a sphere, a plane or a cube: drag turns it, right-drag or Shift+drag moves the
  light, the wheel zooms, **1×**, **2×** and **3×** tile it so seams show, the **Lit** button shows one map alone, and **Save…** copies the maps.
- A 3D model (GLB, glTF or OBJ) turns when you drag, moves with a right-drag or Shift+drag, and comes closer with the wheel; the
  button at the left end of the row below it (or F) puts it back. The **mode** button beside it draws the model
  **Textured** (its own colours and textures), **Solid** (plain clay), as a **Wireframe** (every edge, seen through), **Solid + wireframe**,
  in its **Colours** without textures, its **Normals** as colours, its **Parts** each in a colour of its own (point at one for its
  name), or with a **UV checker** through its texture coordinates (greyed, with the reason, when it has none); keys 1 to 8 pick them
  and Z goes to the next. **Display** has flat shading (S), back faces shown, culled or tinted red (C), the ground grid (G), the axes
  (X), the bounding box with its size (B), studio or flat lights (L), a dark, light or checker background (K), and Reset display
  (Shift+R). The keys work after a click on the model. The choice holds for the next model and the next start; a model with
  neither textures nor colours opens in Solid until you choose. Quads of an OBJ, or of a GLB from [Remesh](models.md#even-quads-or-triangles-remeshing), show as quads in the wireframe; on a very dense
  model the wireframe draws an even share of the edges and says so. The line under the buttons counts vertices, triangles (and
  polygons), parts, materials and textures and gives the model's size. Node bodies always show the textured still. The panel's ⋮
  menu filters the list to 3D.
- To compare two pictures, clips or sounds, select one, then Ctrl+click the other (or right-click it and choose Compare with This). Sounds and clips
  switch between A and B on the same clock. The menu over the view has the ways to compare the two: pictures side by side, with a wipe, by their
  difference or as an onion skin, clips side by side or with a wipe. Pictures zoom together. Two pictures of the same shape and another size,
  such as a picture and its upscale, are compared at the size of the first; Graft says so under them.
- A picture shows at once as its thumbnail and then sharp. It is read as fine as it is shown, and in full only when you zoom in, so very large
  pictures do not hold the window up.
- **Paint Mask** in the menu paints a mask on any picture: paint or erase, a slider for the brush, undo, redo, invert and clear. A mask you have not saved stays when you select another
  output (its thumbnail says **Mask**) and is there when you come back, until you save or clear it or close Graft.
- Deleting asks first, over the window, with the picture and its name (of several, how many and the first few). It moves the file and what Graft saved
  with it to the system's trash. **Undo** in the message, or Ctrl+Z, brings it back (on macOS
  take it out of the Trash).
- **Copy Image**, **Copy File Path**, **Save a Copy…** and **Move to Folder…** are in the menu. On Linux, Copy Image needs `wl-copy`
  (Wayland) or `xclip` (X11); without them Graft offers the file path instead.
- Right-click a result for what you can do with it, such as compare, delete, or a **recipe** that starts from it: upscale, vary,
  refine, fix faces.
- Press G for frame guides and scopes (histogram, waveform, vectorscope).
- Drag a thumbnail onto the canvas to use it: a picture, clip, sound, text, SVG drawing, splat or material becomes the node that loads it.
- To get the workflow of a picture back, drop the picture on the canvas.
- The small pictures of the list are kept in Graft's cache folder (`thumbs`, at most 200 MB), so the next start shows them at once.

<p align="center">
  <img src="images/photo-to-3d.jpg" alt="The window after a photo became a 3D model: the photo of a scooter and the steps on the canvas, and the model selected in Outputs on the right, with the button that puts it back, its number of vertices and triangles, its name, size, date and seed, and the thumbnails under it">
</p>

## Models

What the open workflow still needs, with one Download all; what is downloading; the models you used last; and two to try. **Model library**, under
the search, goes to all of them, with [Installed](models.md#installed) for size, last use, copies and the trash. A download can be paused, goes on after a restart, and is the same one
wherever you look at it. [Models](models.md) says which models work.

A node without its file says in its field what it needs. Its list offers the download when Graft knows where the file is, and **Model library** stands
under every such list:

<p align="center">
  <img src="images/model-offer.jpg" alt="The window with a workflow whose models are missing. The list of the text encoder node is open: it says that no Qwen3 text encoder is there yet and offers the downloads that fit, with size and licence">
</p>

## Assets

Window > Assets (or the cube in the status bar) opens a tab with what you use again and again: characters, places, objects, styles,
pictures, videos, sounds, texts and other files, for every workflow. An asset has a name, and **@name in any prompt** gives the model its
files. Your files stay on this PC; Graft sends them nowhere. [Assets](assets.md) shows it step by step, with what each model does with them.

<p align="center">
  <img src="images/assets.jpg" alt="The Assets page: the types and tags on the left, and a card with picture, name, type and tags for each asset, such as @driver, @tanker and @night_crossing">
</p>

- **Adding:** press **Add asset**, drop files on the tab, or paste a picture. All files of a character dropped together become one asset, with its name and
  the labels (face, body, side, voice) taken from the file names; change any of them, or choose one asset for each file. The
  first file is the most important one. Graft keeps a copy; a large file can stay where it is (**Keep where it is**).
- **What you write about it:** what each picture shows, what is said in a recording, what it is called in a prompt ("the woman"), tags, and a
  description for models that read words only. **Suggest** writes the description, or that of one picture, with a language model on this PC that sees
  pictures. It looks only when you press it, and nothing is kept until you save.
- **LoRAs of it** names the LoRAs that were trained on it. They stay in the Model library and are never exported.
- **Finding:** by type and tag in the list at the left, by the search, and sorted by last used, newest or name.
- **Using:** write @ in a prompt ([below](#names-in-a-prompt)), press **Use** for an Asset node in the open workflow, or drag a card: hold it over the tab
  of a workflow until that opens, and drop it on the canvas, a prompt, a file field or a socket. What it would do there is written beside it.
- **Its page** (press a card) shows the files, how it is written in a prompt, the workflows that use it, and its versions. Each
  saved change of files or words is a new version. A workflow keeps the version it was made with until you say **Update it**; an earlier version can be
  looked at and used again.
- **Deleting** asks first when a workflow uses the asset. Undo brings it back, and so does **Deleted**, for 30 days.
- **Export** makes one `.assets.zip` of one or more assets, with their pictures and voices in it. **Import** shows what a file holds and takes
  what you choose; a name that is taken gets another. Character cards can be imported too.
- When a file that stays where it is was moved, the asset's page says so and **Find file…** points to its new place.

| Key | In the list |
|---|---|
| Arrows, Home, End, Page Up, Page Down | Go from card to card |
| A letter | The next name that begins with it |
| Enter | Open the asset's page; Esc goes back |
| Space, Ctrl+A | Select one or all, to tag, export or delete them together |
| Menu key, Shift+F10 | Everything else that can be done with it |
| Delete | Delete, with Undo |
| Ctrl+Z | Take the last change back, also after its message has gone |
| Ctrl+V | Add a copied picture or file |
| /, Ctrl+F | Search |

In the dialog, Alt+Up and Alt+Down move a file. Under reduced motion no film starts by itself; its play button does it.

**Results become assets** wherever they show: in Outputs, the viewer and the full view, on a node, in compare, in the chat and in the details
of a run. Right-click one (or press the Menu key or Shift+F10), or use the viewer's three-dot menu:

- **Save as Asset…** opens the dialog with the file, a free name and, where Graft knows it, the prompt on offer as the description. Several
  chosen results can be one asset or several.
- **Add to Asset** puts it into one you have: one of the last used, or **Choose…**.

Graft takes a copy, also of a preview that is only temporary, so deleting or clearing the output later does not touch the asset. Undo takes
the save or the addition back.

**From Assets…** stands beside every file field and in a node's menu, with **Open Assets** to go to the tab. It shows what the field takes (pictures, videos, sounds, texts or any
file). The field takes the file as it is now; an Asset node follows later versions.

**In the chat**, **@** names assets, nodes and results. While a program that is not on this PC answers, a tile over the box says what of each
named asset goes to whom; its cross takes the name out again. **+** also offers **From Assets…**. An asset the Assistant made or changed has
a card with its picture and **Undo**, and before it deletes something or a program reads your assets, it asks; nothing is deleted or sent
before your answer.

Runs that go on by themselves have a card in the chat with their progress and **Stop**, and then their results with the values that tell them apart
([Runs](assistant.md#runs)).

**While an answer comes**, **Enter** in the message box sends your message into it and **Ctrl+Enter** keeps the message for after the answer; the button reads **Steer**, its
arrow has both, and Stop (**Esc**) stands beside it ([Steer an answer](assistant.md#steer-an-answer-while-it-comes)).

### Names in a prompt

Type **@** in a prompt, in a text node or in the larger editor. The list opens at once, the last used first, then all of them, each with its picture. Go on
typing to find one, press **Enter** to put it in, or **Right arrow** to choose one of its files (`@mira.face`). **Open Assets** and **Add asset…** are at the
end of the list. Esc closes it for this word. An e-mail address, `\@` and words that are no asset stay plain text.

A name that means an asset is coloured and underlined; rest the pointer on it to see what the model gets. Under the prompt each asset has a chip that says the
same: how many pictures, which numbers they have for the model ("Picture 1 to 3"), and whether its LoRA is used too. The chip also says when

- the model reads words only, so that the description is used, or when there is none;
- some files stay out because the model takes fewer;
- there is a later version, or the asset has another name now;
- one of several names is drawn by a wildcard;
- the workflow brought the asset along, with a button to add it to yours;
- the asset is not on this PC. The run cannot start then: **Import…** it, **Choose another…**, or **Write as plain words**.

Press a chip for its files and what else can be done with it. **What the model gets** shows the references in their order and the text as it is sent. A weight
works on a name as on any word: `(@mira:1.2)`. Tab goes from the prompt to its chips.

**The Asset node** (Add Node, "asset" or "character") has the picture, the list of its files, and one socket for each kind the asset has, besides the whole
asset. The button on the picture chooses another asset. When its asset is missing, the node says so and offers the same ways out.

Everything that dragging does is also in the menu of an input: **Insert Asset…** in a prompt, **From Assets…** for a file or a socket. A result from
Outputs can be dropped in the same places; in a prompt it is saved as an asset first.

**File > Export Workflow…** asks which assets go along, with their sizes. Of those you leave out only the name and the fingerprints of the files are in the
file. Saving on your own PC asks nothing.

## Queue and Log

**Queue** lists the running job, the ones waiting and the history. Select a job to see its results and how long each node took.
A failed job shows its error and the node first.

A batch is one row and one card: how many of its runs are done, failed and cancelled, the time so far and about how long is left.
Its details go to the previous and the next failed run, show only the failed ones, and run all failed ones again with their
inputs and seeds, also after a restart. **Stop Run** stops one run and the batch goes on, **Stop Batch** stops that batch.
Stopped runs come back with **Resume**, cancelled ones with **Bring Back**. A batch whose rest waits for Resume reads "Stopped at 3 of 12".
[More about batches](workflows.md#the-queue).

Runs that the Assistant or an agent started with other values (three step counts, say) show those values beside each run, in the Queue and its history.

**Clear…** in the history asks first; the list is then gone for good, the files the runs saved stay.

**Log** has the messages of the engine and the nodes. Click a line to read all of it, copy it, or show the run it is about.
A node with a warning mark ran and has something to say, such as a setting that had no effect: hover it to read it.

## Status bar

The status bar shows the running job (of a batch, how far all of it is and about how long is left), how much graphics memory and RAM are in use and how busy the graphics card is. Point at the readings for a short history
and the loaded models; click to keep it open.
When several runs have ended, it says how many were done and failed and how long they took, until you click it.

Quitting or closing the window while runs wait or go asks first and says how many are kept for the next start and how many end.

## Questions before something happens

When you delete, remove, stop or discard something and Graft asks first, the question stands in the middle of the window with everything else
dimmed, wherever you began: a side bar, a menu, a card or the full view. In Preferences it stands over the Preferences window.

- The title names what it is about, a line says what happens and whether it can come back, and the button says what it does. The button is red only when
  something goes for good.
- With more than three answers, or when they do not fit on one line, they stand one below the other: the usual one first, Cancel last.
- **Esc**, Cancel and a click beside the question leave everything as it is. Enter presses the button that is lit: that is Cancel when something would
  go for good, otherwise the action. Tab goes from button to button.
- Nothing behind it can be clicked and no key reaches it, but runs, downloads and answers go on. When what it asks about is gone meanwhile, the
  question closes.

The Assistant asks in the chat, where you see what it wants to do and why. What can be undone at once, such as an edit on the canvas, is not asked about.

## Preferences

Edit > Preferences… (Ctrl+,) opens a window of its own. The field at the top searches every setting of every page.

**If there is a Save button, you are in a dialog. Everywhere else it is already saved.** A switch, a choice and a shortcut are saved the
moment you change them, and the row says "Saved". What you type (a folder, an address, a key, a variable) has a small dialog of its own
with Save and Cancel. A changed setting has Reset, which puts the default back, and Reset Page… does that for a whole page. A setting
that needs Python started again says so and has the button for it.

<p align="center">
  <img src="images/preferences.jpg" alt="The Preferences window on the page General: the list of pages on the left, the folders for workflows and outputs on the right">
</p>

| Page | What is there |
|---|---|
| General | The folders for workflows, outputs and wildcards, what happens when the queue is done, Run on change, update checks |
| Appearance | The size of text and controls, high contrast |
| Canvas | Wires, the grid and living wires, the Run widget and the minimap, prompts and tabs |
| Models | Model folders, the download folder, the Hugging Face token and the Civitai key |
| Storage | How much room previews and kept results take, their limits, Clear, and the free space Graft leaves on the disk |
| Performance | Attention, compiling, step previews |
| Python and Media | Python setup and its environments, the logs, ffmpeg |
| Plugins | What is installed, reloading |
| Agents and Approvals | [Connecting an AI agent](mcp.md), what asks before it happens |
| Variables | Addresses and keys the [publishing nodes](variables.md) read: plain values, secrets in the system keychain with the sites each may be sent to, a `.env` file to paste or import |
| Network | Working offline, mirrors, the addresses Graft connects to |
| Keyboard Shortcuts | Every shortcut, each can be changed |

**Open settings file** at the bottom of the list opens the file with the settings that have no row, such as the
[memory limits](models.md#memory).
