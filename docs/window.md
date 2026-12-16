# The window

The canvas is in the middle. Around it are three areas that stay closed until you need them.

<p align="center">
  <img src="images/canvas.jpg" alt="A workflow on the canvas: connected nodes, the Run widget at the bottom and the minimap in a corner">
</p>

| Where | Tabs | Open or close |
|---|---|---|
| Left | Workflows, Templates | Ctrl+B |
| Right | Outputs, Models | Ctrl+Alt+B |
| Bottom | Queue, Log | Ctrl+J |

The buttons at both ends of the status bar open the same tabs. Drag the line between two areas to resize them. Graft remembers
the sizes and what was open; Window > Reset Layout brings the first layout back.

## Canvas

- **Space**, Shift+A or a double click opens Add Node. Ctrl+F finds a node or a frame that is already in the graph.
- A wire dropped on an empty spot offers the nodes that fit it.
- F fits the view to the graph. The minimap and the zoom controls can sit in any corner (View menu).
- Right-click a node to bypass, mute, frame or group it.

## Run widget

The Run widget floats on the canvas: Run, the number of runs, and a menu with more ways to run. Type any number from 1 to 9999
to queue that many runs, each with its own seeds. While a run goes, Run becomes Stop. Drag the widget to another edge, or hide it
in the View menu. Ctrl+Enter runs and Ctrl+. stops, wherever the widget is.

## Workflows and Templates

**Templates** has a ready workflow for each model, grouped by model, with a search. Small technical tests are folded at the end.

**Workflows** has your own files: the recent ones, your workflows folder, and any other folder you opened. Right-click to make,
rename, duplicate or delete files and folders, and drag to move them ([your workflow files](workflows.md#your-workflow-files)).

A single click shows a workflow in a preview tab that the next click reuses. A double click, an edit or a run keeps it open
([workflow tabs](workflows.md#workflow-tabs)).

## Outputs

Outputs shows the selected picture, clip or sound in a box with its controls and its name, size, date and seed. Under it are
all results as thumbnails.

- Right-click a result for what you can do with it, such as compare, delete, or a **recipe** that starts from it: upscale, vary,
  refine, fix faces.
- Press G for frame guides and scopes (histogram, waveform, vectorscope).
- To get the workflow of a picture back, drop the picture on the canvas.

## Models

One list with one search: what the open workflow still needs, what is downloading, what is loaded now, what is installed, and
what you can download. Click a model for its details. "Loaded now" also gives memory back: it unloads one model or all of
them. [Models](models.md) says which models work.

## Queue and Log

**Queue** lists the running job, the ones waiting and the history. Select a job to see its results and how long each node took.
A failed job shows its error and the node first. **Log** has the messages of the engine and the nodes.

## Status bar

The status bar shows the running job and how much graphics memory and RAM are in use. Point at the readings for a short history
and the loaded models; click to keep it open.

## Preferences

Edit > Preferences… (Ctrl+,) opens a window of its own with a search. Changes apply at once; a setting that needs a restart says
so. The folders for models, outputs and workflows, the canvas, memory, plugins, agents and keyboard shortcuts are all there.
