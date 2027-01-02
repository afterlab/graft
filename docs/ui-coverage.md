# UI coverage of the CLI and MCP

Every capability of the `graft` command line and of the MCP server (`graft mcp`) has a path in the app,
or a one-line reason why it has none. The app needs no command from the docs: Edit > Preferences… (Ctrl+,)
and Help > Connect an AI Agent (MCP)… show the `graft mcp` command and ready-to-paste configurations.

## Command line

| Command | Where in the app |
|---|---|
| `graft [WORKFLOW]...` | Opens the files in the app (what a file manager passes for a `.graft` file), each in a tab of the app already running if there is one; File > Open… (Ctrl+O), File > Open Recent. |
| `graft run` | The Run widget in the canvas, Run > Run (Ctrl+Enter); `--count` is the widget's count (the number field; Run > Run Count…). The widget's Stop or Run > Stop (Ctrl+.) stops it. `--attach` is the app itself. |
| `graft validate` | Workflow > Validate: the status line names the first error (a click pans to the node), the Log lists every diagnostic. |
| `graft mcp` | Preferences > Agents and Approvals: the Claude Code, Codex or generic stdio configuration (picked in a selector) with Copy, who is connected, and the switch Allow agents. The status bar shows "Agent: <client>" while one is. |
| `graft nodes list` | Edit > Add Node… (Space, Shift+A, double-click the canvas): the Add Node palette and its category tree. Edit > Find Node… (Ctrl+F) finds a node already in the graph. |
| `graft nodes describe` | The hover card of a node type in the palette, and of a placed node (ports, types, defaults). |
| `graft models list` | Window > Model library > Installed, the Models panel (Ctrl+5) and the model picker of a loader node. |
| `graft models scan` | Automatic: model folders are watched and rescanned when they change; the ⋮ menu of the Models panel has Rescan. |
| `graft models hash` | Automatic: files are hashed in the background; File on the page of a model file shows its SHA-256 with Copy, and Installed says how much is left to read, with Stop and Go on. |
| `graft models declared` | Window > Model library, with size, source and licence, and To download in the model picker. |
| `graft models download` | Try it or Download in the Model library, and To download in the model picker; a refused Run offers Download… for a missing declared model. |
| `graft models cancel` | Cancel under Downloads in the Models panel. |
| `graft models token` | Preferences > Models: Hugging Face token with Set… or Replace…, Remove… and whether one is stored (OS keychain only). |
| `graft env status` | Preferences > Python and Media lists every environment with its state; the status bar shows "Set up Python" or progress. |
| `graft env plan` | The Python setup screen lists what it downloads (Python, PyTorch, plugin packages) with sizes and the disk check before Set up. |
| `graft env sync` | Window > Python Setup… (Ctrl+Shift+P), Preferences > Python and Media > Run Setup… and Rebuild…; a Run that needs Python opens the setup screen. |
| `graft env gc` | Preferences > Python and Media > Old environments > Remove…. |
| `graft assets list`, `show`, `add`, `edit`, `delete`, `export`, `import` | Window > Assets: the search and the types at the left, a card's page, Add asset, Edit, Delete, Export… and Import…; Save as Asset… on a result. |
| `graft storage status`, `clear` | Preferences > Storage: the sizes, their limits, the free space Graft leaves, and Clear…. A pause for disk space shows in the status bar, the Run widget and the Queue, there with a button to this page. |
| `graft storage details-files` | Preferences > General > Save a details file beside each output. |
| `graft graph migrate` | Opening a workflow upgrades its node versions and layout; File > Save writes the current format. |
| `graft graph export` | File > Export Workflow… (Ctrl+Shift+E) and File > Export Workflow with Plugin Sources…; `--assets` is the question which assets go along. |
| `graft graph import` | File > Open… accepts workflow bundles (`.zip`), as does dropping one on the window. |
| `graft graph from-png` | File > Import… (Ctrl+Shift+I); File > Open… and a drop accept such PNGs too. |
| `graft plugin new` | None: it scaffolds a folder of plugin source code for developers, who work in an editor and a terminal (docs/plugins.md). |
| `graft plugin add` | Window > Plugins… (Ctrl+Alt+P) > Add from git. |
| `graft plugin versions` | Window > Plugins… > Other version…. |
| `graft plugin pin` | Window > Plugins… > Pin… on an installed plugin. |
| `graft plugin sync` | Opening a workflow that records missing or different plugins shows one prompt with Install; a refused Run offers Install plugin…. |
| `graft plugin list` | Window > Plugins… lists every plugin with source, version, commit and problems; Preferences > Plugins sums them up. |
| `graft plugin update` | Window > Plugins… > Update… on an installed plugin. |
| `graft plugin remove` | Window > Plugins… > Remove… on an installed plugin. |
| `graft plugin gc` | Window > Plugins… > Remove unused versions…. |
| `graft plugin reload` | Window > Reload Plugins (Ctrl+Shift+R); Preferences > Plugins > Reload. |
| `graft vars list`, `set`, `remove` | Preferences > Variables: Add Variable…, Edit… and Remove…, paste or import a `.env` file; a saved secret is never shown again, only replaced. |

## MCP tools

| Tool | Where in the app |
|---|---|
| `search_nodes` | The Add Node palette's search. |
| `describe_node` | The hover card of a node type in the palette, and of a placed node. |
| `list_documents` | The workflow tabs (and the list of all tabs at the end of the row when they do not fit), Ctrl+Tab. |
| `open_graph` | File > Open… (Ctrl+O), File > Open Recent, the Start page. |
| `get_graph` | The canvas itself. |
| `edit_graph` | Editing on the canvas: add, connect (a model wired into a Sampler gives it the steps, CFG, sampler and scheduler that fit the model, where they are unset or still hold the previous model's; a Sampler's menu has "Use the Model's Settings"), set values, add and remove list parts (the "Add" row, Alt+A), change a subgraph's sockets (its Inputs and Outputs cards) and make a String input a dropdown ("Text or Dropdown…" in the socket's menu), move, group, delete (an agent's edits appear live and share the undo history). |
| `tidy_workflow` | The Assistant does it when asked ([Tidy a workflow](assistant.md#tidy-a-workflow)). By hand: drag nodes, put them in frames, and Rename on the tab; Workflow > Tidy Up lays the graph or the selection out. |
| `view_workflow` | The canvas itself; the line "Looked at the workflow" in the chat shows what the Assistant saw. |
| `set_selection` | Selecting on the canvas (click, drag a box, Ctrl+A). |
| `validate_graph` | Workflow > Validate. |
| `save_graph` | File > Save (Ctrl+S) and Save As… (Ctrl+Shift+S). |
| `run` | The Run widget in the canvas, Run > Run (Ctrl+Enter); `count` is the widget's count (the number field; Run > Run Count…), and Run > Run Until Stopped keeps going. |
| `job_status` | The Queue panel (Window > Queue) and the status bar's running segment; node badges on the canvas. |
| `cancel_job` | Stop in the Queue panel or Run > Stop This Run for one job, Stop Batch for a batch; the Run widget's Stop (Ctrl+.) for the workflow on screen, Run > Stop All Runs for all. |
| `queue` | Pause and Resume in the Run widget, Run > Pause the Queue and Resume the Queue, Resume in the Queue panel; the counts are in the Queue and the status bar. |
| `get_outputs` | The Outputs panel (Window > Outputs) and the image in Save and Preview nodes. |
| `list_outputs` | The Outputs panel, with its filters by kind and by mark. |
| `mark_outputs` | Keep (K) and Reject (X) in the Outputs panel and its full view; U takes a mark away. |
| `list_assets`, `edit_asset` | Window > Assets, and Save as Asset… and Add to Asset on a result; the "@" list in a prompt. |
| `close_document` | The tab's close button, File > Close Workflow (Ctrl+W); several at once with File > Close Several or a tab's menu. |
| `set_active_document` | Clicking a tab, Ctrl+Tab (last used first), Ctrl+PageDown and Ctrl+PageUp, Alt+1 to Alt+9. |
| `export_workflow` | File > Export Workflow… and Export Workflow with Plugin Sources…. |
| `list_plugins` | Window > Plugins…. |
| `reload_plugins` | Window > Reload Plugins. |
| `plugin_versions` | Window > Plugins… > Other version…. |
| `plugin_capabilities` | Window > Plugins…: the Capabilities list shown before Install. |
| `plugin_gc` | Window > Plugins… > Remove unused versions…. |
| `check_plugins` | Opening a workflow checks the plugins it records and shows the install prompt when one is missing. |
| `install_plugin` | Window > Plugins… > Add from git, then Install. |
| `sync_plugins` | The missing-plugins prompt's Install. |
| `list_models` | Window > Model library > Installed, the Models panel (Ctrl+5) and the model picker of a loader node. |
| `list_variables` | Preferences > Variables, and the name picker of the Variable node (names only, as for agents). |
| `list_declared_models` | Window > Model library, and To download in the model picker. |
| `list_model_cards` | Window > Model library. |
| `installed_models` | Window > Model library > Installed, with Move to trash and Restore. |
| `download_models` | Try it and Download in the Model library, and To download in the model picker. |
| `prepare_workflow` | The Models panel: Download all under This workflow needs. The assistant: "Install what this workflow needs", with the list to agree to and the card with Pause, Resume and Cancel. |
| `list_downloads` | The Models panel: Downloads. |
