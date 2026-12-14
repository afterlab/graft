# Graft documentation

| | |
|---|---|
| [Getting started](getting-started.md) | Install, first run, point Graft at your models, run an example, updates |
| [Models](models.md) | Supported families, model folders, pickle files, downloads, GPU memory |
| [ComfyUI to Graft](comfyui-to-graft.md) | A cheat sheet for ComfyUI users: node names, what works differently, where things are |
| [Workflows](workflows.md) | Nodes and types, running from the command line, PNG metadata, bundles, the examples |
| [Nodes](nodes.md) | Every built-in node, by category |
| [Prompt schedules](prompt-schedules.md) | [a:b:step] and [a\|b] in prompts, variation seeds, LoRA strength per step |
| [Captions and prompt enhancers](captioning.md) | LLM generate, Describe, Caption (Florence-2), Tag image, Save text, presets, fast decoding |
| [Plugins](plugins.md) | Installing plugins from git, writing your own nodes, environments, versions |
| [Porting a model](porting-a-model.md) | A step-by-step checklist for bringing a new model family to Graft |
| [MCP and agents](mcp.md) | Connecting an AI agent, the tools, approvals, recipes |
| [Building](building.md) | Building from source, development checks, Windows builds, packages and releases |
| [Troubleshooting](troubleshooting.md) | Paths, environment variables, common problems, reporting bugs |

## Reference

The [contracts](contracts/README.md) specify the formats and interfaces exactly: the type system, the graph
format, the plugin manifest, the Python SDK, the worker protocol, the node catalog, the MCP tools and the
command line. They are written for contributors and plugin authors; where they and the code disagree, the code
is right and the contract is a bug.
