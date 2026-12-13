# Graft documentation

| | |
|---|---|
| [Getting started](getting-started.md) | Build, first run, point Graft at your models, run an example |
| [Models](models.md) | Supported families, model folders, pickle files, downloads, GPU memory |
| [Workflows](workflows.md) | Nodes and types, running from the command line, PNG metadata, bundles, the examples |
| [Nodes](nodes.md) | Every built-in node, by category |
| [Plugins](plugins.md) | Installing plugins from git, writing your own nodes, environments, versions |
| [Porting a model](porting-a-model.md) | A step-by-step checklist for bringing a new model family to Graft |
| [MCP and agents](mcp.md) | Connecting an AI agent, the tools, approvals, recipes |
| [Building](building.md) | Linux builds, development checks, cross-compiling for Windows |
| [Troubleshooting](troubleshooting.md) | Paths, environment variables, common problems, reporting bugs |

## Reference

The [contracts](contracts/README.md) specify the formats and interfaces exactly: the type system, the graph
format, the plugin manifest, the Python SDK, the worker protocol, the node catalog, the MCP tools and the
command line. They are written for contributors and plugin authors; where they and the code disagree, the code
is right and the contract is a bug.
