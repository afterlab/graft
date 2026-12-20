# Snapshots: what 0.1.x promises, as data

These files list what plugins, workflows, scripts and agents rely on since 0.1.0 ([the promise](../../../../../docs/contracts/README.md#compatibility-in-01x)).
CI compares them with the code on every push. Do not edit them by hand.

| File | Holds | Who relies on it |
| --- | --- | --- |
| `sdk.json` | every promised name of `graft` and `graft_core.toolkit`: arguments in order with type and default, what comes back, bases, members, constants | plugins |
| `provisional.json` | the same of the names in `PROVISIONAL`. They are **not promised**: the file is here so that a change is seen and gets its line in the changelog | plugins that take the risk |
| `nodes/<pack>.json` | every built-in node, the Rust ones and the subgraph nodes included, by id and major version: inputs and outputs with type, default, choices, limits and former names, whether it is deprecated, its migrations, the ComfyUI node it stands for, whether it has an effect that needs approval, which inputs are lazy and where an output's capabilities come from. Inputs and outputs are in order: a bypassed node passes on the first that fits | workflows |
| `packs.json` | the packs' ids, the architectures with parent and latent, the model kinds and opaque types that ports name, the rules that recognise model files and the models offered for download | workflows, plugins |
| `categories.json` | the category paths and their labels | plugins |
| `formats.json` | the fields of workflow files, plugin manifests and the edits an agent writes, and the version of each format, and the stored form of a model, a file and a seed. Of the worker protocol only the major version: both ends are Graft's | workflows, plugins, agents |
| `mcp.json` | the MCP tools and their arguments | agents |
| `commands.json` | the subcommands, arguments and flags of `graft` | scripts |
| `results.json` | the JSON of every command with `--json`, the events of `graft run --json`, the answer of every MCP tool, and the exit codes | scripts, agents |
| `project.json` | the keys of `[tool.graft]`, and the commands, arguments and exit codes of `python -m graft` | plugins |

Titles, descriptions, labels, widgets and what a command prints for people are not here: they may change.

## The check

```sh
python tools/freeze.py check        # app and sdk; needs Rust and a Python with PyTorch
python tools/freeze.py check app    # everything but the three below; needs Rust
python tools/freeze.py check sdk    # sdk.json, provisional.json and project.json; needs a Python with PyTorch and the core pack's packages
```

It compares by rule, not for equality (`tools/freeze_rules.py`; `test_freeze.py` breaks each rule once). Something new is fine, and so is any change in
`provisional.json`, which the report names. Something
that is gone, renamed without its old name, narrower, asked for where it was not, or different when left out fails, and the report says whom
it breaks and what to do instead. [docs/building.md](../../../../../docs/building.md#when-the-freeze-check-fails) has the ways out.

## When and how they are refreshed

- **Until the tag `v0.1.0`** nothing is promised yet. A name that is wrong can still be changed: delete its entry here, run the update and say
  why in the commit.
- **From `v0.1.0` on** the entries of 0.1.0 stay. A release adds what it adds and takes nothing away:

  ```sh
  python tools/freeze.py update     # or: update app, update sdk
  ```

  It refuses while something is broken, keeps every entry, and writes the new ones beside them (`provisional.json` is written as the code is). Of an entry that is there it only raises
  the version and takes over what became wider (a higher limit, one more type). A renamed input is in the file twice: under its old
  name, which must go on working, and under the new one.
- **When:** in the change that adds something, or at the latest before the release. A push or pull request only notes what is missing; on
  `main` and on a tag the check fails until the snapshots are complete, because what is not in them is not protected.
- `python tools/freeze.py released` compares the snapshots with those of the last 0.1.x tag, by the same rules, so an entry that somebody
  deleted or changed here fails too.
