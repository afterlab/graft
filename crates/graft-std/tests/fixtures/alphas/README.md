# Workflows of the alphas

0.1.x promises that a workflow saved by any 0.1 release, alphas included, opens and means the same. These are real ones: examples and
templates as the tag of each alpha has them (`git show v0.1.0-alpha.N:examples/...`), never edited. A folder holds files that were new or
different in that alpha; 2 and 5.1 shipped the same files as the alpha before them. Together they use every former name of a node, input,
output and choice that a shipped workflow ever had, and subgraphs, regions, recipe fields, reroutes, frames and wildcard banks.

`<name>.plan.json` is what the workflow compiled to in 0.1.0: every node that runs, with each value and wire. `random` stands for a seed that
is drawn anew, `<folder>` for the folder of the workflow. `alpha_workflows.rs` compiles each workflow with the packs of the checkout, without
models, and compares.

## When it fails

A workflow that people have saved now does something else. Keep what it meant:

- a **new name** gets the old one as an alias (`was`, `choices_were`); the test follows aliases, so the plan stays as it is;
- a **new input** needs a default that does what the node did before;
- **another default, type or choice** needs a new major version of the node, with a migration that writes what the old one meant.

Record a plan again only for a new major version with such a migration, and read the difference: each line must be what the migration
is meant to do.

```sh
GRAFT_RECORD_PLANS=1 cargo test -p graft-std --test alpha_workflows && git diff crates/graft-std/tests/fixtures/alphas
```

A later release adds a folder of its own when it changes how workflows are saved.
